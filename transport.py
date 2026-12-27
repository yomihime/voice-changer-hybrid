"""Host IPC v1 for the Hybrid Worker. HTTP and binary PCM share history within a lease."""

import asyncio
import base64
import json
import os
import re
import secrets
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from urllib.parse import parse_qs
from uuid import uuid4

import numpy as np
from starlette.datastructures import Headers
from starlette.requests import Request, ClientDisconnect
from starlette.responses import JSONResponse, Response
from starlette.websockets import WebSocket, WebSocketDisconnect

if __package__:
    from . import front_selection
    from .stream import BLOCKS, preparation
    from .policy import TORCH_RTX_RATES, rtx_preset, gpu_ids
    from .library import Library
    from .scheduling import Scheduler, Window
else:
    import front_selection
    from stream import BLOCKS, preparation
    from policy import TORCH_RTX_RATES, rtx_preset, gpu_ids
    from library import Library
    from scheduling import Scheduler, Window

HEADER = struct.Struct("<4s32sIII4f")
MAX_FRAMES = max(BLOCKS)


def error(code, status=409):
    return JSONResponse({"error": {"code": code}}, status_code=status)


def writer_id(headers):
    value = headers.get("x-vcc-writer", "")
    if value.isascii() and value.isdigit():
        try:
            return int(value)
        except ValueError:
            pass
    return None


class Stream:
    """A lane stays bound to one identity, even across queued calls and WebSockets."""

    def __init__(self, runtime, writer, lease, executor=None, pool=None):
        self.runtime = runtime
        self.pool = pool
        self.window = Window()
        self.executor = executor
        self.lock = threading.RLock()
        self.writer, self.lease = writer, lease
        self.retired = False
        self.epoch = None
        self.weight_writer = None
        self.revision = 0
        self.binary = False
        self.sequence = 0

    def accepts(self, writer, lease):
        return not self.retired and writer == self.writer and lease == self.lease

    def change(self, headers, setting=None):
        with self.lock:
            writer = int(headers["x-vcc-writer"])
            lease = headers["x-vcc-lease"]
            if not self.accepts(writer, lease):
                return error("stale_session")
            # A failed edit also ends the stream. Never reuse history after an
            # attempted change, even if the client lost the HTTP response.
            self.writer, self.lease, self.epoch = writer, lease, None
            if setting is not None:
                try:
                    if setting[0] in ("hybridProfile", "hybridRuntime", "hybridWindow"):
                        pref, profile = self.runtime.selection(*setting)
                        if (self.pool or not (self.runtime.policy.enabled or self.runtime.beatrice)
                                or not self.runtime.allows_profile(profile)):
                            return error("shared_profile")
                        if (profile != self.runtime.profile or pref != self.runtime.preference
                                or ("@" in setting[1] and setting[1].partition("@")[2] != self.runtime.weights)):
                            reason = self.pool_status(switching=True, profile=profile)["reason"]
                            if reason:
                                return error(reason)
                    if not self.pool and setting[0] == "modelSlotIndex" and ":" in setting[1]:
                        pref, profile, number = self.runtime.slot_request(setting[1])
                        profile = "cuda-all" if profile == "recommended" else profile or self.runtime.rvc_profile
                        if (number, profile, pref) != (self.runtime.slot, self.runtime.profile, self.runtime.preference):
                            reason = self.pool_status(switching=True, profile=profile)["reason"]
                            if reason:
                                return error(reason)
                    if self.pool and setting[0] == "modelSlotIndex" and int(setting[1]) != self.runtime.slot:
                        with self.pool.scheduler.loading:
                            reason = self.pool.pool_status(switching=True, profile=self.runtime.profile)["reason"]
                            if reason:
                                return error(reason)
                            # Hold a strong reference throughout the fork, even
                            # if a peer releases its last reference concurrently.
                            pin = self.pool.decoder(int(setting[1]), self)
                            if pin is None:
                                return error("shared_cold")
                            with closing(pin) if self.runtime.effective == "rtx" and pin is not True else nullcontext():
                                self.runtime.update(*setting)
                    else:
                        self.runtime.update(*setting)
                        if setting[0] in ("hybridProfile", "hybridRuntime", "hybridWindow") and "@" in setting[1]:
                            self.weight_writer = writer
                except (ValueError, KeyError, OSError, RecursionError):
                    return error("invalid_setting", 400)
                except Exception:
                    return error("model_update_failed")
                return JSONResponse(self.runtime.info)
            try:
                # A legacy client starting a fresh exclusive stream has no way to
                # request a weight set. Never inherit another writer's choice.
                if (not self.pool and self.weight_writer is not None and self.weight_writer != writer
                        and not self.runtime.beatrice and self.runtime.weights != self.runtime.default_weights):
                    self.runtime.update("hybridRuntime", self.runtime.preference + "@" + self.runtime.default_weights)
                    self.weight_writer = None
                self.runtime.reset()
            except Exception:
                return error("reset_failed")
            self.epoch = uuid4().hex
            self.binary = headers.get("x-vcc-transport") == "pcm-v1"
            self.revision = self.revision % 0xffffffff + 1
            self.sequence = 1 if self.binary else 0
            result = {"stream_epoch": self.epoch}
            if self.binary:
                result["config_revision"] = self.revision
            return JSONResponse(result)

    def convert(self, headers, pcm, epoch, sequence, revision=None, received=None):
        with self.lock:
            started = time.perf_counter()
            if (self.retired or not self.epoch or epoch != self.epoch or sequence != self.sequence
                    or headers.get("x-vcc-lease") != self.lease
                    or headers.get("x-vcc-writer") != str(self.writer)
                    or revision != (self.revision if self.binary else None)):
                return error("stale_session")
            # A different length is the commit signal. Old packets remain legal
            # throughout preparation. Claim under the transition lock so a timer
            # cannot expire the candidate between validation and processing.
            if len(pcm) != self.runtime.frames * 2:
                live = getattr(self.runtime, "live", None)
                if not live or not live.claim(len(pcm)):
                    return error("invalid_audio", 400)
            if self.runtime.engine is None:
                return error("model_unavailable")
            self.sequence += 1
            received = received if received is not None else started
            period = len(pcm) / 96000
            self.window.due = received + period
            try:
                previous_weights = getattr(self.runtime, "weights", None)
                output = self.runtime.process(np.frombuffer(pcm, dtype="<i2").copy())
                if previous_weights != getattr(self.runtime, "weights", None):
                    self.weight_writer = self.writer
            finally:
                self.window.due = None
            finished = time.perf_counter()
            self.window.record(received, started, finished, period)
            return output, started, finished

    def packet(self, headers, frame, received):
        if not isinstance(frame, bytes) or not HEADER.size < len(frame) <= HEADER.size + 2 * MAX_FRAMES:
            return 1009
        magic, epoch, revision, sequence, count, *_ = HEADER.unpack_from(frame)
        if magic != b"VCP1" or not revision or not sequence or len(frame) != HEADER.size + 2 * count:
            return 1002
        try:
            stream = epoch.decode("ascii")
        except UnicodeError:
            return 1002
        result = self.convert(headers, memoryview(frame)[HEADER.size:], stream, sequence, revision, received)
        if isinstance(result, JSONResponse):
            return 1008
        output, started, finished = result
        elapsed = (finished - started) * 1000
        return HEADER.pack(magic, epoch, revision, sequence, count, elapsed,
                           (started - received) * 1000, 0, elapsed * 48 / count) + output

    async def websocket(self, ws):
        await ws.accept()
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                reply = await asyncio.get_running_loop().run_in_executor(
                    self.executor, self.packet, ws.headers, message.get("bytes"), time.perf_counter())
                if isinstance(reply, int):
                    return await ws.close(code=reply)
                await ws.send_bytes(reply)
        except WebSocketDisconnect:
            return

    def live_profile(self, headers, data):
        # Do not call change(). A live switch preserves the transport epoch,
        # packet sequence and binary revision through the first committed block.
        with self.lock:
            if (not self.epoch or data.get("stream_epoch") != self.epoch or self.retired
                    or headers.get("x-vcc-lease") != self.lease
                    or headers.get("x-vcc-writer") != str(self.writer)
                    or not self.accepts(self.writer, self.lease)):
                return error("stale_session")
            live = getattr(self.runtime, "live", None)
            if not live:
                return error("unsupported_profile")
            try:
                if (not data.keys() <= {"request_id", "profile", "stream_epoch", "window", "slot", "weights"}
                        or any(data.get(k, 0) is None for k in ("window", "slot", "weights"))):
                    raise ValueError("invalid_request")
                status = live.request(self.runtime, data.get("request_id"), data.get("profile"), data.get("window"),
                                      slot=data.get("slot"), weights=data.get("weights"))
            except ValueError as exc:
                return error(str(exc))
            return JSONResponse(status, headers={"Cache-Control": "no-store"})

    async def http(self, request):
        path, headers = request.scope["path"], request.headers
        if request.method == "GET" and path == "/_vcc/status":
            if headers.get("x-vcc-control") != "status":
                return Response(status_code=403)
            snapshot = self.runtime.status
            if self.pool is None and snapshot.get("shared_capacity"):
                snapshot = {**snapshot, "shared_pool": await asyncio.to_thread(self.pool_status)}
            if self.pool is None and self.runtime.policy.metrics:
                load = await asyncio.to_thread(self.scheduler.sample, self.monitored_cards())
                snapshot = {**snapshot, "inference_load": load}
            return JSONResponse({**snapshot, "metrics": {**snapshot["metrics"], "workerCpuSeconds": time.process_time()}})
        if request.method == "GET" and path == "/info":
            return JSONResponse(self.runtime.info, headers={"Cache-Control": "no-store"})
        if request.method != "POST" or path not in ("/reset_audio", "/update_settings", "/test", "/_vcc/live_profile"):
            return Response(status_code=404)
        if not headers.get("x-vcc-lease") or writer_id(headers) is None:
            return error("session_required")
        body = bytearray()
        limit = 2 * MAX_FRAMES * 4 // 3 + 4096 if path == "/test" else 1024
        async for chunk in request.stream():
            if len(body) + len(chunk) > limit:
                return error("body_too_large", 413)
            body.extend(chunk)
        if path == "/_vcc/live_profile":
            if headers.getlist("x-vcc-control") != ["live-profile"]:
                return Response(status_code=403)
            try:
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError()
            except (ValueError, RecursionError):
                return error("invalid_request", 400)
            return await asyncio.to_thread(self.live_profile, headers, data)
        if path == "/reset_audio":
            return await asyncio.get_running_loop().run_in_executor(self.executor, self.change, headers)
        if path == "/update_settings":
            try:
                form = parse_qs(body.decode("ascii"), strict_parsing=True, max_num_fields=2)
                setting = form["key"][0], form["val"][0]
            except (KeyError, ValueError):
                return error("invalid_setting", 400)
            # Slot, speaker and index changes may run a full warm-up block.
            return await asyncio.get_running_loop().run_in_executor(self.executor, self.change, headers, setting)
        try:
            data = json.loads(body)
            stamp, sequence, epoch = data["timestamp"], data["sequence"], data["stream_epoch"]
            if (type(stamp) is not int or type(sequence) is not int or not isinstance(epoch, str)
                    or not 0 <= sequence <= 9007199254740991):
                return error("invalid_audio", 400)
            pcm = base64.b64decode(data["buffer"], validate=True)
        except (KeyError, ValueError, TypeError, RecursionError):
            return error("invalid_audio", 400)
        arrived = time.perf_counter()
        result = await asyncio.get_running_loop().run_in_executor(
            self.executor, self.convert, headers, pcm, epoch, sequence, None, arrived)
        if isinstance(result, JSONResponse):
            return result
        elapsed = result[2] - result[1]
        return JSONResponse({"timestamp": stamp, "sequence": sequence, "stream_epoch": epoch,
                             "processing_ms": elapsed * 1000, "worker_queue_ms": (result[1] - arrived) * 1000,
                             "server_rtf": elapsed * 96000 / len(pcm),
                             "changedVoiceBase64": base64.b64encode(result[0]).decode("ascii")})


class Transport(Stream):
    """The original exclusive stream also owns admission and the writable library."""

    def __init__(self, runtime, token, *, defer_profiles=False):
        super().__init__(runtime, 0, None)
        self.token = token.encode()
        self.library = Library(self)
        self.lanes = {}
        self.executors = {}
        self.scheduler = Scheduler()
        self.last_writer = {str(i): 0 for i in range(runtime.max_lanes)}
        self.resident = set()
        self._warm_timer = None
        self._predicting = None
        self._closed = False
        self._warm_cancel = threading.Event()
        self._warm_after = 0.
        self._warm_limit = time.monotonic() + 60
        if defer_profiles and runtime.policy.warm and runtime.status.get("shared_capacity"):
            # The default route is already usable. Keep pinned voices available,
            # but let an exclusive client restore its actual block shape before
            # compiling additional routes which a shape change would discard.
            self.prepare_slots(runtime)
            runtime.prepare_needed = True
            self._warm_timer = threading.Timer(10, self._warm_idle)
            self._warm_timer.daemon = True
            self._warm_timer.start()
        else:
            self.prepare()

    def _predict(self, writer, hint):
        # A late hint must never run alongside a new writer or a live lane.
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self._closed or self.lanes or writer < self.writer or (writer == self.writer and self.epoch):
                return
            slot, epoch, profile, chunk, extra, fade = hint.split(":")
            if not rtx_preset(profile) or self.pool_status(switching=True, profile=profile)["reason"]:
                return
            self.runtime.predict(int(slot), epoch, f"auto:{profile}:{chunk}:{extra}:{fade}")
        except Exception as exc:
            # A subsequent explicit request validates and reports its own result.
            print(f"Hybrid prediction skipped ({type(exc).__name__})", file=sys.stderr)
        finally:
            self.lock.release()

    def _warm_idle(self):
        # Serialize graph construction with configuration, admission and close.
        # Never compile alongside live audio. First shared admission completes
        # any remaining prewarm synchronously before admitting another writer.
        for item in self.runtime.policy.warm:
            # Wait outside the configuration lock. An exclusive start cancels
            # the wait, while shared admission explicitly prepares its routes.
            while (delay := self._warm_after - time.monotonic()) > 0:
                if self._warm_cancel.wait(delay):
                    return
            with self.lock:
                if (self._warm_timer is None or self.writer or self.lanes or self.epoch
                        or not self.runtime.prepare_needed):
                    return
                if not self._prepare_profile(item):
                    break
        with self.lock:
            if self._warm_timer is not None and not self.writer and not self.lanes:
                self.runtime.prepare_needed = False

    def _stop_warmup(self):
        # Signal before taking the configuration lock. If a route is already
        # compiling, a waiting client should never wait for the next one too.
        timer, self._warm_timer = self._warm_timer, None
        self._warm_cancel.set()
        if timer is not None:
            timer.cancel()

    def change(self, headers, setting=None):
        self._stop_warmup()
        return super().change(headers, setting)

    def route_id(self, voice, profile, preference):
        base = self.runtime
        # Profiles identify devices and precision. Only full CUDA has two
        # implementations with the same profile. Keep them independently warm.
        if not base.policy.enabled:
            return profile
        actual = base.policy.compatible(voice, profile, preference, embedder=base._key_for(voice))
        if (actual == "torch" and rtx_preset(profile)
                and os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-rtx-")):
            # Explicit PyTorch must not inherit an automatically accelerated lane.
            if profile != base.profile or preference != base.preference or actual != base.effective:
                return f"{preference}:{profile}"
            return profile
        if base.policy.torch_cuda and base.policy.ort_cuda and actual in ("ort", "torch") and gpu_ids(profile):
            if profile != base.profile or actual != base.effective:
                return f"{actual}:{profile}"
        return profile

    @preparation.track
    def prepare(self):
        """Load only operator-selected resources while no other writer is live."""
        base = self.runtime
        if not base.status.get("shared_capacity"):
            return
        base.prepare_needed = False
        self.prepare_slots(base)
        self.resident.intersection_update(base.routes)
        for item in base.policy.warm:
            if not self._prepare_profile(item):
                break

    @preparation.track
    def _prepare_profile(self, item):
        base = self.runtime
        pref, _, name = item.rpartition(":")
        try:
            route_id = self.route_id(base.slots[base.slot], name, pref or "auto")
            if route_id == base.profile or route_id in base.routes:
                return True
            if self.pool_status(profile=name)["reason"]:
                return False
            self.prepare_slots(base.create_route(name, preference=pref or "auto", route_id=route_id))
            self.resident.add(route_id)
        except Exception as exc:
            print(f"Hybrid profile {name} unavailable ({type(exc).__name__})", file=sys.stderr)
        return True

    def prepare_slots(self, base):
        if not base.policy.enabled and base.parallel not in ("threads", "serial"):
            return
        raw = os.environ.get("VC_HYBRID_WARM_SLOTS", "").strip()
        if not raw:
            return
        if not re.fullmatch(r"(?:[0-9]{1,3},){0,3}[0-9]{1,3}", raw):
            raise ValueError("Invalid Hybrid warm slots")
        slots = [int(x) for x in raw.split(",")]
        if len(set(slots)) != len(slots) or max(slots) >= 500:
            raise ValueError("Invalid Hybrid warm slots")
        for slot in slots:
            if slot == base.slot or slot in base.warmed:
                continue
            if self.pool_status(profile=base.profile)["reason"]:
                break
            try:
                candidate = base.fork(slot, preference=base.effective if base.effective in ("ort", "torch") else None)
            except Exception as exc:
                print(f"Hybrid warm slot {slot} unavailable ({type(exc).__name__})", file=sys.stderr)
                continue
            if base.effective == "rtx":
                base.warmed[slot], candidate.engine = candidate.engine, None
            else:
                base.warmed[slot] = candidate.engine.decoder()
            candidate.close()
        base.publish()

    def decoder(self, slot, caller=None, base=None):
        # Cold ORT construction can stall the interpreter for seconds. Other
        # writers must not pay for a model which is not resident.
        base = caller.runtime.parent if caller else base or self.runtime
        if caller and getattr(caller.runtime, "private_route", False):
            base = caller.runtime
        if (base.policy.enabled or base.parallel in ("threads", "serial")) and slot != base.slot:
            if slot in base.slots and any(s is not caller for s in self.lanes.copy().values()):
                voice = base.slots[slot]
                if base.effective == "rtx" and voice.needs_export:
                    return None
                if base.effective == "torch" and not voice.checkpoint:
                    return None
                if (base.effective == "torch" and getattr(base.engine.runtime, "rtx_model", None) is not None
                        and not voice.needs_export and voice.metadata.get("f0")
                        and voice.metadata.get("samplingRate") in TORCH_RTX_RATES and base._key_for(voice) is None):
                    return base.engine.runtime.cached_decoder(voice.checkpoint, rtx_source=voice.model)
                return base.engine.runtime.cached_decoder(voice.checkpoint if base.effective == "torch" else voice.model)
        return True

    def monitored_cards(self, profile=None):
        if profile:
            return gpu_ids(profile)
        lanes = self.lanes.copy()
        if not lanes:
            return gpu_ids(self.runtime.profile)
        return tuple(sorted({card for lane in lanes.values() for card in gpu_ids(lane.runtime.profile)}))

    def pool_status(self, *, switching=False, profile=None):
        mode = self.runtime.parallel or "cpu"
        cards = self.monitored_cards(profile)
        if self.runtime.policy.enabled:
            mode = "threads" if cards else "cpu"
        result = self.scheduler.snapshot(self.lanes, mode, switching=switching, monitor_cuda=cards,
                                         target=profile or self.runtime.profile)
        if profile is None and self.runtime.policy.enabled and self.lanes:
            # Public load describes the active lanes. The admission hint is for
            # a client following the default route, never an unrelated card.
            default = gpu_ids(self.runtime.profile)
            if default != cards:
                result["reason"] = self.scheduler.snapshot(
                    self.lanes, "threads" if default else "cpu", switching=switching, monitor_cuda=default,
                    target=self.runtime.profile
                )["reason"]
        return result

    def accepts(self, writer, lease):
        return (not self.lanes and writer > max(self.last_writer.values())
                and (writer > self.writer or super().accepts(writer, lease)))

    def identity(self, headers):
        if any(len(headers.getlist(name)) != 1 for name in ("x-vcc-lane", "x-vcc-writer", "x-vcc-lease")):
            return None
        lane, writer, lease = headers["x-vcc-lane"], writer_id(headers), headers["x-vcc-lease"]
        if (lane in self.last_writer and writer and str(writer) == headers["x-vcc-writer"]
                and re.fullmatch("[0-9a-f]{32}", lease)):
            return lane, writer, lease
        return None

    def route(self, identity):
        if not identity:
            return None
        lane, writer, lease = identity
        stream = self.lanes.get(lane)
        return stream if stream and stream.accepts(writer, lease) else None

    def retire(self, lane):
        stream = self.lanes[lane]
        stream.retired = True
        with stream.lock:
            stream.epoch = None
            stream.runtime.close()
        del self.lanes[lane]
        self.release_route(stream.runtime.route_id)

    def release_route(self, profile):
        base = self.runtime
        if (profile in base.routes and profile not in self.resident
                and not any(s.runtime.route_id == profile for s in self.lanes.values())):
            base.routes.pop(profile).close()
            base.publish()

    def session(self, identity, opening, slot=None, profile=None, preference=None, weights=None):
        lane, writer, lease = identity
        if opening:
            self._stop_warmup()
        with self.lock:
            if not opening:
                # A timeout can deliver close before open. Fence even that late open.
                self.last_writer[lane] = max(writer, self.last_writer[lane])
                if self.route(identity):
                    self.retire(lane)
                return JSONResponse({"closed": True})
            stream = self.route(identity)
            if profile is None:
                profile = self.runtime.profile
            elif not self.runtime.status.get("shared_capacity") or not (
                    self.runtime.policy.permits(self.runtime, profile, shared=True) if self.runtime.policy.enabled
                    else profile == self.runtime.profile):
                return error("shared_profile")
            if stream is not None and profile != stream.runtime.profile:
                return error("session_busy")
            if slot is None:
                slot = self.runtime.slot
            if self.runtime.beatrice or (slot in self.runtime.slots and self.runtime.slots[slot].beatrice):
                return error("shared_profile")
            if preference is not None and (not self.runtime.policy.enabled or
                                           preference not in ("auto", *self.runtime.policy.runtimes)):
                return error("shared_profile")
            pref = preference or "auto"
            if weights is not None:
                if not self.runtime.policy.enabled or not self.runtime.weight_options:
                    return error("shared_profile")
                try:
                    front_selection.check(self.runtime.weight_options, weights)
                except ValueError:
                    return error("shared_profile")
            else:
                weights = getattr(self.runtime, "default_weights", front_selection.DEFAULT)
            route_id = profile
            if slot in self.runtime.slots and self.runtime.policy.enabled:
                voice = self.runtime.slots[slot]
                try:
                    route_id = self.route_id(voice, profile, pref)
                except ValueError:
                    return error("shared_profile")
            if weights != getattr(self.runtime, "weights", front_selection.DEFAULT):
                route_id = f"{weights}:{route_id}"
            if stream is not None and (stream.runtime.preference != pref or slot != stream.runtime.slot
                                       or getattr(stream.runtime, "weights", front_selection.DEFAULT) != weights):
                return error("session_busy")
            if stream is None:
                if writer <= max(self.writer, self.last_writer[lane]):
                    return error("stale_session")
                if lane in self.lanes or any(s.lease == lease or s.writer == writer for s in self.lanes.values()):
                    return error("session_busy")
                self.last_writer[lane] = writer
                self.epoch = None
                if getattr(self.runtime, "live", None):
                    self.runtime.cancel_live()
                try:
                    # Keep CUDA thread-local contexts bounded across reconnects.
                    mode = (self.runtime.parallel if profile == self.runtime.profile
                            else "threads" if profile != "cpu" else "")
                    executor = None
                    if mode:
                        key = "serial" if mode == "serial" else lane
                        if key not in self.executors:
                            self.executors[key] = ThreadPoolExecutor(1, thread_name_prefix=f"hybrid-{key}")
                        executor = self.executors[key]
                    with self.scheduler.loading:
                        if not self.lanes and self.runtime.prepare_needed:
                            self.prepare()
                        reason = self.pool_status(profile=profile)["reason"]
                        if reason:
                            return error(reason)
                        base = self.runtime if route_id == self.runtime.profile else self.runtime.routes.get(route_id)
                        if base is None:
                            # Allow either order for two simultaneous weight choices before
                            # the first reset. Never build a new route during live audio.
                            joining_idle = (profile == self.runtime.profile and slot == self.runtime.slot
                                            and weights != getattr(self.runtime, "weights", front_selection.DEFAULT)
                                            and not any(peer.epoch or peer.runtime.count for peer in self.lanes.values()))
                            if self.lanes and not joining_idle:
                                return error("shared_cold")
                            try:
                                base = self.runtime.create_route(profile, preference=pref, route_id=route_id,
                                                                 slot=slot if ":" in route_id else None, weights=weights)
                            except Exception:
                                return error("shared_profile")
                            self.prepare_slots(base)
                        pin = self.decoder(slot, base=base)
                        if pin is None:
                            return error("shared_cold")
                        if mode == "streams" and int(lane) and any(
                                peer.epoch or peer.runtime.count for peer in self.lanes.values()):
                            return error("shared_cold")
                        with closing(pin) if base.effective == "rtx" and pin is not True else nullcontext():
                            child = base.fork(slot, lane=int(lane), preference=pref)
                        child.route_id = route_id
                        child.preference = pref
                        child.publish()
                        stream = Stream(child, writer, lease, executor, self)
                except Exception:
                    self.release_route(route_id)
                    return error("shared_model_unavailable")
                self.lanes[lane] = stream
            return JSONResponse({"info": stream.runtime.info, "status": stream.runtime.status})

    def close(self):
        self._closed = True
        self._stop_warmup()
        with self.lock:
            for lane in tuple(self.lanes):
                self.retire(lane)
            for executor in self.executors.values():
                executor.shutdown(wait=True)
            self.executors.clear()
            self.scheduler.close()
            self.runtime.close()
            self.library.discard()

    async def __call__(self, scope, receive, send):
        headers = Headers(scope=scope)
        authorized = (headers.get("x-vcc-ipc") == "1"
                      and secrets.compare_digest(headers.get("x-vcc-token", "").encode(), self.token))
        lane = "x-vcc-lane" in headers
        identity = self.identity(headers) if lane else None
        stream = self.route(identity) if lane else self
        if scope["type"] == "websocket":
            if (not authorized or "x-vcc-weights" in headers or "x-vcc-slot" in headers or "x-vcc-profile" in headers or scope["path"] != "/_vcc/audio"
                    or headers.get("x-vcc-control") != "pcm-v1"
                    or not headers.get("x-vcc-lease") or stream is None or (not lane and self.lanes)):
                return await send({"type": "websocket.close", "code": 1008})
            return await stream.websocket(WebSocket(scope, receive, send))
        if not authorized:
            return await Response(status_code=403)(scope, receive, send)
        try:
            path = scope["path"]
            if path == "/_vcc/predict":
                writer = writer_id(headers)
                if (lane or scope["method"] != "POST" or headers.get("x-vcc-control") != "predict"
                        or writer is None or self._closed or not self.runtime.capabilities.get("hybridPredict")):
                    return await Response(status_code=403)(scope, receive, send)
                if self._predicting is not None and not self._predicting.done():
                    return await Response(status_code=409)(scope, receive, send)
                self._predicting = asyncio.create_task(
                    asyncio.to_thread(self._predict, writer, headers.get("x-vcc-preset", "")))
                return await Response(status_code=202)(scope, receive, send)
            if self._warm_timer is not None and not lane and path == "/info" and scope["method"] == "GET":
                # The Client is reading the model to choose its actual window.
                # Status polling must not defer configured warmup indefinitely.
                self._warm_after = min(time.monotonic() + 30, self._warm_limit)
            slot = None
            weights = headers.get("x-vcc-weights")
            if weights is not None and (path != "/_vcc/session/open" or len(headers.getlist("x-vcc-weights")) != 1):
                return await Response(status_code=403)(scope, receive, send)
            preference = headers.get("x-vcc-runtime")
            if preference is not None and (path != "/_vcc/session/open" or len(headers.getlist("x-vcc-runtime")) != 1):
                return await Response(status_code=403)(scope, receive, send)
            profile = headers.get("x-vcc-profile")
            if profile is not None and (path != "/_vcc/session/open" or len(headers.getlist("x-vcc-profile")) != 1):
                return await Response(status_code=403)(scope, receive, send)
            if "x-vcc-slot" in headers:
                if (path != "/_vcc/session/open" or len(headers.getlist("x-vcc-slot")) != 1
                        or not re.fullmatch(r"0|[1-9][0-9]?|[1-4][0-9]{2}", headers["x-vcc-slot"])):
                    return await Response(status_code=403)(scope, receive, send)
                slot = int(headers["x-vcc-slot"])
            if path in ("/_vcc/session/open", "/_vcc/session/close"):
                if scope["method"] != "POST" or headers.get("x-vcc-control") != "sessions" or not identity:
                    return await Response(status_code=403)(scope, receive, send)
                response = await asyncio.to_thread(self.session, identity, path.endswith("/open"), slot, profile, preference, weights)
            elif scope["method"] == "GET" and re.fullmatch(r"/_vcc/cover/(0|[1-9][0-9]?|[1-4][0-9]{2})", path):
                if lane or headers.get("x-vcc-control") != "cover":
                    return await Response(status_code=403)(scope, receive, send)
                number = int(path.rsplit("/", 1)[1])
                model = self.runtime.slots.get(number)
                icon = model.metadata.get("iconFile") if model else None
                content = await asyncio.to_thread(self.library.cover, f"/model_dir/{number}/{icon}") if icon else None
                response = (Response(content, media_type="application/octet-stream",
                                     headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
                            if content else Response(status_code=404))
            elif stream is None:
                response = error("stale_session")
            elif path == "/_vcc/models":
                writer = writer_id(headers)
                if (scope["method"] != "POST" or headers.get("x-vcc-control") != "models"
                        or lane or not headers.get("x-vcc-lease") or writer is None):
                    return await Response(status_code=403)(scope, receive, send)
                return await self.library.handle(scope, receive, send, (writer, headers["x-vcc-lease"]))
            elif scope["method"] == "GET" and path.startswith("/model_dir/"):
                content = await asyncio.to_thread(self.library.cover, path)
                response = (Response(content, media_type="application/octet-stream",
                                     headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
                            if content else Response(status_code=404))
            else:
                response = await stream.http(Request(scope, receive))
            await response(scope, receive, send)
        except ClientDisconnect:
            return
