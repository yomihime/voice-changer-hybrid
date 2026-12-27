"""One bounded two-phase handover per Hybrid stream."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import logging
import os
import re
import threading
import time

import numpy as np

from .policy import (PRECISION, ROUTES, RTX_PROFILES, TORCH_RTX_RATES,
                     gpu_ids, parse_mix, rtx_preset, uses_precision)
from .stream import CONTEXTS, HOP, PITCH_LAG, Timeline, Window

log = logging.getLogger(__name__)


_dual_builder = threading.Lock()


class _BuildLimit:
    """Bound queueing and compilation together, before Client stops polling."""
    def __init__(self, cancelled):
        self.cancelled = cancelled
        self.deadline = time.monotonic() + 280

    def is_set(self):
        return self.cancelled.is_set() or time.monotonic() >= self.deadline


class _WarmPacing:
    """Measure real audio work while a second OpenVINO GPU graph is warming."""
    def __init__(self):
        self.lag = 0.

    def record(self, cost, period):
        # Leave a few milliseconds for the two IPC hops. Ignore idle time
        # waiting for capture: only actual inference can repay an overrun.
        margin = min(.005, .025 * period)
        self.lag = min(.25, max(0., self.lag + cost + margin - period))


def accelerated(rt):
    return (rt.effective == "rtx" and rt.policy.native_rtx or
            rt.effective == "torch" and getattr(getattr(rt.engine, "runtime", None), "rtx_model", None) is not None)


def _route(rt):
    # Freeze backend, adapter and device placement for the whole handover.
    runtime = getattr(rt.engine, "runtime", None)
    if getattr(rt, "beatrice", False) is True or isinstance(getattr(runtime, "_reason", None), str):
        return False
    voice = rt.slots.get(rt.slot)
    if voice is None or voice.metadata.get("f0") is False:
        return False
    if rt.effective == "rtx":
        return bool(rt.policy.native_rtx)
    if rt.effective == "torch":
        return accelerated(rt) or getattr(runtime, "torch_cuda", False) is True
    if rt.effective not in ("ov", "ort", "mixed") or runtime is None:
        return False
    mix = parse_mix(rt.profile)
    route = mix[0] if mix else ROUTES.get(rt.profile)
    return bool(route and (all(d in ("CPU", "ORT") or d.startswith("GPU.") for d in route) or
                           (rt.effective == "ort" and rtx_preset(rt.profile))))


def _presets(rt):
    if rt.effective in ("rtx", "torch") or rtx_preset(rt.profile):
        if rt.profile in RTX_PROFILES:
            return (p for p in rt.policy.profiles if p in RTX_PROFILES)
        if not rtx_preset(rt.profile):
            return ()
        card = gpu_ids(rt.profile)[0]
        return [rt.profile, *("mix-" + "-".join(f"g{card}{levels.get(k, 'a')}" for k in ("vec", "f0", "rvc"))
                             + "-q" + tier for tier, levels in (("a", {}), *((p[-1], v) for p, v in PRECISION.items())))]
    base = {"cpu": "mix-c-c-c", "ort": "mix-o-o-o", "cpu-compact": "mix-o-o-c"}.get(rt.profile)
    if not base:
        base = rt.profile.split("-q")[0]
    return [rt.profile, *(base + "-q" + tier for tier in "aedfg")]


def profiles(rt):
    if (not rt.policy.enabled or rt.error or rt.rollback or not rt.engine or
            not _route(rt) or (rt.shared and not rt.engine.can_share)):
        return []
    return [p for p in dict.fromkeys(_presets(rt))
            if rt.policy.permits(rt.parent or rt, p, shared=rt.shared)]


def _voice(rt, number, profile):
    slot = rt.slots.get(number)
    if (not slot or slot.beatrice or not slot.metadata.get("f0") or
            (slot.needs_export and (rt.effective != "torch" or accelerated(rt))) or
            (rt.effective == "torch" and accelerated(rt) and
             slot.metadata.get("samplingRate") not in TORCH_RTX_RATES) or
            (rt.shared and getattr(rt.engine.runtime, "parallel", None) == "streams" and number != rt.slot)):
        return False
    try:
        return rt.policy.compatible(slot, profile, rt.preference, embedder=rt._key_for(slot)) == rt.effective
    except ValueError:
        return False


def capabilities(rt):
    choices = profiles(rt)
    if rt.profile not in choices:
        return {"liveProfiles": []}
    return dict(liveProfiles=choices, liveWindow=True,
                liveWeights=bool(rt.weight_options),
                liveSlots=[n for n in rt.slots if _voice(rt, n, rt.profile)])


class Context:
    """One private 16 kHz ring. Extending the context needs no PCM replay."""
    def __init__(self):
        size = Window(48000, max(CONTEXTS)).full * 160
        self.data = np.empty(size, np.float32)
        self.end = self.count = 0

    def append(self, samples):
        first = min(len(samples), self.data.size - self.end)
        self.data[self.end:self.end + first] = samples[:first]
        self.data[:len(samples) - first] = samples[first:]
        self.end = (self.end + len(samples)) % self.data.size
        self.count = min(self.data.size, self.count + len(samples))

    def restore(self, audio):
        n = min(len(audio), self.count)
        if not n:
            return
        last = min(self.end, n)
        if last:
            audio[-last:] = self.data[self.end-last:self.end]
        if n > last:
            audio[-n:len(audio)-last] = self.data[-(n-last):]


def inherit(old, new, context=None, semitones=0):
    """Copy the last committed sample clock. Leave old intact for rollback."""
    src, w = old.timeline, new._window
    if src is None:
        return
    native = new.runtime
    dst = Timeline(w, new.seed, native.waveform_frames or w.decoded,
                   responsive_rms=native.responsive_rms, focused_rms=native.focused_rms)
    pitch = src.pitch
    if src.device_pitch is not None:
        # A conditioned ORT pitch graph owns the latest samples. Read them
        # once without detaching the old lane in case the first block fails.
        pitch = pitch.copy()
        src.device_pitch.sync_history(pitch, upload=False)
    for name in ("audio", "raw", "pitch"):
        x, y = pitch if name == "pitch" else getattr(src, name), getattr(dst, name)
        n = min(len(x), len(y))
        y[-n:] = x[-n:]
    if context and dst.audio.size > src.audio.size:
        context.restore(dst.audio)
    dst.position, dst.offset = src.position, src.offset
    dst._zeros = min(src._zeros, dst._horizon)
    dst.anchor_phase = deepcopy(src.anchor_phase)
    # Phase is anchored at the overlap midpoint, not the end of the
    # input. Move the anchor on the same pitch trajectory when the fade moves.
    if dst.anchor_phase is not None and src.window.overlap != w.overlap:
        start = src.window.phase_anchor + src.window.hop - src.window.decoded - PITCH_LAG
        end = w.phase_anchor + w.hop - w.decoded - PITCH_LAG
        step = pitch[min(start, end):max(start, end)].sum(dtype=np.float64)
        dst.anchor_phase = (dst.anchor_phase + np.sign(end-start) * step * 2 ** (semitones/12) / 100) % 1.
    dst.tail = None if src.tail is None else src.tail.copy()
    if src.noise is not None:
        dst.advance_noise()
        n = min(src.window.decoded, w.decoded)
        dst.noise[:, :, -n:] = src.noise[:, :, -n:]
        dst.excitation[:, -HOP*n:] = src.excitation[:, -HOP*n:]
    dst.rng = deepcopy(src.rng)
    # A warmup tone may end at exactly the same clock as a real utterance.
    if getattr(native, "rolling", None):
        native.rolling.position = None
    if getattr(native, "_stages", {}).get("vec", {}).get("historyRing"):
        native._sessions["vec"].request.invalidate_history()
    new.timeline = dst


def dispose(engine):
    try:
        engine.close()
    except Exception:
        log.exception("Failed to release live candidate")


class Transition:
    """Calls to request, cancel and process are serialized by Stream.lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.thread = None
        self.retiring = []
        self.ready = None
        self.status = {}
        self.seen = set()
        self.context = None
        self.options = None
        self.frames = 0
        self.packet_done = threading.Event()
        self._packet_seconds = 0.
        self._warm_pacing = None
        self.stopping = threading.Event()
        self._warm_guard = None
        self._preferences = threading.Lock()
        self.limit = _BuildLimit(self.cancelled)

    def _between_packets(self, timeout=None):
        # TRT object destruction can hold the interpreter lock. Give the
        # active lane time to return its packet before dropping each stage.
        if self.stopping.is_set() or self.context is None:
            return
        self.packet_done.clear()
        if timeout is None:
            timeout = max(.35, self._packet_seconds + .10)
        if self.packet_done.wait(timeout):
            time.sleep(.006)
            return True
        return False

    def _warm_pause(self, period):
        # A long GPU kernel can take the slack of several live blocks. Let
        # the old lane catch up before submitting another one. Bound this
        # wait even if the selected route cannot keep up with real time.
        for _ in range(1 + min(8, int(1.6 / period))):
            if self.limit.is_set():
                raise InterruptedError()
            played = self._between_packets(timeout=period + .15)
            if not played or self._warm_pacing is None or self._warm_pacing.lag <= .003:
                break
        if self.limit.is_set():
            raise InterruptedError()

    def release_native(self, resource):
        from . import rtx_compile
        with rtx_compile.paced(self._between_packets):
            dispose(resource)

    def release_graphs(self, stages):
        while stages:
            self._between_packets()
            stages.pop()

    def cancel(self):
        self.stopping.set()
        self.packet_done.set()
        self.cancelled.set()
        if self.thread:
            self.thread.join()
            self.thread = None
        if self.ready:
            dispose(self.ready)
            self.ready = None
        for job in self.retiring:
            job.join()
        self.retiring.clear()
        self.seen.clear()
        self.context = None
        self.options = None
        self.frames = 0
        self.status = {}

    def claim(self, byte_count):
        with self.lock:
            if self.ready is None or self.frames * 2 != byte_count:
                return False
            self.cancelled.set()
            return True

    def request(self, rt, key, target, window=None, *, slot=None, weights=None):
        from . import front_selection
        if (not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key) or not isinstance(target, str)
                or (slot is not None and type(slot) is not int)
                or (weights is not None and not isinstance(weights, str))):
            raise ValueError("invalid_request")
        if window is not None and (not isinstance(window, dict) or window.keys() != {"chunk", "extra", "fade"}
                                   or not all(type(v) is int for v in window.values())):
            raise ValueError("invalid_window")
        fields = dict(window=window, slot=slot, weights=weights)
        with self.lock:
            if self.status.get("request_id") == key:
                if target != self.status["profile"] or any(v != self.status.get(k) for k, v in fields.items()):
                    raise ValueError("invalid_request")
                return dict(self.status)
            if key in self.seen or len(self.seen) >= 4096:
                raise ValueError("stale_request")
            if self.status.get("state") in ("preparing", "ready"):
                raise ValueError("session_busy")
            if target not in profiles(rt):
                raise ValueError("unsupported_profile")
            if slot is not None and not _voice(rt, slot, target):
                raise ValueError("unsupported_slot")
            if weights is not None:
                if not rt.weight_options:
                    raise ValueError("unsupported_weights")
                try:
                    front_selection.check(rt.weight_options, weights)
                except ValueError:
                    raise ValueError("unsupported_weights") from None
            frames, options = rt.frames, rt.options
            if window is not None:
                try:
                    w = Window(window["chunk"] * 128, window["extra"], window["fade"])
                    frames, options = w.block, replace(options, extra=w.extra, overlap=w.overlap)
                except ValueError:
                    raise ValueError("invalid_window") from None
            self.slot = rt.slot if slot is None else slot
            self.weights = rt.weights if weights is None else weights
            self.precision = rt.precision_supported
            if self.slot != rt.slot:
                # Speakers and FAISS neighbours belong to a particular voice.
                options = replace(options, speaker=0, index_rate=0., protect=.5)
            self.seen.add(key)
            self.frames, self.options = frames, options
            same = (target == rt.profile and frames == rt.frames and options == rt.options
                    and self.slot == rt.slot and self.weights == rt.weights)
            self.status = dict(request_id=key, profile=target, activeProfile=rt.profile,
                               state="ok" if same else "preparing", stage="cache",
                               done=3 if same else 0, total=3, error="")
            self.status.update({k: deepcopy(v) for k, v in fields.items() if v is not None})
            if not same:
                self.cancelled = threading.Event()
                self.limit = _BuildLimit(self.cancelled)
                self.thread = threading.Thread(target=self.prepare, args=(rt, target),
                                               name="hybrid-live", daemon=True)
                try:
                    self.thread.start()
                except RuntimeError:
                    self.thread = None
                    self.status.update(state="failed", error="prepare_failed")
            return dict(self.status)

    def progress(self, stage, done, total):
        with self.lock:
            self.status.update(stage=stage, done=done, total=total)

    def _create(self, rt, target, slot, source):
        if rt.effective == "rtx":
            from . import rtx_native
            gpu = source.runtime.pool.device
            with rt._cache_lock:
                standby = rt._standby
            if standby and (standby[0] != self.slot or standby[3].report_profile != target
                            or standby[1] * 128 != self.frames or self.weights != rt.weights):
                rt._take_standby(running=True)
            if not gpu.headroom(reserve=True):
                raise MemoryError()
            candidate = rtx_native.create(slot.model, rt.pretrain, rtx_preset(target), index=slot.index,
                                          ordinal=source.runtime.ordinal, share_with=source)
            candidate.runtime.report_profile = target
            return candidate
        if rt.effective == "torch":
            from . import rtx
            if not rtx.has_headroom(source.runtime.device_ids["rvc"], reserve=True):
                raise MemoryError()
        model = slot.checkpoint if rt.effective == "torch" else slot.model
        return rt.engine_type(model=model, pretrain=rt.pretrain, profile=target, index=slot.index)

    def _progress(self, phase, stage, done, total):
        if self.limit.is_set():
            raise InterruptedError()
        if self._warm_guard is not None and phase == "warm":
            from .stream import preparation
            self._warm_guard.enter_context(preparation.device_step())
        if total:
            self.progress("warm" if phase == "warm" else "compile", min(done, total), total)

    def _warm(self, rt, source, slot, candidate):
        from . import front_selection, rtx_compile
        front_selection.apply(candidate, rt.pretrain, self.weights)
        candidate._indexes = source._indexes
        candidate.embedder_key = source.embedder_key if self.slot == rt.slot else rt._key_for(slot)
        if candidate.embedder_key and rt.effective not in ("rtx", "torch"):
            candidate.runtime.paths["vec"] = rt.embedders[candidate.embedder_key]
        # A loaded index is independent of the GPU tier. Do not run a
        # second FAISS search in parallel with the active stream.
        options = self.options
        if options.index_rate and source._index is not None:
            candidate._index = candidate._indexes.load(slot.index)
            options = replace(options, index_rate=0.)
        if rt.effective == "rtx":
            with rtx_compile.live(self.progress, cancel=self.limit, between=self._between_packets):
                with rtx_compile.builder(source.runtime.pool.preparing):
                    if not source.runtime.pool.device.headroom(reserve=True):
                        raise MemoryError()
                    candidate.warmup(self.frames, options)
            rt._take_standby(running=True)
            return
        from .stream import preparation
        preparation.local.live = self._progress
        if rt.effective != "torch":
            from . import live_graph
            candidate.reuse_from(source, None)
            with rtx_compile.live(self.progress, cancel=self.limit), rtx_compile.builder(_dual_builder):
                def after_block():
                    self._warm_pause(rt.frames / 48000)

                # Use the playing block's period even when the next one is longer.
                devices = candidate.runtime.devices.values()
                pause = None if all(d == "CUDA" for d in devices) else after_block
                if any(d.startswith("GPU.") for d in devices):
                    self._warm_pacing = _WarmPacing()
                try:
                    with live_graph.isolated(self.limit, self.progress, pause):
                        candidate.warmup(self.frames, options)
                        if self._warm_pacing is not None:
                            after_block()
                finally:
                    self._warm_pacing = None
            if candidate.info().get("fallback"):
                raise ValueError("Unexpected fallback")
            return
        from . import rtx
        import torch
        device = source.runtime.device_ids["rvc"]
        use_rtx = accelerated(rt)
        if candidate.runtime.device_ids["rvc"] != device:
            raise ValueError("Device changed")
        if use_rtx:
            if not rtx.eligible(candidate.runtime, rt.preference, slot):
                raise ValueError("TensorRT-RTX unavailable")
            candidate.runtime.rtx_model = slot.model
        # Keep references until matching stages have been adopted. Dropping
        # a whole unmatched standby here can block an audio packet.
        held = list(rt._take_standby(self.slot, self.frames // 128, running=True) or ()) if use_rtx else []
        candidate.reuse_from(source, tuple(held))
        # Bound simultaneous builds across shared clients. Allocate a private
        # CUDA stream, never replace the running graph or fall back to PyTorch.
        with rtx_compile.live(self.progress, cancel=self.limit, between=self._between_packets):
            with rtx_compile.builder(_dual_builder), torch.cuda.device(device):
                if not rtx.has_headroom(device, reserve=True):
                    raise MemoryError()
                self.progress("compile", 1, 3)
                stream = torch.cuda.Stream(device=device)
                with torch.cuda.stream(stream), ExitStack() as guard:
                    guard.callback(setattr, self, "_warm_guard", None)
                    self._warm_guard = None if use_rtx else guard
                    candidate.warmup(self.frames, options)
                    stream.synchronize()
                self.release_graphs(held)
                if (candidate.info().get("accelerator") == "tensorrt-rtx") != use_rtx or candidate.info().get("fallback"):
                    raise ValueError("TensorRT-RTX unavailable")

    def prepare(self, rt, target):
        candidate = None
        cancelled = self.cancelled
        try:
            source, slot = rt.engine, rt.slots[self.slot]
            self._between_packets()
            if self.slot != rt.slot:
                if rt.catalog.read_slot(rt.root, self.slot) != slot:
                    raise ValueError("Voice changed before preparation")
                if rt.effective != "torch" and (rt.policy.mixed_precision or uses_precision(target)):
                    from .precision import supports_decoder
                    self.precision = supports_decoder(slot.model)
                    if uses_precision(target) and not self.precision:
                        raise ValueError("Unsupported decoder")
            candidate = self._create(rt, target, slot, source)
            self._warm(rt, source, slot, candidate)
            if self.limit.is_set():
                raise TimeoutError()
            if rt.catalog.read_slot(rt.root, self.slot) != slot or (rt.shared and not candidate.can_share):
                raise ValueError("Model changed while preparing")
            with self.lock:
                if self.cancelled.is_set():
                    return
                self.ready, candidate = candidate, None
                self.status.update(state="ready", stage="switch", done=3, total=3)
            # Expire even when an exclusive client goes away without a reset.
            if not cancelled.wait(45):
                with self.lock:
                    if self.ready and not cancelled.is_set():
                        candidate, self.ready = self.ready, None
                        self.status.update(state="failed", error="switch_timeout")
        except Exception as exc:
            if not self.cancelled.is_set():
                log.warning("Live preparation failed (%s)", type(exc).__name__, exc_info=log.isEnabledFor(logging.DEBUG))
                with self.lock:
                    self.status.update(state="failed", error="low_vram" if isinstance(exc, MemoryError)
                                       else "prepare_failed")
        finally:
            if candidate:
                dispose(candidate)

    def retire(self, resources, *, remember=None):
        if not resources and remember is None:
            return
        self.retiring = [job for job in self.retiring if job.is_alive()]

        def release():
            if remember is not None:
                # Disk I/O stays outside the audio callback. A later switch
                # wins even if two retirement jobs start out of order.
                rt, number = remember
                with self._preferences:
                    if rt.slot == number:
                        rt.catalog.remember_slot(rt.root.parent, number)
            for resource in resources:
                graphs = getattr(getattr(resource, "runtime", None), "_graphs", None)
                if graphs is None:
                    self.release_native(resource)
                else:
                    held = list(graphs.values()) if isinstance(graphs, dict) else []
                    # Runtime.close replaces its graph dictionary. Retaining
                    # that dictionary here would destroy every stage together
                    # when the thread exits, bypassing the pacing below.
                    del graphs
                    dispose(resource)
                    self.release_graphs(held)

        job = threading.Thread(target=release, name="hybrid-release", daemon=True)
        try:
            job.start()
            self.retiring.append(job)
        except RuntimeError:
            release()

    def process(self, rt, pcm):
        pacing = self._warm_pacing
        if pacing is not None:
            started = time.monotonic()
        if rt.effective == "torch" and not accelerated(rt):
            from .stream import preparation
            with preparation.playback():
                output = self._process(rt, pcm)
        else:
            output = self._process(rt, pcm)
        state = getattr(rt.engine, "timeline", None)
        if isinstance(state, Timeline) and state.window.block == len(pcm) and _route(rt):
            if self.context is None:
                self.context = Context()
            self.context.append(state.audio[-(len(pcm)//3):])
            self._packet_seconds = len(pcm) / 48000
            if pacing is not None:
                pacing.record(time.monotonic() - started, self._packet_seconds)
            self.stopping.clear()
            self.packet_done.set()
        return output

    def _process(self, rt, pcm):
        with self.lock:
            if self.ready is None or len(pcm) != self.frames:
                candidate = None
            else:
                candidate, self.ready = self.ready, None
                self.cancelled.set()
        if candidate is None:
            return rt.engine.process(pcm, rt.options)
        previous = rt.engine
        try:
            inherit(previous, candidate, self.context, self.options.pitch)
            output = candidate.process(pcm, self.options)
            if output.dtype != np.int16 or output.shape != pcm.shape:
                raise ValueError("Invalid candidate audio")
        except Exception:
            self.status.update(state="failed", error="inference_failed")
            self.retire([candidate])
            if len(pcm) != rt.frames:
                # Do not advance the old engine with an invalid block. The
                # client reblocks the held input only on explicit rejection.
                return np.zeros_like(pcm)
            return previous.process(pcm, rt.options)
        remember = (rt, self.slot) if not rt.shared and rt.slot != self.slot else None
        old_chunk = rt.frames // 128
        keep = accelerated(rt) and rt.slot == self.slot and rt.weights == self.weights
        rt.slot, rt.weights, rt.precision_supported = self.slot, self.weights, self.precision
        rt.engine, rt.options, rt.chunk = candidate, self.options, self.frames // 128
        if rt.profile != self.status["profile"]:
            rt.auto_quality = False
        rt.profile = rt.rvc_profile = self.status["profile"]
        self.status.update(state="ok", activeProfile=rt.profile)
        # No audio retained in standby. The existing deadline/pressure watcher
        # owns the old Native lease, and the pool still counts peer references.
        release = []
        if not keep or os.environ.get("VC_HYBRID_RTX_VRAM") == "off":
            release.append(previous)
        elif rt.effective == "rtx":
            rt._remember(previous.detach(), chunk=old_chunk, headroom=candidate.runtime.pool.device.headroom)
        else:
            rt._remember(previous.runtime.standby_graphs(), chunk=old_chunk,
                         headroom=candidate.runtime.standby_allowed)
            release.append(previous)
        if not rt.shared:
            release.extend(rt.routes.values())
            release.extend(rt.warmed.values())
            rt.routes.clear()
            rt.warmed.clear()
            rt.prepare_needed = True
        self.retire(release, remember=remember)
        return output
