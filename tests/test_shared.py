"""In-process IPC with synthetic CPU requests and private temporary slot files."""

import asyncio
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np
from starlette.datastructures import Headers

from hybrid import runtime
from hybrid.engine import Engine, Options
from hybrid.hybrid_worker import Runtime
from hybrid.stream import Window
from hybrid.transport import HEADER, Transport


OPEN = "/_vcc/session/open"
CLOSE = "/_vcc/session/close"
STATUS = "/_vcc/status"
RESET = "/reset_audio"
UPDATE = "/update_settings"


def identity(lane, writer):
    return {"x-vcc-lane": str(lane), "x-vcc-writer": str(writer), "x-vcc-lease": f"{writer:032x}"}


def compile_graph(core, name, path, frames, device):
    """Replace only compilation and the native request. All stream processing is real."""
    from hybrid.stream import BLOCKS, CONTEXTS
    win = next(w for n in BLOCKS for extra in CONTEXTS if (w := Window(n, extra)).graph_frames == frames)
    ports = {"vec": {"audio"}, "f0": {"waveform", "threshold"},
             "rvc": {"feats", "pitch", "pitchf", "p_len", "sid", "noise", "phase", "excitation"}}

    def infer(feed, **kwargs):
        if name == "vec":
            return [np.zeros((1, win.full // 2, 768), np.float32)]
        if name == "f0":
            return [np.full(frames // 480 + 8, 220., np.float32)]
        return [feed["excitation"].reshape(-1) * .02]

    compiled = Mock()
    compiled.create_infer_request.side_effect = lambda: Mock(infer=infer)
    return runtime._Request(compiled), dict(runtime="openvino", device=device, stateless=True,
                                           inputs=runtime.input_shapes(name, frames, ports[name]))


class SharedWorker(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.slot = self.data / "model_dir/3"
        self.slot.mkdir(parents=True)
        (self.slot / "params.json").write_text(json.dumps({
            "voiceChangerType": "RVC", "modelFile": "voice.onnx", "version": "v2",
            "samplingRate": 48000, "isONNX": True, "f0": True,
        }))
        for path in runtime.model_paths(self.slot / "voice.onnx", self.data).values():
            path.write_bytes(b"fixture")
        self.other = self.slot.parent / "4"
        self.other.mkdir()
        (self.other / "params.json").write_text(json.dumps({
            "voiceChangerType": "RVC", "modelFile": "second.onnx", "version": "v2",
            "samplingRate": 48000, "isONNX": True, "f0": True, "indexFile": "second.index",
        }))
        (self.other / "second.onnx").write_bytes(b"another decoder")
        (self.other / "second.index").write_bytes(b"fixture")
        ov = Mock()
        ov.Core.return_value.available_devices = ["CPU", "NPU"]
        self.enterContext(patch.dict(sys.modules, {"openvino": ov}))
        self.compile = self.enterContext(patch.object(runtime, "_openvino", side_effect=compile_graph))
        self.base = Runtime(self.data, self.data, "cpu", 3, Engine, Options)
        self.app = Transport(self.base, "secret")
        self.addCleanup(self.app.close)
        self.a, self.b = identity(0, 2), identity(1, 3)

    async def test_weights_have_separate_routes_and_never_replace_a_live_session(self):
        catalog = {"vec": ["full", "v384"], "f0": ["full", "w256"]}
        for name in ("hubert_base.pt", "contentvec_384.pth", "rmvpe.pt", "rmvpe_256.pth"):
            (self.data / name).write_bytes(b"fixture")
        self.app.close()
        with patch.dict(os.environ, VC_HYBRID_POLICY="111", VC_HYBRID_RUNTIMES="ov"), \
                patch.object(runtime.front_selection, "installed", return_value=catalog), \
                patch.object(runtime, "graph_path", side_effect=lambda name, path: path):
            for first, second in (("full.full", "v384.w256"), ("v384.w256", "full.full")):
                root = Runtime(self.data, self.data, "cpu", 3, Engine, Options)
                self.app = Transport(root, "secret")
                self.addCleanup(self.app.close)
                def choice(name):
                    return {"x-vcc-weights": name} if name != "full.full" else {}

                await self.request(OPEN, self.a, **choice(first))
                await self.request(OPEN, self.b, **choice(second))
                a, b = (self.app.lanes[str(i)].runtime for i in range(2))
                self.assertEqual([r.info["pipelineInfo"]["inference"]["weights"] for r in (a, b)], [first, second])
                self.assertEqual(root.weights, "full.full")
                for name in ("vec", "f0"):
                    self.assertNotEqual(a.engine.runtime.paths[name], b.engine.runtime.paths[name])
                    self.assertIsNot(a.engine.runtime._graphs[name], b.engine.runtime._graphs[name])
                await self.request(RESET, self.a)
                cold = await self.request(OPEN, identity(2, 4), expect=409, **choice("v384.full"))
                self.assertEqual(cold["error"]["code"], "shared_cold")
                bad = await self.request(OPEN, identity(2, 5), expect=409, **choice("full.core32"))
                self.assertEqual(bad["error"]["code"], "shared_profile")
                await self.request(OPEN, identity(2, 6), expect=403, extra=[(b"x-vcc-weights", b"full.full")],
                                   **choice("v384.w256"))
                self.assertEqual((a.weights, b.weights), (first, second))
                await self.request(CLOSE, self.a)
                await self.request(CLOSE, self.b)
                self.app.close()

    def test_context_warmup_and_independent_fades(self):
        self.base.update("extraConvertSize", "15360")
        self.assertEqual(self.base.info["extraConvertSize"], 15360)
        self.assertTrue(self.base.info["clientCapabilities"]["hybridContext"])
        self.assertEqual(self.base.frames, 9600)
        active = self.base.engine
        with self.assertRaises(ValueError):
            self.base.update("extraConvertSize", "0")
        self.assertIs(active, self.base.engine)
        lane = self.base.fork(4)
        self.addCleanup(lane.close)
        self.assertEqual(lane.options.extra, 15360)
        lane.update("crossFadeOverlapSize", "960")
        self.assertEqual(lane.info["crossFadeOverlapSize"], 960)
        self.assertEqual(self.base.options.overlap, 4080)
        with self.assertRaises(ValueError):
            lane.update("extraConvertSize", "7680")
        lane.update("modelSlotIndex", "3")
        lane.process(np.ones(9600, np.int16))
        self.assertEqual(lane.switch_state, "ok")
        self.assertEqual((lane.options.extra, lane.options.overlap), (15360, 960))

    async def request(self, path, who=None, body=b"", expect=200, extra=(), **headers):
        control = "status" if path == STATUS else "sessions"
        headers = Headers({"x-vcc-ipc": "1", "x-vcc-token": "secret", "x-vcc-control": control,
                           **(who or {}), **headers})
        sent = []

        async def send(event):
            sent.append(event)

        async def receive():
            return {"type": "http.request", "body": body}

        method = "GET" if path in ("/info", STATUS) else "POST"
        await self.app({"type": "http", "method": method, "path": path, "headers": headers.raw + list(extra)},
                       receive, send)
        self.assertEqual(sent[0]["status"], expect, sent[1])
        return json.loads(sent[1]["body"] or b"{}")

    async def audio(self, who, epoch, sequence, value, expect=200):
        pcm = np.full(9600, value, "<i2").tobytes()
        body = json.dumps(dict(timestamp=10, sequence=sequence, stream_epoch=epoch,
                               buffer=base64.b64encode(pcm).decode())).encode()
        result = await self.request("/test", who, body, expect)
        if expect == 200:
            return base64.b64decode(result["changedVoiceBase64"])

    async def test_five_lanes_reuse_only_matching_decoder_until_last_close(self):
        self.base.update("tran", 7)
        slots = [3, 4, 4, 3, 4]
        who = [identity(i, i + 1) for i in range(5)]
        replies = await asyncio.gather(*(self.request(OPEN, w, **{"x-vcc-slot": str(slot)})
                                         for w, slot in zip(who, slots)))
        self.assertEqual([x["status"]["model"]["slot"] for x in replies], slots)
        self.assertEqual([x["info"]["tran"] for x in replies], [7, 0, 0, 7, 0])
        self.assertEqual(self.compile.call_count, 4)
        self.assertEqual(self.compile.call_args.args[1:3], ("rvc", self.other / "second.onnx"))
        engines = [self.app.lanes[str(i)].runtime.engine for i in range(5)]
        self.assertEqual(engines[1].index_path, self.other / "second.index")
        for name in runtime.OUTPUTS:
            sessions = [e.runtime._sessions[name] for e in engines]
            self.assertEqual(len({id(s.request) for s in sessions}), 5)
            self.assertEqual(len({id(s.compiled) for s in sessions}), 2 if name == "rvc" else 1)
            for slot, s in zip(slots, sessions):
                self.assertIs(s.compiled, sessions[slot - 3].compiled)
        ref = weakref.ref(engines[1].decoder())
        await self.request(CLOSE, who[1])
        await self.request(CLOSE, who[4])
        self.assertIs(ref(), engines[2].decoder())
        await self.request(CLOSE, who[2])
        self.assertIsNone(ref())
        await self.request(OPEN, identity(4, 6), **{"x-vcc-slot": "4"})
        self.assertEqual(self.compile.call_count, 5)
        self.assertEqual(self.base.slot, 3)
        self.assertFalse((self.data / "stored_setting.rvc-hybrid.json").exists())

    async def test_slot_header_is_valid_only_at_open(self):
        for invalid in ("", "00", "+3", " 3", "3 ", "-1", "500", "1.5", "4,3"):
            await self.request(OPEN, self.a, expect=403, **{"x-vcc-slot": invalid})
        other = {"x-vcc-slot": "4"}
        await self.request(OPEN, self.a, expect=403, extra=[(b"x-vcc-slot", b"4")], **other)
        await self.request(OPEN, self.a, **other)
        await self.request(OPEN, self.a, expect=409)
        await self.request(OPEN, self.a, expect=409, **{"x-vcc-slot": "3"})
        await self.request(OPEN, self.a, **other)
        for path in (STATUS, RESET, CLOSE, "/info", UPDATE):
            await self.request(path, self.a, expect=403, **other)
        await self.request(UPDATE, self.a, b"key=modelSlotIndex&val=3")
        self.assertEqual((await self.request("/info", self.a))["modelSlotIndex"], 3)
        await self.request(OPEN, self.b, expect=409, **{"x-vcc-slot": "499"})

    async def test_switch_is_private_and_rollback_mutes_first_error(self):
        await self.request(OPEN, self.a)
        await self.request(OPEN, self.b)
        await self.request(UPDATE, self.a, b"key=tran&val=4")
        a, b = (self.app.lanes[k].runtime for k in ("0", "1"))
        previous = a.engine
        old = (await self.request(RESET, self.a))["stream_epoch"]
        other = (await self.request(RESET, self.b))["stream_epoch"]
        await self.audio(self.b, other, 0, 1200)
        timeline = b.engine.timeline
        with patch.object(self.base.engine, "fork", side_effect=RuntimeError):
            await self.request(UPDATE, self.a, b"key=modelSlotIndex&val=4", 409)
        self.assertIs(a.engine, previous)
        self.assertEqual(a.switch_state, "failed")
        reply = await self.request(UPDATE, self.a, b"key=modelSlotIndex&val=4")
        self.assertEqual(reply["pipelineInfo"]["switchState"], "pending")
        self.assertEqual(reply["tran"], 4)
        self.assertFalse(previous.closed)
        await self.audio(self.a, old, 0, 900, 409)
        current = (await self.request(RESET, self.a))["stream_epoch"]
        candidate = a.engine
        with patch.object(candidate, "process", side_effect=RuntimeError):
            self.assertEqual(await self.audio(self.a, current, 0, 900), bytes(19200))
        self.assertTrue(candidate.closed)
        self.assertIs(a.engine, previous)
        self.assertEqual((a.slot, a.options.pitch, a.switch_state), (3, 4, "failed"))
        self.assertTrue(any(await self.audio(self.a, current, 1, 900)))
        await self.request(UPDATE, self.a, b"key=modelSlotIndex&val=4")
        current = (await self.request(RESET, self.a))["stream_epoch"]
        self.assertTrue(any(await self.audio(self.a, current, 0, 900)))
        self.assertEqual((a.slot, a.switch_state), (4, "ok"))
        self.assertTrue(previous.closed)
        await self.audio(self.b, other, 1, 1300)
        self.assertIs(timeline, b.engine.timeline)
        self.assertEqual((b.count, b.slot, self.base.slot), (2, 3, 3))
        self.assertFalse((self.data / "stored_setting.rvc-hybrid.json").exists())
        await self.request(UPDATE, self.a, b"key=modelSlotIndex&val=3")
        current, pending = a.rollback[0], a.engine
        await self.request(CLOSE, self.a)
        self.assertTrue(current.closed and pending.closed)

    async def test_scheduler_refuses_new_work_then_recovers(self):
        await self.request(OPEN, self.a)
        epoch = (await self.request(RESET, self.a))["stream_epoch"]
        s = self.app.lanes["0"]
        values = dict(cpu_percent=10, memory_free_mib=9000, vram_free_mib=4096)
        with patch.object(self.app.scheduler, "sample", return_value=values):
            for key, expected in [("memory_free_mib", "shared_memory"), ("vram_free_mib", "shared_vram")]:
                with patch.dict(values, {key: 50}), patch.dict(self.base.info["pipelineInfo"], parallelMode="threads"):
                    self.assertEqual(self.app.pool_status()["reason"], expected)
                    self.assertEqual((await self.request(UPDATE, self.a, b"key=modelSlotIndex&val=4",
                                                         409))["error"]["code"], expected)
                    self.assertEqual(s.runtime.slot, 3)
            now = time.perf_counter()
            for _ in range(6):
                s.window.record(now - .24, now - .1, now, .2)
            self.assertEqual((await self.request(OPEN, self.b, expect=409))["error"]["code"], "shared_overload")
            status = (await self.request(STATUS))["shared_pool"]
            self.assertEqual(status["lanes"][0]["queue_ms"], 140)
            self.assertNotIn(s.lease, json.dumps(status))
            epoch = (await self.request(RESET, self.a))["stream_epoch"]
            for i in range(12):
                await self.audio(self.a, epoch, i, 500)
            self.assertEqual(self.app.pool_status()["reason"], "")
            await self.request(OPEN, identity(1, 4))

    async def test_cold_decoder_admission_does_not_hold_existing_lane(self):
        await self.request(OPEN, self.a)
        epoch = (await self.request(RESET, self.a))["stream_epoch"]
        entered, release = threading.Event(), threading.Event()

        def delayed(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return compile_graph(*args)

        self.compile.side_effect = delayed
        task = asyncio.create_task(self.request(OPEN, self.b, **{"x-vcc-slot": "4"}))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            await asyncio.wait_for(self.audio(self.a, epoch, 0, 1000), 2)
            self.assertFalse(task.done())
        finally:
            release.set()
            await task
        await self.audio(self.a, epoch, 1, 1000)

    async def test_bad_decoder_never_published_or_inherited_by_peer(self):
        await self.request(OPEN, self.a)
        epoch = (await self.request(RESET, self.a))["stream_epoch"]
        for i, defect in enumerate(("stateful", "implicit", "warmup", "changed")):
            def broken(*args):
                run, info = compile_graph(*args)
                if defect == "stateful":
                    info["stateless"] = False
                if defect == "implicit":
                    del info["inputs"]["noise"]
                if defect == "warmup":
                    run.request.infer = Mock(side_effect=RuntimeError)
                if defect == "changed":
                    (self.other / "second.onnx").write_bytes(b"changed during admission")
                return run, info

            self.compile.side_effect = broken
            reply = await self.request(OPEN, identity(1, i + 3), expect=409, **{"x-vcc-slot": "4"})
            self.assertEqual(reply["error"]["code"], "shared_model_unavailable")
            self.assertNotIn("1", self.app.lanes)
            self.assertEqual(self.compile.call_count, i + 4)
            await self.audio(self.a, epoch, i, 1000)

    async def test_graphs_shared_requests_options_history_and_errors_private(self):
        self.assertEqual((await self.request(STATUS))["shared_capacity"], 5)
        b = await self.request(OPEN, self.b)
        a = await self.request(OPEN, self.a)
        self.assertIsNone(a["status"]["model_management"])
        self.assertFalse(a["info"]["clientCapabilities"]["coverUpload"])
        formats = a["info"]["clientCapabilities"]["modelFormats"]
        self.assertEqual(formats["RVC"], self.base.capabilities["modelFormats"]["RVC"])
        self.assertNotIn("BeatriceV2", formats)  # Dedicated ONNX sessions only.
        self.assertNotEqual(a["info"]["hostRuntimeInfo"], b["info"]["hostRuntimeInfo"])
        self.assertEqual(self.compile.call_count, 3)
        first, second = (self.app.lanes[k].runtime.engine for k in ("0", "1"))
        for name in runtime.OUTPUTS:
            req_a, req_b = first.runtime._sessions[name], second.runtime._sessions[name]
            self.assertIs(req_a.compiled, req_b.compiled)
            self.assertIsNot(req_a.request, req_b.request)
        await self.request(UPDATE, self.a, b"key=tran&val=12")
        self.assertEqual((await self.request("/info", self.a))["tran"], 12)
        self.assertEqual((await self.request("/info", self.b))["tran"], 0)
        ea = (await self.request(RESET, self.a))["stream_epoch"]
        eb = (await self.request(RESET, self.b))["stream_epoch"]
        await self.audio(self.b, ea, 0, 2000, expect=409)
        left, right = await asyncio.gather(self.audio(self.a, ea, 0, 1000), self.audio(self.b, eb, 0, 2000))
        self.assertNotEqual(left, right)
        self.assertIsNot(first.timeline, second.timeline)
        self.assertIsNone(self.base.engine.timeline)
        await self.audio(self.a, ea, 0, 1000, expect=409)
        with patch.object(first, "_run", side_effect=RuntimeError):
            self.assertEqual(await self.audio(self.a, ea, 1, 1000), bytes(19200))
        self.assertEqual((await self.request(STATUS, self.a))["metrics"]["inferenceFailureCount"], 1)
        ea = (await self.request(RESET, self.a))["stream_epoch"]
        self.assertEqual(await self.audio(self.a, ea, 0, 1000), left)
        await self.request(CLOSE, self.a)
        self.assertTrue(first.closed)
        self.assertEqual(second.timeline.position, 9600)
        right2 = await self.audio(self.b, eb, 1, 2000)
        self.assertEqual((await self.request(STATUS, self.b))["metrics"]["inferenceCount"], 2)
        self.assertEqual((await self.request(STATUS))["metrics"]["inferenceCount"], 0)
        # Replay the second lane alone with the same inputs.
        await self.request(CLOSE, self.b)
        owner = {"x-vcc-lease": "single", "x-vcc-writer": "4"}
        epoch = (await self.request(RESET, owner))["stream_epoch"]
        self.assertEqual(await self.audio(owner, epoch, 0, 2000), right)
        self.assertEqual(await self.audio(owner, epoch, 1, 2000), right2)

    async def test_no_shared_writes_or_conflicting_exclusive_stream(self):
        def files():
            return {p: p.read_bytes() for p in self.data.rglob("*") if p.is_file()}

        before = files()
        single = {"x-vcc-writer": "1", "x-vcc-lease": "single"}
        old = (await self.request(RESET, single))["stream_epoch"]
        await self.request(OPEN, self.a)
        await self.audio(single, old, 0, 100, expect=409)
        await self.request(RESET, single, expect=409)
        for key, value, status in (("modelSlotIndex", 3, 200), ("serverReadChunkSize", 75, 200),
                                   ("modelSlotIndex", 8, 400), ("serverReadChunkSize", 45, 400)):
            await self.request(UPDATE, self.a, f"key={key}&val={value}".encode(), status)
        headers = {"x-vcc-control": "models", "content-type": "application/json"}
        await self.request("/_vcc/models", self.a, b'{"op":"abort"}', 403, **headers)
        newer = {**single, "x-vcc-writer": "4"}
        await self.request("/_vcc/models", newer, b'{"op":"abort"}', 409, **headers)
        await self.request(UPDATE, newer, b"key=modelSlotIndex&val=3", 409)
        await self.request(CLOSE, self.a)
        await self.request(RESET, single, expect=409)
        self.assertEqual(before, files())
        await self.request(RESET, newer)

    async def test_auth_retirement_timeout_and_reuse(self):
        for invalid in ({"x-vcc-token": "wrong"}, {"x-vcc-control": "models"}, {"x-vcc-lane": "5"},
                        {"x-vcc-writer": "0"}, {"x-vcc-lease": "A"*32}, {"x-vcc-writer": "-1"}):
            await self.request(OPEN, {**self.a, **invalid}, expect=403)
        await self.request(CLOSE, self.a)
        await self.request(OPEN, self.a, expect=409)
        await self.request(OPEN, self.b)
        current = self.app.lanes["1"]
        await self.request(OPEN, self.b)
        self.assertIs(current, self.app.lanes["1"])
        replacement = identity(1, 5)
        await self.request(OPEN, replacement, expect=409)
        await self.request("/info", {**self.b, "x-vcc-lease": self.a["x-vcc-lease"]}, expect=409)
        await self.request(RESET, replacement, expect=409)
        await self.request(CLOSE, self.b)
        await self.request(OPEN, replacement)
        await self.request(CLOSE, self.b)
        await self.request(OPEN, self.b, expect=409)
        await self.request(STATUS, self.b, expect=409)
        await self.request(RESET, self.b, expect=409)
        self.assertEqual(current.change(Headers(self.b)).status_code, 409)
        await self.request(RESET, replacement)

    async def test_busy_inference_does_not_block_peer_and_close_drains(self):
        await self.request(OPEN, self.a)
        await self.request(OPEN, self.b)
        ea = (await self.request(RESET, self.a))["stream_epoch"]
        eb = (await self.request(RESET, self.b))["stream_epoch"]
        entered, release = threading.Event(), threading.Event()
        engine = self.app.lanes["0"].runtime.engine
        process = engine.process

        def paused(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return process(*args)

        with patch.object(engine, "process", side_effect=paused):
            task = asyncio.create_task(self.audio(self.a, ea, 0, 1000))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                close = asyncio.create_task(self.request(CLOSE, self.a))
                await asyncio.wait_for(self.audio(self.b, eb, 0, 2000), 2)
                self.assertFalse(close.done())
                self.assertFalse(engine.closed)
            finally:
                release.set()
            await asyncio.gather(task, close)
        self.assertTrue(engine.closed)
        await self.audio(self.b, eb, 1, 2000)

    async def test_stateful_graphs_keep_exclusive_inference(self):
        model, node = Mock(), Mock()
        model.get_ordered_ops.return_value = [node]
        for kind in ("RandomUniform", "ReadValue", "Assign", "Loop", "If", "TensorIterator", "Multinomial"):
            node.get_type_name.return_value = kind
            self.assertFalse(runtime._stateless(model))
        node.get_type_name.return_value = "Add"
        self.assertTrue(runtime._stateless(model))
        engine = self.base.engine
        with patch.object(engine, "_external", False):
            self.assertFalse(engine.can_share)
            with self.assertRaises(ValueError):
                engine.fork()
        for graph in engine.runtime._graphs.values():
            with patch.dict(graph.metadata, stateless=False):
                self.assertFalse(engine.can_share)
                self.assertTrue(self.base.status["model"]["ready"])
                await self.request(OPEN, self.a, expect=409)
        self.assertTrue(engine.can_share)

    async def test_deferred_profiles_yield_to_audio_and_finish_on_shared_open(self):
        def ort(name, path, frames, device, directory, stream=None):
            run, info = compile_graph(None, name, path, frames, device)
            return run.__call__, dict(info, runtime="onnxruntime")

        with patch.dict(os.environ, VC_HYBRID_POLICY="313", VC_HYBRID_WARM_PROFILES="cuda-vec"), \
                patch("hybrid.policy.cuda_available", return_value=True), \
                patch.object(runtime, "_ort", side_effect=ort), \
                patch.object(runtime, "_ort_source", side_effect=lambda _, p: (p, True)), \
                patch("hybrid.transport.threading.Timer") as timer:
            for busy in (False, True):
                base = Runtime(self.data, self.data, "cpu", 3, Engine, Options)
                self.app = Transport(base, "secret", defer_profiles=True)
                self.assertTrue(base.status["model"]["ready"])
                self.assertFalse(base.routes)
                self.assertTrue(base.prepare_needed)
                if busy:
                    self.app.epoch = "active"
                tick = timer.call_args.args[1]
                await self.request("/info")
                self.assertLessEqual(self.app._warm_after, self.app._warm_limit)
                with patch.object(self.app._warm_cancel, "wait", return_value=True) as wait:
                    tick()
                    wait.assert_called_once()
                    self.assertFalse(base.routes)
                self.app._warm_after = 0.
                tick()
                self.assertEqual(bool(base.routes), not busy)
                self.assertEqual(base.prepare_needed, busy)
                await self.request(OPEN, self.a, **{"x-vcc-profile": "cpu"})
                self.assertTrue(self.app._warm_cancel.is_set())
                self.assertIn("cuda-vec", self.app.resident)
                self.assertFalse(base.prepare_needed)
                self.app.close()
                timer.return_value.cancel.assert_called()
                tick()
                self.assertFalse(base.routes)

    async def test_policy_is_per_stage_and_route_is_per_lane(self):
        def ort(name, path, frames, device, directory, stream=None):
            run, info = compile_graph(None, name, path, frames, device)
            return run.__call__, dict(info, runtime="onnxruntime")

        self.app.close()
        with patch.dict(os.environ, VC_HYBRID_POLICY="313", VC_HYBRID_METRICS="1",
                        VC_HYBRID_WARM_PROFILES="cuda-vec"), patch("hybrid.policy.cuda_available", return_value=True), \
                patch.object(runtime, "_ort", side_effect=ort), patch.object(runtime, "_ort_source", side_effect=lambda _, p: (p, True)):
            base = Runtime(self.data, self.data, "cpu", 3, Engine, Options)
            self.app = Transport(base, "secret")
            self.addCleanup(self.app.close)
            info = base.info["pipelineInfo"]["inference"]
            self.assertNotIn("cuda-all", info["profiles"])
            self.assertIn("cuda-vec-only", info["profiles"])
            self.assertEqual(info["warmProfiles"], ["cpu", "cuda-vec"])
            self.assertIn("inference_load", await self.request(STATUS))
            base.update("tran", "3")
            await self.request(OPEN, self.a, **{"x-vcc-profile": "cpu"})
            for route, err in (("cuda-all", "shared_profile"), ("cuda", "shared_cold")):
                header = {**identity(1, 5 if err == "shared_profile" else 6), "x-vcc-profile": route}
                self.assertEqual((await self.request(OPEN, header, expect=409))["error"]["code"], err)
            b = identity(1, 7)
            await self.request(OPEN, b, **{"x-vcc-profile": "cuda-vec"})
            a, gpu = (self.app.lanes[str(i)].runtime for i in range(2))
            self.assertEqual((a.profile, gpu.profile), ("cpu", "cuda-vec"))
            self.assertEqual((a.options.pitch, gpu.options.pitch), (3, 3))
            with patch.object(self.app.scheduler, "sample", return_value=dict(
                    cpu_percent=12, gpu_percent=0, memory_free_mib=4096, vram_free_mib=1)):
                self.assertEqual(self.app.pool_status(profile="cuda")["reason"], "shared_vram")
                for route in ("cpu", "cpu-compact", "ort"):
                    self.assertFalse(self.app.pool_status(profile=route)["reason"])
            self.assertIs(a.engine.runtime._graphs["f0"], gpu.engine.runtime._graphs["f0"])
            self.assertIsNot(a.engine.runtime._sessions["f0"], gpu.engine.runtime._sessions["f0"])
            await self.request(UPDATE, b, b"key=hybridProfile&val=cpu", 409)
            for h in (self.a, b):
                epoch = (await self.request(RESET, h))["stream_epoch"]
                self.assertTrue(any(await self.audio(h, epoch, 0, 1000)))
                await self.request(CLOSE, h)
            self.assertIn("cuda-vec", base.routes)
            await self.request(OPEN, identity(0, 8), **{"x-vcc-profile": "cuda"})
            self.assertIn("cuda", base.routes)
            await self.request(CLOSE, identity(0, 8))
            self.assertNotIn("cuda", base.routes)
            h = {"x-vcc-writer": "10", "x-vcc-lease": "a" * 32}
            await self.request(UPDATE, h, b"key=hybridProfile&val=cuda-all", 409)
            self.assertEqual(base.profile, "cpu")
            await self.request(UPDATE, h, b"key=hybridProfile&val=cuda-vec")
            self.assertEqual(base.info["pipelineInfo"]["profile"], "cuda-vec")
            old = base.engine
            with patch.object(Engine, "warmup", side_effect=RuntimeError("bad")):
                await self.request(UPDATE, h, b"key=hybridProfile&val=cpu", 409)
            self.assertIs(old, base.engine)
            self.assertFalse(old.closed)

    def test_optional_runtime_routes(self):
        from hybrid.policy import Policy
        with patch.dict(os.environ, VC_HYBRID_POLICY="333"), patch(
                "hybrid.policy.cuda_available", return_value=True):
            for variant, allowed in (("ort-only", {"ort"}), ("ov-only", {"cpu"}),
                                     ("cuda-only", {"ort", "cuda-all"}),
                                     ("cpu", {"cpu", "ort", "cpu-compact"})):
                with patch.dict(os.environ, VC_HYBRID_VARIANT=variant):
                    self.assertEqual(set(Policy("cpu").profiles), allowed)
                    with patch.dict(os.environ, VC_HYBRID_WARM_PROFILES="cuda-vec"):
                        with self.assertRaises(ValueError):
                            Policy("cpu")
            with patch.dict(os.environ, VC_HYBRID_VARIANT="cuda-only", VC_HYBRID_POLICY="212"):
                with patch("hybrid.policy.cuda_devices", return_value=[{"id": 0, "name": "GPU"}]):
                    self.assertEqual(Policy("ort").initial, "mix-g0a-o-g0a")
                with patch("hybrid.policy.cuda_devices", return_value=[]), self.assertRaises(ValueError):
                    Policy("ort")
            with patch.dict(sys.modules, openvino=None):
                self.assertEqual(set(Policy("ort").profiles), {"ort", "cuda-all"})
            with patch.dict(sys.modules, onnxruntime=None):
                self.assertEqual(Policy("cpu").profiles, ("cpu",))

    def test_npu_requires_permission_and_hardware(self):
        from hybrid.policy import Policy, parse_mix
        base = Mock(engine=None, precision_supported=False, profile="cpu")
        self.assertEqual(parse_mix("mix-n-c-n"), (("NPU", "CPU", "NPU"), {}, {}))
        for consent, hardware in (("0", True), ("1", False), ("1", True)):
            with patch.dict(os.environ, VC_HYBRID_POLICY="111", VC_HYBRID_NPU=consent), \
                    patch("hybrid.policy.npu_available", return_value=hardware):
                policy = Policy("cpu")
                allowed = consent == "1" and hardware
                self.assertEqual(policy.permits(base, "mix-n-c-n"), allowed)
                self.assertEqual(policy.permits(base, "mix-n-n-n"), allowed)
                self.assertFalse(policy.permits(base, "mix-n-n-n", shared=True))
                self.assertEqual(policy.initial, "cpu")
                self.assertFalse(policy.permits(base, "mix-n0-c-n"))
                self.assertTrue(all(("n" in tokens) == allowed for tokens in policy._options.values()))

    def test_cpu_default_respects_explicit_choices(self):
        from hybrid.policy import Policy
        with patch.dict(os.environ, VC_HYBRID_POLICY="111", VC_HYBRID_CPU_DEFAULT="g",
                        VC_HYBRID_WARM_PROFILES="cpu,ort"):
            policy = Policy("cpu")
            self.assertEqual(policy.initial, "mix-c-c-c-qg")
            self.assertEqual(policy.warm, ("mix-c-c-c-qg", "mix-o-o-o-qg"))
            self.assertEqual(policy.cpu_default("mix-c-c-c-qe"), "mix-c-c-c-qe")
            self.assertEqual(policy.cpu_default("cuda-all"), "cuda-all")
            self.assertEqual(policy.cpu_default("cpu-compact"), "mix-o-o-c-qg")
            self.assertTrue(policy.permits_slot(policy.initial))

    def test_policy_cpu_only_and_fail_closed(self):
        from hybrid.policy import Policy
        with patch.dict(os.environ, VC_HYBRID_POLICY="111"):
            policy = Policy("cuda")
            self.assertEqual(policy.initial, "cpu")
            self.assertFalse(policy.metrics or policy.cuda)
            self.assertEqual(set(policy.profiles), {"cpu", "cpu-compact", "ort"})
        with patch.dict(os.environ, VC_HYBRID_POLICY="222"), patch("hybrid.policy.cuda_available", return_value=False):
            with self.assertRaises(ValueError):
                Policy("cpu")

    async def test_cuda_parallelism_is_opt_in_and_bound_to_current_slot(self):
        def ort(name, path, frames, device, directory, stream=None):
            run, info = compile_graph(None, name, path, frames, device)
            info.update(runtime="onnxruntime")
            return run.__call__, info

        self.enterContext(patch.object(runtime, "_ort", side_effect=ort))
        state = self.enterContext(patch.object(runtime, "_ort_source", side_effect=lambda _, p: (p, True)))
        streams = self.enterContext(patch.object(runtime, "_CudaStream", side_effect=lambda _: object()))
        for mode in ("", "serial", "threads", "streams"):
            with self.subTest(mode=mode), patch.dict(os.environ, VC_HYBRID_PARALLEL=mode):
                base = Runtime(self.data, self.data, "cuda-vec", 3, Engine, Options)
                self.app = Transport(base, "secret")
                self.addCleanup(self.app.close)
                self.assertTrue(base.status["model"]["ready"])
                if not mode:
                    self.assertNotIn("shared_capacity", base.status)
                    continue
                self.assertEqual(base.status["shared_capacity"], 5)
                if mode == "streams":
                    await self.request(OPEN, identity(2, 1), expect=409, **{"x-vcc-slot": "4"})
                else:
                    await self.request(OPEN, identity(2, 1), **{"x-vcc-slot": "4"})
                    extra = self.app.lanes["2"].runtime.engine.runtime
                    self.assertIs(extra._graphs["vec"], base.engine.runtime._graphs["vec"])
                    self.assertEqual(extra._graphs["rvc"].metadata["device"], "CUDA")
                    self.assertIsNot(extra._graphs["rvc"], base.engine.runtime._graphs["rvc"])
                await self.request(OPEN, self.a)
                await self.request(OPEN, self.b)
                a, b = self.app.lanes["0"], self.app.lanes["1"]
                self.assertEqual(a.executor is b.executor, mode == "serial")
                first, second = a.runtime.engine.runtime, b.runtime.engine.runtime
                for name in ("vec", "rvc"):
                    self.assertIs(first._sessions[name], base.engine.runtime._sessions[name])
                    self.assertEqual(first._sessions[name] is second._sessions[name], mode != "streams")
                self.assertIsNot(first._sessions["f0"], second._sessions["f0"])
                self.assertIs(first._graphs["f0"], second._graphs["f0"])
                ea = (await self.request(RESET, self.a))["stream_epoch"]
                eb = (await self.request(RESET, self.b))["stream_epoch"]
                await asyncio.gather(self.audio(self.a, ea, 0, 500), self.audio(self.b, eb, 0, 1000))
                await self.request(CLOSE, self.a)
                await self.audio(self.b, eb, 1, 1000)
                self.assertEqual(b.runtime.failures, 0)
                self.app.close()
                self.assertFalse(self.app.executors)
        self.assertEqual(streams.call_count, 2)
        # A cold ORT load blocks the interpreter. Do not attempt one while
        # another lane is open. Operator-selected graphs stay resident.
        for warm in ("", "4"):
            with patch.dict(os.environ, VC_HYBRID_PARALLEL="serial", VC_HYBRID_WARM_SLOTS=warm):
                base = Runtime(self.data, self.data, "cuda-vec", 3, Engine, Options)
                self.app = Transport(base, "secret")
                self.addCleanup(self.app.close)
                await self.request(OPEN, self.a)
                await self.request(OPEN, self.b)
                if not warm:
                    response = await self.request(UPDATE, self.a, b"key=modelSlotIndex&val=4", 409)
                    self.assertEqual(response["error"]["code"], "shared_cold")
                    self.assertEqual(self.app.lanes["0"].runtime.slot, 3)
                    self.app.close()
                    continue
                lane = self.app.lanes["0"]
                self.assertEqual(lane.runtime.info["pipelineInfo"]["warmSlots"], [4])
                entered, release = threading.Event(), threading.Event()
                def hold():
                    entered.set()
                    release.wait(4)
                blocked = self.app.lanes["1"].executor.submit(hold)
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    switch = asyncio.create_task(self.request(UPDATE, self.a, b"key=modelSlotIndex&val=4"))
                    await asyncio.sleep(.05)
                    self.assertFalse(switch.done())
                finally:
                    release.set()
                await switch
                blocked.result(timeout=1)
                self.assertIs(lane.runtime.engine.decoder(), base.warmed[4])
                await self.request(CLOSE, self.a)
                await self.request(CLOSE, self.b)
                base.refresh_catalog()
                self.assertFalse(base.warmed)
                await self.request(OPEN, {**self.a, "x-vcc-writer": "30"})
                self.assertIn(4, base.warmed)
                self.app.close()
                self.assertFalse(base.warmed)
        state.side_effect = lambda _, p: (p, False)
        with patch.dict(os.environ, VC_HYBRID_PARALLEL="threads"):
            base = Runtime(self.data, self.data, "cuda-vec", 3, Engine, Options)
            self.addCleanup(base.close)
            self.assertNotIn("shared_capacity", base.status)

    async def test_changed_graph_and_non_cpu_cannot_share(self):
        for profile, slot in (("cpu", 5), ("npu", 3)):
            other = Runtime(self.data, self.data, profile, slot, Engine, Options)
            self.addCleanup(other.close)
            self.assertEqual(other.status["model"]["ready"], slot == 3)
            self.assertNotIn("shared_capacity", other.status)
        (self.data / "rmvpe.onnx").write_bytes(b"changed")
        await self.request(OPEN, self.a, expect=409)
        self.assertFalse(self.app.lanes)
        self.assertEqual(self.compile.call_count, 6)

    async def test_websocket_is_fenced_after_lane_reassignment(self):
        await self.request(OPEN, self.a)
        reset = await self.request(RESET, self.a, **{"x-vcc-transport": "pcm-v1"})
        head = HEADER.pack(b"VCP1", reset["stream_epoch"].encode(), reset["config_revision"],
                           1, 9600, 0, 0, 0, 0)
        headers = Headers({**self.a, "x-vcc-ipc": "1", "x-vcc-token": "secret", "x-vcc-control": "pcm-v1"})
        events = iter([{"type": "websocket.connect"},
                       {"type": "websocket.receive", "bytes": head + bytes(19200)},
                       {"type": "websocket.receive", "bytes": head + bytes(19200)}])
        replies = []

        async def receive():
            return next(events)

        async def send(event):
            replies.append(event)
            if event["type"] == "websocket.send":
                await self.request(CLOSE, self.a)
                await self.request(OPEN, identity(0, 6))

        await self.app({"type": "websocket", "path": "/_vcc/audio", "headers": headers.raw}, receive, send)
        self.assertEqual(replies[1]["bytes"][:48], head[:48])
        self.assertEqual(replies[2]["code"], 1008)
        self.assertEqual(self.app.lanes["0"].runtime.count, 0)
