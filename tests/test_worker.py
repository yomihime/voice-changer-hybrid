"""Synthetic blocks, fake sessions and temporary slot metadata only."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
import threading
import unittest
from unittest.mock import patch

import numpy as np
from starlette.datastructures import Headers

from hybrid.catalog import discover
from hybrid.hybrid_worker import Runtime
from hybrid.tests.test_worker_fixture import Engine, Options
from hybrid.transport import Transport


class Worker(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.data / "model_dir"
        self.add_slot(2)
        self.add_slot(5, modelFile="bad.onnx")
        self.add_slot(6, modelFile="large.onnx")
        self.add_slot(11, indexFile="test.index", speakers={"0": "a", "1": "b"})

    def add_slot(self, number, **changes):
        folder = self.root / str(number)
        folder.mkdir(parents=True)
        metadata = {
            "voiceChangerType": "RVC", "isONNX": True, "samplingRate": 48000, "f0": True,
            "version": "v2.1", "modelFile": "ok.onnx", "slotIndex": -1, **changes,
        }
        (folder / "params.json").write_text(json.dumps(metadata))
        for filename in ("ok.onnx", "bad.onnx", "large.onnx", "test.index"):
            (folder / filename).write_bytes(b"fixture")

    def start(self, number=None):
        runtime = Runtime(self.data, self.data / "pretrain", "cpu", number, Engine, Options)
        self.addCleanup(runtime.close)
        return runtime

    @patch.dict(os.environ, VC_HYBRID_POLICY="333", VC_HYBRID_VARIANT="cuda", VC_HYBRID_ACCEL="graph",
                VC_HYBRID_PREFER_QUALITY="1", VC_HYBRID_WARM_PROFILES="")
    @patch("hybrid.policy.installed_runtimes", return_value=("onnxruntime",))
    @patch("hybrid.policy.cuda_available", return_value=True)
    @patch("hybrid.policy.cuda_devices", return_value=[{"id": 0, "name": "GPU"}])
    @patch("hybrid.precision.supports_decoder")
    def test_auto_quality_respects_model_and_explicit_selection(self, supports, *_):
        supports.side_effect = lambda path: path.name == "ok.onnx"
        rt = Runtime(self.data, self.data / "pretrain", "cuda-all", 2, Engine, Options)
        self.addCleanup(rt.close)
        self.assertEqual(rt.profile, "cuda-all-e")
        rt.select(6)
        self.assertEqual(rt.profile, "cuda-all")
        rt.select(2)
        self.assertEqual(rt.profile, "cuda-all-e")
        rt.update("hybridProfile", "cuda-all")
        rt.select(6)
        rt.select(2)
        self.assertEqual(rt.profile, "cuda-all")
        with patch.dict(os.environ, VC_HYBRID_PREFER_QUALITY="0"):
            manual = Runtime(self.data, self.data / "pretrain", "cuda-all", 2, Engine, Options)
            self.addCleanup(manual.close)
            self.assertEqual(manual.profile, "cuda-all")

    @patch("hybrid.catalog.INDEX_AVAILABLE", True)
    def test_catalog_and_slot_preference(self):
        for i, invalid in enumerate((
            {"version": "v1"}, {"isONNX": False}, {"f0": False}, {"samplingRate": 32000},
            {"modelFile": "../2/ok.onnx"}, {"indexFile": "..\\11\\test.index"},
            {"indexFile": "missing.index"}, {"modelFile": "ok.onnx:x.onnx"},
            {"embOutputLayer": 9}, {"embChannels": 256}, {"useFinalProj": True},
            {"speakers": {"1": "missing zero"}},
        )):
            self.add_slot(20 + i, **invalid)
        self.assertEqual(list(discover(self.root)), [2, 5, 6, 11])
        before = {f: f.read_bytes() for f in self.root.rglob("*") if f.is_file()}
        runtime = self.start()
        self.assertEqual(runtime.slot, 2)
        self.assertEqual(runtime.info["modelSlots"][0]["slotIndex"], 2)
        self.assertNotIn("index", runtime.info["modelSlots"][0]["descriptor"]["parameters"])
        for key, val in [("indexRatio", "1"), ("serverReadChunkSize", "42"), ("f0Detector", "rmvpe"),
                         ("volumeMode", "invalid"), ("rmvpeThreshold", "nan"),
                         ("rmvpeThreshold", "-0.1"), ("tran", "25"), ("dstId", "1"), ("rmsMixRate", "nan"), ("passThrough", "true")]:
            with self.assertRaises((KeyError, ValueError)):
                runtime.update(key, val)
        with self.assertRaises(ValueError):
            runtime.update("indexScope", "short")
        runtime.update("modelSlotIndex", "11")
        self.assertEqual(runtime.engine.index, self.root / "11/test.index")
        self.assertIn("index_scope", runtime.slots[11].metadata["descriptor"]["parameters"])
        self.assertEqual(runtime.info["indexScope"], "auto")
        for scope in ("recent", "full", "short"):
            runtime.update("indexScope", scope)
            self.assertEqual(runtime.info["indexScope"], scope)
            self.assertEqual(runtime.options.index_rate, 0)
        with self.assertRaises(ValueError):
            runtime.update("indexScope", "invalid")
        epoch = runtime.epoch
        self.assertEqual(runtime.info["volumeMode"], "rms")
        self.assertEqual(runtime.info["rmvpeThreshold"], .03)
        for key, val in [("volumeMode", "off"), ("volumeMode", "sqrt"), ("rmvpeThreshold", .1),
                         ("indexRatio", .7), ("tran", -12), ("protect", .1), ("rmsMixRate", .5),
                         ("dstId", 1), ("serverReadChunkSize", 45)]:
            runtime.update(key, str(val))
            self.assertEqual(runtime.info[key], val)
        self.assertEqual(runtime.epoch, epoch)
        self.assertEqual(runtime.frames, 5760)
        self.assertEqual(runtime.options, Options(index_rate=.7, pitch=-12, protect=.1, rms_mix=.5, speaker=1,
                                                 volume_mode="sqrt", rmvpe_threshold=.1, index_scope="short"))
        self.assertEqual(before, {f: f.read_bytes() for f in self.root.rglob("*") if f.is_file()})
        self.assertEqual({path.name for path in self.data.iterdir()}, {"model_dir", "stored_setting.rvc-hybrid.json"})
        self.assertEqual(self.start().slot, 11)
        self.assertEqual(self.start("2").slot, 2)

    def test_slot_preference_preserves_other_settings_and_failed_switch(self):
        settings = self.data / "stored_setting.rvc-hybrid.json"
        settings.write_text('{"modelSlotIndex": 488, "other": 1}')
        runtime = self.start()
        self.assertEqual(runtime.slot, 2)
        runtime.update("modelSlotIndex", "11")
        with self.assertRaises(RuntimeError):
            runtime.update("modelSlotIndex", "5")
        self.assertEqual(json.loads(settings.read_bytes()), {"modelSlotIndex": 11, "other": 1})
        settings.write_text("{")
        runtime.update("modelSlotIndex", "2")
        self.assertEqual(settings.read_text(), "{")
        self.assertFalse((self.data / "stored_setting.json").exists())

    @patch("hybrid.catalog.INDEX_AVAILABLE", False)
    def test_index_optional(self):
        runtime = self.start("11")
        self.assertTrue(runtime.status["model"]["ready"])
        self.assertNotIn("index", runtime.slots[11].metadata["descriptor"]["parameters"])
        with self.assertRaises(KeyError):
            runtime.update("indexRatio", ".7")

    def test_explicit_unavailable_slot_never_falls_back(self):
        for number in ("400", "5", "oops"):
            runtime = self.start(number)
            self.assertEqual(runtime.slot, -1)
            self.assertFalse(runtime.status["model"]["ready"])
            runtime.update("modelSlotIndex", "2")
            self.assertTrue(runtime.status["model"]["ready"])

    def test_v22_and_private_stream_metrics(self):
        self.add_slot(12, version="v2.2")
        runtime = self.start("12")
        self.assertEqual(runtime.slot, 12)
        with patch.object(runtime.engine, "info", return_value={"device": "CPU", "stream": {"peak": .8}}):
            runtime.publish()
            self.assertNotIn("stream", runtime.info["pipelineInfo"])
        with patch.object(runtime.engine, "info", return_value={"device": "CPU", "stream": {
                "peak": .8, "ms": {"features": 1.2, "pitch": 3, "decode": 9.5, "total": 20}}}):
            runtime.process(np.zeros(9600, np.int16))
            self.assertEqual(runtime.info["pipelineInfo"]["stageMs"], {"vec": 1.2, "f0": 3, "rvc": 9.5})
            self.assertNotIn("stream", runtime.info["pipelineInfo"])

    @patch.dict(os.environ, VC_HYBRID_POLICY="111", VC_HYBRID_WARM_PROFILES="")
    @patch("hybrid.policy.installed_runtimes", return_value=("openvino",))
    def test_atomic_profile_window_validates_before_single_warmup(self, _installed):
        rt = self.start("6")
        self.assertTrue(rt.info["clientCapabilities"]["hybridWindow"])
        rt.update("tran", "11")
        old = rt.engine
        for value in ("auto:cpu:60:0:4080", "auto:cpu:61:240000:4080", "auto:cpu:60:240000:1",
                      "auto:cpu:60:240000", "bad:cpu:60:240000:4080", "auto:cuda-all:60:240000:4080",
                      "auto:cpu:45:240000:4080"):
            with self.assertRaises((ValueError, RuntimeError)):
                rt.update("hybridWindow", value)
            self.assertIs(rt.engine, old)
            self.assertEqual((rt.chunk, rt.options.extra), (75, 144000))
        with patch.object(rt, "select", wraps=rt.select) as select:
            rt.update("hybridWindow", "auto::60:240000:4080")
            rt.update("hybridWindow", "auto:cpu:60:240000:4080")
            select.assert_called_once()
        self.assertEqual((rt.engine.frames, rt.options.extra, rt.options.pitch), (7680, 240000, 11))
        self.assertTrue(old.closed)
        child = rt.fork()
        self.addCleanup(child.close)
        self.assertFalse(child.info["clientCapabilities"]["hybridWindow"])
        with self.assertRaises(ValueError):
            child.update("hybridWindow", "auto:cpu:75:144000:4080")

    def test_failed_load_preserves_working_engine(self):
        runtime = self.start("6")
        engine, epoch = runtime.engine, runtime.epoch
        (self.root / "11/test.index").write_bytes(b"changed")
        for key, val in [("modelSlotIndex", "5"), ("modelSlotIndex", "11"), ("serverReadChunkSize", "45")]:
            with self.assertRaises((RuntimeError, ValueError)):
                runtime.update(key, val)
            self.assertIs(runtime.engine, engine)
            self.assertFalse(engine.closed)
            self.assertEqual(runtime.epoch, epoch)
            self.assertEqual(runtime.slot, 6)
            self.assertEqual(runtime.frames, 9600)
        runtime.update("modelSlotIndex", "2")
        self.assertTrue(engine.closed)
        self.assertNotEqual(runtime.epoch, epoch)

    def test_standby_is_single_use_and_expires(self):
        runtime = self.start("2")
        initial = runtime.engine
        runtime.select(11)
        self.assertTrue(initial.closed)
        runtime.select(2)
        self.assertEqual(runtime.engine.standby, initial.model)
        self.assertIsNot(initial, runtime.engine)
        runtime.expire_standby(time.monotonic() + 31)
        self.assertIsNone(runtime._standby)
        runtime.select(11)
        self.assertIsNone(runtime.engine.standby)
        runtime.select(2, chunk=45)
        self.assertIsNone(runtime.engine.standby)
        runtime.close()
        self.assertIsNone(runtime._timer)

    @patch.dict(os.environ, VC_HYBRID_RTX_VRAM="auto")
    def test_rtx_standby_deadline_controls_reuse_and_release(self):
        runtime = self.start("2")
        with patch.object(threading.Timer, "start"), patch.object(time, "monotonic") as clock, \
                patch.dict("sys.modules", torch=unittest.mock.Mock()) as modules:
            for raw, seconds in (("5", 5), ("180", 180), ("3600", 3600), ("4", 30),
                                 ("3601", 30), ("", 30), ("9.5", 30)):
                with self.subTest(raw=raw), patch.dict(os.environ, VC_HYBRID_RTX_VRAM_SECONDS=raw):
                    clock.return_value = 100
                    runtime._remember(("old",), headroom=lambda: True)
                    self.assertEqual(runtime._timer.interval, 1)
                    self.assertEqual(runtime._standby[2], 100 + seconds)
                    clock.return_value = 100 + seconds - 1
                    self.assertEqual(runtime._take_standby(2, runtime.chunk), ("old",))
                    runtime._remember(("new",), headroom=lambda: True)
                    clock.return_value += seconds
                    modules["torch"].cuda.empty_cache.reset_mock()
                    runtime._timer.function()
                    modules["torch"].cuda.empty_cache.assert_called_once()
                    self.assertIsNone(runtime._standby)
                    self.assertIsNone(runtime._timer)
            with patch.dict(os.environ, VC_HYBRID_RTX_VRAM="off", VC_HYBRID_RTX_VRAM_SECONDS="5"):
                runtime._remember(("disabled",), headroom=lambda: True)
                self.assertIsNone(runtime._timer)
                runtime._remember("ordinary decoder")
                self.assertEqual(runtime._timer.interval, 30)

    @patch.dict(os.environ, VC_HYBRID_RTX_VRAM="off")
    def test_rtx_decoder_cannot_bypass_disabled_standby_on_slot_change(self):
        runtime = self.start("2")
        runtime.engine.runtime = unittest.mock.Mock(rtx_model="voice.onnx")
        runtime.select(11)
        self.assertIsNone(runtime._standby)
        self.assertIsNone(runtime._timer)

    def test_kept_graph_is_evicted_by_pressure_and_watcher_cannot_clear_replacement(self):
        runtime = self.start("2")
        with patch.dict(os.environ, VC_HYBRID_RTX_VRAM="keep"), patch.object(threading.Timer, "start"):
            runtime._remember(("old",), headroom=lambda: False)
            stale = runtime._timer
            runtime._remember(("new",), chunk=45, headroom=lambda: False)
            stale.function()
            runtime.expire_standby(time.monotonic()+60)
            self.assertEqual(runtime._standby[3], ("new",))
            with patch.dict("sys.modules", torch=unittest.mock.Mock()) as modules:
                runtime._timer.function()
                modules["torch"].cuda.empty_cache.assert_called_once()
            self.assertIsNone(runtime._timer)
            self.assertIsNone(runtime._standby)
        runtime.close()

    def test_prediction_never_overrides_an_active_stream_or_old_slot_epoch(self):
        runtime = self.start("2")
        runtime.capabilities["hybridPredict"] = True
        transport = Transport(runtime, "local")
        hint = "2:"+runtime.epoch+":cuda-all:60:240000:4080"
        with patch.object(runtime, "select") as select, patch.object(runtime, "allows_profile", return_value=True):
            transport._predict(0, hint.replace(runtime.epoch, "0"*32))
            transport.writer, transport.epoch = 3, "live"
            transport._predict(2, hint)
            transport._predict(3, hint)
            select.assert_not_called()
            transport._predict(4, hint)
            select.assert_called_once()
            self.assertTrue(select.call_args.kwargs["preview"])
            self.assertEqual(select.call_args.kwargs["chunk"], 60)
            runtime.weight_options = {"vec": ["full", "v384"], "f0": ["full", "core32"]}
            transport._predict(5, hint+"@v384.w256")
            select.assert_called_once()
            transport._predict(6, hint+"@v384.core32")
            self.assertEqual(select.call_args.kwargs["weights"], "v384.core32")
            self.assertEqual(runtime.weights, "full.full")
            self.assertEqual(transport.epoch, "live")
        transport.close()

    def test_slot_mutated_during_warmup_keeps_old_engine(self):
        runtime = self.start("2")
        active = runtime.engine
        with patch.object(Engine, "warmup", side_effect=lambda *args: (self.root / "11/ok.onnx").write_bytes(b"changed!")):
            with self.assertRaisesRegex(ValueError, "during warmup"):
                runtime.select(11)
        self.assertIs(runtime.engine, active)
        self.assertFalse(active.closed)
        self.assertIsNone(runtime._standby)

    def test_faults_mute_whole_block_and_reset_history(self):
        runtime = self.start()
        for first in (13, 14):
            resets = runtime.engine.resets
            block = np.full(9600, first, dtype=np.int16)
            self.assertEqual(runtime.process(block), bytes(19200))
            self.assertEqual(runtime.engine.resets, resets + 1)
            self.assertEqual(runtime.status["model"]["error"], "inference_failed")
        self.assertEqual(runtime.status["metrics"]["inferenceFailureCount"], 2)
        self.assertEqual(runtime.process(np.ones(9600, np.int16)), b"\xff\xff" * 9600)
        self.assertTrue(runtime.status["model"]["ready"])

    def test_lease_epoch_revision_and_sequence(self):
        transport = Transport(self.start(), "secret")
        headers = Headers({"x-vcc-writer": "1", "x-vcc-lease": "a", "x-vcc-transport": "pcm-v1"})
        reset = json.loads(transport.change(headers).body)
        epoch, rev = reset["stream_epoch"], reset["config_revision"]
        bad = Headers({"x-vcc-writer": "1", "x-vcc-lease": "b"})
        for request, stream, seq, revision in (
            (bad, epoch, 1, rev), (headers, "old", 1, rev), (headers, epoch, 2, rev),
            (headers, epoch, 1, rev + 1), (headers, epoch, 1, None),
        ):
            self.assertEqual(transport.convert(request, bytes(19200), stream, seq, revision).status_code, 409)
        self.assertEqual(transport.convert(headers, bytes(19200), epoch, 1, rev)[0], bytes(19200))
        self.assertEqual(transport.convert(headers, bytes(19200), epoch, 1, rev).status_code, 409)
        self.assertEqual(transport.change(bad).status_code, 409)
        self.assertEqual(transport.change(Headers({"x-vcc-writer": "3", "x-vcc-lease": "b"})).status_code, 200)
        self.assertEqual(transport.change(headers).status_code, 409)

    def test_authenticated_status_during_warmup(self):
        runtime = self.start()
        transport = Transport(runtime, "secret")
        entered, finish = threading.Event(), threading.Event()

        def wait_for_release(self, frames, options):
            entered.set()
            if not finish.wait(5):
                raise TimeoutError

        async def request(path, *, token="secret", control="status", kind="http", method="GET"):
            sent = []

            async def send(event):
                sent.append(event)

            headers = Headers({"x-vcc-ipc": "1", "x-vcc-token": token, "x-vcc-control": control})
            await transport({"type": kind, "method": method, "path": path, "headers": headers.raw}, None, send)
            return sent

        async def exercise():
            self.assertEqual((await request("/info", token="invalid"))[0]["status"], 403)
            self.assertEqual((await request("/_vcc/status", control=""))[0]["status"], 403)
            self.assertEqual((await request("/reset_audio", method="POST"))[0]["status"], 409)
            self.assertEqual((await request("/_vcc/audio", kind="websocket"))[0]["code"], 1008)
            headers = Headers({"x-vcc-writer": "1", "x-vcc-lease": "a"})
            task = asyncio.create_task(asyncio.to_thread(transport.change, headers, ("modelSlotIndex", "6")))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                response = await request("/_vcc/status")
                self.assertEqual(json.loads(response[1]["body"])["model"]["slot"], 2)
                self.assertNotIn(b"secret", response[1]["body"])
                self.assertFalse(task.done())
            finally:
                finish.set()
            self.assertEqual((await task).status_code, 200)
            self.assertEqual(runtime.status["model"]["slot"], 6)

        with patch.object(Engine, "warmup", wait_for_release):
            asyncio.run(exercise())
