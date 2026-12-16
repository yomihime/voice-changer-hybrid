"""Beatrice is an exclusive, single-device route independent of the RVC plan."""
import base64
from io import BytesIO
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import zlib

import numpy as np

from hybrid.hybrid_worker import Runtime
from hybrid.library import CAN_IMPORT, LibraryError
from hybrid.policy import beatrice_profiles
from hybrid.tests.test_library import graph
from hybrid.tests.test_worker_fixture import Engine, Options
from hybrid.transport import Transport


class Devices(unittest.TestCase):
    def test_intersection(self):
        p = SimpleNamespace(beatrice_ort=True, beatrice_ov=True, ov_mask="000", mask="333", cuda=True, cards=[{"id": 0}, {"id": 2}])
        self.assertEqual(beatrice_profiles(p), ("cpu", "ort", "cuda-all", "mix-g2a-g2a-g2a"))
        p.ov_cards = [{"id": 1, "fp32": False}, {"id": 2, "fp32": True}]
        p.ov_mask = "111"
        self.assertEqual(beatrice_profiles(p)[-1], "mix-v2a-v2a-v2a")
        self.assertNotIn("mix-v1a-v1a-v1a", beatrice_profiles(p))
        p.ov_mask = "110"
        p.mask = "131"
        self.assertEqual(beatrice_profiles(p), ("cpu", "ort"))
        p.beatrice_ort = False
        self.assertEqual(beatrice_profiles(p), ("cpu",))
        p.beatrice_ort, p.beatrice_ov = True, False
        self.assertEqual(beatrice_profiles(p), ("ort",))
        p.beatrice_ov = True
        p.mask = "132"
        self.assertEqual(beatrice_profiles(p), ())
        p.mask = "222"
        self.assertNotIn("ort", beatrice_profiles(p))
        p.beatrice_ort = False
        self.assertEqual(beatrice_profiles(p), ())


@unittest.skipUnless(CAN_IMPORT, "ONNX required")
class Beatrice(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, VC_HYBRID_VARIANT="cpu", VC_HYBRID_POLICY="111"))
        self.enterContext(patch("hybrid.policy.installed_runtimes", return_value=("onnxruntime", "openvino")))
        self.runtime = Runtime(self.data, self.data, "cpu", None, Engine, Options)
        self.addCleanup(self.runtime.close)
        self.library = Transport(self.runtime, "token").library
        self.addCleanup(self.library.discard)

    def upload(self, slot, name, body):
        def cmd(op, **fields):
            return self.library.execute((1, "test"), {"op": op, **fields})

        family = "BeatriceV2" if name.endswith(".zip") else "RVC"
        upload = cmd("begin", slot=slot, family=family,
                     files=[dict(kind="model", name=name, size=len(body))])["id"]
        for offset in range(0, len(body), 1024**2):
            cmd("chunk", id=upload, kind="model", offset=offset,
                data=base64.b64encode(body[offset:offset + 1024**2]).decode())
        cmd("commit", id=upload, name="test", description="")

    def test_ov_gpu_device_is_explicit_and_verified(self):
        from hybrid import beatrice_ov
        from unittest.mock import MagicMock

        core = MagicMock()
        core.available_devices = ["CPU", "GPU.2"]
        core.get_property.side_effect = lambda device, prop: "Adapter" if prop == "FULL_DEVICE_NAME" else ["FP32"]
        compiled = core.compile_model.return_value
        compiled.get_property.return_value = ["GPU.2"]
        module = SimpleNamespace(Core=lambda: core)
        with patch.dict("sys.modules", {"openvino": module}), \
                patch.object(beatrice_ov, "split", return_value=(b"a", b"b")), \
                patch.object(beatrice_ov.ov_gpu, "cache") as cache:
            cache.load.return_value = None
            with self.assertRaises(ValueError):
                beatrice_ov.Session(b"payload", "GPU.0")
            beatrice_ov.Session(b"payload", "GPU.2")
            self.assertEqual(core.compile_model.call_count, 2)
            self.assertTrue(all(call.args[1] == "GPU.2" for call in core.compile_model.call_args_list))
            compiled.get_property.return_value = ["CPU"]
            with self.assertRaises(RuntimeError):
                beatrice_ov.Session(b"payload", "GPU.2")

    def test_no_learned_parameters_or_external_files(self):
        import onnx
        from model_converter.beatrice import portable
        for ms in portable.BLOCKS:
            data = zlib.decompress((portable.TEMPLATE / f"rc0-{ms}.z").read_bytes())
            model = onnx.load_model_from_string(data)
            weights = [t for t in model.graph.initializer if t.name.startswith("weight_")]
            self.assertTrue(weights)
            self.assertFalse(any(t.raw_data or t.float_data or t.external_data for t in weights))

    def test_clock_matches_onnx_phase_and_cycles(self):
        import onnx
        from hybrid.beatrice_ov import BINS, PITCH, excitation, extract
        from model_converter.beatrice import portable
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("reference ONNX Runtime unavailable")
        rng = np.random.default_rng(42)
        for ms in portable.BLOCKS:
            template = (portable.TEMPLATE / f"rc0-{ms}.z").read_bytes()
            model = onnx.load_model_from_string(zlib.decompress(template))
            clock, _ = extract(model, PITCH[2:], [BINS])
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(clock, options, providers=["CPUExecutionProvider"])
            phase = np.zeros(1, np.float64)
            for _ in range(100):
                bins = rng.integers(0, 448, (1, 30 + ms // 10), dtype=np.int64)
                expected = session.run(None, {BINS: bins, "phase": phase})
                cycles, phase = excitation(bins, phase)
                np.testing.assert_array_equal(cycles, expected[0])
                np.testing.assert_array_equal(phase, expected[1])

    def test_reject_spoofed_onnx(self):
        import onnx
        m = onnx.load_model_from_string(graph())
        onnx.helper.set_model_props(m, dict(family="beatrice-open", version="2.0.0-rc.0", block_ms="160", speaker="0"))
        with self.assertRaises(LibraryError):
            self.upload(7, "forged.onnx", m.SerializeToString())
        self.assertNotIn(7, self.runtime.slots)

    def test_switch_and_reset(self):
        from voice_changer.beatrice_library import WEIGHTS, EMBEDDINGS
        from hybrid import beatrice

        with BytesIO() as buffer:
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("voice.toml", '[model]\nversion="2.0.0-rc.0"\n[voice.0]\nname="A"\n[voice.1]\nname="B"')
                for name, size in {**WEIGHTS, EMBEDDINGS: 4608 + 229888 * 2}.items():
                    archive.writestr(name, bytes(size))
            source = buffer.getvalue()
        self.upload(4, "sample.zip", source)
        self.upload(5, "rvc.onnx", graph())
        rt = self.runtime
        rt.update("modelSlotIndex", 5)
        self.assertEqual(rt.profile, "cpu")
        with self.assertRaises(ValueError):
            rt.fork(4)

        def run(names, feed):
            return feed["noise"][0, :-240] * .1, np.array([.25])

        with patch.object(beatrice, "open_ort_session", return_value=(SimpleNamespace(run=run), {})), \
                patch("hybrid.beatrice_ov.Session", return_value=SimpleNamespace(run=run)):
            rt.update("modelSlotIndex", 4)
            self.assertEqual((rt.chunk, rt.profile), (60, "cpu"))
            self.assertEqual(rt.info["pipelineInfo"]["inference"]["defaultProfile"], "cpu")
            rt.update("hybridProfile", "ort")
            self.assertNotIn("shared_capacity", rt.status)
            self.assertEqual(rt.info["pipelineInfo"]["family"], "BeatriceV2")
            self.assertEqual(rt.slots[4].model.read_bytes(), source)
            silent = np.zeros(rt.frames, np.int16)
            first = rt.process(silent)
            self.assertNotEqual(rt.process(silent), first)
            rt.reset()
            self.assertEqual(rt.process(silent), first)
            rt.update("tran", 3)
            rt.update("dstId", 1)
            rt.update("serverReadChunkSize", 30)
            with patch("hybrid.beatrice_ov.Session", side_effect=RuntimeError("compile failed")):
                previous = rt.engine
                with self.assertRaises(RuntimeError):
                    rt.update("hybridProfile", "cpu")
                self.assertIs(previous, rt.engine)
            with patch("hybrid.beatrice_ov.Session", return_value=SimpleNamespace(run=run)):
                rt.update("hybridProfile", "cpu")
                self.assertEqual(rt.info["pipelineInfo"]["runtime"], "openvino")
                self.assertEqual(rt.info["pipelineInfo"]["phasePrecision"], "fp64")
                self.assertEqual(rt.profile, "cpu")
                rt.update("hybridProfile", "ort")
            old = rt.engine
            for key, value in [("serverReadChunkSize", 45), ("dstId", 2), ("hybridProfile", "cpu-compact"),
                               ("hybridProfile", "cuda-all"), ("indexRatio", .5)]:
                with self.assertRaises(ValueError):
                    rt.update(key, value)
                self.assertIs(old, rt.engine)
            with patch.object(beatrice.Engine, "warmup", side_effect=ValueError("bad model")):
                with self.assertRaises(ValueError):
                    rt.update("dstId", 0)
            self.assertIs(rt.engine, old)
            self.assertEqual((rt.chunk, rt.options.speaker, rt.options.pitch), (30, 1, 3))
            rt.update("modelSlotIndex", 5)
            self.assertEqual((rt.profile, rt.chunk, rt.options.speaker, rt.options.pitch), ("cpu", 75, 0, 0))
