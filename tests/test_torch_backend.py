"""HIP routing contracts. No optional PyTorch dependency or physical GPU required."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hybrid import policy, rocm, runtime
from hybrid.hybrid_worker import Runtime
from hybrid.tests.test_worker_fixture import Engine, Options


class PolyphaseTests(unittest.TestCase):
    def test_padding_and_bias_on_cpu(self):
        try:
            from hybrid import torch_backend as backend
            import torch
        except ImportError:
            self.skipTest("Optional PyTorch")
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(28)
            for layout in (((12, 24, 6), (10, 20, 5)), ((10, 16, 3), (10, 16, 3))):
                layers = [torch.nn.ConvTranspose1d(4, 3, k, stride=s, padding=p)
                          for s, k, p in (*layout, (2, 4, 1), (2, 4, 1))]
                decoder = SimpleNamespace(ups=layers)
                with patch.object(backend, "_standard_residuals", return_value=True):
                    bank = backend._polyphase_bank(decoder)
                    for layer, packed in zip(layers, bank, strict=True):
                        for length in (1, 11):
                            x = torch.randn(1, 4, length)
                            torch.testing.assert_close(backend._polyphase_up(x, packed), layer(x))
                    layers[0].padding = (0,)
                    self.assertIsNone(backend._polyphase_bank(decoder))



class Hip(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VC_HYBRID_POLICY": "111", "VC_HYBRID_ROCM": "1", "VC_HYBRID_VARIANT": "ort-only",
        }, clear=True))
        self.enterContext(patch.object(policy, "installed_runtimes", return_value=("onnxruntime",)))
        self.enterContext(patch.object(rocm, "detect", return_value=(None, "absent")))
        rocm.hip_available.cache_clear()
        self.addCleanup(rocm.hip_available.cache_clear)
        self.torch = Mock()
        self.torch.version.hip = "7"
        self.torch.cuda.device_count.return_value = 1
        self.enterContext(patch.dict(sys.modules, torch=self.torch))

    def test_never_expose_cuda_cpu_or_disabled_hip(self):
        for hip, ready, count, expected in ((None, True, 1, False), ("7", False, 0, False),
                                            ("7", True, 0, False), ("7", True, 1, True)):
            self.torch.version.hip = hip
            self.torch.cuda.is_available.return_value = ready
            self.torch.cuda.device_count.return_value = count
            rocm.hip_available.cache_clear()
            self.assertEqual(rocm.available(), expected)
        os.environ["VC_HYBRID_ROCM"] = "0"
        self.assertFalse(rocm.use_hip())

    def test_hip_rebinds_sessions_and_rechecks_weight_identity(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rt = runtime.Runtime(root / "voice.pth", root, "mix-r-r-r-qe")
        for path in rt.paths.values():
            path.touch()

        def stage(_, name, path, frames, tier, **kwargs):
            weights = kwargs.get("previous", object())
            return SimpleNamespace(front=weights, voice=weights), dict(runtime="pytorch", device="ROCm")

        with patch.object(rocm, "load_stage", side_effect=stage):
            rt.configure(5760)
            old = rt._sessions.copy()
            rt.paths["vec"].write_bytes(b"changed")
            rt.configure(9600)
            for name, run in rt._sessions.items():
                self.assertIsNot(run, old[name])
                self.assertEqual(run.front is old[name].front, name != "vec")
            rt.close()
            self.assertFalse(rt._hip_weights)

    def test_opt_in_graph_and_stale_output(self):
        import numpy as np
        fake = Mock()
        with patch("hybrid.torch_backend", fake, create=True), patch.dict(os.environ, VC_HYBRID_HIP_GRAPH="1"):
            rocm.load_stage(runtime, "vec", "content.onnx", 147840, "e")
            fake.load_stage.assert_called_once_with(runtime, "vec", "content.onnx", 147840, "e", None, graph=True)

        def eager(feed):
            return 2 * feed["audio"]

        shapes = {"audio": [1, 4]}
        replay = Mock(side_effect=eager)
        self.assertEqual(rocm.checked_graph(eager, lambda: replay, shapes), (replay, None))
        self.assertEqual(replay.call_count, 2)
        stale = eager(replay.call_args_list[0].args[0])
        self.assertEqual(rocm.checked_graph(eager, lambda: lambda _: stale, shapes),
                         (eager, "output_mismatch"))
        bad = Mock(side_effect=RuntimeError("capture unsupported"))
        self.assertEqual(rocm.checked_graph(eager, bad, shapes), (eager, "RuntimeError"))
        self.assertEqual(rocm.checked_graph(eager, lambda: lambda _: np.full((1, 4), np.nan), shapes),
                         (eager, "output_mismatch"))
        self.torch.cuda.CUDAGraph = None
        self.assertEqual(rocm.checked_graph(eager, bad, shapes), (eager, "unavailable"))

    def test_precision_and_tail_dispatch(self):
        fake = Mock()
        with patch("hybrid.torch_backend", fake, create=True):
            rocm.load_stage(runtime, "rvc", "voice.pth", 82560, "d", 60)
            fake.load_stage.assert_called_once_with(runtime, "rvc", "voice.pth", 82560, "d", 60)
            rocm.load_stage(runtime, "f0", "pitch.onnx", 26880, "f")
            fake.load_stage.assert_called_with(runtime, "f0", "pitch.onnx", 26880, "f", None)
            fake.load_stage.side_effect = RuntimeError("driver error")
            with self.assertRaisesRegex(RuntimeError, "driver error"):
                rocm.load_stage(runtime, "vec", "content.onnx", 147840, None)

    def test_onnx_only_and_custom_embedder(self):
        base = SimpleNamespace(profile="ort", engine=SimpleNamespace(embedder_key="override"),
                               slot=1, slots={1: SimpleNamespace(checkpoint=None)}, routes={},
                               precision_supported=False)
        p = policy.Policy("ort")
        self.assertFalse(p.permits(base, "mix-r-r-r-qe"))
        self.assertTrue(p.permits(base, "mix-o-r-o"))
        options = p.describe(base, 0)["stageOptions"]
        self.assertNotIn("r", options["vec"])
        self.assertNotIn("r", options["rvc"])
        self.assertIn("r", options["f0"])
        base.engine.embedder_key = None
        base.slots[1].checkpoint = Path("voice.pth")
        self.assertTrue(p.permits(base, "mix-r-r-r-qe"))
        self.assertFalse(p.permits(base, "mix-r-r-r-qe", shared=True))

    def test_original_pth_without_cached_graph(self):
        data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rt = Runtime(data, data, "ort", None, Engine, Options)
        self.addCleanup(rt.close)
        folder = data / "model_dir/2"
        folder.mkdir(parents=True)
        source = folder / "voice.pth"
        source.write_bytes(b"fixture")
        params = dict(voiceChangerType="RVC", modelFile=source.name, isONNX=False,
                      version="v2", samplingRate=48000, f0=True, modelType="pyTorchRVCv2", slotIndex=-1)
        (folder / "params.json").write_text(json.dumps(params))
        rt.refresh_catalog()
        with patch("hybrid.catalog.materialize", side_effect=AssertionError("unexpected conversion")):
            rt.select(2, profile="mix-r-r-r-qe")
            self.assertEqual(rt.engine.model, source)
            self.assertEqual(source.read_bytes(), b"fixture")
            self.assertFalse(list(folder.glob("*.onnx")))
