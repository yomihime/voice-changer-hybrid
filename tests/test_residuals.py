"""G decoder graph selection and numerical checks on a tiny CPU model."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hybrid.runtime import Runtime
from hybrid.stream import Window
from hybrid.tests.benchmark_pitch_phase import differences
from hybrid.tests.benchmark_residuals import plan_for, selection


class Routing(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VC_HYBRID_ACCEL": "graph", "VC_HYBRID_VARIANT": "torch-cuda",
            "VC_HYBRID_POLICY": "333", "VC_HYBRID_G_GROUPED": "0"}, clear=True))

    def test_decoder_only(self):
        path = Path(__file__)
        stock = Runtime(path, ".", "cuda-all-g")
        self.assertFalse(stock.grouped_decoder)
        os.environ["VC_HYBRID_G_GROUPED"] = "1"
        grouped = Runtime(path, ".", "cuda-all-g")
        self.assertTrue(grouped.grouped_decoder)
        self.assertTrue(Runtime(path, ".", "mix-g1e-g1g-g1d-qg").grouped_decoder)
        for profile in ("cuda-all-e", "cuda-all-f", "mix-g0e-g1g-g0d"):
            self.assertFalse(Runtime(path, ".", profile).grouped_decoder)
        for stage in ("f0", "vec", "rvc"):
            self.assertEqual(stock._key(stage, path, 9600) == grouped._key(stage, path, 9600), stage != "rvc")

    def test_single_gpu_presets_keep_their_windows(self):
        path = Path(__file__)
        for profile in ("cuda-all-d", "cuda-all-f", "cuda-all-g", "mix-g1e-g1a-g1d-qd",
                        "mix-g1e-g1f-g1d", "mix-g1e-g1g-g1d-qg"):
            stock = Runtime(path, ".", profile)
            with patch.dict(os.environ, VC_HYBRID_GROUPED="1"):
                grouped = Runtime(path, ".", profile)
            self.assertTrue(grouped.grouped_decoder, profile)
            self.assertEqual(grouped.fast_waveform, stock.fast_waveform)
            self.assertEqual(grouped.history, stock.history)
            self.assertNotEqual(grouped._key("rvc", path, 9600), stock._key("rvc", path, 9600))
            self.assertEqual(grouped._key("vec", path, 9600), stock._key("vec", path, 9600))
        with patch.dict(os.environ, VC_HYBRID_GROUPED="1"):
            for profile in ("cuda-all", "cuda-all-e", "mix-g1e-g0g-g1d", "mix-g0e-g0g-g0d-qf"):
                self.assertFalse(Runtime(path, ".", profile).grouped_decoder, profile)
        with patch.dict(os.environ, VC_HYBRID_GROUPED="0", VC_HYBRID_G_GROUPED="1"):
            self.assertFalse(Runtime(path, ".", "cuda-all-g").grouped_decoder)

    def test_unfold_only_on_strict_decoder(self):
        path = Path(__file__)
        stock = Runtime(path, ".", "cuda-all")
        with patch.dict(os.environ, VC_HYBRID_A_UNFOLD="1", VC_HYBRID_GROUPED="1"):
            opt = Runtime(path, ".", "cuda-all")
            self.assertTrue(opt.unfold_decoder)
            self.assertTrue(opt._torch_strict("rvc"))
            self.assertFalse(opt.grouped_decoder)
            self.assertNotEqual(opt._key("rvc", path, 9600), stock._key("rvc", path, 9600))
            self.assertTrue(Runtime(path, ".", "mix-g1a-g1a-g1a-qa").unfold_decoder)
            for profile in ("cuda-all-e", "cuda-all-d", "cuda-all-f", "cuda-all-g", "mix-g0a-g1a-g0a"):
                self.assertFalse(Runtime(path, ".", profile).unfold_decoder)
            with patch.dict(os.environ, VC_HYBRID_VARIANT="ort-only"):
                self.assertFalse(Runtime(path, ".", "cuda-all").unfold_decoder)
                self.assertFalse(Runtime(path, ".", "cuda-all-f").grouped_decoder)

    def test_reuse_prefers_matching_bank_over_later_sources(self):
        path = Path(__file__)
        new = Runtime(path, ".", "cuda-all-f")
        source = Runtime(path, ".", "cuda-all-d")
        bank = SimpleNamespace(grouped_stage=object())
        source._sessions["rvc"] = SimpleNamespace(voice=bank)
        new.reuse_from(source, None)
        for other in (Runtime(path.parent / "other.pth", ".", "cuda-all-g"),
                      Runtime(path, ".", "mix-g1e-g1g-g1d"), Runtime(path, ".", "cuda-all-e")):
            other._sessions["rvc"] = SimpleNamespace(voice=SimpleNamespace(
                grouped_stage=None if other.profile == "cuda-all-e" else object()))
            new.reuse_from(other, None)
        self.assertIs(new._reuse["voice"], bank)

    def test_masks(self):
        decoder = SimpleNamespace(num_kernels=3, num_upsamples=4, resblocks=range(12))
        self.assertEqual(plan_for(decoder, "1247"), ((0,), (4,), (8,), (9, 10, 11)))
        for pattern in ("", "777", "7770", "8888", "7x77", "77777"):
            with self.assertRaises(ValueError):
                plan_for(decoder, pattern)

    def test_emitted_tail_and_phase_interval_are_distinct(self):
        import numpy as np
        for ms in (40, 80, 200):
            window = Window(ms * 48)
            hz = np.zeros((2, window.pitch_window + 1))
            tail = hz.copy()
            tail[0, -4] = 500
            stats = differences(window, hz, tail)
            self.assertEqual(stats["added"], 1)
            self.assertEqual(stats["max_step_cycles"], 0)
            tail[0, -9] = 201
            self.assertAlmostEqual(differences(window, hz, tail)["max_step_cycles"], 2.01)


class Bank(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional PyTorch not installed")
        self.torch = torch
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(7)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def decoder(self):
        server = Path(__file__).resolve().parents[2] / "server"
        if not (server / "model_converter").is_dir():
            self.skipTest("Requires the companion Host checkout")
        self.enterContext(patch.object(sys, "path", [str(server), *sys.path]))
        from model_converter.rvc.models import GeneratorNSF
        d = GeneratorNSF(4, "1", [3, 7, 11], [(1, 3, 5)] * 3, [2] * 4, 32, [4] * 4, 2, 1600)
        d.remove_weight_norm()
        return d.eval()

    def test_grouped_and_unsupported(self):
        from hybrid.torch_backend import _grouped_residuals
        d = self.decoder().half()
        run = _grouped_residuals(d)
        with self.torch.inference_mode():
            for i, up in enumerate(d.ups):
                x = self.torch.randn(1, up.out_channels, 49).half()
                a, b, c = (d.resblocks[i * 3 + j](x) for j in range(3))
                self.torch.testing.assert_close(run(i, x), (a + b + c) / 3, atol=.003, rtol=.005)
        d.resblocks[-1].convs2[2].padding = (4,)
        self.assertIsNone(_grouped_residuals(d))

    def test_strict_fp32_no_padding_of_kernel_widths(self):
        from hybrid.torch_backend import _unfold_residuals
        d = self.decoder()
        run = _unfold_residuals(d)
        with self.torch.inference_mode():
            for i, up in enumerate(d.ups):
                x = self.torch.randn(1, up.out_channels, 47)
                a, b, c = (d.resblocks[i * 3 + j](x) for j in range(3))
                self.torch.testing.assert_close(run(i, x), (a + b + c) / 3, atol=2e-6, rtol=2e-5)
        d.resblocks[0].convs1[0].stride = (2,)
        self.assertIsNone(_unfold_residuals(d))

    def test_bank_identity_and_replaced_checkpoint(self):
        from hybrid.torch_backend import _decoder
        from tempfile import TemporaryDirectory
        d = self.decoder()
        net = SimpleNamespace(dec=d, enc_p=SimpleNamespace(encoder=SimpleNamespace(attn_layers=[])))
        metadata = dict(embChannels=768, samplingRate=48000, f0=True)
        with TemporaryDirectory() as folder, patch("model_converter.rvc.codec.load_checkpoint",
                return_value=({"config": [0, 0, 192]}, metadata)) as load, patch(
                "model_converter.rvc.export.inference_model", return_value=net):
            path = Path(folder) / "voice.pth"
            path.write_bytes(b"first")
            a, _ = _decoder(path, "cpu", "d", 60, cuda_graph=True, grouped=True)
            b, _ = _decoder(path, "cpu", "d", 40, a.voice, cuda_graph=True, grouped=True)
            self.assertIsNotNone(a.voice.grouped_stage)
            self.assertIs(a.voice.grouped_stage, b.voice.grouped_stage)
            self.assertTrue(b.reused_bank)
            plain, _ = _decoder(path, "cpu", "d", 60, b.voice, cuda_graph=True)
            self.assertIsNone(plain.voice.grouped_stage)
            path.write_bytes(b"changed")
            c, _ = _decoder(path, "cpu", "d", 40, a.voice, cuda_graph=True, grouped=True)
            self.assertIsNot(c.voice.grouped_stage, a.voice.grouped_stage)
            self.assertFalse(c.reused_weights)
            self.assertEqual(load.call_count, 2)

    def test_benchmark_restores_decoder(self):
        d = self.decoder()
        args = self.torch.randn(1, 4, 6), self.torch.randn(1, 1, 96), self.torch.randn(1, 2, 1)
        original = d.synthesize
        baseline = original(*args)
        with selection(d, "7777"):
            self.torch.testing.assert_close(d.synthesize(*args), baseline, atol=0, rtol=0)
        with self.assertRaises(RuntimeError), selection(d, "7776"):
            self.assertFalse(self.torch.equal(d.synthesize(*args), baseline))
            raise RuntimeError("capture interrupted")
        self.assertEqual(original, d.synthesize)

    @patch.dict(os.environ, VC_HYBRID_VARIANT="torch-cuda", VC_HYBRID_ACCEL="graph",
                VC_HYBRID_GROUPED="1", VC_HYBRID_POLICY="333")
    def test_retry_same_device(self):
        runtime = Runtime(Path(__file__), ".", "cuda-all-g")
        runtime.decoder_frames = 9600
        with patch("hybrid.torch_backend.load_stage", side_effect=[
                RuntimeError("private path"), (object(), {"groupedResiduals": False})]) as load:
            runtime._load(9600, {"rvc": "CUDA"})
        first, second = load.call_args_list
        self.assertTrue(first.kwargs.pop("grouped"))
        self.assertEqual(first, second)
        self.assertEqual(runtime._stages["rvc"]["groupedFallback"], "RuntimeError")
