"""History reduction must preserve attention, phase and the local flow boundary."""
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") and find_spec("onnx"), "PyTorch and ONNX required")
class HistoryTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.enterContext(patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "server"), *sys.path]))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(torch.inference_mode())
        torch.random.default_generator.manual_seed(198)
        self.torch = torch

    def test_stride_two_tiles_match_full_convolution(self):
        from hybrid.torch_front import _tiled_stride2
        torch = self.torch
        weight = torch.randn(4, 3, 3)
        for length in (8001, 8050, 10591, 32991, 35200):
            x = torch.randn(1, 3, length)
            expected = torch.nn.functional.conv1d(x, weight, stride=2)
            torch.testing.assert_close(_tiled_stride2(x, weight), expected)

    def test_fast_pitch_keeps_half_until_float_boundary(self):
        from hybrid.torch_front import _operator

        torch = self.torch
        x = torch.randn(1, 2, 8, 8)
        for op in ("Conv", "ConvTranspose"):
            node = SimpleNamespace(op_type=op, input=["x", "w"])
            weights = {"w": torch.randn(2, 2, 3, 3).half()}
            regular = _operator(node, weights)(x)
            fast = _operator(node, weights, fast=True)(x)
            self.assertEqual(regular.dtype, torch.float32)
            self.assertEqual(fast.dtype, torch.float16)
            self.assertEqual(fast.shape, regular.shape)
            self.assertTrue(torch.isfinite(fast).all())
            weights["w"] = weights["w"].float()
            self.assertEqual(_operator(node, weights, fast=True)(fast).dtype, torch.float32)

    def test_packed_projections_keep_head_order(self):
        from hybrid.torch_front import _pack_qkv

        torch = self.torch
        weights = {}
        for i in range(12):
            for k in "qkv":
                weights[f"/hubert/encoder/layers.{i}/attention/{k}_proj/Transpose_output_0"] = torch.randn(8, 8)
                weights[f"hubert.encoder.layers.{i}.attention.{k}_proj.bias"] = torch.randn(8)
        x = torch.randn(1, 515, 8)

        def project(k):
            return (x @ weights[f"/hubert/encoder/layers.7/attention/{k}_proj/Transpose_output_0"]
                    + weights[f"hubert.encoder.layers.7.attention.{k}_proj.bias"])

        expected = torch.cat([project(k) for k in "qkv"], -1)
        _pack_qkv(weights, "cpu")
        torch.testing.assert_close(project("qkv"), expected)
        self.assertEqual(len(weights), 24)

    def test_compact_relative_attention_keeps_full_softmax(self):
        from model_converter.rvc.attentions import MultiHeadAttention

        torch = self.torch
        for shared, n in ((True, 1016), (False, 512), (True, 316)):
            layer = MultiHeadAttention(16, 16, 2, window_size=10, heads_share=shared).eval()
            x = torch.randn(1, 16, n)
            mask = torch.ones(1, 1, n, n)
            mask[..., -3:] = 0
            expected = layer(x, x, mask)
            reference = layer.attn
            layer.compact_relative = True
            torch.testing.assert_close(layer(x, x, mask), expected)
            torch.testing.assert_close(layer.attn, reference)
            self.assertGreater(layer.attn[0, 0, -1, 0].item(), 0)

    def test_flow_context_is_derived_from_the_actual_convolutions(self):
        from hybrid.torch_backend import _flow_history
        from model_converter.rvc.models import ResidualCouplingBlock

        torch = self.torch
        for dilation, radius in ((1, 24), (2, 56)):
            flow = ResidualCouplingBlock(8, 8, 5, dilation, 3, gin_channels=4).eval()
            # The constructor initializes the coupling output to zero.
            for layer in flow.flows[::2]:
                layer.post.weight.normal_(std=.1)
            self.assertEqual(_flow_history(flow), radius)
            x = torch.randn(1, 8, 320)
            g = torch.randn(1, 4, 1)
            mask = torch.ones(1, 1, 320)
            full = flow(x, mask, g=g, reverse=True)
            n = 60 + radius
            tail = flow(x[..., -n:], mask[..., -n:], g=g, reverse=True)
            torch.testing.assert_close(tail[..., -60:], full[..., -60:])
            flow.flows[0].enc.in_layers[0].padding_mode = "circular"
            self.assertIsNone(_flow_history(flow))
        self.assertIsNone(_flow_history(object()))

    def test_short_excitation_keeps_long_phase_at_all_sample_rates(self):
        from hybrid.torch_backend import _harmonics

        torch = self.torch
        for hop in (320, 400, 480):
            sine = SimpleNamespace(sampling_rate=hop*100, sine_amp=.1, voiced_threshold=0, noise_std=.003)
            source = SimpleNamespace(l_sin_gen=sine, l_linear=torch.nn.Linear(1, 1), l_tanh=torch.nn.Tanh())
            net = SimpleNamespace(dec=SimpleNamespace(m_source=source))
            hz = torch.rand(1, 316) * 700
            hz[:, ::7] = 0
            noise = torch.randn(1, 316*480, 1)
            phase = torch.tensor([[[1.27]]])
            full = _harmonics(net, hz, noise, phase, hop)
            tail = _harmonics(net, hz, noise[:, -60*480:], phase, hop)
            torch.testing.assert_close(tail, full[..., -60*hop:])
