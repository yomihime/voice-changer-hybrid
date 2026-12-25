"""RVC quality contracts independent of accelerator availability."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hybrid import policy, rocm, runtime
from hybrid.stream import Window


class PortableQuality(unittest.TestCase):
    def test_short_pitch_preserves_other_blocks_and_has_opt_out(self):
        from hybrid.stream import BLOCKS, CONTEXTS, GRAPH_FRAMES
        for block in BLOCKS:
            for extra in CONTEXTS:
                original = Window(block, extra)
                win = Window(block, extra, short_pitch_tier="D")
                expected = 31 if block == 9600 else original.pitch_window
                self.assertEqual(win.pitch_window, expected)
                self.assertIn(win.pitch_graph_frames, GRAPH_FRAMES)
                self.assertEqual((win.decoded, win.phase_anchor, win.full),
                                 (original.decoded, original.phase_anchor, original.full))
        with patch.dict(os.environ, VC_HYBRID_SHORT_PITCH="0"):
            for tier in "dfg":
                self.assertEqual(runtime.tier_shape("f0", 9600, tier), (26880, None))

    def test_history_follows_tier_and_extra(self):
        for route in ("c-c-c", "o-o-o", "v1h-c-v1a", "r-o-r", "n-c-n"):
            for t, cap in zip("aedfg", (9960, 2960, 1600, 800, 400)):
                profile = f"mix-{route}-q{t}"
                r = runtime.Runtime("voice.onnx", ".", profile)
                self.assertEqual(r.history, cap * 48)
                self.assertEqual(r.info()["qualityTier"], t)
                self.assertEqual(Window(9600, history=r.history).decoded, 20 + min(296, cap // 10))
                self.assertEqual(runtime.tier_shape("rvc", 9600, t)[1], None if t == "g" else 60)
                self.assertEqual(r.short_pitch_tier, t.upper() if t in "dfg" else None)
                self.assertEqual(runtime.tier_shape("f0", 9600, t), (11520 if t in "dfg" else 26880, None))
                self.assertEqual(runtime.tier_shape("vec", 9600, t), (147840, None))
                r.close()
            self.assertEqual(runtime.Runtime("voice.onnx", ".", "mix-"+route).history, 19200)
        self.assertEqual(policy.ov_half("mix-v1h-c-v1a-qe"), {"vec"})

    def test_permissions_remain_per_stage(self):
        with patch.dict(os.environ, {"VC_HYBRID_POLICY": "111", "VC_HYBRID_VARIANT": "ort-only",
                                     "VC_HYBRID_ROCM": "1"}, clear=True), patch.object(rocm, "available", return_value=True):
            p = policy.Policy("ort")
            base = SimpleNamespace(engine=None, precision_supported=False, profile="ort")
            self.assertEqual(p.describe(base, 1)["qualityTiers"], list("aedfg"))
            self.assertTrue(p.permits(base, "mix-o-o-o-qe", shared=True))
            self.assertTrue(p.permits(base, "mix-r-r-r-qa"))
            self.assertFalse(p.permits(base, "mix-r-r-r-qa", shared=True))
            for bad in ("mix-n-o-o-qe", "mix-r-o-c-qg", "mix-o-o-o-qx", "mix-o-o-o-qa-qe", "ort-qe"):
                self.assertFalse(p.permits(base, bad))

    def test_static_ort_decoder_identity(self):
        p = Path(__file__)
        r = runtime.Runtime(p, ".", "mix-o-o-o-qe")
        r._waveform = 60
        self.assertNotEqual(r._key("rvc", p, 147840), r._key("rvc", p, 82560))
        self.assertEqual(r._key("vec", p, 147840), r._key("vec", p, 82560))

    @patch.dict(os.environ, VC_HYBRID_OV_GPU_POLYPHASE="0")
    def test_openvino_graph_identity_and_explicit_precision(self):
        p = Path(__file__)
        f, g = (runtime.Runtime(p, ".", "mix-v0h-v0h-v0h-q"+level) for level in "fg")
        self.assertNotEqual(f._key("f0", p, 26880), g._key("f0", p, 26880))
        self.assertEqual(f.ov_mixed, {"rvc": "d", "f0": "f"})
        self.assertEqual(runtime.Runtime(p, ".", "mix-v0a-v0a-v0a-qg").ov_mixed, {})
        with patch.object(runtime, "_compile_ov", side_effect=[ValueError(), ("ok", {})]) as build:
            _, info = runtime._openvino(None, "rvc", p, 82560, "GPU.0", half=True, mixed="d", waveform_frames=60)
            self.assertIn("tierFallback", info)
            self.assertEqual(build.call_args.args[4:], ("GPU.0", True, 60))

    def test_accelerator_exhausts_optimized_and_plain_tail_before_full_window(self):
        with patch.dict(os.environ, VC_HYBRID_OV_GPU_POLYPHASE="1"), patch.object(
                runtime, "_compile_ov", side_effect=[RuntimeError(), ValueError(), ("ok", {})]) as compiler:
            run, info = runtime._openvino(None, "rvc", "voice", 147840, "GPU.0", waveform_frames=60)
            self.assertEqual((run, info), ("ok", {"waveformFallback": "ValueError"}))
            calls = compiler.call_args_list
            self.assertEqual([c.args[4:7] for c in calls],
                             [("GPU.0", False, 60), ("GPU.0", False, 60), ("GPU.0", False, None)])
            self.assertTrue(calls[0].kwargs["polyphase"])
            self.assertNotIn("polyphase", calls[1].kwargs)

    @patch.dict(os.environ, VC_HYBRID_OV_GPU_POLYPHASE="0")
    def test_unsupported_tail_preserves_provider(self):
        for device in ("NPU", "CPU", "GPU.0"):
            with patch.object(runtime, "_compile_ov", side_effect=[ValueError(), ("ok", {})]) as compile:
                run, info = runtime._openvino(None, "rvc", "voice", 147840, device, waveform_frames=60)
                self.assertEqual((run, info), ("ok", {"waveformFallback": "ValueError"}))
                self.assertEqual([(c.args[4], c.args[-1]) for c in compile.call_args_list],
                                 [(device, 60), (device, None)])
        with patch.object(runtime, "_session", side_effect=[ValueError(), ("ok", {})]) as compile:
            _, info = runtime._ort("rvc", "voice", 147840, "ORT", None, waveform_frames=60)
            self.assertIn("waveformFallback", info)
            self.assertNotIn("waveformFrames", info)
            self.assertTrue(all(c.args[3] == "ORT" for c in compile.call_args_list))

    def test_rocm_static_transforms_and_fallback(self):
        for tier in "aedfg":
            for stage in policy.STAGES:
                with patch.object(runtime, "_ort", return_value=("run", {})) as build:
                    _, info = rocm.load_stage(runtime, stage, "voice", 9600, tier)
                    self.assertEqual(info["graphPrecision"], policy.PRECISION.get("cuda-all-"+tier, {}).get(stage, "a"))
                    self.assertEqual(build.call_args.kwargs["acceleration"], "static")
        with patch.object(runtime, "_ort", side_effect=[ValueError(), ("run", {})]) as build:
            _, info = rocm.load_stage(runtime, "rvc", "voice", 82560, "d", 60)
            self.assertEqual(info, {"graphPrecision": "a", "tierFallback": "ValueError"})
            self.assertTrue(all(c.args[3] == "ROCm" and c.kwargs["waveform_frames"] == 60
                                for c in build.call_args_list))
