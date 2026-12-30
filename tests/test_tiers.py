"""Profile negotiation, admission and graph identity without CUDA hardware."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from hybrid import policy, precision, runtime


class PrecisionRoutes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("content_vec_500", "rmvpe", "voice", "other"):
            (self.root / (name + ".onnx")).write_bytes(b"local")
        self.enterContext(patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_POLICY="333",
                                     VC_HYBRID_VARIANT="cuda-only", VC_HYBRID_WARM_PROFILES=""))
        self.enterContext(patch.object(runtime, "_ort_source", side_effect=lambda _, p: (p, True)))
        os.environ.pop("VC_HYBRID_DECODER_TF32", None)
        self.compile = self.enterContext(patch.object(runtime, "_ort", side_effect=self.compile_graph))

    @staticmethod
    def compile_graph(name, path, frames, device, dll, *, acceleration, transform=None, ultra=False,
                      waveform_frames=None):
        inputs = {"vec": {"audio"}, "f0": {"waveform", "threshold"},
                  "rvc": {"feats", "pitch", "pitchf", "sid", "p_len", "noise", "excitation", "phase"}}
        return Mock(), dict(runtime="onnxruntime", device=device, inputs=inputs[name],
                            acceleration=acceleration, transform=transform, disableTF32=ultra,
                            waveformFrames=waveform_frames)

    def test_waveform_length_is_part_of_decoder_identity_only(self):
        with patch.dict(os.environ, VC_HYBRID_WAVEFORM_TAIL="1"):
            a = self.build("cuda-all-e")
            a.configure(76800, 76800, 26880, 60)
            b = a.fork()
            self.addCleanup(b.close)
            self.assertEqual(b.waveform_frames, 60)
            self.assertIs(a.decoder(), b.decoder())
            b.reuse_from(a, None)
            b.configure(76800, 76800, 26880, 80)
            self.assertEqual(b.waveform_frames, 80)
            self.assertIsNot(a.decoder(), b.decoder())
            self.assertIs(a._graphs["vec"], b._graphs["vec"])
            self.assertIs(a._graphs["f0"], b._graphs["f0"])
            with patch.dict(os.environ, VC_HYBRID_WAVEFORM_TAIL="0"):
                b.configure(76800, 76800, 26880, 80)
                self.assertIsNone(b.waveform_frames)

    def build(self, tier, *sources, frames=9600):
        r = runtime.Runtime(self.root / "voice.onnx", self.root, tier)
        self.addCleanup(r.close)
        for source in sources:
            r.reuse_from(source, None)
        r.configure(frames)
        return r

    def test_only_identical_transformations_share_graphs(self):
        a = self.build("cuda-all")
        self.assertTrue(a.info()["stages"]["rvc"]["disableTF32"])
        previous = a
        # A and E share pitch only. E allows TF32 on its FP32 decoder.
        for suffix, reuse in (("e", [False, True, False]), ("d", [True, True, False]),
                              ("f", [True, False, True]), ("g", [True, False, True])):
            current = self.build("cuda-all-" + suffix, previous)
            self.assertEqual([previous._graphs[k] is current._graphs[k] for k in runtime.OUTPUTS], reuse)
            self.assertEqual(current.info()["precision"], suffix.upper())
            previous = current
        self.assertEqual(self.compile.call_count, 8)
        self.assertEqual(self.build("cuda-all", a, previous)._graphs, a._graphs)
        self.assertEqual(self.compile.call_count, 8)
        self.build("cuda-all-g", previous, frames=5760)
        self.assertEqual(self.compile.call_count, 11)

    def test_different_voice_must_qualify_even_when_decoder_is_unchanged(self):
        voice = self.build("cuda-all-e")
        with patch.object(precision, "supports_decoder", return_value=False) as probe:
            with self.assertRaisesRegex(ValueError, "Unsupported decoder"):
                voice.fork(self.root / "other.onnx")
            probe.assert_called_once()
            self.assertIs(voice.fork().decoder(), voice.decoder())
        self.assertEqual(self.compile.call_count, 3)

    def test_decoder_history_tracks_extra_and_same_card_presets(self):
        from hybrid.stream import BLOCKS, CONTEXTS, GRAPH_FRAMES, Window
        for suffix, stages, limit in [("", "aaa", 9960), ("-e", "eaa", 2960),
                                      ("-d", "ead", 1600), ("-f", "efd", 800), ("-g", "egd", 400)]:
            for profile in ("cuda-all" + suffix, "mix-" + "-".join("g2" + t for t in stages)):
                rt = runtime.Runtime(self.root / "voice.onnx", self.root, profile)
                self.assertEqual(rt.history, limit * 48)
                self.assertEqual(rt.index_tier, suffix[-1].upper() if suffix else "A")
                for block in BLOCKS:
                    for extra in CONTEXTS:
                        w = Window(block, extra, min(block, 4080), rt.history)
                        self.assertIn(w.decoder_graph_frames, GRAPH_FRAMES)
                        self.assertEqual((w.decoded - w.hop) * 10, min(extra // 48 - 40, limit))
                        self.assertLessEqual(w.decoded + 3, w.pitch_window + 1 + 996)
        for profile in ("cpu", "mix-g1a-g0a-g1a", "mix-g1e-c-g1d"):
            self.assertEqual(runtime.Runtime(self.root / "voice.onnx", self.root, profile).history, 400 * 48)

    def test_no_silent_precision_or_device_fallback(self):
        self.compile.side_effect = RuntimeError("capture failed")
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            self.build("cuda-all-g")
        self.assertEqual(self.compile.call_count, 1)
        for options in (dict(devices={"f0": "ORT"}), dict(fallback="cpu")):
            with self.assertRaises(ValueError):
                runtime.Runtime("model", self.root, "cuda-all-d", **options)
        os.environ["VC_HYBRID_ACCEL"] = "off"
        with self.assertRaises(ValueError):
            self.build("cuda-all-f")

    def test_advertise_only_compatible_models_and_policy(self):
        self.enterContext(patch.object(policy, "installed_runtimes", return_value=("onnxruntime",)))
        gpu = self.enterContext(patch.object(policy, "cuda_available", return_value=True))
        base = Mock(profile="ort", precision_supported=True, routes={})
        p = policy.Policy("ort")
        self.assertEqual(set(p.describe(base, 5)["sharedProfiles"]), {"ort", "cuda-all", *policy.PRECISION})
        base.precision_supported = False
        self.assertEqual(p.available(base), ("cuda-all", "ort"))
        base.precision_supported = True
        base.engine = None
        self.assertFalse(set(p.available(base)).intersection(policy.PRECISION))
        os.environ["VC_HYBRID_ACCEL"] = "off"
        self.assertFalse(set(policy.Policy("ort").profiles).intersection(policy.PRECISION))
        os.environ.update(VC_HYBRID_ACCEL="graph", VC_HYBRID_POLICY="313")
        self.assertEqual(policy.Policy("ort").profiles, ("ort",))
        os.environ["VC_HYBRID_POLICY"] = "333"
        gpu.return_value = False
        self.assertEqual(policy.Policy("ort").profiles, ("ort",))
