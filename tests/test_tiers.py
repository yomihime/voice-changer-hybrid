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
        self.enterContext(patch.object(runtime, "_stateless_onnx", return_value=True))
        self.compile = self.enterContext(patch.object(runtime, "_ort", side_effect=self.compile_graph))

    @staticmethod
    def compile_graph(name, path, frames, device, dll, *, acceleration, transform=None):
        inputs = {"vec": {"audio"}, "f0": {"waveform", "threshold"},
                  "rvc": {"feats", "pitch", "pitchf", "sid", "p_len", "noise", "excitation", "phase"}}
        return Mock(), dict(runtime="onnxruntime", device=device, inputs=inputs[name],
                            acceleration=acceleration, transform=transform)

    def build(self, tier, *sources, frames=9600):
        r = runtime.Runtime(self.root / "voice.onnx", self.root, tier)
        self.addCleanup(r.close)
        for source in sources:
            r.reuse_from(source, None)
        r.configure(frames)
        return r

    def test_only_identical_transformations_share_graphs(self):
        a = self.build("cuda-all")
        previous = a
        for suffix, reuse in (("e", [False, True, True]), ("d", [True, True, False]),
                              ("f", [True, False, True]), ("g", [True, False, True])):
            current = self.build("cuda-all-" + suffix, previous)
            self.assertEqual([previous._graphs[k] is current._graphs[k] for k in runtime.OUTPUTS], reuse)
            self.assertEqual(current.info()["precision"], suffix.upper())
            previous = current
        self.assertEqual(self.compile.call_count, 7)
        self.assertEqual(self.build("cuda-all", a, previous)._graphs, a._graphs)
        self.assertEqual(self.compile.call_count, 7)
        self.build("cuda-all-g", previous, frames=5760)
        self.assertEqual(self.compile.call_count, 10)

    def test_different_voice_must_qualify_even_when_decoder_is_unchanged(self):
        voice = self.build("cuda-all-e")
        with patch.object(precision, "supports_decoder", return_value=False) as probe:
            with self.assertRaisesRegex(ValueError, "Unsupported decoder"):
                voice.fork(self.root / "other.onnx")
            probe.assert_called_once()
            self.assertIs(voice.fork().decoder(), voice.decoder())
        self.assertEqual(self.compile.call_count, 3)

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
