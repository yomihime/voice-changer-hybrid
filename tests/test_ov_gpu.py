"""Provider and ordinal isolation, without requiring a display driver."""
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hybrid import ov_gpu, policy, runtime


class OpenVinoRoutes(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "VC_HYBRID_POLICY": "111", "VC_HYBRID_OV_GPU": "101",
            "VC_HYBRID_VARIANT": "ov-only", "VC_HYBRID_WARM_PROFILES": "",
        }, clear=True))
        self.modules = self.enterContext(patch.object(policy, "installed_runtimes", return_value=("openvino",)))
        self.base = SimpleNamespace(engine=object(), profile="cpu", precision_supported=False, routes={})

    def test_persistent_cache_is_private_optional_and_shape_specific(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        core = Mock()
        core.compile_model.return_value.get_property.return_value = True
        self.assertIsNone(ov_gpu.disk_cache())
        os.environ["VC_HYBRID_OV_CACHE_DIR"] = "relative"
        self.assertIsNone(ov_gpu.disk_cache())
        os.environ["VC_HYBRID_OV_CACHE_DIR"] = str(root)
        for frames in (9600, 5760, 9600):
            opts = {"PERFORMANCE_HINT": "LATENCY"}
            _, hit = ov_gpu.compile_cached(core, None, "GPU.0", opts, ("vec", frames), "dev")
            self.assertTrue(hit)
            self.assertNotIn("CACHE_DIR", opts)
        first, other, last = [Path(c.args[2]["CACHE_DIR"]) for c in core.compile_model.call_args_list]
        self.assertEqual(first, last)
        self.assertNotEqual(other, last)
        for folder in (first, other):
            (folder / "123.blob").write_bytes(b"abc")
            (folder / "other.bin").write_bytes(b"data")
        ov_gpu.prune(ov_gpu.disk_cache(), 3, keep=last)
        self.assertTrue((last / "123.blob").exists())
        self.assertFalse((other / "123.blob").exists())
        self.assertTrue((other / "other.bin").exists())
        core.compile_model.side_effect = [RuntimeError("cache unavailable"), "ok"]
        self.assertEqual(ov_gpu.compile_cached(core, None, "GPU.0", {}, ("vec",), "dev"), ("ok", None))
        core.compile_model.assert_called_with(None, "GPU.0", {})

    def test_gpu_binary_is_private_and_replaced_per_stage(self):
        import io
        cache = ov_gpu.CompiledCache()
        self.addCleanup(cache.close)
        core = Mock()
        key = ("rvc", "GPU.1", "slot", 9600, "h")
        compiled = Mock()
        compiled.export_model.return_value = io.BytesIO(b"decoder")
        cache.store(key, compiled)
        old = cache.entries["rvc"][1]
        for alternate in (("rvc", "GPU.0", "slot", 9600, "h"), (*key[:-1], None),
                          ("rvc", "GPU.1", "slot2", 9600, "h"), (*key[:3], 5760, "h")):
            self.assertIsNone(cache.load(alternate, core, "GPU.1", {}))
        core.import_model.assert_not_called()
        for _ in range(2):
            self.assertIs(cache.load(key, core, "GPU.1", {}), core.import_model.return_value)
            core.import_model.assert_called_with(b"decoder", "GPU.1", {})
        core.import_model.side_effect = RuntimeError("unsupported binary")
        self.assertIsNone(cache.load(key, core, "GPU.1", {}))
        replacement = (*key[:3], 5760, "h")
        cache.store(replacement, compiled)
        self.assertTrue(old.closed)
        current = cache.entries["rvc"][1]
        cache.close()
        self.assertTrue(current.closed)
        self.assertIsNone(cache.load(replacement, core, "GPU.1", {}))

    def test_gpu_cache_does_not_require_writable_storage(self):
        import io
        cache = ov_gpu.CompiledCache()
        self.addCleanup(cache.close)
        compiled = Mock()
        compiled.export_model.return_value = io.BytesIO(b"compiled")
        with patch.object(ov_gpu.tempfile, "TemporaryFile", side_effect=OSError("full")):
            cache.store(("vec",), compiled)
        compiled.export_model.side_effect = RuntimeError("no export")
        cache.store(("vec",), compiled)
        self.assertFalse(cache.entries)

    def test_devices_are_not_filtered_by_vendor(self):
        core = Mock(available_devices=["GPU.7", "CPU", "GPU.0", "GPU.3", "GPU.0.0", "GPU.16"])
        def prop(device, key):
            if device == "GPU.3":
                raise RuntimeError("not ready")
            if key == "FULL_DEVICE_NAME":
                return {"GPU.0": "Arc", "GPU.7": "NVIDIA"}[device]
            return ["FP32", "FP16"] if device == "GPU.0" else ["FP32"]
        core.get_property.side_effect = prop
        cards = ov_gpu.cards(core)
        self.assertEqual([c["id"] for c in cards], [0, 7])
        with patch.object(ov_gpu, "cards", return_value=cards):
            provider = policy.Policy("cpu")
        caps = provider.describe(self.base, 5)
        self.assertEqual(caps["openvinoDevices"], cards)
        self.assertEqual(caps["stageOptions"]["vec"], ["c", "v0a", "v0h", "v7a"])
        self.assertEqual(caps["stageOptions"]["f0"], ["c"])
        self.assertTrue(provider.permits(self.base, "mix-v0h-c-v7a"))
        for name in ("mix-v0h-v0a-v0h", "mix-v7h-c-c", "mix-v3a-c-c", "mix-v00a-c-c",
                     "mix-v0e-c-c", "mix-g0a-c-c", "mix-v16a-c-c"):
            self.assertFalse(provider.permits(self.base, name), name)

    def test_single_device_alias_and_precision(self):
        core = Mock(available_devices=["CPU", "GPU"])
        core.get_property.side_effect = lambda dev, key: "GPU X" if key == "FULL_DEVICE_NAME" else ["FP16"]
        self.assertEqual(ov_gpu.cards(core), [dict(id=0, name="GPU X", fp16=True, fp32=False)])
        core.available_devices.append("GPU.5")
        self.assertEqual([x["id"] for x in ov_gpu.cards(core)], [5])

    def test_phase_uses_the_model_clock_while_noise_uses_the_lane_clock(self):
        try:
            import openvino as ov
        except ImportError:
            self.skipTest("OpenVINO not installed")
        import numpy as np

        ops = ov.opset13
        for hop, wrong_hop in ((400, 480), (480, 400)):
            pitch = ops.parameter([1, 2], ov.Type.f32, name="pitchf")
            phase = ops.parameter([1, 1, 1], ov.Type.f32, name="phase")
            noise = ops.parameter([1, 960, 1], ov.Type.f32, name="excitation")
            for node in (pitch, phase, noise):
                node.output(0).get_tensor().set_names({node.friendly_name})
            signal = ops.reshape(pitch, np.array([1, 2, 1], np.int64), False)
            angle = ops.tile(ops.add(signal, phase), np.array([1, hop, 1], np.int64))
            raw = ops.slice(noise, *[np.array([i], np.int64) for i in (0, 2 * hop, 1, 1)])
            model = ov.Model([ops.add(ops.sin(angle), raw)], [pitch, phase, noise])
            with self.assertRaises(ValueError):
                ov_gpu.split_sine(model, ov, hop=wrong_hop)
            source, body = ov_gpu.split_sine(model, ov, hop=hop)
            self.assertEqual(list(source.output(0).shape), [1, 2 * hop, 1])
            self.assertEqual(list(body.input("sine_fp").shape), [1, 2 * hop, 1])
            self.assertEqual(list(body.input("excitation").shape), [1, 960, 1])

    def test_graph_equivalence(self):
        try:
            import openvino as ov
        except ImportError:
            self.skipTest("OpenVINO not installed")
        import numpy as np

        ops = ov.opset13
        rng = np.random.default_rng(32)
        for n in (20, 28):
            x = ops.parameter([1, 2, n, 2*n-1], np.float32)
            y = ops.constant(rng.normal(size=[1, 1, 2*n-1, 96]).astype(np.float32))
            product = ops.matmul(x, y, False, False, name="/enc_p/encoder/attn_layers.0/MatMul_3")
            pitch = ops.parameter([1, 1, n], np.float32)
            source = ops.interpolate(pitch, np.array([1, 1, 480], np.float32), "linear_onnx", "scales",
                                     coordinate_transformation_mode="align_corners")
            model = ov.Model([product, source], [x, pitch])
            data = [rng.normal(size=list(p.shape)).astype(np.float32) for p in model.inputs]
            core = ov.Core()
            cfg = {"INFERENCE_PRECISION_HINT": "f32"}
            ref = core.compile_model(model, "CPU", cfg)(data)
            self.assertEqual(ov_gpu.prepare_decoder(model, ov), 2)
            result = core.compile_model(model, "CPU", cfg)(data)
            for i in range(2):
                np.testing.assert_allclose(result[i], ref[i], rtol=1e-5, atol=1e-5)

    def test_disabled_policy_and_missing_runtime(self):
        with patch.object(ov_gpu, "cards") as discover:
            os.environ.pop("VC_HYBRID_OV_GPU")
            self.assertFalse(policy.Policy("cpu").permits(self.base, "mix-v0a-c-c"))
            os.environ["VC_HYBRID_OV_GPU"] = "111"
            self.modules.return_value = ("onnxruntime",)
            self.assertFalse(policy.Policy("ort").permits(self.base, "mix-v0a-o-o"))
            discover.assert_not_called()
            os.environ["VC_HYBRID_OV_GPU"] = "222"
            with self.assertRaises(ValueError):
                policy.Policy("ort")

    def test_cuda_and_ov_ordinals_are_independent(self):
        profile = "mix-v1h-o-g0a"
        self.assertEqual(policy.gpu_ids(profile), (0,))
        self.assertEqual(policy.gpu_ids("mix-v1a-c-v0h"), ())
        self.assertFalse(policy.uses_precision(profile))
        self.assertEqual(policy.ov_half(profile), {"vec"})
        self.assertEqual(policy.parse_mix(profile), (("GPU.1", "ORT", "CUDA"), {}, {"rvc": 0}))
        a, b = (runtime.Runtime(__file__, ".", "mix-v1" + level + "-c-c") for level in "ah")
        self.assertNotEqual(a._key("vec", a.paths["rvc"], 9600), b._key("vec", b.paths["rvc"], 9600))
        self.assertNotEqual(a._key("vec", a.paths["rvc"], 9600), a._key("vec", a.paths["rvc"], 5760))
