"""Optional accelerator contract. No GPU or driver required."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hybrid import policy, rocm, runtime


class RocmTests(unittest.TestCase):
    def setUp(self):
        rocm.detect.cache_clear()
        self.addCleanup(rocm.detect.cache_clear)
        self.enterContext(patch.dict(os.environ, {
            "VC_HYBRID_POLICY": "111", "VC_HYBRID_ROCM": "1",
            "VC_HYBRID_VARIANT": "ort-only",
        }, clear=True))
        self.ort = Mock(__version__="test")
        self.enterContext(patch.dict(sys.modules, {"onnxruntime": self.ort}))
        self.ort.get_available_providers.return_value = [rocm.PROVIDER, "CPUExecutionProvider"]
        self.gpu = SimpleNamespace(ep_name=rocm.PROVIDER,
                                   device=SimpleNamespace(type=self.ort.OrtHardwareDeviceType.GPU))
        self.ort.get_ep_devices.return_value = [self.gpu]
        self.base = Mock(engine=None, profile="ort", precision_supported=False)

    def test_policy(self):
        self.assertEqual(policy.parse_mix("mix-r-o-r"), (("ROCm", "ORT", "ROCm"), {}, {}))
        for enabled, hardware in (("0", True), ("1", False), ("1", True)):
            os.environ["VC_HYBRID_ROCM"] = enabled
            with patch.object(rocm, "available", return_value=hardware) as detect:
                p = policy.Policy("ort")
            allowed = enabled == "1" and hardware
            self.assertEqual(detect.called, enabled == "1")
            self.assertEqual(p.initial, "ort")
            for profile in ("mix-r-o-r", "mix-r-r-r"):
                self.assertEqual(p.permits(self.base, profile), allowed)
                self.assertFalse(p.permits(self.base, profile, shared=True))
            self.assertFalse(p.permits(self.base, "mix-r0-o-r"))
            self.assertTrue(all(("r" in opts) == allowed for opts in
                                p.describe(self.base, 2)["stageOptions"].values()))

    def test_provider_alone_is_insufficient(self):
        self.ort.get_ep_devices.return_value = [SimpleNamespace(ep_name="CPUExecutionProvider")]
        self.assertFalse(rocm.available())
        with self.assertRaisesRegex(RuntimeError, "MIGraphX device"):
            runtime._ort("vec", "model", next(iter(runtime.GRAPH_FRAMES)), "ROCm", None)
        self.ort.InferenceSession.assert_not_called()

    def test_plugin_is_registered_once(self):
        self.ort.get_available_providers.return_value = ["CPUExecutionProvider"]
        self.ort.get_ep_devices.side_effect = [[], [], [self.gpu]]
        plugin = Mock()
        plugin.get_ep_names.return_value = ["migraphx"]
        plugin.get_library_paths.return_value = ["plugin.so"]
        with patch.dict(sys.modules, {"onnxruntime_ep_migraphx": plugin}):
            self.assertTrue(rocm.available())
            self.assertTrue(rocm.available())
        self.ort.register_execution_provider_library.assert_called_once_with("migraphx", "plugin.so")

    def test_cpu_or_failed_driver(self):
        self.gpu.device.type = self.ort.OrtHardwareDeviceType.CPU
        self.assertFalse(rocm.available())
        rocm.detect.cache_clear()
        self.ort.get_ep_devices.side_effect = OSError("driver missing")
        self.assertFalse(rocm.available())
        self.assertIn("driver missing", rocm.detect()[1])

    def test_disabled_means_no_probe(self):
        os.environ["VC_HYBRID_ROCM"] = "0"
        with self.assertRaises(RuntimeError):
            runtime.open_ort_session("vec", "model", "ROCm")
        self.ort.get_ep_devices.assert_not_called()

    def test_probe(self):
        import numpy as np
        session = Mock()
        session.run.side_effect = lambda outputs, feed: [feed["y"]]
        fake = Mock()
        fake.open_ort_session.return_value = session, {rocm.PROVIDER: 1}
        self.assertEqual(rocm.probe(fake)["assigned"][rocm.PROVIDER], 1)
        session.run.side_effect = lambda outputs, feed: [feed["x"]]
        with self.assertRaises(ValueError):
            rocm.probe(fake)
        fake._ort.return_value = lambda feed: np.array([feed["p_len"][0]]), {
            "assigned_nodes": {rocm.PROVIDER: 2}, "inputs": {"p_len": [1]}}
        self.assertEqual(rocm.probe(fake, "rvc", "model")["stage"], "rvc")

    def test_assignment_and_fallback(self):
        session = self.ort.InferenceSession.return_value
        session.get_providers.return_value = self.ort.get_available_providers.return_value
        session.get_inputs.return_value = [SimpleNamespace(name="audio", type="tensor(float)")]
        session.get_outputs.return_value = [SimpleNamespace(name="unit12")]
        group = Mock(ep_name="CPUExecutionProvider")
        group.get_nodes.return_value = [1, 2]
        session.get_provider_graph_assignment_info.return_value = [group]
        args = ("vec", "model", next(iter(runtime.GRAPH_FRAMES)), "ROCm", None)
        with self.assertRaisesRegex(RuntimeError, "No nodes assigned"):
            runtime._ort(*args)
        group.ep_name = rocm.PROVIDER
        _, meta = runtime._ort(*args)
        self.assertEqual(meta["assigned_nodes"], {rocm.PROVIDER: 2})
        self.assertEqual(meta["device"], "ROCm")
        self.assertIsNone(self.ort.InferenceSession.call_args.kwargs["providers"])
        self.ort.SessionOptions.return_value.add_provider_for_devices.assert_called_with([self.gpu], {})
        session.get_providers.return_value = ["CPUExecutionProvider"]
        with self.assertRaises(RuntimeError):
            runtime._ort(*args)
