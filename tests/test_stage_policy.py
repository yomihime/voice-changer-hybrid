"""Validate GPU ordinals, stage-specific transforms and permissions without CUDA."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hybrid import policy, scheduling


class StageOptions(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VC_HYBRID_POLICY="333", VC_HYBRID_VARIANT="cuda",
                                     VC_HYBRID_ACCEL="graph", VC_HYBRID_WARM_PROFILES=""))
        self.enterContext(patch.object(policy, "installed_runtimes", return_value=("openvino", "onnxruntime")))
        self.enterContext(patch.object(policy, "cuda_available", return_value=True))
        self.cards = [{"id": i, "name": "GPU"} for i in range(2)]
        self.enterContext(patch.object(policy, "cuda_devices", return_value=self.cards))
        self.base = SimpleNamespace(engine=object(), precision_supported=True, profile="cpu", routes={})

    def test_standalone_presets_and_driver_gate(self):
        os.environ.update(VC_HYBRID_VARIANT="rtx-only", VC_CHECK_RVC_IMPORTS="0")
        policy.installed_runtimes.return_value = ("tensorrt_rtx_bindings",)
        probe = self.enterContext(patch.object(policy, "standalone_devices", return_value=[]))
        with self.assertRaisesRegex(ValueError, "compatible RTX"):
            policy.Policy("cuda-all")
        for ordinal in (0, 1):
            probe.return_value = [dict(id=ordinal, name="RTX", rtx=True)]
            p = policy.Policy("cuda-all")
            self.assertEqual(p.runtimes, ("rtx",))
            self.assertEqual(len(p.profiles), 5)
            voice = SimpleNamespace(metadata={"samplingRate": 48000, "f0": True})
            for name in p.profiles:
                self.assertEqual(p.compatible(voice, name), "rtx")
                self.assertEqual(policy.gpu_ids(name), (ordinal,))
                with self.assertRaises(ValueError):
                    p.compatible(voice, name, "torch")
            for rate in (32000, 40000):
                self.assertEqual(p.compatible(SimpleNamespace(metadata=voice.metadata | dict(samplingRate=rate)), p.initial), "rtx")
            for bad in (dict(f0=False), dict(samplingRate=44100)):
                with self.assertRaises(ValueError):
                    p.compatible(SimpleNamespace(metadata=voice.metadata | bad), p.initial)
        os.environ["VC_HYBRID_POLICY"] = "313"
        with self.assertRaises(ValueError):
            policy.Policy("cuda-all")

    def test_round_trip(self):
        p = policy.Policy("cpu")
        name = "mix-g1e-g0f-g1d"
        self.assertEqual(policy.parse_mix(name), (("CUDA",) * 3, {"vec": "e", "f0": "f", "rvc": "d"},
                                                   {"vec": 1, "f0": 0, "rvc": 1}))
        self.assertTrue(p.permits(self.base, name))
        self.base.profile = name
        self.assertEqual(p.describe(self.base, 5)["defaultProfile"], name)
        self.assertEqual(p.describe(self.base, 5)["cudaDevices"], self.cards)
        self.assertEqual(policy.gpu_ids(name), (0, 1))
        self.assertEqual(policy.gpu_ids("mix-g1a-c-o"), (1,))
        for bad in ("mix-c-c-g2a", "mix-o-c-g16a", "mix-g00a-o-c", "mix-g0f-g0e-g0d",
                    "mix-g0a-o-g0e", "mix-g1e-c-n", "mix-c-c-c\n", "mix-o-", "mix-g0a-c-o-c"):
            self.assertFalse(p.permits(self.base, bad), bad)

    def test_mixed_device_mask_keeps_both_stage_providers(self):
        os.environ.update(VC_HYBRID_POLICY="212", VC_HYBRID_OV_GPU="000")
        p = policy.Policy("cuda-vec")
        self.assertEqual(p.describe(self.base, 5)["runtimes"], ["ort", "ov"])
        self.assertEqual(p.compatible(self.base, "cuda-vec"), "mixed")
        self.assertFalse(p.permits(self.base, "cpu"))

    def test_model_gates_and_mask(self):
        os.environ.update(VC_HYBRID_POLICY="213", VC_HYBRID_WARM_PROFILES="mix-g1e-c-g0d")
        p = policy.Policy("cpu")
        self.assertTrue(p.permits(self.base, "mix-g1e-c-g0d"))
        self.assertFalse(p.permits(self.base, "mix-c-o-c"))
        self.assertFalse(p.permits(self.base, "mix-g1a-g0a-o"))
        self.base.precision_supported = False
        self.assertEqual(p.describe(self.base, 0)["stageOptions"],
                         dict(vec=["g0a", "g1a"], f0=["c", "o"], rvc=["c", "o", "g0a", "g1a"]))
        self.assertFalse(p.permits(self.base, "mix-g1e-c-g0d"))
        os.environ["VC_HYBRID_ACCEL"] = "off"
        with self.assertRaises(ValueError):
            policy.Policy("cpu")
        os.environ["VC_HYBRID_WARM_PROFILES"] = ""
        plain = policy.Policy("cpu")
        self.base.precision_supported = True
        self.assertFalse(plain.permits(self.base, "mix-g1e-c-g0d"))
        self.assertTrue(plain.permits(self.base, "mix-g1a-o-g0a"))

    def test_live_summary_and_default_admission_use_different_cards(self):
        from hybrid.transport import Transport
        t = Transport.__new__(Transport)
        t.runtime = SimpleNamespace(profile="cpu", parallel="", policy=SimpleNamespace(enabled=True))
        t.scheduler = Mock()
        t.scheduler.snapshot.side_effect = lambda lanes, mode, **kw: dict(
            mode=mode, reason="shared_vram" if kw["monitor_cuda"] == (1,) else "")
        t.lanes = {"0": SimpleNamespace(runtime=SimpleNamespace(profile="mix-g1e-o-g1d"))}
        self.assertEqual(t.monitored_cards(), (1,))
        self.assertEqual(t.pool_status(), dict(mode="threads", reason=""))
        self.assertEqual(t.pool_status(profile="mix-g1a-o-c")["reason"], "shared_vram")
        self.assertEqual(t.pool_status(profile="cuda-all")["reason"], "")

    def test_sensors_use_only_selected_ordinals(self):
        sensor = scheduling.Resources()
        sensor.gpus = {0: 100, 1: 200}
        sensor.nvml = Mock()
        def memory(handle, buffer):
            buffer._obj[1] = handle << 20
            return 0
        def utilization(handle, buffer):
            buffer._obj[0] = handle // 4
            return 0
        sensor.nvml.nvmlDeviceGetMemoryInfo.side_effect = memory
        sensor.nvml.nvmlDeviceGetUtilizationRates.side_effect = utilization
        result = {}
        sensor._measure_cards((1,), result)
        self.assertEqual(result, {"gpu_percent": 50, "vram_free_mib": 200})
        sensor._measure_cards((0, 1), result)
        self.assertEqual(result, {"gpu_percent": 50, "vram_free_mib": 100})

    def test_admission_never_reuses_other_card_free_memory(self):
        scheduler = scheduling.Scheduler()
        scheduler.sensors.read = Mock(side_effect=[
            dict(cpu_percent=0, memory_free_mib=3000, vram_free_mib=700),
            dict(cpu_percent=0, memory_free_mib=3000, vram_free_mib=320)])
        self.assertEqual(scheduler.snapshot({}, "threads", monitor_cuda=(0,))["reason"], "")
        self.assertEqual(scheduler.snapshot({}, "threads", monitor_cuda=(1,))["reason"], "shared_vram")
