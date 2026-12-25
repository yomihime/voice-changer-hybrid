"""OpenVINO CPU calibration boundaries and reversible compilation."""
from collections import OrderedDict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from hybrid import ov_decoder as decoder, runtime


class DecoderTests(TestCase):
    def test_probes_are_reproducible_and_dont_use_global_rng(self):
        a, b = list(decoder._decoder_probes()), list(decoder._decoder_probes())
        self.assertEqual(len(a), 8)
        shapes = runtime.input_shapes("rvc", 24960, set(a[0]))
        for left, right in zip(a, b):
            for name, shape in shapes.items():
                self.assertEqual(tuple(shape), left[name].shape)
                np.testing.assert_array_equal(left[name], right[name])

    def test_wide_probes_and_shape_gate(self):
        for probe in decoder._decoder_probes(80):
            shapes = runtime.input_shapes("rvc", 72 * 480, set(probe))
            self.assertEqual({k: tuple(v) for k, v in shapes.items()}, {k: v.shape for k, v in probe.items()})
            self.assertEqual(probe["p_len"][0], 80)
        with self.assertRaises(ValueError):
            next(decoder._decoder_probes(76))
        with patch.dict(os.environ, {}, clear=True):
            for tier in "fg":
                rt = runtime.Runtime(Path("voice.onnx"), Path("."), "mix-c-c-c-q" + tier)
                rt._waveform = 80
                self.assertEqual(rt._decoder_int8("rvc", 72 * 480), tier == "g")
                self.assertFalse(rt._decoder_int8("rvc", 52 * 480))
                self.assertFalse(rt._decoder_int8("vec", 72 * 480))
                rt._waveform = 60
                self.assertFalse(rt._decoder_int8("rvc", 72 * 480))

    def test_only_g_and_eligible_cpu_graphs_share_quantized_session(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "_graph_key", return_value=("graph",)):
            for tier in "aedfg":
                rt = runtime.Runtime(Path("voice.onnx"), Path("."), "mix-c-c-c-q" + tier)
                rt._waveform = 60
                self.assertEqual("decoder-int8" in rt._key("rvc", rt.paths["rvc"], 24960), tier == "g")
            default = rt._key("rvc", rt.paths["rvc"], 24960)
            self.assertTrue(runtime._channel_plan())
            with patch.dict(os.environ, VC_HYBRID_OV_Q72="0"):
                self.assertFalse(runtime._channel_plan())
                self.assertNotEqual(default, rt._key("rvc", rt.paths["rvc"], 24960))
            self.assertFalse(rt._decoder_int8("rvc", 24480))
            rt._waveform = 40
            self.assertFalse(rt._decoder_int8("rvc", 24960))
            rt._waveform = 60
            with patch.dict(os.environ, VC_HYBRID_OV_CPU_PLAN="floatdecoder"):
                self.assertFalse(rt._decoder_int8("rvc", 24960))
                self.assertTrue(rt._deep_pitch("f0", Path("rmvpe.pt"), 11520))
            with patch.dict(os.environ, VC_HYBRID_TRIM_RESIDUALS="0"):
                self.assertFalse(rt._decoder_int8("rvc", 24960))
            rt.devices["vec"] = "GPU.0"
            self.assertFalse(rt._decoder_int8("rvc", 24960))

    def test_failed_calibration_reopens_float_graph_with_same_window(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
                runtime, "_compile_ov", side_effect=[ValueError("private path"), ("ok", {})]) as compiler:
            run, info = runtime._openvino(None, "rvc", "voice", 24960, "CPU",
                                          waveform_frames=60, decoder_int8=True)
            self.assertEqual((run, info), ("ok", {"decoderInt8Fallback": "ValueError"}))
            first, second = compiler.call_args_list
            self.assertEqual(first.args, second.args)
            self.assertEqual(second.kwargs, {"polyphase": True})

    def test_cached_ranges_are_checked_bound_to_model_and_optional(self):
        a, b = bytes(32), bytes([1]) * 32
        compute = Mock(return_value=np.ones(54, np.float32))
        with patch.object(decoder, "_recent", OrderedDict()), TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(decoder._limits(a, root, compute)[1], "probes")
            self.assertEqual(decoder._limits(a, root, compute)[1], "memory")
            decoder._recent.clear()
            self.assertEqual(decoder._limits(a, root, compute)[1], "disk")
            compute.assert_called_once()
            f = next(root.rglob("*.bin"))
            self.assertEqual(f.stat().st_size, 248)
            with self.assertRaises(ValueError):
                decoder._read(f, b)
            f.write_bytes(bytes(248))
            decoder._recent.clear()
            self.assertEqual(decoder._limits(a, root, compute)[1], "probes")
            with patch.object(decoder, "_write", side_effect=OSError()):
                self.assertEqual(decoder._limits(b, root, compute)[1], "probes")
            for k in range(36):
                decoder._limits(bytes([k]) * 32, None, compute)
            self.assertEqual(len(decoder._recent), 32)

    def test_experimental_npu_skips_sensitive_residuals(self):
        model = Mock()
        model.input.return_value.shape = (1, 60, 768)
        expected = list(range(60)) + list(range(68, 72))
        with patch.object(decoder, "_decoder_layers", return_value=list(range(72))), patch.object(
                decoder, "_calibrate_decoder", return_value=np.ones(64)) as measure, patch.object(
                decoder, "_apply_decoder_ranges") as apply:
            self.assertEqual(runtime._npu_decoder(None, model, None), 64)
            self.assertEqual(measure.call_args.args[2], expected)
            self.assertEqual(apply.call_args.args[0], expected)
            model.input.return_value.shape = (1, 52, 768)
            self.assertEqual(runtime._npu_decoder(None, model, None), 0)
            apply.assert_called_once()

    def test_channel_cache_has_separate_shape_and_integrity(self):
        key = b"C" * 32
        with patch.object(decoder, "_recent", OrderedDict()), TemporaryDirectory() as tmp:
            root = Path(tmp)
            peaks = np.linspace(.1, 3., decoder._CHANNELS, dtype=np.float32)
            get = Mock(return_value=peaks)
            decoder._limits(key, root, get, decoder._CHANNELS)
            decoder._recent.clear()
            restored, origin = decoder._limits(key, root, get, decoder._CHANNELS)
            self.assertEqual(origin, "disk")
            np.testing.assert_array_equal(restored, peaks)
            get.assert_called_once()
            path = next(root.rglob("*.bin"))
            with self.assertRaises(ValueError):
                decoder._read(path, key)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                decoder._read(path, key, decoder._CHANNELS)

    def test_unsupported_channel_plan_preserves_54_layer_path(self):
        with patch.object(runtime, "_compile_ov", side_effect=[RuntimeError(), ("ok", {})]) as compile_graph:
            run, info = runtime._openvino(None, "rvc", "voice", 24960, "CPU",
                                          waveform_frames=60, decoder_int8=72)
            self.assertEqual((run, info), ("ok", {"channelFallback": "RuntimeError"}))
            self.assertEqual(compile_graph.call_args_list[0].kwargs["decoder_int8"], 72)
            self.assertIs(compile_graph.call_args_list[1].kwargs["decoder_int8"], True)

    def test_accelerator_failure_keeps_precision_device_and_window(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(runtime._accelerator_plan("NPU"))
            self.assertTrue(runtime._accelerator_plan("GPU.1"))
            self.assertFalse(runtime._accelerator_plan("CUDA"))
            with patch.dict(os.environ, VC_HYBRID_OV_GPU_POLYPHASE="0", VC_HYBRID_EXPERIMENTAL_DECODER="1"):
                self.assertFalse(runtime._accelerator_plan("GPU.1"))
                self.assertTrue(runtime._accelerator_plan("NPU"))
            for level in ("d", None):
                with patch.object(runtime, "_compile_ov", side_effect=[ValueError(), ("ok", {})]) as compiler:
                    _, info = runtime._openvino(None, "rvc", "voice", 24960, "GPU.1",
                                                half=True, mixed=level, waveform_frames=60)
                    self.assertEqual(info["polyphaseFallback"], "ValueError")
                    first, retry = compiler.call_args_list
                    self.assertEqual(first.args[4:], ("GPU.1", True, 60, level))
                    self.assertTrue(first.kwargs["polyphase"])
                    self.assertEqual(retry.args[4:7], first.args[4:7])
                    self.assertNotIn("polyphase", retry.kwargs)

    def test_invalid_probes_do_not_enter_cache(self):
        with patch.object(decoder, "_recent", OrderedDict()):
            for bad in (np.ones(53), np.zeros(54), np.full(54, np.nan), np.full(54, np.inf)):
                with self.assertRaises(ValueError):
                    decoder._limits(bytes(32), None, lambda: bad)
            self.assertFalse(decoder._recent)

    @skipUnless(os.getenv("VC_TEST_RVC_ONNX"), "Requires a 48 kHz RVC v2 export and OpenVINO")
    def test_compiled_decoder_reuses_calibration(self):
        import openvino as ov
        core = ov.Core()
        path = Path(os.environ["VC_TEST_RVC_ONNX"])
        with patch.object(decoder, "_recent", OrderedDict()), patch.dict(os.environ, {}, clear=True):
            for frames, origin, plan in ((60, "probes", True), (80, "probes", True),
                                         (60, "memory", True), (80, "memory", True),
                                         (60, "probes", 72), (80, "probes", 72),
                                         (60, "memory", 72)):
                run, info = runtime._openvino(core, "rvc", path, (frames - 8) * 480, "CPU",
                                              waveform_frames=frames, decoder_int8=plan)
                self.assertEqual(info.get("decoderInt8"), 72 if plan == 72 else 54, info)
                self.assertEqual(info["decoderCalibration"], origin)
                self.assertTrue(info["polyphase"])
                pcm = run(next(decoder._decoder_probes(frames)))
                self.assertEqual(pcm.size, frames * 480)
                self.assertTrue(np.isfinite(pcm).all())
                del run
