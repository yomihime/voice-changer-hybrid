"""Cross-runtime rewrite and scheduling tests without accelerator hardware."""
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hybrid import ov_gpu, runtime


class Scheduling(unittest.TestCase):
    def test_same_device_and_mixed_fronts(self):
        with patch.dict(os.environ, {}, clear=True):
            rt = runtime.Runtime("model.onnx", ".")
            rt._stages = {k: dict(device="CPU", runtime="openvino") for k in ("vec", "f0")}
            with patch.object(runtime, "_available_cpus", return_value=12), patch.object(os, "cpu_count", return_value=12):
                self.assertEqual([runtime._cpu_threads(k) for k in ("vec", "f0", "rvc")], [6, 4, 6])
                self.assertTrue(rt.parallel_front)
            with patch.object(runtime, "_available_cpus", return_value=4):
                self.assertFalse(rt.parallel_front)
                rt._stages["vec"]["device"] = "GPU.0"
                self.assertTrue(rt.parallel_front)
                os.environ["VC_HYBRID_PARALLEL_FRONT"] = "0"
                self.assertFalse(rt.parallel_front)

    def test_cpu_affinity_limits_pools_and_parallel_front(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "_available_cpus", return_value=2):
            rt = runtime.Runtime("model.onnx", ".")
            rt._stages = {k: dict(device="CPU", runtime="openvino") for k in ("vec", "f0")}
            self.assertEqual([runtime._cpu_threads(k) for k in ("vec", "f0", "rvc")], [2, 2, 2])
            self.assertFalse(rt.parallel_front)
            os.environ["VC_HYBRID_PARALLEL_FRONT"] = "1"
            self.assertTrue(rt.parallel_front)

    def test_six_core_mask_preserves_decoder_capacity(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(os, "cpu_count", return_value=20), \
                patch.object(runtime, "_available_cpus", return_value=6):
            rt = runtime.Runtime("model.onnx", ".")
            rt._stages = {k: dict(device="CPU", runtime="openvino") for k in ("vec", "f0")}
            self.assertTrue(rt.parallel_front)
            self.assertEqual(runtime._cpu_threads("rvc"), 6)

    def test_only_ultra_enables_responsive_rms(self):
        for tier in "aedfg":
            rt = runtime.Runtime("model.onnx", ".", "mix-c-c-c-q" + tier)
            self.assertEqual(rt.responsive_rms, tier == "a")

    def test_local_decoder_trim_requires_full_guard_region(self):
        from hybrid.stream import Window
        with patch.dict(os.environ, {}, clear=True):
            rt = runtime.Runtime("model.onnx", ".", "mix-c-c-c-qg")
            rt.paths = dict.fromkeys(rt.paths, Path(__file__))
            with patch.object(rt, "_load"):
                for extra in (3000, 320, 160, 480):
                    w = Window(9600, extra=extra * 48, history=rt.history)
                    self.assertEqual(w.waveform, w.decoded)
                    rt.configure(w.graph_frames, w.decoder_graph_frames, w.pitch_graph_frames, w.waveform)
                    self.assertEqual(rt._waveform, 60 if extra >= 480 else None)
                os.environ["VC_HYBRID_TRIM_RESIDUALS"] = "0"
                rt.configure(w.graph_frames, w.decoder_graph_frames, w.pitch_graph_frames, w.waveform)
                self.assertIsNone(rt._waveform)

    def test_npu_identity_is_shape_specific(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "a.onnx"
            p.touch()
            key = runtime._graph_key("vec", "NPU", p, 9600)
            self.assertIsNotNone(key)
            self.assertNotEqual(key, runtime._graph_key("vec", "NPU", p, 5760))
            self.assertNotEqual(key, runtime._graph_key("vec", "CPU", p, 9600))


@unittest.skipUnless(find_spec("openvino"), "optional OpenVINO")
class Phase(unittest.TestCase):
    def test_phase_carries_across_tiles(self):
        import openvino as ov
        ops = ov.opset13
        x = ops.parameter([1, 3200, 1], np.float32)
        coarse = ops.cum_sum(x, np.int64(1))
        for axis, reverse, prefix, expected in [(1, True, "", 0), (0, False, "", 0),
                                                (1, False, "vc_fp32_", 1), (1, False, "", 1)]:
            scan = ops.cum_sum(x, np.int64(axis), reverse=reverse, name=prefix + "/dec/m_source/l_sin_gen/CumSum_1")
            graph = ov.Model([scan, coarse], [x])
            self.assertEqual(ov_gpu.tile_phase(graph, ov), expected)
            if expected:
                data = (np.arange(3200, dtype=np.float32) % 5 / 128).reshape(1, -1, 1)
                result = ov.Core().compile_model(graph, "CPU")([data])[0]
                np.testing.assert_array_equal(result, np.cumsum(data, axis=1))


@unittest.skipUnless(find_spec("onnx"), "optional ONNX")
class LocalFlow(unittest.TestCase):
    def fixture(self):
        from onnx import TensorProto as T, helper as h, numpy_helper
        def port(name, length):
            return h.make_tensor_value_info(name, T.FLOAT, [1, 1, length])

        latent, mask = "/Mul_2_output_0", "/enc_p/Cast_1_output_0"
        nodes = [h.make_node("Identity", ["x"], [latent]), h.make_node("Identity", ["m"], [mask])]
        y = latent
        for i in range(12):
            z = f"conv{i}"
            nodes.append(h.make_node("Conv", [y, "weights"], [z], name=f"/flow/{i}",
                                     kernel_shape=[5], strides=[1], pads=[2, 2], dilations=[1]))
            y = z
        last = "/flow/flows.0/Concat_output_0"
        nodes += [h.make_node("Mul", [y, mask], [last], name="/flow/mask"),
                  h.make_node("Mul", [last, mask], ["/Mul_3_output_0"])]
        w = numpy_helper.from_array(np.full((1, 1, 5), .2, np.float32), "weights")
        g = h.make_graph(nodes, "coupling", [port("x", 100), port("m", 100)], [port("/Mul_3_output_0", "t")], [w])
        return h.make_model(g, ir_version=9, opset_imports=[h.make_opsetid("", 17)])

    def test_unknown_graph_and_insufficient_history_keep_original(self):
        from hybrid.precision import _flow_tail
        for frames in (60, 76):
            model = self.fixture()
            if frames == 60:
                model.graph.node[4].op_type = "Unknown"
            original = model.SerializeToString()
            _flow_tail(model.graph, frames, 100)
            self.assertEqual(original, model.SerializeToString())

    @unittest.skipUnless(find_spec("onnxruntime"), "optional ORT")
    def test_exact_tail(self):
        import onnxruntime as ort
        from hybrid.precision import _flow_tail
        model = self.fixture()
        feed = {k: np.random.default_rng(i).normal(size=(1, 1, 100)).astype("f") for i, k in enumerate("xm")}

        def evaluate():
            session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            return session.run(None, feed)[0]

        full = evaluate()
        _flow_tail(model.graph, 60, 100)
        short = evaluate()
        self.assertEqual(short.shape[-1], 84)
        np.testing.assert_allclose(short[..., -60:], full[..., -60:], atol=1e-6)
