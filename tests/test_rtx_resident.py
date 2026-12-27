"""Standalone RTX weight layout and RMVPE reconstruction without a GPU."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from hybrid import rtx, rtx_native, rtx_pitch


class Layout(TestCase):
    def test_immutable_bindings_released_with_last_lease(self):
        from unittest.mock import Mock

        def driver(op, *args):
            if op == "cuMemAlloc_v2":
                args[0]._obj.value = 4096

        device = Mock()
        device.call.side_effect = driver
        bank = rtx_native._Resident()
        data = {"one": np.ones(3, np.float16), "two": np.ones(5, np.float16)}
        first = bank.lease(device, b"a", data)
        second = bank.lease(device, b"a", data)
        with first as a:
            with second as b:
                self.assertIs(a, b)
                self.assertEqual(b["two"].value - b["one"].value, 256)
            self.assertTrue(bank.entries)
        self.assertFalse(bank.entries)
        self.assertEqual([c.args[0] for c in device.call.call_args_list],
                         ["cuMemAlloc_v2", "cuMemcpyHtoD_v2", "cuMemcpyHtoD_v2",
                          "cuStreamSynchronize", "cuMemFree_v2"])

    def test_lazy_projection_upload_is_not_kept_in_host_ram(self):
        from unittest.mock import Mock, patch
        from weakref import ref
        import gc

        def driver(op, *args):
            if op == "cuMemAlloc_v2":
                args[0]._obj.value = 4096

        uploads = []

        def load(path):
            tensor = np.ones(4, np.float16)
            uploads.append(ref(tensor))
            return {"one": tensor}

        device = Mock()
        device.call.side_effect = driver
        bank = rtx_native._Resident()
        layout = {"one": np.ones(4, np.float16)}
        with patch.object(rtx_native, "_projections", side_effect=load):
            with bank.lease(device, b"a", layout, projections="weights") as first:
                with bank.lease(device, b"a", layout, projections="weights") as second:
                    gc.collect()
                    self.assertIs(first, second)
                    self.assertEqual(len(uploads), 1)
                    self.assertIsNone(uploads[0]())

    def test_failed_upload_is_never_shared(self):
        from unittest.mock import Mock

        device = Mock()
        def driver(op, *args):
            if op == "cuMemAlloc_v2":
                args[0]._obj.value = 4096
            if op == "cuStreamSynchronize":
                raise RuntimeError("upload failed")

        device.call.side_effect = driver
        bank = rtx_native._Resident()
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            with bank.lease(device, b"a", {"weight": np.ones(3, np.float16)}):
                self.fail("leased incomplete bindings")
        self.assertFalse(bank.entries)
        self.assertEqual(device.call.call_args.args[0], "cuMemFree_v2")

    def test_offsets_are_aligned_and_disjoint(self):
        offsets, capacity = rtx_native._offsets({"a": 1, "b": 256, "c": 257, "d": 8})
        self.assertEqual(offsets, {"a": 0, "b": 256, "c": 512, "d": 1024})
        self.assertEqual(capacity, 1280)


@skipUnless(find_spec("onnx"), "ONNX required to construct graphs")
class ResidentProjection(TestCase):
    def test_deferred_expansion_preserves_fp32_activations(self):
        import onnx
        from onnx import helper, TensorProto
        from onnx.reference import ReferenceEvaluator

        value = helper.make_tensor_value_info
        graph = helper.make_graph([], "projection", [
            value("x", TensorProto.FLOAT, [1, 3, 2]),
            value("w", TensorProto.FLOAT16, [2, 3]),
        ], [value("y", TensorProto.FLOAT, [1, 3, 3])])
        rtx._expand_projection(graph, "x", "w", "expanded")
        graph.node.append(helper.make_node("MatMul", ["x", "expanded"], ["y"]))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        onnx.checker.check_model(model)
        runner = ReferenceEvaluator(model)
        w = np.array([[1, 0, -2], [0, 1, .5]], np.float16)
        for first in (0., -.137, 1.0001):
            x = np.array([[[first, .00123], [.2, 1.005], [-.39, .89]]], np.float32)
            result, = runner.run(None, {"x": x, "w": w})
            np.testing.assert_array_equal(result, x @ w.astype(np.float32))
            self.assertFalse(np.array_equal(result, x.astype(np.float16) @ w))


@skipUnless(find_spec("onnx"), "ONNX required to construct graphs")
class ResidentPitch(TestCase):
    def setUp(self):
        import onnx
        from onnx import helper, numpy_helper, TensorProto

        kernel = np.arange(-9, 9, dtype=np.float16).reshape(2, 1, 3, 3)
        scale = np.array([0.21234, -0.4], dtype=np.float32).reshape(2, 1, 1, 1)
        self.params = [("source", kernel, scale)]
        self.value = kernel * scale
        output = helper.make_tensor_value_info("y", TensorProto.FLOAT, kernel.shape)
        tensor = numpy_helper.from_array(self.value, "weight")
        node = helper.make_node("Identity", ["weight"], ["y"])
        graph = helper.make_graph([node], "test", [], [output], [tensor])
        self.model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        onnx.checker.check_model(self.model)

    def test_reconstruction(self):
        import onnx
        from onnx.reference import ReferenceEvaluator

        graph = self.model.graph
        rtx_pitch._unfold(graph, list(graph.initializer), self.params)
        onnx.checker.check_model(self.model)
        self.assertEqual([t.name for t in graph.initializer], ["source_scale"])
        self.assertEqual([n.op_type for n in graph.node], ["Cast", "Mul", "Identity"])
        result, = ReferenceEvaluator(self.model).run(None, {"source": self.params[0][1]})
        np.testing.assert_array_equal(result, self.value)

    def test_reject_changed_layout_and_scale(self):
        graph = self.model.graph
        with self.assertRaisesRegex(ValueError, "count"):
            rtx_pitch._unfold(graph, [], self.params)
        self.params[0][2].fill(1)
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            rtx_pitch._unfold(graph, list(graph.initializer), self.params)
