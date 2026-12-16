"""Small, self-contained ONNX fixtures. No CUDA provider or model files needed."""

from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from hybrid.precision import convert, supports_decoder


def model(inputs, output, nodes, weights=()):
    def port(name):
        return helper.make_tensor_value_info(name, T.FLOAT, [8])

    graph = helper.make_graph(nodes, "test", [port(x) for x in inputs], [port(output)], weights)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def decoder():
    node = helper.make_node
    return model(["pitchf", "phase", "feats", "noise", "excitation"], "audio", [
        node("Constant", [], ["axis"], value=numpy_helper.from_array(np.int64(0))),
        node("Mul", ["pitchf", "scale"], ["frequency"]),
        node("CumSum", ["frequency", "axis"], ["sum"]),
        node("CumSum", ["sum", "axis"], ["integral"]),
        node("Add", ["integral", "phase"], ["hybrid_phase"]),
        node("Sin", ["hybrid_phase"], ["sin"], name="/dec/m_source/l_sin_gen/Sin"),
        node("Add", ["sin", "feats"], ["audio"]),
    ], [numpy_helper.from_array(np.float32(0.15709), "scale")])


def pitch():
    blocks = (["mel", "encoder/bn"] + [f"encoder/layers.{i}" for i in range(5)]
              + ["intermediate/layers.0"] + [f"decoder/layers.{i}" for i in range(5)]
              + ["recurrent", "pitchf"])
    nodes = []
    previous = "waveform"
    for block in blocks:
        prefix = "/rmvpe/" if block in ("mel", "recurrent", "pitchf") else "/rmvpe/model/unet/"
        name = prefix + block + "/Add"
        weight = "bias" if block.startswith("intermediate") else "shared"
        nodes.append(helper.make_node("Add", [previous, weight], [block], name=name))
        previous = block
    return model(["waveform"], "pitchf", nodes, [
        numpy_helper.from_array(np.float32(.1), "shared"),
        numpy_helper.from_array(np.float32(.02), "bias"),
    ])


def types(data):
    onnx.checker.check_model(data, full_check=True)
    graph = onnx.shape_inference.infer_shapes(onnx.load_from_string(data)).graph
    values = [*graph.input, *graph.value_info, *graph.output]
    return {v.name: v.type.tensor_type.elem_type for v in values}


class PrecisionTest(unittest.TestCase):
    def test_untouched_stages_are_byte_identical(self):
        data = b"unchanged"
        for level, names in (("a", ["vec", "f0", "rvc"]), ("e", ["f0", "rvc"]), ("d", ["f0"])):
            for name in names:
                self.assertIs(convert(data, name, level), data)
        with self.assertRaises(ValueError):
            convert(data, "vec", "unknown")

    def test_decoder_probe_rejects_other_formats_and_does_not_cache(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.onnx"
        self.assertFalse(supports_decoder(path))
        path.write_bytes(b"bad")
        self.assertFalse(supports_decoder(path))
        graph = decoder()
        path.write_bytes(graph.SerializeToString())
        self.assertTrue(supports_decoder(path))
        self.assertEqual(path.read_bytes(), graph.SerializeToString())
        graph.graph.initializer[0].data_type = T.INT8
        path.write_bytes(graph.SerializeToString())
        self.assertFalse(supports_decoder(path))
        graph = decoder()
        graph.graph.node[3].op_type = "Add"
        path.write_bytes(graph.SerializeToString())
        self.assertFalse(supports_decoder(path))

    def test_sine_must_reach_audio_without_rounding_the_phase(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.onnx"
        graph = decoder()
        graph.graph.node[-1].input[0] = "phase"
        path.write_bytes(graph.SerializeToString())
        self.assertFalse(supports_decoder(path))
        graph = decoder()
        graph.graph.node[4].input[0] = "rounded"
        graph.graph.node.insert(4, helper.make_node("Cast", ["integral"], ["half"], to=T.FLOAT16))
        graph.graph.node.insert(5, helper.make_node("Cast", ["half"], ["rounded"], to=T.FLOAT))
        onnx.checker.check_model(graph, full_check=True)
        path.write_bytes(graph.SerializeToString())
        self.assertFalse(supports_decoder(path))

    @unittest.skipUnless(find_spec("onnxruntime"), "ORT conversion tools not installed")
    def test_phase_integrators_and_sine_stay_float_until_the_decoder(self):
        from onnx.reference import ReferenceEvaluator

        data = decoder().SerializeToString()
        for level in "dfg":
            out = convert(data, "rvc", level)
            dtypes = types(out)
            self.assertEqual(dtypes["audio"], T.FLOAT)
            self.assertEqual(dtypes["sin"], T.FLOAT16)
            converted = onnx.load_from_string(out)
            protected = [n for n in converted.graph.node if n.op_type in ("Sin", "CumSum")]
            self.assertEqual(len(protected), 3)
            for n in protected:
                self.assertEqual(dtypes[n.output[0]], T.FLOAT)
            feed = {v.name: np.zeros(8, np.float32) for v in converted.graph.input}
            feed["pitchf"][:] = 547.265
            expected = ReferenceEvaluator(data).run(None, feed)[0].astype(np.float16).astype(np.float32)
            np.testing.assert_array_equal(ReferenceEvaluator(out).run(None, feed)[0], expected)

    @unittest.skipUnless(find_spec("onnxruntime"), "ORT conversion tools not installed")
    def test_content_features_keep_public_ports(self):
        data = model(["audio"], "unit12", [
            helper.make_node("Relu", ["audio"], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["unit12"]),
        ]).SerializeToString()
        for level in "edfg":
            dtypes = types(convert(data, "vec", level))
            self.assertEqual(dtypes["audio"], T.FLOAT)
            self.assertEqual(dtypes["unit12"], T.FLOAT)
            self.assertEqual(dtypes["hidden"], T.FLOAT16)

    def test_f_and_g_only_convert_inner_unet_blocks(self):
        original = pitch()
        for level in "fg":
            data = convert(original.SerializeToString(), "f0", level)
            dtypes = types(data)
            for node in original.graph.node:
                label = node.output[0]
                inner = label.startswith("intermediate") or (
                    level == "g" and "layers" in label and label not in ("encoder/layers.0", "decoder/layers.4"))
                self.assertEqual(dtypes[label], T.FLOAT16 if inner else T.FLOAT, label)
            graph = onnx.load_from_string(data).graph
            self.assertEqual({w.name: w.data_type for w in graph.initializer},
                             {"shared": T.FLOAT, "bias": T.FLOAT16})
            self.assertEqual(sum(n.op_type == "Cast" for n in graph.node), 2 + (level == "g"))

    def test_unrecognized_pitch_graph_and_weight_overflow_fail(self):
        graph = pitch()
        graph.graph.node[7].name = "unrelated"
        with self.assertRaisesRegex(ValueError, "layout"):
            convert(graph.SerializeToString(), "f0", "f")
        graph = pitch()
        graph.graph.initializer[1].CopyFrom(numpy_helper.from_array(np.float32(70000), "bias"))
        with self.assertRaisesRegex(ValueError, "range"):
            convert(graph.SerializeToString(), "f0", "g")
