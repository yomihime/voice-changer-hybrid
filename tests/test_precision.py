"""Small, self-contained ONNX fixtures. No CUDA provider or model files needed."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

from hybrid.precision import convert, supports_decoder, phase64, waveform_tail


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


def old_export():
    """Original five-input VC_CLIENT signature, including the two phase integrals."""
    node, port = helper.make_node, helper.make_tensor_value_info
    prefix = "/dec/m_source/l_sin_gen/"
    graph = decoder()
    g = graph.graph
    del g.input[:]
    g.input.extend([port("feats", T.FLOAT, [1, "t", 768]), port("p_len", T.INT64, [1]),
                    port("sid", T.INT64, [1]), port("pitch", T.INT64, [1, "t"]),
                    port("pitchf", T.FLOAT, [1, "t"])])
    del g.node[4:]
    del g.output[:]
    g.output.append(port("audio", T.FLOAT, []))
    g.node.extend([
        node("RandomNormalLike", ["feats"], ["z"], name="/RandomNormalLike"),
        node("RandomNormalLike", ["pitchf"], ["e"], name=prefix + "RandomNormalLike"),
        node("RandomUniformLike", ["pitchf"], ["p0"], name=prefix + "RandomUniformLike"),
        node("Add", ["integral", "p0"], ["start"]),
        node("Sin", ["start"], ["s"], name=prefix + "Sin"),
        *(node("ReduceL2", [x], [x + "_norm"], keepdims=0) for x in ("z", "e", "s")),
        node("Add", ["s_norm", "z_norm"], ["osc"]),
        node("Add", ["osc", "e_norm"], ["audio"]),
    ])
    helper.set_model_props(graph, {"metadata": json.dumps(dict(samplingRate=48000, embChannels=768, f0=True))})
    return graph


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


def synthesis_graph(frames, hop, rng):
    """Tiny generator retaining the exporter's shape and alignment operations."""
    node = helper.make_node
    nodes, weights = [], []
    def literal(key, number):
        nodes.append(node("Constant", [], [key], value=numpy_helper.from_array(np.array(number, np.int64))))
        return key

    def weight(key, width):
        data = rng.standard_normal((1, 1, width), dtype=np.float32) / width
        weights.append(numpy_helper.from_array(data, key))
        return key

    latent, noise = "/Mul_3_output_0", "/dec/Transpose_output_0"
    x = latent if hop == 480 else "pre"
    for i, (stride, down) in enumerate(zip((hop // 40, 10, 2, 2), (40, 4, 2, 1))):
        up = f"/dec/ups.{i}/ConvTranspose"
        side = f"/dec/noise_convs.{i}/Conv"
        clip = "/dec/Slice" + (f"_{i}" if i else "")
        a, b, c = [key + "_output_0" for key in (up, side, clip)]
        width = 2 * down if down > 1 else 1
        kernel = 16 if hop == 400 and i < 2 else stride * 2
        nodes.extend([
            node("ConvTranspose", [x, weight(up, kernel)], [a], name=up, strides=[stride],
                 pads=[(kernel-stride)//2]*2, kernel_shape=[kernel], dilations=[1]),
            node("Conv", [noise, weight(side, width)], [b], name=side, strides=[down],
                 pads=[down//2]*2, kernel_shape=[width], dilations=[1]),
            node("Shape", [b], [side+"_shape"]),
            node("Gather", [side+"_shape", literal(side+"_idx", 2)], [side+"_end"])])
        args = [a]
        for key, value in (("start", 0), ("end", None), ("axis", 2), ("step", 1)):
            item = side+"_end" if value is None else literal(clip+key, value)
            args.append(item+"_arg")
            nodes.append(node("Unsqueeze", [item, literal(item+"_axes", [0])], [args[-1]]))
        x = f"x{i}"
        nodes.extend([node("Slice", args, [c], name=clip),
                      node("Add", [c, b], [x], name=f"/dec/Add_{1+3*i}")])
    nodes.extend([node("Gather", [x, literal("zero", 0)], ["flat"]),
                  node("Gather", ["flat", "zero"], ["audio"])])
    if hop == 400:
        m = decoder()
        m.ir_version = 9
        m.metadata_props.add(key="metadata", value='{"samplingRate":40000}')
        g = m.graph
        del g.node[-1]
        for port in g.input:
            shape = {"feats": [1, frames, 1], "pitchf": [1, 1, frames*hop]}.get(port.name, [1])
            port.CopyFrom(helper.make_tensor_value_info(port.name, T.FLOAT, shape))
        g.node.extend([node("Transpose", ["feats"], [latent], perm=[0, 2, 1]),
                       node("Identity", ["sin"], ["vc_excitation_grid"]),
                       node("Identity", ["vc_excitation_grid"], [noise]),
                       node("Conv", [latent, weight("pre_w", 7)], ["pre"], name="/dec/conv_pre/Conv",
                            kernel_shape=[7], pads=[3, 3], strides=[1])])
        g.node.extend(nodes)
        g.initializer.extend(weights)
        g.output[0].CopyFrom(helper.make_tensor_value_info("audio", T.FLOAT, [frames*hop]))
    else:
        graph = helper.make_graph(nodes, "tail", [
            helper.make_tensor_value_info(k, T.FLOAT, [1, 1, n])
            for k, n in ((latent, frames), (noise, frames*hop))],
            [helper.make_tensor_value_info("audio", T.FLOAT, [frames*hop])], weights)
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    inputs = {p.name: rng.standard_normal([d.dim_value for d in p.type.tensor_type.shape.dim],
                                          dtype=np.float32) for p in m.graph.input}
    return m, inputs


class PrecisionTest(unittest.TestCase):
    def test_rtx_half_convolutions_keep_phase_and_residuals_in_float(self):
        from hybrid.precision import rtx_decoder

        net = decoder()
        with self.assertRaises(ValueError):
            rtx_decoder(net.SerializeToString())
        for port in (*net.graph.input, *net.graph.output):
            port.CopyFrom(helper.make_tensor_value_info(port.name, T.FLOAT, [1, 1, 8]))
        nodes = net.graph.node
        nodes[-1].input[1] = "wet"
        nodes.insert(len(nodes) - 1, helper.make_node("Conv", ["feats", "weight"], ["flow"], name="/flow/conv"))
        nodes.insert(len(nodes) - 1, helper.make_node("ConvTranspose", ["flow", "weight"], ["wet"], name="/dec/up"))
        net.graph.initializer.append(numpy_helper.from_array(np.ones((1, 1, 1), np.float32), "weight"))
        converted = rtx_decoder(net.SerializeToString())
        precisions = types(converted)
        for key in ("sum", "integral", "hybrid_phase", "sin", "audio"):
            self.assertEqual(precisions[key], T.FLOAT)
        graph = onnx.load_from_string(converted).graph
        producers = {key: node for node in graph.node for key in node.output}
        for key in ("flow", "wet"):
            cast = producers[key]
            self.assertEqual((cast.op_type, cast.attribute[0].i), ("Cast", T.FLOAT))
            for port in producers[cast.input[0]].input:
                self.assertEqual((producers[port].op_type, producers[port].attribute[0].i), ("Cast", T.FLOAT16))
        for key in ("sum", "integral", "hybrid_phase", "sin", "audio"):
            self.assertEqual(producers[key], next(n for n in nodes if key in n.output))

    @unittest.skipUnless(find_spec("onnxruntime"), "ORT not installed")
    def test_fusion_matches_consumed_samples_and_rejects_misaligned_slice(self):
        import onnxruntime as ort
        from unittest.mock import patch
        from hybrid import rtx
        from hybrid.precision import fused_tail

        rng = np.random.default_rng(42)
        for frames, mode, start in ((60, "d", 26), (40, "g", 6)):
            m, inputs = synthesis_graph(frames, 480, rng)

            def run(data):
                return ort.InferenceSession(data, providers=["CPUExecutionProvider"]).run(None, inputs)[0]
            with patch.dict("os.environ", clear=True):
                cuts = rtx.sample_cuts(frames, mode)
            data = m.SerializeToString()
            np.testing.assert_allclose(run(fused_tail(data, frames, cuts))[start*480:],
                                       run(data)[start*480:], atol=1e-6)
            first = next(n for n in m.graph.node if n.output[0] == "/dec/Slice_1start")
            first.attribute[0].t.CopyFrom(numpy_helper.from_array(np.array(1, np.int64)))
            with self.assertRaisesRegex(ValueError, "slice"):
                fused_tail(m.SerializeToString(), frames, cuts)

    @unittest.skipUnless(find_spec("onnxruntime"), "ORT not installed")
    def test_40k_protects_resampled_rms_and_fast_tail(self):
        import onnxruntime as ort
        from hybrid.stream import decoder_pcm, match_level

        rng = np.random.default_rng(375)
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 1
        for total, block, fast in ((60, 20, True), (60, 20, False), (90, 4, False),
                                   (120, 40, False), (316, 20, False), (184, 100, False)):
            m, feeds = synthesis_graph(total, 400, rng)
            tail = block + (20 if fast else 40)
            src = m.SerializeToString()
            full = waveform_tail(src, tail, fast=fast)
            cut = waveform_tail(src, tail, fast=fast, crop_stages=True)
            self.assertIn(b"vc_residual_0_0_start", cut)
            self.assertEqual(b"/Mul_3_output_0_tail" in cut, total > block + 40)
            def render(data):
                session = ort.InferenceSession(data, cfg, providers=["CPUExecutionProvider"])
                pcm = session.run(None, feeds)[0]
                self.assertEqual(pcm.shape, (tail * 400,))
                return decoder_pcm(pcm, tail)
            original, result = render(full), render(cut)
            dry = rng.normal(0, .1, len(result)).astype(np.float32)
            for responsive in (False, True):
                start = len(result) - block * 480 - 112 * 48
                a, b = (match_level(x, dry, .5, responsive=responsive, start=start)
                        for x in (original, result))
                np.testing.assert_allclose(a, b, atol=1e-6)

    def test_40k_unknown_alignment_and_short_history_keep_pcm_only_tail(self):
        m, _ = synthesis_graph(100, 400, np.random.default_rng(1))
        src = m.SerializeToString()
        self.assertNotIn(b"vc_residual_0_0_start", waveform_tail(src, 40, crop_stages=True))
        for change in ("origin", "width", "consumer", "margin", "rate"):
            broken = onnx.load_from_string(src)
            names = {n.name: n for n in broken.graph.node}
            if change == "origin":
                item = next(n for n in broken.graph.node if n.output[0] == "/dec/Slice_1start")
                item.attribute[0].t.CopyFrom(numpy_helper.from_array(np.int64(1)))
            elif change == "width":
                up = names["/dec/ups.1/ConvTranspose"]
                next(a for a in up.attribute if a.name == "kernel_shape").ints[0] = 20
            elif change == "consumer":
                broken.graph.node.append(helper.make_node("Identity", ["/Mul_3_output_0"], ["unexpected"]))
            elif change == "margin":
                pre = names["/dec/conv_pre/Conv"]
                next(a for a in pre.attribute if a.name == "pads").ints[:] = [24, 24]
                pre.attribute.append(helper.make_attribute("dilations", [8]))
            else:
                broken.metadata_props[0].value = '{"samplingRate":32000}'
            data = broken.SerializeToString()
            self.assertEqual(waveform_tail(data, 60, crop_stages=True), waveform_tail(data, 60), change)

    @unittest.skipUnless(find_spec("onnxruntime"), "ORT not installed")
    def test_tail_slices_both_branches_after_full_phase(self):
        import onnxruntime as ort

        m = decoder()
        m.ir_version = 9
        m.metadata_props.add(key="metadata", value='{"samplingRate":48000}')
        g = m.graph
        del g.node[-1]
        for port in g.input:
            shape = {"feats": [1, 100, 1], "pitchf": [1, 1, 48000]}.get(port.name, [1])
            port.CopyFrom(helper.make_tensor_value_info(port.name, T.FLOAT, shape))
        g.output[0].CopyFrom(helper.make_tensor_value_info("audio", T.FLOAT, [48000]))
        node = helper.make_node
        latent, excitation = "/Mul_3_output_0", "/dec/Transpose_output_0"
        g.initializer.append(numpy_helper.from_array(np.ones((1, 1, 1), np.float32), "one"))
        g.node.extend([node("Transpose", ["feats"], [latent], perm=[0, 2, 1]),
                       node("Identity", ["sin"], [excitation]),
                       node("Conv", [latent, "one"], ["x0"], name="/dec/conv_pre/Conv", kernel_shape=[1])])
        for i, (stride, down) in enumerate(zip((12, 10, 2, 2), (40, 4, 2, 1))):
            name = f"weight{i}"
            up = "/dec/Slice" + (f"_{i}" if i else "") + "_output_0"
            noise = f"/dec/noise_convs.{i}/Conv_output_0"
            g.initializer.append(numpy_helper.from_array(np.ones((1, 1, stride), np.float32), name))
            g.node.extend([
                node("ConvTranspose", [f"x{i}", name], [up], strides=[stride], kernel_shape=[stride]),
                node("Conv", [excitation, "one"], [noise], name=f"/dec/noise_convs.{i}/Conv",
                     strides=[down], kernel_shape=[1]),
                node("Add", [up, noise], [f"x{i+1}"], name=f"/dec/Add_{1 + i * 3}")])
        g.node.extend([node("Gather", ["x4", "axis"], ["row"]), node("Gather", ["row", "axis"], ["audio"])])
        rng = np.random.default_rng(130)
        inputs = {p.name: rng.standard_normal([d.dim_value for d in p.type.tensor_type.shape.dim],
                                               dtype=np.float32) for p in g.input}

        def run(data):
            session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
            return session.run(None, inputs)[0]

        full = m.SerializeToString()
        with self.assertRaises(ValueError):
            waveform_tail(full, 100)
        same = run(waveform_tail(full, 100, crop_stages=True))
        self.assertFalse(same[:22 * 480].any())
        np.testing.assert_allclose(same[25 * 480:], run(full)[25 * 480:], atol=1e-6)
        np.testing.assert_allclose(run(waveform_tail(full, 60)), run(full)[-28800:], atol=1e-6)
        np.testing.assert_allclose(run(waveform_tail(full, 80, fast=True)), run(full)[-38400:], atol=1e-6)
        for frames, crop in ((20, False), (40, False), (80, True), (82, False)):
            with self.assertRaises(ValueError):
                waveform_tail(full, frames, crop_stages=crop, fast=True)
        short = onnx.load_from_string(full)
        for port in short.graph.input:
            if port.name == "feats":
                port.type.tensor_type.shape.dim[1].dim_value = 60
            if port.name == "pitchf":
                port.type.tensor_type.shape.dim[2].dim_value = 60 * 480
        short.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 60 * 480
        small = short.SerializeToString()

        def fast_pcm(data):
            feed = dict(inputs, feats=inputs["feats"][:, -60:], pitchf=inputs["pitchf"][:, :, -60 * 480:])
            return ort.InferenceSession(data, providers=["CPUExecutionProvider"]).run(None, feed)[0]

        reference = fast_pcm(waveform_tail(small, 40, fast=True))
        kwargs = dict(crop_stages=True, fast=True, precise_cuts=(0, 5, 5, 5))
        result = fast_pcm(waveform_tail(small, 40, **kwargs))
        self.assertFalse(result[:5 * 480].any())
        np.testing.assert_array_equal(result[6 * 480:], reference[6 * 480:])
        with self.assertRaises(ValueError):
            waveform_tail(small, 40, fast=True, crop_stages=True, precise_cuts=(20, 25, 25, 25))
        # The second upsampler would need 20 ms of left context after a
        # 50 ms cut. Keep the untrimmed G graph if that exceeds 60 ms.
        wider = onnx.load_from_string(small)
        second = next(i for i, n in enumerate(wider.graph.node) if n.name == "/dec/Add_4")
        wider.graph.node[second].output[0] = "before_wide"
        wider.graph.initializer.append(numpy_helper.from_array(np.ones((1, 1, 3), np.float32), "wide"))
        wider.graph.node.insert(second + 1, node("Conv", ["before_wide", "wide"], ["x2"],
                                                kernel_shape=[3], dilations=[240], pads=[240, 240]))
        wider = wider.SerializeToString()
        self.assertEqual(waveform_tail(wider, 40, **kwargs), waveform_tail(wider, 40, fast=True))
        next(n for n in short.graph.node if n.name == "/dec/Add_10").name = "unknown"
        unknown = short.SerializeToString()
        self.assertEqual(waveform_tail(unknown, 40, **kwargs), waveform_tail(unknown, 40, fast=True))

        for frames in (44, 60, 80):
            cropped = run(waveform_tail(full, frames, crop_stages=True))
            self.assertEqual(len(cropped), frames * 480)
            self.assertFalse(cropped[:22 * 480].any())
            keep = (frames - 22) * 480
            np.testing.assert_allclose(cropped[-keep:], run(full)[-keep:], atol=1e-6)

        for cuts in ((20, 25, 25, 25), (20, 22, 25, 25)):
            trimmed = run(waveform_tail(full, 60, crop_stages=True, precise_cuts=cuts))
            self.assertFalse(trimmed[:25 * 480].any())
            np.testing.assert_array_equal(trimmed[26 * 480:], run(full)[-34 * 480:])
            self.assertEqual(waveform_tail(full, 44, crop_stages=True, precise_cuts=cuts),
                             waveform_tail(full, 44, crop_stages=True))

        # A wider first residual is safe for the ordinary 400 ms tail, but
        # exceeds the progressive budget (160 ms cut + 100 ms left radius).
        wide = onnx.load_from_string(full)
        graph = wide.graph
        first = next(i for i, n in enumerate(graph.node) if n.name == "/dec/Add_1")
        graph.node[first].output[0] = "before_wide"
        graph.initializer.append(numpy_helper.from_array(np.ones((1, 1, 3), np.float32), "wide"))
        graph.node.insert(first + 1, node("Conv", ["before_wide", "wide"], ["x1"],
                                          kernel_shape=[3], dilations=[120], pads=[120, 120]))
        # A 70 ms radius exceeds the precise limit (200 + 70 > 260 ms),
        # but fits the standard one (160 + 70 < 250 ms).
        intermediate = onnx.load_from_string(wide.SerializeToString())
        for attr in intermediate.graph.node[first + 1].attribute:
            if attr.name in ("dilations", "pads"):
                attr.ints[:] = [84] * len(attr.ints)
        intermediate = intermediate.SerializeToString()
        regular = waveform_tail(intermediate, 60, crop_stages=True)
        self.assertNotEqual(regular, waveform_tail(intermediate, 60))
        self.assertEqual(waveform_tail(intermediate, 60, crop_stages=True, precise_cuts=(20, 25, 25, 25)),
                         regular)
        wide = wide.SerializeToString()
        self.assertEqual(waveform_tail(wide, 60, crop_stages=True), waveform_tail(wide, 60))
        self.assertEqual(waveform_tail(wide, 60, crop_stages=True, precise_cuts=(20, 25, 25, 25)),
                         waveform_tail(wide, 60))

        next(n for n in g.node if n.name == "/dec/Add_10").name = "unknown"
        original = m.SerializeToString()
        self.assertEqual(waveform_tail(original, 60, crop_stages=True), waveform_tail(original, 60))
        with self.assertRaises(ValueError):
            waveform_tail(full, 20)
        next(n for n in g.node if n.name == "/dec/conv_pre/Conv").name = "other"
        with self.assertRaisesRegex(ValueError, "layout"):
            waveform_tail(m.SerializeToString(), 60)

    def test_failed_tail_capture_retries_the_same_precision_first(self):
        import os
        from unittest.mock import patch
        from hybrid import runtime

        with patch.dict(os.environ, VC_HYBRID_PHASE64="1"), patch.object(
                runtime, "_session", side_effect=[ValueError(), ("run", {})]) as build:
            _, meta = runtime._ort("rvc", "model", 147840, "CUDA", None,
                                   acceleration="graph", transform="d", waveform_frames=60)
            self.assertEqual(meta["waveformFallback"], "ValueError")
            first, second = build.call_args_list
            self.assertEqual(first.args, second.args)
            self.assertTrue(first.kwargs["precise"] and second.kwargs["precise"])
            self.assertNotIn("waveform_frames", second.kwargs)

    @unittest.skipUnless(find_spec("onnxruntime"), "ONNX Runtime required")
    def test_parallel_phase_preserves_carries_and_resets_each_window(self):
        import onnxruntime as ort
        from hybrid.precision import _block_scan

        shape = [1, "samples", 1]
        x, y = [helper.make_tensor_value_info(key, T.DOUBLE, shape) for key in ("x", "y")]
        graph = helper.make_graph([], "phase", [x], [y], [numpy_helper.from_array(np.int64(1), "axis")])
        graph.node.extend(_block_scan(graph, helper.make_node("CumSum", ["x", "axis"], ["y"]), "scan_"))
        data = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(data)
        session = ort.InferenceSession(data.SerializeToString(), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(4)
        for frames in (44, 60, 140, 44):
            values = rng.integers(-100, 512, (1, 480 * frames, 1)).astype(np.float64) / 65536
            result = session.run(None, {"x": values})[0]
            np.testing.assert_array_equal(result, values.cumsum(axis=1))

    def test_unknown_phase_layout_is_not_tiled(self):
        data = decoder().SerializeToString()
        self.assertEqual(phase64(data, blocked=True), phase64(data))

    def test_only_sample_axis_of_known_export_is_tiled(self):
        m = decoder()
        prefix = "/dec/m_source/l_sin_gen/"
        for port in (*m.graph.input, *m.graph.output):
            port.type.tensor_type.shape.CopyFrom(
                helper.make_tensor_value_info("sample", T.FLOAT, [1, 480, 1]).type.tensor_type.shape)
        axis, _, first, last = m.graph.node[:4]
        axis.attribute[0].t.CopyFrom(numpy_helper.from_array(np.int64(1)))
        first.output[0] = last.input[0] = prefix + "Add_8_output_0"
        last.name = prefix + "CumSum_1"
        data = phase64(m.SerializeToString(), blocked=True)
        self.assertEqual(types(data)["hybrid_phase64_carry"], T.DOUBLE)
        self.assertEqual(sum(n.op_type == "CumSum" for n in onnx.load_from_string(data).graph.node), 3)
        axis.attribute[0].t.CopyFrom(numpy_helper.from_array(np.int64(0)))
        original = m.SerializeToString()
        self.assertEqual(phase64(original, blocked=True), phase64(original))

    def test_phase_defaults_and_compatibility(self):
        import os
        from unittest.mock import patch
        from hybrid import runtime

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runtime._phase_mode("rvc", "ORT", None), "auto")
            self.assertEqual(runtime._phase_mode("rvc", "CUDA", None), "auto")
            self.assertIsNone(runtime._phase_mode("vec", "CUDA", None))
            self.assertIsNone(runtime._phase_mode("rvc", "ROCm", None))
            args = ("rvc", "model", 9600, "CUDA", None)
            with patch.object(runtime, "_session", side_effect=[ValueError(), ("run", {})]) as build:
                run, meta = runtime._ort(*args, acceleration="graph")
                self.assertEqual((run, meta["phase64Fallback"]), ("run", "ValueError"))
                self.assertEqual(build.call_args_list[0].args, build.call_args_list[1].args)
                self.assertTrue(build.call_args_list[0].kwargs["precise"])
                self.assertFalse(build.call_args_list[1].kwargs.get("precise"))
            os.environ["VC_HYBRID_PHASE64"] = "1"
            with patch.object(runtime, "_session", side_effect=ValueError()) as build:
                with self.assertRaises(ValueError):
                    runtime._ort(*args)
                build.assert_called_once()
            os.environ["VC_HYBRID_PHASE64"] = "0"
            self.assertIsNone(runtime._phase_mode("rvc", "CUDA", None))

    def test_phase64_is_scoped_to_the_oscillator(self):
        m = decoder()
        m.graph.node.append(helper.make_node("CumSum", ["feats", "axis"], ["other"]))
        data = phase64(m.SerializeToString())
        dtypes = types(data)
        self.assertEqual(sum(v == T.DOUBLE for v in dtypes.values()), 4)
        for name in ("sum", "integral", "other", "audio"):
            self.assertEqual(dtypes[name], T.FLOAT)
        with self.assertRaises(ValueError):
            phase64(data)
        with self.assertRaises(ValueError):
            phase64(pitch().SerializeToString())

    def test_phase_is_part_of_decoder_cache_identity(self):
        import os
        from unittest.mock import patch
        from hybrid.runtime import _graph_key
        def keys():
            return [_graph_key(name, device, Path(__file__), 9600, level) for name, device, level in (
                ("rvc", "CUDA", None), ("rvc", "ORT", None), ("vec", "CUDA", None),
                ("rvc", "CUDA", "d"), ("rvc", "CPU", None))]
        with patch.dict(os.environ, VC_HYBRID_PHASE64="0"):
            old = keys()
        with patch.dict(os.environ, VC_HYBRID_PHASE64="1"):
            self.assertEqual([a != b for a, b in zip(old, keys())], [True, True, False, True, False])
            os.environ["VC_HYBRID_DECODER_TF32"] = "0"
            strict = keys()
            os.environ["VC_HYBRID_DECODER_TF32"] = "1"
            self.assertEqual([a != b for a, b in zip(strict, keys())], [True, False, False, False, False])

    def test_untouched_stages_are_byte_identical(self):
        data = b"unchanged"
        for level, names in (("a", ["vec", "f0", "rvc"]), ("e", ["f0", "rvc"]), ("d", ["f0"])):
            for name in names:
                self.assertIs(convert(data, name, level), data)
        with self.assertRaises(ValueError):
            convert(data, "vec", "unknown")

    def test_legacy_48k_admission_and_execution_use_the_same_explicit_sources(self):
        from hybrid import cuda_binding, rtx, runtime

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "old.onnx"
        raw = old_export().SerializeToString()
        path.write_bytes(raw)
        self.assertTrue(supports_decoder(path))
        source, stateless = runtime._ort_source("rvc", path)
        self.assertTrue(stateless)
        self.assertIsInstance(source, bytes)
        frames = 308 * 480
        self.assertEqual(rtx.stage_source(runtime, "rvc", path, frames, None, "a"), source)
        data, _ = cuda_binding.specialize(source, "rvc", frames, runtime.input_shapes, True)
        for blob in (phase64(raw), data):
            m = onnx.load_from_string(blob)
            onnx.checker.check_model(m)
            self.assertTrue(runtime._stateless_onnx(m))
            self.assertEqual({x.name for x in m.graph.input}, {
                "feats", "p_len", "pitch", "pitchf", "sid", "phase", "noise", "excitation"})
        self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(runtime._ort_source("vec", path), (path, False))
        path.write_bytes(source)
        self.assertEqual(runtime._ort_source("rvc", path), (path, True))

    def test_legacy_conversion_does_not_bypass_stateless_check(self):
        from hybrid import runtime

        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "unknown.onnx"
        model = old_export()
        model.graph.node[4].name = "/UnknownNormal"
        path.write_bytes(model.SerializeToString())
        self.assertFalse(supports_decoder(path))
        self.assertEqual(runtime._ort_source("rvc", path), (path, False))
        model = old_export()
        model.graph.node[-1].output[0] = "raw"
        model.graph.node.append(helper.make_node("Dropout", ["raw"], ["audio"]))
        path.write_bytes(model.SerializeToString())
        self.assertEqual(runtime._ort_source("rvc", path), (path, False))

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
    def test_double_accumulators_inside_mixed_decoder(self):
        data = convert(decoder().SerializeToString(), "rvc", "d", double_phase=True)
        dtypes = types(data)
        self.assertEqual(dtypes["audio"], T.FLOAT)
        self.assertEqual(dtypes["sin"], T.FLOAT16)
        self.assertEqual(dtypes["vc_fp32_integral"], T.FLOAT)
        self.assertEqual(sum(v == T.DOUBLE for v in dtypes.values()), 4)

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
