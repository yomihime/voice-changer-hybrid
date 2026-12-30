"""In-memory precision profiles for specialized Hybrid ONNX graphs."""

from graphlib import TopologicalSorter
import json

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import TensorProto as T, helper, numpy_helper

if __package__:
    from .stream import SAMPLE_CUTS_40K, UPSAMPLERS
else:
    from stream import SAMPLE_CUTS_40K, UPSAMPLERS


def _ancestors(nodes, outputs):
    """Keep only nodes feeding the requested outputs, in topological order."""
    needed = set(outputs)
    chain = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            chain.append(node)
            needed.update(x for x in node.input if x)
    chain.reverse()
    return chain, needed


def _stream_sources(model):
    """Upgrade standard five-input exports in memory, leaving the original slot intact."""
    if any(p.name == "phase" for p in model.graph.input):
        return
    meta = next((p.value for p in model.metadata_props if p.key == "metadata"), "{}")
    details = json.loads(meta)
    if isinstance(details, dict) and details.get("samplingRate") in (40000, 48000):
        try:
            if __package__:
                from .prepare import stream_graph
            else:
                from prepare import stream_graph
        except ImportError as exc:
            raise ValueError("Missing RVC streaming converter") from exc
        if not hasattr(stream_graph, "prepare_stream_model"):
            raise ValueError("The installed converter lacks streaming support")
        stream_graph.prepare_stream_model(model)


def upgrade_decoder(model):
    """Adapt an old export in place. Discard the model if validation fails."""
    _stream_sources(model)
    _oscillator(model.graph)


def _oscillator(graph):
    """Trace the original FP32 phase integrators all the way back to pitchf."""
    ports = {x.name: x.type.tensor_type.elem_type for x in graph.input}
    sines = [n for n in graph.node if n.op_type == "Sin"]
    if (any(ports.get(x) != T.FLOAT for x in ("pitchf", "phase", "feats", "noise", "excitation"))
            or not any(x.name == "audio" and x.type.tensor_type.elem_type == T.FLOAT for x in graph.output)
            or any(t.data_type != T.FLOAT or t.external_data for t in graph.initializer)
            or len(sines) != 1 or sines[0].name != "/dec/m_source/l_sin_gen/Sin"
            or len(sines[0].output) != 1 or not sines[0].output[0]
            or list(sines[0].input) != ["hybrid_phase"]):
        raise ValueError("Expected an FP32 Hybrid decoder with explicit phase")
    sine = sines[0].output[0]
    audio_nodes, _ = _ancestors(graph.node, ["audio"])
    chain, needed = _ancestors(audio_nodes, [sine])
    half = (T.FLOAT16, T.BFLOAT16)
    if (needed.intersection(ports) != {"pitchf", "phase"}
            or any((a.name == "to" and a.i in half) or a.t.data_type in half
                   for node in chain for a in node.attribute)
            or sum(n.op_type == "CumSum" for n in chain) != 2):
        raise ValueError("Unsupported decoder phase integration")
    return sine, chain, needed


def _block_scan(graph, node, prefix):
    """Parallel prefix sum on the 48 kHz decoder's [1, frames * 480, 1] phase."""
    nodes = []

    def constant(name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, np.int64), prefix + name))
        return prefix + name

    def op(kind, name, *inputs, **attrs):
        output = prefix + name
        nodes.append(helper.make_node(kind, inputs, [output], name=output, **attrs))
        return output

    # 160 divides every 480-sample hop. Keep both the local sums and the
    # carries in FP64 so that rounding only occurs after the final addition.
    rows = op("Reshape", "rows", node.input[0], constant("grid", [-1, 160]))
    local = op("CumSum", "local", rows, node.input[1])
    totals = op("Gather", "totals", local, constant("last", [-1]), axis=1)
    carry = op("CumSum", "carry", totals, constant("axis", 0), exclusive=1)
    joined = op("Add", "joined", local, carry)
    nodes.append(helper.make_node("Reshape", [joined, constant("dims", [1, -1, 1])],
                                  [node.output[0]], name=prefix + "restore"))
    return nodes


def _sample_scan(graph, node, scope):
    # Only the sample-rate integral of the known streaming export is tiled.
    if (node.name != scope + "/dec/m_source/l_sin_gen/CumSum_1" or node.domain or node.attribute
            or node.input[0] != scope + "/dec/m_source/l_sin_gen/Add_8_output_0"):
        return False
    dims = next(x.type.tensor_type.shape.dim for x in graph.input if x.name == "excitation")
    if (len(dims) != 3 or dims[0].dim_value != 1 or dims[2].dim_value != 1
            or (dims[1].dim_param != "samples" and
                (not dims[1].dim_value or dims[1].dim_value % 480))):
        return False
    for source in graph.node:
        if source.op_type == "Constant" and source.output[0] == node.input[1]:
            return any(a.name == "value" and a.t.data_type in (T.INT32, T.INT64)
                       and not a.t.dims and numpy_helper.to_array(a.t).item() == 1 for a in source.attribute)
    return False


def _flow_tail(graph, frames, total):
    """Limit the local RVC coupling network, keeping the entire encoder and phase."""
    latent, mask = "/Mul_2_output_0", "/enc_p/Cast_1_output_0"
    outputs = {key: n for n in graph.node for key in n.output}
    flow = [n for n in graph.node if n.name.startswith("/flow/")]
    end = outputs.get("/Mul_3_output_0")
    if (not flow or end is None or end.op_type != "Mul"
            or list(end.input) != ["/flow/flows.0/Concat_output_0", mask]
            or any(key not in outputs for key in (latent, mask))):
        return

    internal = {key for n in flow for key in n.output}
    external = {key for n in flow for key in n.input} - internal
    fixed = {w.name for w in graph.initializer} | {k for k, n in outputs.items() if n.op_type == "Constant"}
    if (end.input[0] not in internal or not {latent, mask} <= external
            or external - fixed - {latent, mask, "/Unsqueeze_output_0"}
            or any(v.name in internal for v in graph.output)
            or any(internal.intersection(n.input) for n in graph.node
                   if not n.name.startswith("/flow/") and "/Mul_3_output_0" not in n.output)):
        return

    # Only accept channel operations, pointwise activations and symmetric
    # convolutions of the standard export. Sum all radii as a safe upper
    # bound even for parallel branches. Unknown exports keep the full flow.
    constants = {}
    for n in graph.node:
        if n.op_type == "Constant" and n.attribute and n.attribute[0].name == "value":
            value = n.attribute[0].t
            if value.data_type == T.INT64 and list(value.dims) in ([], [1]):
                constants[n.output[0]] = int(numpy_helper.to_array(value).item())
    radius = 0
    for n in flow:
        if n.domain not in ("", "ai.onnx"):
            return
        if n.op_type == "Conv":
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            k = attrs.get("kernel_shape")
            if (k not in ([1], [5]) or attrs.get("strides") != [1] or attrs.get("dilations") != [1]
                    or attrs.get("pads") != [k[0] // 2] * 2 or "auto_pad" in attrs):
                return
            radius += k[0] // 2
        elif n.op_type in ("Concat", "Split"):
            if not any(a.name == "axis" and a.i == 1 for a in n.attribute):
                return
        elif n.op_type == "Unsqueeze":
            if n.input[0] not in constants:
                return
            constants[n.output[0]] = constants[n.input[0]]
        elif n.op_type == "Slice":
            if len(n.input) < 4 or constants.get(n.input[3]) != 1:
                return
        elif n.op_type not in ("Constant", "Shape", "ConstantOfShape", "Add", "Mul", "Sub",
                               "Exp", "Neg", "Tanh", "Sigmoid"):
            return
    count = frames + radius
    if radius != 24 or count >= total:
        return
    # Place both slices immediately before the flow. Its channel flips
    # and final mask must see the same length as the coupling layers.
    nodes = []
    for n in graph.node:
        if n.output and n.output[0] == flow[0].output[0]:
            names = ["vc_flow_start", "vc_flow_stop", "vc_flow_axis"]
            for name, value in zip(names, (-count, 2147483647, 2)):
                nodes.append(helper.make_node("Constant", [], [name],
                             value=numpy_helper.from_array(np.array([value], np.int64))))
            for key in (latent, mask):
                nodes.append(helper.make_node("Slice", [key, *names], [key + "_flow_tail"]))
        if n.name.startswith("/flow/") or "/Mul_3_output_0" in n.output:
            for i, key in enumerate(n.input):
                if key in (latent, mask):
                    n.input[i] = key + "_flow_tail"
        nodes.append(n)
    del graph.node[:]
    graph.node.extend(nodes)


def _check_alignment(sources, up, noise, clip):
    # Standard export clips the transposed convolution to noise.shape[2].
    # Only bypass that slice for unit-step, zero-origin matching grids.
    if (clip.op_type != "Slice" or len(clip.input) != 5 or clip.input[0] != up.output[0]
            or up.op_type != "ConvTranspose" or noise.op_type != "Conv"):
        raise ValueError("Unknown decoder alignment")
    start, end, axis, step = (sources[key] for key in clip.input[1:])
    for item, value in ((start, 0), (axis, 2), (step, 1)):
        literal = sources[item.input[0]]
        if (item.op_type != "Unsqueeze" or literal.op_type != "Constant"
                or numpy_helper.to_array(literal.attribute[0].t).item() != value):
            raise ValueError("Unknown decoder slice")
    gather = sources[end.input[0]]
    shape = sources[gather.input[0]]
    index = sources[gather.input[1]]
    if (end.op_type != "Unsqueeze" or gather.op_type != "Gather" or shape.op_type != "Shape"
            or shape.input[0] != noise.output[0] or index.op_type != "Constant"
            or numpy_helper.to_array(index.attribute[0].t).item() != 2):
        raise ValueError("Unknown decoder width")


def _slice_generator(graph, frames, hop):
    latent = "/Mul_3_output_0"
    consumers = (latent, "/dec/Transpose_output_0")
    nodes = []
    for node in graph.node:
        for i, key in enumerate(node.input):
            if key in consumers:
                node.input[i] = key + "_tail"
        nodes.append(node)
        for key in node.output:
            if key not in consumers:
                continue
            count = frames if key == latent else frames * hop
            args = [key]
            for suffix, value in (("_start", -count), ("_end", 2147483647), ("_axis", 2)):
                args.append(key + suffix)
                nodes.append(helper.make_node("Constant", [], [args[-1]],
                                              value=numpy_helper.from_array(np.array([value], np.int64))))
            nodes.append(helper.make_node("Slice", args, [key + "_tail"]))
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]


def _native_40k(graph, frames, total, fast):
    """Bound only local synthesis, preserving full flow and oscillator history."""
    # The regular tail has a 400 ms lead. Fast RTX returns only 200 ms of
    # lead, so keep the additional 200 ms internally until the final slice.
    window = frames + (20 if fast else 0)
    if window not in range(44, 141, 4) or window > total:
        return False
    nodes = {n.name: n for n in graph.node}
    sources = {key: n for n in graph.node for key in n.output}
    try:
        for i, (step, kernel, pad) in enumerate(UPSAMPLERS[400]):
            up = nodes[f"/dec/ups.{i}/ConvTranspose"]
            noise = nodes[f"/dec/noise_convs.{i}/Conv"]
            clip = nodes["/dec/Slice" + (f"_{i}" if i else "")]
            _check_alignment(sources, up, noise, clip)
            stride = (40, 4, 2, 1)[i]
            for node, s, k, p in ((up, step, kernel, pad),
                                  (noise, stride, (80, 8, 4, 1)[i], stride // 2)):
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                if (attrs.get("strides") != [s] or attrs.get("kernel_shape") != [k]
                        or attrs.get("pads") != [p, p] or attrs.get("dilations", [1]) != [1]):
                    return False
        if not _trim_residuals(graph, window, 400, sample_cuts=SAMPLE_CUTS_40K):
            return False
    except (ValueError, KeyError, IndexError, TypeError):
        # Unrecognized exports still work with the original PCM-only tail.
        return False
    if window < total:
        _slice_generator(graph, window, 400)
    del graph.value_info[:]
    return True


def _trim_residuals(graph, frames, hop, *, precise_cuts=None, fast=False, sample_cuts=None):
    """Trim the left side of the four upsampling stages on the original time grid."""
    if (graph.output[0].name != "audio" or len(graph.output[0].type.tensor_type.shape.dim) != 1
            or any("audio" in n.input for n in graph.node)):
        return False
    stages = {f"/dec/Add_{1 + i*3}": i for i in range(4)}
    nodes = []
    seen = []
    scales = (hop // 40, hop // 4, hop // 2, hop)
    # Coalesce the per-layer cuts at the four upsamplers, keeping the
    # residual additions on the same grid. Recheck every convolution.
    cuts = sample_cuts or tuple(c * scale for c, scale in zip(precise_cuts or (16, 22, 22, 22), scales))
    precise = bool(precise_cuts or sample_cuts)
    # G already runs a short generator. Compare against that same generator,
    # tracking only samples affected by newly inserted slices.
    margin = {"/Mul_3_output_0": 0, "/dec/Transpose_output_0": 0}
    consumers = {key: [] for key in margin}
    constants = []

    def constant(key, values):
        constants.append(helper.make_node("Constant", [], [key],
                                         value=numpy_helper.from_array(np.array(values, np.int64))))
        return key

    for original in graph.node:
        inputs = [x for x in original.input if x in margin]
        if not inputs or original.op_type == "Shape":
            nodes.append(original)
            continue
        if hop == 400:
            for key in inputs:
                if key in consumers:
                    consumers[key].append(original.name)
            if original.domain or len(original.output) != 1:
                return False
            if original.op_type not in ("Conv", "ConvTranspose", "LeakyRelu", "Add", "Div", "Tanh",
                                        "Clip", "Gather", "Slice"):
                return False
            if original.op_type == "Gather" and any(a.name == "axis" and a.i for a in original.attribute):
                return False
            if original.op_type == "Slice" and not original.input[0].startswith("/dec/ups."):
                return False
        width = max(margin[x] for x in inputs)
        node = original
        if node.name in stages:
            i = stages[node.name]
            suffix = f"_{i}" if i else ""
            if (node.op_type != "Add" or i != len(seen) or list(node.input) != inputs
                    or inputs != [f"/dec/Slice{suffix}_output_0", f"/dec/noise_convs.{i}/Conv_output_0"]):
                return False
            seen.append(i)
            width = max(width, cuts[i])
            node = onnx.NodeProto()
            node.CopyFrom(original)
            for j, x in enumerate(inputs):
                if not cuts[i] or (j == 0 and i and cuts[i] * scales[i-1] == cuts[i-1] * scales[i]):
                    continue
                name = f"vc_residual_{i}_{j}"
                args = [x, constant(name + "_start", [cuts[i] - frames * scales[i]]),
                        constant(name + "_end", [2147483647]), constant(name + "_axis", [2])]
                nodes.append(helper.make_node("Slice", args, [name]))
                node.input[j] = name
        elif node.op_type in ("ConvTranspose", "Conv") and (width or not fast):
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            stride, = attrs.get("strides", [1])
            left = attrs.get("pads", [0])[0]
            if hop == 400:
                if (attrs.get("auto_pad", b"NOTSET") != b"NOTSET" or "output_shape" in attrs
                        or attrs.get("output_padding", [0]) != [0] or stride < 1 or left < 0):
                    return False
                if node.op_type == "ConvTranspose":
                    if node.name != f"/dec/ups.{len(seen)}/ConvTranspose":
                        return False
                elif not node.name.startswith("/dec/noise_convs."):
                    kernel, = attrs["kernel_shape"]
                    dilation, = attrs.get("dilations", [1])
                    if (stride != 1 or dilation < 1 or 2 * left != dilation * (kernel - 1)
                            or attrs.get("pads", [0, 0]) != [left, left]):
                        return False
            if node.op_type == "ConvTranspose":
                radius = attrs.get("dilations", [1])[0] * (attrs["kernel_shape"][0] - 1)
                # width is exclusive. The last affected input is width - 1.
                if precise:
                    width = (width - 1) * stride + radius - left + 1
                else:
                    width = width * stride + radius - left
            else:
                width = (width + left + stride - 1) // stride
        nodes.append(node)
        margin[original.output[0]] = width
    # 48 kHz direct output, 600 ms window: the earliest candidate is
    # 600 - 200 - 100 - 12 = 288 ms. RMS interpolates from the 285 ms
    # center, whose five-frame window begins at 260 ms.
    # G uses 200 ms less history. Its earliest required RMS sample is 60 ms.
    limit = (6 if fast else 26 if precise else 25) * hop
    if hop == 400:
        if (consumers["/Mul_3_output_0"] != ["/dec/conv_pre/Conv"]
                or consumers["/dec/Transpose_output_0"] != [f"/dec/noise_convs.{i}/Conv" for i in range(4)]):
            return False
        # Preserve block + 220 ms: 100 fade, 12 search, 80 detail gain,
        # 5 envelope and interpolation headroom. Also protect the 6:5 FIR.
        limit = 18 * hop - 24
    if len(seen) != 4 or margin.get("audio", limit + 1) > limit:
        return False
    # The streaming ABI returns the original length. Only the discarded
    # prefix is padded. No padded samples may reach resampling, RMS or SOLA.
    for n in nodes:
        if "audio" in n.output:
            n.output[0] = "vc_residual_audio"
    pad = constant("vc_residual_pad", [cuts[-1], 0])
    nodes.append(helper.make_node("Pad", ["vc_residual_audio", pad], ["audio"]))
    del graph.node[:]
    graph.node.extend(constants)
    graph.node.extend(nodes)
    return True


def fused_tail(data, frames, cuts):
    """Fold validated 48 kHz residual trims into the two branches of each upsampler."""
    model = onnx.load_from_string(data)
    graph = model.graph
    if (graph.output[0].type.tensor_type.shape.dim[0].dim_value in (frames * 320, frames * 400)
            and any(n.name == "vc_rate_tail" for n in graph.node)):
        return data
    if (frames not in (40, 60) or graph.output[0].type.tensor_type.shape.dim[0].dim_value != frames * 480
            or len(cuts) != 4 or not _trim_residuals(graph, frames, 480, fast=frames == 40, sample_cuts=cuts)):
        raise ValueError("Unsupported decoder sample boundary")
    nodes = {n.name: n for n in graph.node}
    sources = {key: n for n in graph.node for key in n.output}
    extra = []

    def advance(node, delta):
        if delta < 0:
            raise ValueError("Non-monotone decoder crop")
        if not delta:
            return
        prefix = "vc_skip" + node.name
        args = [node.input[0]]
        for suffix, value in (("_start", delta), ("_end", 2147483647), ("_axis", 2)):
            args.append(prefix + suffix)
            extra.append(helper.make_node("Constant", [], [args[-1]],
                                          value=numpy_helper.from_array(np.array([value], np.int64))))
        extra.append(helper.make_node("Slice", args, [prefix]))
        node.input[0] = prefix

    def attributes(node, stride, kernel, pad):
        attrs = {a.name: a.ints for a in node.attribute}
        if (list(attrs["strides"]) != [stride] or list(attrs["kernel_shape"]) != [kernel]
                or list(attrs["pads"]) != [pad, pad] or list(attrs["dilations"]) != [1]):
            raise ValueError("Unknown decoder convolution")
        return attrs["pads"]

    for i, cut in enumerate(cuts):
        if not cut:
            continue
        add = nodes[f"/dec/Add_{1 + 3*i}"]
        noise = nodes[f"/dec/noise_convs.{i}/Conv"]
        up = nodes[f"/dec/ups.{i}/ConvTranspose"]
        clip = nodes["/dec/Slice" + (f"_{i}" if i else "")]
        _check_alignment(sources, up, noise, clip)
        stride = (40, 4, 2, 1)[i]
        pads = attributes(noise, stride, (80, 8, 4, 1)[i], stride // 2)
        advance(noise, cut * stride - pads[0])
        pads[0] = 0
        stride = (12, 10, 2, 2)[i]
        pads = attributes(up, stride, stride * 2, stride // 2)
        # The previous stage has already removed whole strides. Preserve the
        # left neighbour required by the transposed kernel at this boundary.
        left = pads[0] + cut - (cuts[i-1] * stride if i else 0)
        if left < pads[0]:
            raise ValueError("Invalid decoder boundary")
        skip = max(0, left // stride - 1)
        advance(up, skip)
        pads[0] = left - skip * stride
        add.input[0], add.input[1] = up.output[0], noise.output[0]
    graph.node.extend(extra)
    _sort(graph, True)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def waveform_tail(data: bytes, frames: int, *, crop_flow=True, crop_stages=False, precise_cuts=None, fast=False) -> bytes:
    """Keep enough left context for both the flow and the local HiFi-GAN convolutions."""
    model = onnx.load_from_string(data)
    _stream_sources(model)
    graph = model.graph
    _oscillator(graph)
    meta = {p.key: p.value for p in model.metadata_props}
    rate = json.loads(meta.get("metadata", "{}")).get("samplingRate")
    total = next(p for p in graph.input if p.name == "feats").type.tensor_type.shape.dim[1].dim_value
    if rate in (32000, 40000) and any("vc_excitation_grid" in n.output for n in graph.node):
        # Unknown layouts and 32 kHz retain the complete generator.
        if not 0 < frames <= total or len(graph.output) != 1:
            raise ValueError("Unsupported waveform window")
        if rate == 40000 and crop_stages:
            _native_40k(graph, frames, total, fast)
        length = frames * (rate // 100)
        for node in graph.node:
            if "audio" in node.output:
                node.output[list(node.output).index("audio")] = "vc_full_audio"
        for name, value in (("vc_start", -length), ("vc_end", 2147483647)):
            tensor = numpy_helper.from_array(np.asarray([value], np.int64), name)
            graph.node.append(helper.make_node("Constant", [], [name], value=tensor))
        graph.node.append(helper.make_node("Slice", ["vc_full_audio", "vc_start", "vc_end"],
                                           ["audio"], name="vc_rate_tail"))
        graph.output[0].type.tensor_type.shape.dim[0].dim_value = length
        onnx.checker.check_model(model)
        return model.SerializeToString()
    # Never fall back to the long-window cuts on the 200 ms history path.
    fast_trim = fast and frames == 40 and crop_stages and precise_cuts == (0, 5, 5, 5)
    if fast and (rate != 48000 or (not fast_trim and (crop_stages or precise_cuts is not None))
                 or frames not in range(24, 121, 4) or not 0 < total - frames <= 20):
        raise ValueError("Unsupported fast waveform window")
    if (rate not in (40000, 48000) or not (24 if fast else 44) <= frames <= total
            or (frames == total and not crop_stages) or len(graph.output) != 1):
        raise ValueError("Unsupported waveform window")
    hop = rate // 100
    # Recognize the four-stage RVC v2 generator. Track the left boundary
    # affected by padding, in samples at each layer's own resolution.
    latent, source = "/Mul_3_output_0", "/dec/Transpose_output_0"
    margin = {latent: 0, source: 0}
    consumers = {latent: set(), source: set()}
    strides = []
    for node in graph.node:
        inputs = [x for x in node.input if x in margin]
        if not inputs:
            continue
        for x in inputs:
            if x in consumers:
                consumers[x].add(node.name)
        if node.op_type == "Shape":
            continue
        width = max(margin[x] for x in inputs)
        if node.op_type in ("Conv", "ConvTranspose"):
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            stride, = attrs.get("strides", [1])
            kernel, = attrs["kernel_shape"]
            dilation, = attrs.get("dilations", [1])
            left, _ = attrs.get("pads", [0, 0])
            if (attrs.get("auto_pad", b"NOTSET") != b"NOTSET" or "output_shape" in attrs
                    or node.domain or stride < 1 or kernel < 1 or dilation < 1 or left < 0):
                raise ValueError("Unsupported waveform convolution")
            if node.op_type == "ConvTranspose":
                strides.append(stride)
                width = width * stride + dilation * (kernel - 1) - left
            else:
                width = (width + left + stride - 1) // stride
        elif node.op_type not in ("LeakyRelu", "Add", "Div", "Tanh", "Clip", "Gather", "Slice"):
            raise ValueError("Unknown operation in waveform path")
        elif node.op_type == "Gather" and any(a.name == "axis" and a.i != 0 for a in node.attribute):
            raise ValueError("Unsupported waveform indexing")
        elif node.op_type == "Slice" and not node.input[0].startswith("/dec/ups."):
            raise ValueError("Unsupported waveform slicing")
        margin[node.output[0]] = width
    # 400 ms margin minus maximum fade/search (112 ms), RMS interpolation
    # (30 ms), and resampling. Leave at least 8 ms of additional clearance.
    if (strides != [hop // 40, 10, 2, 2] or margin.get("audio", 26 * hop) > 25 * hop
            or consumers[latent] != {"/dec/conv_pre/Conv"}
            or consumers[source] != {f"/dec/noise_convs.{i}/Conv" for i in range(4)}):
        raise ValueError("Unsupported generator layout")

    if crop_flow:
        _flow_tail(graph, frames, total)
    if fast_trim:
        _trim_residuals(graph, frames, hop, precise_cuts=precise_cuts, fast=True)
    elif crop_stages:
        precise = (hop == 480 and frames in (60, 80) and precise_cuts is not None
                   and len(precise_cuts) == 4 and all(type(n) is int and 0 <= n < 26 for n in precise_cuts)
                   and list(precise_cuts) == sorted(precise_cuts))
        if not precise or not _trim_residuals(graph, frames, hop, precise_cuts=precise_cuts):
            _trim_residuals(graph, frames, hop)
    if frames == total:
        # No latent/excitation slice is needed. Keep the output time grid.
        del graph.value_info[:]
        onnx.checker.check_model(model)
        return model.SerializeToString()
    _slice_generator(graph, frames, hop)
    graph.output[0].type.tensor_type.shape.dim[0].dim_value = frames * hop
    onnx.checker.check_model(model)
    return model.SerializeToString()


def phase64(data: bytes, *, blocked=False) -> bytes:
    """Accumulate only the two RVC oscillator sums in double precision."""
    model = onnx.load_from_string(data)
    _stream_sources(model)
    graph = model.graph
    _, chain, _ = _oscillator(graph)
    sums = {n.output[0] for n in chain if n.op_type == "CumSum"}
    _promote(graph, sums, blocked)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _promote(graph, sums, blocked, scope=""):
    prefix = "hybrid_phase64_"
    if (any(key.startswith(prefix) for n in graph.node for key in (*n.input, *n.output, n.name))
            or any(t.name.startswith(prefix) for t in (*graph.input, *graph.initializer))):
        raise ValueError("Phase graph already transformed or reserved names in use")
    nodes = []
    for i, node in enumerate(graph.node):
        if node.op_type != "CumSum" or node.output[0] not in sums:
            nodes.append(node)
            continue
        before, after = node.input[0], node.output[0]
        split = blocked and _sample_scan(graph, node, scope)
        node.input[0], node.output[0] = f"{prefix}in_{i}", f"{prefix}out_{i}"
        nodes.append(helper.make_node("Cast", [before], [node.input[0]], name=node.input[0], to=T.DOUBLE))
        nodes.extend(_block_scan(graph, node, prefix) if split else [node])
        nodes.append(helper.make_node("Cast", [node.output[0]], [after], name=node.output[0], to=T.FLOAT))
    del graph.node[:]
    graph.node.extend(nodes)


def supports_decoder(path) -> bool:
    """Probe a loaded slot without retaining its weights or reading sidecars."""
    try:
        model = onnx.load(str(path), load_external_data=False)
        upgrade_decoder(model)
        return True
    except (OSError, ValueError, DecodeError, onnx.checker.ValidationError):
        return False


def _restore_oscillator(original, graph):
    # ORT's block list would still round activations between protected ops.
    # Restore a separate FP32 path and cast only the final sine to FP16.
    sine, chain, needed = _oscillator(original)
    prefix = "vc_fp32_"
    names = {}
    for weight in original.initializer:
        if weight.name in needed:
            names[weight.name] = prefix + weight.name
            graph.initializer.append(weight)
            graph.initializer[-1].name = names[weight.name]
    for source in chain:
        node = graph.node.add()
        node.CopyFrom(source)
        node.name = prefix + (source.name or source.output[0])
        node.input[:] = [names.get(x, x) for x in source.input]
        for i, x in enumerate(source.output):
            if x:
                names[x] = node.output[i] = prefix + x
    for node in graph.node:
        if node.op_type == "Sin" and node.output[0] == sine:
            node.CopyFrom(helper.make_node("Cast", [names[sine]], [sine], to=T.FLOAT16))
            return {names[n.output[0]] for n in chain if n.op_type == "CumSum"}
    raise ValueError("Missing decoder oscillator after conversion")


def _sort(graph, prune):
    # ORT appends casts after their consumers. Restore topological order
    # and discard the now unreachable half-precision phase integrators.
    nodes = list(graph.node)
    producer = {x: i for i, node in enumerate(nodes) for x in node.output if x}
    order = TopologicalSorter({i: {producer[x] for x in node.input if x in producer}
                               for i, node in enumerate(nodes)})
    sorted_nodes = [nodes[i] for i in order.static_order()]
    if prune:
        sorted_nodes, live = _ancestors(sorted_nodes, (v.name for v in graph.output))
        for field in (graph.value_info, graph.initializer):
            for i in reversed(range(len(field))):
                if field[i].name not in live:
                    del field[i]
    del graph.node[:]
    graph.node.extend(sorted_nodes)


def _pitch(graph, level):
    # Include only known U-Net blocks. Spectrum, recurrent layers, voicing
    # and the final pitch calculation remain FP32 in both profiles.
    prefixes = ["/rmvpe/model/unet/intermediate/"]
    if level == "g":
        prefixes.extend(f"/rmvpe/model/unet/{side}/layers.{i}/"
                        for side, layers in (("encoder", range(1, 5)), ("decoder", range(4)))
                        for i in layers)
    selected = {n.name for n in graph.node if n.name.startswith(tuple(prefixes))}
    if not all(any(name.startswith(prefix) for name in selected) for prefix in prefixes):
        raise ValueError("Unsupported RMVPE U-Net layout")
    half = {x for n in graph.node if n.name in selected for x in n.output}
    weights = {w.name: w for w in graph.initializer}
    shared = {x for n in graph.node if n.name not in selected for x in n.input if x in weights}
    casts = {}
    result = []
    for node in graph.node:
        use_half = node.name in selected
        if use_half and node.op_type not in (
                "Conv", "ConvTranspose", "BatchNormalization", "Add", "Relu", "AveragePool", "Concat"):
            raise ValueError("Unsupported RMVPE U-Net operator")
        for i, x in enumerate(node.input):
            if not x:
                continue
            if x in weights and x not in shared:
                weight = weights[x]
                if use_half and weight.data_type == T.FLOAT:
                    with np.errstate(over="ignore"):
                        values = numpy_helper.to_array(weight).astype(np.float16)
                    if not np.isfinite(values).all():
                        raise ValueError("RMVPE weight outside FP16 range")
                    weight.CopyFrom(numpy_helper.from_array(values, x))
            elif (x in half) != use_half:
                if x not in casts:
                    casts[x] = "vc_boundary_" + x
                    result.append(helper.make_node("Cast", [x], [casts[x]], to=T.FLOAT16 if use_half else T.FLOAT))
                node.input[i] = casts[x]
        result.append(node)
    del graph.node[:]
    graph.node.extend(result)
    for value in graph.value_info:
        if value.name in half:
            value.type.tensor_type.elem_type = T.FLOAT16


def rtx_decoder(data: bytes) -> bytes:
    """Use FP16 for flow and synthesis convolutions without importing ORT."""
    model = onnx.load_from_string(data)
    graph = model.graph
    _, _, phase_inputs = _oscillator(graph)
    nodes = []
    groups = set()
    for i, node in enumerate(graph.node):
        if (node.op_type not in ("Conv", "ConvTranspose") or phase_inputs.intersection(node.output)
                or not node.name.startswith(("/flow/", "/dec/"))):
            nodes.append(node)
            continue
        groups.add(node.name.split("/")[1])
        # RTX uses strongly typed networks. Constant casts are folded by
        # the builder. Keep all residual additions and the oscillator FP32.
        prefix = f"vc_half_conv_{i}_"
        for j, key in enumerate(node.input):
            if key:
                node.input[j] = prefix + str(j)
                nodes.append(helper.make_node("Cast", [key], [node.input[j]], to=T.FLOAT16))
        output = node.output[0]
        node.output[0] = prefix + "out"
        nodes.append(node)
        nodes.append(helper.make_node("Cast", [node.output[0]], [output], to=T.FLOAT))
    if groups != {"flow", "dec"}:
        raise ValueError("Unrecognized RVC convolution layout")
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def convert(data: bytes, name: str, level: str, *, double_phase=False) -> bytes:
    """Keep public tensor types and specialize only stages enabled by the profile."""
    if level in ("", "a", None):
        return data
    if level not in ("e", "d", "f", "g") or name not in ("vec", "f0", "rvc"):
        raise ValueError("Unknown Hybrid precision profile or stage")
    if (name == "f0" and level in ("e", "d")) or (name == "rvc" and level == "e"):
        return data
    model = onnx.load_from_string(data)
    if name == "f0":
        _pitch(model.graph, level)
    else:
        if name == "rvc":
            _stream_sources(model)
        from onnxruntime.transformers.float16 import convert_float_to_float16
        converted = convert_float_to_float16(model, keep_io_types=True)
        if name == "rvc":
            sums = _restore_oscillator(model.graph, converted.graph)
        _sort(converted.graph, prune=name == "rvc")
        if name == "rvc" and double_phase:
            _promote(converted.graph, sums, True, "vc_fp32_")
        model = converted
    onnx.checker.check_model(model)
    return model.SerializeToString()
