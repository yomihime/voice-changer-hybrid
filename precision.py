"""In-memory CUDA precision profiles for specialized Hybrid ONNX graphs."""

from graphlib import TopologicalSorter

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import TensorProto as T, helper, numpy_helper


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


def supports_decoder(path) -> bool:
    """Probe a loaded slot without retaining its weights or reading sidecars."""
    try:
        _oscillator(onnx.load(str(path), load_external_data=False).graph)
        return True
    except (OSError, ValueError, DecodeError):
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
            return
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


def convert(data: bytes, name: str, level: str) -> bytes:
    """Keep public tensor types and specialize only stages enabled by the profile."""
    if level in ("", "a", None):
        return data
    if level not in ("e", "d", "f", "g") or name not in ("vec", "f0", "rvc"):
        raise ValueError("Unknown CUDA precision profile or stage")
    if (name == "f0" and level in ("e", "d")) or (name == "rvc" and level == "e"):
        return data
    model = onnx.load_from_string(data)
    if name == "f0":
        _pitch(model.graph, level)
    else:
        from onnxruntime.transformers.float16 import convert_float_to_float16
        converted = convert_float_to_float16(model, keep_io_types=True)
        if name == "rvc":
            _restore_oscillator(model.graph, converted.graph)
        _sort(converted.graph, prune=name == "rvc")
        model = converted
    onnx.checker.check_model(model)
    return model.SerializeToString()
