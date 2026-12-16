"""Beatrice rc.0: OpenVINO networks with a separate FP64 excitation clock."""
import hashlib

import numpy as np
import onnx
from onnx import helper, TensorProto

if __package__:
    from . import ov_gpu
else:
    import ov_gpu

# Both accepted exports have the same pitch outputs. Constant folding changes
# the name of the fractional phase output in the standalone graph.
BINS = "/Where_22_output_0"
FEATURES = "/Concat_90_output_0"
CYCLES = "/Cast_120_output_0"
PITCH = (BINS, FEATURES, CYCLES, "next_phase")


def extract(model, outputs, boundary=()):
    """Slice only a validated rc.0 graph, keeping required weights and named ports."""
    graph = model.graph
    types = {v.name: v for v in (*graph.input, *graph.output)}
    samples = types["wave"].type.tensor_type.shape.dim[-1].dim_value
    frames = samples // 160
    if frames not in (38, 46, 50) or samples != 160 * frames:
        raise ValueError("Invalid Beatrice input size")
    types[BINS] = helper.make_tensor_value_info(BINS, TensorProto.INT64, [1, frames])
    types[FEATURES] = helper.make_tensor_value_info(FEATURES, TensorProto.FLOAT, [1, 3, frames])
    types[CYCLES] = helper.make_tensor_value_info(CYCLES, TensorProto.FLOAT, [frames * 240])
    needed, nodes = set(outputs), []
    for node in reversed(graph.node):
        if needed.intersection(node.output).difference(boundary):
            nodes.append(node)
            needed.update(node.input)
    inputs = [v for name, v in types.items() if name in needed and
              (name in boundary or name in ("phase", "shift_bins", "wave", "noise"))]
    part = helper.make_graph(nodes[::-1], "beatrice", inputs, [types[o] for o in outputs],
                             [v for v in graph.initializer if v.name in needed])
    return helper.make_model(part, ir_version=model.ir_version,
                             opset_imports=model.opset_import).SerializeToString(), [i.name for i in inputs]


def split(payload):
    model = onnx.load_model_from_string(payload)
    nodes = {out: n for n in model.graph.node for out in n.output}
    clocks = [n for n in model.graph.node if n.op_type == "Cast" and n.input[0] in nodes
              and nodes[n.input[0]].op_type == "Sub"
              and nodes[n.input[0]].input[0] == "/CumSum_1_output_0"]
    if len(clocks) != 1:
        raise ValueError("Unknown Beatrice phase boundary")
    clock, = clocks
    if clock.output[0] != CYCLES:
        # Canonicalize the standalone export for the common split.
        if CYCLES in nodes:
            raise ValueError("Duplicate Beatrice phase port")
        for n in model.graph.node:
            for i, name in enumerate(n.input):
                if name == clock.output[0]:
                    n.input[i] = CYCLES
        clock.output[0] = CYCLES
    front, keys = extract(model, PITCH[:2])
    render, inputs = extract(model, ["audio"], PITCH)
    if set(keys) != {"wave", "shift_bins"} or set(inputs) != {"wave", "noise", *PITCH[:3]}:
        raise ValueError("Unexpected Beatrice split ports")
    return front, render


# Keep the original FP32 quantization before doing reductions in FP64.
_EXPONENTS = (np.arange(448, dtype=np.float32) / 96).astype(np.float64)
_STEP = np.exp2(_EXPONENTS).astype(np.float32) * np.float32(55) / np.float32(24000)


def excitation(bins, phase):
    """Advance only the emitted window, excluding history and lookahead."""
    if bins.min() < 0 or bins.max() >= len(_STEP):
        raise ValueError("Invalid Beatrice pitch")
    steps = np.repeat(_STEP[bins], 240).astype(np.float64)
    origin = phase - steps[1:5760].sum()
    next_phase = phase + steps[5760:-1440].sum()
    steps[0] = np.float32(origin[0] - np.floor(origin[0]))
    cycles = steps.cumsum()
    return (cycles - np.floor(cycles)).astype(np.float32), next_phase - np.floor(next_phase)


class Session:
    def __init__(self, payload, device="CPU", *, profiling=False):
        import openvino as ov
        core = ov.Core()
        config = dict(PERFORMANCE_HINT="LATENCY", INFERENCE_PRECISION_HINT="f32")
        gpu = device != "CPU"
        target = device
        if gpu:
            if not any(device == f"GPU.{c['id']}" and c["fp32"] for c in ov_gpu.cards(core)):
                raise ValueError("Requested OpenVINO FP32 GPU unavailable")
            if ov_gpu.single_alias(core):
                target = "GPU"
        else:
            config.update(INFERENCE_NUM_THREADS=4, NUM_STREAMS=1, ENABLE_CPU_PINNING=False)
        if profiling:
            config["PERF_COUNT"] = True

        def compile_part(name, data):
            # The two most recent subgraphs are private to this Worker. A
            # different speaker, block size or device cannot reuse stale weights.
            key = ("beatrice_" + name, device, hashlib.sha256(data).digest()) if gpu and not profiling else None
            compiled = ov_gpu.cache.load(key, core, target, config) if key else None
            fresh = compiled is None
            if fresh:
                compiled = core.compile_model(core.read_model(data, b""), target, config)
            actual = list(compiled.get_property("EXECUTION_DEVICES"))
            if actual != [device] and not (target == "GPU" and actual == ["GPU"]):
                raise RuntimeError(f"Beatrice {name}: requested {device}, received {actual}")
            request = compiled.create_infer_request()
            if key and fresh:
                ov_gpu.cache.store(key, compiled)
            return request

        front, render = split(payload)
        self.front = compile_part("pitch", front)
        self.render = compile_part("render", render)

    def run(self, names, feed):
        result = self.front.infer({"wave": feed["wave"], "shift_bins": feed["shift_bins"]})
        bins = result[BINS]
        cycles, phase = excitation(bins, feed["phase"])
        audio = self.render.infer({"wave": feed["wave"], "noise": feed["noise"],
                                   BINS: bins, FEATURES: result[FEATURES], CYCLES: cycles})
        return audio["audio"], phase
