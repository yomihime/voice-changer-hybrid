"""Build Hybrid's inference-only graphs from the same tensors as torch_front."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

if __package__:
    from .front_weights import ARCHIVES, read
else:
    from front_weights import ARCHIVES, read

# Bump on any change to the graph or the checkpoint interpretation.
PRODUCER = "hybrid-front-v1"


class Graph:
    def __init__(self, weights):
        self.weights = weights
        self.nodes = []
        self.constants = {}

    def __call__(self, kind, *inputs, name=None, out=None, **attrs):
        args = []
        for x in inputs:
            if not isinstance(x, str):
                a = np.asarray(x)
                if a.dtype.kind == "f":
                    a = a.astype(np.float32)
                elif a.dtype.kind in "iu":
                    a = a.astype(np.int64)
                key = a.dtype.str, a.shape, a.tobytes()
                if key not in self.constants:
                    label = "constant_" + str(len(self.constants))
                    self.constants[key] = label
                    self.weights[label] = a
                x = self.constants[key]
            args.append(x)
        out = out or f"v{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, args, [out], name=name or kind + "_" + out, **attrs))
        return out

    def finish(self, inputs, output, shape, cache=None, *, half_cache=True, planes=(), projections=None):
        def value(k, dims):
            history = k in ("cache", "history") or k.startswith("history_")
            dtype = T.FLOAT16 if history and half_cache else T.FLOAT
            return helper.make_tensor_value_info(k, dtype, dims)

        ports = [value(k, dims) for k, dims in inputs.items()]
        if projections:
            ports.extend(helper.make_tensor_value_info(k, T.FLOAT16, list(a.shape))
                         for k, a in projections.items())
        outputs = [value(output, shape)]
        if cache:
            outputs.append(value("cache", cache))
        outputs.extend(helper.make_tensor_value_info(k, T.FLOAT, [1, length, 768])
                       for k, length in planes)
        graph = helper.make_graph(self.nodes, PRODUCER, ports,
                                  outputs, [numpy_helper.from_array(a, k) for k, a in self.weights.items()])
        model = helper.make_model(graph, producer_name=PRODUCER, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        return model


def refresh_layout(frames, refresh):
    """Return (first width, number of wide layers, final width)."""
    if frames not in (165, 175, 515):
        raise ValueError("Unsupported ContentVec history length")
    if refresh in (0, 32, 64) or (frames == 165 and refresh == 48):
        return refresh, 0, refresh
    if refresh == "layer":
        return 128, 8, 32
    raise ValueError("Unsupported ContentVec refresh schedule")


def history_widths(frames, refresh):
    wide, depth, narrow = refresh_layout(frames, refresh)
    if not refresh:
        return (frames,) * 26
    return (narrow,) + (wide,) * (1 + 2 * depth) + (narrow,) * (24 - 2 * depth)


def _content(w, *, frames=0, refresh=0, split_history=False, projection_only=False, projections=None, shared=False):
    """Fixed-shape streaming history. Plane 0 is L12, 1 is the projected
    convolution, then K,V for each layer. A seed graph writes all planes.
    Only the refresh graph consumes a previous block (10 or 20 units earlier).
    """
    wide, depth, narrow = refresh_layout(frames, refresh) if frames or refresh else (0, 0, 0)
    if projection_only and (frames != 165 or refresh not in (0, 32) or split_history):
        raise ValueError("Unexpected projection history layout")
    if shared and not (split_history and (frames, refresh) in ((165, 32), (175, 32), (165, 64))):
        raise ValueError("Unexpected shared history layout")
    op = Graph(w)
    cut = frames - wide if refresh else 0
    planes = []
    past_inputs = {}

    def extend(x, plane):
        if not refresh:
            return x
        if split_history:
            past = f"history_{plane}"
            # One CPU program accepts either an empty prefix or the ring.
            # Plane 1 always supplies the position convolution's left padding.
            width = (64 if plane == 1 else "prefix") if shared else cut
            past_inputs[past] = [1, width, 768]
        else:
            past = op("Slice", "history", [plane, 10], [plane + 1, cut + 10], [0, 1])
        return op("Concat", op("Cast", past, to=T.FLOAT), x, axis=1)

    def gelu(x):
        return op("Mul", op("Mul", x, 0.5), op("Add", 1., op("Erf", op("Div", x, 2 ** 0.5))))

    def linear(x, k):
        path = "/" + k.replace(".", "/").replace("layers/", "layers.")
        weight = path + "/Transpose_output_0"
        if projections is not None:
            # Output-row tiles share the FP16 bank. Keeping the input dimension
            # intact avoids a partial reduction or a change in summation order.
            key = k + ".weight"
            if key + ".0" in projections:
                parts = []
                for i in range(4):
                    part = op("Cast", key + f".{i}", to=T.FLOAT)
                    parts.append(op("MatMul", x, op("Transpose", part, perm=[1, 0])))
                return op("Add", op("Concat", *parts, axis=2), k + ".bias")
            weight = op("Transpose", op("Cast", key, to=T.FLOAT), perm=[1, 0])
        return op("Add", op("MatMul", x, weight, name=path + "/MatMul"), k + ".bias")

    def norm(x, k, **opts):
        return op("LayerNormalization", x, k + ".weight", k + ".bias", epsilon=1e-5, **opts)

    x = op("Unsqueeze", "audio", [1])
    for i in range(7):
        x = op("Conv", x, f"hubert.feature_extractor.conv_layers.{i}.conv.weight", strides=[2 if i else 5])
        if i == 0:
            base = "/hubert/feature_extractor/conv_layers.0/layer_norm/Unsqueeze"
            x = op("InstanceNormalization", x, base + "_output_0", base + "_1_output_0", epsilon=1e-5)
            if refresh:
                # GroupNorm sees the entire window. Remaining strides multiply to 64.
                start = op("Mul", op("Shape", "history_0", start=1, end=2), [64]) if shared else [cut * 64]
                x = op("Slice", x, start, [frames * 64 + 31], [2])
        x = gelu(x)
    x = norm(op("Transpose", x, perm=[0, 2, 1]), "hubert.feature_projection.layer_norm")
    x = linear(x, "hubert.feature_projection.projection")
    if projection_only:
        # The position convolution and next step consume the same FP32
        # projection. Keep all transformer layers on the preset's query plan.
        context = (op("Concat", "history", x, axis=1, out="cache") if refresh else
                   op("Identity", x, out="cache"))
        x = context
        cut = 0
    else:
        context = extend(x, 1)
        planes.append(x)
        if refresh and not shared:
            context = op("Slice", context, [max(0, cut - 64)], [frames], [1])
    pos = op("Conv", op("Transpose", context, perm=[0, 2, 1]), "/hubert/encoder/pos_conv_embed/Mul_output_0",
             "hubert.encoder.pos_conv_embed.conv.bias", pads=[max(0, 64 - cut), 64], group=16)
    pos = op("Transpose", op("Slice", pos, [0], [-1], [2]), perm=[0, 2, 1])
    x = norm(op("Add", x, gelu(pos)), "hubert.encoder.layer_norm")
    for i in range(12):
        if depth and i == depth:
            x = op("Slice", x, [wide - narrow], [wide], [1])
            cut = frames - narrow
        layer = f"hubert.encoder.layers.{i}."
        prefix = f"/hubert/encoder/layers.{i}/"
        heads = []
        for t in "qkv":
            h = linear(x, layer + "attention." + t + "_proj")
            if t != "q" and frames and not projection_only:
                planes.append(h)
                h = extend(h, len(planes))
            heads.append(op("Transpose", op("Reshape", h, [1, -1, 12, 64]),
                            perm=[0, 2, 3, 1] if t == "k" else [0, 2, 1, 3]))
        q, k, v = heads
        scores = op("Softmax", op("MatMul", op("Mul", q, 0.125), k), axis=-1)
        y = op("Reshape", op("Transpose", op("MatMul", scores, v), perm=[0, 2, 1, 3]), [1, -1, 768])
        x = norm(op("Add", x, linear(y, layer + "attention.out_proj"), name=prefix + "Add"), layer + "layer_norm")
        y = gelu(linear(x, layer + "feed_forward.intermediate_dense"))
        x = norm(op("Add", x, linear(y, layer + "feed_forward.output_dense")), layer + "final_layer_norm",
                 name=prefix + "final_layer_norm/Add_1", out="unit12" if i == 11 and (not frames or projection_only) else None)
    if frames:
        dims = [26, frames, 768]
        inputs = {"audio": [1, frames * 320 + 160]}
        if projection_only:
            if refresh:
                inputs["history"] = [1, frames - wide, 768]
            return op.finish(inputs, "unit12", [1, frames, 768], [1, frames, 768], half_cache=False)
        if refresh and not split_history:
            inputs["history"] = dims
        # Only the persisted state is half precision. The decoder and the
        # index both consume the FP32 feature plane. The CUDA writer takes
        # a packed suffix per plane instead of copying the entire window.
        op("Identity", extend(x, 0), out="unit12")
        inputs.update(past_inputs)
        if split_history:
            # OpenVINO CPU consumes individual outputs. In particular, packing the
            # projection into a Concat can change the position convolution output.
            widths = ("suffix",) * 26 if shared else history_widths(frames, refresh)
            return op.finish(inputs, "unit12", [1, frames, 768],
                             projections=projections, planes=tuple(zip((x, *planes), widths, strict=True)))
        cache = dims
        if refresh:
            rows = wide * (1 + 2 * depth) + narrow * (25 - 2 * depth)
            cache = [1, rows, 768]
        packed = [op("Cast", part, to=T.FLOAT16) for part in (x, *planes)]
        op("Concat", *packed, axis=1 if refresh else 0, out="cache")
        return op.finish(inputs, "unit12", [1, frames, 768], cache)
    return op.finish({"audio": [1, "samples"]}, "unit12", [1, "frames", 768])


def _single_row(w, blocks):
    """Verified PT layout only. Five time pools reduce 32 bins to one."""
    kernels = [block.input[1] for block in blocks if block.op_type == "Conv"
               and block.name.startswith("/rmvpe/model/unet/intermediate/")
               and w[block.input[1]].shape[-2:] == (3, 3)]
    original = [(512, 256)] + [(512, 512)] * 31
    narrow = [(256, 256), (512, 256)] + [(256, 512), (512, 256)] * 15
    if len(set(kernels)) != 32 or [w[k].shape[:2] for k in kernels] not in (original, narrow):
        raise ValueError("Unexpected RMVPE bottleneck layout")
    for key in kernels:
        w[key] = w[key][:, :, 1:2, :].copy()


def _pitch(w, blocks, single_row=False):
    if single_row:
        _single_row(w, blocks)
    op = Graph(w)
    x = op("Pad", "waveform", [0, 512, 0, 512], mode="reflect")
    s = op("STFT", op("Unsqueeze", x, [2]), 160, "window", 1024, onesided=1, name="/rmvpe/mel_extractor/STFT")
    mag = op("Sqrt", op("ReduceSum", op("Mul", s, s), [-1], keepdims=0))
    x = op("Log", op("Clip", op("MatMul", "mel", op("Transpose", mag, perm=[0, 2, 1])), 1e-5))
    length = op("Gather", op("Shape", x), [2])
    pad = op("Mod", op("Sub", [32], op("Mod", length, [32])), [32])
    x = op("Pad", x, op("Concat", [0] * 5, pad, axis=0), mode="reflect")
    op("Unsqueeze", op("Transpose", x, perm=[0, 2, 1]), [1], out="features")
    for block in blocks:
        attrs = {}
        if block.op_type in ("Conv", "ConvTranspose"):
            attrs["pads"] = [n // 2 for n in w[block.input[1]].shape[-2:]] * 2
            if block.op_type == "ConvTranspose":
                attrs.update(strides=[2, 2], output_padding=[1, 1])
        elif block.op_type == "AveragePool":
            attrs.update(kernel_shape=[2, 2], strides=[2, 2])
        elif block.op_type == "Concat":
            attrs.update(axis=1)
        x = op(block.op_type, *block.input, name=block.name, out=block.output[0], **attrs)
    x = op("Reshape", op("Transpose", x, perm=[0, 2, 1, 3]), [-1, 1, 384])
    x = op("GRU", x, "gru_w", "gru_r", "gru_b", direction="bidirectional", hidden_size=256, linear_before_reset=1)
    x = op("Reshape", op("Transpose", x, perm=[2, 0, 1, 3]), [1, -1, 512])
    x = op("Sigmoid", op("Slice", op("Add", op("MatMul", x, "fc"), "bias"), [0], length, [1]))
    peak = op("ReduceMax", x, axes=[2], keepdims=0)
    dist = op("Abs", op("Sub", list(range(360)), op("ArgMax", x, axis=2, keepdims=1)))
    local = op("Mul", x, op("Cast", op("LessOrEqual", dist, 4), to=T.FLOAT))
    total = op("ReduceSum", local, [2], keepdims=0)
    cents = op("Div", op("ReduceSum", op("Mul", local, "centers"), [2], keepdims=0), op("Clip", total, 1e-12))
    freq = op("Mul", 10., op("Pow", 2., op("Div", cents, 1200.)))
    op("Where", op("GreaterOrEqual", peak, "threshold"), freq, 0., out="pitchf")
    return op.finish({"waveform": [1, "samples"], "threshold": [1]}, "pitchf", [1, "frames"])


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def checkpoint_digest(name, path):
    if path.suffix.lower() == ".pth":
        if __package__:
            from .front_bank import digest
        else:
            from front_bank import digest
        return digest(name, path)
    digest = ARCHIVES[name][2]
    if _digest(path) != digest:
        raise ValueError(f"Unexpected {path.name} checkpoint")
    return digest


def identity(name, path):
    return (PRODUCER + ":" + checkpoint_digest(name, path)).encode()


def build(name, path, *, single_row=False, frames=0, refresh=0, split_history=False, projection_only=False):
    w, blocks = read(name, path)
    if name == "vec":
        return _content(w, frames=frames, refresh=refresh, split_history=split_history,
                        projection_only=projection_only)
    if path.name == "rmvpe_core32.pth":
        if not single_row:
            raise ValueError("RMVPE core requires a 32-frame window")
        return _pitch(w, blocks)
    return _pitch(w, blocks, single_row)


def convert(name, path):
    # Keep derived data outside the managed weights and installation receipts.
    root = path.parent.parent / "cache" / PRODUCER / checkpoint_digest(name, path)
    target = root / ("content_vec_500.onnx" if name == "vec" else "rmvpe.onnx")
    receipt = target.with_suffix(".sha256")
    if target.is_file() and receipt.is_file() and receipt.read_bytes() == _digest(target).encode():
        return target
    data = build(name, path, single_row=path.name == "rmvpe_core32.pth").SerializeToString()
    root.mkdir(parents=True, exist_ok=True)
    _write(target, data)
    _write(receipt, hashlib.sha256(data).hexdigest().encode())
    return target
