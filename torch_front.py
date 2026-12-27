"""PyTorch execution of shared RVC checkpoints and legacy ONNX front ends."""
import hashlib

import onnx
from onnx import numpy_helper
import torch
from torch.nn import functional as F

# These adapters depend on the exact exported topology, constants and tensor names.
DIGESTS = {
    "vec": "4b31ed3d95a568fab7952de923ff7f7d3d17128ea6fce69f665509d24c3156db",
    "f0": "84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219",
}


def _upload(value, device):
    if __package__:
        from .stream import preparation
    else:
        from stream import preparation
    with preparation.device_step():
        return value.to(device)


def load(name, path, device, level):
    if path.suffix.lower() in (".pt", ".pth"):
        if __package__:
            from .front_weights import read
        else:
            from front_weights import read
        arrays, blocks = read(name, path)
        half = {k for k in arrays if level == "e" and k.startswith("/hubert/encoder/layers.")
                and k.endswith("/Transpose_output_0")}
        if level in ("f", "g"):
            half.update(k for n in blocks if n.op_type in ("Conv", "ConvTranspose")
                        and _half_block(n.name, level) for k in n.input[1:])
        weights = {}
        for k, array in arrays.items():
            value = torch.from_numpy(array)
            if k in half:
                value = value.half()
            weights[k] = value if any(t + "_proj" in k for t in "qkv") else _upload(value, device)
        if name == "vec":
            _pack_qkv(weights, device)
            return _content(weights, level, True)
        return _pitch(blocks, weights, direct=True, fast=level == "g" and not torch.version.hip)

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"PyTorch {name} requires the standard Hybrid front end")
    graph = onnx.load_model_from_string(data).graph
    del data
    # Store only the representation consumed by the GPU. In particular the
    # transformer matmuls already cast these FP32 constants on every replay.
    half = set()
    if name == "vec" and level == "e":
        half = {v.name for v in graph.initializer if v.name.startswith("/hubert/encoder/layers.")
                and v.name.endswith("/Transpose_output_0")}
    if name == "f0" and level in ("f", "g"):
        half = {key for n in graph.node if n.op_type in ("Conv", "ConvTranspose")
                and _half_block(n.name, level) for key in n.input[1:]}
    weights = {}
    packed = name == "vec"
    for v in graph.initializer:
        if v.data_type == onnx.TensorProto.FLOAT:
            cpu = torch.from_numpy(numpy_helper.to_array(v).copy())
            value = cpu.half() if v.name in half else cpu
            pending = packed and any(k + "_proj" in v.name for k in "qkv")
            weights[v.name] = value if pending else _upload(value, device)
    if name == "vec":
        if packed:
            _pack_qkv(weights, device)
        return _content(weights, level, packed)
    return _pitch(graph.node, weights, fast=level == "g" and not torch.version.hip)


def _pack_qkv(weights, device):
    # Pack on the host once. Each layer reads the full, freshly normalized
    # history once for all three projections, without caching stale keys.
    for i in range(12):
        for pattern in (f"/hubert/encoder/layers.{i}/attention/{{}}_proj/Transpose_output_0",
                        f"hubert.encoder.layers.{i}.attention.{{}}_proj.bias"):
            parts = [weights.pop(pattern.format(k)) for k in "qkv"]
            weights[pattern.format("qkv")] = _upload(torch.cat(parts, dim=-1), device)


def _tiled_stride2(x, weight):
    """Valid width-3, stride-2 convolution. Tile outputs, not input history."""
    count = (x.size(-1) - 1) // 2
    step = (count + 3) // 4
    # Consecutive tiles read one common input. Neither padding nor the
    # normalization over the complete first-layer sequence changes.
    return torch.cat([
        F.conv1d(x[..., 2*i:2*(i+step)+1].contiguous(), weight, stride=2)
        for i in range(0, count, step)
    ], dim=-1)


def _content(w, level, packed=False):
    def norm(x, name):
        return F.layer_norm(x.float(), (x.size(-1),), w[name + ".weight"], w[name + ".bias"])

    def linear(x, name):
        path = "/" + name.replace(".", "/").replace("layers/", "layers.")
        return x @ w[path + "/Transpose_output_0"] + w[name + ".bias"]

    def run(audio):
        x = audio[:, None]
        for i in range(7):
            weight = w[f"hubert.feature_extractor.conv_layers.{i}.conv.weight"]
            if packed and i and x.size(-1) > 8000 and weight.size(-1) == 3:
                x = _tiled_stride2(x, weight)
            else:
                x = F.conv1d(x, weight, stride=2 if i else 5)
            if not i:
                base = "/hubert/feature_extractor/conv_layers.0/layer_norm/Unsqueeze"
                x = F.group_norm(x, x.size(1), w[base + "_output_0"].flatten(),
                                 w[base + "_1_output_0"].flatten())
            x = F.gelu(x)
        x = norm(x.transpose(1, 2), "hubert.feature_projection.layer_norm")
        x = linear(x, "hubert.feature_projection.projection")
        pos = F.conv1d(x.transpose(1, 2), w["/hubert/encoder/pos_conv_embed/Mul_output_0"],
                       w["hubert.encoder.pos_conv_embed.conv.bias"], padding=64, groups=16)
        x = norm(x + F.gelu(pos[:, :, :-1].transpose(1, 2)), "hubert.encoder.layer_norm")
        with torch.autocast("cuda", enabled=level == "e"):
            for i in range(12):
                layer = f"hubert.encoder.layers.{i}."
                projections = (linear(x, layer + "attention.qkv_proj").chunk(3, dim=-1) if packed else
                               [linear(x, layer + "attention." + k + "_proj") for k in "qkv"])
                qkv = [p.view(1, -1, 12, 64).transpose(1, 2) for p in projections]
                y = F.scaled_dot_product_attention(*qkv).transpose(1, 2).reshape_as(x)
                x = norm(x + linear(y, layer + "attention.out_proj"), layer + "layer_norm")
                y = F.gelu(linear(x, layer + "feed_forward.intermediate_dense"))
                x = norm(x + linear(y, layer + "feed_forward.output_dense"), layer + "final_layer_norm")
        return x
    return run


def _gru(weights, recurrence, bias):
    # ONNX uses Z,R,H. PyTorch uses R,Z,H and separate input/recurrent biases.
    gru = torch.nn.GRU(weights.size(2), recurrence.size(2), batch_first=True, bidirectional=True,
                       device=weights.device)
    with torch.no_grad():
        for i, suffix in enumerate(("", "_reverse")):
            tensors = (weights[i], recurrence[i], *bias[i].chunk(2))
            for key, value in zip(("weight_ih", "weight_hh", "bias_ih", "bias_hh"), tensors):
                z, r, h = value.chunk(3)
                getattr(gru, key + "_l0" + suffix).copy_(torch.cat((r, z, h)))
    gru.flatten_parameters()
    return gru.eval()


def _half_block(name, level):
    region = name.split("/unet/")[-1]
    return (region.startswith("intermediate/") or
            level == "g" and region.startswith(("encoder/", "decoder/"))
            and not region.startswith(("encoder/layers.0/", "decoder/layers.4/")))


def _operator(node, w, *, fast=False):
    op = node.op_type
    if op in ("Conv", "ConvTranspose"):
        weight, *bias = [w[k] for k in node.input[1:]]
        # G keeps the convolution output in its native precision through
        # adjacent activations. Cast at the next precision boundary only.
        if fast:
            weight = weight.contiguous(memory_format=torch.channels_last)

        def output(x):
            return x if fast else x.float()

        if op == "ConvTranspose":
            return lambda x: output(F.conv_transpose2d(x.to(weight.dtype), weight, *bias, stride=2,
                                                       padding=1, output_padding=1))
        if (not fast and weight.is_cuda and not torch.version.hip and weight.dtype == torch.float32
                and weight.shape == (256, 128, 3, 3) and bias):
            # cuDNN can reserve ~138 MiB for this small FP32 projection.
            # Split independent output channels, never the reduction axis.
            parts = tuple(zip(weight.chunk(2), bias[0].chunk(2)))

            def project(x):
                x = x.float()
                if x.shape == (1, 128, 4, 8) and not torch.backends.cudnn.allow_tf32:
                    return torch.cat([F.conv2d(x, w, b, padding=1) for w, b in parts], 1)
                return F.conv2d(x, weight, *bias, padding=1)

            return project
        return lambda x: output(F.conv2d(x.to(weight.dtype), weight, *bias, padding=(weight.size(-2)//2, weight.size(-1)//2)))
    if op == "BatchNormalization":
        scale, bias, mean, var = (w[k] for k in node.input[1:])
        return lambda x: F.batch_norm(x, mean, var, scale, bias)
    return {"Relu": F.relu, "AveragePool": lambda x: F.avg_pool2d(x, 2),
            "Add": torch.add, "Concat": lambda *xs: torch.cat(xs, 1)}[op]


def _pitch(nodes, w, *, fast=False, direct=False):
    if direct:
        blocks = nodes
        start, end = "features", nodes[-1].output[0]
        window, mel, centers = w["window"], w["mel"], w["centers"]
        gru = _gru(w["gru_w"], w["gru_r"], w["gru_b"])
        fc, bias = w["fc"], w["bias"]
    else:
        blocks = nodes[27:345]
        window = w[nodes[3].input[2]]
        mel = w["rmvpe.mel_extractor.mel_basis"]
        start, end = nodes[26].output[0], nodes[344].output[0]
        gru = _gru(*(w[k] for k in nodes[356].input[1:4]))
        fc, bias = w[nodes[360].input[1]], w["rmvpe.model.fc.1.bias"]
        centers = w["/rmvpe/Constant_23_output_0"]
    # Keep skip connections until their last consumer, not every activation
    # until the GRU. This also bounds the captured graph's private pool.
    last = {key: i for i, n in enumerate(blocks) for key in n.input if key not in w}
    plan = []
    for i, n in enumerate(blocks):
        inputs = tuple(k for k in n.input if k in last)
        release = tuple(k for k in inputs if last[k] == i)
        plan.append((_operator(n, w, fast=fast), inputs, n.output[0], release))
    bins = torch.arange(360, device=window.device)

    def run(waveform, threshold):
        spectrum = torch.stft(waveform, 1024, 160, window=window, return_complex=True)
        x = (mel @ spectrum.abs()).clamp_min(1e-5).log()
        frames = x.size(2)
        x = F.pad(x, (0, -frames % 32), mode="reflect")
        values = {start: x.transpose(1, 2).unsqueeze(1)}
        for fn, inputs, output, release in plan:
            values[output] = fn(*(values[k] for k in inputs))
            for k in release:
                del values[k]
        x = values[end].permute(0, 2, 1, 3).flatten(2)
        salience = torch.sigmoid(gru(x)[0] @ fc + bias)[:, :frames]
        peak, index = salience.max(-1, keepdim=True)
        local = salience * ((bins - index).abs() <= 4)
        cents = (centers * local).sum(-1) / local.sum(-1).clamp_min(1e-12)
        return torch.where(peak.squeeze(-1) >= threshold, 10 * torch.exp2(cents / 1200), 0.)
    return run
