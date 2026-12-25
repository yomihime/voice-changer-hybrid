"""Read two immutable RVC archives without pickle, fairseq or an exporter runtime.

Storage offsets below are specific to these SHA-256 identities. Never infer an
archive layout from a filename or reuse this reader for arbitrary voice models.
"""
from collections import namedtuple
import hashlib
from zipfile import ZipFile

import numpy as np

ARCHIVES = {
    "vec": ("hubert_base.pt", "archive", "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96"),
    "f0": ("rmvpe.pt", "rmvpe2", "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
}
Block = namedtuple("Block", "name op_type input output")


def read(name, path, *, projections=None):
    _, root, digest = ARCHIVES[name]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected {path.name} checkpoint. Verify or download the original RVC weights.")
        f.seek(0)
        with ZipFile(f) as archive:
            def tensor(index, *shape, compact=False):
                data = archive.read(f"{root}/data/{index}")
                a = np.frombuffer(data, dtype="<f2").reshape(shape)
                return a.copy() if compact else a.astype(np.float32)
            return _content(tensor, projections) if name == "vec" else _pitch(tensor)


def _content(tensor, projections=None):
    w = {}

    def norm(k, i, size=768):
        w[k + ".weight"] = tensor(i, size)
        w[k + ".bias"] = tensor(i + 1, size)

    def linear(k, i, inp=768, out=768):
        path = "/" + k.replace(".", "/").replace("layers/", "layers.")
        if projections is None:
            w[path + "/Transpose_output_0"] = tensor(i, out, inp).T.copy()
        else:
            # Keep the archive's original [out, in] order and FP16 bits.
            projections[k + ".weight"] = tensor(i, out, inp, compact=True)
        w[k + ".bias"] = tensor(i + 1, out)

    for layer, i in enumerate((2, 5, 6, 7, 8, 9, 10)):
        width = (10, 3, 3, 3, 3, 2, 2)[layer]
        w[f"hubert.feature_extractor.conv_layers.{layer}.conv.weight"] = tensor(i, 512, 512 if layer else 1, width)
    base = "/hubert/feature_extractor/conv_layers.0/layer_norm/Unsqueeze"
    w[base + "_output_0"], w[base + "_1_output_0"] = tensor(3, 512), tensor(4, 512)
    linear("hubert.feature_projection.projection", 11, 512)
    w["hubert.encoder.pos_conv_embed.conv.bias"] = tensor(13, 768)
    g, v = tensor(14, 1, 1, 128), tensor(15, 768, 48, 128)
    w["/hubert/encoder/pos_conv_embed/Mul_output_0"] = v * (g / np.sqrt(np.sum(v * v, axis=(0, 1), keepdims=True)))
    for layer in range(12):
        prefix = f"hubert.encoder.layers.{layer}."
        i = 16 + layer * 16
        for j, part in enumerate(("k", "v", "q", "out")):
            linear(prefix + "attention." + part + "_proj", i + j * 2)
        norm(prefix + "layer_norm", i + 8)
        linear(prefix + "feed_forward.intermediate_dense", i + 10, out=3072)
        linear(prefix + "feed_forward.output_dense", i + 12, inp=3072)
        norm(prefix + "final_layer_norm", i + 14)
    norm("hubert.encoder.layer_norm", 208)
    norm("hubert.feature_projection.layer_norm", 210, 512)
    return w, []


def _mel():
    knots = 700 * (10 ** np.linspace(np.log10(1 + 30/700), np.log10(1 + 8000/700), 130) - 1)
    spans = np.diff(knots)
    offset = knots[:, None] - np.arange(513)[None, :] * (16000 / 1024)
    ramp = np.maximum(0, np.minimum(-offset[:-2] / spans[:-1, None], offset[2:] / spans[1:, None])).astype("f")
    ramp *= 2 / (knots[2:] - knots[:-2])[:, None]
    return ramp


def _pitch(tensor):
    w = {"mel": _mel(), "window": np.hanning(1025)[:-1].astype("f"),
         "centers": np.arange(360, dtype="f") * 20 + 1997.379408437619}
    blocks = []
    prefix = "/rmvpe/model/unet/"

    def op(kind, *args):
        key = f"b{len(blocks)}"
        inputs = []
        for j, arg in enumerate(args):
            if not isinstance(arg, str):
                w[key + "_" + str(j)] = arg
                arg = key + "_" + str(j)
            inputs.append(arg)
        blocks.append(Block(prefix + kind + "_" + key, kind, inputs, [key]))
        return key

    # Fold inference batch normalization in FP32, including transposed kernels.
    def conv(x, inp, out, transpose=False):
        nonlocal i
        kernel = tensor(i, *((inp, out) if transpose else (out, inp)), 3, 3)
        gamma, bias, mean, var = [tensor(i + j, out) for j in range(1, 5)]
        i += 6  # skip num_batches_tracked
        scale = gamma / np.sqrt(var + 1e-5)
        kernel *= scale.reshape((1, out, 1, 1) if transpose else (out, 1, 1, 1))
        return op("Relu", op("ConvTranspose" if transpose else "Conv", x, kernel, bias - mean * scale))

    def group(x, inp, out):
        nonlocal i
        for _ in range(4):
            y = conv(conv(x, inp, out), out, out)
            if inp != out:
                x = op("Conv", x, tensor(i, out, inp, 1, 1), tensor(i + 1, out))
                i += 2
            x = op("Add", y, x)
            inp = out
        return x

    x = op("BatchNormalization", "features", *(tensor(j, 1) for j in range(4)))
    i, inp, skips = 5, 1, []
    for layer in range(5):
        prefix = f"/rmvpe/model/unet/encoder/layers.{layer}/"
        out = 16 << layer
        skips.append(group(x, inp, out))
        x = op("AveragePool", skips[-1])
        inp = out
    prefix = "/rmvpe/model/unet/intermediate/"
    for _ in range(4):
        x = group(x, inp, 512)
        inp = 512
    for layer in range(5):
        prefix = f"/rmvpe/model/unet/decoder/layers.{layer}/"
        out = 256 >> layer
        x = group(op("Concat", conv(x, inp, out, True), skips.pop()), inp, out)
        inp = out
    prefix = "/rmvpe/model/cnn/"
    if i != 729:
        raise ValueError("Unexpected RMVPE layout")
    op("Conv", x, tensor(i, 3, 16, 3, 3), tensor(i + 1, 3))

    def gates(offset, *dims):
        # ONNX GRU gate order is Z,R,H.
        r, z, h = np.split(tensor(offset, 768, *dims), 3)
        return np.concatenate((z, r, h))

    w["gru_w"] = np.stack([gates(j, 384) for j in (731, 735)])
    w["gru_r"] = np.stack([gates(j, 256) for j in (732, 736)])
    w["gru_b"] = np.stack([np.concatenate((gates(j), gates(j + 1))) for j in (733, 737)])
    w["fc"], w["bias"] = tensor(739, 360, 512).T.copy(), tensor(740, 360)
    return w, blocks
