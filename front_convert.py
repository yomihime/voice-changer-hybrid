"""Offline derivation of optional Hybrid front ends from verified originals.

The installed worker already includes NumPy. Calibration uses deterministic
synthetic probes only, without CUDA, microphone input or a voice model.
"""
from pathlib import Path
import argparse
import os
import sys

if __name__ == "__main__":
    # This is a separate offline process. Never change worker inference threads.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = str(min(4, os.cpu_count() or 1))
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

if __package__:
    from . import front_bank as bank, front_weights as fw
else:
    import front_bank as bank
    import front_weights as fw


def probes(count, duration, seed):
    """Pulse trains, drifting resonances, noisy consonants and pauses at 16 kHz."""
    rate = 16000
    rng = np.random.default_rng(seed)
    n = round(rate * duration)
    t = np.arange(n) / rate
    grid = np.arange(0, duration + 0.2, 0.1)
    # Padded FFT evaluation of stable causal IIRs, including their decay.
    size = 1 << (n + 8192 - 1).bit_length()
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(size))
    for index in range(count):
        hz = np.exp(rng.uniform(np.log(73), np.log(530)))
        drift = hz * np.exp(rng.standard_normal(len(grid)) * rng.uniform(.02, .26))
        curve = np.interp(t, grid, drift) + hz * .019 * np.sin(t * 2 * np.pi * 5.1)
        pulses = (np.cumsum(curve) / rate) % 1 < curve / rate
        src = np.fft.rfft(pulses, size) / (1 - rng.uniform(.4, .97) * z)
        noise = rng.normal(size=n)
        src += np.fft.rfft(noise * 10**rng.uniform(-4, -.25), size)
        freqs = [rng.uniform(a, b) for a, b in ((230, 950), (980, 2350), (2480, 3270), (3400, 4900))]
        formants = 0
        for f in freqs:
            r = np.exp(-np.pi * rng.uniform(55, 300) / rate)
            formants += (1-r)*rng.uniform(.4, 1) / (1-2*r*np.cos(2*np.pi*f/rate)*z + r*r*z*z)
        y = np.fft.irfft(src * formants * (1-z) / (1-.98*z), size)[:n]
        y /= np.max(np.abs(y)) + 1e-9
        g = rng.uniform(.2, 1, len(grid))
        g[rng.random(len(g)) < .21] = 0
        gate = np.interp(t, grid, g)
        if index % 7 == 1:
            gate[:int(rng.uniform(.1, .5)*n)] = 0
        y *= gate
        if index % 6 == 3:
            y += np.diff(noise, prepend=0) * np.interp(t, grid, rng.uniform(0, .08, len(grid)))
        yield (y * 10**rng.uniform(-1.6, -.02) + noise * 10**rng.uniform(-6, -2)).astype("f")


def _refit(moment, importance, target, width, regularizer):
    """Eliminate channels with the smallest conditional error, then solve jointly."""
    h = moment.astype(np.float64)
    diag = np.diag_indices(len(h))
    h[diag] += regularizer * h[diag].mean()
    inv = np.linalg.inv(h)
    score = importance @ importance.T
    live = np.ones(len(h), dtype=bool)
    for _ in range(len(h) - width):
        loss = score[diag] / np.maximum(inv[diag], 1.e-30)
        loss[~live] = np.inf
        i = loss.argmin()
        live[i] = False
        col = inv[i].copy()
        v = col / col[i]
        inv -= np.outer(col, v)
        a = score[i] - .5 * v * score[i, i]
        score -= np.outer(a, v) + np.outer(v, a)
    keep = np.flatnonzero(live)
    fitted = np.linalg.solve(h[np.ix_(keep, keep)], h[keep] @ target)
    return keep, fitted.astype("<f2")


def _quantize(x, bits):
    maximum = (1 << (bits - 1)) - 1
    scale = np.maximum(np.abs(x).max(1, keepdims=True) / maximum, 2.0**-24).astype("<f2")
    q = np.rint(x / scale).clip(-maximum, maximum).astype(np.int16)
    return q, scale


def _conv2(x, w):
    # BHWC, symmetric padding at every 3x3. Limit the im2col working set.
    out, inp, k, _ = w.shape
    if k == 1:
        return x @ w[:, :, 0, 0].T
    view = sliding_window_view(np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0))), (3, 3), axis=(1, 2))
    cols = np.ascontiguousarray(view).reshape(-1, inp * 9)
    return (cols @ w.reshape(out, -1).T).reshape(*x.shape[:3], out)


def _pitch_stats(weights, blocks, progress):
    w = weights
    # Capture the first ReLU of each middle residual block. Stop at the
    # last captured signal. No decoder, GRU, or predicted pitch is needed.
    taps = {key: j for j, key in enumerate((112, *range(118, 189, 5)))}
    moments = np.zeros((16, 512, 512), np.float64)
    total = 0
    done = 0
    for hops, count in ((31, 1024), (63, 1024), (95, 512)):
        source = probes(count, hops / 100, 7283 + hops)
        for step in range(0, count, 16):
            audio = np.stack([next(source) for _ in range(16)])
            frames = sliding_window_view(np.pad(audio, ((0, 0), (512, 512)), mode="reflect"), 1024, axis=1)[:, ::160]
            spec = np.abs(np.fft.rfft(frames * w["window"])).astype("f")
            x = np.log(np.maximum(spec @ w["mel"].T, 1.e-5))[..., None]
            shortcut = None
            for j, node in enumerate(blocks[:max(taps) + 1]):
                op = node.op_type
                if op == "BatchNormalization":
                    g, b, mean, var = (w[k] for k in node.input[1:])
                    x = (x - mean) * (g / np.sqrt(var + 1.e-5)) + b
                elif op == "Conv":
                    if not node.output[0] == f"b{j}":
                        raise ValueError("Unknown calibration graph")
                    values = [w[k] for k in node.input[1:]]
                    # The final state after a skip projection is its sum
                    # with the residual, in the original graph order.
                    if node.input[0] != f"b{j-1}":
                        if shortcut is None or values[0].shape[2:] != (1, 1):
                            raise ValueError("Invalid RMVPE skip")
                        shortcut = _conv2(shortcut, values[0]) + values[1]
                    else:
                        if shortcut is None:
                            shortcut = x
                        x = _conv2(x, values[0]) + values[1]
                elif op == "Relu":
                    x = np.maximum(x, 0)
                elif op == "Add":
                    x = x + shortcut
                    shortcut = None
                elif op == "AveragePool":
                    n, h, t, c = x.shape
                    x = x.reshape(n, h//2, 2, t//2, 2, c).mean((2, 4))
                else:
                    raise ValueError("Unknown RMVPE operation")
                if j in taps:
                    z = x.reshape(-1, 512)
                    moments[taps[j]] += (z.T @ z).astype("d")
                    if j == 112:
                        total += len(z)
            done += 16
            progress(5 + done * 65 // 2560)
    return moments / total


def pitch(a, weights, blocks, progress):
    stats = _pitch_stats(weights, blocks, progress)
    packed = {}
    for j, i in enumerate(bank.MID):
        scale = a[i+7].astype("d") / np.sqrt(a[i+10].astype("d") + 1.e-5)
        w = a[i+6].astype("d").transpose(1, 0, 2, 3)
        importance = w * scale[None, :, None, None]
        importance[:, :, 1, :] *= 1.55
        keep, result = _refit(stats[j], importance.reshape(512, -1), w.reshape(512, -1), 256, .0001)
        for k in range(i, i+5):
            a[k] = a[k][keep]
        a[i+6] = result.reshape(256, 512, 3, 3).transpose(1, 0, 2, 3).copy()
        for k in (i, i+6):
            q, s = _quantize(a[k].reshape(-1, bank.GROUP).astype("f"), 6)
            packed[k] = bank.encode(6, q, s)
        progress(70 + (j + 1) * 25 // 16)
    return packed


def _gelu(x):
    # erf approximation for calibration only. The inference graph stays unchanged.
    a = np.abs(x) * np.float32(2**-.5)
    t = 1 / (1 + .3275911 * a)
    r = ((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - .284496736)*t + .254829592)*t
    return x * .5 * (1 + np.copysign(1 - r * np.exp(-a*a), x))


def _norm(x, a, i, axis=-1):
    t = x - x.mean(axis, keepdims=True)
    t *= 1 / np.sqrt((t*t).mean(axis, keepdims=True) + 1.e-5)
    return t * a[i].astype("f") + a[i+1].astype("f")


def _linear(x, a, i):
    return x @ a[i].astype("f").T + a[i+1].astype("f")


def _features(a, progress):
    """Observe the full, unmodified first layer and all subsequent activations."""
    moment = np.zeros((512, 512), dtype="d")
    observed = []
    kernels = [a[i].astype("f") for i in (2, 5, 6, 7, 8, 9, 10)]
    g, v = a[14].astype("f"), a[15].astype("f")
    weight = v * (g / np.sqrt((v*v).sum((0, 1), keepdims=True)))
    count = 0
    for j, audio in enumerate(probes(96, 3.31, 405)):
        x = sliding_window_view(audio, 10)[::5].copy() @ kernels[0][:, 0].T
        x = _gelu(_norm(x, a, 3, axis=0))
        moment += (x.T @ x).astype("d")
        count += len(x)
        if j < 80:
            for w in kernels[1:]:
                tiles = sliding_window_view(x, w.shape[2], axis=0)[::2]
                x = _gelu(tiles.copy().reshape(len(tiles), -1) @ w.reshape(512, -1).T)
            x = _linear(_norm(x, a, 210), a, 11)
            context = sliding_window_view(np.pad(x, ((64, 63), (0, 0))), 128, axis=0)
            pos = np.empty_like(x)
            for start in range(0, 768, 48):
                span = slice(start, start + 48)
                pos[:, span] = context[:, span].copy().reshape(len(x), -1) @ weight[span].reshape(48, -1).T
            observed.append(_norm(x + _gelu(pos + a[13].astype("f")), a, 208))
        progress(5 + 25*(j+1)//96)
    return moment / count, np.stack(observed)


def _project(a, start, samples, packed, count=1):
    """Grouped 12-bit feedback for K/V/Q, attention output, and the two FFN matrices."""
    features = samples.reshape(-1, samples.shape[-1]).astype("<f2").astype("f")
    mean = features.mean(0)
    features -= mean
    h = features.T @ features / len(features)
    del features
    diag = np.diag_indices(len(h))
    h[diag] += .02 * h[diag].mean()
    inv = np.linalg.inv(h)
    upper = np.linalg.cholesky((inv + inv.T) * .5).T
    group = bank.GROUP
    for i in range(start, start + 2 * count, 2):
        w = a[i].astype("f")
        q = np.empty_like(w, dtype=np.int16)
        s = np.empty((len(w), w.shape[1] // group), dtype="<f2")
        for col in range(0, w.shape[1], group):
            end = col + group
            tile = w[:, col:end]
            codes, scale = _quantize(tile, 12)
            q[:, col:end] = codes
            s[:, col//group] = scale[:, 0]
            restored = (codes.astype("f") * scale).astype("<f2")
            if end < w.shape[1]:
                coeff = np.linalg.inv(upper[col:end, col:end]) @ upper[col:end, end:]
                w[:, end:] -= (tile - restored) @ coeff
            tile[:] = restored
        a[i+1] = (a[i+1].astype("f") + (a[i].astype("f") - w) @ mean).astype("<f2")
        packed[i] = bank.encode(12, q, s)


def _attention(x, a, i):
    n, frames, _ = x.shape
    result = np.empty_like(x)
    for start in range(0, n, 4):
        portion = x[start:start+4]
        q, k, v = [_linear(portion, a, i+offset).reshape(-1, frames, 12, 64).transpose(0, 2, 1, 3)
                   for offset in (4, 0, 2)]
        p = (q @ k.swapaxes(-2, -1)) * .125
        p -= p.max(-1, keepdims=True)
        np.exp(p, out=p)
        p /= p.sum(-1, keepdims=True)
        result[start:start+4] = (p @ v).transpose(0, 2, 1, 3).reshape(portion.shape)
    return result


def content(a, progress):
    moment, x = _features(a, progress)
    w = a[5].astype("d").transpose(1, 0, 2).reshape(512, -1)
    keep, fitted = _refit(moment, w, w, 384, 1.e-5)
    for i in (2, 3, 4):
        a[i] = a[i][keep]
    a[5] = fitted.reshape(384, 512, 3).transpose(1, 0, 2).copy()
    # Use full-precision activations at each step. Only the saved bias and
    # projections change. Process one layer at a time to bound CPU memory.
    packed = {}
    for layer in range(12):
        i = 16 + layer * 16
        y = _attention(x, a, i)
        _project(a, i, x, packed, 3)
        x = _norm(x + _linear(y, a, i+6), a, i+8)
        _project(a, i+6, y, packed)
        del y
        y = np.empty((*x.shape[:-1], 3072), dtype="f")
        for k in range(0, len(x), 4):
            y[k:k+4] = _gelu(_linear(x[k:k+4], a, i+10))
        _project(a, i+10, x, packed)
        x = _norm(x + _linear(y, a, i+12), a, i+14)
        _project(a, i+12, y, packed)
        del y
        progress(30 + 65*(layer+1)//12)
    return packed


def build(pretrain, tag, output, progress):
    name, filename, _ = bank.VARIANTS[tag]
    source = pretrain / fw.ARCHIVES[name][0]
    if source.is_symlink() or output.name != filename:
        raise ValueError("Unexpected input or output")
    a = {}
    w, graph = fw.read(name, source, capture=a)
    progress(4)
    ranges = None
    if tag == "core32":
        ranges = [np.max(np.abs(w[b.input[1]]), axis=(1, 2, 3)) for b in graph
                  if b.op_type == "Conv" and "/intermediate/" in b.name and w[b.input[1]].shape[-2:] == (3, 3)]
        packed = {}
        for i in bank.QUANT_PITCH:
            a[i] = a[i][:, :, 1:2, :].copy()
    elif tag == "w256":
        packed = pitch(a, w, graph, progress)
    else:
        packed = content(a, progress)
    progress(96)
    bank.write(output, tag, a, packed, ranges=ranges)
    progress(100)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=list(bank.VARIANTS))
    parser.add_argument("output", type=Path)
    parser.add_argument("--pretrain", type=Path)
    args = parser.parse_args()
    if args.pretrain:
        last = -1

        def progress(percent):
            nonlocal last
            if percent != last:
                last = percent
                print(percent, flush=True)

        build(args.pretrain, args.tag, args.output, progress)
    else:
        name, file, _ = bank.VARIANTS[args.tag]
        if args.output.name != file:
            raise ValueError("Unexpected weight file")
        bank.arrays(name, args.output)


if __name__ == "__main__":
    main()
