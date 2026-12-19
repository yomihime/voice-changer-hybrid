"""Isolate the effect of RMVPE precision on emitted F0 and retained phase."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from hybrid.stream import PITCH_LAG, Timeline, Window
from hybrid.tests.benchmark_stream import packets


def differences(window, reference, candidate):
    """The newest F0 frames can be revised before they reach the phase anchor."""
    h = window.hop
    start = -PITCH_LAG - window.decoded + window.phase_anchor
    delta = candidate.astype(np.float64) - reference
    steps = delta[:, start:start+h].sum(axis=1) / 100
    a, b = (x[:, -PITCH_LAG-h:-PITCH_LAG].ravel() for x in (reference, candidate))
    voiced = (a > 0) & (b > 0)
    cents = np.abs(1200 * np.log2(b[voiced] / a[voiced]))
    return dict(frames=a.size, added=int(((a == 0) & (b > 0)).sum()),
                lost=int(((a > 0) & (b == 0)).sum()), max_cents=float(cents.max(initial=0)),
                over_10_cents=int((cents > 10).sum()), octave_errors=int((cents > 1100).sum()),
                max_step_cycles=float(abs(steps).max()),
                max_drift_cycles=float(abs(np.cumsum(steps)).max()))


def capture(path, device, width, variant):
    from hybrid import torch_front, torch_backend
    operator = torch_front._operator

    def encoder_add(node, weights, *, fast=False):
        if fast and node.op_type == "Add" and "/unet/encoder/" in node.name:
            return lambda a, b: a.float() + b.float()
        return operator(node, weights, fast=fast)

    strict = variant == "fp32"
    with patch.object(torch_front, "_operator", encoder_add if variant == "encoder" else operator):
        fn = torch_front.load("f0", path, device, None if strict else "g")
    shapes = {"waveform": [1, width], "threshold": [1]}
    return torch_backend._capture("f0", fn, shapes, device, strict)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rmvpe", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--block", type=int, choices=(40, 80, 200), default=200)
    args = parser.parse_args()
    if torch.version.hip or not torch.cuda.is_available():
        parser.error("PyTorch CUDA is required")
    window = Window(args.block * 48)
    width = window.pitch_window * 160
    lane = Timeline(window, 0)
    audio = packets(args.wav, window.block)
    device = torch.device("cuda", 0)
    plans = {k: capture(args.rmvpe, device, width, k) for k in ("fp32", "g", "encoder")}
    threshold = np.array([.03], np.float32)
    traces = {key: [] for key in plans}
    timings = {key: [] for key in plans}
    names = list(plans)
    for i, pcm in enumerate(audio):
        lane.push(pcm)
        feed = dict(waveform=lane.audio[None, -width:], threshold=threshold)
        first = i % len(names)
        for key in names[first:] + names[:first]:
            start = perf_counter()
            hz = plans[key](feed)
            timings[key].append((perf_counter() - start) * 1000)
            traces[key].append(hz.copy())
    baseline = np.concatenate(traces["fp32"])
    for key, rows in traces.items():
        stats = differences(window, baseline, np.concatenate(rows))
        print(json.dumps(dict(variant=key, median_ms=float(np.median(timings[key])), **stats)))


if __name__ == "__main__":
    main()
