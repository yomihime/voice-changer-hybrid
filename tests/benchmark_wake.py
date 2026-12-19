"""Compare full and idle inference, including every PCM bit and the oscillator clock."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from hybrid.engine import Engine, Options
from hybrid.tests.benchmark_stream import packets


def fixture(pcm, block, extra):
    """Use real speech, exact zeros, a single PCM bit and a quiet noise ramp."""
    signal = pcm.reshape(-1)
    active = np.flatnonzero(abs(signal.astype(float)) > 128)
    if not len(active) or len(signal) - active[0] < 48000:
        raise ValueError("Expected at least a second of speech")
    speech = signal[active[0]:active[0] + 48000]
    gap = np.zeros(extra + 48000 + block, np.int16)
    rng = np.random.default_rng(7)
    breath = (rng.normal(size=4320) * np.linspace(1, 32, 4320)).astype(np.int16)
    breath[0] = 1
    parts = [speech]
    for pos in (0, block - 1, 3):
        front = (pos - sum(map(len, parts)) - gap.size) % block
        parts.extend([gap, np.zeros(front, np.int16), breath, speech])
    x = np.concatenate(parts)
    return np.pad(x, (0, 48000 + (-len(x) - 48000) % block)).reshape(-1, block)


def replay(engine, audio, options, skip):
    engine.idle_skip = skip
    engine.reset()
    output, phase, times, wake = [], [], {}, []
    previous = "active"
    for block in audio:
        output.append(engine.process(block, options))
        phase.append(engine.timeline.anchor_phase)
        mode = engine.last["activity"]
        duration = engine.last["ms"]["total"]
        times.setdefault(mode, []).append(duration)
        if block.any() and mode != "active":
            raise RuntimeError("Nonzero input skipped")
        if mode == "active" and previous != mode:
            wake.append(duration)
        previous = mode
    return np.concatenate(output), phase, times, wake


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pretrain", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--profile", default="mix-c-c-c-qe")
    parser.add_argument("--block", type=int, choices=range(40, 1001, 40), default=200)
    parser.add_argument("--extra", type=int, choices=(3, 10), default=3)
    parser.add_argument("--index", type=Path)
    args = parser.parse_args()
    os.environ["VC_HYBRID_POLICY"] = "333"
    if args.profile.startswith("cuda-all"):
        os.environ.update(VC_HYBRID_VARIANT="torch-cuda", VC_HYBRID_ACCEL="graph",
                          CUBLAS_WORKSPACE_CONFIG=":4096:8")
        import torch
        torch.backends.cudnn.deterministic = True
        torch.set_num_threads(2)
    n = args.block * 48
    opts = Options(extra=48000 * args.extra, index_rate=.5 if args.index else 0.)
    x = fixture(packets(args.wav, n), n, opts.extra)
    engine = Engine(args.model, args.pretrain, args.profile, index=args.index)
    try:
        engine.warmup(n, opts)
        original, phases, _, _ = replay(engine, x, opts, False)
        trial, next_phases, times, wake = replay(engine, x, opts, True)
    finally:
        engine.close()
    diff = int(np.count_nonzero(original != trial))
    shifts = int(np.count_nonzero(np.asarray(phases) != np.asarray(next_phases)))
    late = sum(t > args.block for t in wake)
    passing = bool(len(wake) == 3 and original.any() and not diff and not shifts and not late)
    print(json.dumps(dict(passed=passing, changedSamples=diff, changedPhases=shifts,
                          wakeMs=wake, lateWake=late,
                          p50Ms={k: float(np.median(v)) for k, v in times.items()})))
    if not passing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
