"""Offline WAV conversion and per-block latency report for Hybrid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, process_time
import wave

import numpy as np

from .engine import Engine, Options
from .policy import PRECISION
from .runtime import PROFILES, model_paths
from .stream import BLOCKS, CONTEXT, CONTEXTS, DELAY, OVERLAP, OVERLAPS, SEARCH


def pcm16(data, width):
    if width not in (2, 3, 4) or len(data) % width:
        raise ValueError("Expected 16, 24 or 32 bit integer PCM")
    if width > 2:
        return np.frombuffer(data, np.uint8).reshape(-1, width)[:, -2:].copy().view("<i2").ravel()
    return np.frombuffer(data, "<i2")


def render(engine, options, source, dest, frames, observe=None):
    with wave.open(str(source), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getframerate() != 48000:
            raise ValueError("Input must be 48 kHz mono PCM")
        width = reader.getsampwidth()
        left = reader.getnframes()
        if not left or width not in (2, 3, 4):
            raise ValueError("Expected non-empty integer PCM")
        engine.reset()
        pending = left
        skip = DELAY + min(frames, options.overlap) + SEARCH
        with wave.open(dest, "wb") as output:
            output.setparams((1, 2, 48000, left, "NONE", ""))
            while pending:
                count = min(frames, left)
                data = pcm16(reader.readframes(count), width)
                if data.size != count:
                    raise ValueError("Truncated WAV")
                left -= count
                y = engine.process(np.pad(data, (0, frames - count)), options)
                valid = y[skip:skip + pending]
                output.writeframesraw(valid.astype("<i2", copy=False).tobytes())
                if observe:
                    observe(engine.last, valid, count)
                pending -= valid.size
                skip = max(0, skip - len(y))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--pretrain", type=Path, default=Path("server/pretrain"))
    p.add_argument("--profile", choices=sorted(PROFILES), default="cpu")
    p.add_argument("--fallback-cpu", action="store_true")
    p.add_argument("--block", type=int, choices=[n // 48 for n in BLOCKS], default=200)
    p.add_argument("--extra-ms", type=int, choices=[n // 48 for n in CONTEXTS], default=CONTEXT // 48)
    p.add_argument("--fade-ms", type=int, choices=[n // 48 for n in OVERLAPS], default=OVERLAP // 48)
    p.add_argument("--pitch", type=int, default=0)
    p.add_argument("--speaker", type=int, default=0)
    p.add_argument("--index", type=Path)
    p.add_argument("--index-rate", type=float, default=0.)
    p.add_argument("--protect", type=float, default=.5)
    p.add_argument("--rms-mix", type=float, default=Options.rms_mix)
    p.add_argument("--volume-mode", choices=("rms", "sqrt", "off"), default=Options.volume_mode)
    p.add_argument("--rmvpe-threshold", type=float, default=Options.rmvpe_threshold)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.profile in PRECISION:
        if args.fallback_cpu:
            p.error("CUDA precision profiles do not support CPU fallback")
        from .precision import supports_decoder
        if not supports_decoder(args.model):
            p.error("Unsupported decoder for the selected precision")
        os.environ["VC_HYBRID_ACCEL"] = "graph"
    if args.destination.exists() or (args.report and (args.report.exists() or
            args.report.resolve() == args.destination.resolve())):
        p.error("Use new, distinct output paths")
    options = Options(args.pitch, args.speaker, args.index_rate, args.protect, args.rms_mix,
                      args.extra_ms * 48, args.fade_ms * 48, args.volume_mode, args.rmvpe_threshold)
    engine = Engine(args.model, args.pretrain, args.profile, args.index,
                    fallback="cpu" if args.fallback_cpu else None)
    rows = []
    def record(stats, y, count):
        rms = float(np.sqrt(np.mean(np.square(y.astype(float))))) / 32768.
        rows.append(dict(stats, read=count, written=len(y), rms=rms))
    try:
        start = perf_counter()
        engine.warmup(args.block * 48, options)
        warm = perf_counter() - start
        start, cpu = perf_counter(), process_time()
        file = args.destination.open("xb")
        try:
            with file:
                render(engine, options, args.source, file, args.block * 48,
                       record if args.report else None)
        except BaseException:
            args.destination.unlink(missing_ok=True)
            raise
        elapsed, cpu = perf_counter() - start, process_time() - cpu
        if args.report:
            paths = dict(model_paths(args.model, args.pretrain), source=args.source, output=args.destination)
            if args.index:
                paths["index"] = args.index
            ms = np.array([r["ms"]["total"] for r in rows])
            report = dict(engine=engine.info(), options=vars(options), blockMs=args.block,
                          hashes={k: digest(v) for k, v in paths.items()}, startupSeconds=warm,
                          wallSeconds=elapsed, cpuSeconds=cpu, firstMs=ms[0],
                          firstAudible=next((i for i, r in enumerate(rows) if r["rms"] > .001), None),
                          percentilesMs=dict(zip(("p50", "p95", "p99"), np.percentile(ms, [50, 95, 99]))),
                          overBudget=int((ms > args.block).sum()), rtf=float(ms.mean() / args.block),
                          blocks=rows)
            with args.report.open("x", encoding="utf-8") as f:
                json.dump(report, f, allow_nan=False, indent=2)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
