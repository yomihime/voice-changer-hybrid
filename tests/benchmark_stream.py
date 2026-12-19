"""Replay a local PCM fixture through the real PyTorch CUDA streaming engine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from threading import Barrier
from time import perf_counter, sleep
import wave

import numpy as np

from hybrid.engine import Engine, Options
from hybrid.stream import BLOCKS, OVERLAPS


def packets(path, block=9600):
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (48000, 1, 2):
            raise ValueError("Expected mono 48 kHz signed PCM16 WAV")
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    if not len(pcm):
        raise ValueError("Empty WAV")
    return np.pad(pcm, (0, -len(pcm) % block + block)).reshape(-1, block)


def measure(lanes, packets, options):
    def run(lane, pcm):
        start = perf_counter()
        lane.process(pcm, options)
        return (perf_counter() - start) * 1000, lane.last

    timings, batches, stats = [], [], []
    for lane in lanes:
        lane.reset()
    with ThreadPoolExecutor(len(lanes)) as pool:
        for i, pcm in enumerate(packets):
            start = perf_counter()
            if len(lanes) == 1:
                results = [run(lanes[0], pcm)]
            else:
                jobs = [pool.submit(run, lane, packets[(i + 17*j) % len(packets)])
                        for j, lane in enumerate(lanes)]
                results = [job.result() for job in jobs]
            batches.append(1000 * (perf_counter() - start))
            for elapsed, state in results:
                timings.append(elapsed)
                stats.append(state)
    block_ms = packets.shape[1] // 48
    return dict(lanes=len(lanes), packets=len(timings), block_ms=block_ms,
                fade_ms=stats[-1]["overlapSamples"] / 48,
                late=sum(t > block_ms for t in timings),
                late_batches=sum(t > block_ms for t in batches),
                batch_p95_ms=float(np.percentile(batches, 95)),
                p50_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings, 95)),
                p99_ms=float(np.percentile(timings, 99)), batch_p50_ms=float(np.median(batches)),
                clipped=sum(s["clipped"] for s in stats),
                gpu_features=all(s["gpuFeatures"] for s in stats),
                stage_wall_p50_ms={k: float(np.median([s["ms"][k] for s in stats]))
                                   for k in stats[0]["ms"]})


def measure_paced(lanes, packets, options, staggered):
    """Drive independent clocks. Charge stalls to the original due time."""
    period = packets.shape[1] / 48000
    for lane in lanes:
        lane.reset()

    def start():
        nonlocal origin
        origin = perf_counter() + .05

    origin = 0.
    ready = Barrier(len(lanes), action=start)

    def stream(j):
        lane = lanes[j]
        phase = j / len(lanes) if staggered else 0.
        samples = []
        ready.wait(timeout=10)
        for i in range(len(packets)):
            due = origin + (i + phase) * period
            pcm = packets[(i + 17*j) % len(packets)]
            wait = due - perf_counter()
            if wait > 0:
                sleep(wait)
            begin = perf_counter()
            lane.process(pcm, options)
            end = perf_counter()
            samples.append((end - due, end - begin, lane.last["clipped"]))
        return samples

    with ThreadPoolExecutor(len(lanes)) as pool:
        rows = np.asarray(list(pool.map(stream, range(len(lanes)))))
    elapsed = rows[:, :, 0]
    return dict(lanes=len(lanes), packets=elapsed.size, block_ms=packets.shape[1] // 48,
                fade_ms=lanes[0].last["overlapSamples"] / 48,
                p50_ms=float(1000 * np.median(elapsed)), p95_ms=float(1000 * np.percentile(elapsed, 95)),
                p99_ms=float(1000 * np.percentile(elapsed, 99)),
                process_p95_ms=float(1000 * np.percentile(rows[:, :, 1], 95)),
                late=int((elapsed > period).sum()), late_per_lane=(elapsed > period).sum(axis=1).tolist(),
                clipped=int(rows[:, :, 2].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pretrain", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--tier", choices=list("aedfg"), default="e")
    parser.add_argument("--extra", type=int, choices=(3, 10), default=3)
    parser.add_argument("--block", type=int, choices=[n // 48 for n in BLOCKS], default=200)
    parser.add_argument("--fade-ms", type=int, choices=[n // 48 for n in OVERLAPS], default=85)
    parser.add_argument("--lanes", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--seconds", type=int, help="Repeat the input for a paced endurance run")
    parser.add_argument("--pacing", choices=("burst", "sync", "staggered"), default="burst")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--residuals", choices=("stock", "grouped", "unfold"),
                        help="Select decoder execution explicitly, overriding environment flags")
    args = parser.parse_args()
    if args.residuals:
        if args.residuals == "grouped" and args.tier not in ("d", "f", "g"):
            parser.error("grouped requires D, F or G")
        if args.residuals == "unfold" and args.tier != "a":
            parser.error("unfold requires A")
        os.environ.update(VC_HYBRID_GROUPED=str(int(args.residuals == "grouped")),
                          VC_HYBRID_A_UNFOLD=str(int(args.residuals == "unfold")))
    os.environ.update(VC_HYBRID_VARIANT="torch-cuda", VC_HYBRID_ACCEL="graph", VC_HYBRID_POLICY="333")
    from hybrid.hybrid_worker import configure_cuda_workspace
    configure_cuda_workspace()
    import torch
    torch.set_num_threads(2)
    audio = packets(args.wav, args.block * 48)
    if args.seconds is not None:
        if args.pacing == "burst" or not 1 <= args.seconds <= 3600:
            parser.error("--seconds requires sync or staggered pacing and 1 to 3600 seconds")
        audio = audio[np.arange(args.seconds * 1000 // args.block) % len(audio)]
    options = Options(extra=args.extra * 48000, overlap=args.fade_ms * 48,
                      index_rate=.5 if args.index else 0., protect=.3)
    profile = "cuda-all" if args.tier == "a" else "cuda-all-" + args.tier
    with ExitStack() as stack:
        engine = Engine(args.model, args.pretrain, profile, index=args.index)
        stack.callback(engine.close)
        start = perf_counter()
        engine.process(audio[0], options)
        cold = 1000 * (perf_counter() - start)
        lanes = [engine]
        for _ in range(1, args.lanes):
            child = engine.fork()
            stack.callback(child.close)
            lanes.append(child)
        measure(lanes, audio[:12], options)
        startup_reserved = torch.cuda.max_memory_reserved() / 2**20
        torch.cuda.reset_peak_memory_stats()
        result = (measure(lanes, audio, options) if args.pacing == "burst" else
                  measure_paced(lanes, audio, options, args.pacing == "staggered"))
        result["pacing"] = args.pacing
        stages = engine.runtime.info()["stages"]
        f0, rvc = stages["f0"], stages["rvc"]
        actual = ("grouped" if rvc["groupedResiduals"] else "unfold" if rvc["unfoldResiduals"] else "stock")
        if args.residuals and actual != args.residuals:
            raise RuntimeError("Requested residual plan was not active")
        frames = rvc["inputs"]["feats"][1]
        result.update(gpu=torch.cuda.get_device_name(), torch=torch.__version__, profile=profile,
                      residuals=actual, batch_capacity=f0.get("batchCapacity", 1),
                      cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                      startup_peak_reserved_mib=startup_reserved,
                      reserved_mib=torch.cuda.memory_reserved() / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                      allocated_mib=torch.cuda.memory_allocated() / 2**20,
                      extra_s=args.extra, cold_ms=cold, index_rate=options.index_rate,
                      waveform_tf32=rvc.get("waveformTF32", False),
                      pitch_precision=f0["graphPrecision"], pitch_strict=f0["disableTF32"],
                      encoder_frames=frames, flow_frames=rvc.get("flowFrames", frames),
                      waveform_frames=rvc.get("waveformFrames", frames),
                      peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
