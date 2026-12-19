"""Compare static G decoder branch selections with the unmodified CUDA graph."""
from contextlib import contextmanager, nullcontext
from unittest.mock import patch


def plan_for(decoder, pattern):
    """One digit per upsampler. Bit j selects residual branch j (zero based)."""
    width = decoder.num_kernels
    if (not 1 <= width <= 3 or len(pattern) != decoder.num_upsamples
            or len(decoder.resblocks) != width * len(pattern)
            or any(x not in "1234567" or int(x) >= (1 << width) for x in pattern)):
        raise ValueError("Expected one nonempty branch mask per upsampler")
    return tuple(tuple(i * width + j for j in range(width) if int(x) & (1 << j))
                 for i, x in enumerate(pattern))


@contextmanager
def selection(decoder, pattern):
    """Patch only the private benchmark instance during graph capture."""
    from model_converter.rvc.models import GeneratorNSF

    if type(decoder) is not GeneratorNSF:
        raise ValueError("Benchmark requires a pitched GeneratorNSF")
    selected = plan_for(decoder, pattern)
    original = decoder.synthesize

    def stage(i, x):
        group = selected[i]
        total = decoder.resblocks[group[0]](x)
        for index in group[1:]:
            total = total + decoder.resblocks[index](x)
        return total / len(group)

    def synthesize(x, har_source, g=None):
        return original(x, har_source, g, residual_stage=stage)

    with patch.object(decoder, "synthesize", synthesize):
        yield


def capture(engine, mask):
    from hybrid import runtime, torch_backend
    r = engine.runtime
    if r.profile != "cuda-all-g" or not r.torch_cuda:
        raise ValueError("Only a dedicated benchmark G engine is supported")
    voice = r._sessions["rvc"].voice
    grouped = mask == "grouped"
    with nullcontext() if grouped else selection(voice[1].dec, mask):
        run, info = torch_backend.load_stage(
            runtime, "rvc", r.paths["rvc"], r.decoder_frames, "d", r._waveform,
            backend="CUDA", graph=True, previous=voice, grouped=grouped)
    if grouped and not info["groupedResiduals"]:
        raise ValueError("Grouped convolutions require a standard four-stage NSF decoder")
    if not info["reusedWeights"]:
        raise RuntimeError("Model changed during the experiment")
    return run


def measure(engine, samples, options, candidate):
    import numpy as np
    from time import perf_counter
    from contextlib import closing

    def step(lane, block):
        start = perf_counter()
        output = lane.process(block, options)
        return output, 1000 * (perf_counter() - start), lane.last["ms"]["decode"]

    rows = [[], []]
    with closing(engine.fork()) as other:
        other.runtime._sessions["rvc"] = candidate
        lanes = engine, other
        for lane in lanes:
            for block in samples[:8]:
                step(lane, block)
            lane.reset()
        for i, block in enumerate(samples):
            for j in ((0, 1) if i % 2 else (1, 0)):
                rows[j].append(step(lanes[j], block))
    audio, timing = [], []
    for row in rows:
        pcm, wall, decoder = zip(*row)
        audio.append(np.concatenate(pcm))
        timing.append(dict(p50_ms=float(np.median(wall)), p95_ms=float(np.percentile(wall, 95)),
                           p99_ms=float(np.percentile(wall, 99)), decoder_ms=float(np.median(decoder))))
    base, test = (a.astype(float) for a in audio)
    norm = np.linalg.norm(base)
    if not norm:
        raise ValueError("Use a non-silent speech recording")
    return audio, dict(original=timing[0], candidate=timing[1],
                       relative_error=float(np.linalg.norm(base - test) / norm),
                       rms_ratio=float(np.linalg.norm(test) / norm),
                       clipped=int(np.count_nonzero(np.abs(test) >= 32767)))


def main():
    import argparse
    from contextlib import closing
    import json
    import os
    from pathlib import Path
    import wave
    from hybrid.engine import Engine, Options
    from hybrid.tests.benchmark_stream import packets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("pretrain", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("output", type=Path, help="New directory for comparison WAVs and measurements")
    parser.add_argument("--mask", nargs="+", help="Selection by stage, e.g. 7776 or grouped. Default: leave each branch out once")
    parser.add_argument("--extra", type=int, choices=(3, 10), default=3)
    parser.add_argument("--block", type=int, choices=(40, 80, 200), default=200)
    args = parser.parse_args()
    os.environ.update(VC_HYBRID_VARIANT="torch-cuda", VC_HYBRID_ACCEL="graph",
                      VC_HYBRID_POLICY="333", VC_HYBRID_PITCH_BATCH="0", VC_HYBRID_G_GROUPED="0", VC_HYBRID_GROUPED="0")
    import torch
    torch.set_num_threads(2)
    samples = packets(args.wav, args.block * 48)
    options = Options(extra=args.extra * 48000)
    args.output.mkdir(parents=True, exist_ok=False)
    with closing(Engine(args.model, args.pretrain, "cuda-all-g")) as engine:
        engine.warmup(args.block * 48, options)
        decoder = engine.runtime._sessions["rvc"].voice[1].dec
        full = (1 << decoder.num_kernels) - 1
        count = decoder.num_upsamples
        if not 2 <= decoder.num_kernels <= 3:
            parser.error("Expected two or three branches at each stage")
        masks = args.mask or [str(full) * i + str(full ^ (1 << j)) + str(full) * (count - i - 1)
                               for i in range(count) for j in range(decoder.num_kernels)]
        for mask in dict.fromkeys([str(full) * count, *masks]):
            audio, stats = measure(engine, samples, options, capture(engine, mask))
            stats.update(mask=mask, block_ms=args.block, packets=len(samples), extra_s=args.extra,
                         gpu=torch.cuda.get_device_name(), torch=torch.__version__)
            print(json.dumps(stats), flush=True)
            (args.output / (mask + ".json")).write_text(json.dumps(stats, indent=2), encoding="utf8")
            for label, pcm in zip(("original", "selected"), audio):
                with wave.open(str(args.output / f"{mask}-{label}.wav"), "wb") as f:
                    f.setparams((1, 2, 48000, 0, "NONE", ""))
                    f.writeframes(pcm.astype("<i2", copy=False).tobytes())


if __name__ == "__main__":
    main()
