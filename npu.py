"""Offline Intel NPU export check. Run each graph in its own process.

No hardware inference, latency or energy result can be inferred from this
check. Compiled weights stay in memory. Use the npu or npu-decoder runtime
profile on a machine with an actual NPU for live evaluation.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__:
    from .runtime import OUTPUTS, model_paths, read_model, tier_shape, _tail_graph, ov_gpu
else:
    from runtime import OUTPUTS, model_paths, read_model, tier_shape, _tail_graph, ov_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trusted local RVC decoder ONNX")
    parser.add_argument("--pretrain", type=Path, required=True, help="Local ContentVec and RMVPE directory")
    parser.add_argument("--frames", type=int, choices=(5760, 9600), required=True)
    parser.add_argument("--platform", required=True, choices=("4000", "5010", "6010"))
    parser.add_argument("--stage", choices=OUTPUTS.keys(), required=True)
    parser.add_argument("--tier", choices=list("aedfg"), help="Use live stage lengths and waveform cropping")
    parser.add_argument("--verbose", action="store_true", help="Include OpenVINO compiler logs")
    args = parser.parse_args()

    config = {"NPU_PLATFORM": args.platform, "NPU_COMPILER_TYPE": "PLUGIN"}
    if args.verbose:
        config["LOG_LEVEL"] = "LOG_INFO"
    result = dict(mode="offline", executed=False, stage=args.stage, frames=args.frames,
                  config=config, step="read", ok=False)
    try:
        import openvino as ov

        core = ov.Core()
        result.update(openvino=ov.get_version(), devices=core.available_devices)
        path = model_paths(args.model, args.pretrain)[args.stage]
        with path.open("rb") as file:
            result["onnx_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        frames, tail = tier_shape(args.stage, args.frames, args.tier) if args.tier else (args.frames, None)
        if args.tier:
            result.update(tier=args.tier, graphFrames=frames, waveformFrames=tail)
        source = _tail_graph(path, frames, tail) if tail else path
        model, inputs, rewrites = read_model(core, args.stage, source, frames)
        if args.stage == "rvc":
            rewrites += ov_gpu.tile_phase(model, ov)
        result.update(inputs=inputs, output=list(model.output().shape), rewrites=rewrites, step="compile")
        start = time.perf_counter()
        compiled = core.compile_model(model, "NPU", config)
        result.update(compile_s=time.perf_counter() - start, step="export")
        blob = compiled.export_model().getvalue()
        if not blob:
            raise RuntimeError("OpenVINO returned an empty export")
        result.update(blob_size=len(blob), blob_sha256=hashlib.sha256(blob).hexdigest(), ok=True)
    except Exception as error:
        result["error"] = str(error)
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
