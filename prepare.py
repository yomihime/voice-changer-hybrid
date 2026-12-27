"""Create an optional explicit-source ONNX graph for repeatable overlapping windows."""
import argparse
from pathlib import Path
import sys

# Use this package's own converter, even with an older external torch runtime.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from model_converter.rvc import stream_graph

prepare = stream_graph.prepare_stream_graph


def checkpoint(source, destination):
    """Run only in the separate export interpreter, without loading the Worker."""
    import os
    if os.environ.get("VC_HYBRID_VARIANT") == "rtx-only":
        from model_converter.rvc.portable import export
        export(source, destination)
        return
    import tempfile

    from model_converter.rvc.codec import convert_onnx, inspect_onnx
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staging = Path(folder) / "voice.onnx"
        convert_onnx(source, staging, "fp32")
        model = inspect_onnx(staging)
        if model["embChannels"] != 768:
            raise SystemExit(3)
        if model["f0"] and model["samplingRate"] in (40000, 48000):
            prepare(staging, destination)
        else:
            staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.inspect:
        # Keep PyTorch in the selected converter environment.
        from dataclasses import asdict
        import json
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from library import _inspect_pth
        with args.destination.open("x", encoding="utf-8") as f:
            json.dump(asdict(_inspect_pth(args.source)), f)
    elif args.checkpoint:
        checkpoint(args.source, args.destination)
    else:
        prepare(args.source, args.destination)
