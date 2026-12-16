"""Start a loopback Host with one independent Hybrid Worker."""
import argparse
import asyncio
from importlib.util import find_spec
import os
from pathlib import Path
import sys
from uuid import uuid4

from .catalog import discover, preferred_slot
from .policy import PRECISION
from .runtime import PROFILES, model_paths


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18888)
    p.add_argument("--slot", type=int)
    p.add_argument("--profile", choices=sorted(PROFILES), default="cpu")
    p.add_argument("--fallback-cpu", action="store_true", help="Allow CPU fallback during session creation")
    p.add_argument("--pretrain-dir", type=Path, default=ROOT / "server/pretrain")
    p.add_argument("--data-dir", type=Path, default=ROOT / "server")
    p.add_argument("--watch-stdin", action="store_true")
    p.add_argument("--check", action="store_true", help="Check local files and modules without running inference")
    args = p.parse_args()
    if args.profile in PRECISION:
        if args.fallback_cpu:
            p.error("CUDA precision profiles do not support CPU fallback")
        os.environ["VC_HYBRID_ACCEL"] = "graph"
    if not 1 <= args.port <= 65535:
        p.error("Port must be between 1 and 65535")
    data = args.data_dir.resolve()
    slots = discover(data / "model_dir")
    number = args.slot if args.slot is not None else preferred_slot(data, slots)
    if number not in slots and (args.slot is not None or args.check):
        p.error(f"No matching RVC v2 F0 48 kHz ONNX slot. Available slots: {sorted(slots)}")
    pretrain = args.pretrain_dir.resolve()
    if number is not None:
        for path in model_paths(slots[number].model, pretrain).values():
            if not path.is_file():
                p.error(f"Missing local file: {path.name}")
    required = ["httpx", "starlette", "uvicorn", "websockets"]
    if args.fallback_cpu or any(x not in ("ORT", "CUDA") for x in PROFILES[args.profile]):
        required.append("openvino")
    if args.profile in PRECISION:
        required.append("onnx")
    if not args.fallback_cpu and {"ORT", "CUDA"}.intersection(PROFILES[args.profile]):
        required.append("onnxruntime")
    for name in required:
        if find_spec(name) is None:
            p.error(f"Missing Python module: {name}")
    if args.check and args.profile in PRECISION:
        from .precision import supports_decoder
        if not supports_decoder(slots[number].model):
            p.error("Unsupported decoder for the selected precision")
    if "NPU" in PROFILES[args.profile] and not args.fallback_cpu:
        import openvino as ov
        if not any(d.split(".")[0] == "NPU" for d in ov.Core().available_devices):
            p.error("No NPU found. Select --profile cpu or explicitly allow --fallback-cpu.")
    print(f"Hybrid | slot {number} | {args.profile} | CPU fallback: {args.fallback_cpu}", flush=True)
    if args.check:
        return
    from host.__main__ import Settings, serve
    os.environ.pop("VC_HYBRID_SLOT", None)
    if args.slot is not None:
        os.environ["VC_HYBRID_SLOT"] = str(number)
    os.environ.update(VC_HYBRID_PROFILE=args.profile,
                      VC_HYBRID_FALLBACK="cpu" if args.fallback_cpu else "")
    settings = Settings(str(uuid4()), args.port, ROOT / "hybrid", Path(sys.executable),
                        data, pretrain, ROOT / ".runtime/frontend")
    args.lan_ip, args.no_worker = None, False
    print(f"Starting http://127.0.0.1:{args.port} | Ctrl+C to stop", flush=True)
    try:
        asyncio.run(serve(settings, args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
