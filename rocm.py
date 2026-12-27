"""Opt-in PyTorch HIP and ONNX Runtime MIGraphX. Only the default device is exposed."""
from functools import lru_cache
import os
from pathlib import Path

PROVIDER = "MIGraphXExecutionProvider"


def _device(ort):
    return next((ep for ep in ort.get_ep_devices()
                 if ep.ep_name == PROVIDER and ep.device.type == ort.OrtHardwareDeviceType.GPU), None)


@lru_cache(maxsize=1)
def detect():
    # Registration is process-wide. A new Worker rechecks after installation.
    try:
        import onnxruntime as ort
        ep = _device(ort)
        if ep is None and PROVIDER not in ort.get_available_providers():
            import onnxruntime_ep_migraphx as plugin
            # Some packages register on import. Plugin EPs need not appear in
            # the list of providers compiled into the runtime.
            ep = _device(ort)
            if ep is None:
                for name, path in zip(plugin.get_ep_names(), plugin.get_library_paths(), strict=True):
                    ort.register_execution_provider_library(name, path)
                ep = _device(ort)
        if ep is None:
            return None, "No MIGraphX GPU was enumerated"
        if not hasattr(ort.SessionOptions, "add_provider_for_devices") and PROVIDER not in ort.get_available_providers():
            return None, "This runtime cannot bind plugin devices"
        return ep, ""
    except Exception as exc:
        # A missing optional runtime (including native driver errors) must not
        # prevent an existing CPU/CUDA worker from starting.
        return None, f"{type(exc).__name__}: {exc}"


@lru_cache(maxsize=1)
def hip_available():
    try:
        import torch
        return bool(torch.version.hip and torch.cuda.is_available() and torch.cuda.device_count())
    except Exception:
        return False


def use_hip():
    return os.environ.get("VC_HYBRID_ROCM") == "1" and hip_available()


def available():
    return use_hip() or detect()[0] is not None


def bind(options):
    ep, reason = detect()
    if ep is None:
        raise RuntimeError(f"ROCm requires an enabled MIGraphX device ({reason})")
    if hasattr(options, "add_provider_for_devices"):
        options.add_provider_for_devices([ep], {})
        # An explicit providers list overrides the selected device in ORT.
        return None
    return [PROVIDER, "CPUExecutionProvider"]


def verify(session, name):
    # Reject silent whole-stage fallback. Shape operations can still run on CPU.
    assigned = {}
    for group in session.get_provider_graph_assignment_info():
        assigned[group.ep_name] = assigned.get(group.ep_name, 0) + len(group.get_nodes())
    if not assigned.get(PROVIDER):
        raise RuntimeError(f"No nodes assigned to MIGraphX for {name}")
    return assigned


def _matrix():
    from onnx import TensorProto, helper

    ports = [helper.make_tensor_value_info(key, TensorProto.FLOAT, [64, 64]) for key in ("x", "y", "z")]
    graph = helper.make_graph([helper.make_node("MatMul", ["x", "y"], ["z"])],
                              "probe", ports[:2], ports[2:])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9).SerializeToString()


def checked_graph(eager, capture, inputs):
    """Validate two different inputs, including reuse of the captured buffers."""
    import numpy as np
    import torch
    if not all(callable(getattr(torch.cuda, api, None)) for api in ("CUDAGraph", "graph", "Stream")):
        return eager, "unavailable"
    try:
        replay = capture()
        for step in (0, 1):
            feed = {key: np.zeros(shape, np.int64 if key in ("pitch", "p_len", "sid") else np.float32)
                    for key, shape in inputs.items()}
            rng = np.random.default_rng(step)
            for key, value in feed.items():
                if key == "p_len":
                    value.fill(inputs["feats"][1])
                elif key in ("pitch", "pitchf", "threshold"):
                    value.fill({"pitch": 60, "pitchf": 160 + 10 * step, "threshold": .03}[key])
                elif key != "sid":
                    value[:] = rng.normal(0, .05, value.shape)
            expected = eager(feed)
            actual = replay(feed)
            if (actual.shape != expected.shape or not np.isfinite(actual).all()
                    or not np.allclose(actual, expected, rtol=1e-4, atol=1e-5)):
                return eager, "output_mismatch"
        return replay, None
    except (RuntimeError, AttributeError, NotImplementedError, TypeError) as exc:
        # A later warmup still has to succeed on HIP. Never fall back to CPU.
        return eager, type(exc).__name__


def load_stage(runtime, name, path, frames, tier, waveform_frames=None, *, previous=None):
    """Prefer HIP for bundled front ends and PTH. Never retry on a CPU device."""
    level = runtime.PRECISION.get("cuda-all-" + (tier or ""), {}).get(name)
    if use_hip() and (name != "rvc" or Path(path).suffix.lower() == ".pth"):
        if __package__:
            from . import torch_backend
        else:
            import torch_backend
        options = {"previous": previous} if previous is not None else {}
        if os.environ.get("VC_HYBRID_HIP_GRAPH") == "1":
            options["graph"] = True
        return torch_backend.load_stage(runtime, name, path, frames, level, waveform_frames, **options)
    kwargs = dict(acceleration="static", waveform_frames=waveform_frames)
    if level:
        try:
            run, info = runtime._ort(name, path, frames, "ROCm", None, transform=level, **kwargs)
            info["graphPrecision"] = level
            return run, info
        except Exception as exc:
            reason = type(exc).__name__
    run, info = runtime._ort(name, path, frames, "ROCm", None, **kwargs)
    info["graphPrecision"] = "a"
    if level:
        info["tierFallback"] = reason
    return run, info


def probe(runtime, stage=None, model=None, frames=9600, tier=None):
    """Exercise the same session and assignment checks as a dedicated worker."""
    import numpy as np
    from time import perf_counter

    start = perf_counter()
    if stage:
        if not use_hip() and stage in ("vec", "f0") and Path(model).suffix.lower() in (".pt", ".pth"):
            model = runtime.graph_path(stage, model)
        if tier:
            frames, tail = runtime.tier_shape(stage, frames, tier)
        else:
            tail = None
        if tier or use_hip():
            run, info = runtime.rocm.load_stage(runtime, stage, model, frames, tier, tail)
        else:
            run, info = runtime._ort(stage, model, frames, "ROCm", None)
        nodes = {"PyTorch HIP": 1} if info.get("runtime") == "pytorch" else info["assigned_nodes"]
        feed = {k: np.zeros(shape, np.int64 if k in ("pitch", "p_len", "sid") else np.float32)
                for k, shape in info["inputs"].items()}
        for key, value in (("threshold", .03), ("pitch", 60), ("pitchf", 160), ("p_len", frames // 480 + 8)):
            if key in feed:
                feed[key].fill(value)
    elif use_hip():
        import torch
        nodes = {"PyTorch HIP": 1}
        feed = {"x": np.eye(64, dtype=np.float32), "y": np.arange(4096, dtype=np.float32).reshape(64, 64)}

        def run(inputs):
            x, y = (torch.as_tensor(inputs[key], device="cuda:0") for key in ("x", "y"))
            return (x @ y).cpu().numpy()
    else:
        session, nodes = runtime.open_ort_session("probe", _matrix(), "ROCm")
        feed = {"x": np.eye(64, dtype=np.float32), "y": np.arange(4096, dtype=np.float32).reshape(64, 64)}

        def run(inputs):
            return session.run(["z"], inputs)[0]

    ready = perf_counter()
    durations = []
    for _ in range(6):
        before = perf_counter()
        result = run(feed)
        durations.append((perf_counter() - before) * 1000)
        if not result.size or not np.isfinite(result).all() or (not stage and not np.array_equal(result, feed["y"])):
            raise ValueError("Invalid ROCm probe output")
    details = {k: info[k] for k in ("graphPrecision", "waveformFrames", "tierFallback", "waveformFallback",
                                     "acceleration", "graphFallback")
               if k in info} if stage else {}
    return dict(stage=stage or "MatMul", assigned=nodes, **details, load_ms=(ready-start)*1000,
                first_ms=durations[0], median_ms=float(np.median(durations[1:])))


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Probe experimental ROCm in an isolated process")
    parser.add_argument("--stage", choices=("vec", "f0", "rvc"))
    parser.add_argument("--model", help="Hybrid ONNX graph, standard PT front end or RVC v2 PTH for PyTorch")
    parser.add_argument("--frames", type=int, default=9600)
    parser.add_argument("--tier", choices=list("aedfg"), help="Use --frames as the PCM block length")
    parser.add_argument("--hip-graph", action="store_true", help="Probe PyTorch HIP capture and checked replay")
    args = parser.parse_args()
    if args.hip_graph and not args.stage:
        parser.error("--hip-graph requires a stage")
    if bool(args.stage) != bool(args.model):
        parser.error("supply both --stage and --model")
    if args.tier and not args.stage:
        parser.error("--tier requires a stage")
    try:
        if __package__:
            from . import runtime
        else:
            import runtime
        os.environ["VC_HYBRID_ROCM"] = "1"
        if args.hip_graph:
            if not runtime.rocm.use_hip() or (args.stage == "rvc" and Path(args.model).suffix.lower() != ".pth"):
                raise RuntimeError("HIP Graph requires PyTorch HIP and a supported stage (PTH for rvc)")
            os.environ["VC_HYBRID_HIP_GRAPH"] = "1"
        if not runtime.rocm.available():
            raise RuntimeError("No PyTorch HIP GPU or MIGraphX device: " + runtime.rocm.detect()[1])
        print(json.dumps(dict(ok=True, **probe(runtime, args.stage, args.model, args.frames, args.tier))))
        return 0
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
