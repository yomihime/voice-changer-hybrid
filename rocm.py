"""Opt-in ROCm via ONNX Runtime MIGraphX. Only the default device is exposed."""
from functools import lru_cache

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


def available():
    return detect()[0] is not None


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


def probe(runtime, stage=None, model=None, frames=9600):
    """Exercise the same session and assignment checks as a dedicated worker."""
    import numpy as np
    from time import perf_counter

    start = perf_counter()
    if stage:
        run, info = runtime._ort(stage, model, frames, "ROCm", None)
        nodes = info["assigned_nodes"]
        feed = {k: np.zeros(shape, np.int64 if k in ("pitch", "p_len", "sid") else np.float32)
                for k, shape in info["inputs"].items()}
        for key, value in (("threshold", .03), ("pitch", 60), ("pitchf", 160), ("p_len", frames // 480 + 8)):
            if key in feed:
                feed[key].fill(value)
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
            raise ValueError("Invalid MIGraphX probe output")
    return dict(stage=stage or "MatMul", assigned=nodes, load_ms=(ready-start)*1000,
                first_ms=durations[0], median_ms=float(np.median(durations[1:])))


def main():
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser(description="Probe experimental MIGraphX in an isolated process")
    parser.add_argument("--stage", choices=("vec", "f0", "rvc"))
    parser.add_argument("--model", help="Prepared Hybrid ONNX graph for this stage")
    parser.add_argument("--frames", type=int, default=9600)
    args = parser.parse_args()
    if bool(args.stage) != bool(args.model):
        parser.error("supply both --stage and --model")
    try:
        if __package__:
            from . import runtime
        else:
            import runtime
        os.environ["VC_HYBRID_ROCM"] = "1"
        ep, reason = runtime.rocm.detect()
        if ep is None:
            raise RuntimeError(reason)
        print(json.dumps(dict(ok=True, **probe(runtime, args.stage, args.model, args.frames))))
        return 0
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
