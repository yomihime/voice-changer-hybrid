"""Opt-in ROCm via ONNX Runtime MIGraphX. Only the default device is exposed."""
from functools import lru_cache

PROVIDER = "MIGraphXExecutionProvider"


@lru_cache(maxsize=1)
def available():
    # Registration is process-wide. A new Worker rechecks after installation.
    try:
        import onnxruntime as ort
        if PROVIDER not in ort.get_available_providers():
            import onnxruntime_ep_migraphx as plugin
            for name, path in zip(plugin.get_ep_names(), plugin.get_library_paths(), strict=True):
                ort.register_execution_provider_library(name, path)
        if PROVIDER not in ort.get_available_providers():
            return False
        # A loaded library may report a provider even on a machine without a GPU.
        return any(device.ep_name == PROVIDER for device in ort.get_ep_devices())
    except Exception:
        # A missing optional runtime (including native driver errors) must not
        # prevent an existing CPU/CUDA worker from starting.
        return False


def verify(session, name):
    # Reject silent whole-stage fallback. Shape operations can still run on CPU.
    assigned = {}
    for group in session.get_provider_graph_assignment_info():
        assigned[group.ep_name] = assigned.get(group.ep_name, 0) + len(group.get_nodes())
    if not assigned.get(PROVIDER):
        raise RuntimeError(f"No nodes assigned to MIGraphX for {name}")
    return assigned
