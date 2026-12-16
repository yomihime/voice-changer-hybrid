"""Single-stream ONNX sessions for fixed-size, 48 kHz RVC blocks."""

import os
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from weakref import WeakValueDictionary

import numpy as np


if __package__:
    from . import cuda_binding, rocm
    from .stream import GRAPH_FRAMES
    from .policy import PRECISION, ROUTES, parse_mix, ov_gpu, ov_half
else:
    import cuda_binding, rocm
    from stream import GRAPH_FRAMES
    from policy import PRECISION, ROUTES, parse_mix, ov_gpu, ov_half


PROFILES = {
    **ROUTES,
    "npu": ("NPU", "NPU", "NPU"),
    "npu-vec": ("NPU", "CPU", "CPU"),
    "npu-f0": ("CPU", "NPU", "CPU"),
    "npu-decoder": ("CPU", "CPU", "NPU"),
}
OUTPUTS = {"vec": "unit12", "f0": "pitchf", "rvc": "audio"}


def model_paths(model, pretrain):
    return {
        "vec": Path(pretrain) / "content_vec_500.onnx",
        "f0": Path(pretrain) / "rmvpe.onnx",
        "rvc": Path(model),
    }


def input_shapes(name, frames, ports):
    if frames not in GRAPH_FRAMES:
        raise ValueError("Unsupported Hybrid graph length")
    # 80 ms of decoder context. RMVPE produces one extra frame at the right edge.
    n = frames // 480 + 8
    shapes = {
        "vec": {"audio": [1, frames // 3 + 3680]},
        "f0": {"waveform": [1, (n - 1) * 160], "threshold": [1]},
        "rvc": {"feats": [1, n, 768], "p_len": [1], "pitch": [1, n],
                "pitchf": [1, n], "sid": [1]},
    }[name]
    if name == "rvc" and set(ports) == {"feats", "p_len", "sid"}:
        del shapes["pitch"], shapes["pitchf"]
    if name == "rvc" and "noise" in ports:
        shapes.update(noise=[1, 192, n], excitation=[1, n * 480, 1], phase=[1, 1, 1])
    if set(shapes) != ports:
        raise ValueError(f"Unexpected {name} inputs {ports}, expected {list(shapes)}")
    return shapes


def _rewrite_flow(model, ov, length):
    """Rewrite only the complete set of four RVC channel reversals in memory."""
    names = {f"/flow/flows.{i}/Slice" for i in (1, 3, 5, 7)}
    ops = model.get_ordered_ops()
    if any(op.get_type_name() == "FakeQuantize" for op in ops):
        return 0  # Keep the original QDQ graph.
    targets = [op for op in ops if op.friendly_name in names]
    if len(targets) != len(names) or {op.friendly_name for op in targets} != names:
        return 0
    reverse = np.arange(191, -1, -1, dtype=np.int64)
    for op in targets:
        if op.get_type_name() != "Slice" or len(op.input_values()) != 5:
            return 0
        x = op.input_value(0)
        if x.partial_shape.is_dynamic or list(x.shape) != [1, 192, length]:
            return 0
        args = [value.get_node() for value in op.input_values()[1:]]
        if any(arg.get_type_name() != "Constant" for arg in args):
            return 0
        values = [arg.get_data() for arg in args]
        if any(a.shape != (1,) or a.dtype.kind != "i" for a in values):
            return 0
        start, end, step, axis = (int(a[0]) for a in values)
        if axis != 1 or step != -1 or not np.array_equal(np.arange(192)[start:end:step], reverse):
            return 0
    for op in targets:
        gather = ov.opset13.gather(op.input_value(0), reverse, np.int64(1))
        op.output(0).replace(gather.output(0))
    return len(targets)


def read_model(core, name, path, frames):
    """Prepare identical graphs for live sessions and the offline NPU check."""
    import openvino as ov

    model = core.read_model(path)
    shapes = input_shapes(name, frames, {port.any_name for port in model.inputs})
    model.reshape(shapes)
    rewrites = 0
    if name == "vec":
        model = ov.Model([model.output("unit12")], model.get_parameters())
    elif name == "rvc":
        rewrites = _rewrite_flow(model, ov, shapes["feats"][1])
    model.output(OUTPUTS[name])
    if len(model.outputs) != 1 or model.output().partial_shape.is_dynamic:
        raise ValueError(f"{name} requires a single static {OUTPUTS[name]} output")
    return model, shapes, rewrites


class _Request:
    """A new infer request per engine, even when the compiled graph is shared."""

    def __init__(self, compiled):
        self.compiled = compiled
        self.request = compiled.create_infer_request()

    def __call__(self, feed):
        return self.request.infer(feed, share_inputs=True, share_outputs=False)[0]


@dataclass(frozen=True)
class _Graph:
    key: tuple
    handle: object
    metadata: dict

    def bind(self, name, frames):
        info = dict(self.metadata)
        if info["runtime"] == "openvino":
            return _Request(self.handle), info
        # ORT sessions receive independent feeds. Each owner has its own run counters.
        info["inputs"] = input_shapes(name, frames, set(info["inputs"]))
        return self.handle, info


def _graph_key(name, device, path, frames, transform=None, device_id=0):
    if device not in ("CPU", "CUDA", "ORT") and not device.startswith("GPU."):
        return None
    stat = path.stat()
    return (name, device, path.resolve(), stat.st_ino, stat.st_size, stat.st_mtime_ns, transform,
            device_id if device == "CUDA" else None,
            frames if device == "CPU" or device.startswith("GPU.") or (device == "CUDA" and os.environ.get("VC_HYBRID_ACCEL") in
                                          ("graph", "static", "bound")) else None)


def _stateless(model):
    # Separate requests may still advance a compiled random operator's state.
    # Reject nested graphs too, as their bodies aren't in get_ordered_ops().
    unsafe = {"RandomUniform", "Multinomial", "ReadValue", "Assign", "Loop", "If", "TensorIterator"}
    return all(op.get_type_name() not in unsafe for op in model.get_ordered_ops())


def _openvino(core, name, path, frames, device, *, half=False):
    import openvino as ov

    is_gpu = device.startswith("GPU.")
    if is_gpu and not any(device == f"GPU.{c['id']}" and c["fp16" if half else "fp32"]
                          for c in ov_gpu.cards(core)):
        raise ValueError("OpenVINO GPU or requested precision unavailable")
    key = None
    if is_gpu and os.name == "nt" and "VC_HYBRID_POLICY" in os.environ:
        key = _graph_key(name, device, path, frames, "h" if half else None)
    model, shapes, rewrites = read_model(core, name, path, frames)
    if is_gpu and name == "rvc":
        rewrites += ov_gpu.prepare_decoder(model, ov)
    cfg = {"PERFORMANCE_HINT": "LATENCY"}
    if device != "NPU":
        cfg["INFERENCE_PRECISION_HINT"] = "f16" if half else "f32"
    if device == "CPU":
        cfg.update(INFERENCE_NUM_THREADS=4, NUM_STREAMS=1, ENABLE_CPU_PINNING=False)
    stateless = (device == "CPU" or is_gpu) and _stateless(model)
    target = "GPU" if is_gpu and ov_gpu.single_alias(core) else device
    if not stateless:
        key = None
    compiled = ov_gpu.cache.load(key, core, target, cfg) if key else None
    imported = compiled is not None
    try:
        if not imported:
            compiled = core.compile_model(model, target, cfg)
    except RuntimeError as exc:
        # Some GPU plugins lack a native GRUSequence kernel. Keep every
        # operation on the requested GPU and retry only this known graph.
        if not (is_gpu and name == "f0" and "grusequence" in str(exc).lower()
                and ov_gpu.expand_pitch_gru(model, ov)):
            raise
        rewrites += 1
        compiled = core.compile_model(model, target, cfg)
    actual = list(compiled.get_property("EXECUTION_DEVICES"))
    if target == "GPU" and actual == ["GPU"]:
        actual = [device]
    if len(actual) != 1 or not (actual[0] == device or (not is_gpu and actual[0].startswith(device + "."))):
        raise RuntimeError(f"Requested {device} for {name}, OpenVINO reports {actual}")
    if key and key != _graph_key(name, device, path, frames, "h" if half else None):
        raise ValueError("Model changed during GPU initialization")
    if key and not imported:
        ov_gpu.cache.store(key, compiled)
    return _Request(compiled), dict(device=actual[0], runtime="openvino", version=ov.get_version(),
                                    inputs=shapes, rewrites=rewrites, options=cfg, stateless=stateless)


def _stateless_onnx(path):
    """Only share standard, flat inference graphs with no implicit generators."""
    import onnx

    model = onnx.load(path, load_external_data=False)
    unsafe = {"Bernoulli", "Dropout", "Multinomial", "Loop", "Scan", "If"}
    return (not model.functions and not model.training_info
            and all(not t.external_data for t in model.graph.initializer)
            and all(n.domain in ("", "ai.onnx") and n.op_type not in unsafe
                    and not n.op_type.startswith("Random")
                    and all(a.type not in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                            for a in n.attribute)
                    for n in model.graph.node))


class _CudaStream:
    """Own a non-blocking CUDA stream for the lifetime of both ORT stages."""

    def __init__(self, directory):
        import ctypes

        if os.name != "nt" or not directory:
            raise ValueError("CUDA streams require HYBRID_CUDA_DLL_DIR on Windows")
        directory = Path(directory).resolve(strict=True)
        libraries = [directory / f"cudart64_{version}.dll" for version in (13, 12)]
        found = [dll for dll in libraries if dll.is_file()]
        if len(found) != 1:
            raise RuntimeError("Set HYBRID_CUDA_DLL_DIR to one CUDA runtime directory")
        self.library = ctypes.CDLL(str(found[0]))
        handle = ctypes.c_void_p()
        # Explicit streams are only used by the original device-zero route.
        with cuda_binding.cuda_device(self.library, 0):
            if self.library.cudaStreamCreateWithFlags(ctypes.byref(handle), 1) or not handle.value:
                raise RuntimeError("Could not create CUDA stream")
        self.handle = handle

    def __del__(self):
        if hasattr(self, "handle"):
            with cuda_binding.cuda_device(self.library, 0):
                self.library.cudaStreamDestroy(self.handle)


class _OrtRun:
    def __init__(self, session, stream, output, half, device_id=None):
        self.stream = stream
        self.session = session
        self.output = output
        self.half = half
        self.device_id = device_id
        self.cuda = cuda_binding.cuda_runtime() if device_id is not None else None

    def __call__(self, feed):
        if self.half:
            feed = {**feed, "feats": feed["feats"].astype(np.float16)}
        with cuda_binding.cuda_device(self.cuda, self.device_id):
            return self.session.run([self.output], feed)[0]

    def __del__(self):
        # ORT borrows user_compute_stream. Drop the session before its owner.
        self.session = None


def _ort(name, path, frames, device, cuda_dll_dir, stream=None, *, acceleration="", transform=None, device_id=0):
    fuse = name == "f0" and acceleration == "graph" and os.environ.get("VC_HYBRID_GPU_PITCH", "1") != "0"
    args = name, path, frames, device, cuda_dll_dir, stream, acceleration, transform, device_id
    if fuse:
        try:
            return _session(*args, fuse=True)
        except Exception:
            # Older providers may not capture the added reduction nodes. Keep
            # the requested precision and the original CUDA graph in that case.
            pass
    return _session(*args, fuse=False)


def open_ort_session(name, source, device, cuda_dll_dir=None, stream=None, acceleration="", device_id=0, *, tf32=None):
    """Construct and verify a session without assuming an RVC tensor signature."""
    if device not in ("ORT", "CUDA", "ROCm"):
        raise ValueError(f"Unknown ONNX Runtime device {device}")
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if device == "ROCm":
        if os.environ.get("VC_HYBRID_ROCM") != "1":
            raise RuntimeError("ROCm requires an enabled MIGraphX device")
        providers.insert(0, rocm.PROVIDER)
    if device == "CUDA":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDA requires an ONNX Runtime build with CUDAExecutionProvider")
        if cuda_dll_dir:
            ort.preload_dlls(directory=str(Path(cuda_dll_dir).resolve(strict=True)))
        # Shape operations may be assigned to CPU even when CUDA is active.
        providers.insert(0, "CUDAExecutionProvider")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    if device in ("CUDA", "ROCm"):
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    for kind in ("intra", "inter"):
        options.add_session_config_entry(f"session.{kind}_op.allow_spinning", "0")
    cuda_options = {"device_id": str(device_id)}
    if stream is not None:
        cuda_options.update(user_compute_stream=str(stream.handle.value), do_copy_in_default_stream="1")
    if tf32 is not None:
        cuda_options["use_tf32"] = str(int(tf32))
    if acceleration == "graph":
        cuda_options["enable_cuda_graph"] = "1"
    requested = [(providers[0], cuda_options), *providers[1:]] if device == "CUDA" else providers
    if device == "ROCm":
        requested = rocm.bind(options)
    dll = cuda_binding.cuda_runtime() if device == "CUDA" else None
    with cuda_binding.cuda_device(dll, device_id):
        session = ort.InferenceSession(source, sess_options=options, providers=requested)
    session.disable_fallback()
    actual = session.get_providers()
    if actual != providers and not (device == "ROCm" and actual == [rocm.PROVIDER]):
        raise RuntimeError(f"Requested {providers} for {name}, ONNX Runtime reports {actual}")
    assigned = rocm.verify(session, name) if device == "ROCm" else {}
    if device == "CUDA":
        if stream is not None:
            bound = session.get_provider_options()["CUDAExecutionProvider"]
            if (bound.get("has_user_compute_stream") != "1"
                    or bound.get("user_compute_stream") != str(stream.handle.value)):
                raise RuntimeError("CUDA stream binding failed")
        for group in session.get_provider_graph_assignment_info():
            assigned[group.ep_name] = assigned.get(group.ep_name, 0) + len(group.get_nodes())
        if not assigned.get("CUDAExecutionProvider"):
            raise RuntimeError(f"No nodes assigned to CUDA for {name}")
        bound = session.get_provider_options()["CUDAExecutionProvider"]
        if str(bound.get("device_id")) != str(device_id):
            raise RuntimeError(f"CUDA device binding failed for {name} on device {device_id}")
        if acceleration == "graph" and (assigned.get("CPUExecutionProvider") or bound.get("enable_cuda_graph") != "1"):
            raise RuntimeError("CUDA graph unavailable for this partition")
    return session, assigned


def _session(name, path, frames, device, cuda_dll_dir, stream, acceleration, transform, device_id, *, fuse):
    import onnxruntime as ort

    source = str(path)
    rewritten = False
    if acceleration:
        source, rewritten = cuda_binding.specialize(path, name, frames, input_shapes, acceleration == "graph")
        if transform:
            if __package__:
                from .precision import convert
            else:
                from precision import convert
            source = convert(source, name, transform)
        if acceleration == "graph":
            if fuse and isinstance(source, bytes):
                source = cuda_binding.condition_pitch(source, frames // 480 + 8)
    session, assigned = open_ort_session(name, source, device, cuda_dll_dir, stream, acceleration, device_id)
    actual = session.get_providers()
    ports = {port.name: port.type for port in session.get_inputs()}
    if name == "f0":
        ports.pop("vc_f0_control", None)
    shapes = input_shapes(name, frames, ports.keys())
    if OUTPUTS[name] not in {port.name for port in session.get_outputs()}:
        raise ValueError(f"Missing {OUTPUTS[name]} output for {name}")

    if acceleration in ("bound", "graph"):
        run = cuda_binding.Bound(session, OUTPUTS[name], acceleration == "graph", name, frames, stream, device_id)
        # ORT captures during the first run, after session construction. Probe
        # here while _load can still choose ordinary CUDA for just this stage.
        feed = {k: np.zeros(shape, np.int64 if k in ("pitch", "p_len", "sid") else np.float32)
                for k, shape in shapes.items()}
        if name == "rvc":
            feed["p_len"].fill(frames // 480 + 8)
            if "pitch" in feed:
                feed["pitch"].fill(1)
        if name == "f0":
            feed["threshold"].fill(.03)
        if not np.isfinite(run(feed)).all():
            raise RuntimeError("Invalid CUDA capture output")
    else:
        run = _OrtRun(session, stream, OUTPUTS[name], ports.get("feats") == "tensor(float16)",
                      device_id if device == "CUDA" else None)
    return run, dict(device="CPU" if device == "ORT" else device, runtime="onnxruntime",
                     acceleration=acceleration or "off", stftConv=rewritten,
                     version=ort.__version__, inputs=shapes, providers=actual, assigned_nodes=assigned)


class Runtime:
    """One synchronous stream. Serialize configure/run/close in the owning engine."""

    def __init__(self, model, pretrain, profile="cpu", *, devices=None, fallback=None, cuda_dll_dir=None):
        mix = parse_mix(profile)
        if (not mix and profile not in PROFILES) or fallback not in (None, "cpu"):
            raise ValueError("Invalid Hybrid profile or fallback")
        if mix and (devices or fallback):
            raise ValueError("Explicit Hybrid routes cannot use fallback or device overrides")
        self.paths = model_paths(model, pretrain)
        self.profile = profile
        self.route, self.transforms, self.device_ids = mix or (PROFILES[profile], PRECISION.get(profile, {}), {})
        if self.transforms and (devices or fallback or os.environ.get("VC_HYBRID_ACCEL") != "graph"):
            raise ValueError("Hybrid precision presets require CUDA Graph without fallback or device overrides")
        self.devices = dict(zip(OUTPUTS, self.route))
        self.ov_half = ov_half(profile)
        for name, device in (devices or {}).items():
            if name not in OUTPUTS or not re.fullmatch(r"CPU|GPU\.\d+|NPU|CUDA|ORT", device):
                raise ValueError(f"Invalid Hybrid device mapping {name}={device}")
            self.devices[name] = device
        if not mix:
            self.device_ids = {k: 0 for k, device in self.devices.items() if device == "CUDA"}
        self.cuda_dll_dir = cuda_dll_dir or os.environ.get("HYBRID_CUDA_DLL_DIR")
        self.parallel = os.environ.get("VC_HYBRID_PARALLEL", "") if profile == "cuda-vec" else ""
        if "VC_HYBRID_POLICY" in os.environ and (mix or profile in ROUTES) and profile != "cpu":
            self.parallel = "threads"
        if self.parallel not in ("", "serial", "threads", "streams"):
            raise ValueError("Unknown Hybrid parallel mode")
        self.fallback = fallback
        self.close()

    def close(self):
        self._sessions = {}
        self._features = None
        self._pitch = None
        self._stages = {}
        self._graphs = {}
        self._reuse = {}
        # The last lane to close releases its decoder. Only the loaded slot
        # stays pinned by the exclusive stream.
        self._decoders = WeakValueDictionary()
        self._reason = None
        self.frames = self.decoder_frames = self.pitch_frames = None

    def reuse_from(self, active, standby):
        if "VC_HYBRID_POLICY" in os.environ and not active._reason:
            # Recheck graph identity, device and static dimensions in _load.
            self._reuse.update({graph.key: graph for k, graph in active._graphs.items()
                                if graph.metadata.get("stateless") and graph.key[1] == self.devices[k]})
            if standby and standby.metadata.get("stateless") and standby.key[1] == self.devices["rvc"]:
                self._reuse[standby.key] = standby
            return
        if active.profile == self.profile and not active._reason and not self.parallel:
            self._reuse = {graph.key: graph for graph in active._graphs.values()}
            if standby:
                self._reuse[standby.key] = standby

    def _key(self, name, path, frames):
        precision = "h" if name in self.ov_half else self.transforms.get(name)
        return _graph_key(name, self.devices[name], path, frames, precision, self.device_ids.get(name))

    def decoder(self):
        return self._graphs.get("rvc") if not self._reason else None

    @property
    def can_share(self):
        return ((self.profile == "cpu" or bool(self.parallel)) and not self._reason and self.frames is not None
                and tuple(self.devices.values()) == self.route
                and all(name in self._graphs
                        and self._graphs[name].metadata.get("stateless") is True for name in OUTPUTS))

    def fork(self, model=None, *, separate_cuda=False, vec=None):
        """Admission is serialized by the transport, independently of lane inference."""
        if (not self.can_share or (self.parallel == "streams" and model is not None)
                or (separate_cuda and self.parallel != "streams")):
            raise ValueError("Shared graphs unavailable")
        child = Runtime(self.paths["rvc"] if model is None else model, self.paths["vec"].parent,
                        self.profile, cuda_dll_dir=self.cuda_dll_dir)
        child.parallel = self.parallel
        child.decoder_frames = self.decoder_frames
        child.pitch_frames = self.pitch_frames
        child.paths["vec"] = vec or self.paths["vec"]
        for name in OUTPUTS:
            graph = self._graphs[name]
            frames = self._stage_frames(name, self.frames)
            key = child._key(name, child.paths[name], frames)
            if name == "vec" and child.paths[name] != self.paths[name]:
                child._load(self.frames, {"vec": self.devices["vec"]})
                continue
            if name == "rvc" and child.paths[name] != self.paths[name]:
                graph = self._decoders.get(key)
                if graph is None:
                    # The base slot was probed at selection. A different slot
                    # needs its own check before joining the same preset.
                    if self.transforms:
                        if __package__:
                            from .precision import supports_decoder
                        else:
                            from precision import supports_decoder
                        if not supports_decoder(child.paths[name]):
                            raise ValueError("Unsupported decoder for the selected precision")
                    child._load(self.frames, {"rvc": self.devices[name]})
                    if child._graphs[name].key != key or key != child._key(name, child.paths[name], frames):
                        raise ValueError("Decoder changed during loading")
                    continue
            if graph.key != key:
                raise ValueError("Graph changed on disk")
            if separate_cuda and self.devices[name] == "CUDA":
                continue
            start = perf_counter()
            run, info = graph.bind(name, frames)
            child._graphs[name] = graph
            child._sessions[name] = run
            child._stages[name] = dict(info, init_ms=1000 * (perf_counter() - start), runs=0, reused=True)
        if separate_cuda:
            child._load(self.frames, {"vec": "CUDA", "rvc": "CUDA"})
        child.frames = self.frames
        decoder = child.decoder()
        if not child.can_share or "noise" not in decoder.metadata["inputs"]:
            raise ValueError("Decoder requires stateless graphs and external sources")
        return child

    def remember_decoder(self, child):
        decoder = child.decoder()
        if decoder is not self.decoder():
            self._decoders[decoder.key] = decoder

    def cached_decoder(self, model):
        return self._decoders.get(self._key("rvc", model, self.decoder_frames))

    def _stage_frames(self, name, front_frames):
        return {"rvc": self.decoder_frames, "f0": self.pitch_frames}.get(name, front_frames)

    def _load(self, front_frames, devices, reuse=None):
        stream = _CudaStream(self.cuda_dll_dir) if self.parallel == "streams" and "CUDA" in devices.values() else None
        ov_devices = set(devices.values()) - {"ORT", "CUDA", "ROCm"}
        if ov_devices:
            import openvino as ov

            core = ov.Core()
            if "NPU" in ov_devices and not any(d.split(".")[0] == "NPU" for d in core.available_devices):
                raise RuntimeError("No physical NPU reported by OpenVINO. Select the cpu profile to use CPU.")
        for name, device in devices.items():
            frames = self._stage_frames(name, front_frames)
            start = perf_counter()
            path = self.paths[name]
            key = self._key(name, path, frames) if device == self.devices[name] else _graph_key(name, device, path, frames)
            cached = reuse.get(key) if reuse and key else None
            strict = device == "CUDA" and bool(self.transforms)
            hit = cached is not None and (not strict or cached.metadata.get("acceleration") == "graph")
            ordinal = self.device_ids.get(name, 0)
            target = {"device_id": ordinal} if ordinal else {}
            if hit:
                run, info = cached.bind(name, frames)
            elif device in ov_devices:
                run, info = _openvino(core, name, path, frames, device, **({"half": True} if name in self.ov_half else {}))
            elif device in ("CUDA", "ORT") and (self.parallel or (
                    device == "CUDA" and os.environ.get("VC_HYBRID_ACCEL") in ("graph", "static", "bound"))):
                stateless = _stateless_onnx(path)
                accel = os.environ.get("VC_HYBRID_ACCEL") if device == "CUDA" and not stream and stateless else None
                if strict:
                    # Unlike optional acceleration on the original routes, a requested
                    # precision tier must never silently run an unconverted model.
                    if accel != "graph":
                        raise ValueError("Preset requires stateless CUDA graphs")
                    run, info = _ort(name, path, frames, device, self.cuda_dll_dir,
                                     acceleration=accel, transform=self.transforms.get(name), **target)
                elif accel in ("graph", "static", "bound"):
                    try:
                        run, info = _ort(name, path, frames, device, self.cuda_dll_dir, acceleration=accel, **target)
                    except Exception as exc:
                        run, info = _ort(name, path, frames, device, self.cuda_dll_dir, **target)
                        info["accelerationError"] = type(exc).__name__
                else:
                    run, info = _ort(name, path, frames, device, self.cuda_dll_dir, stream, **target)
                info.update(stateless=stateless, explicitStream=stream is not None)
            else:
                if strict:
                    raise ValueError("CUDA graph unavailable for preset")
                run, info = _ort(name, path, frames, device, self.cuda_dll_dir, **target)
            info["precision"] = "h" if name in self.ov_half else self.transforms.get(name, "a")
            if device == "CUDA":
                info["deviceId"] = ordinal
            if key and (isinstance(run, _Request) or device == "ORT" or (device == "CUDA" and self.parallel)):
                handle = run.compiled if isinstance(run, _Request) else run
                self._graphs[name] = cached if hit else _Graph(key, handle, info)
            self._sessions[name] = run
            self._stages[name] = dict(info, init_ms=1000 * (perf_counter() - start), runs=0, reused=hit)
        self.frames = front_frames

    def configure(self, frames, decoder_frames=None, pitch_frames=None):
        if pitch_frames is None:
            pitch_frames = frames
        if decoder_frames is None:
            decoder_frames = frames
        if (frames not in GRAPH_FRAMES or decoder_frames not in GRAPH_FRAMES or decoder_frames > frames
                or pitch_frames not in GRAPH_FRAMES or pitch_frames > frames):
            raise ValueError("Unsupported Hybrid graph length")
        if (frames, decoder_frames, pitch_frames) == (self.frames, self.decoder_frames, self.pitch_frames):
            return
        for path in self.paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        reuse = self._reuse
        self.close()
        self.decoder_frames, self.pitch_frames = decoder_frames, pitch_frames
        try:
            self._load(frames, self.devices, reuse)
        except Exception as exc:
            self.close()
            if not self.fallback or set(self.devices.values()) == {"CPU"}:
                raise
            # /info is public to the client. Exceptions can contain local paths.
            self._reason = f"Initialization failed ({type(exc).__name__}), switched to CPU"
        if self._reason is not None:
            try:
                self.decoder_frames, self.pitch_frames = decoder_frames, pitch_frames
                self._load(frames, dict.fromkeys(OUTPUTS, "CPU"))
            except Exception:
                self.close()
                raise

    @property
    def parallel_front(self):
        devices = {self._stages[k]["device"] for k in ("vec", "f0")}
        return ("CUDA" in devices and self.parallel != "serial"
                and os.environ.get("VC_HYBRID_PARALLEL_FRONT", "1") != "0")

    def gpu_pitch(self, feed, window, semitones):
        pitch, decoder = self._sessions.get("f0"), self._sessions.get("rvc")
        device = self.device_ids.get("f0")
        if (device is None or device != self.device_ids.get("rvc")
                or not getattr(pitch, "conditioned", False) or not pitch.copy
                or not getattr(decoder, "copy", None) or pitch.n < window.decoded + 3):
            return None
        if self._pitch is None or self._pitch[0] != window:
            self._pitch = window, cuda_binding.DevicePitch(pitch.n, window, device)
        lane = self._pitch[1]
        lane.control[0].fill(2 ** (semitones / 12))
        result = pitch(feed, lane)
        self._stages["f0"]["runs"] += 1
        return result

    def gpu_features(self, audio):
        vec, decoder = self._sessions.get("vec"), self._sessions.get("rvc")
        device_id = self.device_ids.get("vec")
        if (device_id is None or self.device_ids.get("rvc") != device_id
                or not getattr(vec, "copy", None) or not getattr(decoder, "copy", None)):
            return None
        if self._features is None:
            self._features = cuda_binding.Features(self.decoder_frames, device_id)
        if list(audio.shape) != self._stages["vec"]["inputs"]["audio"] or audio.dtype != np.float32:
            raise ValueError("Invalid CUDA input")
        result = vec({"audio": audio}, self._features)
        self._stages["vec"]["runs"] += 1
        return result

    def run(self, name, feed):
        if self.frames is None:
            raise RuntimeError("Configure Hybrid before inference")
        info = self._stages[name]
        if {key: list(x.shape) for key, x in feed.items()} != info["inputs"]:
            raise ValueError(f"Invalid {name} feed, expected {info['inputs']}")
        for key, value in feed.items():
            dtype = np.int64 if key in ("pitch", "p_len", "sid") else np.float32
            if value.dtype != dtype:
                raise ValueError(f"{name}.{key} requires {np.dtype(dtype)}")
        result = self._sessions[name](feed)
        if not result.size or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid {name} output")
        info["runs"] += 1
        return result

    def info(self):
        devices = dict.fromkeys(stage["device"] for stage in self._stages.values())
        return dict(profile=self.profile, frames=self.frames, device="+".join(devices) or "unloaded",
                    **({"precision": self.profile[-1].upper()} if self.profile in PRECISION else
                       {"precision": "A"} if self.profile == "cuda-all" else {}),
                    **({"parallelMode": self.parallel} if self.parallel and self.can_share else {}),
                    requested=self.devices.copy(), stages=deepcopy(self._stages), fallback=self._reason)
