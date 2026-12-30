"""TensorRT-RTX acceleration for all five CUDA presets on Windows."""
from hashlib import sha256
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from contextlib import ExitStack
from weakref import WeakSet, WeakValueDictionary
import os
import tempfile

import numpy as np

if __package__:
    from . import rtx_compile
    from .front_selection import VEC_PT
    from .policy import TORCH_RTX_RATES, rtx_preset, rtx_cache_value
    from .stream import SAMPLE_CUTS_40K, native_grid, preparation, refine_high_pitch
else:
    from front_selection import VEC_PT
    from policy import TORCH_RTX_RATES, rtx_preset, rtx_cache_value
    from stream import SAMPLE_CUTS_40K, native_grid, preparation, refine_high_pitch


def supported(name, capability):
    # Turing has no FP32 GEMM support in TensorRT-RTX 1.8.
    return "RTX" in name.upper().split() and capability >= (8, 0)


def has_headroom(ordinal, *, reserve=False):
    try:
        import torch
        free, total = torch.cuda.mem_get_info(ordinal)
        return free >= max(2048 << 20, total // 12) + ((1024 << 20) if reserve else 0)
    except (RuntimeError, OSError):
        return False


def eligible(runtime, preference, slot):
    if (os.name != "nt" or preference not in ("auto", "rtx") or not runtime.torch_cuda
            or not os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-rtx-")
            or os.environ.get("VC_HYBRID_PHASE64") == "1"
            or os.environ.get("VC_HYBRID_PITCH_BATCH") == "1"
            or not rtx_preset(runtime.profile) or not slot.metadata.get("f0")
            or slot.metadata.get("samplingRate") not in TORCH_RTX_RATES):
        return False
    import torch
    ordinal = runtime.device_ids["rvc"]
    return supported(torch.cuda.get_device_name(ordinal), torch.cuda.get_device_capability(ordinal))


_ram = OrderedDict()
_ram_lock = Lock()


def _remember(path, blob):
    if path and os.environ.get("VC_HYBRID_RTX_RAM") == "1":
        limit = rtx_cache_value("RAM_MIB", 256, 65536, 2048) << 20
        if len(blob) > limit:
            return blob
        with _ram_lock:
            _ram[path] = blob
            _ram.move_to_end(path)
            used = sum(map(len, _ram.values()))
            while used > limit:
                used -= len(_ram.popitem(last=False)[1])
    return blob


def _read(path):
    # The key includes the model digest, GPU, TensorRT version and exact shape.
    if path and os.environ.get("VC_HYBRID_RTX_RAM") == "1":
        with _ram_lock:
            if path in _ram:
                _ram.move_to_end(path)
                return _ram[path]
    if os.environ.get("VC_HYBRID_RTX_DISK") == "0":
        return None
    try:
        if path and path.is_file() and not path.is_symlink() and path.stat().st_size <= 768 << 20:
            data = path.read_bytes()
            if len(data) > 32 and sha256(memoryview(data)[32:]).digest() == data[:32]:
                # Eviction follows last use, including hits on an older plan.
                try:
                    os.utime(path, None)
                except OSError:
                    pass
                # Avoid copying a complete decoder or pitch plan under the GIL.
                return _remember(path, memoryview(data)[32:])
    except OSError:
        pass
    return None


def _store(path, data):
    # Only the local worker writes these plans. Never consume a plan from a model ZIP.
    if not path:
        return
    _remember(path, data)
    if os.environ.get("VC_HYBRID_RTX_DISK") == "0":
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            new = Path(folder) / "new"
            with new.open("wb") as f:
                f.write(sha256(data).digest())
                f.write(data)
            new.replace(path)
        files = [f for f in path.parent.glob("*.rtx") if f.is_file() and not f.is_symlink()
                 and len(f.stem) == 64 and all(c in "0123456789abcdef" for c in f.stem)]
        used = 0
        for f in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True):
            used += f.stat().st_size
            if used > 2048 << 20:
                f.unlink()
    except OSError:
        pass  # A full or read-only cache must not prevent conversion.


def _compile(trt, logger, source, shapes, output, *, strict=False):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(source):
        raise ValueError("TensorRT-RTX cannot import this model")
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        tensor.shape = shapes[tensor.name]
    outputs = set(output) if isinstance(output, tuple) else {output}
    for i in reversed(range(network.num_outputs)):
        tensor = network.get_output(i)
        if tensor.name not in outputs:
            network.unmark_output(tensor)
    if {network.get_output(i).name for i in range(network.num_outputs)} != outputs:
        raise ValueError("Unexpected TensorRT-RTX outputs")
    config = builder.create_builder_config()
    if strict:
        config.clear_flag(trt.BuilderFlag.TF32)
        if config.get_flag(trt.BuilderFlag.TF32):
            raise RuntimeError("TensorRT-RTX could not disable TF32")
    plan = builder.build_serialized_network(network, config)
    if not plan:
        raise RuntimeError("TensorRT-RTX compilation failed")
    return bytes(plan)


class Features:
    """Lane-local L12 units. The producer and decoder may both be shared."""

    dtype = np.float32

    def __init__(self, stage, shape):
        torch = stage.torch
        self.shape = tuple(shape)
        batch, frames, width = self.shape
        self.count = frames // 2 + 1
        units = stage.result[1]
        if (batch != 1 or frames % 2 or units.shape[1] < self.count
                or units.shape[0] != batch or units.shape[2] != width):
            raise ValueError("Invalid TensorRT-RTX feature layout")
        with torch.cuda.stream(stage.stream):
            self.tail = torch.empty((batch, self.count, width), device=stage.device, dtype=torch.float32)
            ids = torch.arange(self.count, device=stage.device)
            self.indices = ids.repeat_interleave(2)[1:-1].contiguous()
            self.check = torch.empty((), device=stage.device, dtype=torch.float32)
            self.status = torch.empty((), pin_memory=True, dtype=torch.float32)

    def store(self, torch, units):
        self.tail.copy_(units[:, -self.count:], non_blocking=True)
        # Keep the finite-output check without downloading the full tensor.
        torch.sum(units, dim=(0, 1, 2), out=self.check)
        self.status.copy_(self.check, non_blocking=True)


def resident_enabled(name):
    return name == "vec" and os.environ.get("VC_HYBRID_RTX_RESIDENT", "1") != "0"


def _expand_projection(graph, activation, binding, target):
    """Keep the FP32 expansion local to its rank-three L12 projection."""
    from onnx import TensorProto, helper, numpy_helper

    # With short queries, independent Casts can all run before attention,
    # leaving 324 MiB live at once. Depend on this layer's first activation.
    # A finite activation selects the exact half bank, without rounding X.
    index, zero = binding + "_index", binding + "_zero"
    graph.initializer.extend([
        numpy_helper.from_array(np.asarray(0, dtype=np.int64), index),
        numpy_helper.from_array(np.asarray(0, dtype=np.float16), zero),
    ])
    first = activation
    for axis in range(3):
        scalar = f"{binding}_{axis}"
        graph.node.append(helper.make_node("Gather", [first, index], [scalar], axis=0))
        first = scalar
    invalid, ready = binding + "_bad", binding + "_w"
    graph.node.extend([
        helper.make_node("IsNaN", [first], [invalid]),
        helper.make_node("Where", [invalid, zero, binding], [ready]),
        helper.make_node("Cast", [ready], [target], to=TensorProto.FLOAT),
    ])


def _compact_encoder(source, *, defer_projection=False):
    """Only externalize the known L12 projection layout, with exact round trips."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load_from_string(source) if isinstance(source, bytes) else source
    graph = model.graph
    tensors = {w.name: w for w in graph.initializer}
    targets = [n.input[1] for n in graph.node if n.op_type == "MatMul" and len(n.input) == 2
               and n.name.startswith("/hubert/encoder/layers.") and n.input[1] in tensors]
    if (len(set(targets)) != 72 or len(targets) != 72
            or sorted(tuple(tensors[k].dims) for k in targets) !=
            [(768, 768)] * 48 + [(768, 3072)] * 12 + [(3072, 768)] * 12):
        raise ValueError("Unknown HuBERT encoder layout")
    casts, weights = [], {}
    for i, key in enumerate(targets):
        a = numpy_helper.to_array(tensors.pop(key))
        if a.dtype != np.float32 or not np.isfinite(a).all() or np.max(np.abs(a)) > 65504:
            raise ValueError("Unsupported HuBERT weight")
        name = f"vc_resident_{i}"
        weights[name] = a.astype(np.float16)
        if not np.array_equal(a, weights[name]):
            raise ValueError("HuBERT weights require full precision")
        graph.input.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT16, a.shape))
        if not defer_projection:
            casts.append(helper.make_node("Cast", [name], [key], to=onnx.TensorProto.FLOAT))
    del graph.initializer[:]
    graph.initializer.extend(tensors.values())
    nodes = list(graph.node)
    del graph.node[:]
    if defer_projection:
        bindings = dict(zip(targets, weights))
        for node in nodes:
            if node.op_type == "MatMul" and node.input[1] in bindings:
                x, key = node.input
                _expand_projection(graph, x, bindings[key], key)
            graph.node.append(node)
    else:
        graph.node.extend(casts)
        graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model.SerializeToString(), weights


class _Encoder:
    """Read-only GPU views shared independently of voice and sequence length."""

    def __init__(self, torch, device, source):
        if isinstance(source, Path):
            # Live plans are compiled in a helper. Recreating the full ONNX
            # graph here holds the playback GIL for hundreds of milliseconds.
            from .rtx_native import _projection_layout, _projections
            self.graph = None
            weights = _projections(source)
            layout = _projection_layout()
            if weights.keys() != layout.keys() or any(
                    w.shape != layout[k].shape or w.dtype != layout[k].dtype for k, w in weights.items()):
                raise ValueError("Unexpected projection layout")
        else:
            self.graph, weights = _compact_encoder(source)
        preparation.step("transfer", "vec")
        flat = torch.from_numpy(np.concatenate([w.ravel() for w in weights.values()])).to(device)
        self.views = {}
        offset = 0
        for name, w in weights.items():
            self.views[name] = flat[offset:offset+w.size].view(w.shape)
            offset += w.size
        self.nbytes = flat.numel() * flat.element_size()
        # Publish only after the upload stream has finished writing.
        torch.cuda.current_stream(device).synchronize()


_encoders = WeakValueDictionary()
_encoder_lock = Lock()


def _encoder(torch, device, source, *, build=None):
    key = device, sha256(source).digest()
    with _encoder_lock:
        encoder = _encoders.get(key)
        if encoder is None:
            encoder = _Encoder(torch, device, build() if build else source)
            _encoders[key] = encoder
        return encoder, key[1]


def pipeline_enabled(tail):
    return (tail in (40, 60) and os.environ.get("VC_HYBRID_RTX_PIPELINE", "1") != "0"
            and os.environ.get("VC_HYBRID_PARALLEL_FRONT") != "0"
            and os.environ.get("VC_HYBRID_RTX_FEATURES") != "0")


class Workspace:
    """One lifetime and one exclusion lock for aliased execution contexts."""

    def __init__(self, torch, device, size):
        self.buffer = torch.empty(size, dtype=torch.uint8, device=device)
        self.lock = Lock()


class Stage:
    """One graph and pinned buffer set per stage. Shared lanes serialize each replay."""

    def __init__(self, torch, trt, device, logger, shapes, output, plan, cache, encoder=None,
                 pipeline=False, workspace=None, *, owner=None, runtime_blob=None):
        self.torch, self.device, self.logger = torch, device, logger
        self.encoder = encoder
        self.lock = Lock()
        self.stream = torch.cuda.Stream(device=device)
        self.lanes = WeakSet()
        self._parallel = None
        self._create_lock = Lock()
        self.runtime = owner.runtime if owner else trt.Runtime(logger)
        self.engine = owner.engine if owner else self.runtime.deserialize_cuda_engine(plan)
        if not self.engine:
            raise RuntimeError("Invalid TensorRT-RTX plan")
        self.config = self.engine.create_runtime_config()
        self.pipeline = pipeline
        self.staged_graph = None
        self.capture_stage = pipeline
        self.workspace = None
        self.config.cuda_graph_strategy = (trt.CudaGraphStrategy.DISABLED if pipeline
                                           else trt.CudaGraphStrategy.WHOLE_GRAPH_CAPTURE)
        if pipeline and output != "pitchf":
            self.config.set_execution_context_allocation_strategy(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            size = self.engine.device_memory_size_v2
            if workspace is None or workspace.buffer.numel() < size or workspace.buffer.device != device:
                workspace = Workspace(torch, device, size)
            self.workspace, self.lock = workspace, workspace.lock
        self.cache = self.config.create_runtime_cache()
        blob = bytes(owner.cache.serialize()) if owner else (runtime_blob if runtime_blob is not None else _read(cache))
        self.hit = bool(blob and self.cache.deserialize(blob))
        if runtime_blob is not None and not self.hit:
            raise rtx_compile.Unavailable("Invalid background RTX runtime cache")
        self.config.set_runtime_cache(self.cache)
        self.context = self.engine.create_execution_context(self.config)
        if not self.context:
            raise RuntimeError("TensorRT-RTX device unavailable")
        if self.workspace:
            buffer = self.workspace.buffer
            self.context.set_device_memory(buffer.data_ptr(), buffer.numel())
        self.inputs = {}
        self.result = None
        weights = dict(encoder.views) if encoder else {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dims = tuple(self.context.get_tensor_shape(name))
            if name in weights:
                weight = weights.pop(name)
                if (self.engine.get_tensor_mode(name) != trt.TensorIOMode.INPUT
                        or self.engine.get_tensor_dtype(name) != trt.float16
                        or dims != tuple(weight.shape) or weight.device != device
                        or not self.context.set_tensor_address(name, weight.data_ptr())):
                    raise ValueError("Invalid resident HuBERT binding")
                continue
            if name in shapes and -1 in dims:
                if not self.context.set_input_shape(name, shapes[name]):
                    raise ValueError("Invalid TensorRT-RTX shape")
                dims = tuple(self.context.get_tensor_shape(name))
            dtype = torch.int64 if name in ("p_len", "pitch", "sid") else torch.float32
            if (self.engine.get_tensor_dtype(name) != (trt.int64 if dtype == torch.int64 else trt.float32)
                    or any(n <= 0 for n in dims) or np.prod(dims) > 32_000_000):
                raise ValueError("Unsupported TensorRT-RTX tensor")
            host = torch.empty(dims, dtype=dtype, pin_memory=True)
            gpu = torch.empty(dims, dtype=dtype, device=device)
            if not self.context.set_tensor_address(name, gpu.data_ptr()):
                raise RuntimeError("TensorRT-RTX binding failed")
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if list(dims) != shapes[name]:
                    raise ValueError("TensorRT-RTX shape mismatch")
                self.inputs[name] = host, gpu
            elif name == output:
                self.result = host, gpu
        if weights or self.result is None or self.inputs.keys() != shapes.keys():
            raise ValueError("TensorRT-RTX ports mismatch")
        self.pending = None if self.hit else cache

    def parallel_decoder(self):
        """Let the next lane encode while this one decodes. Share the TRT engine and weights."""
        with self._create_lock:
            if self._parallel is None:
                import tensorrt_rtx_bindings as trt
                shapes = {k: list(pair[1].shape) for k, pair in self.inputs.items()}
                try:
                    with self.lock, self.torch.cuda.device(self.device):
                        self._parallel = Stage(self.torch, trt, self.device, self.logger,
                                               shapes, "audio", None, None, owner=self)
                except Exception:
                    # Under memory pressure, keep using the serialized workspace.
                    self._parallel = False
            return self._parallel or self

    def feature_buffer(self, shape):
        return Features(self, shape)

    def __call__(self, feed, *, defer=False, features=None):
        if defer and features is not None:
            raise ValueError("Cannot defer lane features")
        self.lock.acquire()
        try:
            with self.torch.cuda.device(self.device), self.torch.cuda.stream(self.stream):
                for name, (host, gpu) in self.inputs.items():
                    value = feed[name]
                    if isinstance(value, Features):
                        if name != "feats" or value.tail.device != gpu.device or value.shape != gpu.shape:
                            raise ValueError("Invalid TensorRT-RTX feature binding")
                        self.torch.index_select(value.tail, 1, value.indices, out=gpu)
                        continue
                    np.copyto(host.numpy(), feed[name], casting="no")
                    gpu.copy_(host, non_blocking=True)
                if getattr(self, "staged_graph", None) is not None:
                    self.staged_graph.replay()
                elif not self.context.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("TensorRT-RTX execution failed")
                host, gpu = self.result
                if features is None:
                    host.copy_(gpu, non_blocking=True)
                else:
                    features.store(self.torch, gpu)
        except BaseException:
            try:
                self.stream.synchronize()
            finally:
                self.lock.release()
            raise
        return self.collect if defer else self.collect(features)

    def collect(self, features=None):
        try:
            self.stream.synchronize()
            if getattr(self, "capture_stage", False):
                # FAISS, idle pitch and the first packet still run in stages.
                # Outer capture precludes TensorRT's internal graph strategy.
                self.capture_stage = False
                try:
                    torch = self.torch
                    with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin(capture_error_mode="thread_local")
                        try:
                            if not self.context.execute_async_v3(self.stream.cuda_stream):
                                raise RuntimeError("TensorRT-RTX stage capture failed")
                        finally:
                            graph.capture_end()
                        self.staged_graph = graph
                except Exception:
                    self.staged_graph = None
            if self.pending:
                _store(self.pending, bytes(self.cache.serialize()))
                self.pending = None
            if features is not None:
                if not np.isfinite(features.status.item()):
                    raise RuntimeError("Invalid vec output")
                return features
            return self.result[0].numpy().copy()
        finally:
            self.lock.release()


_capture_lock = Lock()


class Pipeline:
    """Capture the three engines together, with all persistent audio state supplied by the caller."""

    def __init__(self, sessions, window, *, refine=False):
        self.refine = refine
        self.vec, self.f0, self.dec = (sessions[k] for k in ("vec", "f0", "rvc"))
        v, p, z = self.vec, self.f0, self.dec
        self.window = window
        self.stream = v.stream
        torch = v.torch
        self.locks = (p.lock, *sorted({v.lock, z.lock}, key=id))
        with _capture_lock, self._owned():
            self.graph = torch.cuda.CUDAGraph()
            self.history = torch.zeros(window.full, dtype=torch.float32, pin_memory=True)
            self.control = torch.zeros(3, dtype=torch.float64, pin_memory=True)
            self.check = torch.empty((), dtype=torch.float32, pin_memory=True)
            self.control[1] = 1.
            self.control[2] = 100.
            # The previous packet may have used a parallel decoder. Never
            # warm up from its sibling's uninitialized speaker or noise buffers.
            for key in ("sid", "noise", "excitation"):
                z.inputs[key][0].zero_()
            z.inputs["p_len"][0].fill_(window.decoded)
            # First execute outside capture to initialize kernels and device allocations.
            self._launch()
            self.stream.synchronize()
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._launch()
            finally:
                self.graph.capture_end()

    def _owned(self):
        # A staged request can defer pitch while using the feature encoder.
        # Always take pitch first, then each distinct workspace lock once.
        stack = ExitStack()
        try:
            for lock in self.locks:
                stack.enter_context(lock)
            stack.enter_context(self.vec.torch.cuda.device(self.vec.device))
            stack.enter_context(self.vec.torch.cuda.stream(self.stream))
            stack.callback(self.stream.synchronize)
            return stack
        except BaseException:
            stack.close()
            raise

    def _launch(self):
        v, p, z = self.vec, self.f0, self.dec
        torch, win = v.torch, self.window

        def execute(stage):
            if not stage.context.execute_async_v3(stage.stream.cuda_stream):
                raise RuntimeError("TensorRT-RTX pipeline launch failed")

        def upload(stage, name):
            host, gpu = stage.inputs[name]
            return gpu.copy_(host, non_blocking=True)

        audio = upload(v, "audio")
        wave = p.inputs["waveform"][1]
        wave.copy_(audio[:, -wave.shape[1]:])
        upload(p, "threshold")
        p.stream.wait_stream(self.stream)
        with torch.cuda.stream(p.stream):
            execute(p)
        execute(v)
        self.check.copy_(v.result[1].sum(), non_blocking=True)
        count = win.decoded // 2 + 1
        units = v.result[1][:, -count:]
        z.inputs["feats"][1].copy_(units.repeat_interleave(2, dim=1)[:, 1:-1])
        for key in ("noise", "excitation", "p_len", "sid"):
            upload(z, key)
        hist = self.history.to(v.device, non_blocking=True)
        control = self.control.to(v.device, non_blocking=True)
        self.stream.wait_stream(p.stream)
        raw = p.result[1].flatten()
        if self.refine:
            # Return the same unshifted estimates used for the decoder to
            # the CPU phase anchor and any subsequent indexed packet.
            raw.copy_(refine_high_pitch(raw, wave.flatten(), torch=torch))
        cur = hist[-raw.numel():]
        if win.short_pitch and win.short_pitch_tier in ("D", "E"):
            cur[3:].copy_(raw[3:])
        elif win.short_pitch:
            n = raw.numel() - win.hop - 3
            old, new = cur[:n], raw[:n]
            close = (old > 0) & (new > 0) & ((new - old).abs() < new * .08)
            old.copy_(torch.where(close, old * .6 + new * .4, new))
            cur[n:].copy_(raw[n:])
        else:
            cur.copy_(raw)
        hz = hist[-win.decoded-3:-3] * control[1].float()
        low, high = np.log1p(np.array([50., 1100.]) / 700.)
        bins = (torch.log1p(hz / 700.).double() - low) * (254 / (high - low)) + 1
        z.inputs["pitch"][1][0].copy_(bins.round_().clamp_(1, 255))
        z.inputs["pitchf"][1][0].copy_(hz)
        # Tensor/scalar division can multiply by a rounded reciprocal. At
        # a cycle boundary that turns a phase of zero into almost 2*pi.
        lead = hz[:win.phase_anchor].sum(dtype=torch.float64) / control[2]
        z.inputs["phase"][1].copy_((control[0] - lead).remainder_(1).mul_(2 * np.pi))
        # The decoder uses v's workspace after v has finished. Use the same stream.
        if not z.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT-RTX decoder launch failed")
        p.result[0].copy_(p.result[1], non_blocking=True)
        z.result[0].copy_(z.result[1], non_blocking=True)

    def run(self, state, options):
        v, p, z = self.vec, self.f0, self.dec
        state.advance_noise()
        with self._owned():
            np.copyto(v.inputs["audio"][0].numpy()[0], state.audio)
            p.inputs["threshold"][0].numpy().fill(options.rmvpe_threshold)
            z.inputs["sid"][0].numpy().fill(options.speaker)
            z.inputs["p_len"][0].numpy().fill(self.window.decoded)
            np.copyto(z.inputs["noise"][0].numpy(), state.noise)
            np.copyto(z.inputs["excitation"][0].numpy(), state.excitation)
            np.copyto(self.history.numpy(), state.pitch)
            self.control.numpy()[:2] = state.anchor_phase, np.float32(2 ** (options.pitch / 12))
            self.graph.replay()
            level = (state.prepare_level(self.window.waveform)
                     if options.volume_mode == "rms" and options.rms_mix != 1 else None)
            self.stream.synchronize()
            if not np.isfinite(self.check.item()):
                raise RuntimeError("Invalid vec output")
            return z.result[0].numpy().copy(), p.result[0].numpy().copy(), level


def sample_cuts(tail, level):
    # Reverse propagation from the first RMS sample, measured on the four
    # native upsampling grids (12, 120, 240 and 480 positions per 10 ms).
    if os.environ.get("VC_HYBRID_TRIM_RESIDUALS") is not None:
        return None
    if tail == 60 and level in (None, "a", "d"):
        return (240, 3013, 6148, 12417)
    if tail == 40 and level == "g":
        return (0, 613, 1348, 2817)
    return None


# Validated 48 kHz, 200 ms windows. Match both input lengths and the decoder
# tail so no other route can read the zero-padded prefix of a shorter export.
_QUERY_WINDOWS = {
    "cuda-all-e": (10080 * 48, 3080 * 48, 60),
    "cuda-all-d": (3080 * 48, 1720 * 48, 60),
    "cuda-all-f": (3080 * 48, 920 * 48, 60),
    "cuda-all-g": (3080 * 48, 520 * 48, 40),
}


# Input positions, then (zero-based HuBERT layer, retained queries).
_QUERY_LAYOUTS = {
    "g-query": (165, ((6, 96), (9, 56), (11, 31))),
    "e-query": (515, ((9, 320), (10, 240), (11, 159))),
    "d-query": (165, ((11, 91),)),
    "f-query": (165, ((6, 128), (9, 88), (11, 51))),
}


def query_level(preset, path, frames, decoder_frames, tail):
    if (_QUERY_WINDOWS.get(preset) != (frames, decoder_frames, tail)
            or path.name not in ("content_vec_500.onnx", *VEC_PT) or not resident_enabled("vec")):
        return None
    tier = preset[-1]
    if os.environ.get(f"VC_HYBRID_{tier.upper()}_QUERIES", "1") == "0":
        return None
    level = tier + "-query"
    # Each encoder unit supplies two 10 ms frames with a half-hop at both ends.
    if _QUERY_LAYOUTS[level][1][-1][1] < (decoder_frames // 480 + 8) // 2 + 1:
        return None
    return level


def _content_queries(source, level):
    """Reduce query and FFN work while retaining the public L12 time axis."""
    import onnx
    from onnx import helper, numpy_helper
    if __package__:
        from . import precision
    else:
        import precision
    model = onnx.load_from_string(source)
    graph = model.graph
    nodes = {n.name: n for n in graph.node}
    if "unit12" not in {v.name for v in graph.output}:
        raise ValueError("Unknown content encoder")
    extra = []

    def constant(name, values):
        graph.initializer.append(numpy_helper.from_array(np.array(values, np.int64), name))
        return name

    # Q and residual only. Key/value still see the full input of each layer.
    # Leave shared projection weights and the other profiles' graphs intact.
    positions, layers = _QUERY_LAYOUTS[level]
    tag = "vc_" + level[0]
    for index, keep in layers:
        prefix = f"/hubert/encoder/layers.{index}/"
        shape = None if model.producer_name.startswith("hybrid-front-") else nodes[prefix + "attention/Shape"]
        query, key, value = [nodes[prefix + f"attention/{part}_proj/MatMul"] for part in "qkv"]
        residual = nodes[prefix + "Add"]
        signal = query.input[0] if shape is None else shape.input[0]
        if ((shape is not None and shape.op_type != "Shape") or residual.op_type != "Add" or residual.input[0] != signal
                or any(n.op_type != "MatMul" or n.input[0] != signal for n in (query, key, value))):
            raise ValueError("Unknown HuBERT attention")
        name = f"{tag}_query_{index}"
        args = [signal, constant(name + "_start", [-keep]), constant(name + "_end", [2147483647]),
                constant(name + "_axis", [1])]
        extra.append(helper.make_node("Slice", args, [name]))
        for n in ((query, residual) if shape is None else (shape, query, residual)):
            n.input[0] = name
    last = nodes["/hubert/encoder/layers.11/final_layer_norm/Add_1"]
    if list(last.output) != ["unit12"] or any("unit12" in n.input and n.op_type != "Mul" for n in graph.node):
        raise ValueError("Unknown HuBERT output")
    last.output[0] = tag + "_units"
    pad = constant(tag + "_pad", [0, positions - layers[-1][1], 0, 0, 0, 0])
    extra.append(helper.make_node("Pad", [last.output[0], pad], ["unit12"]))
    del graph.value_info[:]
    graph.node.extend(extra)
    precision._sort(graph, True)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _plan_key(version, uuid, name, frames, tail, trim, level=None, *, path=None):
    # Invalidate both the serialized decoder and its JIT cache. Keep the
    # existing HuBERT, RMVPE and untrimmed decoder plans usable.
    if name == "rvc" and tail and path is not None and native_grid(path):
        # Native grids use their own margins, independent of the 48 kHz
        # fusion table. In particular G can trim non-200 ms blocks here.
        return "native-tail-v1", version, str(uuid), name, frames, tail, level, _native_trim()
    variant = "residual-tail-v1" if trim else "v1"
    key = variant, version, str(uuid), name, frames, tail
    cuts = precise_cuts(tail, level) if trim else None
    if cuts:
        key += ("precise-v1", cuts)
    if name == "rvc" and sample_cuts(tail, level):
        key += ("sample-fusion-v1", sample_cuts(tail, level))
    if level == "g-query":
        return key + ("g-query-v1",)
    if level in _QUERY_LAYOUTS:
        return key + (level + "-v1", _QUERY_LAYOUTS[level])
    if level == "a":
        return key + ("fp32-no-tf32-v1",)
    return key + ("mixed-v1", level) if level else key


def _native_trim():
    return os.environ.get("VC_HYBRID_TRIM_RESIDUALS") != "0"


def trim_residuals(tail, level=None):
    if level == "g":
        return precise_cuts(tail, level) is not None
    return bool(tail) and os.environ.get("VC_HYBRID_TRIM_RESIDUALS") != "0"


def precise_cuts(tail, level):
    # 200 ms blocks only. Changing the second upsampler's width in mixed
    # precision perturbs rounding enough to flip near-tied SOLA decisions.
    mode = os.environ.get("VC_HYBRID_TRIM_RESIDUALS")
    if mode not in (None, "precise"):
        return None
    # Legacy whole-frame cuts remain available for comparison.
    if tail == 40 and level == "g" and mode == "precise":
        return (0, 5, 5, 5)
    if tail == 60:
        if level in (None, "a"):
            return (20, 25, 25, 25)
        if level == "d" and mode == "precise":
            return (20, 22, 25, 25)
    return None


def single_row(name, path, frames):
    # 24 hops plus 7 input hops and the STFT right endpoint = 32.
    return name == "f0" and frames == 24 * 480 and path.suffix.lower() in (".pt", ".pth")


def stage_source(api, name, path, frames, tail, level, *, fused=True):
    cuts = sample_cuts(tail, level) if fused and name == "rvc" else None
    if name in ("vec", "f0") and path.suffix.lower() in (".pt", ".pth"):
        if __package__:
            from .front_graph import build
        else:
            from front_graph import build
        source = build(name, path, single_row=single_row(name, path, frames)).SerializeToString()
    elif name == "rvc" and native_grid(path):
        # Even when history is too short to trim, previous 40 kHz imports
        # need explicit oscillator and noise inputs for the RTX bindings.
        source = api._tail_graph(path, frames, tail or frames // 480 + 8,
                                 crop_stages=fused and bool(tail) and _native_trim(), fast=level == "g")
    elif cuts:
        if __package__:
            from . import precision
        else:
            import precision
        data = api._tail_graph(path, frames, tail, fast=level == "g")
        source = precision.fused_tail(data, tail, cuts)
    elif name == "rvc" and not tail:
        # No waveform crop to add explicit inputs for legacy five-port exports.
        import onnx
        if __package__:
            from .precision import upgrade_decoder
        else:
            from precision import upgrade_decoder
        source = path.read_bytes()
        model = onnx.load_from_string(source)
        if not any(x.name == "phase" for x in model.graph.input):
            upgrade_decoder(model)
            source = model.SerializeToString()
    else:
        source = (api._tail_graph(path, frames, tail, crop_stages=trim_residuals(tail, level), fast=level == "g",
                                  precise_cuts=precise_cuts(tail, level)) if tail else path.read_bytes())
    if level in _QUERY_LAYOUTS and name == "vec":
        return _content_queries(source, level)
    if not level or level == "a":
        return source
    if __package__:
        from . import precision
    else:
        import precision
    if name == "rvc" and level in ("d", "g"):
        return precision.rtx_decoder(source)
    if name == "f0" and level in ("f", "g"):
        return precision.convert(source, name, level)
    raise ValueError("Unsupported TensorRT-RTX transformation")


def load_stage(api, name, path, frames, ordinal, tail, level=None, *, pipeline=False, workspace=None):
    args = api, name, path, frames, ordinal, tail, level, pipeline, workspace
    if name == "rvc" and (sample_cuts(tail, level) or (tail and _native_trim() and native_grid(path))):
        try:
            return _load_stage(*args, resident=False)
        except Exception as exc:
            if __package__ and isinstance(exc, rtx_compile.Unavailable):
                raise
            reason = type(exc).__name__
        stage, info = _load_stage(*args, resident=False, fused=False)
        info["sampleCropFallback"] = reason
        return stage, info
    if resident_enabled(name):
        try:
            return _load_stage(*args, resident=True)
        except Exception as exc:
            # Drop failed contexts and their traceback before the full-size retry.
            if __package__ and isinstance(exc, rtx_compile.Unavailable):
                raise
            reason = type(exc).__name__
        if level in _QUERY_LAYOUTS:
            # A different encoder export or a failed build must never feed
            # padded features to a graph expecting full history.
            args = api, name, path, frames, ordinal, tail, None, pipeline, workspace
        stage, info = _load_stage(*args, resident=False)
        info["residentFallback"] = reason
        return stage, info
    return _load_stage(*args, resident=False)


def _load_stage(api, name, path, frames, ordinal, tail, level, pipeline, workspace, *, resident, fused=True):
    import torch
    import tensorrt_rtx_bindings as trt
    ports = {"vec": {"audio"}, "f0": {"waveform", "threshold"},
             "rvc": {"feats", "p_len", "pitch", "pitchf", "sid", "noise", "phase", "excitation"}}[name]
    shapes = api.input_shapes(name, frames, ports)
    device = torch.device("cuda", ordinal)
    logger = trt.Logger(trt.Logger.ERROR)
    folder = os.environ.get("VC_HYBRID_RTX_CACHE")
    with torch.cuda.device(device):
        props = torch.cuda.get_device_properties(device)
        trim = trim_residuals(tail, level)
        key = _plan_key(trt.__version__, props.uuid, name, frames, tail, trim, level, path=path)
        native = key[0] == "native-tail-v1"
        cuts = sample_cuts(tail, level) if fused and name == "rvc" and not native else None
        if not fused:
            key += ("unfused",)
        digest = sha256(repr(key).encode())
        if single_row(name, path, frames):
            digest.update(b"rmvpe-single-row-v1")
        encoder = None
        # A PT-backed plan needs no intermediate files. Materialize its graph
        # only on a cache miss (or to upload the shared L12 projections).
        checkpoint = name in ("vec", "f0") and path.suffix.lower() in (".pt", ".pth")
        if checkpoint:
            if __package__:
                from . import front_graph
            else:
                import front_graph
            identity = front_graph.identity(name, path)
        live = __package__ and rtx_compile.live_active()
        if resident:
            if checkpoint:
                encoder, fingerprint = _encoder(torch, device, identity,
                                                build=lambda: path if live else front_graph.build(name, path))
            else:
                encoder, fingerprint = _encoder(torch, device, path.read_bytes())
            digest.update(b"resident-l12-v1" + fingerprint)
        elif checkpoint:
            digest.update(identity)
        else:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        def file(kind):
            return Path(folder) / (sha256(digest.digest() + kind).hexdigest() + ".rtx") if folder else None

        target = file(b"plan")
        jit = file(b"pipeline-jit-v1" if pipeline else b"jit")
        preparation.step("cache", name)
        plan = _read(target)
        # Check the actual JIT payload as well as the plan. The disk cache
        # can be disabled, evicted or corrupt while the RAM cache is valid.
        blob = _read(jit) if live and plan else None
        if live:
            if not blob:
                plan = None
                rtx_compile.dual_stage(torch, ordinal, name, path, frames, tail, level,
                                       pipeline, resident, fused)
                plan, blob = _read(target), _read(jit)
                if not plan or not blob:
                    raise rtx_compile.Unavailable("Background RTX plan unavailable")
            rtx_compile.before_load()
        stage = None
        if plan:
            try:
                preparation.step("transfer", name)
                stage = Stage(torch, trt, device, logger, shapes, api.OUTPUTS[name], plan, jit,
                              encoder, pipeline, workspace, runtime_blob=blob)
            except (RuntimeError, ValueError):
                if live:
                    raise
        if not stage:
            if encoder:
                source = encoder.graph
                if source is None:
                    # A later stopped-stream cache miss may reuse a bank
                    # uploaded by live handover. Only then rebuild the graph.
                    source, _ = _compact_encoder(front_graph.build(name, path))
                if level in _QUERY_LAYOUTS:
                    source = _content_queries(source, level)
                bindings = {**shapes, **{k: tuple(v.shape) for k, v in encoder.views.items()}}
            else:
                source = stage_source(api, name, path, frames, tail, level, fused=fused)
                if native and b"vc_residual_0_0_start" in source:
                    cuts = SAMPLE_CUTS_40K
                bindings = shapes
            preparation.step("compile", name)
            plan = _compile(trt, logger, source, bindings, api.OUTPUTS[name], strict=level == "a")
            preparation.step("transfer", name)
            stage = Stage(torch, trt, device, logger, shapes, api.OUTPUTS[name], plan, jit,
                          encoder, pipeline, workspace)
            _store(target, plan)
    return stage, dict(device="CUDA", runtime="tensorrt-rtx", acceleration="graph", stateless=True,
                       version=trt.__version__, inputs=shapes, runtimeCacheHit=stage.hit,
                       graphPrecision="a" if level in _QUERY_LAYOUTS else level or "a", disableTF32=level == "a",
                       **({"contentQueryLengths": [n for _, n in _QUERY_LAYOUTS[level][1]]}
                          if level in _QUERY_LAYOUTS else {}),
                       **({"sampleCuts": list(cuts)} if cuts else {}),
                       **({"residentWeightBytes": encoder.nbytes} if encoder else {}),
                       **({"waveformFrames": tail} if tail else {}))
