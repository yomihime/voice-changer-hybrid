"""Standalone Windows TensorRT-RTX runtime for Hybrid's streaming Engine.

The CUDA driver owns all allocations. No torch, CUDA toolkit or ORT import.
Only local, trusted Hybrid decoder exports with external sources are supported.
"""
import ctypes as ct
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import copy
from hashlib import sha256
from math import prod
from pathlib import Path
from threading import Lock, RLock
from types import SimpleNamespace
from weakref import WeakValueDictionary

import numpy as np

from . import engine, rtx, runtime, rtx_compile, rtx_store
from .stream import preparation


class BuildProgress:
    """Serialize parallel builder events. Report only fully completed stages."""
    def __init__(self, missing, report=None):
        self.report = report
        self.send = preparation.send if getattr(preparation.local, "active", False) else None
        self.lock = Lock()
        self.pending = dict.fromkeys(missing, "cache")
        self.last = None

    def __call__(self, stage, phase):
        if not self.send and not self.report:
            return
        with self.lock:
            if phase == "done":
                self.pending.pop(stage)
            else:
                self.pending[stage] = phase
            if self.pending:
                name = min(self.pending, key=lambda k: ("compile", "transfer", "cache").index(self.pending[k]))
                event = self.pending[name], name, 3 - len(self.pending), 3
            else:
                event = "warm", "", 3, 3
            if self.last != event:
                if self.send:
                    self.send(*event)
                if self.report:
                    self.report(event[0], event[2], event[3])
                self.last = event


P = ct.c_void_p
S = ct.c_size_t
ref = ct.byref
PORTS = {"vec": {"audio"}, "f0": {"waveform", "threshold"},
         "rvc": {"feats", "p_len", "pitch", "pitchf", "sid", "noise", "phase", "excitation"}}


def _projection_layout():
    # The tensor geometry is fixed by the verified HuBERT L12 checkpoint.
    # A second tier can bind resident matrices without reading ~162 MiB.
    dtype = np.dtype("<f2")
    shapes = ((768, 768),) * 4 + ((768, 3072), (3072, 768))
    return {f"vc_resident_{i}": SimpleNamespace(shape=shape, dtype=dtype,
                                               nbytes=prod(shape) * dtype.itemsize)
            for i, shape in enumerate(shapes * 12)}


def _projections(path):
    """Load only the 72 external L12 matrices on a verified PT plan hit."""
    from .front_weights import ARCHIVES
    from zipfile import ZipFile

    if path.suffix.lower() == ".pth":
        from .front_bank import arrays
        projections = {}
        arrays("vec", path, projections)
        names = ("attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.out_proj",
                 "feed_forward.intermediate_dense", "feed_forward.output_dense")
        return {f"vc_resident_{j*6+i}": projections[f"hubert.encoder.layers.{j}.{key}.weight"].T.copy()
                for j in range(12) for i, key in enumerate(names)}

    # The archive stores K,V,Q. Binding order follows the Q,K,V MatMuls
    # in front_graph._content, then output projection and the two FFNs.
    views = {}
    with ZipFile(path) as archive:
        for layer in range(12):
            base = 16 + 16 * layer
            for offset in (4, 0, 2, 6, 10, 12):
                raw = archive.read(f"{ARCHIVES['vec'][1]}/data/{base + offset}")
                shape = {10: (3072, 768), 12: (768, 3072)}.get(offset, (768, 768))
                views[f"vc_resident_{len(views)}"] = np.frombuffer(raw, "<f2").reshape(shape).T.copy()
    return views


def _offsets(sizes):
    """TensorRT addresses require 256-byte alignment even inside a slab."""
    offsets, capacity = {}, 0
    for name, size in sizes.items():
        offsets[name] = capacity
        capacity += (size + 255) & ~255
    return offsets, capacity


class _Resident:
    """Immutable external bindings, scoped to a single CUDA device pool."""

    def __init__(self):
        self.lock = Lock()
        self.entries = {}

    @contextmanager
    def lease(self, device, checkpoint, weights, *, projections=None):
        # Only called for verified PT checkpoints. The layout is part of
        # the key so a different graph may reorder its inputs safely.
        key = checkpoint, tuple((k, a.shape, a.dtype.str) for k, a in weights.items())
        with self.lock:
            if key not in self.entries:
                if projections is not None:
                    weights = _projections(projections)
                    if tuple((k, a.shape, a.dtype.str) for k, a in weights.items()) != key[1]:
                        raise ValueError("Unexpected projection layout")
                offsets, size = _offsets({k: a.nbytes for k, a in weights.items()})
                base = P()
                device.call("cuMemAlloc_v2", ref(base), S(size))
                try:
                    pointers = {k: P(base.value + offset) for k, offset in offsets.items()}
                    for k, a in weights.items():
                        src = np.ascontiguousarray(a)
                        device.call("cuMemcpyHtoD_v2", pointers[k], P(src.ctypes.data), S(src.nbytes))
                    # A pageable upload may return after staging. Finish the
                    # default stream once before publishing to nonblocking lanes.
                    device.call("cuStreamSynchronize", None)
                except BaseException:
                    device.call("cuMemFree_v2", base)
                    raise
                self.entries[key] = [base, pointers, 0]
                # A contextmanager retains its locals until the graph closes.
                # Release the upload buffers as soon as the device owns them.
                del src, a
            del weights
            entry = self.entries[key]
            entry[2] += 1
        try:
            yield entry[1]
        finally:
            with self.lock:
                entry[2] -= 1
                if not entry[2]:
                    del self.entries[key]
                    device.call("cuMemFree_v2", entry[0])


class _Compiled:
    """Keep the engine, runtime and logger alive until the last context closes."""

    def __init__(self, stage):
        self.logger, self.runtime, self.engine = stage.logger, stage.runtime, stage.engine


class _Device:
    def __init__(self, ordinal):
        self.resident = _Resident()
        self.compiled = WeakValueDictionary()
        self.writer = None
        self.lib = ct.WinDLL("nvcuda.dll", winmode=0x800)
        self.call("cuInit", 0)
        dev = ct.c_int()
        self.call("cuDeviceGet", ref(dev), ordinal)
        name = ct.create_string_buffer(256)
        self.call("cuDeviceGetName", name, len(name), dev)
        major, minor = ct.c_int(), ct.c_int()
        self.call("cuDeviceComputeCapability", ref(major), ref(minor), dev)
        if not rtx.supported(name.value.decode(), (major.value, minor.value)):
            raise RuntimeError("Unsupported TensorRT-RTX GPU")
        uid = ct.create_string_buffer(16)
        self.call("cuDeviceGetUuid_v2", uid, dev)
        self.uid = uid.raw.hex()
        self.dev, self.ctx = dev, P()
        self.call("cuDevicePrimaryCtxRetain", ref(self.ctx), dev)

    def call(self, func, *args):
        code = getattr(self.lib, func)(*args)
        if code:
            raise RuntimeError(f"{func} failed with CUDA status {code}")

    @contextmanager
    def current(self):
        self.call("cuCtxPushCurrent_v2", self.ctx)
        try:
            yield
        finally:
            previous = P()
            self.call("cuCtxPopCurrent_v2", ref(previous))

    def memory(self):
        free, total = S(), S()
        with self.current():
            self.call("cuMemGetInfo_v2", ref(free), ref(total))
        return free.value, total.value

    def headroom(self, reserve=False):
        try:
            free, total = self.memory()
            return free >= max(2048 << 20, total // 12) + ((1024 << 20) if reserve else 0)
        except (OSError, RuntimeError):
            return False

    def close(self):
        self.call("cuDevicePrimaryCtxRelease_v2", self.dev)


class _Stage:
    def __init__(self, device, name, path, frames, tail, level, refresh=None, projection_only=False,
                 *, require_hit=False):
        self.retiring = False
        self.require_hit = require_hit
        self.pipeline = self.rebuild = self.saved = None
        self.seed = self.owner = None
        self.projection_only = projection_only or refresh == "conv"
        self.refresh = 32 if refresh == "conv" else refresh
        self.stepped = False
        self.workspace = None
        self.vec = None
        self.device, self.stream = device, P()
        self.lock = RLock() if refresh else Lock()
        self.resources = ExitStack()
        try:
            device.call("cuStreamCreate", ref(self.stream), 1)
            self.resources.callback(device.call, "cuStreamDestroy_v2", self.stream)
            if refresh:
                self.seed = _Stage(device, name, path, frames, tail, level, 0, self.projection_only,
                                   require_hit=require_hit)
                if self.seed.saved is not None:
                    self.seed.saved.result()
                    self.seed.saved = None
            self._load(name, path, frames, tail, level)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.rebuild:
            self.rebuild.close()
            self.rebuild = None
        if self.pipeline:
            self.pipeline.close()
            self.pipeline = None
        # The binding destructors can monopolize the interpreter for
        # consecutive frames. Give surviving lanes time to submit work
        # between context, engine and allocation teardown, off the audio path.
        if self.retiring:
            rtx_compile.pace_cleanup()
        self.context = self.jit = self.config = None
        if self.retiring and not rtx_compile.pace_cleanup():
            time.sleep(.012)
        self.compiled = self.engine = self.runtime = None
        if self.retiring:
            time.sleep(.012)
        if self.seed:
            self.seed.retiring = self.retiring
            self.seed.close()
            self.seed = None
        self.resources.close()

    def _gpu(self, size):
        ptr = P()
        self.device.call("cuMemAlloc_v2", ref(ptr), S(size))
        self.resources.callback(self.device.call, "cuMemFree_v2", ptr)
        return ptr

    def _host(self, shape, dtype):
        ptr = P()
        size = prod(shape) * np.dtype(dtype).itemsize
        self.device.call("cuMemHostAlloc", ref(ptr), S(size), 0)
        self.resources.callback(self.device.call, "cuMemFreeHost", ptr)
        return np.ctypeslib.as_array((ct.c_ubyte * size).from_address(ptr.value)).view(dtype).reshape(shape)

    def _load(self, name, path, frames, tail, level):
        import tensorrt_rtx_bindings as trt
        from hashlib import file_digest
        from . import front_graph

        self.device.progress(name, "cache")
        self.logger = trt.Logger(trt.Logger.ERROR)
        shapes = runtime.input_shapes(name, frames, PORTS[name])
        output = runtime.OUTPUTS[name]
        key = rtx._plan_key(trt.__version__, self.device.uid, name, frames, tail,
                            rtx.trim_residuals(tail, level), level, path=path)
        checkpoint = name in ("vec", "f0") and path.suffix.lower() in (".pt", ".pth")
        digest = sha256(repr(("standalone-v1", key, shapes, checkpoint)).encode())
        if self.refresh is not None:
            units = shapes["audio"][1] // 320
            self.state_shape = (1 if self.projection_only else 26, units, 768)
            self.state_bytes = (4 if self.projection_only else 2) * prod(self.state_shape)
            if self.projection_only:
                digest.update(b"conv-history-f32-v1")
            wide, depth, narrow = front_graph.refresh_layout(units, self.refresh)
            # Both seed (refresh=0) and update plans now bind FP16 matrices.
            digest.update(f"rolling-l12-f16-deferred-v4:{wide}:{depth}:{narrow}".encode())
        single = rtx.single_row(name, path, frames)
        if single:
            digest.update(b"rmvpe-single-row-v1")
        compact = (name == "f0" and path.name == "rmvpe.pt" and not single and level in (None, "a")
                   and os.environ.get("VC_HYBRID_RTX_COMPACT_F0") == "1")
        if compact:
            digest.update(b"rmvpe-resident-v1")
        if checkpoint:
            identity = front_graph.identity(name, path)
            digest.update(identity)
        else:
            with path.open("rb") as source_file:
                digest.update(file_digest(source_file, "sha256").digest())
        folder = os.environ.get("VC_HYBRID_RTX_CACHE")
        target = Path(folder) / (digest.hexdigest() + ".rtx") if folder else None
        # Acquisitions are serialized per pool. The three parallel builders
        # have disjoint keys. Never share execution contexts via this map.
        plan = None
        self.compiled = self.device.compiled.get(digest.digest())
        if self.compiled is not None:
            self.logger = self.compiled.logger
            self.runtime = self.compiled.runtime
            self.engine = self.compiled.engine
        else:
            plan = rtx_store.read(target)
            if plan:
                rtx_compile.before_load()
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(plan) if plan else None
        if self.require_hit and not self.engine:
            if plan:
                rtx_store.discard(target, plan)
            raise rtx_compile.Miss("Missing RTX plan")
        self.device.progress(name, "transfer" if self.engine else "compile")
        weights = {}
        projections = None
        if name == "vec":
            if self.engine and checkpoint:
                weights = _projection_layout()
                projections = path
            else:
                if self.refresh is not None:
                    graph = front_graph.build(name, path, frames=units, refresh=self.refresh,
                                              projection_only=self.projection_only)
                else:
                    graph = front_graph.build(name, path) if checkpoint else path.read_bytes()
                source, weights = rtx._compact_encoder(graph, defer_projection=self.refresh is not None)
                if level in rtx._QUERY_LAYOUTS:
                    source = rtx._content_queries(source, level)
        elif compact:
            from .rtx_pitch import resident
            source, weights = resident(path, build=not self.engine)
        elif not self.engine:
            source = rtx.stage_source(runtime, name, path, frames, tail, level)
        bindings = {**shapes, **{k: tuple(v.shape) for k, v in weights.items()}}
        if self.refresh:
            bindings["history"] = (1, units - wide, 768) if self.projection_only else self.state_shape
        outputs = (output, "cache") if self.refresh is not None else (output,)
        if not self.engine:
            plan = rtx._compile(trt, self.logger, source, bindings, outputs, strict=level == "a")
            self.device.progress(name, "transfer")
            self.engine = self.runtime.deserialize_cuda_engine(plan)
            if not self.engine:
                raise RuntimeError("Invalid TensorRT-RTX plan")
            if self.device.writer is not None:
                self.saved = self.device.writer.submit(rtx_store.store, target, plan)
            else:
                rtx_store.store(target, plan)
        if self.compiled is None:
            self.compiled = _Compiled(self)
            self.device.compiled[digest.digest()] = self.compiled
        self.config = self.engine.create_runtime_config()
        self.jit = self.config.create_runtime_cache()
        cache = target.with_name(sha256(digest.digest() + b'jit').hexdigest() + ".rtx") if target else None
        blob = rtx_store.read(cache)
        restored = blob and self.jit.deserialize(blob)
        if self.require_hit and not restored:
            if blob:
                rtx_store.discard(cache, blob)
            raise rtx_compile.Miss("Missing RTX runtime cache")
        self.pending = None if restored else cache
        self.config.set_runtime_cache(self.jit)
        self.config.cuda_graph_strategy = (trt.CudaGraphStrategy.DISABLED if self.device.capture
                                           else trt.CudaGraphStrategy.WHOLE_GRAPH_CAPTURE)
        if name != "f0":
            self.config.set_execution_context_allocation_strategy(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        rtx_compile.before_load()
        self.context = self.engine.create_execution_context(self.config)
        if not self.context:
            raise RuntimeError("TensorRT-RTX context unavailable")
        self.inputs = {}
        self.result = None
        tensors = {}
        for i in range(self.engine.num_io_tensors):
            k = self.engine.get_tensor_name(i)
            shape = tuple(self.context.get_tensor_shape(k))
            is_input = self.engine.get_tensor_mode(k) == trt.TensorIOMode.INPUT
            if is_input != (k in bindings) or (not is_input and k not in outputs):
                raise ValueError("Unexpected TensorRT-RTX binding")
            if is_input and -1 in shape:
                if not self.context.set_input_shape(k, bindings[k]):
                    raise ValueError("Unsupported TensorRT-RTX shape")
                shape = tuple(self.context.get_tensor_shape(k))
            if (is_input and shape != tuple(bindings[k])) or not shape or min(shape) < 1 or prod(shape) > 32_000_000:
                raise ValueError(f"Unsupported shape for {k}")
            dtype = weights[k].dtype if k in weights else np.int64 if k in ("p_len", "pitch", "sid") else np.float32
            if k in ("cache", "history") and not self.projection_only:
                dtype = np.float16
            if np.dtype(trt.nptype(self.engine.get_tensor_dtype(k))) != np.dtype(dtype):
                raise ValueError(f"Unexpected dtype for {k}")
            tensors[k] = shape, dtype, is_input

        if self.refresh is not None:
            rows = wide * (1 + 2 * depth) + narrow * (25 - 2 * depth)
            expected = (1, rows, 768) if self.refresh and not self.projection_only else self.state_shape
            if tensors.get("cache", (None,))[0] != expected or tensors.get(output, (None,))[0] != (1, units, 768):
                raise ValueError("Unexpected incremental encoder layout")

        # Pin all addresses for this graph's lifetime. A separate cuMemAlloc
        # per projection can waste more space than the RTX workspace itself.
        sizes = {k: prod(shape) * np.dtype(dtype).itemsize for k, (shape, dtype, _) in tensors.items()}
        shared = {}
        if checkpoint and weights:
            for k, a in weights.items():
                if k not in sizes or a.nbytes != sizes[k] or a.dtype != tensors[k][1]:
                    raise ValueError(f"Invalid resident binding for {k}")
            shared = self.resources.enter_context(self.device.resident.lease(
                self.device, identity, weights, projections=projections))
        if self.refresh:
            # The seed output doubles as the fixed-address cache consumed by
            # graph replay. Don't change the shared immutable projection bank.
            address = self.seed.state
            if self.projection_only:
                # One 200 ms hop. Bind the exact retained window without
                # slicing or casting the projection inside the graph.
                offset = 10 * 768 * 4
                address = P(address.value + offset)
            shared = dict(shared, history=address)
        offsets, capacity = _offsets({k: n for k, n in sizes.items() if k not in shared})
        base = self._gpu(capacity)
        for k, (shape, dtype, is_input) in tensors.items():
            gpu = shared[k] if k in shared else P(base.value + offsets[k])
            if k == "cache":
                self.state = gpu
            elif k in shared:
                if k != "history":
                    del weights[k]
            elif k in weights:
                w = np.ascontiguousarray(weights.pop(k))
                if w.nbytes != sizes[k] or w.dtype != dtype:
                    raise ValueError(f"Invalid resident binding for {k}")
                self.device.call("cuMemcpyHtoD_v2", gpu, P(w.ctypes.data), S(w.nbytes))
            else:
                host = self._host(shape, dtype)
                if is_input:
                    self.inputs[k] = host, gpu
                else:
                    self.result = host, gpu
            if not self.context.set_tensor_address(k, gpu.value):
                raise RuntimeError(f"Binding failed for {k}")
        if weights or not self.result or self.inputs.keys() != shapes.keys():
            raise ValueError("Missing TensorRT-RTX bindings")
        self.info = dict(device="CUDA", runtime="tensorrt-rtx", inputs=shapes, stateless=True, waveformFrames=tail,
                         bindingBytes=capacity + sum(sizes[k] for k in shared), compactPitch=compact,
                         singleRowPitch=single)
        if self.refresh is not None:
            self.info.update(projectionStorage="fp16", deferredProjection=True,
                             projectionBytes=sum(sizes[k] for k in shared if k != "history"))
        if self.refresh and self.projection_only:
            self.retained = shared['history'], P(self.state.value + offset), S(sizes['history'])
            self.info.update(refreshFrames=wide, historyBytes=self.state_bytes, historyPrecision="fp32",
                             projectionOnly=True, stateless=False, reseedAfterIdle=True)
        elif self.refresh:
            module = P()
            self.device.call("cuModuleLoadData", ref(module), Path(__file__).with_name("rtx_bridge.ptx").read_bytes())
            self.resources.callback(self.device.call, "cuModuleUnload", module)
            self.writer = P()
            self.device.call("cuModuleGetFunction", ref(self.writer), module, b"refresh_history")
            # Keep the argument storage alive for staged execution and capture.
            self.params = (self.seed.state, self.state, ct.c_int(units), ct.c_int(wide),
                           ct.c_int(depth), ct.c_int(narrow))
            self.args = (P * len(self.params))(*(ct.addressof(x) for x in self.params))
            self.info.update(refreshFrames=narrow, wideFrames=wide, wideLayers=depth, historyBytes=self.state_bytes,
                             historyPrecision="fp16", deltaBytes=sizes["cache"], stateless=False, reseedAfterIdle=True)

    def advance(self, stream):
        if self.seed and self.projection_only:
            self.device.call("cuMemcpyDtoDAsync_v2", *self.retained, stream)
        elif self.seed:
            # 26 planes, each shifted by one hop (10 rows x 768 channels).
            self.device.call("cuLaunchKernel", self.writer, 30, 26, 1, 256, 1, 1, 0, stream, self.args, None)

    def bind_decoder(self, vec):
        self.vec = vec
        size = self.engine.device_memory_size_v2
        # Bind both stages once their exact sizes are known. Never move
        # an existing workspace underneath another voice or a captured graph.
        if not self.vec.workspace:
            capacity = max(self.vec.engine.device_memory_size_v2, size)
            if vec.seed:
                capacity = max(capacity, vec.seed.engine.device_memory_size_v2)
            if capacity:
                ptr = self.vec._gpu(capacity)
                self.vec.context.set_device_memory(ptr.value, capacity)
                if vec.seed:
                    vec.seed.context.set_device_memory(ptr.value, capacity)
                self.vec.workspace = ptr, capacity
        if self.vec.workspace and self.vec.workspace[1] >= size:
            self.workspace, self.lock = self.vec.workspace, self.vec.lock
        elif size:
            self.workspace = self._gpu(size), size
        if self.workspace:
            ptr, size = self.workspace
            self.context.set_device_memory(ptr.value, size)

    def submit(self, feed):
        self.lock.acquire()
        try:
            with self.device.current():
                try:
                    for k, (host, gpu) in self.inputs.items():
                        np.copyto(host, feed[k], casting="no")
                        self.device.call("cuMemcpyHtoDAsync_v2", gpu, P(host.ctypes.data), S(host.nbytes), self.stream)
                    if not self.context.execute_async_v3(self.stream.value):
                        raise RuntimeError("TensorRT-RTX execution failed")
                    self.advance(self.stream)
                    host, gpu = self.result
                    self.device.call("cuMemcpyDtoHAsync_v2", P(host.ctypes.data), gpu, S(host.nbytes), self.stream)
                except BaseException:
                    self.device.call("cuStreamSynchronize", self.stream)
                    raise
        except BaseException:
            self.lock.release()
            raise
        return self.collect

    def collect(self):
        try:
            with self.device.current():
                self.device.call("cuStreamSynchronize", self.stream)
                if self.pending:
                    rtx_store.store(self.pending, bytes(self.jit.serialize()))
                    self.pending = None
                out = self.result[0].copy()
                if not np.isfinite(out).all():
                    raise ValueError("Non-finite TensorRT-RTX output")
                return out
        finally:
            self.lock.release()

class _Pool:
    """Lease the fixed-shape front ends and one decoder per model to independent timelines."""

    def __init__(self, ordinal):
        self.ordinal = ordinal
        self.lock = Lock()
        self.builders = Lock()
        self.preparing = Lock()
        self.loading = False
        self.closed = False
        self.stages = {}
        self.device = _Device(ordinal)

    def _build(self, args):
        with self.device.current():
            self.batch.check()
            stage = self._load(args)
            try:
                self.batch.check()
                self.device.progress(args[0], "done")
            except BaseException:
                stage.close()
                raise
            return stage

    def _load(self, args):
        if self.batch.isolate:
            try:
                return _Stage(self.device, *args, require_hit=True)
            except rtx_compile.Miss:
                pass
            self.device.progress(args[0], "compile")
            try:
                self.batch.compile(args)
            except (OSError, RuntimeError) as exc:
                if self.batch.live:
                    raise rtx_compile.Unavailable(str(exc)) from exc
                # At startup a read-only cache or denied child launch must
                # still allow normal in-process compilation.
            if self.batch.live:
                return _Stage(self.device, *args, require_hit=True)
        return _Stage(self.device, *args)

    @staticmethod
    def _requests(route):
        keys, requests = {}, {}
        for name, length in (("vec", route.frames), ("f0", route.pitch_frames), ("rvc", route.decoder_frames)):
            path = route.paths[name]
            level = route._rtx_level(name, length)
            tail = route._waveform if name == "rvc" else None
            key = name, path.resolve(), length, tail, level
            refresh = getattr(route, "refresh", None) if name == "vec" else None
            if refresh:
                if refresh != "conv":
                    # Incremental attention already crops the queries.
                    level = None
                key = name, path.resolve(), length, tail, level, refresh
            if name == "f0":
                # Distinct feature graphs should not queue behind one pitch
                # context. Only their immutable kernels need to be shared.
                key += (keys["vec"], os.environ.get("VC_HYBRID_RTX_COMPACT_F0"))
            if name == "rvc":
                # A captured decoder graph refers to both front ends.
                key += (keys["vec"], keys["f0"], os.environ.get("VC_HYBRID_TRIM_RESIDUALS"))
            keys[name] = key
            requests[name] = (name, path, length, tail, level) + ((refresh,) if refresh else ())
        return keys, requests

    def _pin(self, keys):
        if self.closed:
            raise RuntimeError("RTX pool has closed")
        stages = {name: self.stages[key] for name, key in keys.items() if key in self.stages}
        for stage in stages.values():
            stage.users += 1
        return stages

    def acquire(self, route, *, cached_only=False):
        keys, requests = self._requests(route)
        with self.lock:
            if self.closed or all(k in self.stages for k in keys.values()):
                return self._pin(keys)
            if cached_only:
                return None

        # Serialize only builders. A playing lane can still pin a cached
        # decoder or release its last lease while a child is compiling.
        with rtx_compile.builder(self.builders):
            with self.lock:
                pinned = self._pin(keys)
                missing = {n: args for n, args in requests.items() if n not in pinned}
                if not missing:
                    return pinned
                startup = not self.stages
                self.loading = True
            try:
                parallel = len(missing) > 1 and os.environ.get("VC_HYBRID_RTX_PARALLEL") != "0"
                self.batch = rtx_compile.Batch(self.ordinal, self.device, startup and parallel)
                self.device.progress = BuildProgress(missing, self.batch.report)
                with self.device.current():
                    stages = self._assemble(keys, missing, pinned, parallel and not self.batch.live)
            except BaseException:
                with self.lock:
                    self.loading = False
                    with self.device.current():
                        self._release(pinned)
                    if not startup and not self.stages:
                        self.closed = True
                        self.device.close()
                raise
            finally:
                self.batch = self.device.progress = None
            with self.lock:
                self.loading = False
                for name, stage in stages.items():
                    if name in missing:
                        stage.key, stage.users = keys[name], 1
                        self.stages[stage.key] = stage
            return stages

    def _assemble(self, keys, missing, pinned, parallel):
        built = {}
        with ExitStack() as rollback:
            if parallel:
                futures = {}
                try:
                    # Let SQLite serialize the plans while TensorRT creates
                    # execution contexts. Drain both queues before returning.
                    with ThreadPoolExecutor(1) as writer, ThreadPoolExecutor(len(missing)) as executor:
                        self.device.writer = writer
                        for name, args in missing.items():
                            futures[name] = executor.submit(self._build, args)
                finally:
                    self.device.writer = None
                    # Drain successful builds even when a sibling fails.
                    for name, task in futures.items():
                        if not task.cancelled() and task.exception() is None:
                            built[name] = task.result()
                            rollback.callback(built[name].close)
                for task in futures.values():
                    stage = task.result()
                    if stage.saved is not None:
                        stage.saved.result()
                        stage.saved = None
            else:
                for name, args in missing.items():
                    built[name] = self._build(args)
                    rollback.callback(built[name].close)
            stages = {n: built[n] if n in built else pinned[n] for n in keys}
            if "rvc" in built:
                built["rvc"].bind_decoder(stages["vec"])
            rollback.pop_all()
            return stages

    def _release(self, stages):
        # The decoder may borrow the encoder's scratch allocation.
        unused = []
        for stage in stages.values():
            stage.users -= 1
            if not stage.users:
                del self.stages[stage.key]
                unused.append(stage)
        with ExitStack() as cleanup:
            for stage in unused:
                stage.retiring = bool(self.stages)
                cleanup.callback(stage.close)

    def release(self, stages):
        with self.lock:
            try:
                with self.device.current():
                    self._release(stages)
            finally:
                if not self.stages and not self.loading:
                    self.closed = True
                    self.device.close()


class _History:
    """One logical stream. Spill device state only when another lane uses the encoder."""

    def __init__(self):
        self.backup = None
        self.cold = True
        self.position = None
        self.quiet = False
        self.guard = 0

    def begin(self, state):
        block = state.window.block
        # Never gate input. Rebuild the full representation during the first
        # 600 ms after a gap, including low-level consonants and breath.
        recent = state.audio[-block // 3:]
        if (state.position == block or self.position != state.position - block
                or (self.quiet and recent.any())):
            self.guard = 3
        self.cold = self.guard > 0
        if self.cold:
            self.guard -= 1
        self.position = state.position
        self.quiet = np.max(np.abs(recent[-1280:])) < 1e-4

    def activate(self, vec):
        # Caller holds the shared encoder lock with its CUDA context current.
        previous = vec.owner
        if previous is self:
            return
        address = vec.seed.state
        size = S(vec.state_bytes)
        if previous is not None:
            if previous.backup is None:
                ptr = P()
                vec.device.call("cuMemAlloc_v2", ref(ptr), size)
                previous.backup = ptr
            vec.device.call("cuMemcpyDtoDAsync_v2", previous.backup, address, size, vec.stream)
        if not self.cold:
            if self.backup is None:
                raise RuntimeError("Missing ContentVec history")
            vec.device.call("cuMemcpyDtoDAsync_v2", address, self.backup, size, vec.stream)
        # Seed and refresh have different non-blocking streams. A lane
        # handoff must finish before either graph can overwrite the cache.
        if previous is not None or not self.cold:
            vec.device.call("cuStreamSynchronize", vec.stream)
        vec.owner = self

    def close(self, vec):
        with vec.lock, vec.device.current():
            if vec.owner is self:
                vec.owner = None
            if self.backup is not None:
                vec.device.call("cuMemFree_v2", self.backup)
                self.backup = None


# Verified only for standalone RTX, 200 ms input, the original PT encoder
# and these two history lengths. Keep short windows on their standard
# path: refresh adds memory and can shift the attack without a reliable speedup.
_REFRESH = {
    "cuda-all-e": {1031: "layer"},
    "cuda-all-d": {1031: 64},
    "cuda-all-f": {1031: 64},
    "cuda-all-g": {1031: 32},
}


def refresh_frames(window, profile, path):
    mode = os.environ.get("VC_HYBRID_RTX_REFRESH")
    if (profile not in _REFRESH or path.name not in runtime.front_selection.VEC_PT
            or window.hop != 20 or window.full not in (331, 1031)):
        return None
    if mode is None:
        return _REFRESH[profile].get(window.full)
    if mode == "conv":
        return "conv" if window.full == 331 else _REFRESH[profile].get(window.full)
    if mode in ("32", "64"):
        return int(mode)
    return "layer" if mode == "layer" else None


class Native:
    parallel_front = True

    def __init__(self, model, pretrain, profile, ordinal):
        if profile not in ("cuda-all", "cuda-all-e", "cuda-all-d", "cuda-all-f", "cuda-all-g"):
            raise ValueError("Expected an all-RTX preset")
        if Path(model).suffix.lower() != ".onnx":
            raise ValueError("Expected a Hybrid ONNX decoder")
        if type(ordinal) is not int or not 0 <= ordinal < 2**31:
            raise ValueError("Invalid RTX device ordinal")
        route = self.route = runtime.Runtime(model, pretrain, profile)
        route.rtx_model = Path(model)
        self.report_profile = profile
        self.history = route.history
        self.short_pitch_tier = route.short_pitch_tier
        self.responsive_rms = route.responsive_rms
        self.focused_rms = route.focused_rms
        self.index_tier = route.index_tier
        self.fast_waveform = route.index_tier == "G"
        self.ordinal = ordinal
        self.stages = {}
        self.pool = None
        self.reused = False
        self.share_pool = None
        self.rolling = None

    def plan_window(self, window):
        # The reported client profile may be a custom multi-GPU route.
        # Only the resolved RTX preset determines the encoder geometry.
        self.route.refresh = refresh_frames(window, self.route.profile, self.route.paths["vec"])

    def begin_block(self, state):
        if self.rolling:
            self.rolling.begin(state)

    @property
    def can_share(self):
        return bool(self.stages)

    def configure(self, frames, decoder_frames, pitch_frames, waveform):
        self.close()
        route = self.route
        runtime.front_selection.resolve_pitch(route, pitch_frames)
        route.frames, route.decoder_frames, route.pitch_frames = frames, decoder_frames, pitch_frames
        self.waveform_frames = route._waveform = waveform if waveform < decoder_frames // 480 + 8 else None
        if self.share_pool is not None:
            pool, self.share_pool = self.share_pool, None
            self.stages = self._acquire(pool, route)
            self.pool = pool
            self.reused = self.stages["rvc"].users > 1
            return
        pool = _Pool(self.ordinal)
        pool.device.capture = os.environ.get("VC_HYBRID_RTX_PIPELINE") != "0"
        try:
            self.stages = self._acquire(pool, route)
        except BaseException:
            pool.device.close()
            raise
        self.pool = pool
        self.reused = False

    def _acquire(self, pool, route):
        self.refresh_fallback = None
        if getattr(route, "refresh", None) and not pool.device.headroom():
            # Reuse an existing graph when possible. Under memory pressure
            # avoid building another pair and expanding its projection bank.
            cached = pool.acquire(route, cached_only=True)
            if cached is not None:
                self.rolling = _History()
                return cached
            route.refresh = None
            self.refresh_fallback = "Insufficient free GPU memory for content history"
        try:
            stages = pool.acquire(route)
        except rtx_compile.Unavailable:
            raise
        except (ValueError, RuntimeError, OSError) as exc:
            if not getattr(route, "refresh", None):
                raise
            self.refresh_fallback = str(exc)
            route.refresh = None
            stages = pool.acquire(route)
        self.rolling = _History() if getattr(route, "refresh", None) else None
        return stages

    def fork(self, model=None, *, separate_cuda=False, vec=None, rtx_model=None):
        if not self.can_share or separate_cuda or vec or rtx_model:
            raise ValueError("Only fixed-shape, shared RTX routes are supported")
        child = copy(self)
        child.route = copy(self.route)
        # Pitch window selection may change the resolved filename. Keep file
        # choices private even when every compiled stage is shared.
        child.route.paths = dict(self.route.paths)
        child.share_pool = None
        if model is not None:
            if Path(model).suffix.lower() != ".onnx":
                raise ValueError("Expected a Hybrid ONNX decoder")
            child.route.paths["rvc"] = Path(model)
            child.route.rtx_model = Path(model)
        child.stages = child._acquire(self.pool, child.route)
        child.reused = child.stages["rvc"] is self.stages["rvc"]
        return child

    def cached_decoder(self, model):
        # Pin the exact front ends and decoder until the new lane owns them.
        # Never compile a cold graph while peers are streaming.
        route = copy(self.route)
        route.paths = dict(route.paths, rvc=Path(model))
        stages = self.pool.acquire(route, cached_only=True)
        if stages is None:
            return None
        lease = copy(self)
        lease.stages = stages
        lease.rolling = _History() if self.rolling else None
        return lease

    def remember_decoder(self, child):
        # The pool retains decoders only while at least one lane uses them.
        pass

    def info(self):
        return dict(profile=self.report_profile, accelerator="tensorrt-rtx", device="CUDA",
                    refreshFallback=getattr(self, "refresh_fallback", None),
                    requested=self.route.devices.copy(), parallelMode="threads", standalone=True,
                    stages={k: dict(v.info, deviceId=self.ordinal, precision=self.route.transforms.get(k, "a"),
                                    reused=self.reused or v.users > 1) for k, v in self.stages.items()})

    def prepare_pipeline(self, win):
        pass  # Capture lazily after all stages have executed.

    def run_pipeline(self, state, options):
        if (not self.pool.device.capture or state.anchor_phase is None
                or state.window.waveform != self.waveform_frames):
            return None
        from .rtx_graph import Pipeline
        v, p, z = (self.stages[k] for k in ("vec", "f0", "rvc"))
        rebuild = bool(self.rolling and self.rolling.cold)
        encoder = v.seed if rebuild else v
        if self.rolling and not encoder.stepped:
            return None
        with ExitStack() as locks:
            locks.enter_context(p.lock)
            for lock in sorted({v.lock, z.lock}, key=id):
                locks.enter_context(lock)
            locks.enter_context(self.pool.device.current())
            if self.rolling:
                self.rolling.activate(v)
            # The same decoder can consume either full-window or incremental
            # features. Captures pin different encoder addresses and streams.
            key = "rebuild" if rebuild else "pipeline"
            graph = getattr(z, key)
            if graph is None:
                try:
                    graph = Pipeline(dict(self.stages, vec=encoder), state.window, state.local_mix)
                except (RuntimeError, OSError, ValueError) as exc:
                    z.info["seedFallback" if rebuild else "graphFallback"] = str(exc)
                    graph = False
                setattr(z, key, graph)
            if not graph or not graph.matches(state.window, state.local_mix):
                return None
            return graph.replay(state, options)

    def warm_history(self):
        """Warm only on first use of a rolling decoder, never on every settings change."""
        if not self.rolling or not self.pool.device.capture:
            return False
        decoder = self.stages["rvc"]
        return decoder.pipeline is None or decoder.rebuild is None

    def enqueue_pitch(self, feed):
        return self.stages["f0"].submit(feed)

    def run(self, name, feed):
        if name == "vec" and self.rolling:
            v = self.stages[name]
            with v.lock, v.device.current():
                self.rolling.activate(v)
                encoder = v.seed if self.rolling.cold else v
                result = encoder.submit(feed)()
                encoder.stepped = True
                return result
        return self.stages[name].submit(feed)()

    def close(self):
        if self.pool:
            pool, stages = self.pool, self.stages
            self.pool, self.stages = None, {}
            try:
                if self.rolling:
                    self.rolling.close(stages["vec"])
                    self.rolling = None
            finally:
                pool.release(stages)


def create(model, pretrain, profile="cuda-all-e", *, index=None, ordinal=0, share_with=None):
    """Create a single-owner stream. Warm it before fork(), and close every lane."""
    native = Native(model, pretrain, profile, ordinal)
    if share_with is not None:
        parent = share_with.runtime
        if not isinstance(parent, Native) or not parent.can_share or parent.ordinal != ordinal:
            raise ValueError("Expected a warmed standalone RTX engine on the same GPU")
        native.share_pool = parent.pool
    return engine.Engine(model, pretrain, profile, index, runtime=native)
