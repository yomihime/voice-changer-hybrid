"""Optional fixed-shape ORT sessions. No model files are rewritten."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import threading

import numpy as np


def _stft(model):
    """Replace the known real one-sided RMVPE STFT with its windowed DFT basis."""
    import onnx
    graph = model.graph
    nodes = [(i, n) for i, n in enumerate(graph.node) if n.op_type == "STFT"]
    if len(nodes) != 1:
        return False
    i, node = nodes[0]
    if (node.name != "/rmvpe/mel_extractor/STFT" or len(node.input) != 4
            or node.domain or any(a.name != "onesided" or a.i != 1 for a in node.attribute)):
        return False
    tensors = {t.name: t for t in graph.initializer}
    if not all(k in tensors for k in node.input[1:]):
        return False
    hop, window, length = (onnx.numpy_helper.to_array(tensors[k]) for k in node.input[1:])
    if (hop.shape or length.shape or int(hop) != 160 or int(length) != 1024
            or window.shape != (1024,) or window.dtype != np.float32):
        return False
    angle = (-2 * np.pi / 1024) * np.outer(np.arange(513), np.arange(1024))
    weights = (np.stack((np.cos(angle), np.sin(angle)), axis=1) * window).astype(np.float32)
    prefix = "vc_dft_"
    if any(k.startswith(prefix) for n in graph.node for k in n.output) or any(
            k.startswith(prefix) for k in tensors):
        return False
    for name, value in (("bank", weights.reshape(1026, 1, 1024)),
                        ("pre", np.array([1, 1, -1], np.int64)),
                        ("post", np.array([1, -1, 513, 2], np.int64))):
        graph.initializer.append(onnx.numpy_helper.from_array(value, prefix + name))
    op = onnx.helper.make_node
    parts = [
        op("Reshape", [node.input[0], prefix+"pre"], [prefix+"wave"]),
        op("Conv", [prefix+"wave", prefix+"bank"], [prefix+"coeff"], strides=[160]),
        op("Transpose", [prefix+"coeff"], [prefix+"time"], perm=[0, 2, 1]),
        op("Reshape", [prefix+"time", prefix+"post"], list(node.output)),
    ]
    del graph.node[i]
    for part in reversed(parts):
        graph.node.insert(i, part)
    return True


def specialize(path, name, frames, shapes, graph):
    import onnx
    model = (onnx.load_from_string(path) if isinstance(path, bytes)
             else onnx.load(str(path), load_external_data=False))
    if any(t.external_data for t in model.graph.initializer):
        raise ValueError("External graph data")
    shapes = shapes(name, frames, {x.name for x in model.graph.input})
    for x in model.graph.input:
        dims = x.type.tensor_type.shape.dim
        if len(dims) != len(shapes[x.name]):
            raise ValueError("Invalid input rank")
        for dim, length in zip(dims, shapes[x.name]):
            if dim.HasField("dim_value") and dim.dim_value > 0 and dim.dim_value != length:
                raise ValueError("Incompatible input shape")
            dim.dim_value = length
    rewritten = name == "f0" and graph and _stft(model)
    return model.SerializeToString(), rewritten


def cuda_runtime():
    # Use the runtime already loaded in this process, never search user directories.
    if os.name != "nt":
        return None
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    for version in (13, 12):
        name = f"cudart64_{version}.dll"
        handle = kernel.GetModuleHandleW(name)
        if handle:
            dll = ctypes.CDLL(name, handle=handle)
            dll.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
            dll.cudaSetDevice.argtypes = [ctypes.c_int]
            return dll
    return None


@contextmanager
def cuda_device(dll, device_id):
    """Select on the actual execution thread, including CUDA graph owners."""
    if dll is None:
        # ORT handles its own provider and tensor IDs. Raw copies stay disabled.
        yield
        return
    previous = ctypes.c_int()
    if dll.cudaGetDevice(ctypes.byref(previous)):
        raise RuntimeError("Could not query CUDA device")
    change = previous.value != device_id
    if change and dll.cudaSetDevice(device_id):
        raise RuntimeError(f"Could not select CUDA device {device_id}")
    try:
        yield
    finally:
        if change and dll.cudaSetDevice(previous.value):
            raise RuntimeError("Could not restore CUDA device")


def _copy_device(dll):
    copy = dll.cudaMemcpy2D
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                     ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
    synchronize = dll.cudaStreamSynchronize
    synchronize.argtypes = [ctypes.c_void_p]

    def transfer(dst, stride, src, pitch, width, height, *, to_host=False):
        if to_host:
            # Device-to-host cudaMemcpy2D is synchronous for the caller.
            return copy(dst, stride, src, pitch, width, height, 2)
        # D2D can return before completion. ORT may run on a different
        # stream, and the next lane can overwrite the source on unlock.
        return copy(dst, stride, src, pitch, width, height, 3) or synchronize(None)

    return transfer


class HostUnits:
    """Only read the units needed by the current decoder and CPU index."""
    def __init__(self, decoded):
        if decoded <= 0 or decoded % 2:
            raise ValueError("Invalid decoder window")
        self.rows = decoded // 2 + 1

    def receive(self, bound):
        full = bound.n // 2 + 7
        if (bound.name != "vec" or not bound.copy or self.rows > full
                or bound.result.data_type() != "tensor(float)"
                or bound.result.shape() != [1, full, 768]):
            raise ValueError("Unexpected ContentVec output")
        units = np.empty((self.rows, 768), dtype=np.float32)
        width = units.strides[0]
        src = bound.result.data_ptr() + (full - self.rows) * width
        if bound.copy(units.ctypes.data, width, src, width, width, self.rows, to_host=True):
            raise RuntimeError("CUDA feature download failed")
        return units


def condition_pitch(source, n, history=0):
    """Fuse transposition, pitch quantization and stream statistics into RMVPE.

    Keep the original pitchf output for CPU/index consumers. The graph has no
    mutable stream state: scale and reduction masks belong to the caller.
    """
    import onnx
    from onnx import helper, numpy_helper, TensorProto as T

    model = onnx.load_from_string(source)
    graph = model.graph
    if (not any(not x.domain and x.version == 17 for x in model.opset_import)
            or [o.name for o in graph.output] != ["pitchf"]
            or any(x.startswith("vc_f0_") for node in graph.node for x in (*node.input, *node.output))):
        return source
    value = helper.make_tensor_value_info
    total = history + n
    graph.input.append(value("vc_f0_control", T.FLOAT, [4, total]))
    graph.node.append(helper.make_node("Split", ["vc_f0_control"],
                                       ["vc_f0_scale", "vc_f0_phase", "vc_f0_voice", "vc_f0_prefix"], axis=0))

    def op(kind, name, *inputs, **kwargs):
        out = "vc_f0_" + name
        args = []
        for i, v in enumerate(inputs):
            if isinstance(v, str):
                args.append(v)
            else:
                args.append(out + "_" + str(i))
                graph.initializer.append(numpy_helper.from_array(np.asarray(v, np.float32), args[-1]))
        graph.node.append(helper.make_node(kind, args, [out], **kwargs))
        return out

    low, high = np.log1p(np.array([50., 1100.]) / 700.)
    raw = "pitchf"
    if history:
        # Keep the history unshifted so live transpose always affects the whole window.
        graph.input.append(value("vc_f0_history", T.FLOAT, [1, history]))
        raw = op("Concat", "raw", "vc_f0_history", "pitchf", axis=1)
        graph.output.append(value(raw, T.FLOAT, [1, total]))
    hz = op("Mul", "hz", raw, "vc_f0_scale")
    mel = op("Log", "mel", op("Add", "offset", op("Div", "ratio", hz, 700.), 1.))
    bins = op("Add", "bins", op("Mul", "span", op("Sub", "base", mel, low), 254 / (high - low)), 1.)
    coarse = op("Cast", "bins64", op("Round", "rounded", op("Clip", "clipped", bins, 1., 255.)), to=T.INT64)
    voiced = op("Cast", "voiced", op("Greater", "positive", hz, 0.), to=T.FLOAT)
    phase = op("Cast", "precise", op("Mul", "head", hz, "vc_f0_phase"), to=T.DOUBLE)
    fields = [op("ReduceSum", "sum", phase), op("ReduceSum", "count", op("Mul", "tail", voiced, "vc_f0_voice")),
              op("ReduceMin", "low", "pitchf"), op("ReduceMax", "high", "pitchf")]
    prefix = op("Cast", "lead", op("Mul", "pre", hz, "vc_f0_prefix"), to=T.DOUBLE)
    stats = op("Concat", "stats", fields[0], *[op("Cast", "d" + str(i), x, to=T.DOUBLE)
                                               for i, x in enumerate(fields[1:])],
               op("ReduceSum", "prefix_sum", prefix), axis=1)
    graph.output.extend([value(hz, T.FLOAT, [1, total]), value(coarse, T.INT64, [1, total]),
                         value(stats, T.DOUBLE, [1, 5])])
    return model.SerializeToString()


class DevicePitch:
    """Per-lane aligned decoder tensors, never borrowed from another lane."""
    def __init__(self, n, window, device_id, history=0):
        import onnxruntime as ort
        if __package__:
            from .stream import PITCH_LAG
        else:
            from stream import PITCH_LAG
        self.hop = window.hop
        self.fresh = n
        self.history = None
        n += history
        self.start = n - window.decoded - PITCH_LAG
        if self.start < 0:
            raise ValueError("Pitch history required")
        self.control = np.zeros((4, n), np.float32)
        anchor = self.start + window.phase_anchor
        self.control[1, anchor:anchor + window.hop] = 1
        self.control[3, self.start:anchor] = 1
        self.control[2, n - PITCH_LAG - window.hop:n - PITCH_LAG] = 1
        self.feed = {}
        with cuda_device(cuda_runtime(), device_id):
            if history:
                self.history = _DeviceInput(ort, device_id, history, np.float32)
            for port, dtype in (("pitchf", np.float32), ("pitch", np.int64)):
                self.feed[port] = _DeviceInput(ort, device_id, window.decoded, dtype)

    def sync_history(self, pitch, *, upload):
        # Timeline.push already advanced the CPU ring. Only cross devices on
        # first use or when index mixing switches the active pitch path.
        if self.history is None:
            return
        width = min(self.history.shape[1], pitch.size - self.fresh)
        if width <= 0:
            return
        view = pitch[-self.fresh-width:-self.fresh]
        with cuda_device(cuda_runtime(), self.history.device_id):
            if upload:
                data = np.zeros(self.history.shape, np.float32)
                data[0, -width:] = view
                self.history.tensor.update_inplace(data)
            else:
                view[:] = self.history.tensor.numpy()[0, -width:]

    def receive(self, bound):
        stats = bound.extra["vc_f0_stats"].numpy().reshape(5)
        if not np.isfinite(stats).all() or stats[2] < 0 or stats[3] > 8000:
            raise ValueError("Invalid CUDA RMVPE result")
        self.phase_sums = float(stats[4]), float(stats[0])
        self.voiced = int(stats[1])
        if self.history is not None:
            # The next call replaces the latest RMVPE window, including its overlap.
            size = self.history.shape[1] * 4
            src = bound.extra["vc_f0_raw"].data_ptr() + self.hop * 4
            if bound.copy(self.history.tensor.data_ptr(), size, src, size, size, 1):
                raise RuntimeError("CUDA pitch history transfer failed")
        for port, key in (("pitchf", "vc_f0_hz"), ("pitch", "vc_f0_bins64")):
            target = self.feed[port]
            width = target.dtype.itemsize
            size = width * target.shape[1]
            src = bound.extra[key].data_ptr() + self.start * width
            if bound.copy(target.tensor.data_ptr(), size, src, size, size, 1):
                raise RuntimeError("CUDA pitch transfer failed")
        return self


class _DeviceInput:
    def __init__(self, ort, device_id, count, dtype):
        self.device_id = device_id
        self.shape = (1, count)
        self.dtype = np.dtype(dtype)
        self.tensor = ort.OrtValue.ortvalue_from_shape_and_type(list(self.shape), dtype, "cuda", device_id)


class Features:
    """Each stream owns its feature tensor, including when both graphs are shared."""
    dtype = np.dtype(np.float32)

    def __init__(self, frames, device_id=0):
        import onnxruntime as ort
        self.device_id = device_id
        self.shape = (1, frames // 480 + 8, 768)
        with cuda_device(cuda_runtime(), device_id):
            self.tensor = ort.OrtValue.ortvalue_from_shape_and_type(list(self.shape), np.float32, "cuda", device_id)

    def matches(self, n, device_id):
        return (self.device_id == device_id and self.shape == (1, n, 768) and self.tensor.shape() == list(self.shape)
                and self.tensor.data_type() == "tensor(float)" and self.tensor.device_name().lower() == "cuda")


class _GraphOwners:
    """Keep at most one idle capture thread per stage and CUDA device."""

    def __init__(self):
        self.idle = {}
        self.lock = threading.Lock()

    def take(self, key):
        with self.lock:
            owner = self.idle.pop(key, None)
        return owner or ThreadPoolExecutor(1, thread_name_prefix="graph-" + key[0])

    def release(self, key, owner):
        # Repeated CUDA initialization on new threads can leave driver handles
        # behind. Only recycle the thread, never the session or its buffers.
        with self.lock:
            if key not in self.idle:
                self.idle[key] = owner
                return
        owner.shutdown(wait=False)


_owners = _GraphOwners()


class Bound:
    """A captured graph borrows fixed addresses. Never overlap writes or rebind it."""

    def __init__(self, session, output, graph, name, frames, stream, device_id=0):
        self.session, self.output, self.graph = session, output, graph
        self.device_id = device_id
        self.cuda = cuda_runtime()
        if __package__:
            from .scheduling import ReplayQueue
        else:
            from scheduling import ReplayQueue
        self.lock = ReplayQueue()
        # ORT keeps CUDA graph capture state per host thread. Dispatch all
        # runs of this session (including warmup) to one stable owner. Stages
        # have different owners so lanes can still pipeline across stages.
        self._owners = _owners
        self.name = name
        self.owner = self._owners.take((name, device_id)) if graph else None
        self.binding = session.io_binding()
        self.stream = stream
        self.inputs = {}
        self.half = any(p.name == "feats" and p.type == "tensor(float16)" for p in session.get_inputs())
        self.copy = _copy_device(self.cuda) if self.cuda and not self.half and name in ("vec", "rvc", "f0") else None
        self.n = frames // 480 + 8
        self.waveform_frames = self.n
        self.result = None
        self.extra = {}
        self.conditioned = name == "f0" and any(p.name == "vc_f0_control" for p in session.get_inputs())
        self.history = next((int(p.shape[1]) for p in session.get_inputs()
                             if p.name == "vc_f0_history"), 0) if self.conditioned else 0

    def _bind(self, feed):
        import onnxruntime as ort
        for key, x in feed.items():
            shape = list(x.shape)
            tensor = ort.OrtValue.ortvalue_from_shape_and_type(shape, x.dtype.type, "cuda", self.device_id)
            self.inputs[key] = tensor
            self.binding.bind_ortvalue_input(key, tensor)
        hop = 480
        if self.name == "rvc":
            import json
            meta = self.session.get_modelmeta().custom_metadata_map.get("metadata", "{}")
            rate = json.loads(meta).get("samplingRate", 48000)
            if rate not in (32000, 40000, 48000):
                raise ValueError("Unsupported RVC sample rate")
            hop = rate // 100
        sizes = {"vec": [1, self.n // 2 + 7, 768], "rvc": [self.waveform_frames * hop], "f0": [1, self.n]}
        port = next(x for x in self.session.get_outputs() if x.name == self.output)
        dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[port.type]
        self.result = ort.OrtValue.ortvalue_from_shape_and_type(sizes[self.name], dtype, "cuda", self.device_id)
        self.binding.bind_ortvalue_output(self.output, self.result)
        if self.conditioned:
            total = self.n + self.history
            outputs = [("vc_f0_hz", total, np.float32), ("vc_f0_bins64", total, np.int64),
                       ("vc_f0_stats", 5, np.float64)]
            if self.history:
                outputs.append(("vc_f0_raw", total, np.float32))
            for key, width, kind in outputs:
                tensor = ort.OrtValue.ortvalue_from_shape_and_type([1, width], kind, "cuda", self.device_id)
                self.extra[key] = tensor
                self.binding.bind_ortvalue_output(key, tensor)

    def _upload(self, key, x):
        dest = self.inputs[key]
        if list(x.shape) != dest.shape():
            raise ValueError("Captured input shape changed")
        if isinstance(x, _DeviceInput):
            count = self.history if key == "vc_f0_history" else self.n
            if (key not in ("pitch", "pitchf", "vc_f0_history") or not self.copy or self.device_id != x.device_id
                    or x.tensor.data_type() != dest.data_type() or x.shape != (1, count)):
                raise ValueError("Incompatible CUDA pitch")
            size = x.dtype.itemsize * count
            if self.copy(dest.data_ptr(), size, x.tensor.data_ptr(), size, size, 1):
                raise RuntimeError("CUDA decoder pitch transfer failed")
        elif isinstance(x, Features):
            if (key != "feats" or not self.copy or not x.matches(self.n, self.device_id)
                    or dest.data_type() != "tensor(float)"):
                raise ValueError("Incompatible CUDA features")
            size = self.n * 768 * 4
            if self.copy(dest.data_ptr(), size, x.tensor.data_ptr(), size, size, 1):
                raise RuntimeError("CUDA feature transfer failed")
        else:
            expected = {np.dtype(np.int64): "tensor(int64)", np.dtype(np.float32): "tensor(float)",
                        np.dtype(np.float16): "tensor(float16)"}
            if expected.get(x.dtype) != dest.data_type():
                raise ValueError("Captured input dtype changed")
            dest.update_inplace(np.ascontiguousarray(x))

    def __call__(self, feed, features=None):
        if self.owner:
            return self.owner.submit(self._execute, feed, features).result()
        return self._execute(feed, features)

    def _execute(self, feed, features):
        if self.half:
            feed = {**feed, "feats": feed["feats"].astype(np.float16)}
        if self.conditioned:
            control = features.control if features is not None else np.ones((4, self.n + self.history), np.float32)
            feed = {**feed, "vc_f0_control": control}
            if self.history:
                feed["vc_f0_history"] = (features.history if features is not None
                                         else np.zeros((1, self.history), np.float32))
        with self.lock, cuda_device(self.cuda, self.device_id):
            if not self.inputs:
                self._bind(feed)
            if feed.keys() != self.inputs.keys():
                raise ValueError("Captured input names changed")
            for key, x in feed.items():
                self._upload(key, x)
            self.binding.synchronize_inputs()
            self.session.run_with_iobinding(self.binding)
            self.binding.synchronize_outputs()
            if features is None:
                return self.result.numpy()
            if self.conditioned or isinstance(features, HostUnits):
                return features.receive(self)
            # Keep only the most recent decoder window, preserving the CPU
            # expansion phase [1:-1] without reading features back to the host.
            count = features.shape[1]
            if (not self.copy or self.name != "vec" or self.result.data_type() != "tensor(float)"
                    or self.result.shape() != [1, self.n // 2 + 7, 768]
                    or not 0 < count <= self.n or count % 2
                    or not features.matches(count, self.device_id)):
                raise ValueError("Unexpected ContentVec output")
            width = 768 * 4
            first = (self.n - count) // 2 + 6
            for offset, row in ((0, first), (width, first + 1)):
                src = self.result.data_ptr() + row * width
                if self.copy(features.tensor.data_ptr() + offset, 2 * width, src, width, width, count // 2):
                    raise RuntimeError("CUDA feature expansion failed")
            return features

    def __del__(self):
        self.binding = self.result = self.session = None
        if getattr(self, "owner", None):
            self._owners.release((self.name, self.device_id), self.owner)
            self.owner = None
