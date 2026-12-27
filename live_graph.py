"""Isolate slow OpenVINO/ORT builds from the live interpreter.

Only missing stages move to a helper. Graph identity, the 48 kHz clock,
pitch, noise, FAISS and overlap remain in the stream. The helper owns no
network endpoint. Its anonymous pipes carry metadata and numeric tensors.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np


def _read(stream, size):
    if size > 32 << 20:
        raise ValueError("Invalid tensor length")
    data = bytearray(size)
    target = memoryview(data)
    while target:
        n = stream.readinto(target)
        if not n:
            raise EOFError("Stage process closed")
        target = target[n:]
    return data


def _write(stream, buffer):
    data = memoryview(buffer).cast("B")
    while data:
        size = stream.write(data)
        if not size:
            raise BrokenPipeError()
        data = data[size:]


def _send(stream, message, arrays=None):
    values = {k: np.ascontiguousarray(x) for k, x in (arrays or {}).items()}
    headers = [(k, x.dtype.str, x.shape, x.nbytes) for k, x in values.items()]
    raw = json.dumps([message, headers], separators=(",", ":"), allow_nan=False).encode("utf8")
    _write(stream, struct.pack("<I", len(raw)) + raw)
    for x in values.values():
        _write(stream, x)
    stream.flush()


def _receive(stream):
    size, = struct.unpack("<I", _read(stream, 4))
    msg, headers = json.loads(_read(stream, size))
    arrays = {}
    for k, dtype, shape, length in headers:
        if dtype not in ("<f4", "<f8", "<f2", "<i8", "<i4", "<i2", "|b1", "|u1"):
            raise ValueError("Unsupported tensor dtype")
        arrays[k] = np.frombuffer(_read(stream, length), dtype=dtype).reshape(shape)
    return msg, arrays


def _check_pressure(runtime):
    # Reuse the scheduler's ordinal-aware NVML probe. The ORT-only variant
    # must not import torch, even to query free VRAM.
    from .scheduling import Resources
    cards = {runtime.device_ids[k] for k, device in runtime.devices.items() if device == "CUDA"}
    probe = Resources()
    try:
        available = probe.read(cards)
    finally:
        probe.close()
    if available["vram_free_mib"] is not None and available["vram_free_mib"] < 3072:
        raise MemoryError()
    if available["memory_free_mib"] is not None and available["memory_free_mib"] < 1024:
        raise RuntimeError("Not enough memory to build a second lane")


class _Builder:
    def __init__(self, cancel, progress):
        self.cancel = cancel
        self.progress = progress
        self.done = threading.Event()
        self.child = None

    def watch(self):
        while not self.done.wait(.1):
            if self.cancel.is_set():
                if self.child is not None:
                    self.child.stop()
                return

    def load(self, runtime, frames, reuse):
        from .runtime import _Graph
        keys = {k: runtime._key(k, path, runtime._stage_frames(k, frames))
                for k, path in runtime.paths.items()}
        missing = []
        for name, key in keys.items():
            graph = reuse.get(key)
            if graph is None or not graph.metadata.get("stateless"):
                missing.append(name)
            else:
                run, info = graph.bind(name, runtime._stage_frames(name, frames))
                runtime._sessions[name], runtime._graphs[name] = run, graph
                runtime._stages[name] = dict(info, init_ms=0., runs=0, reused=True)
        if missing:
            if self.cancel.is_set():
                raise InterruptedError()
            _check_pressure(runtime)
            child = self.child = _Process()
            thread = threading.Thread(target=self.watch, daemon=True)
            thread.start()
            if self.cancel.is_set():
                child.stop()
                raise InterruptedError()
            content = "vec" in missing and runtime.devices["vec"] == "CPU" and runtime.tier in ("f", "g")
            if content:
                from . import ov_content
            response = child.build(dict(profile=runtime.profile, paths={k: str(v.resolve()) for k, v in runtime.paths.items()},
                                    calibration=ov_content.calibration_snapshot() if content else None,
                                    names=missing, frames=frames, decoder=runtime.decoder_frames,
                                    pitch=runtime.pitch_frames, waveform=runtime._waveform), self.progress)
            if content:
                ov_content.reuse_calibration(response["calibration"])
            meta = response["stages"]
            for name in missing:
                if keys[name] != runtime._key(name, runtime.paths[name], runtime._stage_frames(name, frames)):
                    raise ValueError("Stage changed during compilation")
                info = meta[name]
                handle = _Program(child, name)
                graph = _Graph(keys[name], handle, info)
                run, _ = graph.bind(name, runtime._stage_frames(name, frames))
                runtime._graphs[name] = graph
                runtime._stages[name] = info
                runtime._sessions[name] = run
        runtime.frames = frames
        self.progress("warm", 3, 3)


@contextmanager
def isolated(cancel, progress, between=None):
    from .stream import preparation
    owner = _Builder(cancel, progress)
    preparation.local.load = owner.load
    preparation.local.between = between
    try:
        yield
        if cancel.is_set():
            raise InterruptedError()
    except BaseException:
        if owner.child is not None:
            owner.child.stop()
        raise
    finally:
        owner.done.set()
        del preparation.local.load, preparation.local.between


class _Process:
    def __init__(self):
        self.lock = threading.Lock()
        self.incoming = threading.Lock()
        self.replies = {}
        self.retire = deque()
        self.seq = 0
        self.proc = subprocess.Popen([sys.executable, "-IBu", str(Path(__file__).resolve())],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                              MKL_NUM_THREADS="1"),
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def build(self, config, progress):
        _send(self.proc.stdin, config)
        while True:
            meta, _ = _receive(self.proc.stdout)
            if "stage" not in meta:
                return meta
            progress("compile", meta["stage"], 3)

    def run(self, name, token, feed, clock=None):
        with self.lock:
            retired = [self.retire.popleft() for _ in range(len(self.retire))]
            self.seq += 1
            serial = self.seq
            _send(self.proc.stdin, [serial, name, token, clock, retired], feed)
        # A pitch request and ContentVec may finish in either order. Never
        # hold the writer lock while waiting for a reply on the other pipe.
        with self.incoming:
            while serial not in self.replies:
                (number, disabled), outputs = _receive(self.proc.stdout)
                self.replies[number] = disabled, outputs
            disabled, outputs = self.replies.pop(serial)
        if disabled is None:
            raise RuntimeError("Live stage failed")
        return disabled, outputs["out"]

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()

    def __del__(self):
        # A graph can be referenced by several lanes. Closing the last
        # reference also closes the pipes, including on worker shutdown.
        child = getattr(self, "proc", None)
        if child is not None:
            for pipe in (child.stdin, child.stdout):
                try:
                    pipe.close()
                except OSError:
                    # A cancelled helper can exit with a buffered write still
                    # in flight (EINVAL or EPIPE). Always reap the process.
                    pass
            self.stop()
            child.wait()


class _Program:
    """A shared executable. Every OV history ring is scoped to one request."""
    def __init__(self, child, name):
        self.child, self.name = child, name

    def create_infer_request(self):
        with self.child.lock:
            self.child.seq += 1
            return _Lane(self, self.child.seq)

    def __call__(self, feed):
        # Stateless ORT graphs need no additional infer request.
        return self.child.run(self.name, 0, feed)[1]

    def __del__(self):
        self.child.retire.append(self.name)


class _Lane:
    def __init__(self, program, token):
        self.program, self.token = program, token
        self.clock = None
        self.disabled = False
        self.invalidate = False

    def invalidate_history(self):
        self.invalidate = True

    def begin(self, state):
        self.clock = state.position, state.window.block, state.window.extra, self.invalidate

    def infer(self, feed, **kwargs):
        clock, self.clock = self.clock, None
        self.disabled, out = self.program.child.run(self.program.name, self.token, feed, clock)
        if clock:
            self.invalidate = False
        return (out,)

    def __del__(self):
        self.program.child.retire.append(self.token)


def _build(config, sink):
    from hybrid.runtime import Runtime
    from hybrid.stream import preparation
    paths = {k: Path(v) for k, v in config["paths"].items()}
    rt = Runtime(paths["rvc"], paths["vec"].parent, config["profile"])
    cuda = set(rt.devices.values()) == {"CUDA"} and len(set(rt.device_ids.values())) == 1
    if rt.torch_cuda or (not cuda and any(d not in ("CPU", "ORT") and not d.startswith("GPU.")
                                         for d in rt.devices.values())):
        raise ValueError("Unexpected provider")
    rt.paths = paths
    content = config["calibration"] is not None
    if content:
        from hybrid import ov_content
        ov_content.reuse_calibration(config["calibration"])
    rt.decoder_frames, rt.pitch_frames = config["decoder"], config["pitch"]
    rt._waveform = config["waveform"]
    def step(phase, stage, done, total):
        if phase == "stage":
            _send(sink, {"stage": ("vec", "f0", "rvc").index(stage)})
    preparation.local.live = step
    rt._load(config["frames"], {k: rt.devices[k] for k in config["names"]})
    _send(sink, dict(stages=rt._stages, calibration=ov_content.calibration_snapshot() if content else None))
    return rt


@contextmanager
def _background():
    # Only the disposable compiler is demoted, never the Host, playback
    # thread or the already prepared model that will take over the stream.
    if sys.platform != "win32":
        yield
        return
    import ctypes
    kernel = ctypes.WinDLL("kernel32", winmode=0x800)
    current = ctypes.c_void_p(-1)
    old = kernel.GetPriorityClass(current)
    try:
        if old:
            kernel.SetPriorityClass(current, subprocess.IDLE_PRIORITY_CLASS)
        yield
    finally:
        if old:
            kernel.SetPriorityClass(current, old)


def _serve(source, sink):
    config, _ = _receive(source)
    with _background():
        rt = _build(config, sink)
    lanes = {}
    writer = threading.Lock()

    def reply(serial, run, feed, clock):
        try:
            if clock:
                position, block, extra, invalidate = clock
                if invalidate:
                    run.request.invalidate_history()
                run.request.begin(SimpleNamespace(position=position, audio=feed["audio"][0],
                                                  window=SimpleNamespace(block=block, extra=extra)))
            out = run(feed)
            disabled = bool(clock and run.request.disabled)
        except Exception:
            # A single rejected candidate must not close a shared graph.
            with writer:
                _send(sink, [serial, None])
            return
        with writer:
            _send(sink, [serial, disabled], dict(out=out))

    with ExitStack() as stack:
        # Preserve the original scheduling policy, including serial execution
        # for a fixed CPU thread budget. Do not create another copy of a model.
        queues = {}
        if {"f0", "vec"} <= rt._stages.keys() and rt.parallel_front:
            for stage in ("f0", "vec"):
                queues[stage] = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix=stage))
        while True:
            (serial, name, token, clock, retired), feed = _receive(source)
            for key in retired:
                if isinstance(key, int):
                    lanes.pop(key, None)
                else:
                    rt._sessions.pop(key, None)
                    rt._graphs.pop(key, None)
            if not token:
                run = rt._sessions[name]
            elif token in lanes:
                run = lanes[token]
            else:
                run = rt._sessions.pop(name, None)
                if run is None:
                    run, _ = rt._graphs[name].bind(name, rt._stage_frames(name, rt.frames))
                lanes[token] = run
            if name in queues:
                queues[name].submit(reply, serial, run, feed, clock)
            else:
                reply(serial, run, feed, clock)
            del run, feed


if __name__ == "__main__":
    # Keep provider diagnostics away from the binary pipe.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as sink:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        try:
            _serve(sys.stdin.buffer, sink)
        except (BrokenPipeError, EOFError):
            pass
