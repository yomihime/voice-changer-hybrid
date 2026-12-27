"""Bounded compilation of RTX plans in an isolated worker."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import BoundedSemaphore
from time import monotonic


_live = ContextVar("rtx_preparation", default=None)
_between = ContextVar("rtx_between_packets", default=None)
_children = BoundedSemaphore(3)
_background = BoundedSemaphore(1)


@contextmanager
def paced(between):
    """Schedule costly background driver calls just after an audio block."""
    token = _between.set(between)
    try:
        yield
    finally:
        _between.reset(token)


def pace_cleanup():
    callback = _between.get()
    if callback:
        callback()
        return True
    return False


@contextmanager
def live(progress_callback, cancel=None, *, between=None):
    """Warm a candidate off the audio thread. Never compile in the live process."""
    token = _live.set((progress_callback, cancel))
    try:
        with paced(between):
            yield
    finally:
        _live.reset(token)


class Unavailable(RuntimeError):
    """An isolated acquisition failed. Keep the previous live route."""


class Miss(Unavailable):
    """The isolated builder must prepare a plan or its runtime cache."""


def _resources(device):
    # Respect the process affinity set by the Host, including small CPU masks.
    kernel = ct.WinDLL("kernel32", winmode=0x800)
    mask, system = ct.c_size_t(), ct.c_size_t()
    status = (ct.c_uint64 * 8)()
    status[0] = ct.sizeof(status)  # MEMORYSTATUSEX.dwLength, dwMemoryLoad
    if not (kernel.GetProcessAffinityMask(ct.c_void_p(-1), ct.byref(mask), ct.byref(system))
            and kernel.GlobalMemoryStatusEx(ct.byref(status))):
        return 0
    # Reserve 4 GiB system and 2 GiB device memory for existing work.
    return max(0, min(3, mask.value.bit_count() // 2, status[2] // (4 << 30) - 1,
                      device.memory()[0] // (2 << 30) - 1))


def _budget(device):
    try:
        return _resources(device) if sys.platform == "win32" else 0
    except (OSError, RuntimeError):
        return 0


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise Unavailable("RTX preparation cancelled")


@contextmanager
def _reserve(slots, cancel):
    while not slots.acquire(timeout=.25):
        _check(cancel)
    try:
        _check(cancel)
        yield
    finally:
        slots.release()


def builder(lock):
    request = _live.get()
    return _reserve(lock, request[1]) if request else lock


def _run(ordinal, capture, args, cancel):
    # Pass no audio, IPC handle or Host token. Use the same trusted package
    # and interpreter, ignoring the working directory and PYTHONPATH.
    payload = json.dumps([ordinal, capture, *args], default=str).encode("ascii")
    env = dict(os.environ, VC_HYBRID_RTX_RAM="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    flags = subprocess.CREATE_NO_WINDOW
    if cancel is not None:
        flags |= subprocess.BELOW_NORMAL_PRIORITY_CLASS
    deadline = monotonic() + 180
    with subprocess.Popen([sys.executable, "-IBu", str(Path(__file__).resolve())],
                          env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, creationflags=flags) as proc:
        try:
            while True:
                _check(cancel)
                if monotonic() >= deadline:
                    raise RuntimeError("RTX compiler timed out")
                try:
                    proc.communicate(input=payload, timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
            if proc.returncode:
                raise RuntimeError(f"RTX {args[0]} compiler exited with status {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()


class Batch:
    """One acquisition. Propagate the caller's policy to all builder threads."""
    def __init__(self, ordinal, device, startup):
        self.ordinal, self.device = ordinal, device
        request = _live.get()
        self.live = request is not None
        self.report, self.cancel = request or (None, None)
        self.disk = bool(os.environ.get("VC_HYBRID_RTX_CACHE")) and os.environ.get("VC_HYBRID_RTX_DISK") != "0"
        limit = _budget(device) if self.disk and startup and not self.live else 0
        self.isolate = self.live or limit >= 2
        self.slots = _background if self.live else BoundedSemaphore(max(1, limit))

    def check(self):
        _check(self.cancel)

    def compile(self, args):
        if not self.disk:
            raise Unavailable("Cold RTX switches require the disk cache")
        with _reserve(self.slots, self.cancel), _reserve(_children, self.cancel):
            if self.live and not _budget(self.device):
                raise Unavailable("Insufficient resources for background RTX compilation")
            _run(self.ordinal, self.device.capture, args, self.cancel)
            self.check()


def live_active():
    return _live.get() is not None


def before_load():
    callback = _between.get()
    if callback:
        callback()
        if _live.get():
            _check(_live.get()[1])
    return _live.get() is not None


def dual_stage(torch, ordinal, name, path, frames, tail, level, pipeline, resident, fused):
    """Build and JIT a missing dual-runtime plan without blocking the live GIL."""
    request = _live.get()
    if not request:
        return False
    from types import SimpleNamespace
    device = SimpleNamespace(capture=pipeline, memory=lambda: torch.cuda.mem_get_info(ordinal))
    batch = Batch(ordinal, device, False)
    batch.report("compile", {"vec": 0, "f0": 1, "rvc": 2}[name], 3)
    batch.compile(("dual", path, name, frames, tail, level, resident, fused))
    return True


def _dual_child(ordinal, pipeline, path, name, frames, tail, level, resident, fused):
    import torch
    from hybrid import rtx, runtime
    torch.set_num_threads(1)
    stage, _ = rtx._load_stage(runtime, name, Path(path), frames, ordinal, tail, level, pipeline, None,
                               resident=resident, fused=fused)
    feed = {k: torch.zeros_like(host).numpy() for k, (host, _) in stage.inputs.items()}
    if "p_len" in feed:
        feed["p_len"].fill(feed["feats"].shape[1])
    if "threshold" in feed:
        feed["threshold"].fill(.03)
    stage(feed)


def _warm(stage):
    import numpy as np

    # The update's history points directly into the seed's output. Execute
    # both, in order, so both JIT records exist even for a 10 s window.
    for graph in (stage.seed, stage):
        if graph is None:
            continue
        if "waveform" not in graph.inputs:
            size = graph.engine.device_memory_size_v2
            if size:
                graph.context.set_device_memory(graph._gpu(size).value, size)
        feed = {name: np.zeros_like(buf[0]) for name, buf in graph.inputs.items()}
        if "p_len" in feed:
            feed["p_len"].fill(feed["feats"].shape[1])
        if "threshold" in feed:
            feed["threshold"].fill(.03)
        graph.submit(feed)()


def _child():
    ordinal, capture, name, path, *params = json.loads(sys.stdin.buffer.read(262144))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if name == "dual":
        return _dual_child(ordinal, capture, path, *params)
    from hybrid import rtx_native, rtx_store

    # Other compilers may still be publishing large plans. Only this child
    # process may wait longer on SQLite, never an active stream.
    rtx_store._TIMEOUT = 15
    device = rtx_native._Device(ordinal)
    device.capture = capture
    device.progress = lambda *unused: None
    try:
        with device.current():
            stage = rtx_native._Stage(device, name, Path(path), *params)
            try:
                _warm(stage)
            finally:
                stage.close()
    finally:
        device.close()


if __name__ == "__main__":
    _child()
