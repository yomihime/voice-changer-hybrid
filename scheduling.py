"""Hybrid admission control. Stats never contain audio, leases or model paths."""

from collections import deque
from concurrent.futures import Future
import ctypes as c
import os
import threading
import time

if __package__:
    from .policy import gpu_ids, parse_mix, ROUTES
else:
    from policy import gpu_ids, parse_mix, ROUTES


class ReplayQueue:
    """FIFO ownership of one graph's static buffers. Different graphs may overlap."""

    def __init__(self):
        self.lock = threading.Lock()
        self.tickets = deque()
        self.contended = False

    def __enter__(self):
        # Each waiter sleeps on its own gate. A completed replay only wakes
        # its successor, never every audio thread competing for this graph.
        ticket = threading.Lock()
        with self.lock:
            wait = bool(self.tickets)
            if wait:
                self.contended = True
                ticket.acquire()
            self.tickets.append(ticket)
        if wait:
            try:
                ticket.acquire()
            except BaseException:
                with self.lock:
                    first = self.tickets[0] is ticket
                    self.tickets.remove(ticket)
                    if first and self.tickets:
                        self.tickets[0].release()
                raise
        return self

    def __exit__(self, *exc):
        with self.lock:
            self.tickets.popleft()
            if self.tickets:
                self.tickets[0].release()


class PitchQueue:
    """Coalesce only requests already waiting for the same RMVPE graph."""

    width = 4

    def __init__(self, single, batch):
        self.single, self.batch = single, batch
        self.pending = deque()
        self.condition = threading.Condition()
        self.running = False

    def __call__(self, feed):
        result = Future()
        with self.condition:
            self.pending.append((result, feed))
            self.condition.wait_for(lambda: result.done() or (
                not self.running and self.pending[0][0] is result))
            if result.done():
                return result.result()
            self.running = True
            jobs = [self.pending.popleft() for _ in range(min(len(self.pending), self.width))]
        try:
            if len(jobs) == 1:
                result.set_result(self.single(feed))
            else:
                import numpy as np
                # Fixed capture shape. Pad unused rows with silence. Each
                # threshold broadcasts only over its own lane's frame axis.
                waves = np.zeros((self.width, feed["waveform"].shape[1]), np.float32)
                thresholds = np.ones((self.width, 1), np.float32)
                for i, (_, item) in enumerate(jobs):
                    waves[i] = item["waveform"][0]
                    thresholds[i, 0] = item["threshold"].item()
                hz = self.batch({"waveform": waves, "threshold": thresholds})
                if hz.shape != (self.width, waves.shape[1] // 160 + 1):
                    raise RuntimeError("Unexpected batched pitch shape")
                values = [hz[i:i+1].copy() for i in range(len(jobs))]
                for (future, _), value in zip(jobs, values):
                    future.set_result(value)
        except BaseException as error:
            for future, _ in jobs:
                if not future.done():
                    future.set_exception(error)
        finally:
            with self.condition:
                self.running = False
                self.condition.notify_all()
        return result.result()


class Resources:
    """Best-effort local measurements. Missing sensors remain unknown."""

    def __init__(self):
        self.previous = None
        self.nvml = None
        self.gpus = {}
        self.retry_gpu = {}

    def _connect(self, ordinal):
        # Match the actual CUDA ordinal, including CUDA_VISIBLE_DEVICES remapping.
        # Use the runtime already loaded by ORT, never search the working directory.
        kernel = c.WinDLL("kernel32")
        kernel.GetModuleHandleW.restype = c.c_void_p
        for version in (13, 12):
            name = f"cudart64_{version}.dll"
            handle = kernel.GetModuleHandleW(name)
            if handle:
                cuda = c.CDLL(name, handle=handle)
                bus = c.create_string_buffer(32)
                if cuda.cudaDeviceGetPCIBusId(bus, len(bus), ordinal):
                    continue
                if not self.nvml:
                    nvml = c.CDLL("nvml.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
                    if nvml.nvmlInit_v2():
                        return
                    self.nvml = nvml
                device = c.c_void_p()
                if not self.nvml.nvmlDeviceGetHandleByPciBusId_v2(bus, c.byref(device)):
                    self.gpus[ordinal] = device
                return

    def close(self):
        if self.nvml:
            self.nvml.nvmlShutdown()
            self.nvml = None
            self.gpus.clear()
            self.retry_gpu.clear()

    def read(self, cuda):
        result = dict(cpu_percent=None, memory_free_mib=None, vram_free_mib=None, gpu_percent=None)
        if os.name != "nt":
            return result
        kernel = c.WinDLL("kernel32")
        # MEMORYSTATUSEX has a pair of DWORDs followed by seven DWORDLONGs.
        memory = (c.c_uint64 * 8)()
        memory[0] = c.sizeof(memory)
        if kernel.GlobalMemoryStatusEx(c.byref(memory)):
            result["memory_free_mib"] = memory[2] >> 20
        idle, system, user = c.c_uint64(), c.c_uint64(), c.c_uint64()
        if kernel.GetSystemTimes(c.byref(idle), c.byref(system), c.byref(user)):
            total = system.value + user.value
            if self.previous and total > self.previous[1]:
                usage = 1 - (idle.value - self.previous[0]) / (total - self.previous[1])
                result["cpu_percent"] = max(0, min(100, round(100 * usage, 1)))
            self.previous = idle.value, total
        if cuda:
            self._measure_cards((0,) if cuda is True else cuda, result)
        return result

    def _measure_cards(self, ordinals, result):
        # The public counters remain scalar. The busiest card and the least
        # available VRAM are conservative bounds, not totals across GPUs.
        free, usage = [], []
        for ordinal in ordinals:
            if ordinal not in self.gpus and time.monotonic() >= self.retry_gpu.get(ordinal, 0.):
                self.retry_gpu[ordinal] = time.monotonic() + 2.
                try:
                    self._connect(ordinal)
                except (AttributeError, OSError):
                    pass
            if ordinal not in self.gpus:
                continue
            handle = self.gpus[ordinal]
            mem = (c.c_uint64 * 3)()
            util = (c.c_uint * 2)()
            if not self.nvml.nvmlDeviceGetMemoryInfo(handle, c.byref(mem)):
                free.append(mem[1] >> 20)
            if not self.nvml.nvmlDeviceGetUtilizationRates(handle, c.byref(util)):
                usage.append(util[0])
        result.update(vram_free_mib=min(free, default=None), gpu_percent=max(usage, default=None))
        return result


class Window:
    """One producer under the lane lock. Read snapshots without stalling audio."""

    def __init__(self):
        self.recent = deque(maxlen=12)
        self.latest = (0., 0.)
        self.due = None
        self.deadlines = (0, 0, 0)

    def record(self, received, started, finished, period):
        self.due = None
        self.latest = (round((finished - started) / period, 4), round(1000 * (started - received), 3))
        self.recent.append((finished, (finished - received) / period))
        late, run, longest = self.deadlines
        missed = finished > received + period
        run = run + 1 if missed else 0
        self.deadlines = late + missed, run, max(run, longest)

    def pressure(self, now):
        due = self.due
        if due is not None and now > due:
            return 1.
        recent = [rtf for stamp, rtf in self.recent.copy() if now - stamp < 3]
        # Ignore a single cold block, but react to repeated misses.
        if len(recent) < 4:
            return 0.
        return sorted(recent)[-2]


class Scheduler:
    """Serialize only decoder creation and admission, never the PCM of other lanes."""

    def __init__(self):
        self.loading = threading.Lock()
        self.sensors = Resources()
        self.lock = threading.Lock()
        self.sampled = float("-inf")
        self.resources = {}
        self.monitored = None

    def sample(self, cuda):
        with self.lock:
            now = time.monotonic()
            if now - self.sampled >= .5 or cuda != self.monitored:
                self.monitored = cuda
                self.resources = self.sensors.read(cuda)
                self.sampled = now
            return self.resources

    def close(self):
        with self.lock:
            self.sensors.close()

    def snapshot(self, lanes, mode, *, switching=False, monitor_cuda=False, target=None):
        now = time.perf_counter()
        resources = self.sample(monitor_cuda or mode != "cpu")
        rows, pressure = [], {}
        for key, stream in lanes.copy().items():
            if stream.retired:
                continue
            data = stream.runtime.status
            metrics = data["metrics"]
            rtf, queue = stream.window.latest
            late, _, longest = stream.window.deadlines
            rows.append(dict(lane=int(key), writer=stream.writer, slot=data["model"]["slot"],
                             late_blocks=late, longest_late_run=longest,
                             rtf=rtf, queue_ms=queue, blocks=metrics["inferenceCount"],
                             failures=metrics["inferenceFailureCount"]))
            # Admission is per contended resource. A free card must not
            # dilute an overloaded card's estimate, or inherit its backlog.
            for resource in self.resources_for(stream.runtime.profile):
                pressure.setdefault(resource, []).append(stream.window.pressure(now))
        free, vram = resources["memory_free_mib"], resources["vram_free_mib"]
        reason = ""
        # Conservative floors for an additional session, not a promise that
        # an arbitrary model fits. Independent streams need two new CUDA graphs.
        if free is not None and free < (2048 if mode == "streams" else 1024):
            reason = "shared_memory"
        elif mode != "cpu" and vram is not None and vram < (1280 if mode == "streams" else 640):
            reason = "shared_vram"
        elif pressure and not switching:
            # Queue time is already included. Estimate one more writer on the
            # same hardware. Threads can overlap the CPU and CUDA stages.
            budget = .85 if (resources["cpu_percent"] or 0) >= 95 else .98
            targets = self.resources_for(target) if target else None
            for resource, loads in pressure.items():
                if targets is not None and resource not in targets:
                    continue
                cost = 1 if resource is None or mode == "serial" else .65
                if max(loads) * (1 + cost / len(loads)) >= budget:
                    reason = "shared_overload"
        return dict(mode=mode, reason=reason, lanes=rows, **resources)

    @staticmethod
    def resources_for(profile):
        mix = parse_mix(profile)
        devices = mix[0] if mix else ROUTES.get(profile, ())
        cards = gpu_ids(profile)
        # Keep non-CUDA stages in the common budget. The Host does not
        # have reliable per-device occupancy for those providers.
        return cards + (None,) if not cards or any(d != "CUDA" for d in devices) else cards
