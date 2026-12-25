"""CUDA driver graph for fixed-window, index-free TensorRT-RTX streams."""
from contextlib import ExitStack
from dataclasses import replace
import ctypes as ct
from pathlib import Path

import numpy as np

P = ct.c_void_p
ref = ct.byref


class Pipeline:
    def __init__(self, stages, window, refine=False):
        self.refine = refine
        self.error = None
        self.v, self.p, self.z = (stages[k] for k in ("vec", "f0", "rvc"))
        self.win, self.device = window, self.v.device
        self.resources = ExitStack()
        self.call = self.device.call
        self.stream = self.v.stream
        self.graph = P()
        try:
            self._capture()
        except BaseException:
            self.close()
            raise

    def matches(self, window, refine):
        if self.refine != refine:
            return False
        if self.win == window:
            return True
        # SOLA runs after graph replay. A fade change alone is safe only if the
        # captured phase kernel still points at the same pitch-history sample.
        return (self.win.phase_anchor == window.phase_anchor
                and self.win.local_overlap == window.local_overlap
                and self.win == replace(window, overlap=self.win.overlap))

    def close(self):
        self.resources.close()
        self.callback = None

    def _buffer(self, n, dtype):
        size = ct.c_size_t(n * np.dtype(dtype).itemsize)
        host, gpu = P(), P()
        self.call("cuMemHostAlloc", ref(host), size, 0)
        self.resources.callback(self.call, "cuMemFreeHost", host)
        self.call("cuMemAlloc_v2", ref(gpu), size)
        self.resources.callback(self.call, "cuMemFree_v2", gpu)
        arr = np.ctypeslib.as_array((ct.c_ubyte * size.value).from_address(host.value)).view(dtype)
        return arr, gpu

    def _kernel(self, name, blocks, threads, *args):
        fn = P()
        self.call("cuModuleGetFunction", ref(fn), self.module, name)
        values = [ct.c_int(x) if type(x) is int else x for x in args]
        params = (P * len(values))(*(ct.addressof(x) for x in values))
        self.call("cuLaunchKernel", fn, blocks, 1, 1, threads, 1, 1, 0, self.stream, params, None)

    def _capture(self):
        w, v, p, z = self.win, self.v, self.p, self.z
        if (v.result[0].shape != (1, w.full // 2, 768) or
                p.result[0].size != w.pitch_window + 1 or
                z.inputs["feats"][0].shape != (1, w.decoded, 768) or
                w.decoded % 2 or w.full // 2 <= w.decoded // 2):
            raise ValueError("Invalid RTX bridge geometry")
        self.hist = self._buffer(w.full, np.float32)
        self.ctrl = self._buffer(4, np.float64)
        low, high = np.log1p(np.array([50., 1100.]) / 700.)
        self.ctrl[0][2:] = low, 254. / (high - low)
        self.module = P()
        self.call("cuModuleLoadData", ref(self.module), Path(__file__).with_name("rtx_bridge.ptx").read_bytes())
        self.resources.callback(self.call, "cuModuleUnload", self.module)
        start, done = P(), P()
        for event in (start, done):
            self.call("cuEventCreate", ref(event), 2)
            self.resources.callback(self.call, "cuEventDestroy_v2", event)
        graph = P()
        self.call("cuStreamBeginCapture_v2", self.stream, 1)
        try:
            self._record(start, done)
        finally:
            self.call("cuStreamEndCapture", self.stream, ref(graph))
            if graph:
                self.resources.callback(self.call, "cuGraphDestroy", graph)
        self.call("cuGraphInstantiateWithFlags", ref(self.graph), graph, ct.c_ulonglong(0))
        self.resources.callback(self.call, "cuGraphExecDestroy", self.graph)

    def _record(self, start, done):
        v, p, z, w = self.v, self.p, self.z, self.win
        s = self.stream

        def upload(pair):
            host, gpu = pair
            self.call("cuMemcpyHtoDAsync_v2", gpu, P(host.ctypes.data), ct.c_size_t(host.nbytes), s)

        def execute(stage, stream):
            if not stage.context.execute_async_v3(stream.value):
                raise RuntimeError("RTX graph capture failed")

        audio, ptr = v.inputs["audio"]
        wave, dst = p.inputs["waveform"]
        upload((audio, ptr))
        self.call("cuMemcpyDtoDAsync_v2", dst, P(ptr.value + audio.nbytes - wave.nbytes), ct.c_size_t(wave.nbytes), s)
        upload(p.inputs["threshold"])
        self.call("cuEventRecord", start, s)
        self.call("cuStreamWaitEvent", p.stream, start, 0)
        execute(p, p.stream)
        if self.refine:
            # Run exactly the same selective correction as the standalone
            # staged path. Only the small pitch vector crosses the bus.
            from .stream import refine_high_pitch
            host, gpu = p.result
            size = ct.c_size_t(host.nbytes)
            address = P(host.ctypes.data)
            samples = audio[0, -wave.size:]

            def correct(_, host=host):
                try:
                    host[:] = refine_high_pitch(host, samples)
                except BaseException as error:
                    self.error = error

            self.callback = ct.WINFUNCTYPE(None, P)(correct)
            self.call("cuMemcpyDtoHAsync_v2", address, gpu, size, p.stream)
            self.call("cuLaunchHostFunc", p.stream, self.callback, None)
            self.call("cuMemcpyHtoDAsync_v2", gpu, address, size, p.stream)
        self.call("cuEventRecord", done, p.stream)
        execute(v, s)
        v.advance(s)
        for key in ("noise", "excitation", "sid", "p_len"):
            upload(z.inputs[key])
        upload(self.hist)
        upload(self.ctrl)
        self.call("cuStreamWaitEvent", s, done, 0)
        count = w.pitch_window + 1
        mode = 0 if not w.short_pitch else 1 if w.short_pitch_tier in ("D", "E") else 2
        self._kernel(b"bridge", w.decoded * 3, 256, v.result[1], z.inputs["feats"][1], p.result[1],
                     self.hist[1], self.ctrl[1], z.inputs["pitchf"][1], z.inputs["pitch"][1],
                     w.full, w.decoded, count, count - w.hop - 3, mode)
        self._kernel(b"align_phase", 1, 1, z.inputs["pitchf"][1], self.ctrl[1], z.inputs["phase"][1], w.phase_anchor)
        execute(z, s)
        for host, gpu in (p.result, z.result):
            self.call("cuMemcpyDtoHAsync_v2", P(host.ctypes.data), gpu, ct.c_size_t(host.nbytes), s)

    def replay(self, state, options):
        v, p, z = self.v, self.p, self.z
        state.advance_noise()
        np.copyto(v.inputs["audio"][0][0], state.audio)
        p.inputs["threshold"][0].fill(options.rmvpe_threshold)
        z.inputs["sid"][0].fill(options.speaker)
        z.inputs["p_len"][0].fill(self.win.decoded)
        np.copyto(z.inputs["noise"][0], state.noise)
        np.copyto(z.inputs["excitation"][0], state.excitation)
        np.copyto(self.hist[0], state.pitch)
        self.ctrl[0][:2] = state.anchor_phase, np.float32(2 ** (options.pitch / 12))
        self.call("cuGraphLaunch", self.graph, self.stream)
        try:
            level = (state.prepare_level(self.win.waveform)
                     if options.volume_mode == "rms" and options.rms_mix != 1 else None)
        finally:
            self.call("cuStreamSynchronize", self.stream)
        if self.error is not None:
            error, self.error = self.error, None
            raise error
        if not np.isfinite(z.result[0]).all() or not np.isfinite(p.result[0]).all():
            raise ValueError("Non-finite TensorRT-RTX output")
        return z.result[0].copy(), p.result[0].copy(), level
