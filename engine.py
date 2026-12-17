"""Device-independent, single-owner RVC v2 streaming engine."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .stream import Window, Timeline, coarse_pitch, decoder_pcm, CONTEXT, OVERLAP, CONTEXTS, OVERLAPS, DECODER_HISTORY
else:
    from stream import Window, Timeline, coarse_pitch, decoder_pcm, CONTEXT, OVERLAP, CONTEXTS, OVERLAPS, DECODER_HISTORY


@dataclass(frozen=True)
class Options:
    pitch: int = 0
    speaker: int = 0
    index_rate: float = 0.
    protect: float = .5
    rms_mix: float = .5
    extra: int = CONTEXT
    overlap: int = OVERLAP
    volume_mode: str = "rms"
    rmvpe_threshold: float = .03

    def __post_init__(self):
        if not (type(self.pitch) is int and type(self.speaker) is int
                and -48 <= self.pitch <= 48 and 0 <= self.speaker <= 65535
                and 0 <= self.index_rate <= 1 and 0 <= self.protect <= .5
                and self.volume_mode in ("rms", "sqrt", "off") and 0 <= self.rmvpe_threshold <= 1
                and 0 <= self.rms_mix <= 1 and type(self.extra) is int and type(self.overlap) is int
                and self.extra in CONTEXTS and self.overlap in OVERLAPS):
            raise ValueError("Invalid RVC options")


class Engine:
    def __init__(self, model: Path, pretrain: Path, profile="cpu", index=None,
                 *, seed=0, runtime=None, fallback=None):
        if runtime is None:
            if __package__:
                from .runtime import Runtime
            else:
                from runtime import Runtime
            runtime = Runtime(model=model, pretrain=pretrain, profile=profile, fallback=fallback)
        self.runtime = runtime
        self.index_path = index
        self._index = None
        self.seed = seed
        self.timeline = None
        self.last = {}
        self.closed = False
        self._frames = None
        self._external = False
        self._pitch_input = True
        self._window = None
        self._worker = None

    def reset(self):
        self.timeline = None
        self.last = {}

    def close(self):
        if not self.closed:
            self.reset()
            self._index = None
            if self._worker is not None:
                self._worker.shutdown(wait=True)
                self._worker = None
            self.runtime.close()
            self.closed = True

    def info(self):
        return {**self.runtime.info(), "stream": dict(self.last), "externalSources": self._external}

    def reuse_from(self, previous, standby):
        self.runtime.reuse_from(previous.runtime, standby)

    def decoder(self):
        return self.runtime.decoder()

    @property
    def can_share(self):
        return not self.closed and self._frames is not None and self._external and self.runtime.can_share

    def fork(self, model=None, index=None, *, separate_cuda=False, vec=None):
        if not self.can_share:
            raise ValueError("Engine unavailable for sharing")
        child = Engine(None, None, index=self.index_path if model is None else index,
                       seed=self.seed, runtime=self.runtime.fork(model, separate_cuda=separate_cuda, **({"vec": vec} if vec else {})))
        child._frames = self._frames
        child._window = self._window
        child._external = self._external
        child._pitch_input = self._pitch_input
        if vec or not child.runtime.info()["stages"]["rvc"]["reused"]:
            try:
                child.warmup(self._window.block, Options(extra=self._window.extra, overlap=self._window.overlap))
            except Exception:
                child.close()
                raise
            if not separate_cuda:
                self.runtime.remember_decoder(child.runtime)
        return child

    def warmup(self, frames, options=Options()):
        Window(frames)
        self.reset()
        try:
            tone = np.sin(np.arange(frames) * (2 * np.pi * 220 / 48000))
            self.process((tone * 4096).astype(np.int16), options)
        finally:
            self.reset()

    def _neighbors(self, units):
        if not self.index_path:
            raise ValueError("An index is required for index mixing")
        if self._index is None:
            import faiss
            index = faiss.read_index(str(self.index_path))
            if index.d != 768 or not index.is_trained or index.ntotal < 1:
                raise ValueError("Expected a trained 768-dimensional RVC index")
            if hasattr(index, "make_direct_map"):
                index.make_direct_map()
            self._index = index
        _, ids = self._index.search(np.ascontiguousarray(units), 1)
        if (ids < 0).any():
            raise ValueError("No matching RVC index entry")
        batch = getattr(self._index, "reconstruct_batch", None)
        return (batch(ids[:, 0]) if batch is not None else
                np.stack([self._index.reconstruct(int(i)) for i in ids[:, 0]]))

    @staticmethod
    def _expand(units, nearest, pitch, options):
        # Only protection needs a per-10 ms weight. Otherwise mix each
        # 20 ms unit once, before the decoder's half-hop expansion.
        if nearest is not None:
            delta = nearest - units
            if pitch is not None and options.protect < .5:
                ratio = np.full((len(pitch), 1), options.index_rate, dtype=np.float32)
                ratio[pitch < 1] *= options.protect
                return units.repeat(2, axis=0)[1:-1] + delta.repeat(2, axis=0)[1:-1] * ratio
            units = units + delta * np.float32(options.index_rate)
        return units.repeat(2, axis=0)[1:-1]

    def _run(self, name, feed):
        result = np.asarray(self.runtime.run(name, feed), dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError(f"Non-finite output from {name}")
        return result

    def process(self, pcm, options=Options()):
        if self.closed:
            raise RuntimeError("Closed stream")
        if pcm.dtype != np.int16 or pcm.ndim != 1:
            raise ValueError("Expected mono signed 16-bit PCM")
        win = Window(len(pcm), options.extra, min(len(pcm), options.overlap),
                     getattr(self.runtime, "history", DECODER_HISTORY))
        try:
            return self._convert(pcm, win, options)
        except Exception:
            # Never reuse a half-advanced pitch/noise/SOLA state after a failed block.
            self.reset()
            raise

    def _analyze_pitch(self, state, win, options):
        start = perf_counter()
        feed = {"waveform": state.audio[None, -win.pitch_window * 160:],
                "threshold": np.array([options.rmvpe_threshold], np.float32)}
        bridge = getattr(self.runtime, "gpu_pitch", None)
        resident = bridge(feed, win, options.pitch, state) if bridge and not options.index_rate else None
        if resident is None and state.device_pitch is not None:
            state.device_pitch.sync_history(state.pitch, upload=False)
            state.device_pitch = None
        hz = None if resident is not None else state.update_pitch(self._run("f0", feed), options.pitch)
        return hz, resident, perf_counter() - start

    def _convert(self, pcm, win, options):
        start = perf_counter()
        lengths = win.graph_frames, win.decoder_graph_frames, win.pitch_graph_frames, win.waveform
        if lengths != self._frames:
            self.reset()
            self._frames = None
            self.runtime.configure(*lengths)
            inputs = self.runtime.info()["stages"]["rvc"]["inputs"]
            self._external = "noise" in inputs
            self._pitch_input = "pitch" in inputs or "feats" not in inputs
            self._frames = lengths
        if win != self._window:
            self.reset()
            self._window = win
        if self.timeline is None:
            self.timeline = Timeline(win, self.seed)
        state = self.timeline
        state.push(pcm)
        prep = perf_counter()
        # The two front ends read the same immutable audio slice. Each lane
        # drains its own future even on failure before resetting the timeline.
        parallel = self._pitch_input and getattr(self.runtime, "parallel_front", False)
        future = None
        if parallel:
            if self._worker is None:
                self._worker = ThreadPoolExecutor(1, thread_name_prefix="hybrid-f0")
            future = self._worker.submit(self._analyze_pitch, state, win, options)
        try:
            bridge = getattr(self.runtime, "gpu_features", None)
            resident = bridge(state.audio[None]) if bridge and not options.index_rate else None
            download = getattr(self.runtime, "index_units", None)
            tail = download(state.audio[None]) if download and options.index_rate else None
            if resident is None:
                if tail is None:
                    units = self._run("vec", {"audio": state.audio[None]})
                    if units.shape != (1, win.full // 2, 768):
                        raise ValueError("Expected ContentVec layer 12 with 768 channels")
                    units = units[0, -(win.decoded // 2 + 1):]
                else:
                    units = tail
            encoded = perf_counter()
            # FAISS only depends on ContentVec. Do not wait for RMVPE here.
            nearest = self._neighbors(units) if options.index_rate else None
            searched = perf_counter()
        except BaseException:
            if future is not None:
                future.exception()
            raise
        hz = gpu_pitch = None
        pitch_time = 0.
        if self._pitch_input:
            hz, gpu_pitch, pitch_time = (future.result() if future is not None
                                         else self._analyze_pitch(state, win, options))
        pitched = perf_counter()
        feed = {
            "feats": resident if resident is not None else self._expand(units, nearest, hz, options)[None],
            "p_len": np.array([win.decoded], np.int64),
            "sid": np.array([options.speaker], np.int64),
        }
        if hz is not None:
            feed.update(pitch=coarse_pitch(hz)[None], pitchf=hz[None])
        if gpu_pitch is not None:
            feed.update(gpu_pitch.feed)
        if self._external:
            feed.update(state.sources(hz, gpu_pitch.phase_sums if gpu_pitch is not None else None))
        ready = perf_counter()
        decoded = self._run("rvc", feed)
        inferred = perf_counter()
        if not state.raw.any():
            decoded = np.zeros_like(decoded)
        generated = getattr(self.runtime, "waveform_frames", None) or win.decoded
        wet = state.join(decoder_pcm(decoded, generated), options.rms_mix, options.volume_mode)
        if not np.isfinite(wet).all():
            raise ValueError("Invalid output")
        pcm_out = np.clip(np.rint(wet * 32768.), -32768, 32767).astype(np.int16)
        end = perf_counter()
        timings = {
            "prepare": prep - start, "features": encoded - prep, "pitch": pitch_time, "front": pitched - prep,
            "index": searched - encoded if options.index_rate else 0.,
            "condition": ready - pitched, "decode": inferred - ready, "output": end - inferred,
            "total": end - start,
        }
        self.last = {
            "endSample": state.position, "historyFrames": state.pitch.size,
            "decodedFrames": win.decoded, "decoderHistoryMs": (win.decoded - win.hop) * 10,
            "waveformFrames": generated,
            "solaOffset": state.offset, "wsola": state.wsola,
            "gpuFeatures": resident is not None,
            "indexDownloadBytes": tail.nbytes if tail is not None else None,
            "gpuPitch": gpu_pitch is not None, "parallelFront": parallel,
            "voicedFrames": (gpu_pitch.voiced if gpu_pitch is not None else
                             int(np.count_nonzero(hz[-win.hop:] > 0)) if hz is not None else 0),
            "peak": float(np.max(np.abs(wet))), "clipped": int(np.count_nonzero(np.abs(wet) >= 1.)),
            "ms": {k: v * 1000 for k, v in timings.items()},
        }
        return pcm_out
