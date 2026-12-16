"""Device-independent, single-owner RVC v2 streaming engine."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .stream import Window, Timeline, coarse_pitch, decoder_pcm, CONTEXT, OVERLAP, CONTEXTS, OVERLAPS
else:
    from stream import Window, Timeline, coarse_pitch, decoder_pcm, CONTEXT, OVERLAP, CONTEXTS, OVERLAPS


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

    def _retrieve(self, features, pitch, options):
        if not options.index_rate:
            return features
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
        _, ids = self._index.search(np.concatenate((features[:1], features[1::2])), 1)
        if (ids < 0).any():
            raise ValueError("No matching RVC index entry")
        nearest = np.stack([self._index.reconstruct(int(i)) for i in ids[:, 0]])
        ratio = np.full((len(features), 1), options.index_rate, dtype=np.float32)
        if pitch is not None and options.protect < .5:
            ratio[pitch < 1] *= options.protect
        return features + (nearest.repeat(2, axis=0)[1:-1] - features) * ratio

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
        win = Window(len(pcm), options.extra, min(len(pcm), options.overlap))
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
        resident = bridge(feed, win, options.pitch) if bridge and not options.index_rate else None
        hz = None if resident is not None else state.update_pitch(self._run("f0", feed), options.pitch)
        return hz, resident, perf_counter() - start

    def _convert(self, pcm, win, options):
        start = perf_counter()
        lengths = win.graph_frames, win.decoder_graph_frames, win.pitch_graph_frames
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
            if resident is None:
                units = self._run("vec", {"audio": state.audio[None]})
                if units.shape != (1, win.full // 2, 768):
                    raise ValueError("Expected ContentVec layer 12 with 768 channels")
                # Each pair straddles a 20 ms unit boundary. Keep the same 10 ms
                # phase in CUDA expansion and the optional index lookup.
                units = units[0, -(win.decoded // 2 + 1):]
                features = np.repeat(units, 2, axis=0)[1:-1]
            encoded = perf_counter()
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
            "feats": resident if resident is not None else self._retrieve(features, hz, options)[None],
            "p_len": np.array([win.decoded], np.int64),
            "sid": np.array([options.speaker], np.int64),
        }
        if hz is not None:
            feed.update(pitch=coarse_pitch(hz)[None], pitchf=hz[None])
        if gpu_pitch is not None:
            feed.update(gpu_pitch.feed)
        if self._external:
            feed.update(state.sources(hz, gpu_pitch.phase_sum if gpu_pitch is not None else None))
        ready = perf_counter()
        decoded = self._run("rvc", feed)
        inferred = perf_counter()
        if not state.raw.any():
            decoded = np.zeros_like(decoded)
        wet = state.join(decoder_pcm(decoded, win.decoded), options.rms_mix, options.volume_mode)
        if not np.isfinite(wet).all():
            raise ValueError("Invalid output")
        pcm_out = np.clip(np.rint(wet * 32768.), -32768, 32767).astype(np.int16)
        end = perf_counter()
        timings = {
            "prepare": prep - start, "features": encoded - prep, "pitch": pitch_time, "front": pitched - prep,
            "condition": ready - pitched, "decode": inferred - ready, "output": end - inferred,
            "total": end - start,
        }
        self.last = {
            "endSample": state.position, "historyFrames": state.pitch.size,
            "decodedFrames": win.decoded, "solaOffset": state.offset,
            "gpuFeatures": resident is not None,
            "gpuPitch": gpu_pitch is not None, "parallelFront": parallel,
            "voicedFrames": (gpu_pitch.voiced if gpu_pitch is not None else
                             int(np.count_nonzero(hz[-win.hop:] > 0)) if hz is not None else 0),
            "peak": float(np.max(np.abs(wet))), "clipped": int(np.count_nonzero(np.abs(wet) >= 1.)),
            "ms": {k: v * 1000 for k, v in timings.items()},
        }
        return pcm_out
