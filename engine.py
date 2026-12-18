"""Device-independent, single-owner RVC v2 streaming engine."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from weakref import WeakValueDictionary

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


class _Indexes:
    """Lanes in one engine family can share a fully initialized CPU index."""

    def __init__(self):
        self.lock = Lock()
        self.items = WeakValueDictionary()

    def load(self, path):
        import faiss
        path = Path(path).resolve(strict=True)
        with self.lock:
            stat = path.stat()
            key = path, stat.st_ino, stat.st_size, stat.st_mtime_ns
            index = self.items.get(key)
            if index is None:
                index = faiss.read_index(str(path))
                if index.d != 768 or not index.is_trained or index.ntotal < 1:
                    raise ValueError("Expected a trained 768-dimensional RVC index")
                if hasattr(index, "make_direct_map"):
                    index.make_direct_map()
                # Only the known read-only search path shares an index.
                if type(index) in (faiss.IndexIVFFlat, faiss.IndexFlatL2, faiss.IndexFlatIP):
                    self.items[key] = index
            return index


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
        self._indexes = _Indexes()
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
        self._indexes = previous._indexes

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
        child._indexes = self._indexes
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
            self._index = self._indexes.load(self.index_path)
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
                # The first and last units have only one decoder frame.
                result = np.empty((len(pitch), units.shape[1]), np.float32)
                for frames, rows in ((slice(None, None, 2), slice(None, -1)),
                                     (slice(1, None, 2), slice(1, None))):
                    np.multiply(delta[rows], ratio[frames], out=result[frames])
                    result[frames] += units[rows]
                return result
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
        win = Window(len(pcm), options.extra, options.overlap,
                     getattr(self.runtime, "history", DECODER_HISTORY),
                     fast_waveform=getattr(self.runtime, "fast_waveform", False))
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
        # Unprotected FAISS mixing does not need a CPU copy of the F0 mask.
        need_mask = options.index_rate and options.protect < .5
        resident = bridge(feed, win, options.pitch, state) if bridge and not need_mask else None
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
        generated = getattr(self.runtime, "waveform_frames", None) or win.decoded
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
            # Overlap the CPU RNG with outstanding front-end work. Only the
            # phase anchor below needs the revised pitch for this packet.
            prepare_noise = self._external and future is not None
            if prepare_noise:
                state.advance_noise()
            # The dry level and silence check need no decoder output. Run
            # them while the GPU is busy without advancing another packet.
            silent = not (pcm.any() or state.raw[:-len(pcm)].any())
            level = (state.prepare_level(generated) if future is not None
                     and options.volume_mode == "rms" and options.rms_mix != 1 else None)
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
        pack = getattr(self.runtime, "pack_index", None)
        packed = pack(units, nearest, hz, options) if nearest is not None and pack else None
        feed = {
            "feats": (resident if resident is not None else packed if packed is not None
                      else self._expand(units, nearest, hz, options)[None]),
            "p_len": np.array([win.decoded], np.int64),
            "sid": np.array([options.speaker], np.int64),
        }
        if hz is not None:
            feed.update(pitch=coarse_pitch(hz)[None], pitchf=hz[None])
        if gpu_pitch is not None:
            feed.update(gpu_pitch.feed)
        if self._external:
            feed.update(state.sources(hz, gpu_pitch.phase_sums if gpu_pitch is not None else None,
                                      prepared=prepare_noise))
        ready = perf_counter()
        decoded = self._run("rvc", feed)
        inferred = perf_counter()
        if silent:
            decoded = np.zeros_like(decoded)
        wet = state.join(decoder_pcm(decoded, generated), options.rms_mix, options.volume_mode, source=level)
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
            "solaOffset": state.offset, "wsola": state.wsola, "overlapSamples": win.overlap,
            "gpuFeatures": resident is not None,
            "indexDownloadBytes": tail.nbytes if tail is not None else None,
            "indexUploadBytes": packed.nbytes if packed is not None else None,
            "gpuPitch": gpu_pitch is not None, "parallelFront": parallel,
            "voicedFrames": (gpu_pitch.voiced if gpu_pitch is not None else
                             int(np.count_nonzero(hz[-win.hop:] > 0)) if hz is not None else 0),
            "peak": float(np.max(np.abs(wet))), "clipped": int(np.count_nonzero(np.abs(wet) >= 1.)),
            "ms": {k: v * 1000 for k, v in timings.items()},
        }
        return pcm_out
