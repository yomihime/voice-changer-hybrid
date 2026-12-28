"""Device-independent, single-owner RVC v2 streaming engine."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from weakref import WeakValueDictionary

import numpy as np

if __package__:
    from .stream import refine_high_pitch, focus_harmonics, limit_peaks
    from .stream import Window, Timeline, coarse_pitch, decoder_pcm, CONTEXT, OVERLAP, CONTEXTS, OVERLAPS, DECODER_HISTORY, HOP, SEARCH
else:
    from stream import refine_high_pitch, focus_harmonics, limit_peaks
    from stream import Window, Timeline, coarse_pitch, decoder_pcm, CONTEXT, OVERLAP, CONTEXTS, OVERLAPS, DECODER_HISTORY, HOP, SEARCH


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
    index_scope: str = "auto"

    def __post_init__(self):
        if not (type(self.pitch) is int and type(self.speaker) is int
                and -48 <= self.pitch <= 48 and 0 <= self.speaker <= 65535
                and 0 <= self.index_rate <= 1 and 0 <= self.protect <= .5
                and self.index_scope in ("auto", "full", "recent", "short")
                and self.volume_mode in ("rms", "sqrt", "off") and 0 <= self.rmvpe_threshold <= 1
                and 0 <= self.rms_mix <= 1 and type(self.extra) is int and type(self.overlap) is int
                and self.extra in CONTEXTS and self.overlap in OVERLAPS):
            raise ValueError("Invalid RVC options")


def _correct_octaves(hz, audio):
    """Check isolated octave jumps against the observed 16 kHz period."""
    f = hz.reshape(-1)
    if f.size < 5 or audio.size != (f.size - 1) * 160:
        return hz, 0
    left, mid, right = f[1:-3], f[2:-2], f[3:-1]
    target = (left + right) * .5
    steady = ((target >= 55) & (target <= 1000) & (mid >= 40)
              & (abs(left - right) < .035 * target)
              & (abs(f[:-4] - left) < .035 * target)
              & (abs(f[4:] - right) < .035 * target))
    octave = np.minimum(abs(2 * mid - target), abs(.5 * mid - target)) < .04 * target
    result, count = hz, 0
    for j in np.flatnonzero(steady & octave):
        center = (j + 2) * 160
        x = audio[center - 320:center + 320]
        x = x - x.mean()
        if x @ x < 1e-6:
            continue

        def correlation(freq):
            lag = round(16000 / float(freq))
            a, b = x[:-lag], x[lag:]
            return (a @ b) / max(1e-12, np.sqrt((a @ a) * (b @ b)))

        score = correlation(target[j])
        if score > .8 and score > correlation(mid[j]) + .12:
            if not count:
                result = hz.copy()
            result.reshape(-1)[j + 2] = target[j]
            count += 1
    return result, count


# Limit speculative reads only. Explicit mixing still accepts larger indexes.
INDEX_PREWARM_BYTES = 64 * 1024 * 1024


@contextmanager
def _index_threads(runtime, index, rows):
    # On RTX even a 16-row IVF query can leave a full OpenMP team spinning
    # across callbacks. That starves live audio while preparing another graph.
    # Bound only the calling lane's search and reconstruction. Do not change
    # the search range, nprobe, or another runtime's CPU thread selection.
    # Native wraps Runtime as .route. On Runtime itself .route is a device tuple.
    route = runtime if hasattr(runtime, "rtx_model") else getattr(runtime, "route", None)
    if getattr(route, "rtx_model", None) is not None and getattr(index, "nprobe", None) == 1:
        import faiss
        if type(index) is faiss.IndexIVFFlat:
            cap = 1 if rows <= 64 else 2
            if index.nlist > 512 or index.ntotal > 512 * index.nlist:
                cap = 4
            previous = faiss.omp_get_max_threads()
            if previous > cap:
                faiss.omp_set_num_threads(cap)
                try:
                    yield
                finally:
                    faiss.omp_set_num_threads(previous)
                return
    yield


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
        self.idle_skip = os.environ.get("VC_HYBRID_IDLE_SKIP", "1") != "0"
        fade = os.environ.get("VC_HYBRID_ADAPTIVE_FADE")
        self.adaptive_fade = None if fade is None else fade == "1"
        self.octave_guard = os.environ.get("VC_HYBRID_OCTAVE_GUARD") == "1"
        self.adaptive_index = os.environ.get("VC_HYBRID_ADAPTIVE_INDEX") == "1"
        self._can_rest = False
        self._advance_vec = False
        self._silent_pitch = None

    def reset(self):
        self.timeline = None
        self.last = {}
        self._silent_pitch = None

    def detach(self):
        """Transfer ownership of the runtime only, never a lane's audio."""
        self.reset()
        self._index = None
        if self._worker is not None:
            self._worker.shutdown(wait=True)
            self._worker = None
        self.closed = True
        return self.runtime

    def close(self):
        if not self.closed:
            self.detach().close()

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

    def fork(self, model=None, index=None, *, separate_cuda=False, vec=None, rtx_model=None):
        if not self.can_share:
            raise ValueError("Engine unavailable for sharing")
        overrides = {"vec": vec} if vec else {}
        if rtx_model is not None:
            overrides["rtx_model"] = rtx_model
        child = Engine(None, None, index=self.index_path if model is None else index,
                       seed=self.seed, runtime=self.runtime.fork(model, separate_cuda=separate_cuda, **overrides))
        child._frames = self._frames
        child._indexes = self._indexes
        child._window = self._window
        child._external = self._external
        child._pitch_input = self._pitch_input
        child_stages = child.runtime.info()["stages"]
        child._configure_idle(child_stages)
        child._can_rest = child._can_rest and child.runtime.can_share
        child.idle_skip = self.idle_skip
        child.adaptive_fade = self.adaptive_fade
        child.octave_guard = self.octave_guard
        child.adaptive_index = self.adaptive_index
        if vec or not child_stages["rvc"]["reused"]:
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
            block = (tone * 4096).astype(np.int16)
            self.process(block, options)
            if not options.index_rate:
                self._warm_optional_index()
            warm = getattr(self.runtime, "warm_history", None)
            if warm and warm() and not self.octave_guard:
                # Three full-window blocks, then one staged update and one
                # captured update. The first block above also warms FAISS.
                no_index = replace(options, index_rate=0.)
                for _ in range(4):
                    self.process(block, no_index)
        finally:
            self.reset()

    def _warm_optional_index(self):
        """Prime the shared CPU search without mixing into a stream."""
        if not self.index_path or self._index is not None:
            return
        try:
            if 0 < Path(self.index_path).stat().st_size <= INDEX_PREWARM_BYTES:
                self._neighbors(np.zeros((1, 768), np.float32))
        except (ImportError, OSError, RuntimeError, ValueError, MemoryError, AttributeError, TypeError):
            # A failed optional probe must not leave a half-initialized index.
            # An explicit request will retry and surface the actual error.
            self._index = None

    def _neighbors(self, units):
        if not self.index_path:
            raise ValueError("An index is required for index mixing")
        if self._index is None:
            self._index = self._indexes.load(self.index_path)
        # Inverse-distance weights only apply to FAISS METRIC_L2.
        adaptive = self.adaptive_index and getattr(self._index, "metric_type", None) == 1
        with _index_threads(self.runtime, self._index, len(units)):
            dist, ids = self._index.search(np.ascontiguousarray(units), 4 if adaptive else 1)
            if (ids[:, 0] < 0).any():
                raise ValueError("No matching RVC index entry")
            batch = getattr(self._index, "reconstruct_batch", None)
            rows = np.where(ids < 0, ids[:, :1], ids).ravel() if adaptive else ids[:, 0]
            vectors = (batch(rows) if batch is not None else
                       np.stack([self._index.reconstruct(int(i)) for i in rows]))
        if not adaptive:
            return vectors
        # Sparse IVF lists can return fewer than k matches. Bound the
        # contribution of distant matches, then apply normal F0 protection.
        d = np.maximum(dist, 1e-8)
        weights = np.square(d[:, :1] / d)
        weights[ids < 0] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        mixed = np.einsum("ij,ijk->ik", weights, vectors.reshape(*ids.shape, -1))
        energy = np.einsum("ij,ij->i", units, units)[:, None]
        confidence = np.clip(1 - dist[:, :1] / np.maximum(energy, 1e-8), 0, 1)
        return units + confidence * (mixed - units)

    def _retrieve(self, units, win, scope):
        # Restrict the time span of queries, never the FAISS database. Older
        # decoder positions retain their own L12 features and alignment.
        if scope == "auto":
            tier = getattr(self.runtime, "index_tier", None)
            scope = {"E": "recent", "D": "recent", "F": "short", "G": "short"}.get(tier, "full")
        if scope == "full":
            return self._neighbors(units)
        # Cover the whole output, fade and SOLA search even for 1 s blocks.
        # The expanded grid uses a half-hop at each end.
        span = win.block + win.overlap + SEARCH
        count = max(42 if scope == "recent" else 16, 1 + (span + 2 * HOP - 1) // (2 * HOP))
        if count >= len(units):
            return self._neighbors(units)
        result = units.copy()
        result[-count:] = self._neighbors(units[-count:])
        return result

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
                     fast_waveform=getattr(self.runtime, "fast_waveform", False),
                     short_pitch_tier=getattr(self.runtime, "short_pitch_tier", None))
        try:
            return self._convert(pcm, win, options)
        except Exception:
            # Never reuse a half-advanced pitch/noise/SOLA state after a failed block.
            self.reset()
            raise

    @staticmethod
    def _pitch_feed(state, win, options):
        return {"waveform": state.audio[None, -win.pitch_window * 160:],
                "threshold": np.array([options.rmvpe_threshold], np.float32)}

    def _finish_pitch(self, state, feed, options, raw):
        if self.octave_guard:
            raw, self._corrections = _correct_octaves(raw, feed["waveform"][0])
        if state.local_mix:
            raw = refine_high_pitch(raw, feed["waveform"][0])
        return state.update_pitch(raw, options.pitch)

    def _analyze_pitch(self, state, win, options):
        start = perf_counter()
        feed = self._pitch_feed(state, win, options)
        bridge = getattr(self.runtime, "gpu_pitch", None)
        # Unprotected FAISS mixing does not need a CPU copy of the F0 mask.
        need_mask = self.octave_guard or (options.index_rate and options.protect < .5)
        resident = bridge(feed, win, options.pitch, state) if bridge and not need_mask else None
        if resident is None and state.device_pitch is not None:
            state.device_pitch.sync_history(state.pitch, upload=False)
            state.device_pitch = None
        hz = None
        if resident is None:
            hz = self._finish_pitch(state, feed, options, self._run("f0", feed))
        return hz, resident, perf_counter() - start

    def _configure_idle(self, stages):
        # A streaming encoder can opt into advancing just its normal per-lane
        # content path on exact silence. Re-seeding is a different contract:
        # such graphs reconstruct their own caches on the next active block.
        vec = stages.get("vec", {})
        self._advance_vec = vec.get("advanceOnIdle") is True
        self._can_rest = ({"noise", "phase", "excitation", "pitch"} <= set(stages["rvc"]["inputs"])
                          and all(stages.get(k, {}).get("stateless") is True for k in ("f0", "rvc"))
                          and (self._advance_vec or vec.get("stateless") is True
                               or vec.get("reseedAfterIdle") is True))

    def _convert(self, pcm, win, options):
        start = perf_counter()
        self._corrections = 0
        lengths = win.graph_frames, win.decoder_graph_frames, win.pitch_graph_frames, win.waveform
        if lengths != self._frames or (self._window is not None and win.block != self._window.block
                                       and hasattr(self.runtime, "plan_window")):
            self.reset()
            self._frames = None
            if hasattr(self.runtime, "plan_window"):
                self.runtime.plan_window(win)
            self.runtime.configure(*lengths)
            stages = self.runtime.info()["stages"]
            inputs = stages["rvc"]["inputs"]
            self._external = "noise" in inputs
            self._pitch_input = "pitch" in inputs or "feats" not in inputs
            self._configure_idle(stages)
            self._frames = lengths
        if win != self._window:
            self.reset()
            self._window = win
        generated = getattr(self.runtime, "waveform_frames", None) or win.decoded
        if self.timeline is None:
            self.timeline = Timeline(win, self.seed, generated,
                                     responsive_rms=getattr(self.runtime, "responsive_rms", False),
                                     focused_rms=getattr(self.runtime, "focused_rms", False))
        state = self.timeline
        state.push(pcm)
        # This is exactly the mask used to silence the decoder below. Never
        # classify a breath, an unvoiced consonant or even one PCM bit as idle.
        silent = state.silent
        # Always bind and exercise a fresh route once, including a new lane
        # or a shape change, even if its first packet is digital silence.
        if (silent and state.position > win.block and self.idle_skip and self._can_rest and not state.audio.any()
                and (not options.index_rate or self._index is not None)):
            return self._idle(state, win, options, generated, start)
        self._silent_pitch = None
        if hasattr(self.runtime, "begin_block"):
            self.runtime.begin_block(state)
        prep = perf_counter()
        pipeline = (not options.index_rate and not self.octave_guard and self._external
                    and getattr(self.runtime, "run_pipeline", None))
        if pipeline:
            result = pipeline(state, options)
            if result is not None:
                decoded, raw, level = result
                # Keep the CPU history current for FAISS, idle and staged execution.
                hz = state.update_pitch(raw, options.pitch)
                state.sources(hz, prepared=True)
                inferred = perf_counter()
                elapsed = dict(prepare=prep-start, features=0., pitch=0., front=0., index=0.,
                               condition=0., decode=0., pipeline=inferred-prep)
                if silent:
                    decoded.fill(0)
                pcm_out = self._finish(options, decoder_pcm(decoded, generated), start, inferred,
                                       elapsed, hz, None, level=level, parallel=True, resident=True)
                self.last.update(singleGraph=True, gpuPitch=True)
                return pcm_out
        # The two front ends read the same immutable audio slice. Each lane
        # drains its own future even on failure before resetting the timeline.
        parallel = self._pitch_input and getattr(self.runtime, "parallel_front", False)
        future = collect = None
        # CUDA can launch both graphs on this thread. With a CPU index keep
        # pitch correction on a worker so it can overlap the FAISS search.
        enqueue = getattr(self.runtime, "enqueue_pitch", None)
        if parallel and enqueue and not options.index_rate and state.device_pitch is None:
            pitch_feed = self._pitch_feed(state, win, options)
            collect = enqueue(pitch_feed)
        if parallel and collect is None:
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
            nearest = self._retrieve(units, win, options.index_scope) if options.index_rate else None
            searched = perf_counter()
            # Overlap the CPU RNG with outstanding front-end work. Only the
            # phase anchor below needs the revised pitch for this packet.
            prepare_noise = self._external and parallel
            if prepare_noise:
                state.advance_noise()
            # Prepare the dry level while the GPU is busy.
            level = (state.prepare_level(generated) if parallel
                     and options.volume_mode == "rms" and options.rms_mix != 1 else None)
        except BaseException:
            if future is not None:
                future.exception()
            if collect is not None:
                try:
                    collect()
                except Exception:
                    pass  # Preserve the first front-end error.
            raise
        hz = gpu_pitch = None
        pitch_time = 0.
        if collect is not None:
            hz = self._finish_pitch(state, pitch_feed, options, collect())
            pitch_time = perf_counter() - prep
        elif self._pitch_input:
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
        if pipeline:
            self.runtime.prepare_pipeline(win)
        inferred = perf_counter()
        if silent:
            decoded = np.zeros_like(decoded)
        elapsed = dict(prepare=prep - start, features=encoded - prep, pitch=pitch_time,
                       front=pitched - prep, index=searched - encoded if options.index_rate else 0.,
                       condition=ready - pitched, decode=inferred - ready)
        return self._finish(options, decoder_pcm(decoded, generated), start, inferred, elapsed,
                            hz, gpu_pitch, level=level, parallel=parallel, resident=resident,
                            tail=tail, packed=packed)

    def _idle(self, state, win, options, generated, start):
        # Continue running pitch until zero input has produced an all-zero
        # history. A device-owned pitch ring must still advance on its device.
        prep = perf_counter()
        features = 0.
        if self._advance_vec:
            if hasattr(self.runtime, "begin_block"):
                self.runtime.begin_block(state)
            self._run("vec", {"audio": state.audio[None]})
            features = perf_counter() - prep
        if (self._silent_pitch == options.rmvpe_threshold and state.device_pitch is None
                and not state.pitch.any()):
            hz, gpu_pitch, elapsed = state.pitch[:win.decoded], None, 0.
            idle = "sleep"
        else:
            hz, gpu_pitch, elapsed = self._analyze_pitch(state, win, options)
            self._silent_pitch = (options.rmvpe_threshold if gpu_pitch is None and not state.pitch.any()
                                  else None)
            idle = "pitch"
        pitched = perf_counter()
        # Advance seeded noise, excitation and the oscillator on every packet.
        # Pass pending tails through the regular mixer even if block < fade.
        state.sources(hz, gpu_pitch.phase_sums if gpu_pitch is not None else None)
        ready = perf_counter()
        timings = dict(prepare=prep - start, features=features, pitch=elapsed, front=pitched - prep,
                       index=0., condition=ready - pitched, decode=0.)
        return self._finish(options, np.zeros(generated * 480, np.float32), start, ready, timings,
                            hz, gpu_pitch, idle=idle)

    def _finish(self, options, decoded, start, inferred, timings, hz, gpu_pitch, *, level=None,
                parallel=False, resident=None, tail=None, packed=None, idle="active"):
        state, win = self.timeline, self._window
        # Only shorten the mixing ramp. Never advance the stream clock or
        # commit part of the next packet before we have heard its attack.
        adaptive = state.local_mix if self.adaptive_fade is None else self.adaptive_fade
        if state.local_mix and options.pitch > 0 and gpu_pitch is None:
            decoded = focus_harmonics(decoded, hz)
        wet = state.join(decoded, options.rms_mix, options.volume_mode, source=level, adaptive=adaptive)
        if not np.isfinite(wet).all():
            raise ValueError("Invalid output")
        if state.local_mix and options.volume_mode == "rms" and 0 < options.rms_mix < 1:
            limit_peaks(wet)
        pcm_out = np.clip(np.rint(wet * 32768.), -32768, 32767).astype(np.int16)
        end = perf_counter()
        timings.update(output=end - inferred, total=end - start)
        self.last = {
            "activity": idle,
            "octaveCorrectionsInWindow": self._corrections,
            "endSample": state.position, "historyFrames": state.pitch.size,
            "decodedFrames": win.decoded, "decoderHistoryMs": (win.decoded - win.hop) * 10,
            "waveformFrames": decoded.size // 480,
            "solaOffset": state.offset, "wsola": state.wsola, "overlapSamples": win.overlap,
            "fadeSamples": state.fade_samples,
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
