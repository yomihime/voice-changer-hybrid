"""Deterministic synthetic checks for the Hybrid timeline and file renderer."""
from io import BytesIO
from pathlib import Path
import tempfile
import threading
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from hybrid.convert import pcm16, render
from hybrid.engine import Engine, Options
from hybrid.stream import BLOCKS, DELAY, HOP, OVERLAP, SEARCH, Timeline, Window, match_level


class IndexWarmupTests(unittest.TestCase):
    def test_index_prewarm_is_optional_bounded_and_does_not_enable_mixing(self):
        rt = SimpleNamespace()
        engine = Engine(None, None, runtime=rt, index=Path("optional.index"))
        engine.process = Mock()
        engine._neighbors = Mock(side_effect=RuntimeError("unavailable"))
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_size=4096)) as stat:
            engine.warmup(9600)
            engine._neighbors.assert_called_once()
            self.assertEqual(engine.process.call_args.args[1].index_rate, 0)
            self.assertIsNone(engine._index)
            stat.return_value.st_size = 65 * 1024 ** 2
            engine.warmup(9600)
            stat.return_value.st_size = 0
            engine.warmup(9600)
            stat.return_value.st_size = 4096
            engine.warmup(9600, Options(index_rate=.5))
            engine._neighbors.assert_called_once()
            # A failed optional load may be retried after a component install.
            engine.warmup(9600)
            self.assertEqual(engine._neighbors.call_count, 2)

    def test_index_prewarm_without_backend_metadata(self):
        engine = Engine(None, None, runtime=SimpleNamespace(), index=Path("optional.index"))
        engine.process = Mock()
        index = Mock()
        index.search.return_value = (np.zeros((1, 1)), np.zeros((1, 1), dtype=int))
        index.reconstruct_batch.return_value = np.ones((1, 768), np.float32)
        engine._indexes.load = Mock(return_value=index)
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_size=64 * 1024 ** 2)):
            engine.warmup(9600)
            engine.warmup(9600)
        engine._indexes.load.assert_called_once_with(engine.index_path)
        index.search.assert_called_once()
        self.assertIs(engine._index, index)
        self.assertIsNone(engine.timeline)
        self.assertEqual(engine.process.call_args.args[1].index_rate, 0)

    def test_failed_optional_query_does_not_leave_a_partial_index(self):
        engine = Engine(None, None, runtime=SimpleNamespace(), index=Path("optional.index"))
        engine.process = Mock()
        index = Mock()
        index.search.side_effect = RuntimeError("broken index")
        engine._indexes.load = Mock(return_value=index)
        with patch.object(Path, "stat", return_value=SimpleNamespace(st_size=1024)):
            engine.warmup(9600)
        self.assertIsNone(engine._index)
        with self.assertRaisesRegex(RuntimeError, "broken index"):
            engine._neighbors(np.zeros((1, 768), np.float32))


class Sessions:
    def info(self):
        return {"stages": {"rvc": {"inputs": {"noise": []}}}}

    def configure(self, frames, decoder_frames, pitch_frames, waveform_frames):
        from hybrid.stream import CONTEXTS
        self.window = next(w for n in BLOCKS for extra in CONTEXTS
                           if (w := Window(n, extra)).graph_frames == frames and w.decoder_graph_frames == decoder_frames
                           and w.pitch_graph_frames == pitch_frames)
        self.bad = None

    def run(self, stage, feed):
        w = self.window
        if stage == self.bad:
            return np.array([np.nan])
        if stage == "vec":
            return np.broadcast_to(np.arange(w.full // 2)[None, :, None], (1, w.full // 2, 768))
        if stage == "f0":
            self.threshold = feed["threshold"].item()
            hz = np.full(w.pitch_window + 1, 220.)
            hz[-1] = 999
            return hz
        self.feed = {k: v.copy() for k, v in feed.items()}
        return feed["excitation"].reshape(-1) * .02

    def close(self):
        pass


class PitchDetail(unittest.TestCase):
    def test_low_speech_at_plus_sixteen_bypasses_high_note_processing(self):
        from hybrid.stream import focus_harmonics, refine_high_pitch
        win = Window(160 * 48)
        state = Timeline(win, 0, win.waveform, responsive_rms=True)
        self.assertTrue(state.local_mix)
        # An ordinary low voice stays below the harmonic filter's onset
        # after a large shift. The pitch history must stay in the input key.
        raw = np.resize(np.repeat([90., 110., 118., 0.], 12), win.pitch_window + 1).astype(np.float32)
        wave = np.sin(np.cumsum(np.repeat(raw[:-1], 160)) * (2 * np.pi / 16000))
        wet = np.sin(np.arange(win.waveform * HOP) * (2 * np.pi * 275 / 48000)).astype(np.float32)
        for shift in (16, 0, 16):
            state.push(np.full(win.block, 1024, np.int16))
            refined = refine_high_pitch(raw, wave)
            np.testing.assert_array_equal(refined, raw)
            hz = state.update_pitch(refined, shift)
            np.testing.assert_array_equal(state.pitch[-len(raw):], raw)
            self.assertAlmostEqual(float(hz.max()), 118 * 2 ** (shift / 12), places=3)
            self.assertIs(focus_harmonics(wet, hz), wet)

    def test_refine_tone_without_voicing_gaps_or_attacks(self):
        from hybrid.stream import refine_high_pitch
        f0 = np.full(64, 452., dtype=np.float32)
        f0[10:13] = 0
        f0[24] = 220
        wave = np.sin(np.arange(63 * 160) * (2 * np.pi * 440 / 16000)).astype(np.float32)
        result = refine_high_pitch(f0[None], wave)
        self.assertEqual(result.shape, (1, 64))
        self.assertEqual(result.dtype, f0.dtype)
        self.assertLess(np.max(abs(result[0, 30:50] - 440)), 5)
        untouched = [0, 1, 2, 9, 10, 11, 12, 13, 23, 24, 25, 62, 63]
        np.testing.assert_array_equal(result[0, untouched], f0[untouched])
        np.testing.assert_array_equal(refine_high_pitch(f0, wave * 0), f0)
        with self.assertRaises(ValueError):
            refine_high_pitch(f0, wave[:-160])

    def test_transposed_vowel_keeps_phase_and_rejects_half_frequency(self):
        from hybrid.stream import focus_harmonics
        t = np.arange(30 * HOP) * (2 * np.pi * 500 / 48000)
        wet = (.1 * np.sin(t) + .15 * np.sin(2 * t)).astype(np.float32)
        untouched = wet.copy()
        f0 = np.full(30, 1000., dtype=np.float32)
        f0[:5] = 0.
        f0[-5:] = 0.
        out = focus_harmonics(wet, f0)
        np.testing.assert_array_equal(wet, untouched)
        np.testing.assert_array_equal(out[:5*HOP], wet[:5*HOP])
        np.testing.assert_array_equal(out[-5*HOP:], wet[-5*HOP:])
        mid = slice(10*HOP, 20*HOP)
        self.assertLess(abs(np.dot(out[mid], np.sin(t[mid]))), 1.)
        self.assertGreater(np.dot(out[mid], np.sin(2*t[mid])), 300.)
        self.assertLess(abs(np.dot(out[mid], np.cos(2*t[mid]))), 1.)
        for hz in (None, f0 * 0, f0 * .5, np.tile([800., 1200.], 15)):
            self.assertIs(focus_harmonics(wet, hz), wet)

    def test_peak_limiter_preserves_quiet_samples_and_is_symmetric(self):
        from hybrid.stream import limit_peaks
        samples = np.array([-2., -1., -.93, -.01, 0., .01, .93, 1., 2.], np.float32)
        original = samples.copy()
        limit_peaks(samples)
        np.testing.assert_array_equal(samples[2:-2], original[2:-2])
        np.testing.assert_array_equal(samples, -samples[::-1])
        self.assertLess(abs(samples).max(), 1.)
        self.assertTrue(np.all(np.diff(samples) > 0))

    def test_lighter_tiers_reuse_the_ten_ms_grid(self):
        win = Window(9600)
        lane = Timeline(win, 1, focused_rms=True)
        self.assertFalse(lane.local_mix)
        self.assertTrue(lane.responsive_rms)
        self.assertEqual(lane.level_step, HOP)
        self.assertEqual(len(lane.prepare_level(win.waveform)), win.waveform)
        short = Timeline(Window(40 * 48), 1, focused_rms=True)
        self.assertFalse(short.responsive_rms)
        self.assertFalse(Timeline(win, 1).responsive_rms)


class SingleStream(unittest.TestCase):
    def setUp(self):
        self.sessions = Sessions()
        self.engine = Engine(None, None, runtime=self.sessions)
        self.addCleanup(self.engine.close)

    def test_responsive_envelope_matches_precomputed_front(self):
        win = Window(9600)
        rng = np.random.default_rng(11)
        wet = rng.normal(0, .07, win.waveform * HOP).astype(np.float32)
        state = Timeline(win, 0, win.waveform, responsive_rms=True)
        state.push(rng.integers(-4096, 4096, win.block, dtype=np.int16))
        dry = state.reference(wet.size)
        src = state.prepare_level(win.waveform)
        self.assertEqual(src.size, win.waveform * 4)
        actual = match_level(wet, dry, .5, responsive=True)
        self.assertFalse(np.array_equal(actual, match_level(wet, dry, .5)))
        np.testing.assert_array_equal(match_level(wet, dry, .5, source=src, responsive=True), actual)
        np.testing.assert_array_equal(match_level(wet, dry, 1., responsive=True), wet)
        np.testing.assert_array_equal(match_level(wet * 0, dry, .5, responsive=True), 0)
        np.testing.assert_array_equal(match_level(wet, dry * 0, .5, responsive=True), 0)
        self.sessions.responsive_rms = True
        self.engine.process(np.zeros(win.block, np.int16))
        self.assertTrue(self.engine.timeline.responsive_rms)

    def test_local_mix_keeps_the_reference_clock_and_short_overlap_history(self):
        from hybrid.stream import ENVELOPE_LAG, SEARCH
        rng = np.random.default_rng(13)
        for ms in (40, 80, 120, 160, 200):
            for responsive in (False, True):
                win = Window(ms * 48)
                lane = Timeline(win, 0, win.waveform, responsive_rms=responsive)
                lane.push(rng.integers(-2048, 2048, win.block, dtype=np.int16))
                n = win.waveform * HOP
                ref = lane.reference(n)
                lag = DELAY + ENVELOPE_LAG
                np.testing.assert_array_equal(ref, lane.raw[-lag-n:-lag])
                fine = responsive and win.block >= win.overlap + SEARCH
                self.assertEqual(lane.local_mix, fine)
                self.assertEqual(lane.prepare_level(win.waveform).size, win.waveform * (4 if fine else 1))
                wet = rng.normal(0, .04, n).astype(np.float32)
                twin = Timeline(win, 0, win.waveform, responsive_rms=responsive)
                twin.raw = lane.raw.copy()
                for _ in range(3):
                    actual = lane.join(wet, .5, source=lane.prepare_level(win.waveform), adaptive=fine)
                    np.testing.assert_array_equal(actual, twin.join(wet, .5, adaptive=fine))
                    self.assertEqual(actual.size, win.block)
                    self.assertEqual(lane.tail.size, win.overlap)

    def test_local_mix_uses_period_fade_only_on_stable_output(self):
        self.sessions.responsive_rms = True
        self.engine.adaptive_fade = None
        run = self.sessions.run

        def synth(stage, feed):
            if stage != "rvc":
                return run(stage, feed)
            return (.2 * np.sin(np.arange(self.sessions.window.decoded * HOP)
                                * (2 * np.pi / 240))).astype(np.float32)

        self.sessions.run = synth
        options = Options(volume_mode="off")
        chunk = np.ones(9600, np.int16)
        for _ in range(5):
            self.engine.process(chunk, options)
        self.assertLess(self.engine.last["fadeSamples"], OVERLAP)
        self.assertEqual(self.engine.last["endSample"], 5 * chunk.size)
        self.engine.timeline.tail[:HOP] = 0
        self.engine.process(chunk, options)
        self.assertEqual(self.engine.last["fadeSamples"], OVERLAP)
        self.engine.adaptive_fade = False
        self.engine.process(chunk, options)
        self.assertEqual(self.engine.last["fadeSamples"], OVERLAP)

    def test_fixed_history_sources_and_reset(self):
        for size in BLOCKS:
            signal = np.full(size, 1000, np.int16)
            win = Window(size)
            self.engine.warmup(size)
            self.assertIsNone(self.engine.timeline)
            first = self.engine.process(signal)
            prev = self.sessions.feed
            for _ in range(80):
                block = self.engine.process(signal, Options(pitch=12))
                feed = self.sessions.feed
                self.assertEqual(block.shape, signal.shape)
                self.assertEqual(self.engine.last["historyFrames"], win.full)
                self.assertEqual(self.engine.timeline.pitch[-1], 999.)
                self.assertEqual(feed["feats"].shape, (1, win.decoded, 768))
                np.testing.assert_array_equal(feed["pitchf"][0, :-1], 440.)
                self.assertEqual(feed["pitchf"][0, -1], 440.)
                np.testing.assert_array_equal(prev["noise"][:, :, win.hop:], feed["noise"][:, :, :-win.hop])
                np.testing.assert_array_equal(prev["excitation"][:, size:], feed["excitation"][:, :-size])
                prev = feed
            self.engine.reset()
            np.testing.assert_array_equal(first, self.engine.process(signal))

    def test_index_scope_only_queries_newest_units(self):
        units = np.arange(159 * 768, dtype=np.float32).reshape(159, 768)
        original = units.copy()
        calls = []
        def lookup(tail):
            calls.append(len(tail))
            return tail + 1
        self.engine._neighbors = lookup
        for tier, auto in [(None, 159), ("A", 159), ("E", 42), ("D", 42), ("F", 16), ("G", 16)]:
            self.sessions.index_tier = tier
            for scope, size in (("auto", auto), ("full", 159), ("recent", 42), ("short", 16)):
                actual = self.engine._retrieve(units, Window(9600), scope)
                self.assertEqual(calls[-1], size)
                np.testing.assert_array_equal(actual[:-size], units[:-size])
                np.testing.assert_array_equal(actual[-size:], units[-size:] + 1)
        self.engine._retrieve(units, Window(48000, overlap=4800), "short")
        self.assertEqual(calls[-1], 57)
        self.engine._retrieve(units[:12], Window(1920), "recent")
        self.assertEqual(calls[-1], 12)
        np.testing.assert_array_equal(units, original)
        with self.assertRaises(ValueError):
            Options(index_scope="unsupported")

    def test_phase_and_threshold_across_blocks_and_index(self):
        signal = np.full(9600, 500, np.int16)
        self.engine.process(signal)
        self.assertAlmostEqual(self.sessions.threshold, .03)
        features = self.sessions.feed["feats"][0]
        win = Window(len(signal))
        expanded = np.repeat(np.arange(win.full // 2), 2)
        np.testing.assert_array_equal(features[:, 0], expanded[-win.decoded-1:-1])

        class Index:
            def search(self, x, k):
                return None, x[:, :1].astype(int)

            def reconstruct(self, row):
                return np.full(768, row, np.float32)

        self.engine.index_path = "in-memory"
        self.engine._index = Index()
        pitch_requests = []
        self.sessions.gpu_pitch = lambda *args: pitch_requests.append(args[2])
        self.engine.process(signal, Options(index_rate=1, rmvpe_threshold=.3))
        self.assertEqual(pitch_requests, [0])
        self.assertAlmostEqual(self.sessions.threshold, .3)
        np.testing.assert_array_equal(self.sessions.feed["feats"][0], features)
        units = self.sessions.run("vec", {})[0, -(win.decoded // 2 + 1):].astype(np.float32)
        self.sessions.index_units = lambda audio: units
        requests = []
        def batch(rows):
            requests.append(rows)
            return np.stack([self.engine._index.reconstruct(row) for row in rows])
        self.engine._index.reconstruct_batch = batch
        self.engine.process(signal, Options(index_rate=.5, protect=.33))
        self.assertEqual(pitch_requests, [0])  # Unvoiced protection needs the CPU mask.
        np.testing.assert_array_equal(requests[0], units[:, 0])
        self.assertEqual(self.engine.last["indexDownloadBytes"], units.nbytes)
        np.testing.assert_array_equal(self.sessions.feed["feats"][0], features)
        self.sessions.index_units = lambda audio: self.fail("Unexpected index download")
        self.engine.process(signal)
        self.assertEqual(pitch_requests, [0, 0])
        self.assertIsNone(self.engine.last["indexDownloadBytes"])

    def test_index_blend_matches_expanded_reference(self):
        rng = np.random.default_rng(7)
        for block in BLOCKS:
            n = Window(block).decoded
            units, nearest = rng.standard_normal((2, n // 2 + 1, 768), dtype=np.float32)
            pitch = rng.integers(0, 2, n).astype(np.float32) * 220
            x, y = [a.repeat(2, axis=0)[1:-1] for a in (units, nearest)]
            for protect in (0., .33, .5):
                options = Options(index_rate=.43, protect=protect)
                ratio = np.full((n, 1), options.index_rate, dtype=np.float32)
                if protect < .5:
                    ratio[pitch < 1] *= protect
                expected = x + (y - x) * ratio
                actual = self.engine._expand(units, nearest, pitch, options)
                np.testing.assert_array_equal(actual, expected)

    def test_search_does_not_wait_for_pitch(self):
        self.sessions.parallel_front = True
        searched = threading.Event()
        run = self.sessions.run

        def delayed(name, feed):
            if name == "f0":
                self.assertTrue(searched.wait(5))
            return run(name, feed)

        def neighbors(units):
            searched.set()
            return units

        self.sessions.run = delayed
        self.engine._neighbors = neighbors
        self.engine.process(np.zeros(9600, np.int16), Options(index_rate=.5, protect=.33))
        self.assertTrue(searched.is_set())

    def test_aligned_pitch_for_long_and_short_blocks(self):
        for block in BLOCKS:
            for extra in (7680, 144000, 480000):
                win = Window(block, extra)
                state = Timeline(win, 0)
                for i in range(1, 6):
                    state.push(np.zeros(block, np.int16))
                    end = i * win.hop
                    hz = np.arange(end - win.pitch_window, end + 1, dtype=np.float32).clip(min=0)
                    # Reapply transposition to old history, never cache a shifted note.
                    offset = 12 if i % 2 else 0
                    y = state.update_pitch(hz, offset)
                    expected = np.arange(end - win.decoded - 2, end - 2).clip(min=0)
                    np.testing.assert_array_equal(y, expected * (2 if offset else 1))

    def test_cropped_raw_and_compaction_keep_full_silence_horizon(self):
        from hybrid.stream import FIR, ENVELOPE_LAG

        rng = np.random.default_rng(19)
        for block, extra in ((1920, 480000), (9600, 144000), (48000, 7680)):
            w = Window(block, extra)
            lane = Timeline(w, 0, w.waveform)
            raw = np.zeros(w.full * HOP + len(FIR) - 1, np.float32)
            audio = np.zeros(w.full * 160, np.float32)
            size, lag = w.waveform * HOP, DELAY + ENVELOPE_LAG
            for i in range(37 + len(raw) // block):
                x = np.zeros(block, np.int16)
                if i < 32:
                    x[:] = rng.integers(-32768, 32768, block, np.int16)
                elif i == 33:
                    x[len(raw) % block] = -1
                raw[:-block] = raw[block:]
                raw[-block:] = x.astype(np.float32) / 32768.
                windows = np.lib.stride_tricks.sliding_window_view(raw[-block-len(FIR)+1:], len(FIR))
                audio[:-block//3] = audio[block//3:]
                audio[-block//3:] = windows[::3] @ FIR
                lane.push(x)
                self.assertEqual(lane.silent, not raw.any())
                np.testing.assert_array_equal(lane.reference(size), raw[-size-lag:-lag])
                np.testing.assert_array_equal(lane.audio, audio)

    def test_deferred_pitch_drains_on_front_error_and_keeps_lane_state(self):
        x = np.full(9600, 990, np.int16)
        expected = self.engine.process(x)
        self.engine.reset()
        self.sessions.parallel_front = True
        original = self.sessions.run
        order = []

        def enqueue(feed):
            order.append("launch")
            return lambda: self.sessions.run("f0", feed)

        def run(stage, feed):
            order.append(stage)
            return original(stage, feed)

        self.sessions.enqueue_pitch = enqueue
        self.sessions.run = run
        self.sessions.bad = "vec"
        with self.assertRaises(ValueError):
            self.engine.process(x)
        self.assertEqual(order, ["launch", "vec", "f0"])
        self.assertIsNone(self.engine.timeline)
        self.sessions.bad = None
        order.clear()
        np.testing.assert_array_equal(self.engine.process(x), expected)
        self.assertEqual(order, ["launch", "vec", "f0", "rvc"])
        self.assertIsNone(self.engine._worker)

    def test_parallel_front_joins_before_reset_and_keeps_results(self):
        x = np.full(9600, 990, np.int16)
        expected = self.engine.process(x)
        self.engine.reset()
        self.sessions.parallel_front = True
        original = self.sessions.run
        barrier = threading.Barrier(2, timeout=5)
        done = threading.Event()

        def concurrent(stage, feed):
            if stage in ("vec", "f0"):
                barrier.wait()
            result = original(stage, feed)
            if stage == "f0":
                done.set()
            return result

        self.sessions.run = concurrent
        np.testing.assert_array_equal(self.engine.process(x), expected)
        self.assertTrue(self.engine.last["parallelFront"])
        done.clear()
        self.sessions.bad = "vec"
        with self.assertRaises(ValueError):
            self.engine.process(x)
        self.assertTrue(done.is_set())
        self.assertIsNone(self.engine.timeline)
        self.sessions.bad = "f0"
        with self.assertRaises(ValueError):
            self.engine.process(x)
        self.sessions.bad = None
        np.testing.assert_array_equal(self.engine.process(x), expected)

    def test_resident_features_advance_noise_once_and_recover_on_failure(self):
        x = np.full(9600, 990, np.int16)
        expected = [self.engine.process(x) for _ in range(3)]
        self.engine.reset()
        self.sessions.parallel_front = True

        def resident(audio):
            units = self.sessions.run("vec", {"audio": audio})[0]
            frames = self.sessions.window.decoded
            return units.repeat(2, axis=0)[None, -frames-1:-1]

        self.sessions.gpu_features = resident
        for ref in expected:
            np.testing.assert_array_equal(self.engine.process(x), ref)
            self.assertTrue(self.engine.last["gpuFeatures"])
        self.sessions.bad = "f0"
        with self.assertRaises(ValueError):
            self.engine.process(x)
        self.assertIsNone(self.engine.timeline)
        self.sessions.bad = None
        np.testing.assert_array_equal(self.engine.process(x), expected[0])

    def test_volume_modes_do_not_bypass_decoder(self):
        win = Window(9600)
        for mode, gain in (("off", 1.), ("sqrt", .5), ("rms", .25)):
            state = Timeline(win, 0)
            state.raw.fill(.25)
            y = state.join(np.ones(win.decoded * HOP, np.float32), 0., mode)
            np.testing.assert_allclose(y[win.overlap:], gain)

    def test_context_and_fade_do_not_change_packet_or_repeat_attacks(self):
        from hybrid.stream import CONTEXTS, OVERLAPS
        from hybrid.runtime import input_shapes
        for size in BLOCKS:
            for extra in CONTEXTS:
                for fade in OVERLAPS:
                    if fade > size:
                        continue
                    w = Window(size, extra, fade)
                    self.assertEqual(input_shapes('vec', w.graph_frames, {'audio'})['audio'][1], w.full * 160)
                    self.assertEqual(input_shapes('f0', w.pitch_graph_frames, {'waveform', 'threshold'})['waveform'][1],
                                     w.pitch_window * 160)
                    t = Timeline(w, 0)
                    x = np.random.default_rng(8).standard_normal(w.decoded * HOP + size, dtype=np.float32)
                    t.join(x[:-size], 1.)
                    y = t.join(x[size:], 1.)
                    self.assertEqual(t.offset, 0)
                    np.testing.assert_allclose(y, x[-size-fade-SEARCH:-fade-SEARCH], atol=1e-6)
        for kwargs in (dict(overlap=0), dict(extra=1200), dict(extra=480960), dict(overlap=48000)):
            with self.assertRaises(ValueError):
                Options(**kwargs)

    def test_pending_mix_spans_packets_without_restarting_the_fade(self):
        from hybrid.stream import OVERLAPS
        for n in (1920, 3840):
            for fade in (v for v in OVERLAPS if v > n):
                win = Window(n, 7680, fade)
                state = Timeline(win, 0)
                expected = np.zeros(6*n + fade)
                ramp = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
                for i in range(6):
                    level = (i+1) / 10
                    start = i*n
                    # Independent reference: draw the whole fade on one
                    # continuous clock, then read exactly one packet.
                    target = expected[start:start+fade]
                    target += (level - target) * ramp
                    expected[start+fade:start+fade+n] = level
                    y = state.join(np.full(win.decoded*HOP, level, np.float32), 1.)
                    np.testing.assert_allclose(y, expected[start:start+n], atol=2e-7)
                    np.testing.assert_allclose(state.tail, expected[start+n:start+n+fade], atol=2e-7)
                    self.assertFalse(np.shares_memory(y, state.tail))
                pcm = np.ones(n, np.int16)
                opts = Options(extra=7680, overlap=fade)
                first = self.engine.process(pcm, opts)
                self.assertEqual(self.engine.last["overlapSamples"], fade)
                self.engine.reset()
                np.testing.assert_array_equal(first, self.engine.process(pcm, opts))
                self.engine.reset()

    def test_sola_retains_a_near_tied_pitch_period(self):
        win = Window(1920)
        state = Timeline(win, 0)
        signal = np.sin(2*np.pi*np.arange(win.decoded*HOP)/192).astype(np.float32)
        search = signal[-win.block-win.overlap-SEARCH:]
        # 372 is closer to the search center than 180, but jumping an
        # entire period would not improve the waveform match.
        state.offset = 180
        state.tail = search[180:180+win.overlap].copy()
        state.join(signal, 1.)
        self.assertLessEqual(abs(state.offset - 180), 1)

    def test_wsola_repairs_only_the_overlap_and_preserves_the_packet_clock(self):
        from hybrid.stream import OVERLAPS, _similarity

        for overlap in OVERLAPS:
            win = Window(9600, overlap=overlap)
            state = Timeline(win, 0)
            decoded = np.random.default_rng(1).normal(0, .05, win.decoded * HOP).astype(np.float32)
            start = len(decoded) - win.block - overlap - SEARCH // 2
            head = decoded[start:start + overlap]
            tail = head.copy()
            middle = overlap // 2
            if overlap >= 3 * HOP:
                tail[middle-HOP:middle+HOP] = head[middle-HOP+10:middle+HOP+10]
            state.tail = tail
            y = state.join(decoded, 0, "off")
            self.assertEqual(state.wsola, overlap >= 4 * HOP)
            self.assertEqual(len(y), win.block)
            if state.wsola:
                self.assertEqual(state.offset, SEARCH // 2)
                baseline = tail * (1 - state.fade) + head * state.fade
                center = slice(middle - HOP, middle + HOP)
                self.assertGreater(_similarity(y[center], tail[center]),
                                   _similarity(baseline[center], tail[center]))
                self.assertEqual(y[overlap-1], baseline[-1])
            origin = start - SEARCH // 2 + state.offset
            np.testing.assert_array_equal(y[overlap:], decoded[origin+overlap:origin+win.block])
            np.testing.assert_array_equal(state.tail, decoded[origin+win.block:origin+win.block+overlap])
            state.join(np.zeros_like(decoded), 0, "off")
            self.assertFalse(state.wsola)

    def test_wsola_skips_quiet_unrelated_and_already_matched_audio(self):
        from hybrid.stream import _repair_overlap

        search = np.random.default_rng(9).normal(0, .04, OVERLAP + SEARCH).astype(np.float32)
        for offset in (0, SEARCH // 2, SEARCH):
            head = search[offset:offset+OVERLAP]
            for tail in (head, -head, np.roll(head, 91), head * .001):
                self.assertIsNone(_repair_overlap(tail, search, offset))
            tail = head.copy()
            tail[1600:2500] = head[1610:2510] if offset == 0 else head[1590:2490]
            result = _repair_overlap(tail, search, offset)
            self.assertIsNotNone(result)
            self.assertEqual(result.shape, tail.shape)

    def test_default_context_covers_three_seconds_before_overlap(self):
        self.assertEqual((Options().extra, Options().overlap), (144000, 4080))
        for block in BLOCKS:
            win = Window(block)
            self.assertGreaterEqual(win.full * HOP, block + 144000 + 4080 + SEARCH)
            self.assertGreaterEqual(win.decoded * HOP, block + 4080 + SEARCH)

    def test_content_and_bounded_pitch_decoder_windows(self):
        from hybrid.stream import CONTEXTS, GRAPH_FRAMES
        for size in BLOCKS:
            for extra in CONTEXTS:
                win = Window(size, extra)
                self.assertIn(win.decoder_graph_frames, GRAPH_FRAMES)
                self.assertEqual(win.decoded, win.hop + min(extra // HOP - 4, 40))
                self.assertIn(win.pitch_graph_frames, GRAPH_FRAMES)
                self.assertEqual(win.pitch_window, min(win.hop + extra // HOP - 5, max(63, win.hop + 11)))
                self.assertGreaterEqual(win.decoded * HOP, size + win.overlap + SEARCH)
        # Same total context, different packet lengths require different decoder graphs.
        for size, extra in [(9600, 48000), (19200, 38400)]:
            self.engine.process(np.zeros(size, np.int16), Options(extra=extra))
            self.assertEqual(self.sessions.feed["feats"].shape[1], size // HOP + 40)
            self.assertEqual(self.sessions.feed["pitchf"].shape[1], size // HOP + 40)

    def test_short_pitch_revises_only_previous_untransposed_history(self):
        for tier in ("D", "E", "F", "G"):
            win = Window(9600, short_pitch_tier=tier)
            state = Timeline(win, 0)
            raw = np.full((1, 32), 200, np.float32)
            state.push(np.zeros(win.block, np.int16))
            state.update_pitch(raw, 12)
            np.testing.assert_array_equal(state.pitch[-32:], 200)
            state.push(np.zeros(win.block, np.int16))
            raw.fill(210)
            raw[0, 3:5] = [0, 420]
            before = raw.copy()
            result = state.update_pitch(raw, -12)
            np.testing.assert_array_equal(raw, before)
            np.testing.assert_allclose(state.pitch[-32:-29], 200 if tier in ("D", "E") else 204)
            np.testing.assert_array_equal(state.pitch[-29:-27], [0, 420])
            np.testing.assert_array_equal(state.pitch[-23:], 210)
            np.testing.assert_array_equal(result[-20:], 105)

    def test_reused_noise_matches_seeded_sequence_across_packet_sizes(self):
        for block in (1920, 9600, 48000):
            win = Window(block)
            state = Timeline(win, 37)
            rng = np.random.default_rng(37)
            noise = rng.standard_normal((1, 192, win.decoded), dtype=np.float32)
            excitation = rng.standard_normal((1, win.decoded * HOP, 1), dtype=np.float32)
            state.advance_noise()
            scratch = state._noise_block
            for _ in range(4):
                noise = np.concatenate((noise[:, :, win.hop:],
                                        rng.standard_normal((1, 192, win.hop), dtype=np.float32)), 2)
                excitation = np.concatenate((excitation[:, block:],
                                             rng.standard_normal((1, block, 1), dtype=np.float32)), 1)
                state.advance_noise()
                self.assertIs(scratch, state._noise_block)
                np.testing.assert_array_equal(state.noise, noise)
                np.testing.assert_array_equal(state.excitation, excitation)

    def test_sola_prefers_center_for_ties_but_follows_unique_match(self):
        win = Window(9600)
        state = Timeline(win, 0)
        decoded = np.ones(win.decoded * HOP, np.float32)
        state.tail = np.ones(win.overlap, np.float32)
        state.join(decoded, 1.)
        self.assertEqual(state.offset, SEARCH // 2)
        decoded[:] = np.random.default_rng(1).standard_normal(len(decoded))
        start = len(decoded) - win.block - win.overlap - SEARCH + 23
        state.tail = decoded[start:start + win.overlap].copy()
        state.join(decoded, 1.)
        self.assertEqual(state.offset, 23)

    def test_short_waveform_preserves_rms_search_and_overlap(self):
        from hybrid.stream import CUDA_HISTORY_MS
        rng = np.random.default_rng(269)
        for block in (1920, 9600, 48000):
            for tier, history in CUDA_HISTORY_MS.items():
                win = Window(block, 480000, 4800, history * 48)
                self.assertEqual(win.waveform, win.hop + 40)
                self.assertEqual(win.waveform == win.decoded, tier == "G")
                full, short = Timeline(win, 1), Timeline(win, 1)
                for mode in ("rms", "off", "sqrt"):
                    x = rng.integers(-20000, 20000, size=block, dtype=np.int16)
                    full.push(x)
                    short.push(x)
                    y = rng.standard_normal(win.decoded * HOP, dtype=np.float32)
                    a = full.join(y, .5, mode)
                    b = short.join(y[-win.waveform * HOP:], .5, mode)
                    np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(full.tail, short.tail)
                    self.assertEqual(full.offset, short.offset)
        self.assertEqual(Window(9600, 7680).waveform, 32)

    def test_fast_waveform_keeps_pitch_phase_and_full_fade(self):
        from hybrid.stream import CONTEXTS
        rng = np.random.default_rng(327)
        for block in BLOCKS:
            for extra in CONTEXTS:
                win = Window(block, extra, 4800, fast_waveform=True)
                full = Window(block, extra, 4800)
                self.assertEqual(win.waveform, min(win.decoded, win.hop + 20))
                self.assertEqual((win.pitch_window, win.phase_anchor, win.decoded),
                                 (full.pitch_window, full.phase_anchor, full.decoded))
                self.assertGreaterEqual(win.waveform * HOP, block + win.overlap + SEARCH)
            a, b = Timeline(full, 1), Timeline(win, 1)
            for _ in range(2):
                x = rng.integers(-16000, 16000, size=block, dtype=np.int16)
                a.push(x)
                b.push(x)
                y = rng.standard_normal(win.decoded * HOP, dtype=np.float32)
                np.testing.assert_array_equal(a.join(y, .5), b.join(y[-win.waveform * HOP:], .5))
                np.testing.assert_array_equal(a.tail, b.tail)

    def test_rms_reference_tracks_feature_grid_without_adding_output_delay(self):
        win = Window(9600)
        state = Timeline(win, 0)
        decoded = np.ones(win.decoded * HOP, np.float32)
        dry = np.linspace(.1, .9, len(decoded), dtype=np.float32)
        lag = DELAY + 2 * HOP
        state.raw[-len(decoded)-lag:-lag] = dry
        result = state.join(decoded, .5)
        expected = match_level(decoded, dry, .5)
        end = len(decoded) - win.overlap - SEARCH
        np.testing.assert_allclose(result[win.overlap:], expected[end-win.block+win.overlap:end])

    def test_lower_rate_decoders_align_to_48khz(self):
        from hybrid.stream import decoder_pcm
        for hop in (320, 400):
            source = np.sin(2*np.pi*440*np.arange(24*hop)/(hop*100)).astype(np.float32)
            expected = np.sin(2*np.pi*440*np.arange(24*480)/48000)
            output = decoder_pcm(source, 24)
            self.assertEqual(len(output), len(expected))
            np.testing.assert_allclose(output[48:-48], expected[48:-48], atol=1e-4)
            with self.assertRaises(ValueError):
                decoder_pcm(source[:-1], 24)

    def test_no_f0_decoder_skips_pitch_and_keeps_packet_length(self):
        sessions = self.sessions
        sessions.info = lambda: {"stages": {"rvc": {"inputs": {"feats": [], "p_len": [], "sid": []}}}}
        original = sessions.run
        def run(stage, feed):
            self.assertNotEqual(stage, "f0")
            if stage == "rvc":
                self.assertEqual(set(feed), {"feats", "p_len", "sid"})
                return np.zeros(feed["feats"].shape[1] * 400, np.float32)
            return original(stage, feed)
        sessions.run = run
        result = self.engine.process(np.full(5760, 80, np.int16))
        self.assertEqual(len(result), 5760)
        self.assertEqual(self.engine.last["voicedFrames"], 0)

    def test_phase_advances_only_by_hop(self):
        win = Window(5760)
        timeline = Timeline(win, 1)
        pitch = np.full(win.decoded, 213.)
        self.assertEqual(timeline.sources(pitch)["phase"].item(), 0)
        self.assertAlmostEqual(timeline.sources(pitch)["phase"].item(), 2 * np.pi * .56, places=5)

    def test_revised_pitch_preserves_phase_at_overlap(self):
        from hybrid.stream import CONTEXTS, OVERLAPS
        for block in BLOCKS:
            for overlap in OVERLAPS:
                for extra in (min(CONTEXTS), max(CONTEXTS)):
                    win = Window(block, extra, overlap)
                    a = win.phase_anchor
                    self.assertGreaterEqual(a, 0)
                    self.assertLessEqual(a + win.hop, win.decoded)
                    self.assertLessEqual(abs((win.decoded - win.hop - a) * HOP
                                             - (overlap + SEARCH) / 2), HOP / 2)
        win = Window(9600)
        a = win.phase_anchor
        state = Timeline(win, 1)
        previous = np.linspace(122, 241, win.decoded, dtype=np.float32)
        current = np.roll(previous, -win.hop)
        current[:a] += 2.5
        state.sources(previous)
        phase = state.sources(current)["phase"].item()
        expected = previous[:a + win.hop].sum(dtype=np.float64) / 100
        actual = phase / (2 * np.pi) + current[:a].sum(dtype=np.float64) / 100
        self.assertAlmostEqual((expected - actual + .5) % 1, .5, places=6)

    def test_sola_centers_only_sustained_quiet_without_transients(self):
        for ms, peak, expected in ((85, 0, SEARCH // 2), (40, 0, 23), (85, .02, 23)):
            win = Window(9600, overlap=ms * 48)
            state = Timeline(win, 0)
            signal = np.random.default_rng(43).normal(0, .0002, win.decoded * HOP).astype(np.float32)
            search = signal[-win.block - win.overlap - SEARCH:]
            search[80] = peak
            state.tail = search[23:23 + win.overlap].copy()
            state.join(signal, 0, "off")
            self.assertEqual(state.offset, expected)

    def test_quiet_periods_do_not_propagate_a_shift_into_the_next_phrase(self):
        win = Window(9600)
        rng = np.random.default_rng(100)
        quiet = rng.uniform(-.005, .005, win.decoded * HOP).astype(np.float32)
        search = quiet[-win.block - win.overlap - SEARCH:]
        onset = rng.uniform(-.2, .2, len(quiet)).astype(np.float32)
        for shift in (40, SEARCH - 40):
            state = Timeline(win, 0)
            state.tail = search[shift:shift + win.overlap].copy()
            state.join(quiet, 1.)
            self.assertEqual(state.offset, SEARCH // 2)
            start = len(onset) - win.block - win.overlap - SEARCH // 2
            onset[start:start + win.overlap] = state.tail
            state.join(onset, 1.)
            self.assertEqual(state.offset, SEARCH // 2)

    def test_failure_cannot_leak_history(self):
        signal = np.full(9600, 5000, np.int16)
        first = self.engine.process(signal)
        for bad in ("vec", "f0", "rvc"):
            self.sessions.bad = bad
            with self.assertRaises(ValueError):
                self.engine.process(signal)
            self.assertIsNone(self.engine.timeline)
            self.sessions.bad = None
            np.testing.assert_array_equal(first, self.engine.process(signal))
        self.engine.reset()
        np.testing.assert_array_equal(self.engine.process(signal * 0), 0)
        with self.assertRaises(ValueError):
            self.engine.process(signal, Options(index_rate=.1))
        self.engine.close()
        with self.assertRaises(RuntimeError):
            self.engine.process(signal)

    def test_invalid(self):
        for kwargs in (dict(speaker=.1), dict(pitch=49), dict(rms_mix=np.nan), dict(rmvpe_threshold=np.nan),
                       dict(rmvpe_threshold=1.1), dict(volume_mode="invalid"), dict(protect=1)):
            with self.assertRaises(ValueError):
                Options(**kwargs)
        for pcm in (np.zeros(9600), np.zeros(9601, np.int16), np.zeros((5760, 1), np.int16)):
            with self.assertRaises(ValueError):
                self.engine.process(pcm)

    def test_sola_uses_identical_rms_samples_including_search_and_tail(self):
        rng = np.random.default_rng(91)
        for size in BLOCKS:
            for extra in (7680, 144000):
                win = Window(size, extra, OVERLAP)
                wet, dry = rng.standard_normal((2, win.decoded * HOP), dtype=np.float32)
                start = wet.size - size - win.overlap - SEARCH
                for mix in (0., .5, 1.):
                    expected = match_level(wet, dry, mix)[start:]
                    result = match_level(wet, dry, mix, start=start)
                    np.testing.assert_array_equal(result, expected)

    def test_fir_and_gain(self):
        for freq in (400., 12000.):
            t = Timeline(Window(9600), 0)
            x = np.sin(2*np.pi*freq*np.arange(9600)/48000)
            t.push(np.rint(16000*x).astype(np.int16))
            samples = t.audio[-3000:]
            if freq == 400:
                self.assertGreater(samples.std(), .3)
            else:
                self.assertLess(samples.std(), .001)
        wet = np.full(10 * HOP, .2, np.float32)
        np.testing.assert_allclose(match_level(wet, wet / 4, .5), wet / 2)
        np.testing.assert_array_equal(match_level(wet, wet * 0, 0), 0)
        np.testing.assert_array_equal(match_level(wet * 0, wet, .5), 0)

    def test_exact_file_length_and_tail(self):
        class Delayed:
            def reset(self):
                self.buf = np.zeros(DELAY + OVERLAP + SEARCH, np.int16)

            def process(self, pcm, options):
                data = np.concatenate((self.buf, pcm))
                self.buf = data[len(pcm):]
                return data[:len(pcm)]

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for size in BLOCKS:
            for n in (1, size - 1, size, size + 1, size * 2 + 3053):
                source = root / "input.wav"
                x = np.arange(n, dtype="<i2") + 1
                with wave.open(str(source), "wb") as f:
                    f.setparams((1, 2, 48000, len(x), "NONE", ""))
                    f.writeframes(x.tobytes())
                dest = BytesIO()
                render(Delayed(), Options(), source, dest, size)
                dest.seek(0)
                with wave.open(dest, "rb") as f:
                    self.assertEqual(f.getnframes(), n)
                    self.assertEqual(f.readframes(n), x.tobytes())
        for width in (2, 3, 4):
            values = [-32768, -12000, 0, 32767]
            data = b"".join((i << (8 * (width - 2))).to_bytes(width, "little", signed=True) for i in values)
            np.testing.assert_array_equal(pcm16(data, width), values)
