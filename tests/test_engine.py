"""Deterministic synthetic checks for the Hybrid timeline and file renderer."""
from io import BytesIO
from pathlib import Path
import tempfile
import threading
import unittest
import wave

import numpy as np

from hybrid.convert import pcm16, render
from hybrid.engine import Engine, Options
from hybrid.stream import BLOCKS, DELAY, HOP, OVERLAP, SEARCH, Timeline, Window, match_level


class Sessions:
    def info(self):
        return {"stages": {"rvc": {"inputs": {"noise": []}}}}

    def configure(self, frames, decoder_frames, pitch_frames):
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


class SingleStream(unittest.TestCase):
    def setUp(self):
        self.sessions = Sessions()
        self.engine = Engine(None, None, runtime=self.sessions)
        self.addCleanup(self.engine.close)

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
        self.engine.process(signal, Options(index_rate=1, rmvpe_threshold=.3))
        self.assertAlmostEqual(self.sessions.threshold, .3)
        np.testing.assert_array_equal(self.sessions.feed["feats"][0], features)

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
                self.buf = np.zeros(DELAY + min(size, OVERLAP) + SEARCH, np.int16)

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
