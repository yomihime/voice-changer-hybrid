"""Guard post-SOLA energy without changing the speaker, clock or future tail."""
import unittest
from unittest.mock import patch

import numpy as np

from hybrid.stream import HOP, OVERLAP, OVERLAPS, SEARCH, Timeline, Window, _compensate_join, _join_history


class JoinPower(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47515)
        background = rng.normal(0., .02, 20 * HOP).astype(np.float32)
        self.dry = np.resize(background, _join_history(OVERLAP))
        self.tail, self.head = rng.normal(0., .025, (2, OVERLAP)).astype(np.float32)
        self.fade = Timeline(Window(9600), 1).fade

    def mix(self, tail, head):
        mixed = tail * (1 - self.fade) + head * self.fade
        return mixed, _compensate_join(tail, head, self.fade, mixed, self.dry)

    def test_dissimilar_breath_power_and_endpoints(self):
        mid = slice(OVERLAP // 2 - HOP // 2, OVERLAP // 2 + HOP // 2)
        old, new = self.mix(self.tail, self.head)
        target = .5 * (np.mean(self.tail[mid] ** 2) + np.mean(self.head[mid] ** 2))
        self.assertLess(np.mean(old[mid] ** 2), .65 * target)
        self.assertAlmostEqual(float(np.mean(new[mid] ** 2) / target), 1., delta=.14)
        self.assertEqual(new.dtype, np.float32)
        np.testing.assert_array_equal(old[[0, -1]], new[[0, -1]])
        self.assertTrue(np.all(abs(new) >= abs(old)))
        self.assertLessEqual(abs(np.diff(new)).max(), 1.25 * abs(np.diff(old)).max())

    def test_no_gain_on_correlated_unbalanced_silent_or_clipping_inputs(self):
        loud = self.head.copy()
        loud[OVERLAP // 2 + HOP] = 1.8
        centre = self.head.copy()
        centre[OVERLAP // 2 - HOP:OVERLAP // 2 + HOP] = self.tail[OVERLAP // 2 - HOP:OVERLAP // 2 + HOP]
        for left, right in ((self.tail, self.tail), (self.tail, -self.tail),
                            (self.tail, self.head * .25), (self.tail, self.head * 0),
                            (self.tail * .01, self.head * .01), (self.tail, loud), (self.tail, centre)):
            old, new = self.mix(left, right)
            np.testing.assert_array_equal(new, old)

    def test_soft_attack_over_background_noise_and_cropped_history(self):
        # Earlier floor at -56 dBFS is before the last 200 ms of *input*,
        # but the output still contains the first consonant of the phrase.
        self.dry[:6 * HOP] = 10 ** (-56 / 20)
        old, new = self.mix(self.tail, self.head)
        np.testing.assert_array_equal(new, old)
        self.dry = self.dry[-20 * HOP:]
        old, new = self.mix(self.tail, self.head)
        np.testing.assert_array_equal(new, old)
        w = Window(5760)
        timeline = Timeline(w, 7, waveform_frames=w.hop + 14)
        self.assertGreaterEqual(timeline.raw.size - w.block, _join_history(w.overlap))
        self.assertGreaterEqual(_join_history(OVERLAP), 52 * HOP + OVERLAP + SEARCH)

    def test_steady_noise_floor_before_an_attack_does_not_receive_gain(self):
        data = self.dry.copy()
        for edge in (slice(0, 12 * HOP), slice(12 * HOP, 24 * HOP), slice(-12 * HOP, None)):
            for db in (-53, -46, -38):
                with self.subTest(db=db, edge=edge):
                    self.dry[:] = data
                    rng = np.random.default_rng(77)
                    self.dry[edge] = rng.normal(0, 10 ** (db / 20), 12 * HOP)
                    old, new = self.mix(self.tail, self.head)
                    np.testing.assert_array_equal(new, old)

    def test_quiet_lead_in_is_preserved_at_both_sides_of_an_onset(self):
        for start in range(0, len(self.dry), 2 * HOP):
            with self.subTest(start=start):
                data = self.dry.copy()
                self.dry[start:start + 2 * HOP] *= .02
                old, new = self.mix(self.tail, self.head)
                np.testing.assert_array_equal(new, old)
                self.dry = data

    def test_never_reprocess_a_pending_or_resizing_overlap(self):
        for block, fade, previous in ((1920, OVERLAP, OVERLAP), (3840, OVERLAP, OVERLAP),
                                      (9600, HOP, HOP), (9600, OVERLAP, 2400)):
            with self.subTest(block=block, fade=fade):
                clock = Timeline(Window(block, overlap=fade), 3)
                clock.tail = self.tail[:previous]
                signal = np.resize(self.head, clock.window.decoded * HOP)
                with patch("hybrid.stream._compensate_join", side_effect=AssertionError("second gain")):
                    self.assertEqual(clock.join(signal, 0., "off").size, block)

    def test_all_supported_fade_lengths_keep_the_packet_clock_and_edges(self):
        rng = np.random.default_rng(9372)
        for overlap in OVERLAPS:
            with self.subTest(overlap=overlap):
                window = Window(5760, extra=7680, overlap=overlap)
                clock = Timeline(window, 2)
                clock.tail = rng.normal(0, .03, overlap).astype(np.float32)
                original = clock.tail[0]
                signal = rng.normal(0, .03, window.decoded * HOP).astype(np.float32)
                for _ in range(7):
                    clock.push(rng.integers(-1800, 1800, window.block, dtype=np.int16))
                with patch("hybrid.stream._compensate_join", wraps=_compensate_join) as hook:
                    y = clock.join(signal, 0., "off")
                self.assertEqual(y.size, window.block)
                self.assertEqual(y[0], original)
                self.assertEqual(clock.tail.size, overlap)
                if overlap < 4 * HOP:
                    hook.assert_not_called()
                else:
                    hook.assert_called_once()
                    before = hook.call_args.args[3]
                    self.assertEqual(y[overlap - 1], before[-1])
                    self.assertGreaterEqual(clock.raw.size - window.block, _join_history(overlap))

    def test_output_gain_does_not_modify_sola_search_or_pending_tail(self):
        a = Timeline(Window(9600), 9)
        b = Timeline(a.window, 9)
        for timeline in (a, b):
            timeline.tail = self.tail.copy()
            timeline.raw[:] = .01
        wave = np.zeros(a.window.decoded * HOP, np.float32)
        tail_start = -9600 - OVERLAP - SEARCH
        wave[tail_start:] = np.resize(self.head, -tail_start)
        with patch("hybrid.stream._compensate_join", side_effect=lambda t, h, f, m, d: m):
            baseline = a.join(wave, 0., "off")
        actual = b.join(wave, 0., "off")
        self.assertEqual(a.offset, b.offset)
        self.assertEqual(a.wsola, b.wsola)
        np.testing.assert_array_equal(baseline[OVERLAP:], actual[OVERLAP:])
        np.testing.assert_array_equal(a.tail, b.tail)
