"""Deterministic regression gates for wake-up and adaptive overlap."""
import unittest

import numpy as np

from hybrid.engine import Engine, Options
from hybrid.stream import HOP, Timeline, Window, _period_fade
from hybrid.tests.test_engine import Sessions


class Stateless(Sessions):
    def info(self):
        stages = {k: dict(stateless=True) for k in ("vec", "f0", "rvc")}
        stages["rvc"]["inputs"] = dict.fromkeys(("phase", "noise", "excitation", "pitch"))
        return {"stages": stages}

    def run(self, stage, feed):
        if stage == "f0" and not feed["waveform"].any():
            return np.zeros(self.window.pitch_window + 1, np.float32)
        return super().run(stage, feed)


class Wake(unittest.TestCase):
    def test_zero_skip_preserves_all_samples_and_state(self):
        for n in (1920, 9600, 19200):
            with self.subTest(block=n):
                base, trial = (Engine(None, None, runtime=Stateless()) for _ in range(2))
                base.idle_skip, trial.idle_skip = False, True
                self.addCleanup(base.close)
                self.addCleanup(trial.close)
                rng = np.random.default_rng(19)
                zero = np.zeros(n, np.int16)
                speech = rng.integers(-2400, 2400, size=n, dtype=np.int16)
                breath = rng.integers(-10, 10, size=n, dtype=np.int16)
                for pos in (0, n // 2, n - 1):
                    weak = zero.copy()
                    weak[pos] = 1
                    idle = [zero] * (4 * 48000 // n + 4)
                    modes = []
                    for packet in [speech, zero, breath, *idle, weak, breath, speech, speech, speech]:
                        ref, out = base.process(packet), trial.process(packet)
                        np.testing.assert_array_equal(ref, out)
                        self.assertEqual(base.timeline.anchor_phase, trial.timeline.anchor_phase)
                        self.assertEqual(base.timeline.position, trial.timeline.position)
                        np.testing.assert_array_equal(base.timeline.noise, trial.timeline.noise)
                        np.testing.assert_array_equal(base.timeline.excitation, trial.timeline.excitation)
                        modes.append(trial.last["activity"])
                        if packet.any():
                            self.assertEqual(modes[-1], "active")
                    self.assertIn("sleep", modes)
                    self.assertEqual(modes[1], "active")
                    self.assertEqual(modes[-6], "sleep")

    def test_threshold_change_and_reset_require_a_fresh_pitch_observation(self):
        engine = Engine(None, None, runtime=Stateless())
        self.addCleanup(engine.close)
        engine.idle_skip = True
        for threshold, expected in ((.03, "active"), (.03, "pitch"), (.03, "sleep"),
                                    (.04, "pitch"), (.04, "sleep")):
            engine.process(np.zeros(9600, np.int16), Options(rmvpe_threshold=threshold))
            self.assertEqual(engine.last["activity"], expected)
        engine.reset()
        engine.process(np.zeros(9600, np.int16), Options(rmvpe_threshold=.04))
        self.assertEqual(engine.last["activity"], "active")

    def test_opaque_graph_never_skips(self):
        engine = Engine(None, None, runtime=Sessions())
        self.addCleanup(engine.close)
        for _ in range(3):
            engine.process(np.zeros(9600, np.int16))
            self.assertEqual(engine.last["activity"], "active")

    def test_periodic_fade_is_local_and_rejects_attacks(self):
        for overlap in (40 * 48, 85 * 48):
            w = Window(1920, overlap=overlap)
            lane = Timeline(w, 2)
            tone = np.sin(np.arange(w.decoded * HOP) * (2 * np.pi / 240)).astype("f") * .2
            edge = tone[:overlap].copy()
            fade, width = _period_fade(edge, edge)
            self.assertEqual(width % 240, 0)
            self.assertLess(width, overlap)
            self.assertEqual((fade[0], fade[-1]), (0., 1.))
            edge[:overlap // 3] *= .001
            self.assertIsNone(_period_fade(edge, edge))
            for _ in range(6):
                result = lane.join(tone, 1, adaptive=True)
                self.assertEqual(result.size, w.block)
                self.assertEqual(len(lane.tail), overlap)
            self.assertLess(lane.fade_samples, overlap)
