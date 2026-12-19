"""Opt-in CUDA Graph coverage with synthetic inputs. No model files required."""
import os
import unittest

import numpy as np


@unittest.skipUnless(os.environ.get("VC_TEST_TORCH_CUDA") == "1", "requires PyTorch CUDA")
class DeviceFeatures(unittest.TestCase):
    def setUp(self):
        import torch
        from hybrid.torch_backend import _capture

        device = torch.device("cuda", 0)
        self.vec = _capture("vec", lambda audio: audio * 2, {"audio": [1, 12, 768]}, device, True)
        self.dec = _capture("rvc", lambda feats: feats + 1, {"feats": [1, 8, 768]}, device, True)
        self.audio = np.arange(12 * 768, dtype=np.float32).reshape(1, 12, 768)

    def test_small_pitch_projection_splits_only_strict_single_frames(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from hybrid.torch_front import _operator

        f = torch.nn.functional
        node = SimpleNamespace(op_type="Conv", input=["x", "w", "b"])
        # Fixed stress input, independent of any preceding graph captures.
        rng = torch.Generator(device="cuda").manual_seed(17)
        w = torch.randn(256, 128, 3, 3, device="cuda", generator=rng) * .01
        b = torch.randn(256, device="cuda", generator=rng) * .01
        run = _operator(node, {"w": w, "b": b})
        for tf32, batch, calls in ((False, 1, 2), (True, 1, 1), (False, 4, 1)):
            x = torch.randn(batch, 128, 4, 8, device="cuda", generator=rng)
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=tf32):
                expected = f.conv2d(x, w, b, padding=1)
                with patch.object(f, "conv2d", wraps=f.conv2d) as conv:
                    value = run(x)
                    self.assertEqual(conv.call_count, calls)
                if calls == 1:
                    torch.testing.assert_close(value, expected)
                    continue
                # A different channel count can select a different cuDNN
                # reduction. Check channel ordering exactly and bound both
                # peak and RMS error against a double-precision convolution.
                parts = [f.conv2d(x, a, c, padding=1) for a, c in zip(w.chunk(2), b.chunk(2))]
                torch.testing.assert_close(value, torch.cat(parts, 1), rtol=0, atol=0)
                ref = f.conv2d(x.double(), w.double(), b.double(), padding=1)
                for result in (value, expected):
                    error = result.double() - ref
                    self.assertLess(error.abs().max().item(), 2e-5)
                    self.assertLess(error.square().mean().sqrt().item(), 1e-6)

    def test_replay_after_another_lane_and_half_hop_crop(self):
        first = self.vec({"audio": self.audio}, feature_frames=8)
        second = self.vec({"audio": -self.audio}, feature_frames=8)
        expected = self.audio.repeat(2, axis=1)[:, -9:-1] * 2
        np.testing.assert_array_equal(self.dec({"feats": second}), 1 - expected)
        np.testing.assert_array_equal(self.dec({"feats": first}), 1 + expected)
        np.testing.assert_array_equal(self.vec({"audio": self.audio}), self.audio * 2)

    def test_concurrent_waveform_snapshots_do_not_alias(self):
        from concurrent.futures import ThreadPoolExecutor

        def run(i):
            item = self.vec({"audio": self.audio + i}, feature_frames=8)
            return self.dec({"feats": item})

        with ThreadPoolExecutor(5) as pool:
            snapshots = list(pool.map(run, range(40)))
        for i, result in enumerate(snapshots):
            expected = (self.audio + i).repeat(2, axis=1)[:, -9:-1] * 2
            np.testing.assert_array_equal(result, expected + 1)

    def test_concurrent_pitch_and_index_snapshots_survive_stream_reuse(self):
        from concurrent.futures import ThreadPoolExecutor
        import torch
        from hybrid.torch_backend import _capture

        pitch = _capture("f0", lambda waveform: waveform + 1, {"waveform": [1, 320]},
                         torch.device("cuda", 0), True)

        def replay(i):
            return (pitch({"waveform": np.full((1, 320), i, np.float32)}),
                    self.vec({"audio": self.audio + i}, index_frames=8))

        with ThreadPoolExecutor(5) as pool:
            snapshots = list(pool.map(replay, range(50)))
        for i, (hz, units) in enumerate(snapshots):
            np.testing.assert_array_equal(hz, np.full((1, 320), i + 1, np.float32))
            np.testing.assert_array_equal(units, (self.audio[0, -5:] + i) * 2)

    def test_deferred_pitch_owns_upload_and_snapshot_until_collection(self):
        import torch
        from hybrid.torch_backend import _capture

        pitch = _capture("f0", lambda waveform, threshold: waveform + threshold,
                         {"waveform": [1, 320], "threshold": [1]}, torch.device("cuda", 0), True)
        x = np.zeros((1, 320), np.float32)
        pending = []
        for i in range(8):
            x.fill(i)
            pending.append(pitch({"waveform": x, "threshold": np.array([i / 2], np.float32)}, defer=True))
        x.fill(-1)
        for i in reversed(range(8)):
            np.testing.assert_array_equal(pending[i](), np.full_like(x, 1.5 * i))

    def test_packed_decoder_keeps_integer_ports_and_strided_tails_per_lane(self):
        from concurrent.futures import ThreadPoolExecutor
        import torch
        from hybrid.torch_backend import _capture

        def decode(feats, sid, pitch, noise, excitation):
            return feats + sid + pitch + noise[:, 0] + excitation[:, -4:, 0]

        decode.excitation_frames = 1
        decode.flow_frames = 4
        dec = _capture("rvc", decode, {"feats": [1, 4], "sid": [1], "pitch": [1, 4],
                                      "noise": [1, 192, 9], "excitation": [1, 960, 1]},
                       torch.device("cuda", 0), True)

        def run(i):
            return dec({"feats": np.full((1, 4), i, np.float32), "sid": np.array([i], np.int64),
                        "pitch": np.arange(4, dtype=np.int64)[None],
                        "noise": np.arange(192 * 9, dtype=np.float32).reshape(1, 192, 9),
                        "excitation": np.full((1, 960, 1), i, np.float32)})

        with ThreadPoolExecutor(5) as pool:
            snapshots = list(pool.map(run, range(40)))
        for i, result in enumerate(snapshots):
            np.testing.assert_array_equal(result, np.array([[5, 7, 9, 11]]) + 3 * i)

    def test_bad_shape_and_nonfinite_leading_context(self):
        with self.assertRaises(ValueError):
            self.vec({"audio": self.audio}, feature_frames=24)
        short = self.vec({"audio": self.audio}, feature_frames=4)
        with self.assertRaises(ValueError):
            self.dec({"feats": short})
        self.audio[0, 0, 0] = np.nan
        invalid = self.vec({"audio": self.audio}, feature_frames=8)
        with self.assertRaises(RuntimeError):
            self.dec({"feats": invalid})
        good = self.vec({"audio": np.zeros_like(self.audio)}, feature_frames=8)
        np.testing.assert_array_equal(self.dec({"feats": good}), 1)

    def test_index_tail_and_protection_transitions(self):
        from hybrid.engine import Engine, Options
        rng = np.random.default_rng(84)
        x = rng.normal(size=self.audio.shape).astype(np.float32)
        units = self.vec({"audio": x}, index_frames=8)
        np.testing.assert_array_equal(units, x[0, -5:] * 2)
        other = self.vec({"audio": -x}, index_frames=8)
        for protect in (0., .33, .5):
            options = Options(index_rate=.43, protect=protect)
            for hz in (None, np.zeros(8), np.arange(8) % 2, np.array([1, 0, 0, 1, 1, 1, 0, 0])):
                packed = self.dec.pack_index(units, other, hz, options)
                expected = Engine._expand(units, other, hz, options)
                y = self.dec({"feats": packed})
                np.testing.assert_array_equal(y, expected[None] + 1)
                if hz is None or protect == .5:
                    self.assertLess(packed.nbytes, expected.nbytes)

    def test_decoder_uploads_aligned_tails_without_mutating_shared_shapes(self):
        import torch
        from hybrid.torch_backend import _capture

        def decoder(noise, excitation):
            return torch.stack((noise[0, 7, 0], noise[0, 7, -1],
                                excitation[0, 0, 0], excitation[0, -1, 0]))

        decoder.flow_frames = 84
        decoder.excitation_frames = 60
        inputs = {"noise": [1, 192, 1016], "excitation": [1, 1016 * 480, 1]}
        replay = _capture("rvc", decoder, inputs, torch.device("cuda", 0), True)
        self.assertEqual(inputs, {"noise": [1, 192, 1016], "excitation": [1, 1016 * 480, 1]})
        for sign in (1, -1):
            feed = {k: sign * np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                    for k, shape in inputs.items()}
            np.testing.assert_array_equal(replay(feed), sign * np.array([
                8 * 1016 - 84, 8 * 1016 - 1, (1016 - 60) * 480, 1016 * 480 - 1]))
