"""No audio devices or CUDA required."""
import json
import threading
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from starlette.datastructures import Headers

from hybrid import seamless
from hybrid.engine import Options
from hybrid.stream import Timeline, Window
from hybrid.transport import Stream


class Live(TestCase):
    def setUp(self):
        self.live = seamless.Transition()
        self.addCleanup(self.live.cancel)
        self.old = Mock(timeline=None, _index=None)
        self.old.runtime.pool.preparing = threading.Lock()
        self.new = Mock()
        self.rt = Mock(live=self.live, engine=self.old, profile="cuda-all-e", weights="full.full",
                       routes={}, warmed={}, slots={1: Mock()}, slot=1, frames=9600, shared=False, error=None,
                       rollback=None, effective="rtx", parent=None, _standby=None,
                       _cache_lock=threading.Lock())
        self.rt.options = Options()
        self.rt.policy.profiles = ("cuda-all-e", "cuda-all-d", "cpu")
        self.rt.catalog.read_slot.return_value = self.rt.slots[1]
        self.lane = Stream(self.rt, 7, "lease")
        self.lane.epoch = "epoch"
        self.headers = Headers({"x-vcc-writer": "7", "x-vcc-lease": "lease"})
        self.req = dict(stream_epoch="epoch", request_id="a"*32, profile="cuda-all-d")
        self.pcm = np.ones(9600, np.int16)

    def submit(self, **changes):
        return self.lane.live_profile(self.headers, {**self.req, **changes})

    def wait_ready(self):
        until = time.monotonic() + 3
        while json.loads(self.submit().body).get("state") != "ready":
            self.assertLess(time.monotonic(), until)
            time.sleep(.01)

    @patch.dict("os.environ", VC_HYBRID_RTX_VRAM="auto")
    def test_commit_only_after_first_block_and_duplicate_poll(self):
        with patch("hybrid.rtx_native.create", return_value=self.new) as create:
            self.wait_ready()
            self.assertEqual(self.submit(request_id="b"*32).status_code, 409)
            self.assertIs(self.rt.engine, self.old)
            self.new.process.return_value = -self.pcm
            self.assertTrue(np.array_equal(self.live.process(self.rt, self.pcm), -self.pcm))
            self.assertEqual(json.loads(self.submit().body)["state"], "ok")
            self.assertIs(self.rt.engine, self.new)
            self.assertEqual(self.rt.profile, "cuda-all-d")
            self.rt._remember.assert_called_once()
            create.assert_called_once()
            self.assertEqual((self.lane.epoch, self.lane.revision), ("epoch", 0))

    @patch.dict("os.environ", VC_HYBRID_RTX_VRAM="off")
    def test_standby_off_releases_immediately_after_commit(self):
        with patch("hybrid.rtx_native.create", return_value=self.new):
            self.wait_ready()
            self.new.process.return_value = -self.pcm
            self.live.process(self.rt, self.pcm)
            self.live.cancel()
            self.old.close.assert_called_once()
            self.rt._remember.assert_not_called()
            self.assertIs(self.rt.engine, self.new)

    def test_first_block_failure_replays_original_input_on_previous_engine(self):
        with patch("hybrid.rtx_native.create", return_value=self.new):
            self.wait_ready()
            self.new.process.side_effect = RuntimeError()
            self.old.process.return_value = self.pcm * 2
            result = self.live.process(self.rt, self.pcm)
            self.assertTrue(np.array_equal(result, self.pcm * 2))
            self.old.process.assert_called_once_with(self.pcm, self.rt.options)
            self.assertEqual(json.loads(self.submit().body)["state"], "failed")
            self.assertIs(self.rt.engine, self.old)
            self.live.cancel()
            self.new.close.assert_called_once()

    def test_cancel_ready_releases_only_candidate(self):
        with patch("hybrid.rtx_native.create", return_value=self.new):
            self.wait_ready()
            self.live.cancel()
            self.assertIsNone(self.live.ready)
            self.new.close.assert_called_once()
            self.old.close.assert_not_called()

    def test_low_vram_keeps_running_and_does_not_launch_build(self):
        self.old.runtime.pool.device.headroom.return_value = False
        with patch("hybrid.rtx_native.create") as create:
            with self.assertLogs(seamless.log, "WARNING"):
                self.submit()
                self.live.thread.join(3)
            self.assertEqual(json.loads(self.submit().body)["error"], "low_vram")
            self.assertIs(self.rt.engine, self.old)
            create.assert_not_called()

    def test_reset_cancels_waiting_build_and_drains_thread(self):
        with patch("hybrid.rtx_native.create", return_value=self.new):
            with self.old.runtime.pool.preparing:
                self.submit()
                worker = self.live.thread
                self.live.cancel()
                self.assertFalse(worker.is_alive())
                self.new.warmup.assert_not_called()
                self.assertIsNone(self.live.ready)

    def test_fences(self):
        for changes in (dict(request_id="bad"), dict(profile="cpu"), dict(stream_epoch="prior")):
            self.assertEqual(self.submit(**changes).status_code, 409)
        self.lane.lease = "next"
        self.assertEqual(self.submit().status_code, 409)
        self.assertIsNone(self.live.thread)

    def test_window_commit_requires_new_length_and_exact_request(self):
        self.req.update(profile=self.rt.profile, window=dict(chunk=45, extra=480000, fade=1440))
        self.old.process.return_value = -self.pcm
        with patch("hybrid.rtx_native.create", return_value=self.new):
            self.wait_ready()
            self.assertEqual(self.submit(window=dict(chunk=45, extra=480000, fade=480)).status_code, 409)
            self.assertEqual(self.submit(window=dict(chunk=45., extra=480000, fade=1440)).status_code, 409)
            self.assertFalse(self.live.claim(1921))
            np.testing.assert_array_equal(self.live.process(self.rt, self.pcm), -self.pcm)
            self.assertIs(self.rt.engine, self.old)
            self.assertFalse(self.live.claim(1920 * 2))
            pcm = self.pcm[:5760]
            self.assertTrue(self.live.claim(pcm.nbytes))
            self.new.process.return_value = -pcm
            np.testing.assert_array_equal(self.live.process(self.rt, pcm), -pcm)
            self.assertEqual((self.rt.chunk, self.rt.options.extra, self.rt.options.overlap), (45, 480000, 1440))
            self.assertEqual(json.loads(self.submit().body)["state"], "ok")
            self.assertFalse(self.live.claim(pcm.nbytes))

    def test_resized_failure_leaves_old_clock_unconsumed(self):
        self.req["window"] = dict(chunk=45, extra=144000, fade=4080)
        with patch("hybrid.rtx_native.create", return_value=self.new):
            self.wait_ready()
            pcm = self.pcm[:5760]
            self.new.process.side_effect = RuntimeError()
            self.assertTrue(self.live.claim(pcm.nbytes))
            self.assertFalse(self.live.process(self.rt, pcm).any())
            self.assertEqual(json.loads(self.submit().body)["state"], "failed")
            self.assertIs(self.rt.engine, self.old)
            self.old.process.assert_not_called()
            self.old.process.return_value = -self.pcm
            np.testing.assert_array_equal(self.live.process(self.rt, self.pcm), -self.pcm)

    def test_invalid_window_and_accelerator_fences(self):
        valid = dict(chunk=45, extra=144000, fade=4080)
        for invalid in ({}, None, [], dict(valid, chunk=True), dict(valid, chunk=45.0),
                        dict(valid, chunk=17), dict(valid, extra=-1), dict(valid, fade=123),
                        dict(valid, slot=5)):
            self.assertEqual(self.submit(window=invalid).status_code, 409)
        self.assertEqual(self.submit(slot=2).status_code, 409)
        self.rt.effective = "torch"
        self.rt.policy.native_rtx = False
        self.rt.engine.runtime.rtx_model = None
        self.assertFalse(seamless.profiles(self.rt))
        self.rt.engine.runtime.rtx_model = "model.onnx"
        self.assertEqual(seamless.profiles(self.rt), ["cuda-all-e", "cuda-all-d"])
        self.assertIsNone(self.live.thread)

    def test_enlarged_history_and_multiblock_fade(self):
        ring = seamless.Context()
        x = np.arange(ring.data.size+3600, dtype=np.float32)
        for samples in np.array_split(x, 40):
            ring.append(samples)
        for before, after in [(480, 4800), (4800, 480)]:
            src = self.old.timeline = Timeline(Window(9600, 144000, before), 1)
            src.push(self.pcm)
            src.tail = np.full(before, .125, dtype=np.float32)
            src.anchor_phase = .125
            src.pitch[:] = 225
            self.new._window = window = Window(1920, 480000, after)
            self.new.seed = 1
            self.new.runtime = SimpleNamespace(waveform_frames=None, responsive_rms=True, focused_rms=False)
            seamless.inherit(self.old, self.new, ring)
            dst = self.new.timeline
            np.testing.assert_array_equal(dst.audio, x[-dst.audio.size:])
            self.assertEqual(dst.position, src.position)
            for _ in range(70):
                n = len(dst.tail)
                result = dst.join(np.full(window.waveform*480, .125, np.float32), 1, mode="off")
                self.assertLessEqual(abs(len(dst.tail)-n), 96)
                self.assertGreater(result.min(), .11)
                self.assertEqual(result.size, 1920)
            self.assertEqual(len(dst.tail), after)

    def test_history_is_private_and_incremental_encoder_reseeds(self):
        win = Window(9600, 480000, 4080)
        src = self.old.timeline = Timeline(win, 1)
        src.push(self.pcm)
        src.advance_noise()
        src.anchor_phase, src.offset, src.tail = .125, 7, np.ones(4080)
        self.new._window, self.new.seed = win, 1
        self.new.runtime = SimpleNamespace(waveform_frames=None, responsive_rms=True,
                                           focused_rms=False, rolling=SimpleNamespace(position=0))
        seamless.inherit(self.old, self.new)
        dst = self.new.timeline
        self.assertIsNone(self.new.runtime.rolling.position)
        self.assertEqual((dst.anchor_phase, dst.offset, dst.position), (.125, 7, 9600))
        for key in ("tail", "audio", "pitch", "noise", "excitation"):
            a, b = getattr(src, key), getattr(dst, key)
            self.assertTrue(np.array_equal(a, b))
            self.assertFalse(np.shares_memory(a, b))
        for state in (src, dst):
            state.push(self.pcm)
            state.advance_noise()
        np.testing.assert_array_equal(src.noise, dst.noise)
        np.testing.assert_array_equal(src.audio, dst.audio)
