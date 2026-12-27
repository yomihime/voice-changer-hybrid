"""Live route admission, transactional voice handover and graph isolation."""
from contextlib import nullcontext
from io import BytesIO
import os
import json
import threading
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from starlette.datastructures import Headers

from hybrid import live_graph, seamless
from hybrid.engine import Options
from hybrid.stream import Preparation, Timeline, Window
from hybrid.transport import Stream


class Routes(TestCase):
    def setUp(self):
        self.voice = SimpleNamespace(number=2, beatrice=False, metadata={"f0": True}, needs_export=False)
        self.active = Mock(timeline=None, runtime=SimpleNamespace(torch_cuda=True, rtx_model=None))
        self.active.process.side_effect = lambda pcm, _: -pcm
        self.candidate = Mock(timeline=None)
        self.candidate.process.side_effect = lambda pcm, _: 2*pcm
        self.live = seamless.Transition()
        self.addCleanup(self.live.cancel)
        self.rt = Mock(live=self.live, engine=self.active, profile="cuda-all-e", weights="full.full",
                       preference="torch", effective="torch", precision_supported=True, slot=1, error=None,
                       rollback=None, frames=9600, shared=False, parent=None, routes={}, warmed={},
                       weight_options=dict(vec=["full", "v384"], f0=["full", "w256"]),
                       options=Options(pitch=7, speaker=1, index_rate=.35, protect=.1),
                       slots={1: replace_voice(self.voice, 1), 2: self.voice})
        self.rt.policy.profiles = ("cuda-all", "cuda-all-e", "cuda-all-g", "cpu")
        self.rt.policy.compatible.side_effect = lambda *a, **kw: self.rt.effective
        self.rt.policy.permits.return_value = True
        self.rt.catalog.read_slot.side_effect = lambda root, number: self.rt.slots[number]
        self.lane = Stream(self.rt, 12, "lease")
        self.lane.epoch = "epoch"
        self.req = dict(request_id="a"*32, stream_epoch="epoch", profile="cuda-all-g", slot=2, weights="v384.w256")
        self.pcm = np.ones(9600, np.int16)

    def send(self, **kw):
        headers = Headers({"x-vcc-writer": "12", "x-vcc-lease": "lease"})
        return self.lane.live_profile(headers, {**self.req, **kw})

    def prepared(self):
        with patch.object(self.live, "_create", return_value=self.candidate), patch.object(self.live, "_warm"):
            self.assertEqual(self.send().status_code, 200)
            until = time.monotonic() + 3
            while self.live.status["state"] == "preparing":
                self.assertLess(time.monotonic(), until)
                time.sleep(.005)
        self.assertEqual(self.live.status["state"], "ready")

    def test_routes_never_change_provider_or_adapter(self):
        self.assertEqual(seamless.profiles(self.rt), ["cuda-all", "cuda-all-e", "cuda-all-g"])
        self.assertEqual(seamless.capabilities(self.rt)["liveSlots"], [1, 2])
        for runtime, profile, base in (("ov", "cpu", "mix-c-c-c"), ("ov", "mix-v0h-c-v0h-qd", "mix-v0h-c-v0h"),
                                       ("ort", "ort", "mix-o-o-o"), ("mixed", "cpu-compact", "mix-o-o-c")):
            self.rt.effective, self.rt.profile = runtime, profile
            self.assertEqual(set(seamless.profiles(self.rt)), {profile, *(base + "-q" + c for c in "aedfg")})
        self.rt.profile, self.rt.effective = "mix-g1e-g1a-g1a-qe", "torch"
        self.assertEqual(len(seamless.profiles(self.rt)), 5)
        self.assertTrue(all("g0" not in p and p.count("g1") == 3 for p in seamless.profiles(self.rt)))
        for profile in ("mix-n-c-c-qa", "mix-r-r-r-qa", "mix-g1a-g2a-c-qa"):
            self.rt.profile, self.rt.effective = profile, "mixed"
            self.assertEqual(seamless.profiles(self.rt), [])
        self.rt.profile, self.rt.effective = "cpu", "ov"
        self.rt.beatrice = True
        self.assertEqual(seamless.profiles(self.rt), [])
        self.rt.beatrice = False
        self.rt.engine.runtime._reason = "GPU fallback"
        self.assertEqual(seamless.profiles(self.rt), [])
        self.rt.engine.runtime._reason = None
        self.rt.policy.enabled = False
        self.rt.profile, self.rt.effective = "cpu", "ov"
        self.assertEqual(seamless.profiles(self.rt), [])

    def test_dual_runtime_cannot_switch_to_pytorch_only_voice_during_rtx(self):
        self.rt.preference = "auto"
        self.rt.slots[1].metadata = {"f0": True, "samplingRate": 48000}
        self.voice.metadata = {"f0": True, "samplingRate": 32000}
        self.active.runtime.rtx_model = "decoder"
        self.assertEqual(seamless.capabilities(self.rt)["liveSlots"], [1])
        self.assertEqual(self.send().status_code, 409)
        self.active.runtime.rtx_model = None
        self.assertEqual(seamless.capabilities(self.rt)["liveSlots"], [1, 2])
        self.rt.slots[1].metadata["f0"] = False
        self.assertEqual(seamless.profiles(self.rt), [])

    def test_malformed_unavailable_and_cross_family_rejected_before_warmup(self):
        for slot in (2., "2", True, -1, 3, None):
            self.assertEqual(self.send(slot=slot).status_code, 409)
        for weights in ("v384.core32", "../full.full", "other.w256", {}, None):
            self.assertEqual(self.send(weights=weights).status_code, 409)
        self.rt.policy.compatible.side_effect = ValueError("unsupported")
        self.assertEqual(self.send().status_code, 409)
        self.rt.policy.compatible.side_effect = None
        self.rt.policy.compatible.return_value = "torch"
        self.voice.beatrice = True
        self.assertEqual(self.send().status_code, 409)
        self.voice.beatrice = False
        self.voice.needs_export = True
        self.active.runtime.rtx_model = "existing.onnx"
        self.assertEqual(self.send().status_code, 409)
        self.assertIsNone(self.live.thread)
        self.assertIs(self.rt.engine, self.active)

    def test_model_and_weights_commit_on_audio_only(self):
        self.prepared()
        self.assertEqual((self.rt.slot, self.rt.weights), (1, "full.full"))
        for kw in (dict(slot=1), dict(weights="full.full"), dict(profile="cuda-all-e")):
            self.assertEqual(self.send(**kw).status_code, 409)
        output = self.live.process(self.rt, self.pcm)
        np.testing.assert_array_equal(output, 2*self.pcm)
        self.assertIs(self.rt.engine, self.candidate)
        self.assertEqual((self.rt.slot, self.rt.weights, self.rt.profile), (2, "v384.w256", "cuda-all-g"))
        self.assertEqual(self.rt.options, Options(pitch=7))
        self.rt._remember.assert_not_called()
        for job in self.live.retiring:
            job.join(2)
        self.rt.catalog.remember_slot.assert_called_once_with(self.rt.root.parent, 2)
        self.assertEqual(json.loads(self.send().body)["state"], "ok")

    def test_first_packet_failure_preserves_voice_weights_history_and_options(self):
        self.prepared()
        original = self.rt.options
        self.candidate.process.side_effect = ValueError("decoder")
        output = self.live.process(self.rt, self.pcm)
        np.testing.assert_array_equal(output, -self.pcm)
        self.assertIs(self.rt.engine, self.active)
        self.assertIs(self.rt.options, original)
        self.assertEqual((self.rt.slot, self.rt.weights, self.rt.profile), (1, "full.full", "cuda-all-e"))
        self.assertEqual(json.loads(self.send().body)["state"], "failed")

        self.rt.catalog.remember_slot.assert_not_called()

    def test_shared_voice_does_not_overwrite_exclusive_default(self):
        self.rt.shared = True
        self.prepared()
        np.testing.assert_array_equal(self.live.process(self.rt, self.pcm), 2*self.pcm)
        self.live.cancel()
        self.rt.catalog.remember_slot.assert_not_called()

    def test_warmup_position_must_not_count_as_input_history(self):
        win = Window(9600)
        self.active.timeline = Timeline(win, 1)
        self.active.timeline.position = win.block
        self.candidate._window, self.candidate.seed = win, 1
        request = Mock()
        self.candidate.runtime = SimpleNamespace(waveform_frames=None, responsive_rms=False, focused_rms=False,
                _sessions={"vec": SimpleNamespace(request=request)}, _stages={"vec": {"historyRing": True}})
        seamless.inherit(self.active, self.candidate)
        request.invalidate_history.assert_called_once_with()

    def test_ort_pitch_download_preserves_previous_lane(self):
        win = Window(9600)
        src = self.active.timeline = Timeline(win, 1)
        device = src.device_pitch = Mock()
        device.sync_history.side_effect = lambda target, upload: target.fill(240)
        self.candidate._window, self.candidate.seed = win, 1
        self.candidate.runtime = SimpleNamespace(waveform_frames=None, responsive_rms=False, focused_rms=False)
        seamless.inherit(self.active, self.candidate)
        self.assertIs(src.device_pitch, device)
        self.assertFalse(src.pitch.any())
        self.assertTrue((self.candidate.timeline.pitch == 240).all())


def replace_voice(voice, number):
    return SimpleNamespace(**{**vars(voice), "number": number})


class Isolation(TestCase):
    def test_tensor_pipe_round_trip_without_python_objects(self):
        channel = BytesIO()
        feed = {"audio": np.arange(240, dtype=np.float32).reshape(1, -1)[:, ::3],
                "sid": np.zeros((1,), dtype=np.int64)}
        live_graph._send(channel, {"stage": 1}, feed)
        channel.seek(0)
        header, actual = live_graph._receive(channel)
        self.assertEqual(header, {"stage": 1})
        for key, value in feed.items():
            self.assertEqual(actual[key].dtype, value.dtype)
            np.testing.assert_array_equal(actual[key], value)
        with self.assertRaises(EOFError):
            live_graph._receive(channel)
        with self.assertRaises(ValueError):
            live_graph._read(channel, 64 << 20)

    def test_fronts_share_a_pipe_without_serializing_or_mixing_replies(self):
        # Each payload is larger than a Windows pipe buffer. Pitch must be
        # dispatched while ContentVec is still waiting for it.
        pipes = (*os.pipe(), *os.pipe())
        source, tx, rx, sink = [os.fdopen(fd, mode, buffering=0)
                                for fd, mode in zip(pipes, ("rb", "wb", "rb", "wb"))]
        started, paired = threading.Event(), threading.Event()
        signal = np.arange(65536, dtype=np.float32)
        results = {}

        def content(feed):
            started.set()
            if not paired.wait(3):
                raise TimeoutError()
            return feed["audio"] + 1

        def pitch(feed):
            if "bad" in feed:
                raise ValueError()
            paired.set()
            return feed["audio"] - 1

        runtime = SimpleNamespace(_sessions=dict(vec=content, f0=pitch), _stages=dict(vec={}, f0={}),
                                  parallel_front=True)
        proc = Mock(stdin=tx, stdout=rx)
        proc.poll.return_value = 0

        def serve():
            with source, sink:
                try:
                    live_graph._serve(source, sink)
                except EOFError:
                    pass

        def vec():
            results["vec"] = client.run("vec", 0, {"audio": signal})[1]

        with patch.object(live_graph, "_background", nullcontext), \
                patch.object(live_graph, "_build", return_value=runtime):
            with patch.object(live_graph.subprocess, "Popen", return_value=proc):
                client = live_graph._Process()
            live_graph._send(tx, {})
            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            request = threading.Thread(target=vec, daemon=True)
            request.start()
            try:
                self.assertTrue(started.wait(3))
                answer = client.run("f0", 0, {"audio": signal})[1]
                request.join(3)
                np.testing.assert_array_equal(answer, signal - 1)
                np.testing.assert_array_equal(results["vec"], signal + 1)
                self.assertFalse(client.replies)
                with self.assertRaises(RuntimeError):
                    client.run("f0", 0, {"bad": signal})
                np.testing.assert_array_equal(client.run("f0", 0, {"audio": signal})[1], signal - 1)
            finally:
                paired.set()
                tx.close()
                thread.join(3)
                rx.close()
            self.assertFalse(thread.is_alive())

    def test_dead_helper_is_reaped_even_when_the_pipe_fails_to_flush(self):
        process = Mock()
        process.stdin.close.side_effect = OSError(22, "Invalid argument")
        process.poll.return_value = 1
        with patch.object(live_graph.subprocess, "Popen", return_value=process):
            helper = live_graph._Process()
        del helper
        process.stdout.close.assert_called_once_with()
        process.kill.assert_not_called()
        process.wait.assert_called_once_with()

    def test_graph_destruction_is_paced_even_when_close_replaces_graph_dict(self):
        released = []
        counts = []

        class Graph:
            def __del__(self):
                released.append(True)

        class Engine:
            def __init__(self):
                self.runtime = SimpleNamespace(_graphs={name: Graph() for name in ("vec", "f0", "rvc")})

            def close(self):
                self.runtime._graphs = {}

        live = seamless.Transition()
        live._between_packets = lambda: counts.append(len(released))
        live.retire([Engine()])
        live.cancel()
        self.assertEqual(counts, [0, 1, 2])
        self.assertEqual(len(released), 3)

    def test_only_background_warmup_yields(self):
        from hybrid.runtime import Runtime
        lane = Runtime.__new__(Runtime)
        lane._sessions = {"f0": lambda feed: np.ones(1)}
        lane._check_input = Mock()
        lane._checked_output = lambda name, result: result
        wait = Mock()
        with live_graph.isolated(threading.Event(), Mock(), wait):
            self.assertFalse(lane.parallel_front)
            lane.run("f0", {})
            active = threading.Thread(target=lane.run, args=("f0", {}))
            active.start()
            active.join(3)
            self.assertFalse(active.is_alive())
        lane.run("f0", {})
        wait.assert_called_once_with()

    def test_helper_invalidates_only_the_first_clock_after_warmup(self):
        program = Mock()
        program.child.run.return_value = (False, np.ones(10))
        lane = live_graph._Lane(program, 1)
        state = SimpleNamespace(position=9600, window=Window(9600))
        lane.invalidate_history()
        for reset in (True, False):
            lane.begin(state)
            lane.infer({})
            self.assertEqual(program.child.run.call_args.args[-1], (9600, 9600, state.window.extra, reset))

    def test_build_deadline_does_not_cancel_the_playing_lane(self):
        event = threading.Event()
        limit = seamless._BuildLimit(event)
        self.assertFalse(limit.is_set())
        limit.deadline = time.monotonic() - 1
        self.assertTrue(limit.is_set())
        self.assertFalse(event.is_set())

    def test_helper_rejects_low_vram_on_the_selected_gpu(self):
        runtime = SimpleNamespace(devices={"rvc":"CUDA"}, device_ids={"rvc":1})
        with patch("hybrid.scheduling.Resources") as probe:
            probe.return_value.read.return_value = dict(vram_free_mib=2048, memory_free_mib=4096)
            with self.assertRaises(MemoryError):
                live_graph._check_pressure(runtime)
            probe.return_value.read.assert_called_once_with({1})
            probe.return_value.close.assert_called_once()

    def test_gpu_warmup_waits_for_playback_to_recover_a_burst(self):
        live = seamless.Transition()
        live._warm_pacing = seamless._WarmPacing()
        # A 260 ms block in a 200 ms stream uses about three more
        # 170 ms packets to restore the lead before warming the next stage.
        costs = iter([.260, .170, .170, .170])
        def play(timeout):
            live._warm_pacing.record(next(costs), .2)
            return True
        live._between_packets = Mock(side_effect=play)
        live._warm_pause(.2)
        self.assertEqual(live._between_packets.call_count, 4)
        self.assertEqual(live._warm_pacing.lag, 0.)

    def test_warm_pacing_is_bounded_and_cancellable(self):
        live = seamless.Transition()
        live._between_packets = Mock(return_value=True)
        live._warm_pause(.2)
        self.assertEqual(live._between_packets.call_count, 1)  # CPU
        live._warm_pacing = seamless._WarmPacing()
        live._warm_pacing.record(1., .2)
        live._between_packets.reset_mock()
        live._warm_pause(.2)
        self.assertEqual(live._between_packets.call_count, 9)
        # A stopped sender should not incur another eight timeouts.
        live._between_packets = Mock(return_value=False)
        live._warm_pause(.2)
        live._between_packets.assert_called_once()
        live.cancelled.set()
        with self.assertRaises(InterruptedError):
            live._warm_pause(.2)
        live._between_packets.assert_called_once()

    def test_gpu_lane_priority(self):
        gate = Preparation()
        ready, done = threading.Event(), threading.Event()
        def upload():
            gate.local.live = lambda *_: ready.set()
            with gate.device_step():
                done.set()
        with gate.playback():
            job = threading.Thread(target=upload)
            job.start()
            self.assertTrue(ready.wait(3))
            self.assertFalse(done.is_set())
        job.join(3)
        self.assertTrue(done.is_set())
