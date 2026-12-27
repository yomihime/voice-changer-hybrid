"""Exercise standalone route geometry and shared-resource lifetime without CUDA."""
from contextlib import nullcontext
import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from hybrid import rtx_native as native
from hybrid.stream import Window


class Device:
    def __init__(self, ordinal):
        self.closed = False
        self.log = []

    def current(self):
        assert not self.closed
        return nullcontext()

    def close(self):
        assert not self.closed
        self.closed = True


class Stage:
    def __init__(self, device, name, path, frames, tail, level):
        if path.name == "broken.onnx":
            raise RuntimeError("compile failure")
        self.device, self.name = device, name
        self.info = dict(level=level, waveformFrames=tail)
        self.saved = None
        self.closed = False
        self.vec = None

    def bind_decoder(self, vec):
        self.vec = vec

    def close(self):
        assert not self.device.closed
        assert not self.closed
        if self.vec:
            assert not self.vec.closed
        self.closed = True
        self.device.log.append(self.name)


@patch.dict(os.environ, {"VC_HYBRID_ACCEL": "graph", "VC_HYBRID_VARIANT": "native"}, clear=True)
@patch.object(native, "_Device", Device)
@patch.object(native, "_Stage", Stage)
class Standalone(TestCase):
    def test_graph_replay_checks_phase_anchor_and_local_mixing(self):
        from hybrid.rtx_graph import Pipeline

        graph = Pipeline.__new__(Pipeline)
        graph.win = Window(9600, overlap=85 * 48)
        graph.refine = True
        self.assertTrue(graph.matches(Window(9600, overlap=80 * 48), True))
        self.assertFalse(graph.matches(Window(9600, overlap=60 * 48), True))
        self.assertFalse(graph.matches(Window(9600, overlap=80 * 48), False))
        self.assertFalse(graph.matches(Window(9600, extra=480000), True))
        self.assertFalse(graph.matches(Window(9600, short_pitch_tier="E"), True))
        graph.win = Window(3840, overlap=60 * 48)
        other = Window(3840, overlap=70 * 48)
        self.assertEqual(graph.win.phase_anchor, other.phase_anchor)
        self.assertFalse(graph.matches(other, True))

    def prepare(self, preset="cuda-all-e"):
        route = native.Native(Path("a.onnx"), Path("weights"), preset, 0)
        self.addCleanup(route.close)
        win = Window(9600, 144000, 4080, route.history, fast_waveform=route.fast_waveform,
                     short_pitch_tier=route.short_pitch_tier)
        route.configure(win.graph_frames, win.decoder_graph_frames, win.pitch_graph_frames, win.waveform)
        return route

    def test_parallel_progress_counts_only_finished_graphs(self):
        events = []
        with patch.object(native.preparation, "send", lambda *args: events.append(args)):
            @native.preparation.track
            def build():
                task = native.BuildProgress(["rvc", "vec"])
                task("rvc", "compile")
                task("vec", "transfer")
                task("vec", "done")
                task("rvc", "done")
            build()
        self.assertIn(("compile", "rvc", 1, 3), events)
        self.assertIn(("compile", "rvc", 2, 3), events)
        self.assertEqual(events[-2:], [("warm", "", 3, 3), ("idle", "", 0, 0)])

    def test_presets(self):
        for suffix, pitch, decoder, tail in (("", "a", "a", 60), ("-e", None, None, 60),
                                              ("-d", None, "d", 60), ("-f", "f", "d", 60),
                                              ("-g", "g", "g", 40)):
            route = self.prepare("cuda-all" + suffix)
            info = route.info()["stages"]
            self.assertEqual(info["f0"]["level"], pitch)
            self.assertEqual(info["rvc"]["level"], decoder)
            self.assertEqual(info["rvc"]["waveformFrames"], tail)

    def test_lifetime(self):
        parent = self.prepare()
        device = parent.pool.device
        child = parent.fork()
        other = child.fork("b.onnx")
        self.assertIsNot(parent.route.paths, child.route.paths)
        self.assertEqual(parent.route.paths, child.route.paths)
        self.assertIsNot(child.route.paths, other.route.paths)
        self.assertIs(parent.stages["rvc"], child.stages["rvc"])
        self.assertIsNot(parent.stages["rvc"], other.stages["rvc"])
        for name in ("vec", "f0"):
            self.assertIs(other.stages[name], parent.stages[name])
        parent.close()
        self.assertEqual(device.log, [])
        child.close()
        self.assertEqual(device.log, ["rvc"])
        other.close()
        other.close()
        self.assertEqual(device.log, ["rvc", "rvc", "f0", "vec"])
        self.assertTrue(device.closed)

    def test_cached_only_pin_survives_retirement_without_a_cold_compile(self):
        parent = self.prepare()
        self.assertIsNone(parent.cached_decoder("b.onnx"))
        peer = parent.fork("b.onnx")
        pin = parent.cached_decoder("b.onnx")
        peer.close()
        with pin.pool.lock:
            self.assertEqual(pin.stages["rvc"].users, 1)
        child = parent.fork("b.onnx")
        self.assertIs(pin.stages["rvc"], child.stages["rvc"])
        pin.close()
        child.close()
        self.assertIsNone(parent.cached_decoder("b.onnx"))

    def test_failed_fork_releases_only_new_leases(self):
        route = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "compile failure"):
            route.fork("broken.onnx")
        for stage in route.stages.values():
            self.assertEqual(stage.users, 1)
        self.assertFalse(route.pool.device.closed)

    def test_share_across_presets_keeps_timelines_separate(self):
        from types import SimpleNamespace

        parent = self.prepare()
        opts = dict(model=Path("a.onnx"), pretrain=Path("weights"), share_with=SimpleNamespace(runtime=parent))
        with self.assertRaises(ValueError):
            native.create(**opts, ordinal=1)
        child = native.create(**opts, profile="cuda-all")
        self.addCleanup(child.close)
        child.runtime.configure(parent.route.frames, parent.route.decoder_frames, parent.route.pitch_frames, 60)
        self.assertIs(child.runtime.pool, parent.pool)
        for name in ("vec", "f0", "rvc"):
            self.assertIsNot(child.runtime.stages[name], parent.stages[name])
        parent.close()
        self.assertFalse(child.runtime.pool.device.closed)
        self.assertEqual(child.runtime.stages["rvc"].users, 1)

    def test_close_before_child_warmup(self):
        parent = self.prepare()
        child = native.Native(Path("a.onnx"), Path("weights"), "cuda-all-d", 0)
        child.share_pool = parent.pool
        parent.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            child.configure(100, 100, 100, 60)

    def test_partial_parallel_failure_cleans_up_sibling_stages(self):
        route = native.Native(Path("broken.onnx"), Path("weights"), "cuda-all", 0)
        device = Device(0)
        with patch.object(native, "_Device", return_value=device), self.assertRaisesRegex(RuntimeError, "compile"):
            route.configure(100, 100, 100, 60)
        self.assertEqual(device.log, ["f0", "vec"])
        self.assertTrue(device.closed)

    def test_no_silent_pytorch_fallback(self):
        with self.assertRaises(ValueError):
            native.create("voice.pth", "weights")
        with self.assertRaises(ValueError):
            native.create("voice.onnx", "weights", profile="cpu")
        route = self.prepare()
        with self.assertRaises(ValueError):
            route.fork("voice.pth")
        with self.assertRaises(ValueError):
            route.fork(separate_cuda=True)
