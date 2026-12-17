"""Exercise capture contracts without requiring an NVIDIA GPU."""

from concurrent.futures import ThreadPoolExecutor
import os
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
from onnx import helper, numpy_helper

from hybrid.cuda_binding import Bound, HostUnits, _GraphOwners, _stft, condition_pitch
from hybrid.stream import coarse_pitch
from hybrid.scheduling import Resources


class BindingTest(unittest.TestCase):
    def test_index_download_reads_only_the_tail(self):
        import ctypes
        from hybrid.stream import BLOCKS, Window

        def copy(dst, stride, src, pitch, width, height, *, to_host):
            self.assertTrue(to_host)
            self.assertEqual((stride, pitch, width), (3072,) * 3)
            ctypes.memmove(dst, src, width * height)
            return 0

        for block in BLOCKS:
            for extra in (7680, 144000, 480000):
                win = Window(block, extra, min(block, 4080))
                source = np.arange(win.full // 2 * 768, dtype=np.float32).reshape(-1, 768)
                bound = Mock(n=win.graph_frames // 480 + 8, copy=copy)
                bound.name = "vec"
                bound.result.shape.return_value = [1, *source.shape]
                bound.result.data_type.return_value = "tensor(float)"
                bound.result.data_ptr.return_value = source.ctypes.data
                tail = HostUnits(win.decoded).receive(bound)
                np.testing.assert_array_equal(tail, source[-(win.decoded // 2 + 1):])
        bound.copy = Mock(return_value=1)
        with self.assertRaises(RuntimeError):
            HostUnits(win.decoded).receive(bound)
        with self.assertRaises(ValueError):
            HostUnits(win.full * 2).receive(bound)
        bound.copy.assert_called_once()

    def test_fused_pitch_matches_cpu_control_and_statistics(self):
        from onnx.reference import ReferenceEvaluator

        port = helper.make_tensor_value_info
        graph = helper.make_graph([helper.make_node("Identity", ["hz"], ["pitchf"])], "pitch",
                                  [port("hz", onnx.TensorProto.FLOAT, [1, 64])],
                                  [port("pitchf", onnx.TensorProto.FLOAT, [1, 64])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        fused = onnx.load_from_string(condition_pitch(model.SerializeToString(), 64))
        onnx.checker.check_model(fused)
        run = ReferenceEvaluator(fused)
        data = np.linspace(0, 750, 64, dtype=np.float32)[None]
        data[:, 49:53] = 0
        for shift in (-12, 0, 7):
            control = np.zeros((4, 64), np.float32)
            control[0] = 2 ** (shift / 12)
            control[1, 36:56] = 1
            control[2, 41:61] = 1
            control[3, 1:36] = 1
            raw, hz, bins, stats = run.run(None, {"hz": data, "vc_f0_control": control})
            np.testing.assert_array_equal(raw, data)
            np.testing.assert_array_equal(hz, data * control[0])
            np.testing.assert_array_equal(bins, coarse_pitch(hz))
            np.testing.assert_allclose(stats, [[hz[:, 36:56].sum(dtype=np.float64), 16, 0, 750,
                                                hz[:, 1:36].sum(dtype=np.float64)]])

    def test_history_precedes_fresh_pitch_and_uses_current_transposition(self):
        from onnx.reference import ReferenceEvaluator
        from hybrid.stream import Timeline, Window, PITCH_LAG

        w = Window(9600, 480000, history=9960 * 48)
        n, prefix = w.pitch_window + 1, 996
        port = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, n])
        graph = helper.make_graph([helper.make_node("Identity", ["hz"], ["pitchf"])],
                                  "pitch", [port("hz")], [port("pitchf")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        fused = onnx.load_from_string(condition_pitch(model.SerializeToString(), n, prefix))
        onnx.checker.check_model(fused)
        run = ReferenceEvaluator(fused)
        history = np.zeros((1, prefix), np.float32)
        control = np.zeros((4, prefix + n), np.float32)
        timeline = Timeline(w, 0)
        for i in range(56):
            shift = (-12, 0, 7)[i % 3]
            control[0] = 2 ** (shift / 12)
            data = np.arange(i + 120, i + 120 + n, dtype=np.float32)[None]
            timeline.push(np.zeros(w.block, np.int16))
            expected = timeline.update_pitch(data, shift)
            raw, hz = run.run(["vc_f0_raw", "vc_f0_hz"],
                              {"hz": data, "vc_f0_control": control, "vc_f0_history": history})
            np.testing.assert_array_equal(hz[0, -w.decoded-PITCH_LAG:-PITCH_LAG], expected)
            history = raw[:, w.hop:w.hop + prefix]

    def test_capture_and_all_replays_have_one_owner_across_lanes(self):
        session = Mock()
        session.get_inputs.return_value = []
        run = Bound(session, "pitchf", True, "f0", 9600, None)
        run._execute = lambda feed, features: (threading.get_ident(), feed)
        owner, _ = run("warmup")
        self.assertNotEqual(owner, threading.get_ident())
        with ThreadPoolExecutor(5) as lanes:
            self.assertEqual(list(lanes.map(run, range(20))), [(owner, x) for x in range(20)])

    def test_idle_owner_reuse_never_overlaps_live_graphs_or_devices(self):
        owners = _GraphOwners()
        with patch("hybrid.cuda_binding.ThreadPoolExecutor", side_effect=lambda *a, **k: Mock()):
            key = ("vec", 0)
            a, b = owners.take(key), owners.take(key)
            self.assertIsNot(a, b)
            owners.release(key, a)
            owners.release(key, b)
            b.shutdown.assert_called_once_with(wait=False)
            self.assertIsNot(owners.take(("f0", 0)), a)
            self.assertIsNot(owners.take(("vec", 1)), a)
            self.assertIs(owners.take(key), a)
            self.assertFalse(owners.idle)

    def test_does_not_replay_previous_or_wrong_sized_inputs(self):
        session = Mock()
        session.get_inputs.return_value = []
        run = Bound(session, "pitchf", False, "f0", 9600, None)
        dest = Mock()
        dest.shape.return_value = [1]
        dest.data_type.return_value = "tensor(float)"
        run.inputs["threshold"] = dest
        for feed in ({}, {"threshold": np.zeros(1)}, {"threshold": np.zeros(2, np.float32)}):
            with self.assertRaises(ValueError):
                run(feed)
        dest.update_inplace.assert_not_called()
        session.run_with_iobinding.assert_not_called()

    def test_dft_conv_uses_actual_window_and_one_sided_frequency_order(self):
        window = np.hanning(1024).astype(np.float32)
        node = helper.make_node("STFT", ["x", "hop", "w", "length"], ["y"],
                                name="/rmvpe/mel_extractor/STFT")
        values = [numpy_helper.from_array(np.asarray(x), k)
                  for k, x in (("hop", np.int64(160)), ("w", window), ("length", np.int64(1024)))]
        model = helper.make_model(helper.make_graph([node], "test", [], [], values))
        model.graph.node[0].name = "unrelated"
        self.assertFalse(_stft(model))
        model.graph.node[0].name = node.name
        self.assertTrue(_stft(model))
        bank = next(numpy_helper.to_array(t) for t in model.graph.initializer if t.name == "vc_dft_bank")
        x = np.random.default_rng(2).standard_normal(1024).astype(np.float32)
        xy = (bank[:, 0] @ x).reshape(-1, 2)
        np.testing.assert_allclose(xy[:, 0] + 1j * xy[:, 1], np.fft.rfft(x * window), atol=3e-5)
        self.assertEqual(model.graph.node[-1].output[0], "y")
        self.assertFalse(_stft(model))

    @unittest.skipUnless(os.name == "nt", "Windows telemetry")
    def test_retry_nvml_after_cpu_start(self):
        sensor = Resources()
        with patch.object(sensor, "_connect") as connect, patch("hybrid.scheduling.time.monotonic") as now:
            now.return_value = 10
            sensor.read(True)
            sensor.read(True)
            self.assertEqual(connect.call_count, 1)
            now.return_value = 13
            sensor.read(True)
            self.assertEqual(connect.call_count, 2)
