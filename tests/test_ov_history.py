"""CPU history scheduling, ownership and optional real-graph parity."""
import os
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from hybrid import ov_history, runtime, rtx_native
from hybrid.stream import Window


class IntegratedGraphTests(TestCase):
    @skipUnless(find_spec("openvino"), "requires OpenVINO")
    def test_source_convolutions_match_adjacent_pairs(self):
        import openvino as ov
        op = ov.opset13
        rng = np.random.default_rng(271)
        x = op.parameter([1, 1, 400], np.float32)
        results = []
        for i, s in enumerate((40, 4, 2, 1)):
            w = rng.standard_normal((4, 1, 2 * s), np.float32)
            pad = [s // 2]
            results.append(op.convolution(x, op.constant(w), [s], pad, pad, [1],
                                          name=f"/dec/noise_convs.{i}/Conv/WithoutBiases"))
        model = ov.Model(results, [x])
        core = ov.Core()
        samples = rng.standard_normal((1, 1, 400), np.float32)
        config = {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 1}

        def run(graph):
            return list(core.compile_model(graph, "CPU", config)([samples]).values())

        reference = run(model)
        self.assertEqual(runtime.ov_gpu.pack_source(model, ov), 3)
        for expected, actual in zip(reference, run(model), strict=True):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    @skipUnless(find_spec("openvino"), "requires OpenVINO")
    def test_remote_onset_replaces_suffix_without_advancing_extra_frames(self):
        import openvino as ov
        op = ov.opset13
        for units, width, hop in ((165, 48, 10), (175, 32, 20)):
            prefix = units - 64
            history = [op.parameter([1, prefix, 768], np.float16, name=f"history_{i}") for i in range(26)]
            for i, port in enumerate(history):
                port.output(0).get_tensor().set_names({f"history_{i}"})
            fresh = op.parameter([1, 64, 768], np.float32, name="fresh")
            full = op.concat([op.convert(history[0], ov.Type.f32), fresh], 1)
            graph = ov.Model([full] + [op.relu(fresh) for _ in history], history + [fresh])
            graph = ov_history.resident_graph(graph, units, width, hop, ov)
            feed = np.arange(units, dtype=np.float32)[None, :, None]
            old = np.broadcast_to(feed[:, :units-width], (1, units-width, 768)).astype(np.float16)
            old[:, prefix:] = -1
            rows = np.broadcast_to(feed[:, prefix:], (1, 64, 768)).copy()
            request = ov.Core().compile_model(graph, "CPU", {"INFERENCE_NUM_THREADS": 1}).create_infer_request()
            request.infer({**{f"history_{i}": old for i in range(26)}, "fresh": rows})
            for i in (0, 25):
                np.testing.assert_array_equal(request.get_tensor(f"next_{i}").data[0, :, 0],
                                              np.arange(hop, hop + units - width))

    def test_remote_page_ownership_and_failed_update(self):
        context, graph, onset = Mock(), Mock(), Mock()
        context.create_tensor.side_effect = lambda *args: object()
        graph.create_infer_request.side_effect = lambda: Mock()
        onset.create_infer_request.side_effect = lambda: Mock()
        program = ov_history.Program(Mock(), graph, 165, (32,) * 26, context=context, onset=onset)
        with patch.dict("sys.modules", openvino=Mock()):
            a = program.create_infer_request()
            b = program.create_infer_request()
        self.assertFalse(a.rings)
        self.assertIsNot(a.device.banks[0][0], b.device.banks[0][0])
        a.device.normal[0].set_tensor.assert_any_call("next_0", a.device.banks[1][0])
        a.device.onset[1].set_tensor.assert_any_call("history_0", a.device.banks[1][0])
        a.device.normal[0].get_tensor.return_value.data = np.ones((1, 165, 768))
        a.device.run({}, 0)
        self.assertEqual((a.device.current, b.device.current), (1, 0))
        a.device.onset[1].wait.side_effect = RuntimeError("queue stopped")
        a.incremental, a.extend = True, 32
        a.seed.get_tensor.return_value.data = np.zeros((1, 165, 768))
        y, = a.infer({})
        self.assertFalse(y.any())
        self.assertTrue(a.disabled)
        self.assertEqual(a.device.current, 1)
        self.assertFalse(b.disabled)

    def test_guard_on_regular_64_frame_request_never_slices_extra_history(self):
        program = ov_history.Program(Mock(), Mock(), 165, (64,) * 26,
                                     silence=(np.zeros((101, 768), np.float16),) * 26)
        req = program.create_infer_request()
        state = SimpleNamespace(window=Window(9600), audio=np.zeros(52960, np.float32), position=9600)
        req.begin(state)
        self.assertTrue(req.incremental)
        self.assertEqual(req.extend, 0)
        state.position += 3 * 9600
        state.audio[0] = 1 / 32768
        req.begin(state)
        self.assertFalse(req.incremental)

    def test_opt_in_only_same_card_and_respect_cpu_policy(self):
        path = Path("hubert_base.pt")
        with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "_graph_key", return_value=("id",)):
            rt = runtime.Runtime("voice.onnx", ".", "mix-v0h-v0h-v0h-qg")
            rt._waveform = 60
            original = rt._key("vec", path, 147840)
            self.assertIsNone(rt._mobile_plan("vec", path, 147840))
            os.environ["VC_HYBRID_OV_IGPU"] = "1"
            self.assertNotEqual(rt._key("vec", path, 147840), original)
            self.assertEqual(rt._mobile_plan("vec", path, 147840), 32)
            self.assertIsNone(rt._mobile_plan("vec", Path("other.pt"), 147840))
            self.assertIsNone(rt._mobile_plan("vec", path, 144000))
            self.assertEqual(rt._mobile_plan("rvc", rt.paths["rvc"], 24960), "phase")
            self.assertEqual(rt._mobile_plan("f0", Path("rmvpe.pt"), 11520), "deep")
            for tier, width in (("d", 64), ("f", 48)):
                other = runtime.Runtime("voice.onnx", ".", "mix-v0h-v0h-v0h-q" + tier)
                other._waveform = 60
                self.assertEqual(other._mobile_plan("vec", path, 147840), width)
                self.assertEqual(other._mobile_plan("f0", Path("rmvpe.pt"), 11520), "deep")
                self.assertEqual(other._mobile_plan("rvc", other.paths["rvc"], 24960), "packed")
            os.environ["VC_HYBRID_POLICY"] = "112"
            self.assertIsNone(rt._mobile_plan("rvc", rt.paths["rvc"], 24960))
            os.environ["VC_HYBRID_OV_HISTORY"] = "0"
            self.assertEqual(rt._key("vec", path, 147840), original)
            del os.environ["VC_HYBRID_OV_HISTORY"]
            for profile in ("mix-v1h-v1h-v1h-qe", "mix-v0h-v1h-v0h-qg", "mix-v0h-c-v0h-qg",
                            "mix-c-c-c-qg", "mix-v0a-v0a-v0a-qa"):
                other = runtime.Runtime("voice.onnx", ".", profile)
                self.assertIsNone(other._mobile_plan("vec", path, 147840))

    def test_integrated_requires_positive_device_type(self):
        gpu = runtime.ov_gpu
        core = Mock()
        for device in ("DISCRETE", "UNKNOWN", "Type.INTEGRATED"):
            core.get_property.return_value = device
            self.assertEqual(gpu.integrated(core, "GPU.1"), device == "Type.INTEGRATED")
        core.get_property.side_effect = RuntimeError()
        self.assertFalse(gpu.integrated(core, "GPU.0"))

    def test_unsupported_optimization_keeps_gpu(self):
        with patch.dict(os.environ, {"VC_HYBRID_OV_IGPU":"1"}, clear=True), patch.dict(
                "sys.modules", openvino=Mock()), patch.object(runtime, "_graph_key", return_value=("graph",)), patch.object(
                runtime.ov_gpu, "integrated", return_value=True), patch.object(
                runtime.ov_gpu, "mobile_stage", side_effect=ValueError()), patch.object(
                runtime, "_openvino", return_value=(Mock(), {"runtime":"openvino","device":"GPU.0"})) as load:
            rt = runtime.Runtime("voice.onnx", ".", "mix-v0h-v0h-v0h-qg")
            rt._waveform = 60
            rt.decoder_frames = 24960
            rt._load(147840, {"rvc":"GPU.0"})
            self.assertEqual(rt._stages["rvc"]["integratedFallback"], "ValueError")
            self.assertEqual(load.call_args.args[4], "GPU.0")
            self.assertEqual(load.call_args.kwargs["mixed"], "d")

    def test_per_lane_phase_buffer_binding(self):
        osc, dec = Mock(), Mock()
        osc.create_infer_request.side_effect = [Mock(), Mock()]
        dec.create_infer_request.side_effect = [Mock(), Mock()]
        program = runtime.ov_gpu.PhaseProgram(osc, dec)
        left, right = program.create_infer_request(), program.create_infer_request()
        self.assertIsNot(left.source, right.source)
        self.assertIsNot(left.decoder, right.decoder)
        left.source.set_output_tensor.assert_called_once_with(0, left.decoder.get_tensor("sine_fp"))
        left.infer({"pitchf":1, "phase":2, "feats":3})
        self.assertEqual(left.source.infer.call_args.args[0], {"pitchf":1, "phase":2})
        self.assertEqual(left.decoder.infer.call_args.args[0], {"pitchf":1, "feats":3})


class CpuGraphTests(TestCase):
    def test_zero_seed_is_exact_and_only_replaces_discarded_guard_outputs(self):
        seed = Mock()
        seed.create_infer_request.return_value.get_tensor.return_value.data = np.ones((1, 165, 768))
        seed.create_infer_request.return_value.get_output_tensor.return_value.data = np.ones((1, 165, 768))
        zero = np.full((1, 165, 768), .25, np.float32)
        zero.flags.writeable = False
        program = ov_history.Program(seed, Mock(), 165, (32,) * 26, zero_seed=zero)
        req = program.create_infer_request()
        state = SimpleNamespace(window=Window(9600), audio=np.zeros(52960, np.float32), position=0)

        def step():
            state.position += 9600
            req.begin(state)
            return req.infer({"audio": state.audio[None]})[0]

        step().fill(3)
        np.testing.assert_array_equal(step(), zero)
        req.seed.infer.assert_not_called()
        step()
        req.seed.infer.assert_called_once()
        self.assertTrue(req.ready)
        self.assertTrue(req.rings[0].view().all())
        # A fresh breath after silence must re-enter full-window processing.
        state.audio[-1] = 1 / 32768
        self.assertTrue((step() == 1).all())
        state.audio.fill(0)
        state.audio[0] = 1 / 32768
        state.position = 0
        self.assertTrue((step() == 1).all())
        self.assertEqual(req.seed.infer.call_count, 3)
        self.assertTrue((zero == .25).all())

    def test_combined_graph_without_incremental_history(self):
        seed = Mock()
        seed.create_infer_request.return_value.get_tensor.return_value.data = np.ones((1, 165, 768))
        with patch.dict("sys.modules", openvino=Mock()):
            request = ov_history.Program(seed, None, 165, (), combined=True).create_infer_request()
        self.assertEqual(request.guard_extra, 0)
        self.assertEqual(request.rings, [])
        self.assertIsNone(request.update)
        result, = request.infer({"audio": np.zeros((1, 52960), np.float32)})
        self.assertEqual(result.shape, (1, 165, 768))
        request.seed.infer.assert_called_once()

    def test_short_pitch_is_scoped_to_g_and_separately_cached(self):
        cpu = runtime.Runtime.__new__(runtime.Runtime)
        cpu.tier = "g"
        cpu.route = ("CPU",) * 3
        cpu.devices = dict.fromkeys(runtime.OUTPUTS, "CPU")
        cpu.rtx_model = None
        cpu.device_ids = {}
        cpu.ultra = cpu.torch_cuda = False
        pt = Path("rmvpe.pt")
        with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "_graph_key", return_value=("base",)), \
                patch.object(cpu, "_precision", return_value=None):
            def key():
                return cpu._key("f0", pt, 11520)
            self.assertEqual(key(), ("base", "deep-int8"))
            self.assertFalse(cpu._deep_pitch("f0", Path("rmvpe.onnx"), 11520))
            self.assertFalse(cpu._deep_pitch("f0", pt, 14400))
            cpu._waveform = 80
            cpu.decoder_frames = 72 * 480
            self.assertTrue(cpu._deep_pitch("f0", pt, 56 * 480))
            cpu._waveform = 60
            self.assertFalse(cpu._deep_pitch("f0", pt, 56 * 480))
            cpu.tier = "e"
            self.assertEqual(key(), ("base",))
            cpu.tier = "g"
            cpu.devices["vec"] = "GPU.0"
            self.assertEqual(key(), ("base",))
            cpu.devices["vec"] = "CPU"
            os.environ["VC_HYBRID_OV_CPU_PLAN"] = "off"
            self.assertEqual(key(), ("base",))

    def test_failed_pitch_rewrite_reloads_original_graph(self):
        with patch.object(runtime, "_compile_ov", side_effect=[RuntimeError(), ("fp32", {})]) as compile_ov:
            run, info = runtime._openvino(None, "f0", "pitch", 11520, "CPU", deep_int8=True)
            self.assertTrue(compile_ov.call_args_list[0].kwargs["deep_int8"])
            self.assertFalse(compile_ov.call_args_list[1].kwargs)
            self.assertEqual((run, info), ("fp32", {"deepInt8Fallback": "RuntimeError"}))

    def test_standard_decoder_default_and_opt_out(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "_compile_ov", return_value=("ok", {})) as compile_ov:
            for value, expected in ((None, True), ("off", False), ("tiles", False), ("both", True)):
                if value:
                    os.environ["VC_HYBRID_OV_CPU_PLAN"] = value
                runtime._openvino(None, "rvc", "model", 24960, "CPU", waveform_frames=60)
                self.assertEqual(compile_ov.call_args.kwargs.get("polyphase", False), expected)

    @skipUnless(find_spec("openvino") and os.getenv("VC_TEST_RMVPE_PT"), "Requires standard RMVPE and OpenVINO")
    def test_real_pitch_agrees_on_silence_and_uses_int8(self):
        import openvino as ov
        core = ov.Core()
        path = runtime.graph_path("f0", Path(os.environ["VC_TEST_RMVPE_PT"]))
        feed = {"waveform": np.zeros((1, 4960), np.float32), "threshold": np.array([.03], np.float32)}
        plain, _ = runtime._openvino(core, "f0", path, 11520, "CPU")
        expected = plain(feed).copy()
        del plain
        fast, info = runtime._openvino(core, "f0", path, 11520, "CPU", deep_int8=True)
        self.assertEqual(info.get("deepInt8"), 51, info)
        np.testing.assert_array_equal(fast(feed), expected)

    def test_unknown_graph_rejected_before_rewriting(self):
        with self.assertRaises(ValueError):
            runtime._quantize_deep_pitch(SimpleNamespace(get_ordered_ops=lambda: []), None)


class RingTests(TestCase):
    def test_planes_match_linear_history_through_wraparound(self):
        rng = np.random.default_rng(412)
        for length in (37, 101, 133, 387, 451, 483):
            ring = ov_history.Ring(length, channels=4)
            reference = np.zeros((length, 4), np.float16)
            ring.reset(reference)
            for _ in range(125):
                new = rng.normal(size=(10, 4)).astype(np.float16)
                reference = np.concatenate((reference[10:], new))
                ring.append(new)
                self.assertTrue(ring.view().flags.c_contiguous)
                np.testing.assert_array_equal(reference, ring.view()[0])
            ring.reset(reference)
            np.testing.assert_array_equal(ring.view()[0], reference)
            with self.assertRaises(ValueError):
                ring.append(np.zeros((length + 1, 4), np.float16))

    def test_revised_suffix_advances_only_new_frames_across_both_seams(self):
        rng = np.random.default_rng(219)
        for size, hop in ((143, 20), (133, 10), (483, 10)):
            with self.subTest(size=size, hop=hop):
                ring = ov_history.Ring(size, channels=8)
                seed = rng.normal(size=(size, 8)).astype(np.float32)
                ring.reset(seed)
                expected = seed.astype(np.float16)
                for i in range(2 * size):
                    revised = (32, 0, 64, 32, size - hop, 0, 1)[i % 7]
                    rows = rng.normal(size=(hop + revised, 8)).astype(np.float32)
                    prefix = expected[hop:size-revised]
                    expected = np.concatenate((prefix, rows)).astype(np.float16)
                    ring.append(rows, revised=revised)
                    self.assertEqual(ring.head, (i + 1) * hop % size)
                    self.assertTrue(ring.view().flags.c_contiguous)
                    np.testing.assert_array_equal(ring.view()[0], expected)
                    np.testing.assert_array_equal(ring.pages[:size], ring.pages[size:])

    def test_invalid_revision_does_not_mutate_history(self):
        ring = ov_history.Ring(7, channels=2)
        ring.reset(np.arange(14, dtype=np.float32).reshape(7, 2))
        before = ring.pages.copy()
        for n, revised in ((4, -1), (4, 5), (8, 3)):
            with self.assertRaises(ValueError):
                ring.append(np.ones((n, 2)), revised=revised)
            self.assertEqual(ring.head, 0)
            np.testing.assert_array_equal(ring.pages, before)

    def test_bad_history_shapes_do_not_broadcast(self):
        with self.assertRaises(ValueError):
            ov_history.Ring(0)
        ring = ov_history.Ring(133)
        with self.assertRaises(ValueError):
            ring.reset(np.zeros((1, 768)))
        with self.assertRaises(ValueError):
            ring.append(np.zeros((10, 1)))

    def test_tiled_bindings_reuse_contiguous_rows(self):
        weight = np.arange(3072 * 768, dtype=np.int32).reshape(3072, 768)
        key = "layers.0.feed_forward.intermediate_dense.weight"
        projections = {key: weight, "other": weight}
        ov_history._tile_projections(projections)
        self.assertIs(projections.pop("other"), weight)
        self.assertEqual(len(projections), 4)
        for i in range(4):
            block = projections[f"{key}.{i}"]
            self.assertTrue(block.flags.c_contiguous and np.shares_memory(block, weight))
            np.testing.assert_array_equal(block, weight[i*768:(i+1)*768])

    @skipUnless(find_spec("openvino"), "OpenVINO is optional")
    def test_polyphase_matches_upstream_padding_and_rejects_unknown_layouts(self):
        import openvino as ov
        ops = ov.opset13
        rng = np.random.default_rng(4)
        core = ov.Core()
        cfg = {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 2}
        for first, second, length in ((12, 20, 5), (10, 16, 1), (10, 16, 17), (10, 20, 3)):
            with self.subTest(first=first, second=second, length=length):
                x = ops.parameter([1, 4, length], np.float32, name="audio")
                feeds = {"audio": rng.normal(size=x.shape).astype(np.float32)}
                node = x
                outputs = []
                for stride, kernel in ((first, 16 if first == 10 else 24), (10, second), (2, 4), (2, 4)):
                    w = rng.normal(0, 0.2, size=(4, 4, kernel)).astype(np.float32)
                    pad = [(kernel - stride) // 2]
                    node = ops.convolution_backprop_data(node, w, [stride], pads_begin=pad,
                                                         pads_end=pad, dilations=[1])
                    outputs.append(node)
                self.assertFalse(runtime._polyphase_decoder(ov.Model(outputs[:1], [x]), ov))
                graph = ov.Model(outputs, [x])
                if first == 10 and second == 20:
                    self.assertFalse(runtime._polyphase_decoder(graph, ov))
                    self.assertEqual(sum(n.get_type_name() == "ConvolutionBackpropData"
                                         for n in graph.get_ordered_ops()), 4)
                    continue
                reference = core.compile_model(graph, "CPU", cfg)(feeds)
                self.assertTrue(runtime._polyphase_decoder(graph, ov))
                actual = core.compile_model(graph, "CPU", cfg)(feeds)
                for i in range(4):
                    np.testing.assert_allclose(actual[i], reference[i], atol=1e-5, rtol=1e-5)

    def test_wide_block_history_uses_twenty_frames(self):
        req = ov_history.Program(Mock(), Mock(), 175, (32,) * 26).create_infer_request()
        state = SimpleNamespace(window=Window(19200), audio=np.ones(56160, np.float32))
        for i in range(1, 4):
            state.position = i * 19200
            req.begin(state)
        plane = np.broadcast_to(np.arange(175)[None, :, None], (1, 175, 768))
        req.seed.get_output_tensor.return_value.data = plane
        req.seed.get_tensor.return_value.data = plane
        req.infer({})
        for ring in req.rings:
            np.testing.assert_array_equal(ring.view(), plane[:, 20:163])
        state.position += 19200
        req.begin(state)
        self.assertTrue(req.incremental)
        state.window = Window(9600)
        req.begin(state)
        self.assertFalse(req.incremental)

    def test_cold_start_is_private_and_never_replays_a_discontinuous_prefix(self):
        seed = np.ones((143, 768), np.float16)
        seed.flags.writeable = False
        program = ov_history.Program(Mock(), Mock(), 175, (32,) * 26, silence=(seed,) * 26)
        a, b = program.create_infer_request(), program.create_infer_request()
        state = SimpleNamespace(window=Window(19200), audio=np.zeros(56160, np.float32), position=19200)
        state.audio[-1] = .01
        for lane in (a, b):
            lane.begin(state)
            self.assertEqual(lane.extend, 32)
            self.assertTrue(lane.incremental)
        a.rings[0].append(np.zeros((20, 768), np.float16))
        np.testing.assert_array_equal(b.rings[0].view()[0], seed)
        for block, width in ((2, 32), (3, 32), (4, 0)):
            state.position = block * 19200
            a.begin(state)
            self.assertEqual(a.extend, width)
        state.position += 3 * 19200
        state.audio[0] = 1 / 32768
        a.begin(state)
        self.assertFalse(a.incremental)
        self.assertFalse(a.ready)

    def test_manual_budget_respects_available_cpus(self):
        with patch.dict(os.environ, {"VC_HYBRID_CPU_THREADS": "4"}, clear=True), patch.object(
                runtime, "_available_cpus", return_value=8):
            self.assertEqual(runtime._cpu_threads("vec"), 4)
            rt = runtime.Runtime(Path("voice.onnx"), Path("."), "mix-c-c-c-qg")
            rt._stages = {name: dict(device="CPU") for name in ("vec", "f0")}
            self.assertFalse(rt.parallel_front)
            with patch.object(runtime, "_available_cpus", return_value=2):
                self.assertEqual(runtime._cpu_threads("vec"), 2)

    @patch.dict(os.environ, {}, clear=True)
    def test_content_plan_short_window_only(self):
        rt = runtime.Runtime(Path("voice.onnx"), Path("."), "mix-c-c-c-qg")
        pt = Path("hubert_base.pt")
        self.assertTrue(rt._compact_content("vec", pt, 147840))
        self.assertFalse(rt._compact_content("vec", pt, 483840))
        self.assertFalse(rt._compact_content("vec", Path("custom.pt"), 147840))
        with patch.dict(os.environ, VC_HYBRID_OV_CPU_PLAN="floatdecoder"):
            self.assertTrue(rt._compact_content("vec", pt, 147840))
            self.assertTrue(rt._deep_pitch("f0", Path("rmvpe.pt"), 11520))
        with patch.dict(os.environ, VC_HYBRID_OV_CPU_PLAN="floatcontent"):
            self.assertFalse(rt._compact_content("vec", pt, 147840))
            self.assertTrue(rt._deep_pitch("f0", Path("rmvpe.pt"), 11520))
        rt.devices["f0"] = "GPU.0"
        self.assertFalse(rt._compact_content("vec", pt, 147840))

    @skipUnless(find_spec("onnx"), "ONNX graph builder")
    def test_content_failure_keeps_unquantized_history_when_requested(self):
        with patch("hybrid.ov_content.compile_content", side_effect=ValueError("bad range")), \
                patch.object(ov_history, "compile_pair", return_value=("pair", {})) as compile_pair:
            args = (None, Path("hubert_base.pt"), 147840)
            program, info = ov_history.compile_program(*args, 32, 4, compact=True, tiled=False)
            self.assertEqual((program, info["contentFallback"]), ("pair", "ValueError"))
            with self.assertRaises(ValueError):
                ov_history.compile_program(*args, None, 4, compact=True, tiled=False)
            compile_pair.assert_called_once_with(*args, 32, 4)

    def test_lane_isolation_and_reseed(self):
        program = ov_history.Program(Mock(), Mock(), 165, (32,) * 26)
        a, b = program.create_infer_request(), program.create_infer_request()
        self.assertFalse(np.shares_memory(a.rings[0].pages, b.rings[0].pages))
        state = SimpleNamespace(window=Window(9600), audio=np.ones(52960, np.float32))
        for block in [1, 2, 3, 4, 5, 9, 10, 11, 12, 1]:
            state.position = 9600 * block
            a.begin(state)
            self.assertEqual(a.incremental, block in (4, 5, 12))
        self.assertIsNone(b.position)
        state.audio.fill(0)
        state.position = 9600 * 2
        a.begin(state)
        state.audio[-1] = 1 / 32768
        state.position += 9600
        a.begin(state)
        self.assertEqual(a.guard, 2)
        state.window = Window(7680)
        a.begin(state)
        self.assertIsNone(a.position)
        self.assertFalse(a.incremental)

    def test_short_onset_plane_discards_partial_history_and_retries_same_audio(self):
        program = ov_history.Program(Mock(), Mock(), 165, (32,) * 26, onset=Mock())
        req = program.create_infer_request()
        req.position = 9600
        req.incremental = True
        req.extend = 32
        feed = {"audio": np.ones((1, 52960), np.float32)}
        rows = np.ones((1, req.hop + req.extend, 768), np.float32)
        req.onset.get_output_tensor.side_effect = [
            SimpleNamespace(data=rows), SimpleNamespace(data=rows[:, :-1]),
        ]
        req.onset.get_tensor.return_value.data = np.ones((1, 165, 768), np.float32)
        expected = np.full((1, 165, 768), .25, np.float32)
        req.seed.get_tensor.return_value.data = expected
        tensor = SimpleNamespace(Tensor=lambda page, **kw: page)
        with patch.dict("sys.modules", {"openvino": tensor}):
            actual, = req.infer(feed)
        req.seed.infer.assert_called_once()
        self.assertIs(req.seed.infer.call_args.args[0], feed)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(req.disabled)
        self.assertIsNone(req.position)
        req.begin(SimpleNamespace(window=Window(9600), position=19200, audio=feed["audio"][0]))
        self.assertFalse(req.incremental)

    def test_delta_error_retries_same_block_from_full_graph(self):
        a = ov_history.Program(Mock(), Mock(), 165, (32,) * 26).create_infer_request()
        a.incremental = True
        a._update = Mock(side_effect=RuntimeError("lost request"))
        feed = {"audio": np.ones((1, 52960), np.float32)}
        expected = np.ones((1, 165, 768), np.float32)
        a.seed.get_tensor.return_value.data = expected
        route = runtime.Runtime(Path("voice.onnx"), Path("."), "mix-c-c-c-qg")
        route.frames = 147840
        route._sessions["vec"] = Mock(side_effect=lambda x: a.infer(x)[0], request=a)
        info = dict(historyRing=True, runs=0, inputs={"audio": [1, 52960]})
        route._stages["vec"] = info
        result = route.run("vec", feed)
        self.assertEqual(info["historyFallback"], "update")
        self.assertFalse(info["historyRing"])
        self.assertEqual(info["runs"], 1)
        self.assertTrue(a.disabled)
        self.assertIsNone(a.position)
        a.seed.infer.assert_called_once()
        self.assertIs(a.seed.infer.call_args.args[0], feed)
        np.testing.assert_array_equal(result, expected)
        self.assertFalse(np.shares_memory(result, expected))

    @patch.dict(os.environ, {}, clear=True)
    def test_cpu_gate_and_cache_keys(self):
        path = Path("hubert_base.pt")
        for name, width in zip("aedfg", (None, "layer", 64, 64, 32)):
            rt = runtime.Runtime(Path("voice.onnx"), Path("."), "mix-c-c-c-q" + name)
            with patch.dict(os.environ, VC_HYBRID_OV_HISTORY="0"):
                self.assertIsNone(rt._ring_width("vec", path, 147840))
            with patch.dict(os.environ, VC_HYBRID_OV_HISTORY="1"):
                for size in (147840, 483840):
                    self.assertEqual(rt._ring_width("vec", path, size), width)
                self.assertEqual(rt._ring_width("vec", path, 3280 * 48), 32 if name == "g" else None)
                self.assertIsNone(rt._ring_width("f0", path, 147840))
                self.assertIsNone(rt._ring_width("vec", path, 72000))
                self.assertIsNone(rt._ring_width("vec", Path("custom.pt"), 147840))
                with patch.object(runtime, "_graph_key", return_value=("base",)):
                    key = rt._key("vec", path, 147840)
                base = ("base", "content-int8", name) if name in ("f", "g") else ("base",)
                self.assertEqual(key, (*base, "ov-history", width) if width else base)
        with patch.dict(os.environ, VC_HYBRID_OV_HISTORY="1"):
            rt = runtime.Runtime(Path("voice.onnx"), Path("."), "mix-c-o-c-qe")
            self.assertIsNone(rt._ring_width("vec", path, 147840))

    @patch.dict(os.environ, VC_HYBRID_RTX_REFRESH="conv")
    def test_conv_keeps_long_window_and_excludes_ultra(self):
        pt = Path("hubert_base.pt")
        select = rtx_native.refresh_frames
        self.assertEqual(select(Window(9600), "cuda-all-e", pt), "conv")
        self.assertEqual(select(Window(9600, 480000), "cuda-all-e", pt), "layer")
        self.assertIsNone(select(Window(9600), "cuda-all", pt))
        self.assertIsNone(select(Window(7680), "cuda-all-g", pt))

    @skipUnless(find_spec("onnx"), "ONNX graph builder")
    def test_feature_ports_and_query_inputs(self):
        from hybrid import front_graph as fg
        with patch.object(fg.Graph, "finish", autospec=True) as finish:
            fg._content({}, frames=165, refresh=32, projection_only=True)
        graph, inputs, output, dims, cache = finish.call_args.args
        self.assertEqual(inputs["history"], [1, 133, 768])
        self.assertEqual(cache, dims)
        self.assertFalse(finish.call_args.kwargs["half_cache"])
        self.assertEqual(output, "unit12")
        self.assertTrue(any(n.input[0] == "cache" and n.op_type == "Transpose" for n in graph.nodes))
        with self.assertRaises(ValueError):
            fg._content({}, frames=515, refresh=32, projection_only=True)
        with patch.object(fg.Graph, "finish", autospec=True) as finish:
            fg._content({}, frames=515, refresh="layer", split_history=True)
        graph, inputs, output, dims = finish.call_args.args
        self.assertNotIn("history", inputs)
        planes = finish.call_args.kwargs["planes"]
        self.assertEqual(tuple(n for _, n in planes), (32,) + (128,) * 17 + (32,) * 8)
        self.assertEqual(len({k for k, _ in planes}), 26)
        self.assertFalse(any("cache" in node.output for node in graph.nodes))
        self.assertEqual(len(inputs), 27)
        for i in range(26):
            self.assertEqual(inputs[f"history_{i}"], [1, 387 if 1 <= i <= 17 else 483, 768])

        with patch.object(fg.Graph, "finish", autospec=True) as finish:
            fg._content({}, frames=165, refresh=0, split_history=True)
        self.assertEqual(tuple(n for _, n in finish.call_args.kwargs["planes"]), (165,) * 26)


@skipUnless(os.environ.get("VC_TEST_HUBERT_PT"), "requires the original local PT checkpoint")
class ContentHistoryParity(TestCase):
    def test_single_graph_shared_projections_and_private_reseed(self):
        import openvino as ov
        from hybrid import ov_content

        path = Path(os.environ["VC_TEST_HUBERT_PT"])
        core = ov.Core()
        with patch.object(ov_content, "_ranges", {}), patch.object(
                ov_content, "calibrate", wraps=ov_content.calibrate) as calibrate:
            program, info = ov_content.compile_content(core, path, 4, True)
            static, _ = ov_content.compile_content(core, path, 4, False)
            calibrate.assert_called_once()
        self.assertEqual(info["contentInt8"], 18)
        self.assertEqual(len(program.bindings), 18)
        self.assertIs(program.seed, program.update)
        a, b = program.create_infer_request(), program.create_infer_request()
        self.assertIsNot(a.seed, a.update)
        self.assertFalse(np.shares_memory(a.rings[0].pages, b.rings[0].pages))
        for name, tensor in program.bindings:
            for req in (a.seed, a.update, b.seed, b.update):
                self.assertTrue(np.shares_memory(req.get_tensor(name).data, tensor.data))
        feed = {"audio": next(ov_content.probes(52960))}
        a.position = 9600
        seed, = a.infer(feed)
        full, = static.create_infer_request().infer(feed)
        self.assertEqual(seed.shape, full.shape)
        np.testing.assert_array_equal(full, seed)
        a.incremental = True
        delta, = a.infer(feed)
        self.assertFalse(a.disabled)
        self.assertTrue(np.isfinite(delta).all())
        self.assertEqual(a.rings[0].head, 10)
        self.assertEqual(b.rings[0].head, 0)
        np.testing.assert_array_equal(b.infer(feed)[0], seed)
        np.testing.assert_array_equal(a.infer(feed)[0], seed)
        self.assertEqual(a.rings[0].head, 0)

    def test_wide_silence_and_expanded_onset_match_fresh_request(self):
        import openvino as ov
        from hybrid import ov_content

        path = Path(os.environ["VC_TEST_HUBERT_PT"])
        program, info = ov_content.compile_content(ov.Core(), path, 4, True, units=175)
        self.assertEqual((info["contentInt8"], info["onsetFrames"]), (18, 64))
        self.assertTrue(all(not a.flags.writeable for a in program.silence))
        state = SimpleNamespace(window=Window(19200), audio=np.zeros(56160, np.float32))
        lane = program.create_infer_request()
        rng = np.random.default_rng(305)
        for block in range(1, 10):
            state.audio[:-6400] = state.audio[6400:]
            state.audio[-6400:] = rng.normal(0, .02, 6400)
            state.position = 19200 * block
            lane.begin(state)
            prior = lane.rings[0].view().copy()
            result, = lane.infer({"audio": state.audio[None]})
            self.assertFalse(lane.disabled)
            self.assertEqual(lane.extend, 32 if block <= 3 else 0)
            offset = 143 - lane.extend
            np.testing.assert_array_equal(result[:, :offset], prior[:, :offset])
            np.testing.assert_array_equal(lane.rings[0].view(), result[:, 20:163].astype(np.float16))
            if block == 1:
                first = state.audio.copy(), result.copy()
        state.audio, expected = first
        state.position = 19200
        lane.begin(state)
        np.testing.assert_array_equal(lane.infer({"audio": state.audio[None]})[0], expected)

    def test_seed_and_refresh_match_reference(self):
        import onnxruntime as ort
        import openvino as ov
        from hybrid import front_graph

        path = Path(os.environ["VC_TEST_HUBERT_PT"])
        core = ov.Core()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        for block, widths in ((9600, (32, 64, "layer")), (19200, (32,))):
            with self.subTest(block=block):
                self._check_block(ort, core, options, front_graph, path, block, widths)

    def _check_block(self, ort, core, options, front_graph, path, block, widths):
        import openvino as ov
        hop = block // 960
        frames = Window(block).graph_frames
        samples = runtime.input_shapes("vec", frames, {"audio"})["audio"][1]
        rng = np.random.default_rng(116)
        audio = rng.normal(0, 0.04, (1, samples + block // 3)).astype(np.float32)

        # A packed history output changed L12 on the CPU plugin even when the
        # encoder had no previous block. Check against the single-output model.
        original = front_graph.build("vec", path).SerializeToString()
        base = ort.InferenceSession(original, options, providers=["CPUExecutionProvider"])
        expected = base.run(["unit12"], {"audio": audio[:, :samples]})[0]
        del base, original
        cases = [(width, False) for width in widths]
        if block == 9600:
            cases.append((32, True))
        for width, tiled in cases:
            with self.subTest(width=width, tiled=tiled):
                program, info = ov_history.compile_pair(core, path, frames, width, 4, tiled=tiled)
                self.assertEqual(info["projectionTileRows"], 768 if tiled else 0)
                req = program.create_infer_request()
                self.assertEqual(len(program.bindings), 109 if tiled else 73)
                for key, tensor in program.bindings:
                    self.assertEqual(tensor.element_type, ov.Type.f16)
                    for bound in (req.seed, req.update):
                        self.assertTrue(np.shares_memory(bound.get_tensor(key).data, tensor.data))
                req.position = block
                actual, = req.infer({"audio": audio[:, :samples].copy()})
                np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-3)
                feed = {f"history_{i}": ring.view().copy() for i, ring in enumerate(req.rings)}
                feed["audio"] = audio[:, block // 3:].copy()
                req.incremental = True
                actual, = req.infer({"audio": feed["audio"]})
                self.assertFalse(req.disabled)
                graph = front_graph.build("vec", path, frames=program.units, refresh=width,
                                          split_history=True)
                reference = ort.InferenceSession(graph.SerializeToString(), options,
                                                 providers=["CPUExecutionProvider"])
                result = reference.run(None, feed)
                np.testing.assert_allclose(actual, result[0], atol=1e-3, rtol=1e-3)
                for i, ring in enumerate(req.rings):
                    plane = np.concatenate([feed[f"history_{i}"][:, hop:], result[i + 1][:, :hop]], axis=1)
                    np.testing.assert_allclose(ring.view(), plane, atol=1e-3, rtol=1e-3)
                del program, req, graph, reference
