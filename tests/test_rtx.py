"""No driver, GPU or downloaded weights required."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import os
import sys
import unittest
from unittest.mock import patch

from hybrid import policy, rtx
from hybrid.transport import Transport


class TensorRtx(unittest.TestCase):
    def test_runtime_choices_use_the_slot_and_installed_rtx_route(self):
        from hybrid.hybrid_worker import Runtime

        options = SimpleNamespace(native_rtx=False, runtimes=("torch", "rtx"))
        worker = SimpleNamespace(policy=options, export_available=False,
                                 _key_for=lambda s: s.metadata.get("override_embedder"))
        voice = SimpleNamespace(checkpoint=Path("voice.pth"), needs_export=False,
                                metadata={"samplingRate": 40000, "f0": True})
        self.assertEqual(Runtime.runtime_choices(worker, voice), ["torch", "rtx"])
        voice.needs_export = True
        self.assertEqual(Runtime.runtime_choices(worker, voice), ["torch"])
        worker.export_available = True
        self.assertEqual(Runtime.runtime_choices(worker, voice), ["torch", "rtx"])
        voice.metadata["samplingRate"] = 32000
        self.assertEqual(Runtime.runtime_choices(worker, voice), ["torch"])
        options.native_rtx, options.runtimes = True, ("rtx",)
        self.assertEqual(Runtime.runtime_choices(worker, voice), ["rtx"])
        voice.metadata["samplingRate"] = 40000
        self.assertEqual(Runtime.runtime_choices(worker, voice), ["rtx"])
        voice.metadata["f0"] = False
        self.assertEqual(Runtime.runtime_choices(worker, voice), [])

    def test_manual_rtx_is_per_card_and_requires_a_standard_pth(self):
        cards = [dict(id=0, name="RTX", rtx=True), dict(id=1, name="older", rtx=False)]
        with patch.dict(os.environ, dict(VC_HYBRID_POLICY="333", VC_HYBRID_ACCEL="graph",
                                       VC_HYBRID_VARIANT="torch-rtx-cuda"), clear=True), \
                patch.object(policy, "find_spec", return_value=object()), \
                patch.object(policy, "torch_devices", return_value=cards):
            options = policy.Policy("cuda-all")
            self.assertIn("rtx", options.runtimes)
            voice = SimpleNamespace(checkpoint=Path("voice.pth"), metadata=dict(f0=True, samplingRate=48000))
            for name in policy.RTX_PROFILES:
                self.assertEqual(options.compatible(voice, name, "rtx"), "torch")
            for name in ("cpu", "mix-g1a-g1a-g1a"):
                with self.assertRaises(ValueError):
                    options.compatible(voice, name, "rtx")
            with self.assertRaises(ValueError):
                options.compatible(voice, "cuda-all", "rtx", embedder="override")
            voice.metadata["samplingRate"] = 40000
            for name in policy.RTX_PROFILES:
                self.assertEqual(options.compatible(voice, name, "rtx"), "torch")
            voice.metadata["samplingRate"] = 32000
            with self.assertRaises(ValueError):
                options.compatible(voice, "cuda-all", "rtx")
            self.assertEqual(options.compatible(voice, "cuda-all", "torch"), "torch")

    def test_rtx_keeps_base_cuda_profiles_and_respects_permissions(self):
        settings = dict(VC_HYBRID_POLICY="333", VC_HYBRID_ACCEL="graph",
                        VC_HYBRID_RUNTIMES="torch,ort,ov", VC_HYBRID_WARM_PROFILES="")
        with patch.dict(os.environ, settings, clear=True), \
                patch.object(policy, "find_spec", return_value=object()), \
                patch.object(policy, "torch_devices", return_value=[dict(id=0, name="RTX")]), \
                patch.object(policy, "cuda_available", return_value=True):
            for suffix in ("all", "ort", "cuda", "ov"):
                os.environ["VC_HYBRID_VARIANT"] = "torch-" + suffix
                base = policy.Policy("cuda-all")
                os.environ["VC_HYBRID_VARIANT"] = "torch-rtx-" + suffix
                extended = policy.Policy("cuda-all")
                self.assertEqual(extended.profiles, base.profiles)
                self.assertEqual(extended.ort_cuda, suffix in ("all", "ort"))
            os.environ.update(VC_HYBRID_VARIANT="torch-rtx-all",
                              VC_HYBRID_WARM_PROFILES="cpu,cuda-vec,cuda-all")
            self.assertEqual(policy.Policy("cuda-all").warm, ("cpu", "cuda-vec", "cuda-all"))
            with patch.dict(os.environ, VC_HYBRID_RUNTIMES="torch,ov"), self.assertRaises(ValueError):
                policy.Policy("cuda-all")
            with patch.object(policy, "cuda_available", return_value=False), self.assertRaises(ValueError):
                policy.Policy("cuda-all")

    @patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_VARIANT="")
    def test_envelope_and_pitch_policy_are_independent_of_gpu_ordinal(self):
        from hybrid.runtime import Runtime
        for profile, flags in (("cuda-all", (True, False)), ("cuda-all-e", (False, True)),
                               ("cuda-all-d", (False, True)), ("cuda-all-f", (False, False)),
                               ("cuda-all-g", (False, False)), ("cpu", (False, False)),
                               ("mix-g1a-g1a-g1a-qa", (True, False)),
                               ("mix-g1e-g1a-g1d-qd", (False, True))):
            with self.subTest(profile=profile):
                rt = Runtime("voice.onnx", ".", profile)
                self.assertEqual((rt.responsive_rms, rt.focused_rms), flags)

    def test_pipeline_scope_and_opt_out(self):
        with patch.dict(os.environ, VC_HYBRID_RTX_PIPELINE="1", VC_HYBRID_RTX_FEATURES="1",
                        VC_HYBRID_PARALLEL_FRONT="1"):
            self.assertTrue(rtx.pipeline_enabled(60))
            self.assertTrue(rtx.pipeline_enabled(40))
            for tail in (None, 44, 56, 64, 140):
                self.assertFalse(rtx.pipeline_enabled(tail))
            for flag in ("VC_HYBRID_RTX_PIPELINE", "VC_HYBRID_RTX_FEATURES", "VC_HYBRID_PARALLEL_FRONT"):
                with patch.dict(os.environ, {flag: "0"}):
                    self.assertFalse(rtx.pipeline_enabled(60))

    def test_pipeline_warm_reuse_is_scoped_to_fronts_and_window(self):
        from hybrid.runtime import Runtime, _Graph
        from hybrid.stream import Window
        from unittest.mock import Mock
        rt = Runtime("voice.onnx", ".", "cpu")
        rt.rtx_model = "voice.onnx"
        rt._sessions = {k: Mock(device=0, pipeline=True, lanes=set()) for k in ("vec", "f0", "rvc")}
        rt._stages = {k: dict(device="CUDA", runs=0) for k in rt._sessions}
        graph = _Graph(("rvc",), rt._sessions["rvc"], {})
        rt._graphs["rvc"] = graph
        win = Window(9600)
        with patch.dict(os.environ, VC_HYBRID_PARALLEL_FRONT="1"), patch.object(rtx, "Pipeline") as build:
            build.return_value.window = win
            rt.prepare_pipeline(win)
            rt._pipeline = None
            rt.prepare_pipeline(win)
            self.assertEqual(build.call_count, 1)
            rt._sessions["vec"] = Mock(device=0, pipeline=True, lanes=set())
            rt._pipeline = None
            rt.prepare_pipeline(win)
            self.assertEqual(build.call_count, 2)
            self.assertFalse(build.call_args.kwargs["refine"])
            rt._pipeline = None
            rt.responsive_rms = True
            rt.prepare_pipeline(win)
            self.assertEqual(build.call_count, 3)
            self.assertTrue(build.call_args.kwargs["refine"])
            build.side_effect = RuntimeError("capture")
            rt.prepare_pipeline(Window(9600, overlap=4800))
            self.assertIsNone(rt._pipeline)
            self.assertTrue(rt._pipeline_failed)
            self.assertEqual(rt._stages["rvc"]["pipelineFallback"], "RuntimeError")

    def test_failed_replay_never_advances_a_packet_twice(self):
        from hybrid.runtime import Runtime, _Graph
        from unittest.mock import Mock
        rt = Runtime("voice.onnx", ".", "cpu")
        state = SimpleNamespace(window=object(), anchor_phase=None)
        plan = Mock(window=state.window)
        plan.run.side_effect = RuntimeError("failed replay")
        rt._graphs["rvc"] = _Graph(("rvc",), None, {})
        rt._pipeline = plan
        self.assertIsNone(rt.run_pipeline(state, None))
        state.anchor_phase = 0.
        with self.assertRaisesRegex(RuntimeError, "failed replay"):
            rt.run_pipeline(state, None)
        self.assertIsNone(rt.run_pipeline(state, None))
        plan.run.assert_called_once()

    def test_only_live_lanes_using_the_same_scratch_need_a_second_context(self):
        from hybrid.runtime import Runtime
        from weakref import WeakSet
        rt = Runtime("voice.onnx", ".", "cpu")
        rt.rtx_model = "voice.onnx"
        rt.torch_cuda = True
        vec = SimpleNamespace(pipeline=True, workspace=object(), lanes=WeakSet([rt]))
        decoder = SimpleNamespace(workspace=vec.workspace)
        rt._sessions = dict(vec=vec, rvc=decoder)
        self.assertFalse(rt._parallel_lanes())
        sibling = Runtime("other.onnx", ".", "cpu")
        vec.lanes.add(sibling)
        decoder._parallel = None
        self.assertFalse(rt._parallel_lanes())
        decoder._parallel = False
        self.assertFalse(rt._parallel_lanes())
        decoder._parallel = object()
        self.assertTrue(rt._parallel_lanes())
        decoder.workspace = object()
        self.assertFalse(rt._parallel_lanes())
        decoder.workspace = vec.workspace
        del sibling
        self.assertFalse(rt._parallel_lanes())

    def test_cancelled_live_build_never_retries_in_another_precision(self):
        from hybrid import rtx_compile
        args = None, "vec", Path("encoder.onnx"), 147840, 0, None
        with patch.dict(os.environ, VC_HYBRID_RTX_RESIDENT="1"), \
                patch.object(rtx, "_load_stage", side_effect=rtx_compile.Unavailable("cancelled")) as load:
            with self.assertRaises(rtx_compile.Unavailable):
                rtx.load_stage(*args)
            load.assert_called_once()

    def test_resident_weights_only_for_vec_and_retry_full_graph(self):
        args = None, "vec", Path("encoder.onnx"), 147840, 0, None
        with patch.dict(os.environ, VC_HYBRID_RTX_RESIDENT="1"):
            self.assertFalse(rtx.resident_enabled("rvc"))
            self.assertFalse(rtx.resident_enabled("f0"))
            with patch.object(rtx, "_load_stage", side_effect=[ValueError(), ("regular", {})]) as load:
                stage, info = rtx.load_stage(*args)
                self.assertEqual(stage, "regular")
                self.assertEqual(info["residentFallback"], "ValueError")
                self.assertEqual([c.kwargs["resident"] for c in load.call_args_list], [True, False])
            os.environ["VC_HYBRID_RTX_RESIDENT"] = "0"
            with patch.object(rtx, "_load_stage", side_effect=RuntimeError("ordinary failure")) as load:
                with self.assertRaisesRegex(RuntimeError, "ordinary failure"):
                    rtx.load_stage(*args)
                load.assert_called_once()
                self.assertFalse(load.call_args.kwargs["resident"])

    def test_encoder_shares_only_live_matching_weights(self):
        import gc
        import weakref
        class Fake:
            def __init__(self, *args):
                pass
        with patch.object(rtx, "_Encoder", Fake):
            a, key = rtx._encoder(None, "cuda:0", b"same")
            self.assertIs(a, rtx._encoder(None, "cuda:0", b"same")[0])
            self.assertIsNot(a, rtx._encoder(None, "cuda:1", b"same")[0])
            self.assertIsNot(a, rtx._encoder(None, "cuda:0", b"other")[0])
            ref = weakref.ref(a)
            del a
            gc.collect()
            self.assertIsNone(ref())
            self.assertNotIn(("cuda:0", key), rtx._encoders)

    def test_encoder_rejects_unknown_graph_or_inexact_values(self):
        import numpy as np
        import onnx
        from onnx import helper as h
        graph = h.make_graph([], "other", [], [])
        with self.assertRaisesRegex(ValueError, "layout"):
            rtx._compact_encoder(h.make_model(graph).SerializeToString())
        # Only the first initializer needs data. Fail before materializing the rest.
        for i, shape in enumerate([(768, 768)] * 48 + [(768, 3072), (3072, 768)] * 12):
            w = graph.initializer.add()
            w.name, w.data_type = f"w{i}", onnx.TensorProto.FLOAT
            w.dims.extend(shape)
            if not i:
                w.raw_data = np.full(shape, .1, np.float32).tobytes()
            graph.node.append(h.make_node("MatMul", ["x", w.name], [f"y{i}"],
                                          name=f"/hubert/encoder/layers.{i}/MatMul"))
        with self.assertRaisesRegex(ValueError, "full precision"):
            rtx._compact_encoder(h.make_model(graph).SerializeToString())

    @unittest.skipUnless(os.environ.get("VC_TEST_TORCH_CUDA") == "1", "requires PyTorch CUDA")
    def test_pitch_refinement_matches_staged_path_in_graph(self):
        import numpy as np
        import torch
        from hybrid.stream import refine_high_pitch

        wave = np.sin(np.arange(63 * 160) * (2 * np.pi * 440 / 16000)).astype(np.float32)
        p = np.full(64, 450., np.float32)
        p[20:23] = 0
        with torch.cuda.stream(torch.cuda.Stream()):
            x, hz = torch.as_tensor(wave, device="cuda"), torch.as_tensor(p, device="cuda")
            refine_high_pitch(hz, x, torch=torch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = refine_high_pitch(hz, x, torch=torch)
            graph.replay()
            np.testing.assert_allclose(out.cpu().numpy(), refine_high_pitch(p, wave), atol=.01)
            hz.zero_()
            graph.replay()
            np.testing.assert_array_equal(out.cpu().numpy(), np.zeros_like(p))

    @unittest.skipUnless(os.environ.get("VC_TEST_TORCH_CUDA") == "1", "requires PyTorch CUDA")
    def test_feature_transfer_and_failed_lane_recovery(self):
        from threading import Lock
        import numpy as np
        import torch

        def stage(name, shape):
            stage = rtx.Stage.__new__(rtx.Stage)
            stage.device = torch.device("cuda", 0)
            stage.stream = torch.cuda.Stream(device=stage.device)
            stage.torch, stage.pending, stage.lock = torch, None, Lock()
            def buffers():
                return torch.empty(shape, pin_memory=True), torch.empty(shape, device=stage.device)
            stage.inputs = {name: buffers()}
            stage.result = buffers()
            def identity(stream):
                stage.result[1].copy_(stage.inputs[name][1])
                return True
            stage.context = SimpleNamespace(execute_async_v3=identity)
            return stage

        vec = stage("audio", (1, 12, 768))
        dec = stage("feats", (1, 8, 768))
        a, b = (vec.feature_buffer((1, 8, 768)) for _ in range(2))
        x = np.arange(12 * 768, dtype=np.float32).reshape(1, 12, 768)
        vec({"audio": x}, features=a)
        # Reject a non-finite value even outside the retained tail.
        bad = x.copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(RuntimeError):
            vec({"audio": bad}, features=b)
        self.assertFalse(vec.lock.locked())
        vec({"audio": -x}, features=b)
        expected = x[:, -5:].repeat(2, axis=1)[:, 1:-1]
        np.testing.assert_array_equal(dec({"feats": a}), expected)
        np.testing.assert_array_equal(dec({"feats": b}), -expected)

    def test_gpu_units_are_owned_by_each_lane_and_require_the_same_device(self):
        import numpy as np
        from hybrid.runtime import Runtime
        class Shared:
            def feature_buffer(self, shape):
                return SimpleNamespace(shape=shape)

            def __call__(self, feed, features):
                return features

        stage = Shared()
        def lane():
            rt = Runtime("voice.onnx", ".", "cpu")
            rt.frames = 9600
            rt.rtx_model = "voice.onnx"
            rt.device_ids = dict(vec=0, rvc=0)
            rt._sessions = dict(vec=stage)
            rt._stages = dict(vec=dict(inputs=dict(audio=[1, 320]), runs=0),
                              rvc=dict(inputs=dict(feats=[1, 8, 768])))
            return rt

        a, b = lane(), lane()
        audio = np.zeros((1, 320), np.float32)
        buf = a.gpu_features(audio)
        self.assertIsNotNone(buf)
        self.assertIs(a.gpu_features(audio), buf)
        self.assertIsNot(b.gpu_features(audio), buf)
        with self.assertRaises(ValueError):
            a.gpu_features(audio[:, :160])
        with patch.dict(os.environ, VC_HYBRID_RTX_FEATURES="0"):
            self.assertIsNone(a.gpu_features(audio))
        a.device_ids["vec"] = 1
        self.assertIsNone(a.gpu_features(audio))
        self.assertEqual(a._stages["vec"]["runs"], 2)
        a.close()
        self.assertIsNone(a._features)

    def test_trimmed_cache_does_not_replay_previous_decoder(self):
        def key(name, tail):
            return rtx._plan_key("1.8", "card", name, 147840, tail, rtx.trim_residuals(tail))

        with patch.dict(os.environ, VC_HYBRID_TRIM_RESIDUALS="0"):
            original = key("rvc", 60)
            self.assertEqual(original, ("v1", "1.8", "card", "rvc", 147840, 60))
            uncut = [key(stage, None) for stage in ("vec", "f0", "rvc")]
            del os.environ["VC_HYBRID_TRIM_RESIDUALS"]
            self.assertNotEqual(key("rvc", 60), original)
            self.assertNotEqual(key("rvc", 60), key("rvc", 44))
            self.assertEqual([key(stage, None) for stage in ("vec", "f0", "rvc")], uncut)

    def test_native_grid_invalidates_only_its_decoder_plan(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice.onnx"
            args = ("1.8", "card", "rvc", 147840, 60, True)
            previous = rtx._plan_key(*args)
            path.write_bytes(b"regular model")
            self.assertEqual(previous, rtx._plan_key(*args, path=path))
            path.write_bytes(b"x" * 16384 + b'{"samplingRate": 48000}')
            self.assertEqual(previous, rtx._plan_key(*args, path=path))
            path.write_bytes(b"x" * 16384 + b'{"samplingRate": 40000}')
            self.assertNotEqual(previous, rtx._plan_key(*args, path=path))
            path.write_bytes(b"vc_excitation_grid")
            self.assertNotEqual(previous, rtx._plan_key(*args, path=path))
            for name, tail in (("vec", None), ("f0", None), ("rvc", None)):
                case = ("1.8", "card", name, 147840, tail, False)
                self.assertEqual(rtx._plan_key(*case), rtx._plan_key(*case, path=path))

    def test_native_fast_tail_keeps_its_margin_at_short_blocks(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, clear=True):
            path = Path(tmp) / "voice.onnx"
            path.write_bytes(b'{"samplingRate":40000}')
            calls = []
            api = SimpleNamespace(_tail_graph=lambda *a, **k: calls.append((a, k)) or b"graph")
            args = ("1.8", "card", "rvc", 48 * 480, 36, False, "g")
            before = rtx._plan_key(*args, path=path)
            with patch("hybrid.precision.rtx_decoder", side_effect=lambda x: x):
                rtx.stage_source(api, "rvc", path, 48 * 480, 36, "g")
                with patch.object(rtx, "_load_stage", side_effect=[ValueError(), ("full", {})]) as load:
                    stage, info = rtx.load_stage(api, "rvc", path, 48 * 480, 0, 36, "g")
                    self.assertEqual((stage, info["sampleCropFallback"]), ("full", "ValueError"))
                    self.assertFalse(load.call_args.kwargs["fused"])
                rtx.stage_source(api, "rvc", path, 48 * 480, 36, "g", fused=False)
                os.environ["VC_HYBRID_TRIM_RESIDUALS"] = "0"
                self.assertNotEqual(before, rtx._plan_key(*args, path=path))
                rtx.stage_source(api, "rvc", path, 48 * 480, 36, "g")
            self.assertEqual(calls[0], ((path, 48 * 480, 36), dict(crop_stages=True, fast=True)))
            self.assertFalse(calls[1][1]["crop_stages"])
            self.assertFalse(calls[2][1]["crop_stages"])
            # An old export still needs explicit inputs with no discarded prefix.
            rtx.stage_source(api, "rvc", path, 20 * 480, None, "a")
            self.assertEqual(calls[3], ((path, 20 * 480, 28), dict(crop_stages=False, fast=False)))

    def test_precise_trim_only_rebuilds_eligible_decoders(self):
        def key(name, tail, level=None):
            return rtx._plan_key("1.8", "card", name, 147840, tail, rtx.trim_residuals(tail), level)

        with patch.dict(os.environ, VC_HYBRID_TRIM_RESIDUALS="1"):
            regular = key("rvc", 60), key("rvc", 60, "d")
            unchanged = key("vec", None), key("f0", None, "f"), key("rvc", 44), key("rvc", 64)
            os.environ["VC_HYBRID_TRIM_RESIDUALS"] = "precise"
            self.assertEqual(rtx.precise_cuts(60, None), (20, 25, 25, 25))
            self.assertEqual(rtx.precise_cuts(60, "d"), (20, 22, 25, 25))
            self.assertEqual(len(set((*regular, key("rvc", 60), key("rvc", 60, "d")))), 4)
            self.assertEqual(unchanged, (key("vec", None), key("f0", None, "f"), key("rvc", 44), key("rvc", 64)))
            os.environ["VC_HYBRID_TRIM_RESIDUALS"] = "0"
            self.assertIsNone(rtx.precise_cuts(60, None))

    def test_default_fusion_only_changes_standard_decoder_windows(self):
        def key(tail, level):
            return rtx._plan_key("1.8", "card", "rvc", 147840, tail,
                                 rtx.trim_residuals(tail, level), level)

        with patch.dict(os.environ, VC_HYBRID_TRIM_RESIDUALS="1"):
            cases = [(60, "a"), (60, None), (60, "d"), (40, "g")]
            unchanged = [(60, "g"), (40, "a"), (44, None), (36, "g"), (None, "g")]
            old = {k: key(*k) for k in cases + unchanged}
            del os.environ["VC_HYBRID_TRIM_RESIDUALS"]
            for k in unchanged:
                self.assertEqual(key(*k), old[k])
            for k in cases:
                self.assertNotEqual(key(*k), old[k])
                self.assertEqual(rtx.sample_cuts(*k), (0, 613, 1348, 2817) if k[0] == 40
                                 else (240, 3013, 6148, 12417))
            default = key(40, "g")
            os.environ["VC_HYBRID_TRIM_RESIDUALS"] = "precise"
            self.assertIsNone(rtx.sample_cuts(40, "g"))
            self.assertNotEqual(key(40, "g"), default)
            self.assertEqual(rtx.precise_cuts(40, "g"), (0, 5, 5, 5))
            self.assertNotEqual(key(40, "g"), old[40, "g"])
            self.assertEqual(key(60, "g"), old[60, "g"])
            os.environ["VC_HYBRID_TRIM_RESIDUALS"] = "0"
            self.assertEqual(key(40, "g"), old[40, "g"])

    def test_query_graph_preserves_keys_values_and_public_tail(self):
        for level, positions, layers, lengths in (
                ("d-query", 165, (11,), (91,)),
                ("f-query", 165, (6, 9, 11), (128, 88, 51)),
                ("g-query", 165, (6, 9, 11), (96, 56, 31)),
                ("e-query", 515, (9, 10, 11), (320, 240, 159))):
            with self.subTest(level=level):
                self._check_query_graph(level, positions, layers, lengths)

    def _check_query_graph(self, level, positions, layers, lengths):
        import numpy as np
        import onnx
        from onnx import helper as h, numpy_helper

        nodes = []
        x = "input"
        for i in layers:
            prefix = f"/hubert/encoder/layers.{i}/"
            attention = prefix + "attention/"
            nodes.append(h.make_node("Shape", [x], [prefix+"shape"], name=attention+"Shape"))
            for op in "qkv":
                nodes.append(h.make_node("MatMul", [x, "weight"], [prefix+op], name=attention+op+"_proj/MatMul"))
            # Consume K and V along their original sequence axis.
            nodes.extend([h.make_node("Add", [prefix+"k", prefix+"v"], [prefix+"kv"]),
                          h.make_node("ReduceMean", [prefix+"kv"], [prefix+"mean"], axes=[1]),
                          h.make_node("Add", [prefix+"q", prefix+"mean"], [prefix+"context"]),
                          h.make_node("Add", [x, prefix+"context"], [prefix+"sum"], name=prefix+"Add")])
            x = prefix+"sum"
        nodes.append(h.make_node("Add", [x, "weight"], ["unit12"], name=prefix+"final_layer_norm/Add_1"))
        def port(name):
            return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, positions, 1])
        graph = h.make_graph(nodes, "content", [port("input")], [port("unit12")],
                             [numpy_helper.from_array(np.ones((1, 1), np.float32), "weight")])
        m = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
        graph = onnx.load_from_string(rtx._content_queries(m.SerializeToString(), level)).graph
        by_name = {node.name: node for node in graph.node}
        for i in layers:
            prefix = f"/hubert/encoder/layers.{i}/"
            q, k, v = [by_name[prefix + f"attention/{p}_proj/MatMul"].input[0] for p in "qkv"]
            self.assertEqual(k, v)
            self.assertNotEqual(q, k)
            self.assertEqual(q, by_name[prefix + "Add"].input[0])
        constants = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
        tag = "vc_" + level[0]
        self.assertEqual([constants[f"{tag}_query_{i}_start"].item() for i in layers], [-n for n in lengths])
        self.assertEqual(constants[tag + "_pad"].tolist(), [0, positions - lengths[-1], 0, 0, 0, 0])
        self.assertEqual(list(graph.node[-1].output), ["unit12"])
        m.graph.node[1].op_type = "Add"
        with self.assertRaisesRegex(ValueError, "attention"):
            rtx._content_queries(m.SerializeToString(), level)

    def test_e_short_pitch_only_for_default_rtx_window(self):
        from hybrid.runtime import Runtime
        from hybrid.stream import BLOCKS, CONTEXTS, Window

        with patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_VARIANT="torch-rtx-all", clear=True):
            rt = Runtime("voice.pth", ".", "cuda-all-e")
            self.assertIsNone(rt.short_pitch_tier)
            rt.rtx_model = Path("voice.onnx")
            self.assertEqual(rt.short_pitch_tier, "E")
            for block in BLOCKS:
                for extra in CONTEXTS:
                    ref = Window(block, extra, history=rt.history)
                    win = Window(block, extra, history=rt.history, short_pitch_tier=rt.short_pitch_tier)
                    expected = 31 if (block, extra) == (9600, 144000) else ref.pitch_window
                    self.assertEqual(win.pitch_window, expected)
                    self.assertEqual((win.full, win.decoded, win.phase_anchor),
                                     (ref.full, ref.decoded, ref.phase_anchor))
            rt.rtx_model = None
            self.assertIsNone(rt.short_pitch_tier)
            rt.rtx_model = Path("voice.onnx")
            rt.paths["vec"] = Path("custom.onnx")
            self.assertIsNone(rt.short_pitch_tier)
            with patch.dict(os.environ, VC_HYBRID_SHORT_PITCH="0"):
                rt = Runtime("voice.pth", ".", "cuda-all-e")
                rt.rtx_model = Path("voice.onnx")
                self.assertIsNone(rt.short_pitch_tier)

    def test_e_query_only_for_validated_long_context(self):
        from hybrid.runtime import Runtime
        from hybrid.stream import Window, TIER_HISTORY_MS

        with patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_VARIANT="torch-rtx-all", clear=True):
            rt = Runtime("voice.pth", ".", "cuda-all-e")
            for ms, sec in ((160, 10), (240, 10), (200, 3), (200, 10)):
                win = Window(ms * 48, sec * 48000, 4080, TIER_HISTORY_MS["E"] * 48)
                rt._waveform, rt.decoder_frames = win.waveform, win.decoder_graph_frames
                expected = "e-query" if (ms, sec) == (200, 10) else None
                self.assertEqual(rt._rtx_level("vec", win.graph_frames), expected)
            self.assertEqual(win.decoded // 2 + 1, 159)
            self.assertIsNone(rt._rtx_level("rvc", rt.decoder_frames))
            vec = rt.paths["vec"]
            frames = win.graph_frames
            self.assertIsNone(rtx.query_level(rt.profile, Path("other.onnx"), frames, rt.decoder_frames, 60))
            self.assertIsNone(rtx.query_level(rt.profile, vec, frames, rt.decoder_frames + 960, 60))
            self.assertIsNone(rtx.query_level(rt.profile, vec, frames, rt.decoder_frames, 40))
            for flag in ("VC_HYBRID_E_QUERIES", "VC_HYBRID_RTX_RESIDENT"):
                with patch.dict(os.environ, {flag: "0"}):
                    self.assertIsNone(rt._rtx_level("vec", frames))
            for profile in ("cuda-all", "cuda-all-d", "cuda-all-f", "cuda-all-g"):
                other = Runtime("voice.pth", ".", profile)
                other._waveform, other.decoder_frames = rt._waveform, rt.decoder_frames
                self.assertNotEqual(other._rtx_level("vec", frames), "e-query")
            args = "1", "gpu", "vec", frames, None, False
            self.assertNotEqual(rtx._plan_key(*args, "e-query"), rtx._plan_key(*args))
            with patch.object(rtx, "_load_stage", side_effect=[ValueError(), ("full", {})]) as load:
                result, info = rtx.load_stage(None, "vec", vec, frames, 0, None, "e-query")
                self.assertEqual((result, info["residentFallback"]), ("full", "ValueError"))
                self.assertIsNone(load.call_args.args[6])

    def test_default_d_f_queries_preserve_decoder_inputs_and_cache_isolation(self):
        from hybrid.runtime import Runtime
        from hybrid.stream import BLOCKS, CONTEXTS, TIER_HISTORY_MS, Window

        with patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_VARIANT="torch-rtx-all", clear=True):
            keys = set()
            args = "1", "gpu", "vec", 147840, None, False
            for level in (None, "g-query", "d-query", "f-query"):
                keys.add(rtx._plan_key(*args, level))
            self.assertEqual(len(keys), 4)
            for tier in ("d", "f"):
                rt = Runtime("voice.pth", ".", "cuda-all-" + tier)
                for block in BLOCKS:
                    for extra in CONTEXTS:
                        win = Window(block, extra, history=TIER_HISTORY_MS[tier.upper()] * 48)
                        rt._waveform, rt.decoder_frames = win.waveform, win.decoder_graph_frames
                        level = rt._rtx_level("vec", win.graph_frames)
                        if (block, extra) == (9600, 144000):
                            self.assertEqual(level, tier + "-query")
                            self.assertGreaterEqual(rtx._QUERY_LAYOUTS[level][1][-1][1], win.decoded // 2 + 1)
                        else:
                            self.assertIsNone(level)
                win = Window(9600, history=rt.history)
                rt._waveform, rt.decoder_frames = win.waveform, win.decoder_graph_frames
                for flag in (f"VC_HYBRID_{tier.upper()}_QUERIES", "VC_HYBRID_RTX_RESIDENT"):
                    with patch.dict(os.environ, {flag: "0"}):
                        self.assertIsNone(rt._rtx_level("vec", win.graph_frames))
                self.assertEqual(rt._rtx_level("rvc", rt.decoder_frames), "d")
                self.assertEqual(rt._rtx_level("f0", 11520), "f" if tier == "f" else None)
                rt.paths["vec"] = Path("custom.onnx")
                self.assertIsNone(rt._rtx_level("vec", win.graph_frames))

    def test_g_query_cache_is_scoped_to_exact_content_and_decoder_shapes(self):
        from hybrid.runtime import Runtime

        with patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_VARIANT="torch-rtx-all", clear=True):
            runtime = Runtime("voice.pth", ".", "cuda-all-g")
            runtime._waveform, runtime.decoder_frames = 40, 24960
            vec = runtime.paths["vec"]
            self.assertEqual(runtime._rtx_level("vec", 147840), "g-query")
            self.assertNotEqual(rtx._plan_key("1", "gpu", "vec", 147840, None, False, "g-query"),
                                rtx._plan_key("1", "gpu", "vec", 147840, None, False))
            for path, length, decoder, tail in ((vec, 483840, 24960, 40), (vec, 147840, 26880, 40),
                                                (vec, 147840, 24960, None), (Path("custom"), 147840, 24960, 40)):
                self.assertIsNone(rtx.query_level("cuda-all-g", path, length, decoder, tail))
            for flag in ("VC_HYBRID_G_QUERIES", "VC_HYBRID_RTX_RESIDENT"):
                with patch.dict(os.environ, {flag: "0"}):
                    self.assertIsNone(runtime._rtx_level("vec", 147840))

    def test_unsupported_graph_retries_without_the_transform(self):
        with patch.dict(os.environ, clear=True):
            with patch.object(rtx, "_load_stage", side_effect=[ValueError(), ("old", {})]) as load:
                result, info = rtx.load_stage(None, "rvc", Path("voice"), 24960, 0, 40, "g")
                self.assertEqual((result, info["sampleCropFallback"]), ("old", "ValueError"))
                self.assertFalse(load.call_args.kwargs["fused"])
            with patch.object(rtx, "_load_stage", side_effect=[ValueError(), ("full", {})]) as load:
                result, info = rtx.load_stage(None, "vec", Path("vec"), 147840, 0, None, "g-query")
                self.assertEqual((result, info["residentFallback"]), ("full", "ValueError"))
                self.assertIsNone(load.call_args.args[6])
                self.assertFalse(load.call_args.kwargs["resident"])

    def test_g_cut_stays_outside_interpolation_and_sola(self):
        import numpy as np
        from hybrid.stream import HOP, OVERLAPS, Timeline, Window

        rng = np.random.default_rng(27)
        for overlap in OVERLAPS:
            w = Window(9600, overlap=overlap, fast_waveform=True)
            a, b = Timeline(w, 0, w.waveform), Timeline(w, 0, w.waveform)
            for _ in range(4):
                pcm = rng.integers(-10000, 10000, size=w.block, dtype=np.int16)
                a.push(pcm)
                b.push(pcm)
                out = rng.normal(0, .05, w.waveform * HOP).astype(np.float32)
                dirty = out.copy()
                dirty[:6 * HOP] = 1
                np.testing.assert_array_equal(a.join(out, .5), b.join(dirty, .5))
                np.testing.assert_array_equal(a.tail, b.tail)
                self.assertEqual((a.offset, a.wsola), (b.offset, b.wsola))

    def test_affected_prefix_cannot_reach_rms_sola_or_later_packets(self):
        import numpy as np
        from hybrid.stream import HOP, Timeline, Window, decoder_pcm

        rng = np.random.default_rng(31)
        # A 100 ms overlap spans multiple packets at the smallest block size.
        # Poison the entire worst-case receptive field, not just the zero pad.
        for block in (40, 160, 200, 1000):
            window = Window(block * 48, 3000 * 48, 100 * 48, 2960 * 48)
            for hop in (400, 480):
                a, b = (Timeline(window, 0, window.waveform) for _ in range(2))
                for i in range(6):
                    pcm = rng.integers(-10000, 10000, size=window.block, dtype=np.int16)
                    if i < 2:
                        pcm.fill(0)
                    a.push(pcm)
                    b.push(pcm)
                    wet = rng.standard_normal(window.waveform * hop, dtype=np.float32) * .05
                    dirty = wet.copy()
                    dirty[:(26 if (block, hop) == (200, 480) else 25) * hop] = 1
                    left, right = (decoder_pcm(x, window.waveform) for x in (wet, dirty))
                    self.assertEqual(len(left), window.waveform * HOP)
                    np.testing.assert_array_equal(a.join(left, .5), b.join(right, .5))
                    np.testing.assert_array_equal(a.tail, b.tail)
                    self.assertEqual((a.offset, a.wsola), (b.offset, b.wsola))

    def test_precision_is_part_of_plan_and_runtime_selection(self):
        from hybrid.runtime import Runtime

        def key(name, level):
            return rtx._plan_key("1.8", "card", name, 147840, None, False, level)

        with patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_VARIANT="torch-rtx-all"):
            ultra = Runtime("voice.pth", ".", "cuda-all")
            self.assertEqual(ultra.history, 9960 * 48)
            for name in ("vec", "f0", "rvc"):
                self.assertEqual(ultra._rtx_level(name), "a")
                self.assertNotEqual(key(name, "a"), key(name, None))
            for tier, decoder, pitch in (("e", None, None), ("d", "d", None), ("f", "d", "f"), ("g", "g", "g")):
                runtime = Runtime("voice.pth", ".", "cuda-all-" + tier)
                self.assertIsNone(runtime._rtx_level("vec"))
                self.assertEqual(runtime._rtx_level("rvc"), decoder)
                self.assertEqual(runtime._rtx_level("f0"), pitch)
        self.assertNotEqual(key("rvc", "d"), key("rvc", None))
        self.assertNotEqual(key("f0", "f"), key("f0", None))

    def test_ultra_clears_tf32_and_rejects_an_ignored_flag(self):
        from unittest.mock import Mock
        trt = Mock()
        builder = trt.Builder.return_value
        network = builder.create_network.return_value
        network.num_inputs, network.num_outputs = 0, 1
        network.get_output.return_value.name = "audio"
        config = builder.create_builder_config.return_value
        builder.build_serialized_network.return_value = b"plan"
        args = trt, None, b"graph", {}, "audio"
        rtx._compile(*args)
        config.clear_flag.assert_not_called()
        config.get_flag.return_value = False
        self.assertEqual(rtx._compile(*args, strict=True), b"plan")
        config.clear_flag.assert_called_once_with(trt.BuilderFlag.TF32)
        config.get_flag.return_value = True
        with self.assertRaisesRegex(RuntimeError, "TF32"):
            rtx._compile(*args, strict=True)
        self.assertEqual(builder.build_serialized_network.call_count, 2)

    def test_short_g_plan_never_inherits_long_residual_cuts(self):
        from hybrid.runtime import Runtime
        with patch.dict(os.environ, VC_HYBRID_ACCEL="graph", VC_HYBRID_VARIANT="torch-rtx-all"):
            for name in ("cuda-all-g", "mix-g1e-g1g-g1d"):
                stage = Runtime("voice.pth", ".", name)
                self.assertTrue(stage.fast_waveform)
                self.assertEqual(stage._rtx_level("rvc"), "g")
                self.assertFalse(rtx.trim_residuals(60, stage._rtx_level("rvc")))
            self.assertEqual(Runtime("voice.pth", ".", "mix-g1a-g1a-g1a")._rtx_level("vec"), "a")

    def test_windows_standard_presets(self):
        self.assertFalse(rtx.supported("NVIDIA GeForce GTX 1660", (7, 5)))
        self.assertFalse(rtx.supported("NVIDIA GeForce RTX 2080", (7, 5)))
        self.assertFalse(rtx.supported("NVIDIA A100", (8, 0)))
        self.assertTrue(rtx.supported("NVIDIA GeForce RTX 3060", (8, 6)))
        self.assertTrue(rtx.supported("NVIDIA GeForce RTX Future", (15, 0)))
        self.assertFalse(rtx.supported("NVIDIA GTX Future", (15, 0)))
        self.assertTrue(rtx.supported("NVIDIA RTX 6000 Ada Generation", (8, 9)))
        config = SimpleNamespace(torch_cuda=True, profile="cuda-all-e", device_ids={"rvc": 0})
        slot = SimpleNamespace(metadata={"f0": True, "samplingRate": 48000})
        cuda = SimpleNamespace(get_device_name=lambda i: "NVIDIA GeForce RTX 4090",
                               get_device_capability=lambda i: (8, 9))
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), patch.object(os, "name", "nt"), \
                patch.dict(os.environ, VC_HYBRID_VARIANT="torch-rtx-all", VC_HYBRID_PITCH_BATCH="0",
                           VC_HYBRID_PHASE64="auto"):
            for profile in ("cuda-all-a", "mix-g1e-g2g-g1d", "mix-g1e-g1g-g1d-qf"):
                config.profile = profile
                self.assertFalse(rtx.eligible(config, "auto", slot))
            for profile in ("cuda-all", "cuda-all-e", "cuda-all-d", "cuda-all-f", "cuda-all-g",
                            "mix-g1a-g1a-g1a", "mix-g1e-g1g-g1d", "mix-g1e-g1g-g1d-qg"):
                config.profile = profile
                self.assertTrue(rtx.eligible(config, "auto", slot))
                for runtime in ("torch", "ort", "ov"):
                    self.assertFalse(rtx.eligible(config, runtime, slot))
            slot.metadata["samplingRate"] = 32000
            self.assertFalse(rtx.eligible(config, "auto", slot))
            slot.metadata["samplingRate"] = 40000
            self.assertTrue(rtx.eligible(config, "auto", slot))
            self.assertTrue(rtx.eligible(config, "rtx", slot))
            for key, value in (("VC_HYBRID_PITCH_BATCH", "1"), ("VC_HYBRID_VARIANT", "torch-cuda"),
                               ("VC_HYBRID_PHASE64", "1")):
                with patch.dict(os.environ, {key: value}):
                    self.assertFalse(rtx.eligible(config, "auto", slot))
            config.profile = "mix-g0a-g0a-g0a"
            self.assertFalse(rtx.eligible(config, "auto", slot))

    def test_standby_needs_headroom_and_prefers_current_graphs(self):
        from hybrid.runtime import Runtime
        cuda = SimpleNamespace(mem_get_info=lambda device: (2047 << 20, 8 << 30))
        old = SimpleNamespace(key=("vec", "old"))
        previous = SimpleNamespace(key=("rvc", "same"))
        active = SimpleNamespace(key=previous.key)
        rt = SimpleNamespace(rtx_model=True, _reason=None, device_ids={"rvc": 0},
                             _graphs={"vec": old, "rvc": previous}, torch_cuda=True, _reuse={})
        rt.standby_allowed = lambda: Runtime.standby_allowed(rt)
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)):
            self.assertIsNone(Runtime.standby_graphs(rt))
            cuda.mem_get_info = lambda device: (2048 << 20, 8 << 30)
            saved = Runtime.standby_graphs(rt)
            self.assertFalse(rtx.has_headroom(0, reserve=True))
            with patch.dict(os.environ, VC_HYBRID_RTX_VRAM="off"):
                self.assertIsNone(Runtime.standby_graphs(rt))
            cuda.mem_get_info = lambda device: (4096 << 20, 64 << 30)
            self.assertFalse(rtx.has_headroom(0))
        source = SimpleNamespace(torch_cuda=True, _reason=None, _graphs={"rvc": active}, _sessions={},
                                 _offer_fronts=lambda reuse: None)
        Runtime.reuse_from(rt, source, saved)
        self.assertIs(rt._reuse[old.key], old)
        self.assertIs(rt._reuse[previous.key], active)

    def test_ram_only_cache_is_bounded_and_never_updates_disk(self):
        # Exercise the byte budget without allocating hundreds of MiB.
        class Plan:
            def __init__(self, mib):
                self.size = mib << 20

            def __len__(self):
                return self.size

        with TemporaryDirectory() as folder, patch.dict(rtx._ram, clear=True), \
                patch.dict(os.environ, VC_HYBRID_RTX_RAM="1", VC_HYBRID_RTX_RAM_MIB="256",
                           VC_HYBRID_RTX_DISK="0"):
            a, b, c = (Path(folder) / k for k in "abc")
            first = Plan(128)
            rtx._store(a, first)
            rtx._store(b, Plan(128))
            self.assertIs(rtx._read(a), first)
            rtx._store(c, Plan(257))
            self.assertIsNone(rtx._read(c))
            self.assertEqual(list(rtx._ram), [b, a])
            rtx._store(c, Plan(128))
            self.assertIsNone(rtx._read(b))
            self.assertEqual(list(rtx._ram), [a, c])
            self.assertFalse(list(Path(folder).iterdir()))
            for raw, limit in (("4096", 4096), ("65536", 65536), ("255", 2048),
                               ("65537", 2048), ("", 2048), ("2e3", 2048)):
                with self.subTest(raw=raw), patch.dict(os.environ, VC_HYBRID_RTX_RAM_MIB=raw):
                    exact = Plan(limit)
                    rtx._store(a, exact)
                    self.assertIs(rtx._read(a), exact)
                    self.assertEqual(list(rtx._ram), [a])
                    rtx._store(c, Plan(limit + 1))
                    self.assertIsNone(rtx._read(c))
            with patch.dict(os.environ, VC_HYBRID_RTX_RAM="0"):
                self.assertIsNone(rtx._read(a))
                rtx._store(b, b"off")
            self.assertIsNone(rtx._read(b))
            with patch.dict(os.environ, VC_HYBRID_RTX_DISK="1"):
                rtx._store(a, b"old")
                self.assertTrue(a.is_file())
            rtx._ram.clear()
            self.assertIsNone(rtx._read(a))

    def test_corrupt_cache_is_ignored(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / ("1" * 64 + ".rtx")
            self.assertIsNone(rtx._read(path))
            rtx._store(path, b"example")
            os.utime(path, (100, 100))
            self.assertEqual(rtx._read(path), b"example")
            self.assertGreater(path.stat().st_mtime, 100)
            path.write_bytes(path.read_bytes()[:-1])
            os.utime(path, (100, 100))
            self.assertIsNone(rtx._read(path))
            self.assertEqual(path.stat().st_mtime, 100)

    def test_shared_explicit_torch_is_separate(self):
        base = SimpleNamespace(profile="cuda-all-e", effective="torch", preference="auto",
                               _key_for=lambda slot: None, policy=SimpleNamespace(
                                   enabled=True, compatible=lambda *a, **kw: "torch"))
        transport = SimpleNamespace(runtime=base)
        with patch.dict(os.environ, VC_HYBRID_VARIANT="torch-rtx-cuda"):
            for profile in ("cuda-all", "cuda-all-e", "cuda-all-d", "cuda-all-f", "cuda-all-g",
                            "mix-g1a-g1a-g1a", "mix-g1e-g1g-g1d", "mix-g1e-g1g-g1d-qg"):
                base.profile = profile
                self.assertEqual(Transport.route_id(transport, None, base.profile, "auto"), base.profile)
                self.assertEqual(Transport.route_id(transport, None, base.profile, "torch"), "torch:" + base.profile)
            self.assertEqual(policy.RUNTIMES["torch-rtx-all"], policy.RUNTIMES["torch-all"])
