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

    def test_pipeline_scope_and_opt_out(self):
        with patch.dict(os.environ, VC_HYBRID_RTX_PIPELINE="1", VC_HYBRID_RTX_FEATURES="1",
                        VC_HYBRID_PARALLEL_FRONT="1"):
            self.assertTrue(rtx.pipeline_enabled(60))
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
        self.assertTrue(rt._parallel_lanes())
        decoder.workspace = object()
        self.assertFalse(rt._parallel_lanes())
        decoder.workspace = vec.workspace
        del sibling
        self.assertFalse(rt._parallel_lanes())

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
            for tier, decoder, pitch in (("e", None, None), ("d", "d", None), ("f", "d", "f")):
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

    def test_windows_standard_presets(self):
        self.assertFalse(rtx.supported("NVIDIA GeForce GTX 1660", (7, 5)))
        self.assertFalse(rtx.supported("NVIDIA GeForce RTX 2080", (7, 5)))
        self.assertFalse(rtx.supported("NVIDIA A100", (8, 0)))
        self.assertTrue(rtx.supported("NVIDIA GeForce RTX 3060", (8, 6)))
        self.assertTrue(rtx.supported("NVIDIA RTX 6000 Ada Generation", (8, 9)))
        config = SimpleNamespace(torch_cuda=True, profile="cuda-all-e", device_ids={"rvc": 0})
        slot = SimpleNamespace(metadata={"f0": True, "samplingRate": 48000})
        cuda = SimpleNamespace(get_device_name=lambda i: "NVIDIA GeForce RTX 4090",
                               get_device_capability=lambda i: (8, 9))
        with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), patch.object(os, "name", "nt"), \
                patch.dict(os.environ, VC_HYBRID_VARIANT="torch-rtx-all", VC_HYBRID_PITCH_BATCH="0",
                           VC_HYBRID_PHASE64="auto"):
            for tier in "ag":
                config.profile = "cuda-all-" + tier
                self.assertFalse(rtx.eligible(config, "auto", slot))
            for profile in ("cuda-all", "cuda-all-e", "cuda-all-d", "cuda-all-f"):
                config.profile = profile
                self.assertTrue(rtx.eligible(config, "auto", slot))
                for runtime in ("torch", "ort", "ov"):
                    self.assertFalse(rtx.eligible(config, runtime, slot))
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
            for profile in ("cuda-all", "cuda-all-e", "cuda-all-d", "cuda-all-f"):
                base.profile = profile
                self.assertEqual(Transport.route_id(transport, None, base.profile, "auto"), base.profile)
                self.assertEqual(Transport.route_id(transport, None, base.profile, "torch"), "torch:" + base.profile)
            self.assertEqual(policy.RUNTIMES["torch-rtx-all"], policy.RUNTIMES["torch-all"])
