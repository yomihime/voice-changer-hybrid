"""The opt-in CUDA worker must start and advertise PTH without ORT."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hybrid import policy, precision, runtime
from hybrid.hybrid_worker import Runtime
from hybrid.tests.test_worker_fixture import Engine, Options


class TorchCUDA(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, dict(
            VC_HYBRID_POLICY="333", VC_HYBRID_VARIANT="torch-cuda",
            VC_HYBRID_ACCEL="graph", VC_HYBRID_PREFER_QUALITY="1"), clear=True))
        self.enterContext(patch.dict(sys.modules, {"onnxruntime": None, "openvino": None, "torch": object()}))
        self.cards = self.enterContext(patch.object(policy, "torch_devices", return_value=[
            dict(id=0, name="A"), dict(id=1, name="B")]))
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_blas_default_is_limited_to_torch_graph_workers(self):
        from hybrid.hybrid_worker import configure_cuda_workspace
        for overrides in (dict(VC_HYBRID_ACCEL="off"), dict(VC_HYBRID_VARIANT="cuda-only"),
                          dict(VC_HYBRID_RUNTIMES="ov,ort")):
            with patch.dict(os.environ, overrides):
                configure_cuda_workspace()
                self.assertNotIn("CUBLAS_WORKSPACE_CONFIG", os.environ)
        with patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8"):
            configure_cuda_workspace()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        configure_cuda_workspace()
        self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":1024:1")

    def test_only_explicit_cuda_graph(self):
        self.assertEqual(policy.installed_runtimes(), ("torch",))
        p = policy.Policy("cuda-all")
        self.assertEqual(set(p.profiles), {"cuda-all", *policy.PRECISION})
        self.assertEqual(policy.beatrice_profiles(p), ())
        self.cards.return_value = []
        with self.assertRaises(ValueError):
            policy.Policy("cuda-all")
        for key, value in (("VC_HYBRID_POLICY", "113"), ("VC_HYBRID_ACCEL", "off")):
            self.cards.return_value = [dict(id=0, name="GPU")]
            with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                policy.Policy("cuda-all")

    def test_original_model_and_unsupported_slot(self):
        for i, suffix in enumerate(("pth", "onnx")):
            directory = self.data / "model_dir" / str(i)
            directory.mkdir(parents=True)
            model = directory / ("voice." + suffix)
            model.write_bytes(b"fixture")
            params = dict(voiceChangerType="RVC", modelFile=model.name, isONNX=bool(i),
                          version="v2", samplingRate=48000, f0=True, slotIndex=i)
            (directory / "params.json").write_text(json.dumps(params))
        with patch("hybrid.catalog.materialize", side_effect=AssertionError("unexpected export")):
            rt = Runtime(self.data, self.data, "cuda-all", 0, Engine, Options)
            self.addCleanup(rt.close)
            self.assertEqual(rt.engine.model.suffix, ".pth")
            self.assertEqual(rt.profile, "cuda-all-e")
            self.assertTrue(rt.info["clientCapabilities"]["hybridMultiBlockFade"])
            self.assertEqual(rt.capabilities["modelFormats"], {"RVC": ["pth"]})
            self.assertEqual([s["slotIndex"] for s in rt.unavailable], [1])
            self.assertTrue(rt.allows_profile("mix-g1e-g1f-g1d"))
            self.assertFalse(rt.allows_profile("mix-g1a-o-g1a"))
            self.assertTrue(rt.policy.permits(rt, rt.profile, shared=True))
            self.assertFalse(rt.status.get("shared_capacity"))  # fixture has no shareable decoder

    def test_no_silent_fallback(self):
        for profile in ("cpu", "ort", "mix-g0a-o-g0a"):
            with self.assertRaises(ValueError):
                runtime.Runtime("voice.pth", ".", profile)
        with self.assertRaises(ValueError):
            runtime.Runtime("voice.pth", ".", "cuda-all", fallback="cpu")

    def test_front_identity_for_exclusive_switches(self):
        path = Path(__file__)
        def identity(profile, stage="vec", size=147840):
            return runtime.Runtime(path, ".", profile)._key(stage, path, size)

        self.assertEqual(identity("cuda-all-e"), identity("cuda-all-d"))
        self.assertNotEqual(identity("cuda-all-e"), identity("cuda-all"))
        self.assertNotEqual(identity("cuda-all-e"), identity("cuda-all-e", size=82560))
        self.assertNotEqual(identity("cuda-all-e"), identity("mix-g1e-g1a-g1a"))
        self.assertNotEqual(identity("cuda-all-d", "f0"), identity("cuda-all-f", "f0"))
        self.assertNotEqual(identity("cuda-all-d", "rvc"), identity("cuda-all-e", "rvc"))

    def test_reuse_front_weights_across_shapes_without_reusing_replay(self):
        def stage(api, name, path, frames, *args, previous=None, **kwargs):
            run = Mock()
            run.front = previous if previous is not None else object()
            return run, dict(runtime="pytorch", acceleration="graph", inputs={"audio": [1, frames]})

        fake = Mock()
        fake.load_stage.side_effect = stage
        self.enterContext(patch("hybrid.torch_backend", fake, create=True))
        self.enterContext(patch.dict(sys.modules, torch=Mock()))
        path = self.data / "voice.pth"
        for file in runtime.model_paths(path, self.data).values():
            file.write_bytes(b"fixture")

        def make(profile, length, source=None):
            rt = runtime.Runtime(path, self.data, profile)
            self.addCleanup(rt.close)
            if source:
                rt.reuse_from(source, None)
            rt.configure(length)
            return rt

        short, long = sorted(runtime.GRAPH_FRAMES)[-2:]
        source = make("cuda-all-e", short)
        other = make("cuda-all-e", long, source)
        for name in ("vec", "f0"):
            self.assertIsNot(other._sessions[name], source._sessions[name])
            self.assertIs(other._sessions[name].front, source._sessions[name].front)
        weights = source._sessions["vec"].front
        source.close()
        other.configure(short)
        self.assertIs(other._sessions["vec"].front, weights)
        for profile in ("cuda-all", "mix-g1e-g1a-g1a"):
            self.assertIsNot(make(profile, long, other)._sessions["vec"].front, weights)
        other.paths["vec"].write_bytes(b"different file")
        self.assertIsNot(make("cuda-all-e", long, other)._sessions["vec"].front, weights)

    def test_fast_waveform_only_for_same_card_torch_g(self):
        for profile in ("cuda-all-g", "mix-g1e-g1g-g1d", "mix-g1e-g1g-g1d-qg"):
            self.assertTrue(runtime.Runtime("voice.pth", ".", profile).fast_waveform)
        for profile in ("cuda-all", "cuda-all-e", "cuda-all-d", "cuda-all-f",
                        "mix-g0e-g1g-g0d", "mix-g0e-g0g-g0d-qf", "mix-g0a-g0g-g0a"):
            self.assertFalse(runtime.Runtime("voice.pth", ".", profile).fast_waveform)
        with patch.dict(os.environ, VC_HYBRID_VARIANT="ort-only"):
            self.assertFalse(runtime.Runtime("voice.onnx", ".", "cuda-all-g").fast_waveform)

    def test_pitch_precision_and_graph_reuse(self):
        path = Path(__file__)
        def pitch(profile):
            rt = runtime.Runtime(path, ".", profile)
            return rt._precision("f0"), rt._torch_strict("f0"), rt._key("f0", path, 26880)

        quality = pitch("cuda-all-e")
        self.assertEqual(quality, pitch("cuda-all-d"))
        self.assertEqual(quality[:2], ("f", True))
        self.assertEqual(pitch("cuda-all"), quality)
        self.assertEqual(pitch("cuda-all-f")[:2], ("f", False))
        self.assertNotEqual(quality[2], pitch("cuda-all-f")[2])
        self.assertEqual(pitch("mix-g0e-g0a-g0a")[:2], (None, False))
        with patch.dict(os.environ, VC_HYBRID_TORCH_RMVPE="0"):
            self.assertEqual(pitch("cuda-all-e")[:2], (None, False))
            self.assertNotEqual(quality[2], pitch("cuda-all-e")[2])

    def test_a_waveform_precision_and_graph_identity(self):
        path = Path(__file__)
        def route(profile):
            return runtime.Runtime(path, ".", profile)
        for profile in ("cuda-all", "mix-g1a-g1a-g1a", "mix-g1a-g1a-g1a-qa"):
            a = route(profile)
            self.assertTrue(a.waveform_tf32)
            self.assertTrue(a.mixed_pitch)
            self.assertTrue(all(a._torch_strict(s) for s in ("vec", "f0", "rvc")))
            with patch.dict(os.environ, VC_HYBRID_A_STRICT="1"):
                strict = route(profile)
                self.assertFalse(strict.waveform_tf32)
                self.assertFalse(strict.mixed_pitch)
                for s in ("vec", "f0", "rvc"):
                    self.assertEqual(a._key(s, path, 9600) == strict._key(s, path, 9600), s == "vec")
        for variable in ("VC_HYBRID_A_STRICT", "VC_HYBRID_A_UNFOLD"):
            with patch.dict(os.environ, {variable: "1"}):
                self.assertFalse(route("cuda-all").waveform_tf32)
        for profile in ("mix-g0a-g0a-g0a", "mix-g1a-g0a-g1a", "mix-g1a-g1a-g1a-qe"):
            rt = route(profile)
            self.assertFalse(rt.waveform_tf32)
            self.assertFalse(rt.mixed_pitch)
        with patch.dict(os.environ, VC_HYBRID_TORCH_RMVPE="0"):
            self.assertTrue(route("cuda-all").waveform_tf32)
            self.assertFalse(route("cuda-all").mixed_pitch)
        with patch.dict(os.environ, VC_HYBRID_DECODER_TF32="0"):
            self.assertFalse(route("cuda-all").waveform_tf32)
            self.assertTrue(route("cuda-all").mixed_pitch)
        with patch.dict(os.environ, VC_HYBRID_VARIANT="ort-only"):
            self.assertFalse(route("cuda-all").waveform_tf32)
            self.assertFalse(route("cuda-all").mixed_pitch)

    def test_pitch_graph_does_not_change_native_route_readback(self):
        backend = Mock()
        backend.load_stage.side_effect = lambda *args, **kw: (
            Mock(), dict(graphPrecision=args[4] or "a", device="CUDA"))
        with patch("hybrid.torch_backend", backend, create=True):
            for tier, route, graph in (("e", "a", "f"), ("d", "a", "f"),
                                       ("f", "f", "f"), ("g", "g", "g")):
                rt = runtime.Runtime("voice.pth", ".", "cuda-all-" + tier)
                rt.paths["f0"] = Path(__file__)
                rt.pitch_frames = 26880
                rt._load(147840, {"f0": "CUDA"})
                stage = rt.info()["stages"]["f0"]
                self.assertEqual((stage["precision"], stage["graphPrecision"]), (route, graph))

    def test_torch_features_require_same_gpu_and_decoder_shape(self):
        for profile in ("cuda-all-e", "mix-g1e-g1a-g0a"):
            rt = runtime.Runtime("voice.pth", ".", profile)
            audio = np.zeros((1, 52960), np.float32)
            vec = Mock(device_features=True)
            rt._sessions.update(vec=vec, rvc=Mock())
            rt._stages.update(vec=dict(inputs={"audio": list(audio.shape)}, runs=0),
                              rvc=dict(inputs={"feats": [1, 316, 768]}))
            with patch.dict(os.environ, VC_HYBRID_TORCH_FEATURES="0"):
                self.assertIsNone(rt.gpu_features(audio))
            if profile.startswith("mix-"):
                self.assertIsNone(rt.gpu_features(audio))
                vec.assert_not_called()
                continue
            with self.assertRaises(ValueError):
                rt.gpu_features(audio.astype(np.float64))
            self.assertIs(rt.gpu_features(audio), vec.return_value)
            vec.assert_called_once_with({"audio": audio}, feature_frames=316)
            self.assertEqual(rt._stages["vec"]["runs"], 1)

    def test_dual_selection_and_failure_is_atomic(self):
        os.environ.update(VC_HYBRID_VARIANT="torch-ort")
        self.enterContext(patch.dict(sys.modules, {"onnxruntime": object()}))
        self.enterContext(patch.object(policy, "cuda_available", return_value=True))
        self.enterContext(patch.object(precision, "supports_decoder", return_value=True))
        for i, name in enumerate(("voice.pth", "voice.onnx", "bad.onnx")):
            folder = self.data / "model_dir" / str(i)
            folder.mkdir(parents=True)
            (folder / name).write_bytes(b"fixture")
            params = dict(voiceChangerType="RVC", modelFile=name, isONNX=bool(i),
                          version="v2", samplingRate=48000, f0=True, slotIndex=i)
            (folder / "params.json").write_text(json.dumps(params))
        rt = Runtime(self.data, self.data, "cuda-all", 0, Engine, Options)
        self.addCleanup(rt.close)
        self.assertEqual(rt.effective, "torch")
        self.assertEqual(rt.info["modelSlots"][0]["runtimes"], ["torch", "ort"])
        self.assertEqual(rt.info["modelSlots"][1]["runtimes"], ["ort"])
        self.assertEqual(rt.info["pipelineInfo"]["inference"]["cudaRuntimes"], ["torch", "ort"])
        self.assertTrue(rt.info["pipelineInfo"]["inference"]["autoQuality"])
        rt.update("hybridProfile", "auto:cuda-all-e")
        self.assertFalse(rt.info["pipelineInfo"]["inference"]["autoQuality"])
        rt.update("hybridProfile", "torch:cuda-all-d")
        with self.assertRaises(ValueError):
            rt.update("modelSlotIndex", "1")
        self.assertEqual((rt.slot, rt.preference), (0, "torch"))
        with patch.object(precision, "supports_decoder", return_value=False):
            with self.assertRaisesRegex(ValueError, "Unsupported decoder"):
                rt.create_route("cuda-all-e", preference="ort", slot=1)
        rt.update("modelSlotIndex", "auto:1")
        self.assertEqual(rt.effective, "ort")
        engine = rt.engine
        with self.assertRaises(RuntimeError):
            rt.update("modelSlotIndex", "2")
        self.assertIs(rt.engine, engine)
        self.assertFalse(engine.closed)
        self.assertEqual(rt.info["pipelineInfo"]["inference"]["runtime"], "ort")
        for pin in ("torch", "ov", "mixed", "", "torch:ort"):
            with self.assertRaises(ValueError):
                rt.update("hybridRuntime", pin)
        self.assertEqual(rt.preference, "auto")
        rt.update("modelSlotIndex", "0")
        self.assertEqual(rt.effective, "torch")
        self.assertFalse(list(self.data.rglob("*.hybrid.onnx")))
        rt.update("modelSlotIndex", "torch:recommended:0")
        self.assertTrue(rt.info["pipelineInfo"]["inference"]["autoQuality"])
        self.assertEqual(rt.profile, "cuda-all-e")

    def test_fixed_profile_never_bypasses_permissions(self):
        from types import SimpleNamespace
        del os.environ["VC_HYBRID_POLICY"]
        os.environ.update(VC_HYBRID_VARIANT="torch-all", VC_HYBRID_RUNTIMES="torch,ov")
        self.enterContext(patch.dict(sys.modules, {"openvino": object(), "onnxruntime": object()}))
        p = policy.Policy("cuda-all")
        self.assertEqual(p.mask, "222")
        self.assertFalse(p.enabled)
        self.assertEqual(policy.beatrice_profiles(p), ())
        with self.assertRaises(ValueError):
            p.compatible(SimpleNamespace(checkpoint=None), "cuda-all")
        with self.assertRaises(ValueError):
            p.compatible(SimpleNamespace(checkpoint=None), "cuda-all", "ort")

    def test_ov_only_voice_and_explicit_slot(self):
        os.environ.update(VC_HYBRID_VARIANT="torch-ov")
        self.enterContext(patch.dict(sys.modules, {"openvino": object()}))
        folder = self.data / "model_dir/3"
        folder.mkdir(parents=True)
        (folder / "v.onnx").write_bytes(b"voice")
        (folder / "params.json").write_text(json.dumps(dict(
            voiceChangerType="RVC", modelFile="v.onnx", isONNX=True,
            version="v2", samplingRate=48000, f0=True, slotIndex=3)))
        rt = Runtime(self.data, self.data, "cuda-all", None, Engine, Options)
        self.addCleanup(rt.close)
        self.assertEqual((rt.slot, rt.profile, rt.effective), (3, "cpu", "ov"))
        with self.assertRaises(ValueError):
            rt.update("modelSlotIndex", "auto:cuda-all:3")
        self.assertEqual(rt.slot, 3)
        rt.update("modelSlotIndex", "ov:cpu:3")
        self.assertEqual(rt.preference, "ov")

    def test_permission_intersection(self):
        os.environ.update(VC_HYBRID_VARIANT="torch-all", VC_HYBRID_RUNTIMES="torch,ov")
        self.enterContext(patch.dict(sys.modules, {"openvino": object(), "onnxruntime": object()}))
        p = policy.Policy("cuda-all")
        self.assertEqual(p.runtimes, ("torch", "ov"))
        self.assertEqual(policy.beatrice_profiles(p), ("cpu",))
        self.assertNotIn("cuda-vec", p.profiles)
        self.assertNotIn("ort", p.profiles)
        for invalid in ("", "invalid", "torch,torch"):
            with patch.dict(os.environ, VC_HYBRID_RUNTIMES=invalid), self.assertRaises(ValueError):
                policy.Policy("cuda-all")

    def test_shared_graph_and_lane_history(self):
        from hybrid import engine
        from hybrid.transport import Transport
        from starlette.datastructures import Headers
        from hybrid.tests.test_shared import compile_graph

        def stage(api, name, path, frames, *args, **kwargs):
            run, info = compile_graph(None, name, path, frames, "CUDA")
            def replay(feed):
                return run(feed)
            replay.front = object()
            return replay, dict(info, runtime="pytorch", acceleration="graph")

        # Separate model generations must not share their decoder. Captured
        # front ends may be shared, while audio and pitch histories may not.
        fake = Mock()
        fake.load_stage.side_effect = stage
        self.enterContext(patch("hybrid.torch_backend", fake, create=True))
        self.enterContext(patch.dict(sys.modules, torch=Mock()))
        for i in range(2):
            folder = self.data / "model_dir" / str(i)
            folder.mkdir(parents=True)
            for path in runtime.model_paths(folder / "voice.pth", self.data).values():
                path.write_bytes(b"fixture")
            (folder / "params.json").write_text(json.dumps(dict(
                voiceChangerType="RVC", modelFile="voice.pth", isONNX=False,
                version="v2", samplingRate=48000, f0=True, slotIndex=i)))
        rt = Runtime(self.data, self.data, "cuda-all", 0, engine.Engine, engine.Options)
        app = Transport(rt, "secret")
        self.addCleanup(app.close)
        self.assertEqual(rt.status.get("shared_capacity"), 5)
        self.assertEqual(rt.info["pipelineInfo"]["inference"]["sharedRuntimes"], ["torch"])
        self.assertEqual(app.session(("0", 1, "a"*32), True, preference="ort").status_code, 409)
        for i in range(2):
            resp = app.session((str(i), i+2, str(i)*32), True, preference="torch")
            self.assertEqual(resp.status_code, 200, resp.body)
        a, b = [s.runtime for s in app.lanes.values()]
        self.assertIs(a.engine.decoder(), b.engine.decoder())
        self.assertEqual(fake.load_stage.call_count, 3)
        a.process(np.full(9600, 3000, np.int16))
        self.assertEqual(b.count, 0)
        self.assertIsNot(a.engine.timeline, b.engine.timeline)
        app.retire("0")
        b.update("modelSlotIndex", "1")
        self.assertEqual(fake.load_stage.call_count, 4)
        self.assertNotEqual(rt.engine.decoder().key, b.engine.decoder().key)
        self.assertEqual(b.engine.runtime.paths["rvc"].suffix, ".pth")
        with patch.object(b.engine, "process", side_effect=RuntimeError("failed first frame")):
            self.assertEqual(b.process(np.full(9600, 8000, np.int16)), bytes(19200))
        self.assertEqual((b.slot, b.switch_state), (0, "failed"))
        self.assertFalse(b.engine.closed)
        app.retire("1")
        with patch.object(app, "pool_status", return_value={"reason": "shared_vram"}):
            denied = app.change(Headers({"x-vcc-writer": "10", "x-vcc-lease": "c"*32}),
                                ("modelSlotIndex", "torch:cuda-all-e:1"))
        self.assertEqual(denied.status_code, 409)
        self.assertEqual(rt.slot, 0)
