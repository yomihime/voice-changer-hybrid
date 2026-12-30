"""Simulate two CUDA ordinals, ORT sessions and graph-owner threads without a GPU."""

import ctypes
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hybrid import cuda_binding, precision, runtime
from hybrid.engine import Engine


CUDA, CPU = "CUDAExecutionProvider", "CPUExecutionProvider"
PORTS = {"vec": {"audio"}, "f0": {"waveform", "threshold"},
         "rvc": {"feats", "pitch", "pitchf", "sid", "p_len", "noise", "excitation", "phase"}}


class Devices(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("content_vec_500", "rmvpe", "voice", "other"):
            (self.root / (name + ".onnx")).write_bytes(b"fixture")
        self.enterContext(patch.dict(os.environ, VC_HYBRID_POLICY="333", VC_HYBRID_ACCEL="graph",
                                     HYBRID_CUDA_DLL_DIR=""))
        self.local = threading.local()
        self.dll = Mock()
        self.dll.cudaGetDevice.side_effect = self.get_device
        self.dll.cudaSetDevice.side_effect = self.set_device
        self.dll.cudaMemcpy2D.side_effect = self.copy
        self.dll.cudaStreamSynchronize.return_value = 0
        self.copies = []
        self.ort = Mock()
        self.ort.__version__ = "test"
        self.ort.get_available_providers.return_value = [CUDA, CPU]
        self.ort.InferenceSession.side_effect = self.session
        self.ort.OrtValue.ortvalue_from_shape_and_type.side_effect = self.tensor
        self.enterContext(patch.dict(sys.modules, onnxruntime=self.ort, openvino=Mock()))
        self.enterContext(patch.object(runtime, "_openvino", side_effect=self.openvino))
        self.stateless = self.enterContext(patch.object(runtime, "_ort_source", side_effect=lambda _, p: (p, True)))
        self.enterContext(patch.object(cuda_binding, "cuda_runtime", return_value=self.dll))
        self.specialize = self.enterContext(patch.object(cuda_binding, "specialize",
                                              side_effect=lambda path, *args: (str(path), False)))
        self.convert = self.enterContext(patch.object(
            precision, "convert", side_effect=lambda data, *args, double_phase=False: data))

    def current(self):
        return getattr(self.local, "ordinal", 0)

    def get_device(self, ptr):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = self.current()
        return 0

    def set_device(self, ordinal):
        self.local.ordinal = ordinal
        return 0

    def copy(self, *args):
        self.copies.append((threading.get_ident(), self.current()))
        return 0

    def tensor(self, shape, dtype, device, ordinal):
        self.assertEqual((device, self.current()), ("cuda", ordinal))
        tensor = Mock()
        tensor.shape.return_value = shape
        tensor.data_ptr.return_value = id(tensor)
        tensor.device_name.return_value = device
        tensor.data_type.return_value = "tensor(int64)" if dtype == np.int64 else "tensor(float)"
        tensor.numpy.return_value = np.zeros(shape, dtype)
        return tensor

    @staticmethod
    def openvino(core, name, path, frames, device):
        return runtime._Request(Mock()), dict(device=device, runtime="openvino", stateless=True,
                                             inputs=runtime.input_shapes(name, frames, PORTS[name]))

    def session(self, source, *, sess_options, providers):
        name = {"content_vec_500": "vec", "rmvpe": "f0"}.get(Path(source).stem, "rvc")
        session = Mock()
        session.get_modelmeta.return_value.custom_metadata_map = {"metadata": '{"samplingRate":48000}'}
        session.get_inputs.return_value = [SimpleNamespace(name=p, type="tensor(float)") for p in PORTS[name]]
        session.get_outputs.return_value = [SimpleNamespace(name=runtime.OUTPUTS[name], type="tensor(float)")]
        if providers == [CPU]:
            session.get_providers.return_value = [CPU]
            return session
        (provider, options), cpu = providers
        self.assertEqual((provider, cpu), (CUDA, CPU))
        ordinal = int(options["device_id"])
        self.assertEqual(self.current(), ordinal)
        session.get_providers.return_value = [CUDA, CPU]
        session.get_provider_options.return_value = {CUDA: options}
        session.get_provider_graph_assignment_info.return_value = [SimpleNamespace(ep_name=CUDA, get_nodes=lambda: [1])]
        session.run_with_iobinding.side_effect = lambda _: self.assertEqual(self.current(), ordinal)
        def run(output, feed):
            self.assertEqual(self.current(), ordinal)
            return [np.ones(1, np.float32)]
        session.run.side_effect = run
        return session

    def load(self, profile, source=None):
        rt = runtime.Runtime(self.root / "voice.onnx", self.root, profile)
        self.addCleanup(rt.close)
        if source:
            rt.reuse_from(source, None)
        rt.configure(9600)
        return rt

    def test_ultra_decoder_math_isolated_across_profiles_and_cards(self):
        with patch.dict(os.environ, VC_HYBRID_PHASE64="0"):
            os.environ.pop("VC_HYBRID_DECODER_TF32", None)
            ultra = self.load("cuda-all")
            self.assertEqual([s["disableTF32"] for s in ultra.info()["stages"].values()],
                             [False, False, True])
            quality = self.load("cuda-all-e", ultra)
            self.assertFalse(quality.info()["stages"]["rvc"]["reused"])
            self.assertFalse(quality.info()["stages"]["rvc"]["disableTF32"])
            second = self.load("mix-g1a-g1a-g1a")
            self.assertTrue(second.info()["stages"]["rvc"]["disableTF32"])
            mixed = self.load("mix-g0a-g1a-g1a", second)
            self.assertFalse(mixed.info()["stages"]["rvc"]["disableTF32"])
            self.assertFalse(mixed.info()["stages"]["rvc"]["reused"])
            os.environ["VC_HYBRID_DECODER_TF32"] = "1"
            override = self.load("cuda-all", ultra)
            self.assertFalse(override.info()["stages"]["rvc"]["disableTF32"])
            self.assertFalse(override.info()["stages"]["rvc"]["reused"])

    def test_cross_card_uses_host_features_and_same_card_keeps_local_copies(self):
        for profile, local in (("mix-g1e-g0f-g0d", False), ("mix-g1e-g0g-g1d", True)):
            with self.subTest(profile=profile):
                rt = self.load(profile)
                engine = Engine(None, None, runtime=rt)
                engine.process(np.zeros(9600, np.int16))
                self.assertEqual(engine.info()["stream"]["gpuFeatures"], local)
                self.assertEqual(self.current(), 0)
                if local:
                    self.assertEqual([d for _, d in self.copies], [1, 1, 1])
                    self.assertEqual(len({tid for tid, _ in self.copies}), 2)
                    self.assertNotIn(threading.get_ident(), [tid for tid, _ in self.copies])
                    self.assertEqual(rt._features.device_id, 1)
                    child = engine.fork()
                    self.addCleanup(child.close)
                    child.process(np.zeros(9600, np.int16))
                    self.assertIsNot(rt._features, child.runtime._features)
                else:
                    self.assertFalse(self.copies)
                    self.assertIsNone(rt._features)
                    dest = rt._sessions["rvc"].inputs["feats"]
                    self.assertIsInstance(dest.update_inplace.call_args.args[0], np.ndarray)

    def test_plain_static_and_bound_use_the_selected_device_on_each_run(self):
        for mode in ("off", "static", "bound"):
            with self.subTest(mode=mode), patch.dict(os.environ, VC_HYBRID_ACCEL=mode):
                rt = self.load("mix-g1a-c-g0a")
                self.assertEqual(rt.info()["stages"]["vec"]["acceleration"], mode)
                child = rt.fork()
                self.addCleanup(child.close)
                child.run("vec", {"audio": np.zeros((1, 6880), np.float32)})
                self.assertEqual(self.current(), 0)
                self.set_device(1)
                feed = {key: np.zeros(shape, np.int64 if key in ("pitch", "p_len", "sid") else np.float32)
                        for key, shape in rt.info()["stages"]["rvc"]["inputs"].items()}
                child.run("rvc", feed)
                self.assertEqual(self.current(), 1)
                self.set_device(0)

    def test_cropped_device_copy_uses_trailing_units_and_shared_decoder_shape(self):
        from hybrid.stream import Window
        rt = self.load("mix-g1a-g1a-g1a")
        win = Window(9600)
        rt.configure(win.graph_frames, win.decoder_graph_frames)
        for lane in (rt, rt.fork()):
            if lane is not rt:
                self.addCleanup(lane.close)
            self.dll.cudaMemcpy2D.reset_mock()
            feat = lane.gpu_features(np.zeros((1, win.full * 160), np.float32))
            self.assertEqual(feat.shape, (1, 60, 768))
            self.assertEqual(lane.info()["stages"]["rvc"]["inputs"]["feats"], [1, 60, 768])
            src = lane._sessions["vec"].result.data_ptr()
            calls = self.dll.cudaMemcpy2D.call_args_list
            self.assertEqual(len(calls), 2)
            for i, call in enumerate(calls):
                self.assertEqual(call.args[2], src + (134 + i) * 768 * 4)
                self.assertEqual(call.args[5], 30)

    def test_pitch_graph_has_private_buffers_and_only_returns_statistics(self):
        from hybrid.engine import Options
        from hybrid.stream import Window

        # Advertise the extra conditioning ports but keep the mock device local.
        def session(*args, **kwargs):
            result = self.session(*args, **kwargs)
            if result.get_outputs()[0].name == "pitchf":
                result.get_inputs.return_value.append(SimpleNamespace(name="vc_f0_control", type="tensor(float)"))
                result.get_inputs.return_value.append(SimpleNamespace(name="vc_f0_history", type="tensor(float)",
                                                                      shape=[1, 996]))
            return result

        self.ort.InferenceSession.side_effect = session
        rt = self.load("mix-g1a-g1a-g1a")
        engine = Engine(None, None, runtime=rt)
        self.addCleanup(engine.close)
        pcm = np.zeros(9600, np.int16)
        engine.process(pcm)
        bound = rt._sessions["f0"]
        self.assertTrue(engine.last["gpuPitch"])
        self.assertEqual(rt.pitch_frames, Window(len(pcm)).pitch_graph_frames)
        bound.result.numpy.reset_mock()
        child = engine.fork()
        self.addCleanup(child.close)
        child.process(pcm, Options(pitch=-12))
        self.assertTrue(child.last["gpuPitch"])
        self.assertIs(child.runtime._sessions["f0"], bound)
        self.assertIsNot(rt._pitch[1], child.runtime._pitch[1])
        np.testing.assert_array_equal(rt._pitch[1].control[0], 1.)
        np.testing.assert_array_equal(child.runtime._pitch[1].control[0], .5)
        self.assertIsNot(rt._pitch[1].history.tensor, child.runtime._pitch[1].history.tensor)
        self.assertEqual(engine.last["decoderHistoryMs"], 2960)
        np.testing.assert_array_equal(np.flatnonzero(rt._pitch[1].control[3]), np.arange(741, 1032))
        np.testing.assert_array_equal(np.flatnonzero(rt._pitch[1].control[1]), np.arange(1032, 1052))
        child.process(pcm, Options(overlap=40 * 48))
        np.testing.assert_array_equal(np.flatnonzero(child.runtime._pitch[1].control[1]), np.arange(1034, 1054))
        np.testing.assert_array_equal(np.flatnonzero(rt._pitch[1].control[1]), np.arange(1032, 1052))
        bound.result.numpy.assert_not_called()
        bound.extra["vc_f0_stats"].numpy.assert_called()
        for tensor in ("vc_f0_bins64", "vc_f0_hz", "vc_f0_raw"):
            bound.extra[tensor].numpy.assert_not_called()
        history = rt._pitch[1].history.tensor
        history.update_inplace.assert_called_once()
        engine.reset()
        engine.process(pcm)
        self.assertEqual(history.update_inplace.call_count, 2)
        np.testing.assert_array_equal(history.update_inplace.call_args.args[0], 0.)
        engine.process(np.zeros(19200, np.int16))
        self.assertTrue(engine.last["gpuPitch"])
        self.assertTrue(engine.last["gpuFeatures"])
        self.assertEqual(self.current(), 0)

    def test_cannot_select_device_does_not_touch_memory(self):
        rt = self.load("mix-g1a-c-g1a")
        self.dll.cudaSetDevice.side_effect = None
        self.dll.cudaSetDevice.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "select CUDA device 1"):
            rt.gpu_features(np.zeros((1, 6880), np.float32))
        self.assertIsNone(rt._features)
        self.assertFalse(self.copies)

    def test_wrong_card_is_rejected_before_raw_copy_and_owner_recovers(self):
        rt = self.load("mix-g1a-g0a-g1a")
        features = cuda_binding.Features(9600, 0)
        vec, decoder = rt._sessions["vec"], rt._sessions["rvc"]
        with self.assertRaisesRegex(ValueError, "Unexpected ContentVec"):
            vec({"audio": np.zeros((1, 6880), np.float32)}, features)
        with self.assertRaisesRegex(ValueError, "Incompatible CUDA"):
            decoder._upload("feats", features)
        self.assertFalse(self.copies)
        self.assertEqual(vec.owner.submit(self.current).result(), 0)
        self.dll.cudaMemcpy2D.return_value = 1
        self.dll.cudaMemcpy2D.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "expansion failed"):
            rt.gpu_features(np.zeros((1, 6880), np.float32))
        self.assertEqual(vec.owner.submit(self.current).result(), 0)

    def test_reuse_only_matching_ordinals_transforms_and_shapes(self):
        original = self.load("cuda-all-d")
        self.assertEqual([s["deviceId"] for s in original.info()["stages"].values()], [0, 0, 0])
        self.assertEqual([s["precision"] for s in original.info()["stages"].values()], ["e", "a", "d"])
        mixed = self.load("mix-g1e-g0a-g0d", original)
        self.assertEqual([s["reused"] for s in mixed.info()["stages"].values()], [False, True, True])
        changed = self.load("mix-g1a-g0a-g1d", mixed)
        self.assertEqual([s["reused"] for s in changed.info()["stages"].values()], [False, True, False])
        self.assertEqual([call.args[1:] for call in self.convert.call_args_list],
                         [("vec", "e"), ("rvc", "d"), ("vec", "e"), ("rvc", "d")])
        self.assertEqual([call.kwargs.get("double_phase", False) for call in self.convert.call_args_list],
                         [False, True, False, True])
        self.assertTrue(mixed.info()["stages"]["rvc"]["phase64"])
        self.assertNotIn("phase64Fallback", changed.info()["stages"]["rvc"])
        self.assertEqual(changed.info()["parallelMode"], "threads")
        with patch.object(precision, "supports_decoder", return_value=True):
            child = changed.fork(self.root / "other.onnx")
        self.addCleanup(child.close)
        changed.remember_decoder(child)
        self.assertIs(changed.cached_decoder(self.root / "other.onnx"), child.decoder())
        self.assertEqual(child.info()["stages"]["rvc"]["deviceId"], 1)
        self.assertEqual(child.decoder().handle.device_id, 1)
        self.assertIsNot(child.decoder(), changed.decoder())
        self.assertIs(child._graphs["vec"], changed._graphs["vec"])
        self.assertNotEqual(child._key("rvc", self.root / "other.onnx", 5760), child.decoder().key)

    def test_cpu_stages_remain_shareable_with_partial_precision(self):
        for profile in ("mix-c-g1g-o", "mix-o-g1f-c", "mix-g1e-c-g0d"):
            original = self.load(profile)
            same = self.load(profile, original)
            child = same.fork()
            self.addCleanup(child.close)
            for token, stage in zip(profile.split("-")[1:], child.info()["stages"].values()):
                self.assertEqual(stage["precision"], token[-1] if len(token) > 1 else "a")
                self.assertEqual(stage.get("deviceId"), int(token[1]) if len(token) > 1 else None)
            self.assertTrue(all(s["reused"] for s in same.info()["stages"].values()))
            with patch.object(precision, "supports_decoder", return_value=False):
                with self.assertRaisesRegex(ValueError, "Unsupported decoder"):
                    same.fork(self.root / "other.onnx")

    def test_no_silent_precision_or_device_changes(self):
        for profile in ("mix-g1d-c-o", "mix-c-g1e-c", "mix-c-o-g1f", "mix-g01a-c-c"):
            with self.assertRaises(ValueError):
                self.load(profile)
        for kwargs in (dict(devices={"rvc": "CPU"}), dict(fallback="cpu")):
            with self.assertRaises(ValueError):
                runtime.Runtime("model", self.root, "mix-g1a-c-c", **kwargs)
        with patch.dict(os.environ, VC_HYBRID_ACCEL="bound"):
            with self.assertRaises(ValueError):
                self.load("mix-o-g1g-c")
        self.specialize.side_effect = RuntimeError("capture")
        original = self.load("mix-g1a-c-c")
        self.assertEqual(original._sessions["vec"].device_id, 1)
        self.assertEqual(original.info()["stages"]["vec"]["acceleration"], "off")
        with self.assertRaisesRegex(RuntimeError, "capture"):
            self.load("mix-g1a-c-g1d", original)
        self.stateless.side_effect = lambda _, p: (p, False)
        with self.assertRaisesRegex(ValueError, "stateless"):
            self.load("mix-g1a-c-g1d")

    def test_ort_rejects_wrong_card_and_cpu_retry(self):
        for actual in ("0", None, "cpu"):
            def wrong_card(*args, **kwargs):
                session = self.session(*args, **kwargs)
                if actual == "cpu":
                    session.get_providers.return_value = [CPU]
                else:
                    session.get_provider_options.return_value = {CUDA: {"device_id": actual}}
                return session
            self.ort.InferenceSession.side_effect = wrong_card
            with self.assertRaisesRegex(RuntimeError, "device binding|Runtime reports"):
                self.load("mix-g1a-c-c")
            self.assertEqual(self.current(), 0)
