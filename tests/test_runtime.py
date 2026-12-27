"""Session contracts, with synthetic input and no model downloads or hardware I/O."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hybrid import npu, runtime
from hybrid.stream import Window


DECODER = {"feats", "pitch", "pitchf", "sid", "p_len"}


@contextlib.contextmanager
def fake_module(name, module):
    # Restoring all of sys.modules evicts unrelated lazy imports. Native ONNX
    # bindings cannot register their types twice in the same process.
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


class GraphReuseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ov = Mock()
        self.enterContext(fake_module("openvino", self.ov))
        for name in ("content_vec_500", "rmvpe", "a", "b"):
            (self.root / (name + ".onnx")).write_bytes(b"local")

        def compile_graph(core, name, path, frames, device):
            return runtime._Request(Mock()), dict(runtime="openvino", device=device, inputs={})

        self.compile = self.enterContext(patch.object(runtime, "_openvino", side_effect=compile_graph))

    def make(self, name, active=None, standby=None, frames=9600):
        r = runtime.Runtime(self.root / (name + ".onnx"), self.root)
        if active:
            r.reuse_from(active, standby)
        r.configure(frames)
        self.addCleanup(r.close)
        return r

    def test_shared_graphs_separate_requests_and_counts(self):
        a = self.make("a")
        b = self.make("b", a)
        self.assertEqual(self.compile.call_count, 4)
        self.assertIs(a._sessions["vec"].compiled, b._sessions["vec"].compiled)
        self.assertIsNot(a._sessions["vec"], b._sessions["vec"])
        a._stages["vec"]["runs"] = 10
        back = self.make("a", b, a.decoder())
        self.assertEqual(self.compile.call_count, 4)
        self.assertEqual(back.info()["stages"]["vec"]["runs"], 0)
        self.assertTrue(all(v["reused"] for v in back.info()["stages"].values()))
        self.make("a", b, a.decoder(), 5760)
        self.assertEqual(self.compile.call_count, 7)

    def test_changed_weights_cannot_reuse_old_graphs(self):
        a = self.make("a")
        b = self.make("b", a)
        a.paths["vec"].write_bytes(b"replacement")
        a.paths["rvc"].write_bytes(b"replacement")
        back = self.make("a", b, a.decoder())
        self.assertEqual(self.compile.call_count, 6)
        self.assertEqual([s for s, v in back.info()["stages"].items() if v["reused"]], ["f0"])

    def test_context_change_keeps_only_state_free_matching_shapes(self):
        def compile_graph(core, name, path, frames, device):
            return runtime._Request(Mock()), dict(runtime="openvino", device=device, inputs={},
                                                  stateless=name != "rvc")

        self.compile.side_effect = compile_graph
        rt = self.make("a", frames=5760)
        old = rt._sessions.copy()
        rt.configure(9600, decoder_frames=5760, pitch_frames=5760)
        self.assertEqual(self.compile.call_count, 5)
        self.assertIsNot(old["f0"], rt._sessions["f0"])
        self.assertIs(old["f0"].compiled, rt._sessions["f0"].compiled)
        for name in ("vec", "rvc"):
            self.assertIsNot(old[name].compiled, rt._sessions[name].compiled)

    def test_npu_without_policy_rejects_stateful_standby(self):
        self.ov.Core.return_value.available_devices = ["CPU", "NPU"]
        with patch.dict("os.environ", {}, clear=True):
            a, b = (runtime.Runtime(self.root / "a.onnx", self.root, "npu") for _ in range(2))
            a.configure(5760)
            b.reuse_from(a, a.decoder())
            b.configure(5760)
            self.assertEqual(self.compile.call_count, 6)
            self.assertFalse(b.can_share)
            a.close()
            b.close()


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(Path, "is_file", return_value=True))
        self.enterContext(patch.object(runtime, "_graph_key", return_value=None))
        # Synthetic sessions have no file identity. Keep both cache levels
        # isolated even when the launching Server set a persistent OV path.
        self.enterContext(patch.object(runtime.ov_gpu, "disk_cache", return_value=None))
        # Session fixtures supply legacy ONNX paths, never checkpoint bytes.
        self.enterContext(patch.object(runtime, "front_path", side_effect=lambda root, stage:
                                     Path(root) / ("rmvpe.onnx" if stage == "f0" else "content_vec_500.onnx")))
        self.ov = Mock()
        self.ov.Core.return_value.available_devices = ["CPU"]
        self.enterContext(fake_module("openvino", self.ov))

    def make(self, profile, **kwargs):
        rt = runtime.Runtime("voice.onnx", "pretrain", profile, **kwargs)
        self.addCleanup(rt.close)
        return rt

    def test_shapes_and_explicit_sources(self):
        for frames in (5760, 9600):
            window = Window(frames)
            frames = window.graph_frames
            vec = runtime.input_shapes("vec", frames, {"audio"})
            self.assertEqual(vec["audio"], [1, window.full * 160])
            pitch = runtime.input_shapes("f0", window.pitch_graph_frames, {"waveform", "threshold"})
            self.assertEqual(pitch["waveform"], [1, window.pitch_window * 160])
            frames = window.decoder_graph_frames
            decode = runtime.input_shapes("rvc", frames, DECODER)
            self.assertEqual(decode["feats"], [1, window.decoded, 768])
            ports = DECODER | {"noise", "phase", "excitation"}
            explicit = runtime.input_shapes("rvc", frames, ports)
            self.assertEqual(explicit, dict(decode, noise=[1, 192, window.decoded],
                                             phase=[1, 1, 1], excitation=[1, window.decoded * 480, 1]))
            with self.assertRaises(ValueError):
                runtime.input_shapes("rvc", frames, ports - {"phase"})

    def test_missing_npu_is_strict_by_default(self):
        for profile in ("npu", "npu-vec", "npu-f0", "npu-decoder", "mix-n-n-n", "mix-n-c-c"):
            rt = self.make(profile)
            with self.assertRaisesRegex(RuntimeError, "No physical NPU"):
                rt.configure(5760)
            self.assertFalse(rt.info()["stages"])
            self.ov.Core.return_value.compile_model.assert_not_called()

    def test_only_explicit_init_fallback_and_no_stale_sessions(self):
        def load(core, name, path, frames, device):
            return Mock(return_value=np.zeros(1)), dict(device=device, inputs={"a": [1]})

        rt = self.make("npu-decoder", fallback="cpu")
        with patch.object(runtime, "_openvino", side_effect=load) as build:
            rt.configure(5760)
            rt.configure(5760)
            self.assertEqual(build.call_count, 3)
            self.assertIn("CPU", rt.info()["fallback"])
            self.assertEqual(rt.info()["requested"]["rvc"], "NPU")
            self.assertEqual(rt.info()["device"], "CPU")
            rt.run("vec", {"a": np.ones(1, np.float32)})
            self.assertEqual(rt.info()["stages"]["vec"]["runs"], 1)
            rt.configure(9600)
            self.assertEqual(build.call_count, 6)
            self.assertEqual(rt.info()["stages"]["vec"]["runs"], 0)
            with self.assertRaises(ValueError):
                rt.run("vec", {"a": np.ones(1, np.float64)})
            with self.assertRaises(ValueError):
                rt.run("vec", {"a": np.ones(2, np.float32)})
            rt._sessions["vec"].return_value = np.array([np.nan])
            with self.assertRaises(RuntimeError):
                rt.run("vec", {"a": np.ones(1, np.float32)})
            self.assertEqual(build.call_count, 6)
            rt.close()
            with self.assertRaises(RuntimeError):
                rt.run("vec", {})

    def test_wrong_execution_device_is_rejected(self):
        core = self.ov.Core()
        core.available_devices = ["CPU", "NPU"]
        core.compile_model.return_value.get_property.return_value = ["CPU"]
        model = Mock()
        model.get_ordered_ops.return_value = []
        with patch.object(runtime, "read_model", return_value=(model, {}, 0)):
            with self.assertRaisesRegex(RuntimeError, "OpenVINO reports"):
                self.make("npu").configure(5760)

    def test_phase_tile_retry_stays_on_npu(self):
        core = self.ov.Core()
        compiled = Mock()
        compiled.get_property.return_value = ["NPU.0"]
        core.compile_model.side_effect = [RuntimeError("unsupported scan"), compiled]
        model = Mock()
        model.get_ordered_ops.return_value = []
        with patch.object(runtime, "read_model", return_value=(model, {}, 0)) as read, \
                patch.object(runtime.ov_gpu, "tile_phase", return_value=1) as tile:
            _, info = runtime._compile_ov(core, "rvc", "model.onnx", 9600, "NPU", False, None)
        self.assertEqual(read.call_count, 2)
        tile.assert_called_once()
        self.assertEqual(info["phaseTileFallback"], "RuntimeError")
        self.assertEqual([c.args[1] for c in core.compile_model.call_args_list], ["NPU", "NPU"])

    def test_cuda_session_must_assign_nodes_to_cuda(self):
        ort = Mock()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ort.get_available_providers.return_value = providers
        session = ort.InferenceSession.return_value
        session.get_providers.return_value = providers
        group = Mock(ep_name=providers[1])
        group.get_nodes.return_value = [Mock()]
        session.get_provider_graph_assignment_info.return_value = [group]
        with fake_module("onnxruntime", ort):
            with self.assertRaisesRegex(RuntimeError, "No nodes assigned"):
                runtime._ort("rvc", "rvc.onnx", 9600, "CUDA", None)
            session.disable_fallback.assert_called_once()

    def test_cuda_requires_exact_stream_binding(self):
        ort = Mock()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ort.get_available_providers.return_value = providers
        session = ort.InferenceSession.return_value
        session.get_providers.return_value = providers
        session.get_provider_options.return_value = {providers[0]: {
            "has_user_compute_stream": "1", "user_compute_stream": "123"}}
        stream = Mock()
        stream.handle.value = 456
        with fake_module("onnxruntime", ort):
            with self.assertRaisesRegex(RuntimeError, "stream binding"):
                runtime._ort("vec", "vec.onnx", 9600, "CUDA", None, stream)
            requested = ort.InferenceSession.call_args.kwargs["providers"][0]
            self.assertEqual(requested[1]["user_compute_stream"], "456")

    def test_ort_casts_only_half_feature_port(self):
        ort = Mock()
        ort.__version__ = "test"
        session = ort.InferenceSession.return_value
        session.get_providers.return_value = ["CPUExecutionProvider"]
        ports = []
        for key in DECODER:
            port = Mock(type="tensor(float16)" if key == "feats" else "tensor(float)")
            port.name = key
            ports.append(port)
        session.get_inputs.return_value = ports
        session.get_outputs.return_value = [Mock()]
        session.get_outputs.return_value[0].name = "audio"
        session.run.return_value = [np.zeros(1)]
        with fake_module("onnxruntime", ort):
            run, _ = runtime._ort("rvc", "rvc.onnx", 9600, "ORT", None)
            data = dict(feats=np.ones(1, np.float32), pitchf=np.ones(1, np.float32))
            run(data)
            sent = session.run.call_args.args[1]
            self.assertEqual(sent["feats"].dtype, np.float16)
            self.assertEqual(sent["pitchf"].dtype, np.float32)
            self.assertEqual(data["feats"].dtype, np.float32)

    def test_invalid_device_and_window(self):
        with self.assertRaises(ValueError):
            self.make("cpu", devices={"vec": "AUTO"})
        with self.assertRaises(ValueError):
            self.make("cpu").configure(6144)
        self.ov.Core.assert_not_called()

    def test_offline_export_does_not_execute(self):
        args = ["npu.py", "--model", __file__, "--pretrain", ".", "--stage", "rvc",
                "--frames", "5760", "--platform", "6010"]
        model = Mock()
        model.get_ordered_ops.return_value = []
        model.output.return_value.shape = [9600]
        compiled = self.ov.Core().compile_model.return_value
        compiled.export_model.return_value = io.BytesIO(b"example")
        self.ov.get_version.return_value = "test"
        with patch.object(sys, "argv", args), patch.object(npu, "read_model", return_value=(model, {}, 4)):
            for expected in (0, 1):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(npu.main(), expected)
                result = json.loads(out.getvalue())
                self.assertFalse(result["executed"])
                self.assertEqual(result["ok"], not expected)
                compiled.create_infer_request.assert_not_called()
                compiled.export_model.return_value = io.BytesIO()


class FlowTests(unittest.TestCase):
    def test_exact_reverse_or_no_change(self):
        try:
            import openvino as ov
        except ImportError:
            self.skipTest("OpenVINO not installed")
        ops = ov.opset13
        for wrong_axis in (False, True):
            x = ops.parameter([1, 192, 20], np.float32)
            outputs = []
            for index in (1, 3, 5, 7):
                axis = 2 if wrong_axis and index == 7 else 1
                outputs.append(ops.slice(x, [-1], [-193], [-1], [axis], name=f"/flow/flows.{index}/Slice"))
            model = ov.Model(outputs, [x])
            self.assertEqual(runtime._rewrite_flow(model, ov, 20), 0 if wrong_axis else 4)
            types = [node.get_type_name() for node in model.get_ordered_ops()]
            self.assertEqual(types.count("Slice"), 4 if wrong_axis else 0)
            if not wrong_axis:
                values = np.arange(192 * 20, dtype=np.float32).reshape(1, 192, 20)
                result = ov.Core().compile_model(model, "CPU")([values])
                for actual in result.values():
                    np.testing.assert_array_equal(actual, values[:, ::-1, :])
