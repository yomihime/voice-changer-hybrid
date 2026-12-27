"""Synthetic single-file graphs, no pretrained weights, Torch or audio devices."""

import base64
from io import BytesIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from hybrid.hybrid_worker import Runtime
from hybrid.library import CAN_IMPORT, CAN_UPLOAD_ICON, LibraryError, snapshot
from hybrid.tests.test_worker_fixture import Engine, Options
from hybrid.transport import Transport


def graph(rate=48000, *, strides=None, oscillator=False):
    """Tiny test network with the VC_CLIENT signature and checked weight names."""
    from onnx import TensorProto as T, helper as h
    from voice_changer.RVC.onnx_tools import _metadata

    value, tensor, op = h.make_tensor_value_info, h.make_tensor, h.make_node
    inputs = [value("feats", T.FLOAT, [1, "t", 768]), value("sid", T.INT64, [1]),
              value("p_len", T.INT64, [1]), value("pitch", T.INT64, [1, "t"]),
              value("pitchf", T.FLOAT, [1, "t"])]
    weights = [tensor("emb_g.weight", T.FLOAT, [1], [1]), tensor("enc_p.emb_pitch.weight", T.FLOAT, [256], [0]*256),
               tensor("zero", T.INT64, [], [0]), tensor("channel", T.INT64, [1], [1]),
               tensor("flat", T.INT64, [1], [-1])]
    nodes = [
        op("Gather", ["emb_g.weight", "sid"], ["g"]),
        op("Gather", ["enc_p.emb_pitch.weight", "pitch"], ["p"]),
        op("Gather", ["feats", "zero"], ["x"], axis=2),
        op("Cast", ["p_len"], ["length"], to=T.FLOAT),
        op("Add", ["length", "g"], ["a"]),
        op("Add", ["a", "p"], ["b"]),
        op("Add", ["b", "pitchf"], ["c"]),
        op("Add", ["c", "x"], ["d"]),
        op("Unsqueeze", ["d", "channel"], ["y0"]),
    ]
    for i, key in enumerate(("enc_p.proj.weight", "flow.flows.0.pre.weight",
                             "dec.conv_pre.weight", "dec.conv_post.weight")):
        weights.append(tensor(key, T.FLOAT, [1, 1, 1], [1]))
        nodes.append(op("Conv", [f"y{i}", key], [f"y{i+1}"]))
    if strides is None:
        strides = {32000: [10, 8], 40000: [10, 10], 48000: [12, 10]}[rate]
    for i, stride in enumerate(strides + [2, 2], start=4):
        weights.append(tensor(f"w{i}", T.FLOAT, [1, 1, stride], [1]*stride))
        nodes.append(op("ConvTranspose", [f"y{i}", f"w{i}"], [f"y{i+1}"], strides=[stride]))
    nodes += [op("Reshape", ["y8", "flat"], ["out"]), op("Clip", ["out"], ["audio"])]
    if oscillator:
        prefix = "/dec/m_source/l_sin_gen/"
        nodes[-1].output[0] = "base"
        nodes.extend([
            op("RandomNormalLike", ["base"], ["z"], name="/RandomNormalLike"),
            op("RandomNormalLike", ["base"], ["e"], name=prefix + "RandomNormalLike"),
            op("RandomUniformLike", ["base"], ["p0"], name=prefix + "RandomUniformLike"),
            op("Sin", ["p0"], ["s"], name=prefix + "Sin"),
            *(op("ReduceL2", [name], [name + "_norm"], keepdims=0) for name in ("z", "e", "s")),
            op("Add", ["base", "z_norm"], ["noisy"]),
            op("Add", ["noisy", "e_norm"], ["source"]),
            op("Add", ["source", "s_norm"], ["mix"]),
            op("Clip", ["mix"], ["audio"]),
        ])
    network = h.make_graph(nodes, "test", inputs, [value("audio", T.FLOAT, ["n"])], weights)
    model = h.make_model(network, opset_imports=[h.make_opsetid("", 17)])
    h.set_model_props(model, {"metadata": json.dumps(_metadata(768, True, rate))})
    return model.SerializeToString()


class ExporterTest(unittest.TestCase):
    def test_only_selected_python_runs_bundled_converter(self):
        import os
        import sys
        from hybrid.library import checkpoint_exporter

        with patch("hybrid.library.CAN_IMPORT", True), patch.dict(os.environ, clear=True):
            self.assertIsNone(checkpoint_exporter())
            os.environ["VC_HYBRID_EXPORT_PYTHON"] = sys.executable
            command = checkpoint_exporter()
            self.assertEqual(command[:3], [sys.executable, "-I", "-B"])
            self.assertEqual(command[-1], "--checkpoint")


class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.data / "model_dir"
        legacy = self.root / "3"
        legacy.mkdir(parents=True)
        (legacy / "params.json").write_text('{"voiceChangerType":"RVC","modelFile":"x.pth"}')
        (legacy / "x.pth").write_bytes(b"other")
        self.runtime = Runtime(self.data, self.data, "cpu", None, Engine, Options)
        self.addCleanup(self.runtime.close)
        self.lib = Transport(self.runtime, "token").library
        self.addCleanup(self.lib.discard)

    def command(self, op, **fields):
        return self.lib.execute((1, "owner"), {"op": op, **fields})

    def upload(self, files, slot=4, **fields):
        names = {"model": "声.onnx", "index": "voice.index", "icon": "cover.png"}
        manifest = [dict(kind=k, name=names[k], size=len(b)) for k, b in files.items()]
        identity = self.command("begin", files=manifest, slot=slot, **fields)["id"]
        for key, body in files.items():
            self.command("chunk", id=identity, kind=key, offset=0, data=base64.b64encode(body).decode())
        self.command("commit", id=identity, name="声", description="line\n2")

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_pth_stage_is_atomic_and_keeps_original(self):
        def submit():
            body = b"original bytes"
            item = dict(kind="model", name="声.PTH", size=len(body))
            identity = self.command("begin", files=[item], slot=4)["id"]
            self.command("chunk", id=identity, kind="model", offset=0, data=base64.b64encode(body).decode())
            self.command("commit", id=identity, name="voice", description="")

        self.runtime.capabilities["hybridPthImport"] = True
        with patch("hybrid.library.export_checkpoint", side_effect=LibraryError("pth_export_failed")):
            with self.assertRaises(LibraryError):
                submit()
        self.assertFalse((self.root / "4").exists())
        self.assertFalse(list(self.data.glob(".model_dir-stage-*")))
        def export(source, destination):
            self.assertEqual(source.read_bytes(), b"original bytes")
            destination.write_bytes(graph())
        with patch("hybrid.library.export_checkpoint", side_effect=export) as converter:
            submit()
            self.runtime.select(4)
            self.runtime.reset()
            self.assertEqual(converter.call_count, 1)
        self.assertEqual(self.runtime.slots[4].metadata["modelFile"], "声.PTH")
        self.assertEqual(self.runtime.slots[4].model.name, "声.hybrid.onnx")
        entry = snapshot(self.root, 4)
        self.assertEqual(entry.describe("legacy")["backends"], ["legacy", "official"])
        self.assertEqual(entry.files["model"].read_bytes(), b"original bytes")
        original = self.runtime.slots[4].model
        original.rename(original.with_suffix(".backup"))
        with patch("hybrid.catalog.checkpoint_exporter", return_value=True):
            self.assertTrue(self.runtime.catalog.read_slot(self.root, 4).needs_export)
        self.assertFalse(self.runtime.slots[4].metadata["isONNX"])
        self.assertEqual((self.root / "4/声.PTH").read_bytes(), b"original bytes")

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_existing_pth_prepared_once_on_selection(self):
        params = self.root / "3/params.json"
        raw = json.dumps(dict(voiceChangerType="RVC", version="v2", samplingRate=48000, f0=True,
                              embChannels=768, isONNX=False, modelType="pyTorchRVCv2", modelFile="x.pth"))
        params.write_text(raw)
        with patch("hybrid.catalog.checkpoint_exporter", return_value=True), patch(
                "hybrid.catalog.export_checkpoint", side_effect=lambda src, dst: dst.write_bytes(graph())) as export:
            self.runtime.refresh_catalog()
            export.assert_not_called()
            self.runtime.select(3)
            self.runtime.refresh_catalog()
            self.runtime.select(3)
            export.assert_called_once()
            self.assertEqual(params.read_text(), raw)
            self.assertEqual((self.root / "3/x.pth").read_bytes(), b"other")
            self.assertFalse(self.runtime.slots[3].needs_export)

    def test_incompatible_model_display_does_not_grant_access(self):
        from hybrid.catalog import unavailable
        directory = self.root / "7"
        directory.mkdir()
        (directory / "params.json").write_text(json.dumps({
            "name": "Studio", "voiceChangerType": "BeatriceV2", "modelFile": "voice.zip",
            "description": "private", "revision": "never-expose"}))
        self.assertEqual(unavailable(self.root, [3, 7], {3: None}),
                         [{"slotIndex": 7, "name": "Studio", "voiceChangerType": "BeatriceV2"}])
        self.assertNotIn(7, self.runtime.slots)

    def test_unsupported_slots_and_operations_are_never_mutated(self):
        self.assertEqual(self.runtime.info["occupiedModelSlots"], [3])
        self.assertEqual(self.runtime.info["modelSlots"], [])
        for op in ("edit", "move", "delete", "convert", "embedder", "read", "export"):
            with self.assertRaises(LibraryError):
                self.command(op, slot=3, revision=snapshot(self.root, 3).revision, target=2)
        for family, kind, name in (("RVC", "model", "x.pth"), ("BeatriceV2", "model", "x.zip"),
                                   ("RVC", "calibration", "x.wav")):
            with self.assertRaises(LibraryError):
                self.command("begin", family=family, slot=2, files=[dict(kind=kind, name=name, size=2)])
        self.assertEqual((self.root / "3/x.pth").read_bytes(), b"other")
        self.assertFalse((self.root / "2").exists())

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_hybrid_embedder_requires_warmup_and_keeps_legacy(self):
        self.upload({"model": graph()})
        rt = self.runtime
        self.data.joinpath("hubert_base.onnx").write_bytes(b"test")
        rt.embedders = {"hubert_base_l12": self.data / "hubert_base.onnx"}
        rt.select(4)
        old = rt.engine
        def change(key):
            self.command("embedder", slot=4, revision=rt.slots[4].metadata["revision"], override_embedder=key)
        with self.assertRaises(LibraryError):
            change("../not-a-path")
        from types import SimpleNamespace
        with patch.object(Engine, "runtime", SimpleNamespace(paths={}), create=True):
            with patch.object(Engine, "warmup", side_effect=ValueError("shape")), self.assertRaises(LibraryError):
                change("hubert_base_l12")
            self.assertIs(rt.engine, old)
            self.assertFalse(old.closed)
            change("hubert_base_l12")
            self.assertEqual(rt.info["pipelineInfo"]["activeEmbedderOverride"], "hubert_base_l12")
            self.assertIsNone(snapshot(self.root, 4).params.get("override_embedder"))
            self.assertEqual(snapshot(self.root, 4).params["hybridEmbedder"], "hubert_base_l12")
            change(None)
            self.assertIsNone(rt.info["pipelineInfo"]["activeEmbedderOverride"])

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_v2_lower_rate_catalog(self):
        self.upload({"model": graph(32000)})
        self.assertEqual(self.runtime.slots[4].metadata["samplingRate"], 32000)

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_40k_streaming_copy_only_for_known_explicit_sources(self):
        import onnx
        raw = graph(40000, oscillator=True)
        self.upload({"model": raw})
        entry = snapshot(self.root, 4)
        self.assertEqual(entry.files["model"].read_bytes(), raw)
        self.assertEqual(entry.params["hybridGrid"], 1)
        derived = self.runtime.slots[4].model
        self.assertEqual(derived.name, "声.hybrid.onnx")
        loaded = onnx.load(derived, load_external_data=False)
        self.assertTrue({"phase", "excitation", "noise"} <= {p.name for p in loaded.graph.input})
        self.assertIn(b"vc_excitation_grid", derived.read_bytes())
        self.upload({"model": graph(40000)}, slot=5)
        self.assertNotIn("hybridFile", snapshot(self.root, 5).params)
        self.assertEqual(self.runtime.slots[5].model.name, "声.onnx")

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_40k_previous_import_gets_fixed_noise_inputs_in_memory(self):
        import onnx
        from hybrid import cuda_binding, precision, runtime

        raw = graph(40000, oscillator=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "original.onnx"
            path.write_bytes(raw)
            data, _ = cuda_binding.specialize(path, "rvc", 308 * 480, runtime.input_shapes, True)
            model = onnx.load_from_string(data)
            precision._stream_sources(model)
            precision._stream_sources(model)
            onnx.checker.check_model(model)
            ports = {x.name: [d.dim_value for d in x.type.tensor_type.shape.dim] for x in model.graph.input}
            self.assertEqual(ports["noise"], [1, 192, 316])
            # External excitation stays on the stream clock, not the model clock.
            self.assertEqual(ports["excitation"], [1, 316 * 480, 1])
            self.assertEqual(ports["phase"], [1, 1, 1])
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.read_bytes(), raw)

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_bad_graph_wrong_rate_occupied_and_cross_lease(self):
        for invalid in (b"bad", graph(40000, strides=[10, 8])):
            with self.assertRaises(LibraryError):
                self.upload({"model": invalid})
            self.assertFalse((self.root / "4").exists())
        with self.assertRaises(LibraryError):
            self.upload({"model": graph()}, slot=3)
        pending = self.command("begin", files=[dict(kind="model", name="v.onnx", size=10)], slot=4)
        with self.assertRaises(LibraryError):
            self.lib.execute((2, "next"), {"op": "commit", **pending})
        with self.assertRaises(LibraryError):
            self.command("commit", **pending)
        self.assertFalse((self.root / "4").exists())
        self.assertFalse(list(self.data.glob(".model_dir-stage-*")))

    @unittest.skipUnless(CAN_IMPORT and CAN_UPLOAD_ICON, "ONNX and Pillow required")
    def test_import_edit_export_move_recycle(self):
        from PIL import Image

        image = BytesIO()
        Image.new("RGB", (2, 2)).save(image, "PNG")
        index = struct.pack("<4siq16xBiQ", b"IxF2", 768, 1, 1, 1, 768) + bytes(768*4)
        files = {"model": graph(), "icon": image.getvalue(), "index": index}
        self.upload(files)
        metadata = self.runtime.slots[4].metadata
        self.assertEqual(metadata["description"], "line\n2")
        self.assertEqual(self.lib.cover("/model_dir/4/cover.png"), files["icon"])
        self.assertIsNone(self.lib.cover("/model_dir/4/声.onnx"))
        self.assertIsNone(self.lib.cover("/model_dir/3/cover.png"))
        revision = metadata["revision"]
        manifest = self.command("export", slot=4, revision=revision)["files"]
        self.assertEqual({f["kind"] for f in manifest}, {"params", *files})
        for key, body in files.items():
            result = self.command("read", slot=4, revision=revision, kind=key, offset=0)
            self.assertEqual(base64.b64decode(result["data"]), body)
        self.command("move", slot=4, revision=revision, target=6)
        self.assertNotIn(4, self.runtime.slots)
        self.runtime.select(6)
        engine = self.runtime.engine
        rev = self.runtime.slots[6].metadata["revision"]
        self.upload({"icon": files["icon"]}, slot=6, revision=rev)
        updated = self.runtime.slots[6].metadata
        self.assertNotEqual(updated["revision"], rev)
        self.assertNotEqual(updated["iconFile"], "cover.png")
        self.assertIsNone(self.lib.cover("/model_dir/6/cover.png"))
        with self.assertRaises(LibraryError):
            self.command("edit", slot=6, revision=rev, name="old", description="")
        self.command("edit", slot=6, revision=updated["revision"], name="new", description="", removeIcon=True)
        self.assertIs(self.runtime.engine, engine)
        rev = self.runtime.slots[6].metadata["revision"]
        for op in ("move", "delete"):
            with self.assertRaises(LibraryError):
                self.command(op, slot=6, revision=rev, target=8)
        self.upload({"model": files["model"]})
        self.runtime.select(4)
        self.command("delete", slot=6, revision=rev)
        self.assertNotIn(6, self.runtime.slots)
        self.assertIsNone(self.runtime._standby)
        recycled, = (self.data / ".model_dir-trash").iterdir()
        self.assertEqual((recycled / "声.onnx").read_bytes(), files["model"])

    @unittest.skipUnless(CAN_IMPORT, "ONNX validator required")
    def test_foreign_changes_and_oversized_edit(self):
        self.upload({"model": graph()})
        params = self.root / "4/params.json"
        data = json.loads(params.read_bytes())
        data["unknown"] = "x" * (1024**2 - 1280)
        before = json.dumps(data, separators=(",", ":")).encode()
        params.write_bytes(before)
        self.lib.reload()
        revision = self.runtime.slots[4].metadata["revision"]
        with self.assertRaises(LibraryError):
            self.command("edit", slot=4, revision=revision, name="ok", description="y"*2048)
        self.assertEqual(params.read_bytes(), before)
        self.runtime.select(4)
        engine = self.runtime.engine
        (self.root / "4/声.onnx").write_bytes(b"replacement")
        with self.assertRaises(LibraryError):
            self.command("edit", slot=4, revision=revision, name="ok", description="")
        self.upload({"model": graph()}, slot=5)
        self.assertTrue(engine.closed)
        self.assertFalse(self.runtime.status["model"]["ready"])
        self.assertEqual(self.runtime.slot, -1)
