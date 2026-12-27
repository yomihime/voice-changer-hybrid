"""Lease-scoped subset of the desktop library for the standalone Hybrid Worker."""

from importlib.util import find_spec
import json
import os
import subprocess
from pathlib import Path
import sys
from types import SimpleNamespace

# Use the bundled source tree, never the data directory or a user-supplied path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from voice_changer.model_library import (
    LibraryError, ModelLibrary, SIZES, SUFFIXES, metadata, require, safe_stat, save_params, snapshot,
)


CAN_IMPORT = find_spec("onnx") is not None
CAN_UPLOAD_ICON = find_spec("PIL") is not None


def _inspect_pth(source):
    from data.ModelSlot import RVCModelSlot
    from model_converter.rvc.codec import load_checkpoint
    from model_converter.rvc.export import inference_model

    try:
        cpt, meta = load_checkpoint(source)
        if meta["embChannels"] != 768 or cpt["config"][2] != 192:
            raise ValueError("Unsupported RVC model")
        # Validate the entire state dict before committing an imported slot.
        net = inference_model(cpt, False, meta)
        count = net.emb_g.num_embeddings
        return RVCModelSlot(modelFile=source.name, samplingRate=meta["samplingRate"],
                            f0=meta["f0"], modelType=meta["modelType"], embChannels=768,
                            embOutputLayer=12, useFinalProj=False,
                            speakers={i: f"#{i}" for i in range(count if count <= 256 else 1)})
    except Exception as exc:
        raise LibraryError("invalid_model") from exc


def checkpoint_exporter():
    python = os.environ.get("VC_HYBRID_EXPORT_PYTHON")
    if os.environ.get("VC_HYBRID_VARIANT") == "rtx-only":
        python = sys.executable
    if not python and os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-"):
        python = sys.executable
    if not python and os.environ.get("VC_HYBRID_ROCM") == "1":
        if __package__:
            from . import rocm
        else:
            import rocm
        if rocm.use_hip():
            python = sys.executable
    script = Path(__file__).with_name("prepare.py").resolve()
    if not (CAN_IMPORT and python and script.is_file() and Path(python).is_absolute()
            and Path(python).is_file() and (script.parents[1] / "server/model_converter/rvc/export.py").is_file()):
        return None
    return [python, "-I", "-B", "-X", "utf8", str(script), "--checkpoint"]


def inspect_external(source):
    import tempfile
    from data.ModelSlot import RVCModelSlot
    command = checkpoint_exporter()
    require(command, "pth_export_unavailable", 409)
    with tempfile.TemporaryDirectory(dir=source.parent) as temp:
        out = Path(temp) / "model.json"
        try:
            subprocess.run([*command[:-1], "--inspect", "--", str(source.resolve()), str(out.resolve())],
                           check=True, timeout=90, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return RVCModelSlot(**json.loads(out.read_bytes()))
        except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
            raise LibraryError("invalid_model") from exc


def export_checkpoint(source, destination):
    command = checkpoint_exporter()
    require(command, "pth_export_unavailable", 409)
    try:
        result = subprocess.run([*command, "--", str(source.resolve()), str(destination.resolve())],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LibraryError("pth_export_failed", 422) from exc
    require(result.returncode != 3, "hybrid_incompatible", 422)
    require(result.returncode == 0 and destination.is_file(), "pth_export_failed", 422)


class Library(ModelLibrary):
    def __init__(self, transport):
        self.transport = transport
        self.runtime = transport.runtime
        # Hybrid has neither a Server Device nor a second loaded VCC voice.
        super().__init__(SimpleNamespace(
            params=SimpleNamespace(model_dir=self.runtime.root),
            _model_registration_lock=transport.lock,
            serverDevice=SimpleNamespace(settings=SimpleNamespace(serverAudioStated=False),
                                         _active_streams=False, _device_owns_audio=False),
            voiceChanger=None,
        ))

    def execute(self, identity, data):
        writer, lease = identity
        t = self.transport
        with t.lock:
            require(t.accepts(writer, lease), "stale_session", 409)
            require(writer > t.writer or not t.epoch, "busy", 409)
            t.writer, t.lease, t.epoch = writer, lease, None
            require(isinstance(data, dict) and data.get("op") in (
                "begin", "chunk", "commit", "abort", "edit", "export", "read", "move", "delete", "embedder"
            ), "unsupported_model")
            return super().execute(lease, data)

    def beatrice_enabled(self):
        return bool(self.runtime.beatrice_profiles)

    def begin(self, lease, data):
        family = data.get("family", "RVC")
        if family == "BeatriceV2":
            require(self.beatrice_enabled(), "beatrice_unavailable")
        require(family in ("RVC", "BeatriceV2"), "unsupported_model")
        files = data.get("files")
        require(isinstance(files, list))
        for item in files:
            require(isinstance(item, dict))
            kind = item.get("kind")
            require(kind in ("model", "index", "icon"), "unsupported_model")
            if kind == "model":
                name = item.get("name")
                suffix = Path(name).suffix.lower() if isinstance(name, str) else ""
                if self.runtime.policy.torch_only:
                    require(suffix == ".pth", "hybrid_incompatible")
                if suffix == ".zip":
                    require(type(item.get("size")) is int and item["size"] >= 22, "invalid_file")
                require(CAN_IMPORT and ((suffix == ".zip" and family == "BeatriceV2") or suffix == ".onnx" or
                        (suffix == ".pth" and self.runtime.capabilities["hybridPthImport"])),
                        "hybrid_incompatible")
            if kind == "icon":
                require(CAN_UPLOAD_ICON, "invalid_icon")
        return super().begin(lease, data)

    def prepare_slot(self, files, model):
        source = files["model"]
        if getattr(model, "beatrice_ms", None):
            from dataclasses import asdict
            return {**asdict(model), "beatriceBlockMs": model.beatrice_ms}
        if source.suffix.lower() != ".pth":
            return super().prepare_slot(files, model)
        from const import EnumInferenceTypes
        from dataclasses import asdict
        if not model.isONNX:
            return asdict(model)
        kind = EnumInferenceTypes.pyTorchRVCv2 if model.f0 else EnumInferenceTypes.pyTorchRVCv2Nono
        native = model.f0 and (model.samplingRate == 40000 or
                               (model.samplingRate == 32000 and os.environ.get("VC_HYBRID_VARIANT") == "rtx-only"))
        grid = {"hybridGrid": 1} if native else {}
        return {**asdict(model), **grid, "hybridFile": model.modelFile, "modelFile": source.name,
                "isONNX": False, "modelType": kind.value,
                "precision": "auto", "version": "v2"}

    def inspect(self, files, family, model=None):
        if ("model" in files and files["model"].suffix.lower() == ".pth"
                and os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-")):
            return ModelLibrary.inspect(files, family, _inspect_pth(files["model"]))
        if ("model" in files and files["model"].suffix.lower() == ".pth"
                and os.environ.get("VC_HYBRID_VARIANT") != "rtx-only" and os.environ.get("VC_HYBRID_EXPORT_PYTHON")):
            return ModelLibrary.inspect(files, family, inspect_external(files["model"]))
        # Only Hybrid can supply the rolling latent, excitation and phase ports.
        # Keep the same graph validation and the normal icon/index checks.
        if "model" in files and model is None:
            from voice_changer.RVC.onnx_tools import inspect_onnx
            graph = files["model"]
            if self.beatrice_enabled() and graph.suffix.lower() in (".zip", ".onnx"):
                import tempfile
                from voice_changer import beatrice_library as archive
                from data.ModelSlot import BeatriceV2ModelSlot
                try:
                    if graph.suffix.lower() == ".zip":
                        with tempfile.TemporaryDirectory() as temp:
                            voices = archive.unpack(graph, Path(temp))
                        model = BeatriceV2ModelSlot(modelFile=graph.name, speakers=voices)
                    elif safe_stat(graph).st_size <= 64 * 1024**2:
                        from model_converter.beatrice import portable
                        details = portable.inspect(graph.read_bytes(), allow_other=True)
                        if details is not None:
                            ms, sid = details
                            model = BeatriceV2ModelSlot(modelFile=graph.name, speakers={"0": f"#{sid}"})
                            model.beatrice_ms = ms
                except Exception as exc:
                    raise LibraryError("invalid_model") from exc
                if model:
                    require("index" not in files, "invalid_index")
                    return ModelLibrary.inspect(files, archive, model)
            if graph.suffix.lower() == ".pth":
                graph = graph.with_suffix(".hybrid.onnx")
                export_checkpoint(files["model"], graph)
                require(0 < safe_stat(graph).st_size <= SIZES["model"], "invalid_onnx")
            try:
                model = inspect_onnx(graph, hybrid=True)
            except Exception as exc:
                raise LibraryError("invalid_onnx") from exc
        slot = ModelLibrary.inspect(files, family, model)
        if slot:
            if os.environ.get("VC_HYBRID_VARIANT") == "rtx-only":
                require(slot.f0 and slot.samplingRate in (32000, 40000, 48000), "hybrid_incompatible")
            require(slot.isONNX and slot.samplingRate in (32000, 40000, 48000) and slot.embChannels == 768
                    and slot.embOutputLayer == 12 and not slot.useFinalProj
                    and slot.version in ("v2.1", "v2.2"), "hybrid_incompatible")
        return slot

    def change_embedder(self, number, slot, data):
        rt = self.runtime
        require(number == rt.slot and rt.engine and not rt.shared and not rt.error and not rt.beatrice,
                "embedder_inactive", 409)
        require("override_embedder" in data)
        key = data["override_embedder"]
        require(key is None or isinstance(key, str) and key in rt.embedders,
                "embedder_incompatible", 422)

        def persist():
            self.current(number, slot.revision)
            save_params(slot.folder, {**slot.params, "hybridEmbedder": key})

        try:
            rt.select(number, options=rt.options, change=(key, persist))
        except (LibraryError, OSError):
            raise
        except Exception as exc:
            raise LibraryError("embedder_failed", 422) from exc

    def inactive(self, number):
        require(number != self.runtime.slot, "active_model", 409)

    def empty(self, number):
        self.inactive(number)
        self.root.mkdir(exist_ok=True)
        return super().empty(number)

    def current(self, number, revision):
        # An unsupported slot is occupied but never managed through Hybrid,
        # even when a caller knows its revision from another Worker.
        require(number in self.runtime.slots, "hybrid_incompatible", 409)
        require(self.runtime.slots[number].metadata["revision"] == revision, "slot_changed", 409)
        return super().current(number, revision)

    @staticmethod
    def edit(slot, data, icon=None):
        # Pretty-printing a legacy file or adding a cover can exceed the
        # reader's 1 MiB limit. Check before moving the image or writing JSON.
        fields = metadata(data)
        if icon:
            fields["iconFile"] = "cover-" + "0"*24 + icon.suffix.lower()
        elif data.get("removeIcon"):
            fields["iconFile"] = ""
        text = json.dumps({**slot.params, **fields}, indent=4, ensure_ascii=False, allow_nan=False)
        require(len(text.encode()) + text.count("\n") <= SIZES["params"], "invalid_metadata")
        ModelLibrary.edit(slot, data, icon)

    def reload(self):
        runtime = self.runtime
        active = runtime.slots.get(runtime.slot)
        runtime._take_standby()
        runtime.refresh_catalog()
        if active is not None:
            refreshed = runtime.slots.get(runtime.slot)
            if not refreshed or refreshed.assets != active.assets:
                # An external replacement must not acquire the identity and
                # cached inference state of the already loaded model.
                runtime.close()
                runtime.slot = -1
                runtime.error = "slot_changed"
        runtime.publish()

    def cover(self, path):
        try:
            _, _, number, name = path.split("/")
            slot = self.runtime.slots[int(number)]
            if str(slot.number) == number and name and name == slot.metadata["iconFile"]:
                current = self.current(slot.number, slot.metadata["revision"])
                asset = current.files["icon"]
                if asset.suffix.lower() in SUFFIXES["icon"] and safe_stat(asset).st_size <= SIZES["icon"]:
                    with asset.open("rb") as image:
                        content = image.read(SIZES["icon"] + 1)
                    if len(content) <= SIZES["icon"]:
                        return content
        except (KeyError, OSError, ValueError, RecursionError, LibraryError):
            pass
        return None
