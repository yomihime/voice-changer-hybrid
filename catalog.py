"""Local model_dir entries playable and manageable by Hybrid."""

from dataclasses import dataclass
from importlib.util import find_spec
import hashlib
import json
import os
import tempfile
from pathlib import Path
import sys
from uuid import uuid4

if __package__:
    from .library import LibraryError, SUFFIXES, checkpoint_exporter, export_checkpoint, safe_stat, snapshot
else:
    from library import LibraryError, SUFFIXES, checkpoint_exporter, export_checkpoint, safe_stat, snapshot


INDEX_AVAILABLE = find_spec("faiss") is not None
SETTINGS = "stored_setting.rvc-hybrid.json"


def _settings(path):
    try:
        if safe_stat(path).st_size > 65536:
            raise ValueError("Oversized Hybrid settings")
        data = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Invalid Hybrid settings")
    return data


def preferred_slot(data, slots):
    try:
        saved = _settings(data / SETTINGS).get("modelSlotIndex")
        if type(saved) is int and saved in slots:
            return saved
    except (ValueError, RecursionError, LibraryError, OSError):
        print("Hybrid settings unreadable. Using first compatible slot.", file=sys.stderr)
    return min(slots, default=None)


def remember_slot(data, number):
    # A read-only or damaged preference file must not invalidate a live switch.
    path = data / SETTINGS
    temporary = data / (SETTINGS + "." + uuid4().hex + ".tmp")
    try:
        settings = _settings(path)
        settings["modelSlotIndex"] = number
        raw = json.dumps(settings, ensure_ascii=False, allow_nan=False).encode()
        if len(raw) > 65536:
            raise ValueError("Oversized Hybrid settings")
        with temporary.open("xb") as out:
            out.write(raw)
        temporary.replace(path)
    except (ValueError, RecursionError, LibraryError, OSError):
        print("Could not save Hybrid slot. Existing settings kept.", file=sys.stderr)


@dataclass(frozen=True)
class Slot:
    number: int
    model: Path
    index: Path | None
    metadata: dict
    assets: tuple
    needs_export: bool = False

    @property
    def checkpoint(self):
        if not self.beatrice and not self.metadata["isONNX"]:
            # read_slot records the verified source first, before any derived graph.
            return self.assets[0][0]
        return None

    @property
    def beatrice(self):
        return self.metadata["voiceChangerType"] == "BeatriceV2"


def _asset(entry, kind, extensions):
    path = entry.files[kind]
    if path.name != entry.params[kind + "File"] or path.suffix.lower() not in extensions:
        raise ValueError("Invalid slot filename")
    if not safe_stat(path).st_size:
        raise ValueError("Empty asset")
    return path


def _label(value, fallback="", limit=128):
    if isinstance(value, str) and value and len(value) <= limit and value.isprintable():
        return value
    return fallback


def _beatrice_slot(entry, number):
    data = entry.params
    if data.get("version") != "2.0.0-rc.0" or "index" in entry.files:
        raise ValueError("Unsupported Beatrice version")
    model = _asset(entry, "model", {".zip", ".onnx"})
    onnx = model.suffix.lower() == ".onnx"
    ms = data.get("beatriceBlockMs") if onnx else None
    if onnx and (type(ms) is not int or ms not in (80, 160, 200) or safe_stat(model).st_size > 64 * 1024**2):
        raise ValueError("Invalid Beatrice graph")
    icon = _asset(entry, "icon", SUFFIXES["icon"]) if "icon" in entry.files else None
    voices = data.get("speakers")
    if (not isinstance(voices, dict) or not 1 <= len(voices) <= (1 if onnx else 256)
            or any(not _label(voices.get(str(i))) for i in range(len(voices)))):
        raise ValueError("Invalid Beatrice speakers")
    stat = safe_stat(model)
    return Slot(number, model, None, {
        "slotIndex": number, "voiceChangerType": "BeatriceV2", "samplingRate": 48000,
        "modelFile": model.name, "indexFile": "", "iconFile": icon.name if icon else "",
        "name": _label(data.get("name"), model.stem), "description": data.get("description", ""),
        "speakers": voices, "revision": entry.revision, "isONNX": onnx, "beatriceBlockMs": ms,
        "descriptor": {"family": "BeatriceV2", "format": "onnx" if onnx else "zip",
                       "version": data["version"], "precision": "fp32",
                       "backends": ["hybrid"], "parameters": ["pitch", "speaker"]},
    }, ((model, stat.st_ino, stat.st_size, stat.st_mtime_ns),))


def read_slot(root, number):
    if not 0 <= number < 500:
        raise ValueError("Invalid slot number")
    try:
        entry = snapshot(root, number)
    except LibraryError as exc:
        raise ValueError("Invalid slot") from exc
    data = entry.params
    if data.get("voiceChangerType") == "BeatriceV2":
        return _beatrice_slot(entry, number)
    if (not isinstance(data, dict) or data.get("voiceChangerType") != "RVC"
            or data.get("version") not in ("v2", "v2.0", "v2.1", "v2.2")
            or data.get("samplingRate") not in (32000, 40000, 48000) or type(data.get("isONNX")) is not bool
            or type(data.get("f0")) is not bool or data.get("embChannels", 768) != 768
            or data.get("embOutputLayer", 12) != 12 or data.get("useFinalProj", False) is not False):
        raise ValueError("Unsupported RVC slot")
    if not data["f0"] or data["samplingRate"] != 48000:
        expected = ("onnxRVC" if data["isONNX"] else "pyTorchRVCv2") + ("" if data["f0"] else "Nono")
        if data.get("modelType") != expected:
            raise ValueError("Invalid v2 decoder type")
    source = _asset(entry, "model", {".onnx"} if data["isONNX"] else {".pth"})
    needs_export = False
    model = source
    variant = os.environ.get("VC_HYBRID_VARIANT")
    native_grid = (variant == "rtx-only" and not data["isONNX"] and data["samplingRate"] != 48000
                   and data.get("hybridGrid") != 1)
    if variant == "torch-cuda" or (variant == "torch-rtx-cuda" and data["isONNX"]):
        if data["isONNX"]:
            raise ValueError("PyTorch CUDA requires the original RVC v2 PTH")
    elif not native_grid and data.get("hybridFile") and os.path.lexists(entry.folder / data["hybridFile"]):
        # snapshot validated the derived filename against the canonical leaf.
        model = entry.folder / data["hybridFile"]
        if not safe_stat(model).st_size:
            raise ValueError("Empty decoder")
    elif not data["isONNX"]:
        # Older VCC imports have no derived graph. Key their local cache to
        # the source generation, independently of cover and metadata edits.
        if (data.get("modelType") != ("pyTorchRVCv2" if data["f0"] else "pyTorchRVCv2Nono")
                and not os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-")):
            raise ValueError("Missing Hybrid decoder")
        stat = safe_stat(source)
        identity = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if native_grid:
            identity += ("native-grid-1",)
        key = hashlib.sha256(str(identity).encode()).hexdigest()[:20]
        model = source.parent / f"rvc-{key}.hybrid.onnx"
        needs_export = not os.path.lexists(model)
        if needs_export and not checkpoint_exporter() and not os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-"):
            raise ValueError("Missing Hybrid converter")
    icon = _asset(entry, "icon", SUFFIXES["icon"]) if "icon" in entry.files else None
    index = None
    parameters = ["rms_mix", "volume_mode"]
    if data["f0"]:
        parameters.extend(["pitch", "rmvpe_threshold"])
    if data.get("indexFile") not in ("", None):
        index = _asset(entry, "index", {".index"})
        if INDEX_AVAILABLE:
            parameters.extend(["index", "index_scope"])
            if data["f0"]:
                parameters.append("protect")
    speakers = data.get("speakers") or {"0": "target"}
    if (not isinstance(speakers, dict) or len(speakers) > 256
            or any(str(i) not in speakers for i in range(len(speakers)))):
        raise ValueError("Invalid speaker map")
    if len(speakers) > 1:
        parameters.append("speaker")
    name, description = data.get("name", ""), data.get("description", "")
    if (not isinstance(name, str) or len(name) > 128 or not isinstance(description, str)
            or len(description) > 2048):
        raise ValueError("Invalid metadata")
    (name + description).encode("utf-8")
    assets = []
    for path in dict.fromkeys((source, None if needs_export else model, index)):
        if path:
            info = safe_stat(path)
            assets.append((path, info.st_ino, info.st_size, info.st_mtime_ns))
    return Slot(number, model, index, {
        "slotIndex": number, "voiceChangerType": "RVC", "samplingRate": data["samplingRate"],
        "embedder": "ContentVec 500", "override_embedder": _label(data.get("hybridEmbedder")) or None,
        "modelFile": source.name, "indexFile": index.name if index else "",
        "name": name or source.stem, "description": description, "iconFile": icon.name if icon else "",
        "speakers": {key: _label(value, "#" + key) for key, value in speakers.items()},
        "isONNX": data["isONNX"], "f0": data["f0"], "embChannels": 768, "embOutputLayer": 12, "useFinalProj": False,
        "revision": entry.revision,
        "descriptor": {
            "family": "RVC", "format": "onnx" if data["isONNX"] else "pth", "version": data["version"],
            "precision": _label(data.get("precision")), "backends": ["hybrid"], "parameters": parameters,
        },
    }, tuple(assets), needs_export)


def materialize(root, slot):
    """Prepare a pre-1.9 PTH only on selection, without rewriting params.json."""
    if not slot.needs_export:
        return slot
    from voice_changer.RVC.onnx_tools import inspect_onnx
    with tempfile.TemporaryDirectory(dir=slot.model.parent) as temp:
        output = Path(temp) / "decoder.onnx"
        export_checkpoint(slot.model.parent / slot.metadata["modelFile"], output)
        verified = inspect_onnx(output, hybrid=True)
        if (verified.samplingRate != slot.metadata["samplingRate"] or verified.f0 != slot.metadata["f0"]
                or verified.embChannels != 768
                or read_slot(root, slot.number) != slot):
            raise ValueError("Slot or decoder changed")
        # Create-only, even if a different Worker is preparing the same slot.
        if os.name == "nt":
            output.rename(slot.model)  # Windows refuses to replace an existing destination.
        else:
            os.link(output, slot.model)
    result = read_slot(root, slot.number)
    if result.model != slot.model or result.metadata != slot.metadata or result.needs_export:
        raise ValueError("Slot changed during preparation")
    return result


def occupied(root):
    try:
        safe_stat(root, folder=True)
        names = {entry.name for entry in root.iterdir()}
    except (OSError, LibraryError):
        return []
    return [number for number in range(500) if str(number) in names]


def unavailable(root, occupied_slots, playable):
    """Display only. Do not advertise file names, revisions or operations."""
    result = []
    for number in occupied_slots:
        if number in playable:
            continue
        try:
            params = snapshot(root, number).params
            row = {"slotIndex": number, "voiceChangerType": params["voiceChangerType"],
                   "name": _label(params.get("name"))}
            json.dumps(row, ensure_ascii=False).encode()
            result.append(row)
        except (OSError, ValueError, TypeError, KeyError, RecursionError, LibraryError):
            continue
    return result


def discover(root, numbers=None):
    slots = {}
    for number in occupied(root) if numbers is None else numbers:
        try:
            slots[number] = read_slot(root, number)
        except (OSError, ValueError, KeyError, RecursionError, LibraryError):
            # A bad or incomplete slot must not block other models.
            continue
    return slots
