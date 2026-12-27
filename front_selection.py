"""Session preferences for Hybrid RVC. Choices are IDs, never client paths."""
from pathlib import Path
import struct

# Family, installed filename, tensor count. A fixed record stream, not a serialized Python object.
VARIANTS = {
    "v384": ("vec", "contentvec_384.pth", 210),
    "w256": ("f0", "rmvpe_256.pth", 623),
    "core32": ("f0", "rmvpe_core32.pth", 623),
}
SIZES = {"v384": 151188044, "w256": 62472632, "core32": 81924536}
SOURCES = {
    "vec": "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96",
    "f0": "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193",
}
FILES = {filename: tag for tag, (_, filename, _) in VARIANTS.items()}
HEADER = struct.Struct("<8s16s32sQ32s")
MAGIC = b"VCFRONT1"
DEFAULT = "full.full"
VEC_PT = ("hubert_base.pt", VARIANTS["v384"][1])
PITCH_PT = ("rmvpe.pt", VARIANTS["w256"][1], VARIANTS["core32"][1])


def present(path, tag):
    """Cheap inventory. Full record and digest validation happens on import and use."""
    try:
        if not path.is_file() or path.is_symlink():
            return False
        with path.open("rb") as fp:
            magic, kind, base, length, _ = HEADER.unpack(fp.read(HEADER.size))
            return (magic == MAGIC and kind == tag.encode().ljust(16, b"\0")
                    and base.hex() == SOURCES[VARIANTS[tag][0]]
                    and HEADER.size + length == SIZES[tag] and fp.seek(0, 2) == SIZES[tag])
    except (OSError, struct.error):
        return False


def installed(pretrain):
    root = Path(pretrain)
    options = {}
    for name, files in (("vec", VEC_PT), ("f0", PITCH_PT)):
        source = root / files[0]
        full = source.is_file() and not source.is_symlink()
        choices = ["full"] if full else []
        for filename in files[1:]:
            kind = FILES[filename]
            if (full or kind != "core32") and present(root / filename, kind):
                choices.append(kind)
        if not choices:
            return {}
        options[name] = choices
    return options


def preferred(options):
    return options["vec"][0] + "." + options["f0"][0] if options else DEFAULT


def check(options, pair):
    if pair == DEFAULT and not options:
        return DEFAULT
    if isinstance(pair, str) and len(pair) <= 20:
        vec, _, pitch = pair.partition(".")
        if vec in options.get("vec", ()) and pitch in options.get("f0", ()):
            return pair
    raise ValueError("Hybrid weights unavailable")


def unpack(options, text, fallback):
    """An optional suffix makes a window/profile/weight change one atomic warm-up."""
    value, sep, pair = text.partition("@")
    if not sep:
        return value, fallback
    if not options:
        raise ValueError("Hybrid weights unavailable")
    return value, check(options, pair)


def _path_owner(engine):
    # Native RTX wraps a Runtime. On a direct Runtime, route is a device tuple.
    runtime = getattr(engine, "runtime", None)
    route = getattr(runtime, "route", None)
    return route if hasattr(route, "paths") else runtime


def effective(engine, selection):
    paths = getattr(_path_owner(engine), "paths", {})
    vec, pitch = selection.split(".")
    if getattr(engine, "embedder_key", None):
        vec = "override"
    if pitch == "core32" and getattr(paths.get("f0"), "name", "") != PITCH_PT[2]:
        pitch = "full"
    return vec + "." + pitch


def apply(engine, pretrain, selection):
    """Set paths on the new engine before any warm-up. No global mutable configuration."""
    if selection == DEFAULT:
        return
    check(installed(pretrain), selection)
    runtime = _path_owner(engine)
    for family, choice, filename in zip(("vec", "f0"), selection.split("."), (VEC_PT[0], PITCH_PT[0])):
        runtime.paths[family] = Path(pretrain) / (filename if choice == "full" else VARIANTS[choice][1])
    runtime.core32 = selection.endswith(".core32")


def resolve_pitch(runtime, frames):
    """The core stores only center rows. Wider windows always require the full file."""
    if getattr(runtime, "core32", False):
        runtime.paths["f0"] = runtime.paths["f0"].with_name(
            PITCH_PT[2] if frames == 24 * 480 else PITCH_PT[0])
