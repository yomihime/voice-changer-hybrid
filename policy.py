"""Hybrid stage permissions. Process policy is immutable until the next manual start."""

import os
import re
import sys
from importlib.util import find_spec

if __package__:
    from . import ov_gpu, rocm
else:
    import ov_gpu, rocm

# The client sends cuda-all (no suffix) for Ultra Quality A.
RTX_PROFILES = frozenset(("cuda-all", "cuda-all-e", "cuda-all-d", "cuda-all-f", "cuda-all-g"))
TORCH_RTX_RATES = (40000, 48000)
NATIVE_RTX_RATES = (32000, *TORCH_RTX_RATES)


def rtx_cache_value(name, minimum, maximum, default):
    raw = os.environ.get("VC_HYBRID_RTX_" + name, "")
    if len(raw) <= len(str(maximum)) and raw.isascii() and raw.isdecimal():
        value = int(raw)
        if minimum <= value <= maximum:
            return value
    return default


# The original all-CUDA ID remains the full-precision preset for old clients.
# Values are effective transformations per stage, so E/D/F/G can share Vec
# and D/F/G can share their phase-protected decoder.
PRECISION = {
    "cuda-all-e": {"vec": "e"},
    "cuda-all-d": {"vec": "e", "rvc": "d"},
    "cuda-all-f": {"vec": "e", "rvc": "d", "f0": "f"},
    "cuda-all-g": {"vec": "e", "rvc": "d", "f0": "g"},
}

ROUTES = {
    "cpu": ("CPU", "CPU", "CPU"),
    "cuda-vec": ("CUDA", "CPU", "CUDA"),
    "cuda": ("CPU", "CPU", "CUDA"),
    "cuda-all": ("CUDA", "CUDA", "CUDA"),
    "cuda-f0": ("CPU", "CUDA", "CPU"),
    "cuda-vec-only": ("CUDA", "CPU", "CPU"),
    "cuda-vec-f0": ("CUDA", "CUDA", "CPU"),
    "cuda-f0-rvc": ("CPU", "CUDA", "CUDA"),
    "cpu-compact": ("ORT", "ORT", "CPU"),
    "ort": ("ORT", "ORT", "ORT"),
    **dict.fromkeys(PRECISION, ("CUDA", "CUDA", "CUDA")),
}

STAGES = ("vec", "f0", "rvc")
# Stable wire format, no arbitrary provider names or driver options.
_CARD = r"(?:[0-9]|1[0-5])"
_MIX = re.compile("mix-" + "-".join(f"(c|o|n|r|g{_CARD}[{levels}]|v{_CARD}[ah])" for levels in ("ae", "afg", "ad"))
                  + r"(?:-q([aedfg]))?")


def quality_tier(profile):
    match = _MIX.fullmatch(profile)
    return match[4] if match else None


def ov_half(profile):
    match = _MIX.fullmatch(profile)
    return {k for k, t in zip(STAGES, match.groups()) if t.startswith("v") and t.endswith("h")} if match else set()


def parse_mix(profile):
    match = _MIX.fullmatch(profile) if isinstance(profile, str) else None
    if not match:
        return None
    tokens = dict(zip(STAGES, match.groups()))
    devices = tuple("GPU." + t[1:-1] if t.startswith("v") else {"c": "CPU", "o": "ORT", "n": "NPU", "r": "ROCm"}.get(t, "CUDA")
                    for t in tokens.values())
    transforms = {k: t[-1] for k, t in tokens.items() if t.startswith("g") and t[-1] != "a"}
    ordinals = {k: int(t[1:-1]) for k, t in tokens.items() if t.startswith("g")}
    return devices, transforms, ordinals


def rtx_preset(profile):
    """Canonical preset for a standard route on one card, including secondary GPUs."""
    if profile in RTX_PROFILES:
        return profile
    mix = parse_mix(profile)
    if not mix or mix[0] != ROUTES["cuda-all"] or len(set(mix[2].values())) != 1:
        return None
    tier = quality_tier(profile)
    if not tier and mix[2]["rvc"] == 0:
        return None  # Preserve an explicit custom primary-card route.
    for name in RTX_PROFILES:
        if mix[1] == PRECISION.get(name, {}) and tier in (None, "a" if name == "cuda-all" else name[-1]):
            return name
    return None


def uses_precision(profile):
    mix = parse_mix(profile)
    return bool(mix[1] if mix else profile in PRECISION)


def gpu_ids(profile):
    mix = parse_mix(profile)
    if mix:
        return tuple(sorted(set(mix[2].values())))
    return (0,) if "CUDA" in ROUTES.get(profile, ()) else ()


# A package can intentionally omit either runtime. A global installation must
# not make extra routes available in a managed Worker.
RUNTIMES = {
    "cpu": ("openvino", "onnxruntime"),
    "cuda": ("openvino", "onnxruntime"),
    "ov-only": ("openvino",),
    "ort-only": ("onnxruntime",),
    "cuda-only": ("onnxruntime",),
    "torch-cuda": ("torch",),
    "torch-ort": ("torch", "onnxruntime"),
    "torch-ov": ("torch", "openvino"),
    "torch-all": ("torch", "onnxruntime", "openvino"),
}
RUNTIMES["rtx-only"] = ("tensorrt_rtx_bindings",)
RUNTIMES.update({key.replace("torch-", "torch-rtx-"): value
                 for key, value in RUNTIMES.items() if key.startswith("torch-")})


def installed_runtimes():
    variant = os.environ.get("VC_HYBRID_VARIANT", "cuda")
    if variant not in RUNTIMES:
        raise ValueError("Unknown Hybrid runtime variant")
    names = {"torch": "torch", "ort": "onnxruntime", "ov": "openvino", "rtx": "tensorrt_rtx_bindings"}
    allowed = os.environ.get("VC_HYBRID_RUNTIMES", "rtx" if variant == "rtx-only" else "torch,ort,ov").split(",")
    if not set(allowed) <= names.keys() or len(allowed) != len(set(allowed)):
        raise ValueError("Invalid Hybrid runtime permissions")
    return tuple(names[key] for key in allowed if names[key] in RUNTIMES[variant]
                 and (sys.modules.get(names[key]) is not None or
                      (names[key] not in sys.modules and find_spec(names[key]))))


def cuda_available():
    """An installed provider alone is insufficient on machines without a driver."""
    try:
        import ctypes
        import onnxruntime as ort
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return False
        driver = (ctypes.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt"
                  else ctypes.CDLL("libcuda.so.1"))
        count = ctypes.c_int()
        return not driver.cuInit(0) and not driver.cuDeviceGetCount(ctypes.byref(count)) and count.value > 0
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


def cuda_devices():
    """The driver and ORT use the same visible ordinals, unlike nvidia-smi indices."""
    import ctypes as ct
    try:
        driver = (ct.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else ct.CDLL("libcuda.so.1"))
        count = ct.c_int()
        if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)):
            return []
        cards = []
        for ordinal in range(min(count.value, 16)):
            device, name = ct.c_int(), ct.create_string_buffer(256)
            if driver.cuDeviceGet(ct.byref(device), ordinal) or driver.cuDeviceGetName(name, len(name), device):
                label = f"CUDA {ordinal}"
            else:
                label = name.value.decode("utf-8", errors="replace")
            cards.append(dict(id=ordinal, name=label))
        return cards
    except (AttributeError, OSError, RuntimeError):
        return []


def standalone_devices():
    """The installed wheels alone do not establish usable RTX hardware."""
    if os.name != "nt":
        return []
    import ctypes as ct
    import tensorrt_rtx_bindings
    if __package__:
        from .rtx import supported
    else:
        from rtx import supported
    driver = ct.WinDLL("nvcuda.dll", winmode=0x800)
    version, device, major, minor, tcc = (ct.c_int() for _ in range(5))
    cards = cuda_devices()
    if driver.cuDriverGetVersion(ct.byref(version)) or version.value < 13000:
        return []
    result = []
    for card in cards:
        if (not driver.cuDeviceGet(ct.byref(device), card["id"])
                and all(not driver.cuDeviceGetAttribute(ct.byref(v), key, device)
                        for key, v in ((75, major), (76, minor), (35, tcc)))
                and not tcc.value and supported(card["name"], (major.value, minor.value))):
            result.append(dict(card, rtx=True))
    return result


def torch_devices():
    import torch
    if torch.version.hip or not torch.version.cuda or not torch.cuda.is_available():
        return []
    if __package__:
        from .rtx import supported
    else:
        from rtx import supported
    rtx = (os.name == "nt" and os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-rtx-")
           and os.environ.get("VC_HYBRID_PHASE64") != "1" and os.environ.get("VC_HYBRID_PITCH_BATCH") != "1")
    return [dict(id=i, name=torch.cuda.get_device_name(i),
                 rtx=rtx and supported(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)))
            for i in range(min(torch.cuda.device_count(), 16))]


def npu_available():
    try:
        import openvino as ov
        return any(d.split(".")[0] == "NPU" for d in ov.Core().available_devices)
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


class Policy:
    def __init__(self, initial):
        self.enabled = "VC_HYBRID_POLICY" in os.environ
        default_mask = "333" if initial.startswith("cuda") else "111"
        if not self.enabled and "VC_HYBRID_RUNTIMES" in os.environ and initial in ROUTES:
            # A fixed managed profile grants exactly its three devices.
            default_mask = "".join("2" if d == "CUDA" else "1" for d in ROUTES[initial])
        self.mask = os.environ.get("VC_HYBRID_POLICY", default_mask)
        if not re.fullmatch("[123]{3}", self.mask):
            raise ValueError("Invalid Hybrid execution policy")
        self.metrics = os.environ.get("VC_HYBRID_METRICS") == "1"
        variant = os.environ.get("VC_HYBRID_VARIANT", "cuda")
        self.native_rtx = variant == "rtx-only"
        self.torch_cuda = False
        modules = installed_runtimes()
        self.beatrice_ort = "onnxruntime" in modules
        self.beatrice_ov = "openvino" in modules
        devices = set()
        if "openvino" in modules:
            devices.add("CPU")
        if "onnxruntime" in modules:
            devices.add("ORT")
        graph = os.environ.get("VC_HYBRID_ACCEL") == "graph"
        # RTX adds an accelerator to Torch; it does not remove the base
        # package's ORT CUDA provider (also used by mixed warm-up routes).
        base_variant = variant.replace("torch-rtx-", "torch-", 1)
        self.ort_cuda = ("ORT" in devices and base_variant in ("cuda", "cuda-only", "torch-ort", "torch-all")
                         and (self.mask != "111" and cuda_available() if self.enabled else initial.startswith("cuda")))
        self.cards = []
        if self.native_rtx:
            if "tensorrt_rtx_bindings" not in modules or "1" in self.mask or not graph:
                raise ValueError("TensorRT-RTX requires its bindings and all three CUDA stages")
            if os.environ.get("VC_CHECK_RVC_IMPORTS") != "1":
                self.cards = standalone_devices()
                if not self.cards:
                    raise ValueError("TensorRT-RTX needs a compatible RTX GPU and CUDA 13 driver")
        if "torch" in modules and "1" not in self.mask and graph:
            try:
                self.cards = torch_devices()
            except (ImportError, AttributeError, OSError, RuntimeError):
                pass
            self.torch_cuda = bool(self.cards)
        if not devices and not self.torch_cuda and not self.native_rtx:
            if os.environ.get("VC_CHECK_RVC_IMPORTS") == "1" and "torch" in modules:
                # Package probing imports extensions with no user data or GPU session.
                self.torch_cuda = True
            elif "VC_HYBRID_VARIANT" in os.environ:
                raise ValueError("No permitted Hybrid runtime or compatible CUDA Graph device")
        self.cuda = self.ort_cuda or self.torch_cuda or self.native_rtx
        if not self.cards and self.enabled and self.ort_cuda:
            self.cards = cuda_devices()
        self.torch_only = self.torch_cuda and not devices
        self.rtx_cards = {c["id"] for c in self.cards if c.get("rtx")}
        self.runtimes = tuple(key for key, available in (
            ("torch", self.torch_cuda), ("rtx", bool(self.rtx_cards)), ("ort", self.ort_cuda or (self.beatrice_ort and self.mask != "222")),
            ("ov", self.beatrice_ov and (self.mask != "222" or "1" in os.environ.get("VC_HYBRID_OV_GPU", ""))))
            if available)
        if self.cuda:
            devices.add("CUDA")
        ov_mask = os.environ.get("VC_HYBRID_OV_GPU", "000")
        if not re.fullmatch("[01]{3}", ov_mask):
            raise ValueError("Invalid OpenVINO GPU policy")
        self.ov_mask = ov_mask
        self.ov_cards = ov_gpu.cards() if self.enabled and "CPU" in devices and "1" in ov_mask else []
        self.mixed_precision = bool(self.enabled and self.cuda and graph)
        npu = (self.enabled and "CPU" in devices and os.environ.get("VC_HYBRID_NPU") == "1"
               and npu_available())
        allow_rocm = (self.enabled and "ORT" in devices and os.environ.get("VC_HYBRID_ROCM") == "1"
                      and rocm.available())
        self._options = {}
        for stage, bit, ov_bit, levels in zip(STAGES, self.mask, ov_mask, ("ae", "afg", "ad")):
            choices = [tag for tag, device in (("c", "CPU"), ("o", "ORT")) if bit != "2" and device in devices]
            if bit != "1":
                for card in self.cards:
                    choices.extend(f"g{card['id']}{level}" for level in (levels if graph else "a"))
            if allow_rocm:
                choices.append("r")
            if npu:
                choices.append("n")
            if ov_bit == "1":
                for card in self.ov_cards:
                    choices.extend(f"v{card['id']}{level}" for level, key in (("a", "fp32"), ("h", "fp16"))
                                   if card[key])
            self._options[stage] = choices
        self.profiles = tuple(key for key, route in ROUTES.items() if (graph or key not in PRECISION) and all(
            device in devices and bit != ("1" if device == "CUDA" else "2")
            for bit, device in zip(self.mask, route)))
        if self.native_rtx:
            self.profiles = tuple(p for p in self.profiles if p in RTX_PROFILES)
            if self.cards and 0 not in self.rtx_cards:
                card = self.cards[0]["id"]
                self.profiles = tuple("mix-" + "-".join(f"g{card}{PRECISION.get(p, {}).get(k, 'a')}"
                                                         for k in STAGES) for p in self.profiles)
        if not self.ort_cuda and self.torch_cuda:
            self.profiles = tuple(p for p in self.profiles if "CUDA" not in ROUTES[p] or
                                  ROUTES[p] == ROUTES["cuda-all"])
        if self.enabled and not self.profiles and all(self._options.values()):
            # An ORT-only install can still satisfy a CPU/CUDA mask without OpenVINO.
            self.profiles = ("mix-" + "-".join(opts[0] for opts in self._options.values()),)
        if self.enabled and not self.profiles:
            raise ValueError("No device can satisfy the Hybrid execution policy")
        if not self.enabled and "VC_HYBRID_VARIANT" in os.environ:
            if initial not in self.profiles and not (initial.startswith("npu") and "CPU" in devices):
                raise ValueError("Hybrid profile requires unavailable components")
        self.initial = (initial if not self.enabled or initial in self.profiles else self.profiles[0])
        self.initial = self.cpu_default(self.initial)
        self.warm = ()
        if self.enabled:
            names = os.environ.get("VC_HYBRID_WARM_PROFILES", "")
            self.warm = tuple(names.split(",")) if names else ()
            if len(self.warm) > 3 or len(set(self.warm)) != len(self.warm):
                raise ValueError("Unsupported Hybrid startup profiles")
            for item in self.warm:
                pin, _, name = item.rpartition(":")
                if ((":" in item and pin not in self.runtimes) or
                        not (name in self.profiles or self._allows_mix(name, True))):
                    raise ValueError("Unsupported Hybrid startup profiles")
            self.warm = tuple(dict.fromkeys(self.cpu_default(item) for item in self.warm))

    def cpu_default(self, name):
        if not self.enabled or os.environ.get("VC_HYBRID_CPU_DEFAULT") != "g":
            return name
        candidate = {"cpu": "mix-c-c-c-qg", "ort": "mix-o-o-o-qg", "cpu-compact": "mix-o-o-c-qg"}.get(name)
        return candidate if candidate and self._allows_mix(candidate, True) else name

    def available(self, base):
        if base.engine is not None and base.precision_supported:
            return self.profiles
        return tuple(name for name in self.profiles if name not in PRECISION)

    def _allows_mix(self, profile, precision):
        match = _MIX.fullmatch(profile) if isinstance(profile, str) else None
        return bool(self.enabled and match and all(t in self._options[stage] for stage, t in
                    zip(STAGES, match.groups())) and (precision or not uses_precision(profile)))

    def _unavailable_rocm(self, base):
        if "r" not in self._options["rvc"] or not rocm.use_hip() or base.engine is None:
            return ()
        blocked = []
        if getattr(base.engine, "embedder_key", None):
            blocked.append("vec")
        if base.slot in base.slots and base.slots[base.slot].checkpoint is None and rocm.detect()[0] is None:
            blocked.append("rvc")
        return blocked

    def compatible(self, slot, profile, preference="auto", *, embedder=None):
        """Resolve a complete route. A pin never permits a move to another device."""
        mix = parse_mix(profile)
        route = mix[0] if mix else ROUTES.get(profile)
        if route is None or "ROCm" in route:
            if preference != "auto":
                raise ValueError("Runtime override unavailable")
            return "mixed"
        if self.native_rtx:
            if (preference not in ("auto", "rtx") or not rtx_preset(profile) or embedder
                    or gpu_ids(profile)[0] not in self.rtx_cards or not slot.metadata.get("f0")
                    or slot.metadata.get("samplingRate") not in NATIVE_RTX_RATES):
                raise ValueError("Standalone TensorRT-RTX requires a 32/40/48 kHz RVC v2 F0 model and a supported preset")
            return "rtx"
        if preference == "rtx" and (
                not rtx_preset(profile) or gpu_ids(profile)[0] not in self.rtx_cards
                or not slot.metadata.get("f0") or slot.metadata.get("samplingRate") not in TORCH_RTX_RATES):
            raise ValueError("TensorRT-RTX unavailable for this GPU, model or profile")
        if (self.torch_cuda and preference in ("auto", "torch", "rtx") and slot.checkpoint and not embedder
                and route == ROUTES["cuda-all"] and (not mix or len(set(mix[2].values())) == 1)):
            return "torch"
        ort = any(d in ("ORT", "CUDA") for d in route)
        ov = any(d not in ("ORT", "CUDA") for d in route)
        selected = "mixed" if ort and ov else "ort" if ort else "ov"
        if (not self.enabled and preference == "auto" and "VC_HYBRID_VARIANT" not in os.environ
                and "VC_HYBRID_RUNTIMES" not in os.environ):
            return selected  # Standalone legacy profiles validate via the engine.
        if (preference not in ("auto", selected) or ("CUDA" in route and not self.ort_cuda)
                or (ort and not self.beatrice_ort) or (ov and not self.beatrice_ov)):
            raise ValueError("Runtime unavailable for this device or model")
        return selected

    def permits_slot(self, profile):
        # Check device/stage authorization now. Decoder precision is checked
        # against the requested voice during preparation, never the old one.
        if profile == "recommended":
            return "cuda-all-e" in self.profiles
        return profile in self.profiles or self._allows_mix(profile, True)

    def permits(self, base, profile, *, shared=False):
        if self.native_rtx and not rtx_preset(profile):
            return False
        if self.torch_cuda and not self.ort_cuda:
            mix = parse_mix(profile)
            if mix and "CUDA" in mix[0] and (mix[0] != ROUTES["cuda-all"] or len(set(mix[2].values())) != 1):
                return False
        # Experimental accelerators have no shareable graph here.
        if shared and (route := parse_mix(profile)) and {"NPU", "ROCm"}.intersection(route[0]):
            return False
        if (route := parse_mix(profile)) and "ROCm" in route[0]:
            blocked = self._unavailable_rocm(base)
            if any(stage in blocked and device == "ROCm" for stage, device in zip(STAGES, route[0])):
                return False
        return profile in self.available(base) or self._allows_mix(
            profile, base.engine is not None and base.precision_supported)

    def describe(self, base, capacity):
        if base.profile not in ROUTES and not parse_mix(base.profile):
            return None
        profiles = self.available(base) if self.enabled else (base.profile,)
        shared = profiles if capacity and self.enabled else ((base.profile,) if capacity else ())
        extra = {}
        if self.enabled:
            precise = base.engine is not None and base.precision_supported
            options = {k: [t for t in values if precise or not t.startswith("g") or t.endswith("a")]
                       for k, values in self._options.items()}
            for stage in self._unavailable_rocm(base):
                options[stage].remove("r")
            extra.update(stageOptions=options, cudaDevices=self.cards, qualityTiers=list("aedfg"),
                         runtimes=list(self.runtimes), cudaRuntimes=[key for key, ok in
                         (("torch", self.torch_cuda), ("rtx", bool(self.rtx_cards)), ("ort", self.ort_cuda)) if ok],
                         sharedRuntimes=list(self.runtimes) if capacity else [])
            if self.ov_cards:
                extra.update(openvinoDevices=self.ov_cards)
        return dict(version=1, policy=self.mask, cuda=self.cuda, profiles=profiles, **extra,
                    sharedProfiles=shared, defaultProfile=base.profile,
                    warmProfiles=(list(dict.fromkeys([base.profile, *(key.split(":")[-1] for key in base.routes)]))
                                  if base.engine else []))


def beatrice_profiles(policy):
    # All Beatrice networks use one device. Respect every stage's mask.
    result = []
    if "2" not in policy.mask:
        if policy.beatrice_ov:
            result.append("cpu")
        if policy.beatrice_ort:
            result.append("ort")
    if policy.beatrice_ort and "1" not in policy.mask and getattr(policy, "ort_cuda", policy.cuda):
        for card in policy.cards or [{"id": 0}]:
            i = card["id"]
            result.append(f"mix-g{i}a-g{i}a-g{i}a" if i else "cuda-all")
    for card in beatrice_ov_cards(policy):
        i = card["id"]
        result.append(f"mix-v{i}a-v{i}a-v{i}a")
    return tuple(result)


def beatrice_ov_cards(policy):
    if not policy.beatrice_ov or policy.ov_mask != "111":
        return []
    return [card for card in policy.ov_cards if card["fp32"]]


def describe_beatrice(rt):
    choices = rt.beatrice_profiles
    return dict(version=1, policy=rt.policy.mask, cuda=any(gpu_ids(p) for p in choices),
                profiles=choices, defaultProfile=choices[0], sharedProfiles=[], warmProfiles=[rt.profile],
                cudaDevices=rt.policy.cards, openvinoDevices=beatrice_ov_cards(rt.policy), family="BeatriceV2")
