"""Hybrid stage permissions. Process policy is immutable until the next manual start."""

import os
import re
import sys
from importlib.util import find_spec

if __package__:
    from . import ov_gpu, rocm
else:
    import ov_gpu, rocm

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
_MIX = re.compile("mix-" + "-".join(f"(c|o|n|r|g{_CARD}[{levels}]|v{_CARD}[ah])" for levels in ("ae", "afg", "ad")))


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
}


def installed_runtimes():
    variant = os.environ.get("VC_HYBRID_VARIANT", "cuda")
    if variant not in RUNTIMES:
        raise ValueError("Unknown Hybrid runtime variant")
    return tuple(name for name in RUNTIMES[variant]
                 if sys.modules.get(name) is not None or (name not in sys.modules and find_spec(name)))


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


def npu_available():
    try:
        import openvino as ov
        return any(d.split(".")[0] == "NPU" for d in ov.Core().available_devices)
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


class Policy:
    def __init__(self, initial):
        self.enabled = "VC_HYBRID_POLICY" in os.environ
        self.mask = os.environ.get("VC_HYBRID_POLICY", "333" if initial.startswith("cuda") else "111")
        if not re.fullmatch("[123]{3}", self.mask):
            raise ValueError("Invalid Hybrid execution policy")
        self.metrics = os.environ.get("VC_HYBRID_METRICS") == "1"
        variant = os.environ.get("VC_HYBRID_VARIANT", "cuda")
        modules = installed_runtimes()
        self.beatrice_ort = "onnxruntime" in modules
        self.beatrice_ov = "openvino" in modules
        devices = set()
        if "openvino" in modules:
            devices.add("CPU")
        if "onnxruntime" in modules:
            devices.add("ORT")
        self.cuda = ("ORT" in devices and variant in ("cuda", "cuda-only") and
                     (self.mask != "111" and cuda_available() if self.enabled else initial.startswith("cuda")))
        if self.cuda:
            devices.add("CUDA")
        graph = os.environ.get("VC_HYBRID_ACCEL") == "graph"
        self.cards = cuda_devices() if self.enabled and self.cuda else []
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
        if self.enabled and not self.profiles and all(self._options.values()):
            # An ORT-only install can still satisfy a CPU/CUDA mask without OpenVINO.
            self.profiles = ("mix-" + "-".join(opts[0] for opts in self._options.values()),)
        if self.enabled and not self.profiles:
            raise ValueError("No device can satisfy the Hybrid execution policy")
        if not self.enabled and "VC_HYBRID_VARIANT" in os.environ:
            if initial not in self.profiles and not (initial.startswith("npu") and "CPU" in devices):
                raise ValueError("Hybrid profile requires unavailable components")
        self.initial = (initial if not self.enabled or initial in self.profiles else self.profiles[0])
        self.warm = ()
        if self.enabled:
            names = os.environ.get("VC_HYBRID_WARM_PROFILES", "")
            self.warm = tuple(names.split(",")) if names else ()
            if len(self.warm) > 3 or len(set(self.warm)) != len(self.warm) or not all(name in self.profiles or self._allows_mix(name, True) for name in self.warm):
                raise ValueError("Unsupported Hybrid startup profiles")

    def available(self, base):
        if base.engine is not None and base.precision_supported:
            return self.profiles
        return tuple(name for name in self.profiles if name not in PRECISION)

    def _allows_mix(self, profile, precision):
        match = _MIX.fullmatch(profile) if isinstance(profile, str) else None
        return bool(self.enabled and match and all(t in self._options[stage] for stage, t in
                    zip(STAGES, match.groups())) and (precision or not uses_precision(profile)))

    def permits(self, base, profile, *, shared=False):
        # Experimental accelerators have no shareable graph here.
        if shared and (route := parse_mix(profile)) and {"NPU", "ROCm"}.intersection(route[0]):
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
            extra.update(stageOptions=options, cudaDevices=self.cards)
            if self.ov_cards:
                extra.update(openvinoDevices=self.ov_cards)
        return dict(version=1, policy=self.mask, cuda=self.cuda, profiles=profiles, **extra,
                    sharedProfiles=shared, defaultProfile=base.profile,
                    warmProfiles=([base.profile, *list(base.routes)] if base.engine else []))


def beatrice_profiles(policy):
    # All Beatrice networks use one device. Respect every stage's mask.
    result = []
    if "2" not in policy.mask:
        if policy.beatrice_ov:
            result.append("cpu")
        if policy.beatrice_ort:
            result.append("ort")
    if policy.beatrice_ort and "1" not in policy.mask and policy.cuda:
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
