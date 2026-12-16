"""Beatrice rc.0 adapter for dedicated Hybrid streams. No torch or DLL dependency."""
from functools import lru_cache
from pathlib import Path
import os
import tempfile

import numpy as np

if __package__:
    from .runtime import open_ort_session
    from .policy import gpu_ids, parse_mix
else:
    from runtime import open_ort_session
    from policy import gpu_ids, parse_mix

from voice_changer import beatrice_library as archive
from model_converter.beatrice import portable


CHUNKS = tuple(ms * 48 // 128 for ms in portable.BLOCKS)


@lru_cache(maxsize=1)
def _filters():
    with np.load(portable.TEMPLATE / "filters.npz", allow_pickle=False) as f:
        return f["down"], f["up"]


def _payload(slot, speaker, ms):
    if slot.metadata["isONNX"]:
        data = slot.model.read_bytes()
        if portable.inspect(data)[0] != ms or speaker:
            raise ValueError("Fixed Beatrice graph")
        return data
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        voices = archive.unpack(slot.model, folder)
        if voices != slot.metadata["speakers"]:
            raise ValueError("Speaker list changed")
        return portable.build(folder, len(voices), speaker, ms)


class Engine:
    can_share = False
    embedder_key = None
    beatrice = True

    def __init__(self, slot, profile, chunk, speaker):
        self.profile, self.chunk, self.speaker = profile, chunk, speaker
        self.stream = Stream(chunk, speaker)
        ids = gpu_ids(profile)
        mix = parse_mix(profile)
        ov_target = mix[0][0] if mix and mix[0][0].startswith("GPU.") else None
        if ov_target:
            i = int(ov_target.split(".")[1])
            if profile != f"mix-v{i}a-v{i}a-v{i}a":
                raise ValueError("Beatrice requires one OpenVINO FP32 device")
        elif not ids and profile not in ("cpu", "ort"):
            raise ValueError("Unexpected Beatrice profile")
        self.device = ov_target or ("CUDA" if ids else "CPU")
        self.ordinal = int(ov_target.split(".")[1]) if ov_target else ids[0] if ids else None
        payload = _payload(slot, speaker, chunk * 128 // 48)
        if profile == "cpu" or ov_target:
            if __package__:
                from .beatrice_ov import Session
            else:
                from beatrice_ov import Session
            self.session, self.assigned = Session(payload, self.device), {}
            self.runtime = "openvino"
        else:
            self.session, self.assigned = open_ort_session(
                "beatrice", payload, "CUDA" if ids else "ORT", os.environ.get("HYBRID_CUDA_DLL_DIR"),
                device_id=self.ordinal or 0, tf32=False)
            self.runtime = "onnxruntime"

    def reset(self):
        self.stream.reset()

    def warmup(self, frames, options):
        self.process(np.zeros(frames, np.int16), options)
        self.reset()

    def process(self, pcm, options):
        return self.stream.process(self.session, pcm, options)

    def info(self):
        return dict(device=self.device, profile=self.profile, family="BeatriceV2",
                    runtime=self.runtime, phasePrecision="fp64", deviceId=self.ordinal, precision="fp32",
                    assigned_nodes=self.assigned, lookaheadMs=60)

    def close(self):
        self.session = None


class Stream:
    """One stream's resampling, excitation history and overlap state."""

    def __init__(self, chunk, speaker):
        self.frames = chunk * 128
        self.speaker = speaker
        self.down, self.up = _filters()
        self.fade = np.sin(np.linspace(0, np.pi / 2, 480, dtype=np.float32)) ** 2
        self.reset()

    def reset(self):
        self.history = np.zeros(14400, np.float32)
        self.phase = np.zeros(1, np.float64)
        self.rng = np.random.RandomState(442)
        self.noise = np.empty(0, np.float32)
        self.tail = None

    def process(self, session, pcm, options):
        if pcm.shape != (self.frames,) or options.speaker != self.speaker:
            raise ValueError("Beatrice window or speaker changed")
        window = np.concatenate((self.history, pcm.astype(np.float32) / 32768))
        self.history = window[self.frames:].copy()
        wave = sum(np.convolve(window[i::3], taps, "same") for i, taps in enumerate(self.down))
        # Torch's CPU uniform generator takes the low 24 bits of MT19937.
        missing = window.size // 2 + 240 - self.noise.size
        bits = self.rng.randint(0, 2**32, missing, dtype=np.uint32)
        noise = np.concatenate((self.noise, (bits & 0xffffff).astype(np.float32) * (1. / 16777216)))
        self.noise = noise[self.frames // 2:].copy()
        audio, phase = session.run(["audio", "next_phase"], {
            "wave": wave[None, None], "noise": noise[None], "phase": self.phase,
            "shift_bins": np.array([options.pitch * 8], np.int64),
        })
        if (audio.shape != (window.size // 2,) or phase.shape != (1,) or not 0 <= phase[0] < 1
                or not np.isfinite(audio).all()):
            raise ValueError("Invalid Beatrice output")
        self.phase = phase
        signal = np.stack([np.convolve(audio, taps, "same") for taps in self.up], axis=1).ravel()
        result = signal[11520:11520 + self.frames + 480]
        if self.tail is not None:
            result[:480] = self.tail * (1 - self.fade) + result[:480] * self.fade
        self.tail = result[-480:].copy()
        return np.rint(np.clip(result[:-480] * 32768, -32768, 32767)).astype(np.int16)
