"""48 kHz mono timeline. Only the decoder view loses its leading context."""
from dataclasses import dataclass
from math import pi, gcd
from functools import lru_cache

import numpy as np


# Transport units are 128 samples, feature frames are 20 ms. Their
# smallest common block at 48 kHz is 40 ms.
BLOCKS = tuple(ms * 48 for ms in range(40, 1001, 40))
HOP = 480
OVERLAP = 85 * 48
SEARCH = 576
# Prefer the middle of the search interval when several pitch periods
# correlate similarly. A unique strong peak can still win at either end.
SOLA_COST = .25 * np.abs(np.linspace(-1., 1., SEARCH + 1))
# A 20 ms feature hop separates the expanded unit grid from the input end.
ENVELOPE_LAG = 2 * HOP
DECODER_HISTORY = 400 * 48
CONTEXT = 3000 * 48
# The decoder sees 80 ms more than its graph length. Reserve 40 ms
# extra so that 100 ms fades + 12 ms of SOLA search always fit.
GRAPH_PREFIX = 160 * 48
# RMVPE includes the right edge. Match the 10 ms grid to the expanded L12
# units by reading three frames earlier, without delaying the output clock.
PITCH_LAG = 3
PITCH_ANALYSIS = 560 * 48  # plus 7 hops from the graph convention = 630 ms
FADE_RESERVE = 40 * 48
# 97-tap causal low-pass with a 48-sample group delay, decimated by three.
DELAY = 48
_t = np.arange(-DELAY, DELAY + 1)
_kernel = np.sinc(_t * (7200 / 24000)) * np.kaiser(len(_t), 8.0)
FIR = (_kernel / _kernel.sum()).astype(np.float32)
CONTEXTS = tuple(ms * 48 for ms in (160, 240, 320, 480, 640, 800, 1000, 1200, 1500, 1800, 2000, 2500, 2740, *range(3000, 10001, 500)))
OVERLAPS = tuple(ms * 48 for ms in (10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 100))
GRAPH_FRAMES = frozenset(block + extra - GRAPH_PREFIX + FADE_RESERVE
                         for block in BLOCKS for extra in CONTEXTS) | frozenset(BLOCKS)


@dataclass(frozen=True)
class Window:
    block: int
    extra: int = CONTEXT
    overlap: int = OVERLAP

    def __post_init__(self):
        if self.extra not in CONTEXTS or self.overlap not in OVERLAPS:
            raise ValueError("Unsupported Hybrid context or crossfade")
        if self.block not in BLOCKS:
            raise ValueError("Hybrid requires 40 to 1000 ms in steps of 40 ms at 48 kHz")

    @property
    def hop(self):
        return self.block // HOP

    @property
    def graph_frames(self):
        # The feature and pitch stages see the full requested context.
        return self.block + self.extra - GRAPH_PREFIX + FADE_RESERVE

    @property
    def full(self):
        # Reserve a fixed SOLA budget so changing the fade does not recompile.
        return self.graph_frames // HOP + 23

    @property
    def decoder_graph_frames(self):
        # Keep the long content window independent of the bounded decoder.
        return min(self.graph_frames, self.block + DECODER_HISTORY - 8 * HOP)

    @property
    def decoded(self):
        return self.decoder_graph_frames // HOP + 8

    @property
    def pitch_graph_frames(self):
        # Include at least 110 ms beyond each new block. For long blocks the
        # decoder reads older F0 from the lane's untransposed rolling history.
        return min(self.graph_frames, max(PITCH_ANALYSIS, self.block + 4 * HOP))

    @property
    def pitch_window(self):
        return self.pitch_graph_frames // HOP + 7


def coarse_pitch(hz):
    low, high = np.log1p(np.array([50., 1100.]) / 700.)
    bins = 1 + (np.log1p(hz / 700.) - low) * (254 / (high - low))
    return np.rint(np.clip(bins, 1, 255)).astype(np.int64)


def match_level(wet, dry, mix):
    """Interpolate local RMS ratios on the aligned grid. Never boost silence."""
    if mix == 1:
        return wet
    def envelope(x):
        frames = x.reshape(-1, HOP)
        power = (frames * frames).mean(axis=1)
        return np.sqrt(np.convolve(np.pad(power, 2, mode="edge"), np.ones(5) / 5, mode="valid"))
    src, dst = envelope(dry), envelope(wet)
    ratio = np.clip(src / np.maximum(dst, 1e-4), 0., 4.)
    ratio[dst < 1e-4] = np.minimum(1., ratio[dst < 1e-4])
    centers = (np.arange(len(src)) + .5) * HOP
    return wet * np.interp(np.arange(len(wet)), centers, ratio ** (1 - mix)).astype(np.float32)


@lru_cache(maxsize=2)
def _phases(hop):
    """Polyphase windowed sinc for the 3/2 and 6/5 decoder ratios."""
    step = gcd(hop, HOP)
    positions = np.arange(HOP // step) * (hop / HOP)
    taps = np.arange(-23, 25)
    shifts = positions.astype(int)
    delta = taps[None, :] - (positions - shifts)[:, None]
    weights = np.sinc(delta) * (.5 + .5 * np.cos(pi * delta / 24))
    weights /= weights.sum(axis=1, keepdims=True)
    return hop // step, shifts, weights.astype(np.float32)


def decoder_pcm(decoded, frames):
    """Bring a complete 10 ms grid to the 48 kHz SOLA timeline."""
    hop, remainder = divmod(decoded.size, frames)
    if remainder or hop not in (320, 400, HOP):
        raise ValueError("Unexpected RVC decoder output length")
    if hop == HOP:
        return decoded.reshape(-1)
    stride, shifts, weights = _phases(hop)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(decoded.reshape(-1), (23, 24), mode="edge"), 48)
    output = np.empty((frames * HOP // len(shifts), len(shifts)), np.float32)
    for i, offset in enumerate(shifts):
        output[:, i] = windows[offset::stride] @ weights[i]
    return output.reshape(-1)


class Timeline:
    def __init__(self, window, seed):
        self.window = window
        self.fade = np.sin(np.linspace(0, pi / 2, window.overlap, dtype=np.float32)) ** 2
        self.position = 0
        self.raw = np.zeros(window.full * HOP + len(FIR) - 1, np.float32)
        self.audio = np.zeros(window.full * 160, np.float32)
        self.pitch = np.zeros(window.full, np.float32)
        self.tail = None
        self.offset = 0
        self.rng = np.random.default_rng(seed)
        self.noise = None
        self.excitation = None
        self.phase = 0.

    def push(self, pcm):
        n = self.window.block
        self.raw[:-n] = self.raw[n:]
        self.raw[-n:] = pcm.astype(np.float32) / 32768.
        # FIR windows end at input indices 0, 3, 6 ... relative to this block.
        windows = np.lib.stride_tricks.sliding_window_view(
            self.raw[-n - len(FIR) + 1:], len(FIR)
        )[::3]
        self.audio[:-n//3] = self.audio[n//3:]
        self.audio[-n//3:] = windows @ FIR
        h = self.window.hop
        self.pitch[:-h] = self.pitch[h:]
        self.pitch[-h:] = 0
        self.position += n

    def update_pitch(self, hz, semitones):
        n = self.window.pitch_window
        if hz.size != n + 1 or np.any(hz < 0) or np.any(hz > 8000):
            raise ValueError("Invalid RMVPE result")
        # Centered RMVPE includes both boundaries of this window.
        self.pitch[-(n + 1):] = hz.reshape(-1)
        aligned = self.pitch[-self.window.decoded - PITCH_LAG:-PITCH_LAG]
        return aligned * np.float32(2 ** (semitones / 12))

    def sources(self, hz, phase_sum=None):
        """Explicit sources only for graphs prepared with the streaming converter."""
        frames = self.window.decoded
        hop = self.window.hop
        if self.noise is None:
            self.noise = self.rng.standard_normal((1, 192, frames), dtype=np.float32)
            self.excitation = self.rng.standard_normal((1, frames * HOP, 1), dtype=np.float32)
        else:
            self.noise[:, :, :-hop] = self.noise[:, :, hop:]
            self.noise[:, :, -hop:] = self.rng.standard_normal((1, 192, hop), dtype=np.float32)
            block = self.window.block
            self.excitation[:, :-block] = self.excitation[:, block:]
            self.excitation[:, -block:] = self.rng.standard_normal((1, block, 1), dtype=np.float32)
        phase = np.full((1, 1, 1), self.phase * 2 * pi, np.float32)
        if phase_sum is None:
            phase_sum = float(hz[:hop].sum(dtype=np.float64))
        self.phase = (self.phase + phase_sum / 100) % 1.
        return dict(noise=self.noise, excitation=self.excitation, phase=phase)

    def join(self, decoded, mix, mode="rms"):
        n = self.window.block
        if decoded.size != self.window.decoded * HOP:
            raise ValueError("Expected a 48 kHz RVC v2 window")
        overlap = self.window.overlap
        wet = decoded.reshape(-1)
        if mode == "rms":
            lag = DELAY + ENVELOPE_LAG
            reference = self.raw[-decoded.size - lag:-lag]
            wet = match_level(wet, reference, mix)
        elif mode == "sqrt":
            end = len(self.raw) - overlap
            dry = self.raw[end - n:end]
            wet = wet * np.mean(dry * dry) ** .25
        elif mode != "off":
            raise ValueError("Invalid volume mode")
        candidate = wet[-n - overlap - SEARCH:]
        offset = 0
        if self.tail is not None:
            # Normalized SOLA, once per block. Retain the unweighted tail.
            search = candidate[:overlap + SEARCH]
            corr = np.correlate(search, self.tail, mode="valid")
            power = np.concatenate(([0.], np.cumsum(search * search, dtype=np.float64)))
            energy = np.maximum(power[overlap:] - power[:-overlap], 1e-10)
            tail_energy = np.dot(self.tail, self.tail)
            if tail_energy > 1e-8 and corr.max() > 0:
                score = corr / np.sqrt(energy) - np.sqrt(tail_energy) * SOLA_COST
                score[corr <= 0] = -np.inf
                offset = int(np.argmax(score))
        block = candidate[offset:offset+n].copy()
        if self.tail is None:
            block[:overlap] *= self.fade
        else:
            block[:overlap] = self.tail * (1 - self.fade) + block[:overlap] * self.fade
        self.tail = candidate[offset+n:offset+n+overlap].copy()
        self.offset = offset
        return block
