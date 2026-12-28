"""48 kHz mono timeline. Only the decoder view loses its leading context."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import pi, gcd
from functools import lru_cache, wraps
from pathlib import Path
import re
import threading

import numpy as np


class Preparation:
    """Opt-in IPC, independent of the audio lock and the PCM timeline."""
    def __init__(self):
        self.send = None
        self.local = threading.local()
        self._cuda = threading.Condition()
        self._lanes = 0
        self._building = False

    @contextmanager
    def playback(self):
        # Active streams still run concurrently. A background upload or
        # graph capture may take the device only in a gap between packets.
        with self._cuda:
            self._lanes += 1
            self._cuda.wait_for(lambda: not self._building)
        try:
            yield
        finally:
            with self._cuda:
                self._lanes -= 1
                self._cuda.notify_all()

    @contextmanager
    def device_step(self):
        if not getattr(self.local, "live", None):
            yield
            return
        with self._cuda:
            while self._lanes or self._building:
                self.local.live("wait", "", 0, 0)
                self._cuda.wait(.1)
            self._building = True
        try:
            yield
        finally:
            with self._cuda:
                self._building = False
                self._cuda.notify_all()

    def step(self, phase, stage=""):
        live = getattr(self.local, "live", None)
        if live:
            live(phase, stage, *getattr(self.local, "count", (0, 0)))
        elif self.send and getattr(self.local, "active", False):
            self.send(phase, stage, *getattr(self.local, "count", (0, 0)))

    def track(self, function):
        @wraps(function)
        def call(*args, **kwargs):
            if not self.send or getattr(self.local, "active", False):
                return function(*args, **kwargs)
            self.local.active = True
            self.local.count = (0, 0)
            try:
                self.step("predict" if kwargs.get("preview") else "load")
                return function(*args, **kwargs)
            finally:
                self.step("idle")
                self.local.active = False
        return call


preparation = Preparation()


# Transport units are 128 samples, feature frames are 20 ms. Their
# smallest common block at 48 kHz is 40 ms.
BLOCKS = tuple(ms * 48 for ms in range(40, 1001, 40))
HOP = 480
OVERLAP = 85 * 48
SEARCH = 576
# Prefer the middle of the search interval when several pitch periods
# correlate similarly. A unique strong peak can still win at either end.
SOLA_COST = .25 * np.abs(np.linspace(-1., 1., SEARCH + 1))
# Break near ties between adjacent pitch periods without locking onto an
# old lag. Keep the penalty bounded so a clear new peak can still win.
SOLA_DRIFT = .06 * np.minimum(1., np.abs(np.arange(-SEARCH, SEARCH + 1)) / (3 * 48))
# Near silence a tiny change can pick a different pitch period and move
# the next several tails. Re-anchor only after 60 ms on both sides.
# Check peaks separately so short attacks still use the correlation.
QUIET_POWER = 10 ** (-48 / 10)
QUIET_PEAK = 10 ** (-35 / 20)
WSOLA_WINDOW = np.hanning(2 * HOP).astype(np.float32)
WSOLA_RADIUS = 3 * 48
WSOLA_STEP = 2 * 48
# A 20 ms feature hop separates the expanded unit grid from the input end.
ENVELOPE_LAG = 2 * HOP
DECODER_HISTORY = 400 * 48
# Native samples per 10 ms -> (stride, kernel width, symmetric padding).
# These are the two validated four-stage RVC v2 generators.
UPSAMPLERS = {
    400: ((10, 16, 3), (10, 16, 3), (2, 4, 1), (2, 4, 1)),
    480: ((12, 24, 6), (10, 20, 5), (2, 4, 1), (2, 4, 1)),
}
SAMPLE_CUTS_40K = (100, 1600, 3400, 6800)
# A/E/D/F/G caps across RVC runtimes. Smaller extra windows still take priority.
TIER_HISTORY_MS = {"A": 9960, "E": 2960, "D": 1600, "F": 800, "G": 400}
CUDA_HISTORY_MS = TIER_HISTORY_MS  # Compatibility with earlier tooling.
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


def native_grid(path):
    """Cache hint only. The graph pass verifies the actual sampling grid."""
    # Our converter emits the grid first and writes metadata after the weights.
    # Also recognize old 40 kHz exports before adding their explicit sources.
    with Path(path).open("rb") as stream:
        if b"vc_excitation_grid" in stream.read(8192):
            return True
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 8192))
        return re.search(rb'"samplingRate"\s*:\s*40000\b', stream.read(8192)) is not None


@dataclass(frozen=True)
class Window:
    block: int
    extra: int = CONTEXT
    overlap: int = OVERLAP
    history: int = DECODER_HISTORY
    fast_waveform: bool = False
    short_pitch_tier: str | None = None

    def __post_init__(self):
        if self.extra not in CONTEXTS or self.overlap not in OVERLAPS:
            raise ValueError("Unsupported Hybrid context or crossfade")
        if self.block not in BLOCKS:
            raise ValueError("Hybrid requires 40 to 1000 ms in steps of 40 ms at 48 kHz")

    @property
    def local_overlap(self):
        return self.block >= self.overlap + SEARCH

    @property
    def hop(self):
        return self.block // HOP

    @property
    def graph_frames(self):
        # The feature stage sees the full requested context.
        return self.block + self.extra - GRAPH_PREFIX + FADE_RESERVE

    @property
    def full(self):
        # Reserve a fixed SOLA budget so changing the fade does not recompile.
        return self.graph_frames // HOP + 23

    @property
    def decoder_graph_frames(self):
        # Keep the long content window independent of the bounded decoder.
        return min(self.graph_frames, self.block + self.history - 8 * HOP)

    @property
    def decoded(self):
        return self.decoder_graph_frames // HOP + 8

    @property
    def waveform(self):
        # G trades some convolution warm-up for speed. Even its 200 ms
        # covers 100 ms fade, 12 ms search and RMS interpolation margins.
        margin = 20 if self.fast_waveform else DECODER_HISTORY // HOP
        return min(self.decoded, self.hop + margin)

    @property
    def phase_anchor(self):
        # Nearest 10 ms boundary to the nominal overlap midpoint. The previous
        # window contains the same instant exactly one block further right.
        return self.decoded - self.hop - (self.overlap + SEARCH + HOP) // (2 * HOP)

    @property
    def short_pitch(self):
        # At 200 ms, 32 RMVPE frames still leave 110 ms of history.
        # Shorter blocks showed contour regressions at the same window.
        # Keep user-selected short contexts unchanged as well.
        if self.short_pitch_tier == "E":
            return self.hop == 20 and self.extra == CONTEXT
        return (self.short_pitch_tier in ("D", "F", "G") and self.hop == 20
                and self.graph_frames > 24 * HOP)

    @property
    def pitch_graph_frames(self):
        # Include at least 110 ms beyond each new block. For long blocks the
        # decoder reads older F0 from the lane's untransposed rolling history.
        # RMVPE pads to multiples of 32 frames. Keep the normal window when
        # 31 hops plus the right endpoint would leave too little overlap.
        if self.short_pitch:
            return 24 * HOP
        return min(self.graph_frames, max(PITCH_ANALYSIS, self.block + 4 * HOP))

    @property
    def pitch_window(self):
        return self.pitch_graph_frames // HOP + 7


def coarse_pitch(hz):
    low, high = np.log1p(np.array([50., 1100.]) / 700.)
    bins = 1 + (np.log1p(hz / 700.) - low) * (254 / (high - low))
    return np.rint(np.clip(bins, 1, 255)).astype(np.int64)


def refine_high_pitch(pitch, wave, *, torch=None):
    """Refine existing stable notes only, before transposition and phase integration.

    Both the staged NumPy path and the captured CUDA graph use a centred
    40 ms window. Do not invent pitch at note boundaries or pad-edge frames.
    """
    p = pitch.reshape(-1)
    if len(wave) != (len(p) - 1) * 160:
        raise ValueError("Invalid pitch window")
    if torch is None:
        if not np.any(p > 225):
            return pitch
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, 320), 640)[::160]
        window = np.hanning(641)[:-1].astype(np.float32)
        lags = np.arange(82)
        rows = np.arange(p.size)
    else:
        frames = torch.nn.functional.pad(wave, (320, 320)).unfold(0, 640, 160)
        window = torch.hann_window(640, device=p.device)
        lags = torch.arange(82, device=p.device)
        rows = torch.arange(p.numel(), device=p.device)

    xp = np if torch is None else torch

    def correlation(x):
        spectrum = xp.fft.rfft(x, n=1024)
        power = spectrum.real ** 2 + spectrum.imag ** 2
        return xp.fft.irfft(power, n=1024)[..., :82]

    # Remove the window's own correlation bias. The search is local to
    # RMVPE's period (±9%), well clear of the adjacent octave.
    corr = correlation((frames - frames.mean(1)[:, None]) * window)
    bias = correlation(window)
    norm = (corr / corr[:, :1].clip(1e-6, None)) * (bias[0] / bias)
    distance = abs(p[:, None] * lags / 16000 - 1)
    peaks = (norm > xp.roll(norm, 1, 1)) & (norm >= xp.roll(norm, -1, 1))
    score = xp.where(peaks & (lags >= 16) & (lags <= 80) & (distance <= .09), norm - .65 * distance, -5.)
    i = score.argmax(1).clip(1, 80)
    a, y, c = norm[rows, i - 1], norm[rows, i], norm[rows, i + 1]
    delta = ((c - a) * .5 / (2 * y - c - a).clip(1e-6, None)).clip(-.5, .5)
    candidate = 16000 / (i + delta)
    stable = (abs(xp.roll(p, 1) - p) < p * .095) & (abs(xp.roll(p, -1) - p) < p * .095)
    valid = stable & (p > 225) & (p <= 900) & (score[rows, i] > .45)
    valid = valid & (rows >= 3) & (rows < len(p) - 2)
    weight = ((p - 225) / 125).clip(0, 1)
    if torch is None:
        out = np.where(valid, p + .7 * weight * (candidate - p), p).astype(p.dtype)
    else:
        out = torch.where(valid, torch.lerp(p, torch.lerp(p, candidate, .7), weight), p)
    return out.reshape(pitch.shape)


def focus_harmonics(wet, pitch):
    """Suppress subharmonics in raised vowels without extending the packet.

    Use the decoder's actual transposed F0, not the quantised pitch bin.
    The symmetric taps at +/- one period preserve harmonics and cancel
    half-frequency energy. The unvoiced and attack frames have zero weight.
    """
    if pitch is None or wet.size < 3 * HOP or len(pitch) < wet.size // HOP:
        return wet
    hz = pitch[-(wet.size // HOP):]
    f = hz[1:-1]
    steady = (abs(hz[:-2] - f) < .1 * f) & (abs(hz[2:] - f) < .1 * f)
    weight = np.clip((f - 600.) / 240., 0., 1.) * steady
    if not weight.any():
        return wet

    # Work only on affected samples. Adjacent taps always fit inside
    # the two guard frames, even at the lowest eligible frequency.
    centers = (np.arange(len(hz)) + .5) * HOP
    ramp = np.interp(np.arange(len(wet)), centers, np.pad(weight, 1))
    idx = np.flatnonzero(ramp)
    amount = ramp[idx] * .5
    period = 48000. / np.maximum(np.interp(idx, centers, hz), 550.)
    left, right = idx - period, idx + period
    i, j = left.astype(np.intp), right.astype(np.intp)
    a, b = left - i, right - j
    result = wet.copy()
    for _ in range(3):
        prev = result[i] + a * (result[i + 1] - result[i])
        following = result[j] + b * (result[j + 1] - result[j])
        result[idx] += amount * ((prev + following) * .5 - result[idx])

    # Fade the level correction with the taps as well. A hard change
    # of gain at a voiced boundary can create a click.
    before, after = (_envelope(y, True, step=HOP) for y in (wet, result))
    gain = np.clip(before / np.maximum(after, 1e-4), 1., 2.)
    gain[after < 1e-4] = 1.
    result[idx] *= 1. + ramp[idx] * (np.interp(idx, centers, gain) - 1.)
    return result


def _detail_gain(src, dst, ratio, mix):
    # The user mix controls the slow loudness contour. Track faster
    # changes more closely, with no change at either slider endpoint.
    def smooth(x):
        power = np.pad(x * x, 32, mode="edge")
        return np.sqrt(np.convolve(power, np.ones(65) / 65, mode="valid"))

    slow = np.clip(smooth(src) / np.maximum(smooth(dst), 1e-4), .25, 4.)
    detail = np.clip(ratio / slow, .5, 2.)
    gain = ratio ** (1 - mix) * detail ** (2 * mix * (1 - mix))
    gain[dst < 1e-4] = np.minimum(1., gain[dst < 1e-4])
    return np.minimum(4., gain)


def limit_peaks(pcm):
    """A soft knee after the final overlap, before PCM16 quantisation."""
    mask = np.abs(pcm) > .93
    if mask.any():
        samples = pcm[mask]
        pcm[mask] = np.sign(samples) * (.93 + .065 * np.tanh((abs(samples) - .93) / .065))


def _envelope(x, responsive=False, *, step=None):
    if step is None:
        step = HOP // 4 if responsive else HOP
    frames = x.reshape(-1, step)
    power = (frames * frames).mean(axis=1)
    if responsive and step == HOP // 4:
        # Five centred powers on the 2.5 ms grid. Preserve the dry/wet clock.
        return np.sqrt(np.convolve(np.pad(power, 2, mode="edge"), (1., 2., 3., 2., 1.), mode="valid") / 9)
    if responsive:
        # Symmetric weights keep the gain on the dry/wet frame centre.
        return np.sqrt(np.convolve(np.pad(power, 1, mode="edge"), (.25, .5, .25), mode="valid"))
    return np.sqrt(np.convolve(np.pad(power, 2, mode="edge"), np.ones(5) / 5, mode="valid"))


def match_level(wet, dry, mix, *, start=0, source=None, responsive=False, step=None):
    """Keep the full RMS history but interpolate only the requested samples."""
    if mix == 1:
        return wet[start:]
    src = _envelope(dry, responsive, step=step) if source is None else source
    step = len(wet) // len(src) if step is None else step
    dst = _envelope(wet, responsive, step=step)
    ratio = np.clip(src / np.maximum(dst, 1e-4), 0., 4.)
    ratio[dst < 1e-4] = np.minimum(1., ratio[dst < 1e-4])
    centers = (np.arange(len(src)) + .5) * step
    levels = (_detail_gain(src, dst, ratio, mix)
              if responsive and step == HOP // 4 and mix != 0 else ratio ** (1 - mix))
    gain = np.interp(np.arange(start, len(wet)), centers, levels)
    return wet[start:] * gain.astype(np.float32)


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


def _similarity(x, y):
    return np.dot(x, y) / max(1e-14, np.sqrt(np.dot(x, x) * np.dot(y, y)))


def _join_history(overlap):
    # The emitted join trails the dry input by up to overlap + SOLA search.
    # Allow 200 ms of attack, 200 ms of a gradual breath becoming audible
    # and a 120 ms room-tone reference before the breath.
    width = 2 * HOP
    return 52 * HOP + (overlap + SEARCH + width - 1) // width * width


def _compensate_join(tail, head, fade, mixed, dry):
    """Restore power in dissimilar, level-matched audio without lifting an attack."""
    # Two unrelated signals lose about 3 dB in the middle of an amplitude
    # crossfade. Keep the ordinary fade for periodic or opposing waveforms.
    rho = _similarity(tail, head)
    if not -.05 <= rho < .30:
        return mixed
    mid = len(fade) // 2
    region = slice(mid - HOP // 2, mid + HOP // 2)
    a, b = tail[region], head[region]
    left, right = np.dot(a, a), np.dot(b, b)
    if min(left, right) < HOP * 10 ** (-55 / 10) or max(left, right) > min(left, right) * 10 ** .3:
        return mixed

    # Include the quiet lead-in, even if the decoder has already excited
    # both halves. Do not change the first consonant following a pause.
    history = _join_history(len(fade))
    if dry.size < history:
        return mixed
    frames = dry[-history:].reshape(-1, 2 * HOP)
    powers = np.einsum("ij,ij->i", frames, frames)
    if powers.min() < max(2 * HOP * 10 ** (-55 / 10), powers.max() * .005):
        return mixed
    # Room tone can exceed the quiet threshold. Look for a steady, quiet
    # 120 ms before or during the lead-in, or as the voice trails off.
    # Avoid lifting the background on either side of a breath.
    for edge in (powers[:6], powers[6:12], powers[-6:]):
        if edge.max() < 4 * edge.min() and edge.mean() < 2 * HOP * 10 ** (-36 / 10):
            return mixed

    # A locally coherent centre needs less gain than the full window
    # predicts. The endpoints stay at unity. Never normalize a null.
    local = np.dot(a, b) / np.sqrt(left * right)
    if not -.2 <= local < .65:
        return mixed
    rho = max(0., rho, local)
    trial = mixed / np.sqrt(1 - 2 * (1 - rho) * fade * (1 - fade))
    if np.max(np.abs(trial)) > .93:
        return mixed
    step = np.max(np.abs(np.diff(mixed)))
    if np.max(np.abs(np.diff(trial))) > 1.25 * step:
        return mixed
    return trial


def _period_fade(tail, head):
    """Select whole periods only inside a stable vowel, after SOLA alignment."""
    n = len(tail)
    if n < 4 * HOP or _similarity(tail, head) < .8:
        return None
    # Protect a quiet attack or release anywhere in the overlap. In particular
    # an initial consonant must not be mistaken for a stable pitch.
    for signal in (tail, head):
        power = np.mean(signal.reshape(8, -1) ** 2, axis=1)
        if power.min() < 1e-5 or power.max() > 6 * power.min():
            return None
    # Estimate the period on the actual generated waveform. The shortest
    # confident local peak avoids choosing multiples of the fundamental.
    center = n // 2
    x = tail[center - 2 * HOP:center + 2 * HOP]
    grain = x[:2 * HOP]
    corr = np.correlate(x, grain, mode="valid")
    energy = np.concatenate(([0.], np.cumsum(x * x, dtype=np.float64)))
    corr /= np.sqrt(np.maximum(1e-18, np.dot(grain, grain) * (energy[len(grain):] - energy[:-len(grain)])))
    peaks = np.flatnonzero((corr[1:-1] >= .8) & (corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:])) + 1
    periods = peaks[(peaks >= 80) & (peaks <= 600)]
    if not len(periods):
        return None
    period = int(periods[0])
    if _similarity(head[:-period], head[period:]) < .75:
        return None
    width = ((2 * HOP + period - 1) // period) * period
    start = (n - width) // 2
    fade = np.zeros(n, dtype=np.float32)
    fade[start:start + width] = np.sin(np.linspace(0, pi / 2, width, dtype=np.float32)) ** 2
    fade[start + width:] = 1
    return fade, width


def _repair_overlap(tail, search, offset):
    """Return a local WSOLA correction or None. Never move the next packet."""
    size = len(tail)
    if size < 4 * HOP:
        return None
    head = search[offset:offset + size]
    center = slice(size // 2 - 2 * HOP, size // 2 + 2 * HOP)
    target = tail[center]
    if min(np.dot(tail, tail), np.dot(head, head)) <= size * 1e-5:
        return None
    similarity = _similarity(target, head[center])
    if not .15 <= similarity < .75:
        return None

    # Match 20 ms grains every 10 ms. Constrain both drift from SOLA and
    # the jump from the preceding grain, including at either search edge.
    repaired = np.zeros_like(head)
    weights = np.zeros_like(head)
    last = offset
    width = len(WSOLA_WINDOW)
    for start in range(0, size - width + 1, HOP):
        end = start + width
        grain = tail[start:end]
        lo = max(0, offset - WSOLA_RADIUS, last - WSOLA_STEP)
        hi = min(SEARCH, offset + WSOLA_RADIUS, last + WSOLA_STEP)
        area = search[start + lo:end + hi]
        corr = np.correlate(area, grain, mode="valid")
        power = np.concatenate(([0.], np.cumsum(area * area, dtype=np.float64)))
        energy = (power[width:] - power[:-width]) * np.dot(grain, grain)
        score = corr / np.sqrt(np.maximum(energy, 1e-18))
        lag = np.arange(lo, hi + 1)
        score -= .08 * np.abs(lag - last) / WSOLA_STEP + .10 * np.abs(lag - offset) / WSOLA_RADIUS
        last = lo + int(np.argmax(score))
        repaired[start:end] += search[start + last:end + last] * WSOLA_WINDOW
        weights[start:end] += WSOLA_WINDOW

    # Keep the original at the edges and in any partial final grain.
    repaired += head * (1 - weights)
    if _similarity(target, repaired[center]) < similarity + .06:
        return None
    if np.max(np.abs(np.diff(repaired))) > 1.1 * np.max(np.abs(np.diff(head))):
        return None
    return repaired


class _History:
    """Contiguous input for FIR and model views, with amortized compaction."""

    def __init__(self, size, step):
        self.size = size
        self.step = step
        self.start = 0
        # At most 25% extra for long histories, no padding for short ones.
        self.storage = np.zeros(size + min(size // 4, 16 * step) // step * step, np.float32)

    def advance(self):
        start = self.start + self.step
        if start + self.size > self.storage.size:
            self.storage[:self.size - self.step] = self.storage[start:self.start + self.size]
            start = 0
        self.start = start
        return self.storage[start:start + self.size]


class Timeline:
    def __init__(self, window, seed, waveform_frames=None, *, responsive_rms=False, focused_rms=False):
        self.window = window
        self.responsive_rms = responsive_rms or (focused_rms and window.local_overlap)
        # Resolve local attacks at 2.5 ms without moving the 20 ms feature
        # reference. Keep the smoother 10 ms grid for multi-packet overlaps.
        self.local_mix = responsive_rms and window.local_overlap
        self.level_step = HOP // 4 if self.local_mix else HOP
        self.fade = np.sin(np.linspace(0, pi / 2, window.overlap, dtype=np.float32)) ** 2
        self.position = 0
        # Only the envelope, FIR and dry level need 48 kHz samples. Keep the
        # original silence horizon even when the waveform graph is cropped.
        self._horizon = window.full * HOP + len(FIR) - 1
        self._zeros = self._horizon
        size = (waveform_frames * HOP + DELAY + ENVELOPE_LAG
                if waveform_frames else self._horizon)
        # Keep the attack guard independent of the decoder's history crop.
        if window.local_overlap and window.overlap >= 4 * HOP:
            size = max(size, window.block + _join_history(window.overlap))
        self._raw = _History(size, window.block)
        self._audio = _History(window.full * 160, window.block // 3)
        self.raw = self._raw.storage[:self._raw.size]
        self.audio = self._audio.storage[:self._audio.size]
        self.pitch = np.zeros(window.full, np.float32)
        self.device_pitch = None
        self.tail = None
        self.offset = 0
        self.wsola = False
        self.fade_samples = window.overlap
        self.rng = np.random.default_rng(seed)
        self.noise = None
        self.excitation = None
        self.anchor_phase = None

    def push(self, pcm):
        n = self.window.block
        if pcm[-1]:
            self._zeros = 0
        elif pcm.any():
            self._zeros = int(np.argmax(pcm[::-1] != 0))
        else:
            self._zeros = min(self._horizon, self._zeros + n)
        self.raw = self._raw.advance()
        np.multiply(pcm, np.float32(1 / 32768.), out=self.raw[-n:])
        # FIR windows end at input indices 0, 3, 6 ... relative to this block.
        windows = np.lib.stride_tricks.sliding_window_view(
            self.raw[-n - len(FIR) + 1:], len(FIR)
        )[::3]
        self.audio = self._audio.advance()
        self.audio[-n//3:] = windows @ FIR
        h = self.window.hop
        self.pitch[:-h] = self.pitch[h:]
        self.pitch[-h:] = 0
        self.position += n

    @property
    def silent(self):
        return self._zeros == self._horizon

    def update_pitch(self, hz, semitones):
        n = self.window.pitch_window
        if hz.size != n + 1 or np.any(hz < 0) or np.any(hz > 8000):
            raise ValueError("Invalid RMVPE result")
        # Centered RMVPE includes both boundaries of this window.
        current = self.pitch[-(n + 1):]
        raw = hz.reshape(-1)
        if self.window.short_pitch and self.position > self.window.block:
            # All corrections are on previously analyzed, untransposed
            # history. Never smooth the new packet or the look-ahead.
            if self.window.short_pitch_tier in ("D", "E"):
                # Keep the previous estimate at the left boundary, where
                # the new analysis has less than 30 ms of left context.
                current[PITCH_LAG:] = raw[PITCH_LAG:]
            else:
                width = len(raw) - self.window.hop - PITCH_LAG
                old, new = current[:width], raw[:width]
                close = (old > 0) & (new > 0) & (np.abs(new - old) < new * .08)
                old[:] = np.where(close, old * .6 + new * .4, new)
                current[width:] = raw[width:]
        else:
            current[:] = raw
        aligned = self.pitch[-self.window.decoded - PITCH_LAG:-PITCH_LAG]
        return aligned * np.float32(2 ** (semitones / 12))

    def advance_noise(self):
        """The lane's seeded noise and excitation are independent of RMVPE."""
        frames = self.window.decoded
        hop = self.window.hop
        if self.noise is None:
            self.noise = self.rng.standard_normal((1, 192, frames), dtype=np.float32)
            self.excitation = self.rng.standard_normal((1, frames * HOP, 1), dtype=np.float32)
            # The trailing noise columns are strided. NumPy's RNG needs
            # contiguous output, so keep one scratch block per timeline.
            self._noise_block = np.empty((1, 192, hop), dtype=np.float32)
        else:
            self.noise[:, :, :-hop] = self.noise[:, :, hop:]
            self.rng.standard_normal(dtype=np.float32, out=self._noise_block)
            self.noise[:, :, -hop:] = self._noise_block
            block = self.window.block
            self.excitation[:, :-block] = self.excitation[:, block:]
            self.rng.standard_normal(dtype=np.float32, out=self.excitation[:, -block:])

    def sources(self, hz, phase_sums=None, *, prepared=False):
        """Explicit sources only for graphs prepared with the streaming converter."""
        if not prepared:
            self.advance_noise()
        hop = self.window.hop
        # RMVPE revises the overlapping history on each block. Subtract its
        # current lead-in so those revisions do not shift phase at the join.
        if phase_sums is None:
            a = self.window.phase_anchor
            lead = float(hz[:a].sum(dtype=np.float64))
            step = float(hz[a:a + hop].sum(dtype=np.float64))
        else:
            lead, step = phase_sums
        anchor = self.anchor_phase
        if anchor is None:
            anchor = lead / 100
        start = (anchor - lead / 100) % 1.
        self.anchor_phase = (anchor + step / 100) % 1.
        phase = np.full((1, 1, 1), start * 2 * pi, np.float32)
        return dict(noise=self.noise, excitation=self.excitation, phase=phase)

    def reference(self, size):
        lag = DELAY + ENVELOPE_LAG
        return self.raw[-size - lag:-lag]

    def prepare_level(self, frames):
        return _envelope(self.reference(frames * HOP), self.responsive_rms, step=self.level_step)

    def join(self, decoded, mix, mode="rms", *, source=None, adaptive=False):
        n = self.window.block
        if decoded.size not in (self.window.decoded * HOP, self.window.waveform * HOP):
            raise ValueError("Expected a 48 kHz RVC v2 window")
        overlap = self.window.overlap
        fade = self.fade
        resizing = self.tail is not None and len(self.tail) != overlap
        if resizing:
            # The pending waveform is on the previous sample clock. Changing
            # its look-ahead in one step can repeat or remove a consonant.
            # Let the SOLA search follow a small shift on each voiced block.
            previous = len(self.tail)
            step = min(SEARCH // 3, n // 20, previous // 5)
            if not self.tail.any() and not decoded.any():
                self.tail = np.zeros(overlap, dtype=self.tail.dtype)
            else:
                overlap = min(previous + step, max(previous - step, overlap))
                if overlap < previous:
                    self.tail = self.tail[:overlap]
                else:
                    self.tail = np.pad(self.tail, (0, overlap-previous))
                fade = np.sin(np.linspace(0, pi / 2, overlap, dtype=np.float32)) ** 2
        wet = decoded.reshape(-1)
        if mode == "rms":
            # Samples before the search window affect the envelope but cannot
            # enter the crossfade, this packet or the next packet's tail.
            wet = match_level(wet, self.reference(decoded.size), mix, source=source, responsive=self.responsive_rms,
                              step=self.level_step, start=wet.size - n - overlap - SEARCH)
        elif mode == "sqrt":
            end = len(self.raw) - overlap
            dry = self.raw[end - n:end]
            wet = wet * np.mean(dry * dry) ** .25
        elif mode != "off":
            raise ValueError("Invalid volume mode")
        candidate = wet[-n - overlap - SEARCH:]
        offset = 0
        if self.tail is not None:
            # Compare against the actual pending mix on the output clock.
            search = candidate[:overlap + SEARCH]
            tail_energy = np.dot(self.tail, self.tail)
            if (overlap >= 60 * 48 and tail_energy < overlap * QUIET_POWER
                    and np.dot(search, search) < search.size * QUIET_POWER
                    and np.max(np.abs(self.tail)) < QUIET_PEAK and np.max(np.abs(search)) < QUIET_PEAK):
                offset = SEARCH // 2
            elif tail_energy > 1e-8:
                corr = np.correlate(search, self.tail, mode="valid")
                if corr.max() > 0:
                    power = np.concatenate(([0.], np.cumsum(search * search, dtype=np.float64)))
                    energy = np.maximum(power[overlap:] - power[:-overlap], 1e-10)
                    score = corr / np.sqrt(energy) - np.sqrt(tail_energy) * SOLA_COST
                    start = SEARCH - self.offset
                    score -= np.sqrt(tail_energy) * SOLA_DRIFT[start:start + SEARCH + 1]
                    score[corr <= 0] = -np.inf
                    offset = int(np.argmax(score))
        # Mix the entire overlap, even when it spans several packets. Commit
        # only n samples. The pending prefix already contains any older fades.
        block = candidate[offset:offset+n+overlap].copy()
        self.wsola = False
        self.fade_samples = overlap
        if self.tail is None:
            block[:overlap] *= fade
        else:
            repaired = _repair_overlap(self.tail, search, offset)
            if repaired is not None:
                block[:overlap] = repaired
                self.wsola = True
            mixed = self.tail * (1 - fade) + block[:overlap] * fade
            if adaptive and not self.wsola:
                proposal = _period_fade(self.tail, block[:overlap])
                if proposal:
                    fade, width = proposal
                    trial = self.tail * (1 - fade) + block[:overlap] * fade
                    # Enforce both limits in actual PCM16 units before clipping.
                    a, b = (np.rint(x * 32768.) for x in (trial, mixed))
                    if np.max(abs(a)) <= np.max(abs(b)) and np.max(abs(np.diff(a))) <= np.max(abs(np.diff(b))):
                        mixed, self.fade_samples = trial, width
            # Never apply gain twice to a tail spanning multiple packets.
            # Leave short, adaptive and transitioning ramps alone.
            if (not resizing and self.window.local_overlap and overlap >= 4 * HOP
                    and self.fade_samples == overlap):
                mixed = _compensate_join(self.tail, block[:overlap], fade, mixed, self.raw[:-n])
            block[:overlap] = mixed
        self.tail = block[n:]
        self.offset = offset
        return block[:n]
