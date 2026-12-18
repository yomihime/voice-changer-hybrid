"""Optional PyTorch stages for Hybrid. HIP exposes the torch.cuda API."""
from pathlib import Path
from functools import lru_cache
import math
import os
from threading import Lock

import numpy as np
import torch
from torch.nn import functional as F


def _harmonics(net, pitchf, excitation, phase, hop):
    source = net.dec.m_source
    sine = source.l_sin_gen
    cycles = (pitchf[:, None] / sine.sampling_rate).remainder(1)
    # The two accumulations are intentionally double precision on the GPU.
    coarse = cycles.cumsum(-1, dtype=torch.float64).float() * hop
    ramp = F.interpolate(coarse, scale_factor=hop, mode="linear", align_corners=True).remainder(1)
    wrap = F.pad((ramp[:, :, 1:] < ramp[:, :, :-1]).float(), (1, 0))
    steps = cycles.repeat_interleave(hop, -1) - wrap
    angle = steps.cumsum(-1, dtype=torch.float64).float() * (2 * math.pi)
    # Excitation is pointwise. Crop only after BOTH full phase scans.
    frames = excitation.shape[1] // 480
    angle = angle[..., -frames * hop:]
    pitchf = pitchf[:, -frames:]
    wave = (angle + phase).sin() * sine.sine_amp
    voiced = (pitchf[:, None] > sine.voiced_threshold).repeat_interleave(hop, -1)
    noise = excitation.reshape(1, -1, 480)[:, :, :hop].reshape_as(wave)
    mixed = torch.where(voiced, wave + noise * sine.noise_std, noise * (sine.sine_amp / 3))
    return source.l_tanh(source.l_linear(mixed.transpose(1, 2))).transpose(1, 2)


def _flow_history(flow):
    """Left context in 10 ms frames for the known, non-causal RVC flow."""
    from model_converter.rvc.models import ResidualCouplingBlock
    from model_converter.rvc.modules import Flip, ResidualCouplingLayer, WN

    if type(flow) is not ResidualCouplingBlock:
        return None
    radius = 0
    for layer in flow.flows:
        if type(layer) is Flip:
            continue
        if type(layer) is not ResidualCouplingLayer or type(layer.enc) is not WN:
            return None
        for op in (layer.pre, layer.post, *layer.enc.res_skip_layers):
            if (type(op) is not torch.nn.Conv1d or op.kernel_size != (1,)
                    or op.stride != (1,) or op.padding != (0,)):
                return None
        for op in layer.enc.in_layers:
            if (type(op) is not torch.nn.Conv1d or op.stride != (1,) or op.padding_mode != "zeros"
                    or op.padding[0] * 2 != op.dilation[0] * (op.kernel_size[0] - 1)):
                return None
            radius += op.padding[0]
    return radius


def _decoder(path, device, level, tail, previous=None, *, cuda_graph=False, strict=False):
    # The standalone diagnostic also needs the packaged converter search path.
    import sys
    server = str(Path(__file__).resolve().parents[1] / "server")
    if server not in sys.path:
        sys.path.insert(0, server)
    from model_converter.rvc.codec import load_checkpoint
    from model_converter.rvc.export import inference_model

    stat = path.stat()
    key = (path.resolve(), stat.st_ino, stat.st_size, stat.st_mtime_ns, device, cuda_graph)
    reuse = previous is not None and previous[0] == key
    if reuse:
        _, net, meta = previous
    else:
        cpt, meta = load_checkpoint(path)
        if meta["embChannels"] != 768 or cpt["config"][2] != 192:
            raise ValueError("Expected an RVC v2 decoder with 192 latent channels")
        net = inference_model(cpt, False, meta, device=device)
        if cuda_graph:
            for layer in net.enc_p.encoder.attn_layers:
                layer.compact_relative = True
    history = _flow_history(net.flow) if cuda_graph and strict and tail and meta["f0"] else None
    flow_frames = tail + history if history is not None else None
    hop = meta["samplingRate"] // 100
    ports = {"feats", "p_len", "sid"}
    if meta["f0"]:
        ports.update(("pitch", "pitchf", "noise", "excitation", "phase"))

    def run(feats, p_len, sid, pitch=None, pitchf=None, noise=None, excitation=None, phase=None):
        g = net.emb_g(sid).unsqueeze(-1)
        mean, logs, mask = net.enc_p(feats, pitch, p_len)
        if flow_frames and flow_frames < mean.size(-1):
            # Keep full bidirectional encoding and the full oscillator history.
            # Only the local flow and its input noise can drop the older prefix.
            mean, logs, mask, noise = (x[..., -flow_frames:] for x in (mean, logs, mask, noise))
        if noise is None:
            noise = torch.randn_like(mean)
        z = (mean + logs.exp() * noise * .66666) * mask
        if pitchf is not None:
            source = _harmonics(net, pitchf, excitation, phase, hop)
        with torch.autocast("cuda", enabled=level == "d"):
            latent = net.flow(z, mask, g=g, reverse=True) * mask
            if tail:
                latent = latent[:, :, -tail:]
            if pitchf is None:
                out = net.dec(latent, g=g)
            else:
                out = net.dec.synthesize(latent, source[:, :, -tail*hop:] if tail else source, g)
        return out[0, 0].clamp(-1, 1)
    run.voice = (key, net, meta)
    run.reused_weights = reuse
    run.flow_frames = flow_frames
    # The checked HIP replay is compared with the full eager input as well.
    run.excitation_frames = tail if meta["f0"] else None
    return run, ports


_capture_lock = Lock()


@lru_cache(maxsize=48)
def _stage_stream(device, name):
    # One stream per stage and visible device in this dedicated Worker.
    # Repeated switches must not continually allocate new BLAS workspaces.
    return torch.cuda.Stream(device=device)


class _IndexFeatures:
    """Upload one row per unit plus exceptions at voiced/unvoiced boundaries."""

    dtype = np.float32

    def __init__(self, units, nearest, pitch, options):
        n = 2 * (len(units) - 1)
        self.shape = (1, n, 768)
        rows = (np.arange(n, dtype=np.int64) + 1) // 2
        delta = nearest - units
        if pitch is None or options.protect >= .5:
            mixed = units + delta * np.float32(options.index_rate)
        else:
            rate = np.full(n, options.index_rate, np.float32)
            rate[pitch < 1] *= options.protect
            # Interior units start on odd decoder frames. Preserve both
            # 10 ms values when the protection mask changes within a unit.
            weights = np.concatenate((rate[:1], rate[1::2]))
            mixed = units + delta * weights[:, None]
            split = np.flatnonzero(rate[2::2] != rate[1:-1:2]) * 2 + 2
            if len(split):
                which = rows[split]
                extra = units[which] + delta[which] * rate[split, None]
                rows[split] = len(units) + np.arange(len(split))
                mixed = np.concatenate((mixed, extra))
        self.values, self.rows = mixed, rows
        self.nbytes = mixed.nbytes + rows.nbytes

    def copy_to(self, target):
        values = torch.from_numpy(self.values).to(target.device, non_blocking=True)
        rows = torch.from_numpy(self.rows).to(target.device, non_blocking=True)
        torch.index_select(values, 0, rows, out=target[0])


class _Features:
    """One packet's independent L12 data, ready on the producer stream."""

    dtype = np.float32

    def __init__(self, units, frames, stream):
        if (units.ndim != 3 or units.shape[0] != 1 or units.shape[2] != 768
                or frames % 2 or not 0 < frames <= 2 * units.shape[1] - 2):
            raise ValueError("Invalid ContentVec window")
        # Match Engine._expand, including the half-hop offset. repeat_interleave
        # allocates storage before the next lane can overwrite the static output.
        tail = units[:, -(frames // 2 + 1):]
        self.tensor = tail.repeat_interleave(2, dim=1)[:, 1:-1]
        self.shape = self.tensor.shape
        self.valid = torch.empty((), dtype=torch.bool, pin_memory=True)
        self.valid.copy_(torch.isfinite(units).all(), non_blocking=True)
        self.ready = stream.record_event()

    def copy_to(self, target, stream):
        if target.device != self.tensor.device or target.shape != self.shape:
            raise ValueError("Incompatible ContentVec destination")
        stream.wait_event(self.ready)
        self.tensor.record_stream(stream)
        target.copy_(self.tensor)


def _capture(name, fn, inputs, device, strict):
    # Capture separately. The two front ends can overlap, so their memory
    # pools must not alias. TF32 settings are process-wide during capture.
    # Keep the logical graph ABI (and the lane's seeded history) unchanged.
    # Upload just the source samples that the local decoder can consume.
    inputs = dict(inputs)
    slices = {}
    if name == "rvc" and getattr(fn, "excitation_frames", None):
        count = fn.excitation_frames * 480
        inputs["excitation"] = [1, count, 1]
        slices["excitation"] = (slice(None), slice(-count, None))
        if fn.flow_frames and fn.flow_frames < inputs["noise"][-1]:
            inputs["noise"] = [1, 192, fn.flow_frames]
            slices["noise"] = (Ellipsis, slice(-fn.flow_frames, None))
    with _capture_lock, torch.cuda.device(device), torch.inference_mode():
        stream = _stage_stream(device, name)
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        matmul = None if torch.version.hip else torch.backends.cuda.matmul
        if matmul is not None:
            old = matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        try:
            if matmul is not None:
                matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = not strict
            with torch.cuda.stream(stream):
                data = {k: torch.zeros(shape, device=device, dtype=(
                    torch.int64 if k in ("sid", "pitch", "p_len") else torch.float32))
                    for k, shape in inputs.items()}
                if "p_len" in data:
                    data["p_len"].fill_(inputs["feats"][1])
                for _ in range(3):
                    fn(**data)
                stream.synchronize()
                with torch.cuda.graph(graph, stream=stream):
                    output = fn(**data).float()
        finally:
            if matmul is not None:
                matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old

    # Keep the lock until the output is copied or its independent snapshot
    # is queued on this graph's stream. Separate stages may overlap.
    replay_lock = Lock()

    @torch.inference_mode()
    def replay(feed, _weights=fn, *, feature_frames=None, index_frames=None):
        # The graph stores device addresses. Keep the module and constants alive.
        with replay_lock, torch.cuda.device(device), torch.cuda.stream(stream):
            features = feed.get("feats")
            for key, value in feed.items():
                if key == "feats" and isinstance(value, _Features):
                    value.copy_to(data[key], stream)
                elif key == "feats" and isinstance(value, _IndexFeatures):
                    value.copy_to(data[key])
                else:
                    if key in slices:
                        value = np.ascontiguousarray(value[slices[key]])
                    data[key].copy_(torch.from_numpy(value), non_blocking=name == "rvc" and not torch.version.hip)
            graph.replay()
            if feature_frames is not None:
                return _Features(output, feature_frames, stream)
            if index_frames is not None:
                count = index_frames // 2 + 1
                if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 768 or count > output.shape[1]:
                    raise ValueError("Invalid ContentVec window")
                return output[0, -count:].cpu().numpy()
            # Snapshot each waveform into its own pinned buffer on the replay
            # stream. Later lanes can enqueue work while this lane waits.
            if name == "rvc" and not torch.version.hip:
                result = torch.empty_like(output, device="cpu", pin_memory=True)
                result.copy_(output, non_blocking=True)
                ready = stream.record_event()
            else:
                result, ready = output.cpu(), None
        if ready is not None:
            ready.synchronize()
        if isinstance(features, _Features) and not features.valid.item():
            raise RuntimeError("Invalid ContentVec output")
        return result.numpy()
    replay.device_features = name == "vec"
    if name == "rvc":
        replay.pack_index = _IndexFeatures
    return replay


def load_stage(runtime, name, path, frames, level, waveform_frames=None, *, backend="ROCm",
               device_id=0, graph=False, strict=False, previous=None):
    # Keep NVIDIA comparisons explicit. Never label a CUDA build or a CPU as HIP.
    if (backend not in ("ROCm", "CUDA") or bool(torch.version.hip) != (backend == "ROCm")
            or not torch.cuda.is_available()):
        raise RuntimeError(f"PyTorch {backend} GPU unavailable")
    device = torch.device("cuda", device_id)
    path = Path(path)
    if name == "rvc":
        if path.suffix.lower() != ".pth":
            raise ValueError("PyTorch requires the original RVC v2 PTH")
        fn, ports = _decoder(path, device, level, waveform_frames, previous,
                             cuda_graph=graph and backend == "CUDA", strict=strict)
    else:
        if __package__:
            from . import torch_front
        else:
            import torch_front
        fn = torch_front.load(name, path, device, level)
        ports = {"audio"} if name == "vec" else {"waveform", "threshold"}

    @torch.inference_mode()
    def run(feed):
        inputs = {k: torch.as_tensor(v, device=device) for k, v in feed.items()}
        return fn(**inputs).float().cpu().numpy()

    info = dict(runtime="pytorch", device=backend, graphPrecision=level or "a",
                inputs=runtime.input_shapes(name, frames, ports), stateless=False)
    if waveform_frames:
        info["waveformFrames"] = waveform_frames
    if graph and backend == "ROCm":
        if name == "rvc" and "noise" not in ports:
            info["graphFallback"] = "internal_noise"
        else:
            run, reason = runtime.rocm.checked_graph(run, lambda: _capture(name, fn, info["inputs"], device, strict), info["inputs"])
            if reason is None:
                info["acceleration"] = "hip-graph"
            else:
                info["graphFallback"] = reason
    elif graph:
        run = _capture(name, fn, info["inputs"], device, strict)
        if name == "f0" and os.environ.get("VC_HYBRID_PITCH_BATCH") == "1":
            if __package__:
                from .scheduling import PitchQueue
            else:
                from scheduling import PitchQueue
            # Capture at initialization, never while requests are in flight.
            shapes = {"waveform": [PitchQueue.width, info["inputs"]["waveform"][1]],
                      "threshold": [PitchQueue.width, 1]}
            try:
                batch = _capture(name, fn, shapes, device, strict)
            except RuntimeError as exc:
                info["batchFallback"] = type(exc).__name__
            else:
                run = PitchQueue(run, batch)
                info["batchCapacity"] = PitchQueue.width
        if name == "rvc":
            run.voice = fn.voice
            info["reusedWeights"] = fn.reused_weights
            if fn.flow_frames and fn.flow_frames < info["inputs"]["feats"][1]:
                info["flowFrames"] = fn.flow_frames
        # A shared decoder must consume all temporal inputs from its lane.
        info.update(acceleration="graph", disableTF32=strict,
                    stateless=name != "rvc" or {"noise", "phase", "excitation"} <= ports)
    return run, info
