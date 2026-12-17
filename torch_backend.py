"""Optional PyTorch stages for Hybrid. HIP exposes the torch.cuda API."""
from pathlib import Path
from functools import lru_cache
import math
from threading import Lock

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
    wave = (angle + phase).sin() * sine.sine_amp
    voiced = (pitchf[:, None] > sine.voiced_threshold).repeat_interleave(hop, -1)
    noise = excitation.reshape(1, -1, 480)[:, :, :hop].reshape_as(wave)
    mixed = torch.where(voiced, wave + noise * sine.noise_std, noise * (sine.sine_amp / 3))
    return source.l_tanh(source.l_linear(mixed.transpose(1, 2))).transpose(1, 2)


def _decoder(path, device, level, tail, previous=None):
    # The standalone diagnostic also needs the packaged converter search path.
    import sys
    server = str(Path(__file__).resolve().parents[1] / "server")
    if server not in sys.path:
        sys.path.insert(0, server)
    from model_converter.rvc.codec import load_checkpoint
    from model_converter.rvc.export import inference_model

    stat = path.stat()
    key = (path.resolve(), stat.st_ino, stat.st_size, stat.st_mtime_ns, device)
    reuse = previous is not None and previous[0] == key
    if reuse:
        _, net, meta = previous
    else:
        cpt, meta = load_checkpoint(path)
        if meta["embChannels"] != 768 or cpt["config"][2] != 192:
            raise ValueError("Expected an RVC v2 decoder with 192 latent channels")
        net = inference_model(cpt, False, meta, device=device)
    hop = meta["samplingRate"] // 100
    ports = {"feats", "p_len", "sid"}
    if meta["f0"]:
        ports.update(("pitch", "pitchf", "noise", "excitation", "phase"))

    def run(feats, p_len, sid, pitch=None, pitchf=None, noise=None, excitation=None, phase=None):
        g = net.emb_g(sid).unsqueeze(-1)
        mean, logs, mask = net.enc_p(feats, pitch, p_len)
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
    return run, ports


_capture_lock = Lock()


@lru_cache(maxsize=48)
def _stage_stream(device, name):
    # One stream per stage and visible device in this dedicated Worker.
    # Repeated switches must not continually allocate new BLAS workspaces.
    return torch.cuda.Stream(device=device)


def _capture(name, fn, inputs, device, strict):
    # Capture separately. The two front ends can overlap, so their memory
    # pools must not alias. TF32 settings are process-wide during capture.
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

    # Static input/output buffers belong to this graph, not a client. Hold
    # the stage lock through the blocking D2H copy; separate stages may overlap.
    replay_lock = Lock()

    @torch.inference_mode()
    def replay(feed, _weights=fn):
        # The graph stores device addresses. Keep the module and constants alive.
        with replay_lock, torch.cuda.device(device), torch.cuda.stream(stream):
            for key, value in feed.items():
                data[key].copy_(torch.from_numpy(value))
            graph.replay()
            return output.cpu().numpy()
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
        fn, ports = _decoder(path, device, level, waveform_frames, previous)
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
        if name == "rvc":
            run.voice = fn.voice
            info["reusedWeights"] = fn.reused_weights
        # A shared decoder must consume all temporal inputs from its lane.
        info.update(acceleration="graph", disableTF32=strict,
                    stateless=name != "rvc" or {"noise", "phase", "excitation"} <= ports)
    return run, info
