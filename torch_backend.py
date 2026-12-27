"""Optional PyTorch stages for Hybrid. HIP exposes the torch.cuda API."""
from pathlib import Path
from functools import lru_cache
import math
import os
from threading import Lock, local
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .stream import UPSAMPLERS, preparation
else:
    from stream import UPSAMPLERS, preparation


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


class _Voice(NamedTuple):
    key: tuple
    net: torch.nn.Module
    metadata: dict
    grouped_stage: object = None


def _standard_residuals(decoder):
    from inspect import signature
    from model_converter.rvc.models import GeneratorNSF
    from model_converter.rvc.modules import ResBlock1

    if (type(decoder) is not GeneratorNSF or "residual_stage" not in signature(decoder.synthesize).parameters
            or decoder.num_kernels != 3 or decoder.num_upsamples != 4 or len(decoder.resblocks) != 12):
        return False
    # Pad equally on both sides, preserving the center tap at each dilation.
    # Reject unrecognized topologies before allocating any extra GPU weights.
    for i, block in enumerate(decoder.resblocks):
        if type(block) is not ResBlock1 or len(block.convs1) != 3 or len(block.convs2) != 3:
            return False
        kernel = (3, 7, 11)[i % 3]
        channels = decoder.ups[i // 3].out_channels
        for conv, dilation in zip((*block.convs1, *block.convs2), (1, 3, 5, 1, 1, 1)):
            if (type(conv) is not torch.nn.Conv1d or conv.kernel_size != (kernel,)
                    or conv.dilation != (dilation,) or conv.padding != (dilation * (kernel // 2),)
                    or conv.stride != (1,) or conv.groups != 1 or conv.padding_mode != "zeros"
                    or conv.in_channels != channels or conv.out_channels != channels or conv.bias is None):
                return False
    return True


def _polyphase_bank(decoder):
    """Pack immutable RVC v2 transposed convolutions for HIP."""
    if not _standard_residuals(decoder):
        return None
    bank = []
    if len(decoder.ups) != 4 or not all(isinstance(up, torch.nn.ConvTranspose1d) for up in decoder.ups):
        return None
    layout = UPSAMPLERS.get(math.prod(up.stride[0] for up in decoder.ups))
    if not layout:
        return None
    for up, (step, kernel, start) in zip(decoder.ups, layout, strict=True):
        if (up.kernel_size != (kernel,) or up.stride != (step,) or up.padding != (start,) or up.dilation != (1,)
                or up.output_padding != (0,) or up.groups != 1 or up.bias is None):
            return None
        w = up.weight.detach()
        if kernel != 2 * step:
            w = F.pad(w, (0, 2 * step - kernel))
        w = w.reshape(up.in_channels, up.out_channels, 2, step)
        # F.linear consumes [left channels, right channels] for each position.
        packed = w.permute(3, 1, 2, 0).flip(2).reshape(step * up.out_channels, -1).contiguous()
        bank.append((packed, up.bias.detach().repeat(step), step, start))
    return tuple(bank)


def _polyphase_up(x, packed):
    weight, bias, step, start = packed
    length = x.shape[-1]
    adjacent = torch.cat((F.pad(x, (1, 0)), F.pad(x, (0, 1))), dim=1)
    y = F.linear(adjacent.transpose(1, 2), weight, bias)
    y = y.reshape(x.shape[0], (length + 1) * step, -1)
    return y[:, start:start + length * step].transpose(1, 2)


def _hip_synthesis(decoder, bank, latent, wave, g):
    from model_converter.rvc.models import LRELU_SLOPE

    x = decoder.conv_pre(latent) + decoder.cond(g)
    for stage, packed in enumerate(bank):
        x = _polyphase_up(F.leaky_relu(x, LRELU_SLOPE), packed)
        source = decoder.noise_convs[stage](wave)
        x = x[..., :source.shape[-1]] + source
        values = []
        for branch in range(3):
            index = 3 * stage + branch
            block = decoder.resblocks[index]
            z = x
            for depth, pair in enumerate(zip(block.convs1, block.convs2)):
                h = z
                for j, layer in enumerate(pair):
                    activation = F.leaky_relu(h, LRELU_SLOPE)
                    # Keep the sensitive 7-tap branch and first 11-tap pair
                    # out of autocast. Never downcast the residual sum.
                    if 60 <= 6 * index + 2 * depth + j < 68:
                        with torch.autocast("cuda", enabled=False):
                            h = layer(activation.float())
                    else:
                        h = layer(activation)
                z = z + h
            values.append(z)
        x = (values[0] + values[1] + values[2]) / 3
    return torch.tanh(decoder.conv_post(F.leaky_relu(x)))


def _unfold_residuals(decoder):
    """Strict FP32: retain each kernel width and use a single im2col buffer per op."""
    from model_converter.rvc.models import LRELU_SLOPE

    if not _standard_residuals(decoder):
        return None

    def conv(x, layer):
        columns = F.unfold(x.unsqueeze(2), (1, layer.kernel_size[0]),
                           dilation=(1, layer.dilation[0]), padding=(0, layer.padding[0]))
        # CUDA decoder graphs always have a single lane per replay.
        return torch.addmm(layer.bias[:, None], layer.weight.flatten(1), columns[0])[None]

    def stage(i, x):
        shared = F.leaky_relu(x, LRELU_SLOPE)
        values = []
        for block in decoder.resblocks[i * 3:i * 3 + 3]:
            z = x
            for j, (a, b) in enumerate(zip(block.convs1, block.convs2)):
                h = conv(shared if not j else F.leaky_relu(z, LRELU_SLOPE), a)
                z = z + conv(F.leaky_relu(h, LRELU_SLOPE), b)
            values.append(z)
        return (values[0] + values[1] + values[2]) / 3
    return stage


def _grouped_residuals(decoder):
    """Prepare the standard RVC v2 NSF residual banks once for FP16 graph replay."""
    from model_converter.rvc.models import LRELU_SLOPE

    if not _standard_residuals(decoder):
        return None

    def pack(convs, groups):
        weights = []
        for conv in convs:
            pad = (11 - conv.kernel_size[0]) // 2
            weights.append(F.pad(conv.weight.detach(), (pad, pad)))
        weight = torch.cat(weights).half().unsqueeze(2).contiguous(memory_format=torch.channels_last)
        bias = torch.cat([c.bias.detach() for c in convs]).half()
        dilation = convs[0].dilation[0]
        return lambda x: F.conv2d(x, weight, bias, padding=(0, dilation * 5),
                                  dilation=(1, dilation), groups=groups)

    # The first convolution reads a common input. Subsequent convolutions
    # operate on three independent channel groups. Keep the packed tensors
    # reachable through the graph's callable for the entire replay lifetime.
    banks = []
    for i in range(0, 12, 3):
        blocks = decoder.resblocks[i:i + 3]
        banks.append([(pack([b.convs1[j] for b in blocks], 1 if j == 0 else 3),
                       pack([b.convs2[j] for b in blocks], 3)) for j in range(3)])

    def stage(i, x):
        x = x.unsqueeze(2).contiguous(memory_format=torch.channels_last)
        for j, (first, second) in enumerate(banks[i]):
            update = second(F.leaky_relu(first(F.leaky_relu(x, LRELU_SLOPE)), LRELU_SLOPE))
            x = update + (torch.cat((x, x, x), dim=1) if j == 0 else x)
        a, b, c = x.squeeze(2).chunk(3, dim=1)
        return (a + b + c) / 3
    return stage


def _decoder(path, device, level, tail, previous=None, *, cuda_graph=False, strict=False,
             grouped=False, unfold=False, waveform_tf32=False):
    # The standalone diagnostic also needs the packaged converter search path.
    import sys
    server = str(Path(__file__).resolve().parents[1] / "server")
    if server not in sys.path:
        sys.path.insert(0, server)
    from model_converter.rvc.codec import load_checkpoint
    from model_converter.rvc.export import inference_model

    stat = path.stat()
    key = (path.resolve(), stat.st_ino, stat.st_size, stat.st_mtime_ns, device, cuda_graph)
    reuse = previous is not None and previous.key == key
    if reuse:
        net, meta = previous.net, previous.metadata
    else:
        cpt, meta = load_checkpoint(path)
        if meta["embChannels"] != 768 or cpt["config"][2] != 192:
            raise ValueError("Expected an RVC v2 decoder with 192 latent channels")
        if getattr(preparation.local, "live", None):
            net = inference_model(cpt, False, meta, device="cpu")
            with preparation.device_step():
                net.to(device)
        else:
            net = inference_model(cpt, False, meta, device=device)
        if cuda_graph or torch.version.hip:
            for layer in net.enc_p.encoder.attn_layers:
                layer.compact_relative = True
    local_flow = (cuda_graph and strict) or bool(torch.version.hip)
    history = _flow_history(net.flow) if local_flow and tail and meta["f0"] else None
    flow_frames = tail + history if history is not None else None
    # Share only immutable weights from a matching live graph. Distinct input
    # lengths still get independent graph buffers and no global GPU cache.
    bank = None
    reused_bank = False
    if grouped and cuda_graph and level == "d" and meta["f0"]:
        reused_bank = reuse and previous.grouped_stage is not None
        bank = previous.grouped_stage if reused_bank else _grouped_residuals(net.dec)
    residuals = (_unfold_residuals(net.dec) if unfold and cuda_graph and strict and not level and meta["f0"]
                 else bank)
    hop = meta["samplingRate"] // 100
    waveform_tf32 = bool(waveform_tf32 and cuda_graph and strict and not level
                         and meta["f0"] and residuals is None)
    poly = None
    if (torch.version.hip and meta["f0"] and hop in UPSAMPLERS and level == "d"
            and os.environ.get("VC_HYBRID_EXPERIMENTAL_DECODER") == "1"):
        poly = _polyphase_bank(net.dec)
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
                wave = source[:, :, -tail*hop:] if tail else source
                if poly:
                    out = _hip_synthesis(net.dec, poly, latent, wave, g)
                elif waveform_tf32:
                    # Only executed during warm-up and capture under _capture_lock.
                    # Matrix products, the encoder, flow and oscillator stay strict.
                    saved = torch.backends.cudnn.allow_tf32
                    try:
                        torch.backends.cudnn.allow_tf32 = True
                        out = net.dec.synthesize(latent, wave, g)
                    finally:
                        torch.backends.cudnn.allow_tf32 = saved
                elif residuals is None:
                    out = net.dec.synthesize(latent, wave, g)
                else:
                    out = net.dec.synthesize(latent, wave, g, residual_stage=residuals)
        return out[0, 0].clamp(-1, 1)
    run.polyphase = bool(poly)
    run.waveform_tf32 = waveform_tf32
    run.grouped = bank is not None
    run.unfold = residuals is not None and bank is None
    run.reused_bank = reused_bank
    run.voice = _Voice(key, net, meta, bank)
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


class _Upload:
    """One transfer per replay for fixed-shape CPU inputs, excluding features."""

    def __init__(self, data):
        self.layout = {}
        size = 0
        for key, tensor in data.items():
            if key == "feats":
                continue
            end = size + tensor.nbytes
            self.layout[key] = slice(size, end), tensor.dtype, tensor.shape
            size = (end + 255) // 256 * 256
        self.buffer = torch.zeros(size, dtype=torch.uint8, device=next(iter(data.values())).device)
        data.update(self.views(self.buffer))
        self.cache = local()

    def views(self, buffer):
        return {key: buffer[span].view(dtype).view(shape)
                for key, (span, dtype, shape) in self.layout.items()}

    def prepare(self, feed, slices):
        # Only put a slab back after the replay's completion fence. A failed
        # copy or replay must never let a later call overwrite in-flight DMA.
        cached = getattr(self.cache, "slot", None)
        if cached is None:
            host = torch.zeros_like(self.buffer, device="cpu", pin_memory=True)
            cached = host, {k: v.numpy() for k, v in self.views(host).items()}
        self.cache.slot = None
        for key, target in cached[1].items():
            value = feed[key]
            np.copyto(target, value[slices[key]] if key in slices else value)
        return cached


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
        # The preparation gate excludes replay during capture. Keep inputs,
        # capture, replay and the allocator on the same per-stage stream.
        live = not torch.version.hip and getattr(preparation.local, "live", None) is not None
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
                upload = (_Upload(data) if name in ("rvc", "f0") and not torch.version.hip
                          and len(data) > 1 else None)
                if "p_len" in data:
                    data["p_len"].fill_(inputs["feats"][1])
                for _ in range(3):
                    fn(**data)
                stream.synchronize()
                if live:
                    # torch.cuda.graph also synchronizes the whole device, collects
                    # Python garbage and empties the global allocator. Only wait for
                    # this warm-up stream and keep other lanes out of capture mode.
                    with preparation.device_step():
                        graph.capture_begin(capture_error_mode="thread_local")
                        try:
                            output = fn(**data).float()
                        finally:
                            graph.capture_end()
                else:
                    with torch.cuda.graph(graph, stream=stream):
                        output = fn(**data).float()
        finally:
            if matmul is not None:
                matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old

    # Keep the lock until the output is copied or its independent snapshot
    # is queued on this graph's stream. Separate stages may overlap.
    if __package__:
        from .scheduling import ReplayQueue
    else:
        from scheduling import ReplayQueue
    replay_lock = ReplayQueue()

    @torch.inference_mode()
    def replay(feed, _weights=fn, *, feature_frames=None, index_frames=None, defer=False):
        # The graph stores device addresses. Keep the module and constants alive.
        slot = upload.prepare(feed, slices) if upload is not None else None
        with replay_lock, torch.cuda.device(device), torch.cuda.stream(stream):
            features = feed.get("feats")
            # Deferred pitch and contended graphs release the queue before
            # waiting. Dedicated CPU index reads can still copy synchronously.
            asynchronous = not torch.version.hip and (defer or name == "rvc" or replay_lock.contended)
            if slot is not None:
                upload.buffer.copy_(slot[0], non_blocking=True)
            for key, value in feed.items():
                if upload is not None and key in upload.layout:
                    continue
                if key == "feats" and isinstance(value, _Features):
                    value.copy_to(data[key], stream)
                elif key == "feats" and isinstance(value, _IndexFeatures):
                    value.copy_to(data[key])
                else:
                    if key in slices:
                        value = np.ascontiguousarray(value[slices[key]])
                    data[key].copy_(torch.from_numpy(value), non_blocking=asynchronous or
                                    (name == "vec" and not torch.version.hip))
            graph.replay()
            if feature_frames is not None:
                return _Features(output, feature_frames, stream)
            snapshot = output
            if index_frames is not None:
                count = index_frames // 2 + 1
                if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 768 or count > output.shape[1]:
                    raise ValueError("Invalid ContentVec window")
                snapshot = output[0, -count:]
            # The graph owns the static result. Queue a private snapshot before
            # handing off the graph, then wait outside the FIFO, including for
            # RMVPE and the ContentVec tail consumed by a CPU index.
            if asynchronous:
                result = torch.empty_like(snapshot, device="cpu", pin_memory=True)
                result.copy_(snapshot, non_blocking=True)
                ready = stream.record_event()
            else:
                result, ready = snapshot.cpu(), None
        if defer:
            def collect():
                ready.synchronize()
                if slot is not None:
                    upload.cache.slot = slot
                return result.numpy()
            return collect
        if ready is not None:
            ready.synchronize()
        if slot is not None:
            upload.cache.slot = slot
        if isinstance(features, _Features) and not features.valid.item():
            raise RuntimeError("Invalid ContentVec output")
        return result.numpy()
    replay.device_features = name == "vec"
    # A capability flag avoids a self-referencing closure that would keep
    # captured graph buffers alive after switching models.
    replay.deferred_pitch = name == "f0" and upload is not None
    if name == "rvc":
        replay.pack_index = _IndexFeatures
    return replay


def load_stage(runtime, name, path, frames, level, waveform_frames=None, *, backend="ROCm",
               device_id=0, graph=False, strict=False, previous=None, grouped=False, unfold=False,
               waveform_tf32=False):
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
                             cuda_graph=graph and backend == "CUDA", strict=strict, grouped=grouped,
                             unfold=unfold, waveform_tf32=waveform_tf32)
    else:
        if __package__:
            from . import torch_front
        else:
            import torch_front
        fn = previous if previous is not None else torch_front.load(name, path, device, level)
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
        if name != "rvc":
            run.front = fn
            info["reusedWeights"] = previous is not None
        else:
            info["waveformTF32"] = fn.waveform_tf32
            info["groupedResiduals"] = fn.grouped
            info["reusedGroupedWeights"] = fn.reused_bank
            info["unfoldResiduals"] = fn.unfold
            run.voice = fn.voice
            info["reusedWeights"] = fn.reused_weights
            if fn.flow_frames and fn.flow_frames < info["inputs"]["feats"][1]:
                info["flowFrames"] = fn.flow_frames
        # A shared decoder must consume all temporal inputs from its lane.
        info.update(acceleration="graph", disableTF32=strict and not info.get("waveformTF32", False),
                    stateless=name != "rvc" or {"noise", "phase", "excitation"} <= ports)
    if backend == "ROCm":
        # Checked HIP graphs and eager execution use the same immutable
        # parameters, but never share input buffers or captured replays.
        if name != "rvc":
            run.front = fn
            info["reusedWeights"] = previous is not None
        else:
            if getattr(fn, "polyphase", False):
                info.update(polyphase=True, protectedResiduals=8)
            run.voice = fn.voice
            info["reusedWeights"] = fn.reused_weights
            if fn.flow_frames and fn.flow_frames < info["inputs"]["feats"][1]:
                info["flowFrames"] = fn.flow_frames
    return run, info
