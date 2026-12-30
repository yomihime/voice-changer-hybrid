"""Hybrid inference sessions for fixed-size, 48 kHz RVC blocks."""

import os
import re
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from weakref import WeakValueDictionary

import numpy as np


if __package__:
    from . import cuda_binding, rocm, front_selection
    from .stream import (GRAPH_FRAMES, TIER_HISTORY_MS, DECODER_HISTORY, SAMPLE_CUTS_40K,
                         UPSAMPLERS, Window, native_grid, preparation)
    from .policy import PRECISION, ROUTES, parse_mix, ov_gpu, ov_half, quality_tier, rtx_preset
else:
    import cuda_binding, rocm, front_selection
    from stream import (GRAPH_FRAMES, TIER_HISTORY_MS, DECODER_HISTORY, SAMPLE_CUTS_40K,
                         UPSAMPLERS, Window, native_grid, preparation)
    from policy import PRECISION, ROUTES, parse_mix, ov_gpu, ov_half, quality_tier, rtx_preset


PROFILES = {
    **ROUTES,
    "npu": ("NPU", "NPU", "NPU"),
    "npu-vec": ("NPU", "CPU", "CPU"),
    "npu-f0": ("CPU", "NPU", "CPU"),
    "npu-decoder": ("CPU", "CPU", "NPU"),
}
OUTPUTS = {"vec": "unit12", "f0": "pitchf", "rvc": "audio"}


def front_path(pretrain, name):
    pt, legacy = (("hubert_base.pt", "content_vec_500.onnx") if name == "vec" else ("rmvpe.pt", "rmvpe.onnx"))
    path = Path(pretrain) / pt
    if path.is_file():
        return path
    fallback = front_selection.VEC_PT[1] if name == "vec" else front_selection.PITCH_PT[1]
    if front_selection.present(path.with_name(fallback), front_selection.FILES[fallback]):
        return path.with_name(fallback)
    return path.with_name(legacy)


def graph_path(name, path):
    path = Path(path)
    if name not in ("vec", "f0") or path.suffix.lower() not in (".pt", ".pth"):
        return path
    if __package__:
        from .front_graph import convert
    else:
        from front_graph import convert
    return convert(name, path)


def model_paths(model, pretrain):
    return {
        "vec": front_path(pretrain, "vec"),
        "f0": front_path(pretrain, "f0"),
        "rvc": Path(model),
    }


def short_pitch_enabled(tier, *, rtx=False):
    supported = tier in ("D", "F", "G") or (rtx and tier == "E")
    return supported and os.environ.get("VC_HYBRID_SHORT_PITCH", "1") != "0"


def tier_shape(name, block, tier):
    """Use the same default context and stage lengths for offline diagnostics."""
    win = Window(block, history=TIER_HISTORY_MS[tier.upper()] * 48,
                 short_pitch_tier=tier.upper() if short_pitch_enabled(tier.upper()) else None)
    frames = dict(vec=win.graph_frames, f0=win.pitch_graph_frames, rvc=win.decoder_graph_frames)[name]
    return frames, win.waveform if name == "rvc" and win.waveform < win.decoded else None


def input_shapes(name, frames, ports):
    if frames not in GRAPH_FRAMES:
        raise ValueError("Unsupported Hybrid graph length")
    # 80 ms of decoder context. RMVPE produces one extra frame at the right edge.
    n = frames // 480 + 8
    shapes = {
        "vec": {"audio": [1, frames // 3 + 3680]},
        "f0": {"waveform": [1, (n - 1) * 160], "threshold": [1]},
        "rvc": {"feats": [1, n, 768], "p_len": [1], "pitch": [1, n],
                "pitchf": [1, n], "sid": [1]},
    }[name]
    if name == "rvc" and set(ports) == {"feats", "p_len", "sid"}:
        del shapes["pitch"], shapes["pitchf"]
    if name == "rvc" and "noise" in ports:
        shapes.update(noise=[1, 192, n], excitation=[1, n * 480, 1], phase=[1, 1, 1])
    if set(shapes) != ports:
        raise ValueError(f"Unexpected {name} inputs {ports}, expected {list(shapes)}")
    return shapes


def _rewrite_flow(model, ov, length):
    """Rewrite only the complete set of four RVC channel reversals in memory."""
    names = {f"/flow/flows.{i}/Slice" for i in (1, 3, 5, 7)}
    ops = model.get_ordered_ops()
    if any(op.get_type_name() == "FakeQuantize" for op in ops):
        return 0  # Keep the original QDQ graph.
    targets = [op for op in ops if op.friendly_name in names]
    if len(targets) != len(names) or {op.friendly_name for op in targets} != names:
        return 0
    reverse = np.arange(191, -1, -1, dtype=np.int64)
    for op in targets:
        if op.get_type_name() != "Slice" or len(op.input_values()) != 5:
            return 0
        x = op.input_value(0)
        if x.partial_shape.is_dynamic or list(x.shape) != [1, 192, length]:
            return 0
        args = [value.get_node() for value in op.input_values()[1:]]
        if any(arg.get_type_name() != "Constant" for arg in args):
            return 0
        values = [arg.get_data() for arg in args]
        if any(a.shape != (1,) or a.dtype.kind != "i" for a in values):
            return 0
        start, end, step, axis = (int(a[0]) for a in values)
        if axis != 1 or step != -1 or not np.array_equal(np.arange(192)[start:end:step], reverse):
            return 0
    for op in targets:
        gather = ov.opset13.gather(op.input_value(0), reverse, np.int64(1))
        op.output(0).replace(gather.output(0))
    return len(targets)


def read_model(core, name, path, frames):
    """Prepare identical graphs for live sessions and the offline NPU check."""
    import openvino as ov

    model = core.read_model(model=path, weights=b"") if isinstance(path, bytes) else core.read_model(path)
    shapes = input_shapes(name, frames, {port.any_name for port in model.inputs})
    model.reshape(shapes)
    rewrites = 0
    if name == "vec":
        model = ov.Model([model.output("unit12")], model.get_parameters())
    elif name == "rvc":
        length = shapes["feats"][1]
        for op in model.get_ordered_ops():
            if (op.friendly_name == "/Mul_2_output_0_flow_tail" and op.get_type_name() == "Slice"
                    and op.output(0).partial_shape.is_static and len(op.output(0).shape) == 3):
                length = op.output(0).shape[2]
                break
        rewrites = _rewrite_flow(model, ov, length)
    model.output(OUTPUTS[name])
    if len(model.outputs) != 1 or model.output().partial_shape.is_dynamic:
        raise ValueError(f"{name} requires a single static {OUTPUTS[name]} output")
    return model, shapes, rewrites


class _Request:
    """A new infer request per engine, even when the compiled graph is shared."""

    def __init__(self, compiled):
        self.compiled = compiled
        self.request = compiled.create_infer_request()

    def __call__(self, feed):
        return self.request.infer(feed, share_inputs=True, share_outputs=False)[0]


@dataclass(frozen=True)
class _Graph:
    key: tuple
    handle: object
    metadata: dict
    front_key: tuple | None = None
    pipelines: dict = field(default_factory=dict, compare=False, repr=False)

    def bind(self, name, frames):
        info = dict(self.metadata)
        if info["runtime"] == "openvino":
            return _Request(self.handle), info
        # ORT sessions receive independent feeds. Each owner has its own run counters.
        info["inputs"] = input_shapes(name, frames, set(info["inputs"]))
        return self.handle, info


def _phase_mode(name, device, transform):
    if name != "rvc" or device not in ("ORT", "CUDA") or transform not in (None, "", "a", "d"):
        return None
    flag = os.environ.get("VC_HYBRID_PHASE64")
    if flag == "0":
        return None
    return "required" if flag == "1" else "auto"


def _strict_fp32(name, device, transform, ultra=False):
    return (name == "rvc" and device == "CUDA" and transform in (None, "", "a")
            and os.environ.get("VC_HYBRID_DECODER_TF32", "0" if ultra else "1") == "0")


def _graph_key(name, device, path, frames, transform=None, device_id=0, *, ultra=False):
    if device not in ("CPU", "NPU", "CUDA", "ORT") and not device.startswith("GPU."):
        return None
    stat = path.stat()
    phase = _phase_mode(name, device, transform)
    strict = _strict_fp32(name, device, transform, ultra)
    if phase or strict:
        transform = (transform, phase, strict)
    return (name, device, path.resolve(), stat.st_ino, stat.st_size, stat.st_mtime_ns, transform,
            device_id if device == "CUDA" else None,
            frames if device in ("CPU", "NPU") or device.startswith("GPU.") or (device == "CUDA" and os.environ.get("VC_HYBRID_ACCEL") in
                                          ("graph", "static", "bound")) else None)


def _stateless(model):
    # Separate requests may still advance a compiled random operator's state.
    # Reject nested graphs too, as their bodies aren't in get_ordered_ops().
    unsafe = {"RandomUniform", "Multinomial", "ReadValue", "Assign", "Loop", "If", "TensorIterator"}
    return all(op.get_type_name() not in unsafe for op in model.get_ordered_ops())


def _tail_graph(path, frames, waveform_frames, *, crop_stages=False, precise_cuts=None, fast=False):
    if __package__:
        from .precision import waveform_tail
    else:
        from precision import waveform_tail
    source, _ = cuda_binding.specialize(path, "rvc", frames, input_shapes, True)
    return waveform_tail(source, waveform_frames, crop_stages=crop_stages, precise_cuts=precise_cuts, fast=fast)


def _channel_plan():
    return os.environ.get("VC_HYBRID_OV_Q72", "1") == "1"


def _cpu_plan():
    return os.environ.get("VC_HYBRID_OV_CPU_PLAN", "auto")


# Peak absolute input per convolution in the standard RMVPE 31-frame graph.
# Calibrated over 30 speech blocks (neutral and expressive). Bind to exporter
# IDs, never to iteration order. Preserve the shallow layers and recurrent head.
_DEEP_PITCH_LIMITS = {
    89: 12.0113707, 91: 4.81219673, 93: 12.0113707, 95: 14.1840153,
    97: 4.79588795, 100: 14.1840153, 102: 3.92837381, 105: 14.5680742,
    107: 3.48261881, 111: 8.86019611, 113: 2.52083802, 115: 8.86019611,
    117: 13.6609068, 119: 2.05873585, 122: 14.4089098, 124: 2.10984612,
    127: 15.2607517, 129: 1.95028377, 132: 16.2541027, 134: 1.84132993,
    137: 17.6076813, 139: 2.06125093, 142: 17.6665001, 144: 1.99992681,
    147: 17.6665001, 149: 2.36204267, 152: 17.8416557, 154: 2.00346065,
    157: 18.2493114, 159: 2.15829921, 162: 18.2493114, 164: 2.00671172,
    167: 19.0647984, 169: 1.9653337, 172: 19.0647984, 174: 2.07849693,
    177: 19.9669189, 179: 2.03094053, 182: 19.9669189, 184: 2.16413999,
    187: 19.9669189, 189: 2.10290337, 195: 14.5791569, 197: 3.34868145,
    199: 14.5791569, 201: 36.8864746, 203: 2.75228882, 206: 36.8864746,
    208: 2.47017717, 211: 36.8864746, 213: 2.54745078,
}


def _quantize_deep_pitch(model, ov, pitch_core=None):
    targets = {}
    for node in model.get_ordered_ops():
        if node.get_type_name() != "Convolution":
            continue
        match = re.fullmatch(r"/rmvpe/model/unet/(?:encoder/layers[.]4|intermediate|decoder/layers[.]0)"
                             r"/Conv_b([0-9]+)/WithoutBiases", node.friendly_name)
        if not match:
            continue
        index = int(match[1])
        x, w = node.input_values()
        if (index in targets or w.get_node().get_type_name() != "Constant"
                or x.element_type != ov.Type.f32 or w.element_type != ov.Type.f32
                or len(w.shape) != 4):
            raise ValueError("Unsupported pitch convolution")
        targets[index] = node
    if targets.keys() != _DEEP_PITCH_LIMITS.keys():
        raise ValueError("Unexpected RMVPE layout")
    ranges = {}
    if pitch_core is not None:
        if __package__:
            from .front_bank import core_ranges
        else:
            from front_bank import core_ranges
        # Only the 32 cropped convolutions use 1x3 kernels. Order by block ID,
        # independently of OpenVINO's topological order, not the 1x1 skip.
        ids = sorted(i for i, n in targets.items() if tuple(n.input_value(1).shape)[-2:] == (1, 3))
        ranges = dict(zip(ids, core_ranges(pitch_core), strict=True))
    fq = ov.opset13.fake_quantize
    for index, node in targets.items():
        x, w = node.input_values()
        peak = np.float32(_DEEP_PITCH_LIMITS[index])
        # Symmetric per-output-channel weights and per-tensor activations.
        magnitude = ranges[index] if index in ranges else np.abs(w.get_node().data).max(axis=(1, 2, 3), keepdims=True)
        scale = np.maximum(magnitude, np.float32(1e-8))
        node.input(0).replace_source_output(fq(x, -peak, peak, -peak, peak, 255).output(0))
        node.input(1).replace_source_output(fq(w, -scale, scale, -scale, scale, 255).output(0))
    model.validate_nodes_and_infer_types()
    return len(targets)


def _npu_decoder(core, model, ov):
    # CPU synthetic calibration only. The live graph must still compile
    # entirely for the requested NPU. Leave sensitive residuals in float.
    if __package__:
        from . import ov_decoder
    else:
        import ov_decoder
    if model.input("feats").shape[1] not in (60, 80):
        return 0
    nodes = ov_decoder._decoder_layers(model, ov, count=72)
    chosen = [node for i, node in enumerate(nodes) if not 60 <= i < 68]
    cfg = dict(INFERENCE_PRECISION_HINT="f32", INFERENCE_NUM_THREADS=_cpu_threads("rvc"), NUM_STREAMS=1)
    limits = ov_decoder._calibrate_decoder(core, model, chosen, ov, cfg)
    if not np.all(np.isfinite(limits) & (limits > 1e-6) & (limits < 1e5)):
        raise ValueError("Invalid NPU decoder calibration")
    ov_decoder._apply_decoder_ranges(chosen, limits, ov)
    return len(chosen)


def _accelerator_plan(device):
    if device == "NPU":
        return os.environ.get("VC_HYBRID_EXPERIMENTAL_DECODER") == "1"
    return device.startswith("GPU.") and os.environ.get("VC_HYBRID_OV_GPU_POLYPHASE", "1") == "1"


def _polyphase_decoder(model, ov):
    """Replace all four validated transposed convolutions or leave the model alone."""
    nodes = [node for node in model.get_ordered_ops() if node.get_type_name() == "ConvolutionBackpropData"]
    if len(nodes) != 4:
        return False
    strides = tuple(tuple(node.get_attributes()["strides"]) for node in nodes)
    layout = next((spec for spec in UPSAMPLERS.values() if tuple((s,) for s, _, _ in spec) == strides), None)
    if not layout:
        return False
    for node, (step, kernel, pad) in zip(nodes, layout):
        attrs = node.get_attributes()
        if (len(node.input_values()) != 2 or attrs["strides"] != [step] or attrs["dilations"] != [1]
                or attrs["auto_pad"] != "explicit" or attrs["output_padding"] != [0]
                or attrs["pads_begin"] != [pad] or attrs["pads_end"] != [pad]):
            return False
        x, w = node.input_values()
        if (w.get_node().get_type_name() != "Constant" or x.partial_shape.is_dynamic
                or x.element_type not in (ov.Type.f32, ov.Type.f16) or w.element_type != x.element_type
                or len(w.shape) != 3 or len(x.shape) != 3 or x.shape[0] != 1
                or w.shape[0] != x.shape[1] or w.shape[2] != kernel):
            return False
    ops = ov.opset13
    for node, (step, kernel, start) in zip(nodes, layout):
        x, w = node.input_values()
        channels, outputs, _ = w.shape
        length = x.shape[2]
        # Phase r gets kernel[r + step] from the previous input and
        # kernel[r] from the current one. Fold the shuffle into the weights.
        # A 16-tap / stride-10 kernel has only six previous-input phases.
        # Extend its right side with zeros, keeping the original three-tap origin.
        taps = w.get_node().data
        if kernel < 2 * step:
            taps = np.pad(taps, ((0, 0), (0, 0), (0, 2 * step - kernel)))
        matrix = taps.reshape(channels, outputs, 2, step)
        matrix = matrix.transpose(3, 1, 2, 0)[:, :, ::-1, :]
        matrix = np.ascontiguousarray(matrix.reshape(step * outputs, channels * 2))
        zero = matrix.dtype.type(0)
        left = ops.pad(x, [0, 0, 1], [0, 0, 0], "constant", zero)
        right = ops.pad(x, [0, 0, 0], [0, 0, 1], "constant", zero)
        y = ops.matmul(ops.concat([left, right], 1), ops.constant(matrix), True, True)
        y = ops.reshape(y, np.array([1, (length + 1) * step, outputs], np.int64), False)
        y = ops.slice(y, np.array([start], np.int64), np.array([start + step * length], np.int64),
                      np.array([1], np.int64), np.array([1], np.int64))
        y = ops.transpose(y, np.array([0, 2, 1], np.int64))
        if y.output(0).shape != node.output(0).shape:
            raise ValueError("Unexpected upsampling length")
        node.output(0).replace(y.output(0))
    model.validate_nodes_and_infer_types()
    return True


def _openvino(core, name, path, frames, device, *, half=False, waveform_frames=None, mixed=None,
              deep_int8=False, decoder_int8=False, pitch_core=None):
    if decoder_int8 == 72:
        try:
            return _compile_ov(core, name, path, frames, device, half, waveform_frames,
                               polyphase=True, decoder_int8=72)
        except Exception as exc:
            reason = type(exc).__name__
        run, info = _openvino(core, name, path, frames, device, half=half,
                              waveform_frames=waveform_frames, decoder_int8=True)
        info["channelFallback"] = reason
        return run, info
    if decoder_int8:
        try:
            return _compile_ov(core, name, path, frames, device, half, waveform_frames,
                               polyphase=True, decoder_int8=True)
        except Exception as exc:
            reason = type(exc).__name__
        # Discard partially rewritten graphs. Keep polyphase and the normal
        # waveform fallback chain on the same device and time window.
        run, info = _openvino(core, name, path, frames, device, half=half, waveform_frames=waveform_frames)
        info["decoderInt8Fallback"] = reason
        return run, info
    if deep_int8:
        try:
            return _compile_ov(core, name, path, frames, device, half, None, deep_int8=True, pitch_core=pitch_core)
        except Exception as exc:
            reason = type(exc).__name__
        # Re-read a pristine graph after an unsupported rewrite or compiler.
        run, info = _compile_ov(core, name, path, frames, device, half, None)
        info["deepInt8Fallback"] = reason
        return run, info
    polyphase_failure = None
    # A failed rewrite may leave a partially mutated graph. Always rebuild
    # from the original bytes, retaining precision and the selected device.
    if name == "rvc" and waveform_frames and _accelerator_plan(device):
        try:
            return _compile_ov(core, name, path, frames, device, half, waveform_frames, mixed,
                               polyphase=True)
        except (RuntimeError, ValueError, TypeError, MemoryError, ImportError, KeyError) as exc:
            polyphase_failure = type(exc).__name__
    if mixed:
        try:
            run, info = _compile_ov(core, name, path, frames, device, half, waveform_frames, mixed)
            if polyphase_failure:
                info["polyphaseFallback"] = polyphase_failure
            return run, info
        except Exception as exc:
            reason = type(exc).__name__
        # The OpenVINO-only package need not include ORT's FP16 converter.
        run, info = _openvino(core, name, path, frames, device, half=half, waveform_frames=waveform_frames)
        info["tierFallback"] = reason
        return run, info
    if waveform_frames:
        if (name == "rvc" and device == "CPU"
                and _cpu_plan() in ("auto", "floatcontent", "floatdecoder", "polyphase", "both")
                and ((frames, waveform_frames) in ((52 * 480, 60), (72 * 480, 80))
                     or (isinstance(path, Path) and native_grid(path)))):
            try:
                return _compile_ov(core, name, path, frames, device, half, waveform_frames, polyphase=True)
            except (ValueError, RuntimeError, TypeError, MemoryError):
                # Re-read the unchanged cropped model before falling back to a longer window.
                pass
        try:
            run, info = _compile_ov(core, name, path, frames, device, half, waveform_frames)
            if polyphase_failure:
                info["polyphaseFallback"] = polyphase_failure
            return run, info
        except Exception as exc:
            reason = type(exc).__name__
        # Unsupported graph or device compiler. Retain the same device and history.
        run, info = _compile_ov(core, name, path, frames, device, half, None)
        info["waveformFallback"] = reason
        return run, info
    return _compile_ov(core, name, path, frames, device, half, None)


def _compile_ov(core, name, path, frames, device, half, waveform_frames, mixed=None, *,
                tile=True, polyphase=False, deep_int8=False, decoder_int8=False, low_cpu=False, pitch_core=None):
    import openvino as ov

    is_gpu = device.startswith("GPU.")
    if is_gpu and not any(device == f"GPU.{c['id']}" and c["fp16" if half else "fp32"]
                          for c in ov_gpu.cards(core)):
        raise ValueError("OpenVINO GPU or requested precision unavailable")

    accelerator = polyphase and (is_gpu or device == "NPU")
    crop_stages = (device != "NPU" or accelerator) and os.environ.get("VC_HYBRID_TRIM_RESIDUALS", "1") != "0"
    # Both windows leave the same 400 ms synthesis margin. Check the
    # receptive field on the actual model before discarding any prefix.
    precise = waveform_frames == 60 or (device == "CPU" and frames == 72 * 480 and waveform_frames == 80)
    precise = (precise and not mixed) or (accelerator and waveform_frames in (60, 80))
    cuts = (20, 25, 25, 25) if crop_stages and precise else None

    native = name == "rvc" and waveform_frames and native_grid(path)

    def cache_key():
        k = _graph_key(name, device, path, frames, mixed or ("h" if half else None))
        if native:
            k = (*k, "native-tail-v1")
        if low_cpu:
            k = (*k, "low-cpu")
        return (*k, waveform_frames, tile, crop_stages, cuts, accelerator) if name == "rvc" else k

    key = None
    if is_gpu and os.name == "nt" and "VC_HYBRID_POLICY" in os.environ:
        key = cache_key()
    source = (_tail_graph(path, frames, waveform_frames, crop_stages=crop_stages, precise_cuts=cuts)
              if waveform_frames else path)
    if mixed:
        if __package__:
            from .precision import convert
        else:
            from precision import convert
        if not isinstance(source, bytes):
            source, _ = cuda_binding.specialize(path, name, frames, input_shapes, False)
        source = convert(source, name, mixed)
    model, shapes, rewrites = read_model(core, name, source, frames)
    if deep_int8:
        deep_int8 = _quantize_deep_pitch(model, ov, pitch_core)
        rewrites += deep_int8
    if is_gpu and name == "rvc":
        rewrites += ov_gpu.prepare_decoder(model, ov)
    tiled = bool(tile and (is_gpu or device == "NPU") and name == "rvc"
                 and ov_gpu.tile_phase(model, ov))
    rewrites += int(tiled)
    cfg = ov_gpu.low_cpu_options(core, device) if low_cpu else {"PERFORMANCE_HINT": "LATENCY"}
    if device != "NPU":
        # For mixed graphs preserve the FP32 oscillator / pitch output path.
        cfg["INFERENCE_PRECISION_HINT"] = "f16" if half and not mixed else "f32"
    if device == "CPU":
        cfg.update(INFERENCE_NUM_THREADS=_cpu_threads(name), NUM_STREAMS=1, ENABLE_CPU_PINNING=False)
    stateless = _stateless(model)
    if decoder_int8:
        if (not stateless or not cuts or device != "CPU" or half
                or (native and b"vc_residual_0_0_start" not in source)):
            raise ValueError("Unsupported decoder calibration profile")
        if __package__:
            from . import ov_decoder
        else:
            import ov_decoder
        calibration = ov_decoder.prepare(core, model, source, ov, cfg, ov_gpu.disk_cache(),
                                         channel_tail=decoder_int8 == 72)
        decoder_layers = 72 if decoder_int8 == 72 else 54
        rewrites += decoder_layers
    selected = 0
    if accelerator and device == "NPU":
        selected = _npu_decoder(core, model, ov)
    if polyphase:
        polyphase = _polyphase_decoder(model, ov)
        if (decoder_int8 or accelerator) and not polyphase:
            raise ValueError("Unsupported upsampling stages")
        rewrites += 4 if polyphase else 0
    target = "GPU" if is_gpu and ov_gpu.single_alias(core) else device
    if not stateless:
        key = None
    compiled = ov_gpu.cache.load(key, core, target, cfg) if key else None
    imported = compiled is not None
    disk_hit = None
    persistent = (is_gpu or device == "NPU") and stateless and ov_gpu.disk_cache() is not None
    try:
        if not imported:
            if persistent:
                compiled, disk_hit = ov_gpu.compile_cached(core, model, target, cfg, cache_key(), ov.get_version())
            else:
                compiled = core.compile_model(model, target, cfg)
    except RuntimeError as exc:
        if tiled:
            # Older plugins may not support exclusive CumSum. Retry without
            # tiling before changing precision or giving up the cropped graph.
            run, info = _compile_ov(core, name, path, frames, device, half, waveform_frames, mixed, tile=False, polyphase=polyphase)
            info["phaseTileFallback"] = type(exc).__name__
            return run, info
        # Some GPU plugins lack a native GRUSequence kernel. Keep every
        # operation on the requested GPU and retry only this known graph.
        if not (is_gpu and name == "f0" and "grusequence" in str(exc).lower()
                and ov_gpu.expand_pitch_gru(model, ov)):
            raise
        rewrites += 1
        compiled = core.compile_model(model, target, cfg)
    if deep_int8 or decoder_int8:
        # Do not accept expensive FP32 emulation on older CPU plugins.
        layers = (node.get_rt_info() for node in compiled.get_runtime_model().get_ordered_ops())
        if sum(info["layerType"].value == "Convolution" and info["runtimePrecision"].value.lower() in ("i8", "u8")
               for info in layers) < (decoder_layers if decoder_int8 else deep_int8):
            raise RuntimeError("OpenVINO did not lower the convolutions to INT8")
    actual = list(compiled.get_property("EXECUTION_DEVICES"))
    if target == "GPU" and actual == ["GPU"]:
        actual = [device]
    if len(actual) != 1 or not (actual[0] == device or (not is_gpu and actual[0].startswith(device + "."))):
        raise RuntimeError(f"Requested {device} for {name}, OpenVINO reports {actual}")
    if key and key != cache_key():
        raise ValueError("Model changed during GPU initialization")
    # Re-exporting an imported GPU graph can crash older native plugins.
    if key and not imported and not persistent:
        ov_gpu.cache.store(key, compiled)
    return _Request(compiled), dict(device=actual[0], runtime="openvino", version=ov.get_version(),
                                    inputs=shapes, rewrites=rewrites, options=cfg, stateless=stateless,
                                    **({"diskCacheHit": disk_hit} if disk_hit is not None else {}),
                                    **({"polyphase": True} if polyphase else {}),
                                    **({"selectedInt8": selected} if selected else {}),
                                    **({"sampleCuts": SAMPLE_CUTS_40K} if native and b"vc_residual_0_0_start" in source
                                       else {"preciseCuts": cuts} if not native and cuts and isinstance(source, bytes)
                                       and b"vc_residual_0_0_start" in source else {}),
                                    **({"decoderInt8": decoder_layers, "decoderCalibration": calibration} if decoder_int8 else {}),
                                    **({"deepInt8": deep_int8} if deep_int8 else {}),
                                    **({"phaseTile": 160} if tiled else {}),
                                    **({"graphPrecision": mixed} if mixed else {}),
                                    **({"waveformFrames": waveform_frames} if waveform_frames else {}))


def _stateless_onnx(model):
    """Only share standard, flat inference graphs with no implicit generators."""
    import onnx

    unsafe = {"Bernoulli", "Dropout", "Multinomial", "Loop", "Scan", "If"}
    return (not model.functions and not model.training_info
            and all(not t.external_data for t in model.graph.initializer)
            and all(n.domain in ("", "ai.onnx") and n.op_type not in unsafe
                    and not n.op_type.startswith("Random")
                    and all(a.type not in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
                            for a in n.attribute)
                    for n in model.graph.node))


def _ort_source(name, path):
    """Check the same graph we will execute, including on acceleration retries."""
    import onnx

    model = onnx.load(path, load_external_data=False)
    if _stateless_onnx(model):
        return path, True
    if name == "rvc" and {x.name for x in model.graph.input} == {"feats", "p_len", "pitch", "pitchf", "sid"}:
        # Older RVC exports generate noise and phase internally. Replace only
        # the known generators, then recheck *all* nodes before sharing.
        if __package__:
            from .precision import upgrade_decoder
        else:
            from precision import upgrade_decoder
        try:
            upgrade_decoder(model)
        except (ValueError, onnx.checker.ValidationError):
            return path, False
        if _stateless_onnx(model):
            return model.SerializeToString(), True
    return path, False


class _CudaStream:
    """Own a non-blocking CUDA stream for the lifetime of both ORT stages."""

    def __init__(self, directory):
        import ctypes

        if os.name != "nt" or not directory:
            raise ValueError("CUDA streams require HYBRID_CUDA_DLL_DIR on Windows")
        directory = Path(directory).resolve(strict=True)
        libraries = [directory / f"cudart64_{version}.dll" for version in (13, 12)]
        found = [dll for dll in libraries if dll.is_file()]
        if len(found) != 1:
            raise RuntimeError("Set HYBRID_CUDA_DLL_DIR to one CUDA runtime directory")
        self.library = ctypes.CDLL(str(found[0]))
        handle = ctypes.c_void_p()
        # Explicit streams are only used by the original device-zero route.
        with cuda_binding.cuda_device(self.library, 0):
            if self.library.cudaStreamCreateWithFlags(ctypes.byref(handle), 1) or not handle.value:
                raise RuntimeError("Could not create CUDA stream")
        self.handle = handle

    def __del__(self):
        if hasattr(self, "handle"):
            with cuda_binding.cuda_device(self.library, 0):
                self.library.cudaStreamDestroy(self.handle)


class _OrtRun:
    def __init__(self, session, stream, output, half, device_id=None):
        self.stream = stream
        self.session = session
        self.output = output
        self.half = half
        self.device_id = device_id
        self.cuda = cuda_binding.cuda_runtime() if device_id is not None else None

    def __call__(self, feed):
        if self.half:
            feed = {**feed, "feats": feed["feats"].astype(np.float16)}
        with cuda_binding.cuda_device(self.cuda, self.device_id):
            return self.session.run([self.output], feed)[0]

    def __del__(self):
        # ORT borrows user_compute_stream. Drop the session before its owner.
        self.session = None


def _ort(name, path, frames, device, cuda_dll_dir, stream=None, *, acceleration="", transform=None,
         device_id=0, ultra=False, waveform_frames=None):
    fuse = name == "f0" and acceleration == "graph" and os.environ.get("VC_HYBRID_GPU_PITCH", "1") != "0"
    args = name, path, frames, device, cuda_dll_dir, stream, acceleration, transform, device_id, ultra
    phase = _phase_mode(name, device, transform)
    if waveform_frames and name == "rvc" and (device != "CUDA" or acceleration == "graph"):
        try:
            return _session(*args, fuse=False, precise=bool(phase), waveform_frames=waveform_frames)
        except Exception as exc:
            # Unsupported graphs or a failed capture must first retry the full
            # window with the same precision, including required FP64 phase.
            reason = type(exc).__name__
        run, info = _ort(name, path, frames, device, cuda_dll_dir, stream, acceleration=acceleration, transform=transform,
                         device_id=device_id, ultra=ultra)
        info["waveformFallback"] = reason
        return run, info
    if phase:
        try:
            return _session(*args, fuse=False, precise=True)
        except Exception as exc:
            if phase == "required":
                raise
            # Unrecognized decoders and older providers keep their original
            # graph, device and precision tier. Never change the provider here.
            reason = type(exc).__name__
        run, info = _session(*args, fuse=False)
        info["phase64Fallback"] = reason
        return run, info
    if fuse:
        try:
            return _session(*args, fuse=True)
        except Exception:
            # Older providers may not capture the added reduction nodes. Keep
            # the requested precision and the original CUDA graph in that case.
            pass
    return _session(*args, fuse=False)


def _available_cpus():
    """Respect the worker's process affinity, including on bundled Python 3.12."""
    total = os.cpu_count() or 1
    try:
        if hasattr(os, "sched_getaffinity"):
            return min(total, len(os.sched_getaffinity(0)) or total)
        if sys.platform == "win32":
            import ctypes
            kernel = ctypes.windll.kernel32
            process, system = ctypes.c_size_t(), ctypes.c_size_t()
            if kernel.GetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.byref(process), ctypes.byref(system)):
                return min(total, process.value.bit_count() or total)
    except (OSError, AttributeError):
        pass
    return total


def _cpu_threads(name):
    available = _available_cpus()
    requested = int(os.environ.get("VC_HYBRID_CPU_THREADS") or 0)
    if 1 <= requested <= 64:
        return min(available, requested)
    # The decoder runs after both front ends and can use their entire
    # budget. Do not demote a six-core affinity mask to a four-thread pool.
    large = (os.cpu_count() or 1) >= 12
    return min(available, 6 if large and name in ("rvc", "vec") else 4)


def open_ort_session(name, source, device, cuda_dll_dir=None, stream=None, acceleration="", device_id=0, *, tf32=None):
    """Construct and verify a session without assuming an RVC tensor signature."""
    if device not in ("ORT", "CUDA", "ROCm"):
        raise ValueError(f"Unknown ONNX Runtime device {device}")
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if device == "ROCm":
        if os.environ.get("VC_HYBRID_ROCM") != "1":
            raise RuntimeError("ROCm requires an enabled MIGraphX device")
        providers.insert(0, rocm.PROVIDER)
    if device == "CUDA":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDA requires an ONNX Runtime build with CUDAExecutionProvider")
        if cuda_dll_dir:
            ort.preload_dlls(directory=str(Path(cuda_dll_dir).resolve(strict=True)))
        # Shape operations may be assigned to CPU even when CUDA is active.
        providers.insert(0, "CUDAExecutionProvider")
    options = ort.SessionOptions()
    options.intra_op_num_threads = _cpu_threads(name) if device == "ORT" else 4
    options.inter_op_num_threads = 1
    if device in ("CUDA", "ROCm"):
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    for kind in ("intra", "inter"):
        options.add_session_config_entry(f"session.{kind}_op.allow_spinning", "0")
    cuda_options = {"device_id": str(device_id)}
    if stream is not None:
        cuda_options.update(user_compute_stream=str(stream.handle.value), do_copy_in_default_stream="1")
    if tf32 is not None:
        cuda_options["use_tf32"] = str(int(tf32))
    if acceleration == "graph":
        cuda_options["enable_cuda_graph"] = "1"
    requested = [(providers[0], cuda_options), *providers[1:]] if device == "CUDA" else providers
    if device == "ROCm":
        requested = rocm.bind(options)
    dll = cuda_binding.cuda_runtime() if device == "CUDA" else None
    with cuda_binding.cuda_device(dll, device_id):
        session = ort.InferenceSession(source, sess_options=options, providers=requested)
    session.disable_fallback()
    actual = session.get_providers()
    if actual != providers and not (device == "ROCm" and actual == [rocm.PROVIDER]):
        raise RuntimeError(f"Requested {providers} for {name}, ONNX Runtime reports {actual}")
    assigned = rocm.verify(session, name) if device == "ROCm" else {}
    if device == "CUDA":
        if stream is not None:
            bound = session.get_provider_options()["CUDAExecutionProvider"]
            if (bound.get("has_user_compute_stream") != "1"
                    or bound.get("user_compute_stream") != str(stream.handle.value)):
                raise RuntimeError("CUDA stream binding failed")
        for group in session.get_provider_graph_assignment_info():
            assigned[group.ep_name] = assigned.get(group.ep_name, 0) + len(group.get_nodes())
        if not assigned.get("CUDAExecutionProvider"):
            raise RuntimeError(f"No nodes assigned to CUDA for {name}")
        bound = session.get_provider_options()["CUDAExecutionProvider"]
        if str(bound.get("device_id")) != str(device_id):
            raise RuntimeError(f"CUDA device binding failed for {name} on device {device_id}")
        if acceleration == "graph" and (assigned.get("CPUExecutionProvider") or bound.get("enable_cuda_graph") != "1"):
            raise RuntimeError("CUDA graph unavailable for this partition")
    return session, assigned


def _session(name, path, frames, device, cuda_dll_dir, stream, acceleration, transform, device_id, ultra,
             *, fuse, precise=False, waveform_frames=None):
    import onnxruntime as ort

    source = path if isinstance(path, bytes) else str(path)
    rewritten = False
    if acceleration or waveform_frames:
        source, rewritten = cuda_binding.specialize(path, name, frames, input_shapes,
                                                    acceleration == "graph" or device == "ROCm")
        if waveform_frames:
            if __package__:
                from .precision import waveform_tail
            else:
                from precision import waveform_tail
            source = waveform_tail(source, waveform_frames, crop_flow=device != "CUDA",
                                   crop_stages=device == "ORT" and os.environ.get("VC_HYBRID_TRIM_RESIDUALS", "1") != "0")
        if transform:
            if __package__:
                from .precision import convert
            else:
                from precision import convert
            source = convert(source, name, transform, **({"double_phase": True} if precise else {}))
        if acceleration == "graph":
            if fuse and isinstance(source, bytes):
                # A single shape keeps RMVPE shareable across all decoder tiers.
                source = cuda_binding.condition_pitch(source, frames // 480 + 8, max(TIER_HISTORY_MS.values()) // 10)
    if precise and transform != "d":
        if __package__:
            from .precision import phase64
        else:
            from precision import phase64
        source = phase64(source if isinstance(source, bytes) else Path(source).read_bytes(),
                         blocked=device == "CUDA")
    strict = _strict_fp32(name, device, transform, ultra)
    session, assigned = open_ort_session(name, source, device, cuda_dll_dir, stream, acceleration, device_id,
                                         **({"tf32": False} if strict else {}))
    actual = session.get_providers()
    if strict and session.get_provider_options()["CUDAExecutionProvider"].get("use_tf32") != "0":
        raise RuntimeError("CUDA decoder did not disable TF32")
    ports = {port.name: port.type for port in session.get_inputs()}
    if name == "f0":
        ports.pop("vc_f0_control", None)
        ports.pop("vc_f0_history", None)
    shapes = input_shapes(name, frames, ports.keys())
    if OUTPUTS[name] not in {port.name for port in session.get_outputs()}:
        raise ValueError(f"Missing {OUTPUTS[name]} output for {name}")

    if acceleration in ("bound", "graph"):
        run = cuda_binding.Bound(session, OUTPUTS[name], acceleration == "graph", name, frames, stream, device_id)
        if waveform_frames:
            run.waveform_frames = waveform_frames
        # ORT captures during the first run, after session construction. Probe
        # here while _load can still choose ordinary CUDA for just this stage.
        feed = {k: np.zeros(shape, np.int64 if k in ("pitch", "p_len", "sid") else np.float32)
                for k, shape in shapes.items()}
        if name == "rvc":
            feed["p_len"].fill(frames // 480 + 8)
            if "pitch" in feed:
                feed["pitch"].fill(1)
        if name == "f0":
            feed["threshold"].fill(.03)
        if not np.isfinite(run(feed)).all():
            raise RuntimeError("Invalid CUDA capture output")
    else:
        run = _OrtRun(session, stream, OUTPUTS[name], ports.get("feats") == "tensor(float16)",
                      device_id if device == "CUDA" else None)
    return run, dict(device="CPU" if device == "ORT" else device, runtime="onnxruntime",
                     acceleration=acceleration or "off", stftConv=rewritten, phase64=precise, disableTF32=strict,
                     version=ort.__version__, inputs=shapes, providers=actual, assigned_nodes=assigned,
                     **({"waveformFrames": waveform_frames} if waveform_frames else {}))


class Runtime:
    """One synchronous stream. Serialize configure/run/close in the owning engine."""

    def __init__(self, model, pretrain, profile="cpu", *, devices=None, fallback=None, cuda_dll_dir=None):
        mix = parse_mix(profile)
        if (not mix and profile not in PROFILES) or fallback not in (None, "cpu"):
            raise ValueError("Invalid Hybrid profile or fallback")
        if mix and (devices or fallback):
            raise ValueError("Explicit Hybrid routes cannot use fallback or device overrides")
        self.paths = model_paths(model, pretrain)
        self.rtx_model = None
        self.profile = profile
        variant = os.environ.get("VC_HYBRID_VARIANT", "")
        self.torch_cuda = variant == "torch-cuda" or (
            variant.startswith("torch-") and self.paths["rvc"].suffix.lower() == ".pth"
            and not (mix and "ROCm" in mix[0]))
        self.route, self.transforms, self.device_ids = mix or (PROFILES[profile], PRECISION.get(profile, {}), {})
        if self.transforms and (devices or fallback or os.environ.get("VC_HYBRID_ACCEL") != "graph"):
            raise ValueError("Hybrid precision presets require CUDA Graph without fallback or device overrides")
        self.devices = dict(zip(OUTPUTS, self.route))
        self.ov_half = ov_half(profile)
        for name, device in (devices or {}).items():
            if name not in OUTPUTS or not re.fullmatch(r"CPU|GPU\.\d+|NPU|CUDA|ORT", device):
                raise ValueError(f"Invalid Hybrid device mapping {name}={device}")
            self.devices[name] = device
        if not mix:
            self.device_ids = {k: 0 for k, device in self.devices.items() if device == "CUDA"}
        # The client encodes the highest preset on card N as mix-gNa-gNa-gNa.
        # Only this same-card route and cuda-all use strict decoder math.
        self.ultra = (not devices and not self.transforms and self.route == PROFILES["cuda-all"]
                      and len(set(self.device_ids.values())) == 1)
        if self.torch_cuda and (set(self.devices.values()) != {"CUDA"} or fallback or
                                os.environ.get("VC_HYBRID_ACCEL") != "graph"):
            raise ValueError("PyTorch CUDA requires a dedicated all-CUDA graph route")
        self.tier = quality_tier(profile)
        # The native client encodes G on secondary cards as an explicit mix.
        self.fast_waveform = (self.torch_cuda and self.tier in (None, "g")
                              and self.transforms == PRECISION["cuda-all-g"]
                              and len(set(self.device_ids.values())) == 1)
        # Only preset-equivalent single-card routes. Keep G's shorter
        # synthesis window independent of the residual convolution plan.
        grouped = os.environ.get("VC_HYBRID_GROUPED")
        eligible = (self.torch_cuda and len(set(self.device_ids.values())) == 1
                    and any(self.tier in (None, tier) and self.transforms == PRECISION["cuda-all-" + tier]
                            for tier in ("d", "f", "g")))
        self.grouped_decoder = (eligible and grouped == "1" if grouped is not None else
                                self.fast_waveform and os.environ.get("VC_HYBRID_G_GROUPED") == "1")
        self.unfold_decoder = (self.torch_cuda and self.ultra and self.tier in (None, "a")
                               and os.environ.get("VC_HYBRID_A_UNFOLD") == "1")
        # The native client sends an untagged same-card mix for A on GPU N>0.
        # Leave explicit primary-card mixes and other tiers untouched.
        preset_a = (self.torch_cuda and self.ultra and self.tier in (None, "a")
                    and (profile == "cuda-all" or self.tier == "a" or self.device_ids["rvc"] != 0)
                    and not self.unfold_decoder and os.environ.get("VC_HYBRID_A_STRICT") != "1")
        self.mixed_pitch = (self.torch_cuda and (preset_a or profile in ("cuda-all-e", "cuda-all-d"))
                            and os.environ.get("VC_HYBRID_TORCH_RMVPE", "1") != "0")
        self.waveform_tf32 = preset_a and os.environ.get("VC_HYBRID_DECODER_TF32") != "0"
        self.ov_mixed = {k: level for k, level in PRECISION.get("cuda-all-" + (self.tier or ""), {}).items()
                         if k in self.ov_half and k in ("rvc", "f0")}
        self.history = DECODER_HISTORY
        tier = self.tier.upper() if self.tier else None
        if self.tier:
            self.history = TIER_HISTORY_MS[self.tier.upper()] * 48
        elif (not devices and not fallback and self.route == PROFILES["cuda-all"]
                and len(set(self.device_ids.values())) == 1):
            # Native clients encode presets on nonzero GPUs as explicit stage routes.
            tier = next((name[-1].upper() for name, stages in PRECISION.items()
                         if stages == self.transforms), "A" if self.ultra else None)
            if tier:
                self.history = TIER_HISTORY_MS[tier] * 48
        self.index_tier = tier
        self.responsive_rms = tier == "A"
        self.focused_rms = tier in ("E", "D")
        self._pitch_tier = tier if short_pitch_enabled(tier, rtx=rtx_preset(profile) == "cuda-all-e") else None
        self.cuda_dll_dir = cuda_dll_dir or os.environ.get("HYBRID_CUDA_DLL_DIR")
        self.parallel = os.environ.get("VC_HYBRID_PARALLEL", "") if profile == "cuda-vec" else ""
        if "VC_HYBRID_POLICY" in os.environ and (mix or profile in ROUTES) and profile != "cpu":
            self.parallel = "threads"
        if self.parallel not in ("", "serial", "threads", "streams"):
            raise ValueError("Unknown Hybrid parallel mode")
        self.fallback = fallback
        self.close()

    @property
    def short_pitch_tier(self):
        # RTX is selected after construction and can fall back during warmup.
        if self._pitch_tier == "E" and (self.rtx_model is None or self.paths["vec"].name not in ("content_vec_500.onnx", *front_selection.VEC_PT)):
            return None
        return self._pitch_tier

    def close(self):
        release_cuda = self.torch_cuda and bool(getattr(self, "_sessions", None))
        if release_cuda:
            vec = self._sessions.get("vec")
            if getattr(vec, "pipeline", False):
                vec.lanes.discard(self)
        self._pipeline = None
        self._pipeline_failed = False
        self._sessions = {}
        self._features = None
        self._pitch = None
        self._stages = {}
        self._graphs = {}
        self._reuse = {}
        self._hip_weights = {}
        # The last lane to close releases its decoder. Only the loaded slot
        # stays pinned by the exclusive stream.
        self._decoders = WeakValueDictionary()
        self._reason = None
        self.frames = self.decoder_frames = self.pitch_frames = None
        self._waveform = None
        if release_cuda:
            # Replaced graphs leave their private pools in the caching allocator.
            # Only trim on teardown, after the last replay has finished.
            import torch
            torch.cuda.empty_cache()

    @property
    def waveform_frames(self):
        return self._stages.get("rvc", {}).get("waveformFrames")

    def _offer_fronts(self, reuse):
        # Share immutable parameters only. Each shape still captures its own
        # graph, input/output storage, replay lock and optional pitch queue.
        for graph in self._graphs.values():
            if graph.front_key is not None:
                reuse[graph.front_key] = graph.handle.front

    def standby_allowed(self):
        if not self.rtx_model or self._reason or os.environ.get("VC_HYBRID_RTX_VRAM") == "off":
            return False
        if __package__:
            from . import rtx
        else:
            import rtx
        return rtx.has_headroom(self.device_ids["rvc"])

    def standby_graphs(self):
        return tuple(self._graphs.values()) if self.standby_allowed() else None

    def reuse_from(self, active, standby):
        if isinstance(standby, tuple):
            # Still require a full key match in _load, including file identity,
            # device, precision, window and capture mode. Prefer active stages.
            if self.torch_cuda:
                self._reuse.update({g.key: g for g in standby})
            standby = None
        if self.torch_cuda:
            # Reuse compatible captured stages. Each graph guards its own feed
            # buffers, including when shared across independent timelines.
            if active.torch_cuda and not active._reason:
                self._reuse.update({g.key: g for g in active._graphs.values()})
                active._offer_fronts(self._reuse)
                # A later source may refer to another slot. Prefer a matching
                # packed bank. The loader also rechecks the file identity.
                voice = getattr(active._sessions.get("rvc"), "voice", None)
                if (voice is not None and self.paths["rvc"].resolve() == active.paths["rvc"].resolve()
                        and self.device_ids["rvc"] == active.device_ids["rvc"]
                        and ("voice" not in self._reuse or voice.grouped_stage is not None)):
                    self._reuse["voice"] = voice
            return
        if active.torch_cuda:
            return
        if not active._reason and "ROCm" in self.devices.values():
            self._reuse.update(active._hip_weights)
        if ("VC_HYBRID_POLICY" in os.environ or "NPU" in self.devices.values()) and not active._reason:
            # Recheck graph identity, device and static dimensions in _load.
            self._reuse.update({graph.key: graph for k, graph in active._graphs.items()
                                if graph.metadata.get("stateless") and graph.key[1] == self.devices[k]})
            if standby and standby.metadata.get("stateless") and standby.key[1] == self.devices["rvc"]:
                self._reuse[standby.key] = standby
            return
        if active.profile == self.profile and not active._reason and not self.parallel:
            self._reuse.update({graph.key: graph for graph in active._graphs.values()})
            if standby:
                self._reuse[standby.key] = standby

    def _precision(self, name):
        if name == "f0" and self.mixed_pitch:
            return "f"
        return self.ov_mixed.get(name, "h") if name in self.ov_half else self.transforms.get(name)

    def _torch_strict(self, name):
        return self.ultra or (name == "f0" and self.mixed_pitch)

    def _rtx_level(self, name, frames=None):
        preset = rtx_preset(self.profile)
        if preset == "cuda-all":
            return "a"
        if preset == "cuda-all-g" and name == "rvc":
            return "g"
        if name == "vec" and frames is not None:
            if __package__:
                from . import rtx
            else:
                import rtx
            return rtx.query_level(preset, self.paths[name], frames, self.decoder_frames, self._waveform)
        return self.transforms.get(name) if name in ("rvc", "f0") else None

    def _ring_width(self, name, path, frames):
        if (name != "vec" or self.tier not in ("e", "d", "f", "g")
                or self.route != ("CPU", "CPU", "CPU") or set(self.devices.values()) != {"CPU"}
                or (frames not in (3080 * 48, 10080 * 48) and not (self.tier == "g" and frames == 3280 * 48))
                or path.name not in front_selection.VEC_PT
                or os.environ.get("VC_HYBRID_OV_HISTORY") != "1"):
            return None
        return {"e": "layer", "d": 64, "f": 64, "g": 32}[self.tier]

    def _compact_content(self, name, path, frames):
        eligible = ((self.tier == "g" and frames in (3080 * 48, 3280 * 48))
                    or (self.tier == "f" and frames == 3080 * 48))
        return (name == "vec" and eligible and self.route == ("CPU", "CPU", "CPU") and set(self.devices.values()) == {"CPU"}
                and path.name in front_selection.VEC_PT and _cpu_plan() in ("auto", "floatdecoder"))

    def begin_block(self, state):
        stage = self._sessions.get("vec")
        if self._stages.get("vec", {}).get("historyRing"):
            stage.request.begin(state)

    def _deep_pitch(self, name, path, frames):
        # Restrict the longer pitch graph to the 400 ms synthesis plan.
        window = frames == 24 * 480 or (frames == 56 * 480 and self._waveform == 80
                                     and self.decoder_frames == 72 * 480)
        return (name == "f0" and window and self.tier == "g"
                and self.route == ("CPU", "CPU", "CPU") and tuple(self.devices.values()) == self.route
                and path.suffix.lower() in (".pt", ".pth") and _cpu_plan() in ("auto", "floatcontent", "floatdecoder"))

    def _mobile_plan(self, name, path, frames):
        if (os.environ.get("VC_HYBRID_OV_IGPU") != "1" or self.tier not in ("d", "f", "g")
                or len(set(self.route)) != 1 or not self.route[0].startswith("GPU.")
                or set(self.ov_half) != set(OUTPUTS) or not _accelerator_plan(self.route[0])
                or os.environ.get("VC_HYBRID_TRIM_RESIDUALS", "1") == "0"):
            return None
        if name == "vec" and path.name in front_selection.VEC_PT and os.environ.get("VC_HYBRID_OV_HISTORY") != "0":
            if frames == 3080 * 48 or (frames == 3280 * 48 and self.tier == "g"):
                return {"g": 32, "f": 48, "d": 64}[self.tier]
        if name == "f0" and frames == 11520 and path.name in front_selection.PITCH_PT:
            return "deep"
        if name == "f0" and frames in (11520, 26880) and path.name in front_selection.PITCH_PT:
            return "quiet"
        if (name == "rvc" and self._waveform in (60, 80)
                and os.environ.get("VC_HYBRID_POLICY", "111")[-1:] in ("1", "3")):
            return "packed" if self.tier in ("d", "f") and self._waveform == 60 else "phase"
        return None

    def _decoder_int8(self, name, frames):
        return (name == "rvc" and self.tier == "g"
                and (frames, self._waveform) in ((52 * 480, 60), (72 * 480, 80))
                and self.route == ("CPU", "CPU", "CPU") and tuple(self.devices.values()) == self.route
                and _cpu_plan() in ("auto", "floatcontent") and os.environ.get("VC_HYBRID_TRIM_RESIDUALS", "1") != "0")

    def _key(self, name, path, frames, *, rtx_source=None):
        if self.rtx_model is not None and (name != "rvc" or path == self.paths["rvc"] or rtx_source is not None):
            if __package__:
                from . import rtx
            else:
                import rtx
            source = (rtx_source or self.rtx_model) if name == "rvc" else path
            tail = self._waveform if name == "rvc" else None
            level = self._rtx_level(name, frames)
            return (*_graph_key(name, "CUDA", source, frames, None, self.device_ids[name]),
                    "tensorrt-rtx", tail, level, rtx.trim_residuals(tail, level), rtx.precise_cuts(tail, level),
                    rtx.sample_cuts(tail, level), rtx.resident_enabled(name), rtx.pipeline_enabled(self._waveform),
                    _graph_key(name, "CUDA", path, frames, None, self.device_ids[name]) if name == "rvc" else None)
        precision = self._precision(name)
        key = _graph_key(name, self.devices[name], path, frames, precision, self.device_ids.get(name),
                         ultra=self.ultra)
        if key and self.devices[name] == "CPU":
            if name == "vec" and _cpu_plan() in ("tiles", "both"):
                key = (*key, "tiles")
            if name == "rvc" and _cpu_plan() in ("auto", "floatcontent", "floatdecoder", "polyphase", "both"):
                key = (*key, "polyphase")
        if key and name == "rvc" and _accelerator_plan(self.devices[name]):
            key = (*key, "accelerator-polyphase")
        mobile = self._mobile_plan(name, path, frames)
        if key and mobile:
            key = (*key, "igpu", mobile)
        if key and self._decoder_int8(name, frames):
            key = (*key, "decoder-int8", _channel_plan())
        if key and self._deep_pitch(name, path, frames):
            key = (*key, "deep-int8")
        width = self._ring_width(name, path, frames)
        if key and self._compact_content(name, path, frames):
            key = (*key, "content-int8", self.tier)
        if width:
            return (*key, "ov-history", width)
        if self.torch_cuda:
            batch = name == "f0" and os.environ.get("VC_HYBRID_PITCH_BATCH") == "1"
            return (*key, "pytorch", self._torch_strict(name), frames, self._waveform if name == "rvc" else None,
                    batch, name == "rvc" and self.grouped_decoder, name == "rvc" and self.unfold_decoder,
                    name == "rvc" and self.waveform_tf32)
        # ORT normally accepts dynamic frames. A cropped graph is static.
        return (*key, frames, self._waveform) if key and name == "rvc" and self._waveform else key

    def decoder(self):
        return self._graphs.get("rvc") if not self._reason else None

    @property
    def can_share(self):
        return ((self.profile == "cpu" or bool(self.parallel)) and not self._reason and self.frames is not None
                and "NPU" not in self.devices.values()
                and tuple(self.devices.values()) == self.route
                and all(name in self._graphs
                        and self._graphs[name].metadata.get("stateless") is True for name in OUTPUTS))

    def fork(self, model=None, *, separate_cuda=False, vec=None, rtx_model=None):
        """Admission is serialized by the transport, independently of lane inference."""
        if (not self.can_share or (self.parallel == "streams" and model is not None)
                or (separate_cuda and self.parallel != "streams")):
            raise ValueError("Shared graphs unavailable")
        child = Runtime(self.paths["rvc"] if model is None else model, self.paths["vec"].parent,
                        self.profile, cuda_dll_dir=self.cuda_dll_dir)
        child.parallel = self.parallel
        child.decoder_frames = self.decoder_frames
        child._waveform = self._waveform
        child.pitch_frames = self.pitch_frames
        child.paths["vec"] = vec or self.paths["vec"]
        child.paths["f0"] = self.paths["f0"]
        child.core32 = getattr(self, "core32", False)
        if self.rtx_model is not None:
            if (model is not None and rtx_model is None) or vec is not None:
                # A different checkpoint must never inherit this voice's decoder.
                child.configure(self.frames, self.decoder_frames, self.pitch_frames, self._waveform)
                return child
            child.rtx_model = rtx_model or self.rtx_model
        for name in OUTPUTS:
            graph = self._graphs[name]
            frames = self._stage_frames(name, self.frames)
            key = child._key(name, child.paths[name], frames)
            if name == "vec" and child.paths[name] != self.paths[name]:
                child._load(self.frames, {"vec": self.devices["vec"]})
                continue
            if name == "rvc" and child.paths[name] != self.paths[name]:
                graph = self._decoders.get(key)
                if graph is None:
                    # The base slot was probed at selection. A different slot
                    # needs its own check before joining the same preset.
                    if self.transforms and not self.torch_cuda:
                        if __package__:
                            from .precision import supports_decoder
                        else:
                            from precision import supports_decoder
                        if not supports_decoder(child.paths[name]):
                            raise ValueError("Unsupported decoder for the selected precision")
                    child._load(self.frames, {"rvc": self.devices[name]})
                    if child._graphs[name].key != key or key != child._key(name, child.paths[name], frames):
                        raise ValueError("Decoder changed during loading")
                    continue
            if graph.key != key:
                raise ValueError("Graph changed on disk")
            if separate_cuda and self.devices[name] == "CUDA":
                continue
            start = perf_counter()
            run, info = graph.bind(name, frames)
            child._graphs[name] = graph
            child._sessions[name] = run
            child._stages[name] = dict(info, init_ms=1000 * (perf_counter() - start), runs=0, reused=True)
        if separate_cuda:
            child._load(self.frames, {"vec": "CUDA", "rvc": "CUDA"})
        elif self.rtx_model is not None and model is None:
            child._pipeline = self._pipeline
        child.frames = self.frames
        decoder = child.decoder()
        if not child.can_share or "noise" not in decoder.metadata["inputs"]:
            raise ValueError("Decoder requires stateless graphs and external sources")
        if child.rtx_model is not None and child._sessions["vec"].pipeline:
            vec = child._sessions["vec"]
            rvc = child._sessions["rvc"]
            # Creating a second TensorRT context under the workspace lock can
            # cost an entire packet. Do this on first shared admission, before
            # the first lane starts. Exclusive streams need no extra context.
            if not vec.lanes and rvc.workspace is vec.workspace and getattr(rvc, "_parallel", False) is None:
                if __package__:
                    from . import rtx
                else:
                    import rtx
                if rtx.has_headroom(child.device_ids["rvc"], reserve=True):
                    rvc.parallel_decoder()
            vec.lanes.add(child)
        return child

    def remember_decoder(self, child):
        decoder = child.decoder()
        if decoder is not self.decoder():
            self._decoders[decoder.key] = decoder

    def cached_decoder(self, model, *, rtx_source=None):
        return self._decoders.get(self._key("rvc", model, self.decoder_frames, rtx_source=rtx_source))

    def _stage_frames(self, name, front_frames):
        return {"rvc": self.decoder_frames, "f0": self.pitch_frames}.get(name, front_frames)

    def _load(self, front_frames, devices, reuse=None):
        stream = _CudaStream(self.cuda_dll_dir) if self.parallel == "streams" and "CUDA" in devices.values() else None
        ov_devices = set(devices.values()) - {"ORT", "CUDA", "ROCm"}
        if ov_devices:
            import openvino as ov

            core = ov.Core()
            if "NPU" in ov_devices and not any(d.split(".")[0] == "NPU" for d in core.available_devices):
                raise RuntimeError("No physical NPU reported by OpenVINO. Select the cpu profile to use CPU.")
        for position, (name, device) in enumerate(devices.items()):
            preparation.local.count = (position, len(devices))
            preparation.step("stage", name)
            frames = self._stage_frames(name, front_frames)
            start = perf_counter()
            path = self.paths[name]
            key = self._key(name, path, frames) if device == self.devices[name] else _graph_key(name, device, path, frames)
            front_key = None
            cached = reuse.get(key) if reuse and key else None
            strict = device == "CUDA" and bool(self.transforms)
            hit = cached is not None and (not strict or cached.metadata.get("acceleration") == "graph")
            ordinal = self.device_ids.get(name, 0)
            target = {"device_id": ordinal} if ordinal else {}
            if self.ultra and name == "rvc" and device == "CUDA":
                target["ultra"] = True
            if self._waveform and name == "rvc":
                target["waveform_frames"] = self._waveform
            width = self._ring_width(name, path, frames) if device == "CPU" else None
            compact = device == "CPU" and self._compact_content(name, path, frames)
            mobile = self._mobile_plan(name, path, frames)
            mobile_error = None
            prepared = None
            if (mobile and key and not hit and device == self.devices[name]
                    and ov_gpu.integrated(core, device)):
                try:
                    if mobile == "quiet":
                        prepared = _compile_ov(core, name, graph_path(name, path), frames, device,
                                               True, None, self.ov_mixed.get(name), low_cpu=True)
                        prepared[1]["integrated"] = True
                    else:
                        program, info = ov_gpu.mobile_stage(sys.modules[__name__], core, name, path,
                                                            frames, device, self._waveform, mobile, key)
                        prepared = _Request(program), info
                except (ValueError, RuntimeError, TypeError, MemoryError, KeyError, ImportError,
                        OSError, AttributeError) as exc:
                    mobile_error = type(exc).__name__
            if (not hit and prepared is None and not width and not compact and name != "rvc"
                    and path.suffix.lower() in (".pt", ".pth") and not self.torch_cuda
                    and not (device == "ROCm" and rocm.use_hip())):
                preparation.step("convert")
                path = graph_path(name, path)
                preparation.step("stage", name)
            if hit:
                run, info = cached.bind(name, frames)
            elif prepared is not None:
                run, info = prepared
            elif compact or width:
                try:
                    if __package__:
                        from . import ov_history
                    else:
                        import ov_history
                    program, info = ov_history.compile_program(
                        core, path, frames, width, _cpu_threads(name), compact=compact, tier=self.tier,
                        tiled=_cpu_plan() in ("tiles", "both") and width == 32 and frames == 3080 * 48)
                    run = _Request(program)
                except (ValueError, RuntimeError, OSError, MemoryError, ImportError, TypeError, KeyError) as exc:
                    run, info = _openvino(core, name, graph_path(name, path), frames, device)
                    info["historyFallback" if width else "contentFallback"] = type(exc).__name__
            elif self.rtx_model is not None:
                if __package__:
                    from . import rtx
                else:
                    import rtx
                workspace = getattr(self._sessions.get("vec"), "workspace", None) if name == "rvc" else None
                run, info = rtx.load_stage(sys.modules[__name__], name,
                                           self.rtx_model if name == "rvc" else path,
                                           frames, ordinal, target.get("waveform_frames"), self._rtx_level(name, frames),
                                           pipeline=rtx.pipeline_enabled(self._waveform), workspace=workspace)
                if workspace is not None:
                    info["workspaceShared"] = run.workspace is workspace
            elif self.torch_cuda:
                if __package__:
                    from . import torch_backend
                else:
                    import torch_backend
                args = (sys.modules[__name__], name, path, frames, self._precision(name),
                        self._waveform if name == "rvc" else None)
                options = dict(backend="CUDA", device_id=ordinal, graph=True, strict=self._torch_strict(name),
                               previous=reuse.get("voice") if name == "rvc" and reuse else None)
                if name != "rvc":
                    # Keep the file identity, GPU and precision from admission.
                    # Zero is not a valid graph length.
                    front_key = self._key(name, path, 0)
                    options["previous"] = reuse.get(front_key) if reuse else None
                if name == "rvc" and self.waveform_tf32:
                    options["waveform_tf32"] = True
                if name == "rvc" and (self.grouped_decoder or self.unfold_decoder):
                    plan = "grouped" if self.grouped_decoder else "unfold"
                    reason = None
                    try:
                        run, info = torch_backend.load_stage(*args, **options, **{plan: True})
                    except RuntimeError as exc:
                        reason = type(exc).__name__
                    if reason:
                        # Release the failed graph's traceback before retrying on the same GPU.
                        run, info = torch_backend.load_stage(*args, **options)
                        info[plan + "Fallback"] = reason
                else:
                    run, info = torch_backend.load_stage(*args, **options)
            elif device == "ROCm" and (self.tier or rocm.use_hip()):
                # HIP exposes device zero only. Share immutable weights across
                # shapes, never captured replays or MIGraphX sessions.
                hip_key = None
                if rocm.use_hip() and (name != "rvc" or path.suffix.lower() == ".pth"):
                    stat = path.stat()
                    level = PRECISION.get("cuda-all-" + (self.tier or ""), {}).get(name)
                    hip_key = ("hip", 0, name, path.resolve(), stat.st_ino, stat.st_size, stat.st_mtime_ns, level)
                    if reuse and hip_key in reuse:
                        target["previous"] = reuse[hip_key]
                run, info = rocm.load_stage(sys.modules[__name__], name, path, frames, self.tier, **target)
                if hip_key and info["runtime"] == "pytorch":
                    self._hip_weights[hip_key] = run.voice if name == "rvc" else run.front
            elif device in ov_devices:
                if self._decoder_int8(name, frames):
                    target["decoder_int8"] = 72 if _channel_plan() else True
                if self._deep_pitch(name, self.paths[name], frames):
                    target["deep_int8"] = True
                    if self.paths[name].name == front_selection.PITCH_PT[2]:
                        target["pitch_core"] = self.paths[name]
                if name in self.ov_mixed and device.startswith("GPU."):
                    target["mixed"] = self.ov_mixed[name]
                run, info = _openvino(core, name, path, frames, device, **target,
                                      **({"half": True} if name in self.ov_half else {}))
            elif device in ("CUDA", "ORT") and (self.parallel or (
                    device == "CUDA" and os.environ.get("VC_HYBRID_ACCEL") in ("graph", "static", "bound"))):
                path, stateless = _ort_source(name, path)
                accel = os.environ.get("VC_HYBRID_ACCEL") if device == "CUDA" and not stream and stateless else None
                if strict:
                    # Unlike optional acceleration on the original routes, a requested
                    # precision tier must never silently run an unconverted model.
                    if accel != "graph":
                        raise ValueError("Preset requires stateless CUDA graphs")
                    run, info = _ort(name, path, frames, device, self.cuda_dll_dir,
                                     acceleration=accel, transform=self.transforms.get(name), **target)
                elif accel in ("graph", "static", "bound"):
                    try:
                        run, info = _ort(name, path, frames, device, self.cuda_dll_dir, acceleration=accel, **target)
                    except Exception as exc:
                        run, info = _ort(name, path, frames, device, self.cuda_dll_dir, **target)
                        info["accelerationError"] = type(exc).__name__
                else:
                    run, info = _ort(name, path, frames, device, self.cuda_dll_dir, stream, **target)
                info.update(stateless=stateless, explicitStream=stream is not None)
            else:
                if strict:
                    raise ValueError("CUDA graph unavailable for preset")
                run, info = _ort(name, path, frames, device, self.cuda_dll_dir, **target)
            # The client validates the public route (including E/D's 'a'
            # pitch stage). PyTorch reports the internal convolution plan
            # separately in graphPrecision, also used for graph isolation.
            if mobile_error:
                info["integratedFallback"] = mobile_error
            info["precision"] = "h" if name in self.ov_half else self.transforms.get(name) or "a"
            if device == "CUDA":
                info["deviceId"] = ordinal
            if key and (self.torch_cuda or isinstance(run, _Request) or device == "ORT" or (device == "CUDA" and self.parallel)):
                handle = run.compiled if isinstance(run, _Request) else run
                self._graphs[name] = cached if hit else _Graph(key, handle, info, front_key)
            self._sessions[name] = run
            self._stages[name] = dict(info, init_ms=1000 * (perf_counter() - start), runs=0, reused=hit)
        self.frames = front_frames
        preparation.local.count = (len(devices), len(devices))
        preparation.step("warm")

    def configure(self, frames, decoder_frames=None, pitch_frames=None, waveform_frames=None):
        if pitch_frames is None:
            pitch_frames = frames
        if decoder_frames is None:
            decoder_frames = frames
        if (frames not in GRAPH_FRAMES or decoder_frames not in GRAPH_FRAMES or decoder_frames > frames
                or pitch_frames not in GRAPH_FRAMES or pitch_frames > frames):
            raise ValueError("Unsupported Hybrid graph length")
        # G already limits the latent window to block + 400 ms. Its local
        # convolutions can still skip the discarded prefix on OpenVINO.
        total = decoder_frames // 480 + 8
        device = self.devices["rvc"]
        ov_decoder = device == "CPU" or device.startswith("GPU.") or _accelerator_plan(device)
        # If the requested context itself is shorter than the margin,
        # decoder_frames == frames and none of its prefix may be discarded.
        residual_only = (self.tier == "g" and ov_decoder and decoder_frames < frames
                         and os.environ.get("VC_HYBRID_TRIM_RESIDUALS", "1") != "0")
        if (not waveform_frames or waveform_frames > total or (waveform_frames == total and not residual_only)
                or (self.devices["rvc"] == "CUDA" and os.environ.get("VC_HYBRID_ACCEL") != "graph")
                or os.environ.get("VC_HYBRID_WAVEFORM_TAIL", "1") == "0"):
            waveform_frames = None
        if ((frames, decoder_frames, pitch_frames, waveform_frames)
                == (self.frames, self.decoder_frames, self.pitch_frames, self._waveform)):
            return
        front_selection.resolve_pitch(self, pitch_frames)
        for path in self.paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        reuse = self._reuse
        reuse.update(self._hip_weights)
        # Changing the extra context often leaves pitch and decoder shapes
        # unchanged. Keep only compatible stages and bind fresh requests.
        if not self._reason and not self.torch_cuda:
            for name, length in (("vec", frames), ("f0", pitch_frames), ("rvc", decoder_frames)):
                graph = self._graphs.get(name)
                if name == "rvc" and waveform_frames != self._waveform:
                    continue
                if (graph and graph.metadata.get("stateless")
                        and graph.key == self._key(name, self.paths[name], length)):
                    reuse[graph.key] = graph
        if self.torch_cuda:
            self._offer_fronts(reuse)
        if self.torch_cuda and "voice" not in reuse:
            reuse["voice"] = getattr(self._sessions.get("rvc"), "voice", None)
        self.close()
        self.decoder_frames, self.pitch_frames = decoder_frames, pitch_frames
        self._waveform = waveform_frames
        try:
            loader = getattr(preparation.local, "load", None)
            if loader is None:
                self._load(frames, self.devices, reuse)
            else:
                loader(self, frames, reuse)
        except Exception as exc:
            self.close()
            if not self.fallback or set(self.devices.values()) == {"CPU"}:
                raise
            # /info is public to the client. Exceptions can contain local paths.
            self._reason = f"Initialization failed ({type(exc).__name__}), switched to CPU"
        if self._reason is not None:
            try:
                self.decoder_frames, self.pitch_frames = decoder_frames, pitch_frames
                self._load(frames, dict.fromkeys(OUTPUTS, "CPU"))
            except Exception:
                self.close()
                raise

    @property
    def parallel_front(self):
        # Warm a replacement one stage at a time, in gaps left by playback.
        if getattr(preparation.local, "between", None):
            return False
        devices = {self._stages[k]["device"] for k in ("vec", "f0")}
        flag = os.environ.get("VC_HYBRID_PARALLEL_FRONT")
        if self.parallel == "serial" or flag == "0":
            return False
        if "CUDA" in devices or flag == "1":
            return True
        if "CPU" in devices and len(devices) == 2:
            return True
        if devices != {"CPU"}:
            return False
        # An explicit budget is shared by the two front ends. Run them in
        # sequence so each can use the selected pool without oversubscription.
        if int(os.environ.get("VC_HYBRID_CPU_THREADS") or 0) > 0:
            return False
        count = _available_cpus()
        return (count >= 6 and (os.cpu_count() or 1) >= 12) or (count >= 8 and all(
            self._stages[k].get("runtime") == "onnxruntime" for k in ("vec", "f0")))

    def gpu_pitch(self, feed, window, semitones, state):
        # The conditioned ORT graph overwrites the entire overlap. Use the
        # raw RMVPE output for the short-window history policy instead.
        if window.short_pitch:
            return None
        pitch, decoder = self._sessions.get("f0"), self._sessions.get("rvc")
        device = self.device_ids.get("f0")
        if (device is None or device != self.device_ids.get("rvc")
                or not getattr(pitch, "conditioned", False) or not pitch.copy
                or not getattr(decoder, "copy", None) or pitch.n + pitch.history < window.decoded + 3):
            return None
        if self._pitch is None or self._pitch[0] != window:
            self._pitch = window, cuda_binding.DevicePitch(pitch.n, window, device, pitch.history)
        lane = self._pitch[1]
        if state.device_pitch is not lane:
            lane.sync_history(state.pitch, upload=True)
            state.device_pitch = lane
        lane.control[0].fill(2 ** (semitones / 12))
        result = pitch(feed, lane)
        self._stages["f0"]["runs"] += 1
        return result

    def pack_index(self, units, nearest, pitch, options):
        pack = getattr(self._sessions.get("rvc"), "pack_index", None)
        return pack(units, nearest, pitch, options) if pack is not None else None

    def index_units(self, audio):
        vec = self._sessions.get("vec")
        captured = getattr(vec, "device_features", False)
        if not captured and (not isinstance(vec, cuda_binding.Bound) or not vec.copy
                             or vec.result is None or vec.result.data_type() != "tensor(float)"):
            return None
        info = self._stages["vec"]
        if list(audio.shape) != info["inputs"]["audio"] or audio.dtype != np.float32:
            raise ValueError("Invalid CUDA input")
        n = self.decoder_frames // 480 + 8
        units = (vec({"audio": audio}, index_frames=n) if captured else
                 vec({"audio": audio}, cuda_binding.HostUnits(n)))
        if not np.isfinite(units).all():
            raise RuntimeError("Invalid ContentVec output")
        info["runs"] += 1
        return units

    def gpu_features(self, audio):
        vec, decoder = self._sessions.get("vec"), self._sessions.get("rvc")
        device_id = self.device_ids.get("vec")
        # HIP currently exposes just device 0. Both graphs must have passed
        # checked replay. A mixed MIGraphX or eager decoder needs host arrays.
        hip = (self.devices["vec"] == self.devices["rvc"] == "ROCm"
               and all(self._stages[k].get("acceleration") == "hip-graph" for k in ("vec", "rvc")))
        if not hip and (device_id is None or self.device_ids.get("rvc") != device_id):
            return None
        if self.rtx_model is not None:
            if os.environ.get("VC_HYBRID_RTX_FEATURES", "1") == "0":
                return None
            feed = {"audio": audio}
            self._check_input("vec", feed)
            if self._features is None:
                self._features = vec.feature_buffer(self._stages["rvc"]["inputs"]["feats"])
            result = vec(feed, features=self._features)
            self._stages["vec"]["runs"] += 1
            return result
        if self.torch_cuda or hip:
            if not getattr(vec, "device_features", False) or os.environ.get("VC_HYBRID_TORCH_FEATURES", "1") == "0":
                return None
        elif not getattr(vec, "copy", None) or not getattr(decoder, "copy", None):
            return None
        if list(audio.shape) != self._stages["vec"]["inputs"]["audio"] or audio.dtype != np.float32:
            raise ValueError("Invalid CUDA input")
        if self.torch_cuda or hip:
            result = vec({"audio": audio}, feature_frames=self._stages["rvc"]["inputs"]["feats"][1])
        else:
            if self._features is None:
                self._features = cuda_binding.Features(self.decoder_frames, device_id)
            result = vec({"audio": audio}, self._features)
        self._stages["vec"]["runs"] += 1
        return result

    def _check_input(self, name, feed):
        if self.frames is None:
            raise RuntimeError("Configure Hybrid before inference")
        info = self._stages[name]
        if {key: list(x.shape) for key, x in feed.items()} != info["inputs"]:
            raise ValueError(f"Invalid {name} feed, expected {info['inputs']}")
        for key, value in feed.items():
            dtype = np.int64 if key in ("pitch", "p_len", "sid") else np.float32
            if value.dtype != dtype:
                raise ValueError(f"{name}.{key} requires {np.dtype(dtype)}")

    def _checked_output(self, name, result):
        if not result.size or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid {name} output")
        self._stages[name]["runs"] += 1
        return result

    def run(self, name, feed):
        between = getattr(preparation.local, "between", None)
        if between:
            between()
        self._check_input(name, feed)
        stage = self._sessions[name]
        if name == "rvc" and self._parallel_lanes():
            stage = stage.parallel_decoder()
        result = stage(feed)
        if name == "vec" and self._stages[name].get("historyRing") and stage.request.disabled:
            self._stages[name].update(historyRing=False, historyFallback="update")
            if "residentHistory" in self._stages[name]:
                self._stages[name]["residentHistory"] = False
        return self._checked_output(name, result)

    def _parallel_lanes(self):
        if self.rtx_model is None:
            return False
        vec = self._sessions["vec"]
        decoder = self._sessions["rvc"]
        return (getattr(vec, "pipeline", False) and len(vec.lanes) > 1
                and decoder.workspace is vec.workspace and bool(getattr(decoder, "_parallel", True)))

    def prepare_pipeline(self, window):
        if self.rtx_model is None or self._pipeline_failed or not self.parallel_front or self._parallel_lanes():
            return
        if self._pipeline is not None and self._pipeline.window == window:
            return
        if not all(getattr(self._sessions.get(k), "pipeline", False) for k in OUTPUTS):
            return
        if len({self._sessions[k].device for k in OUTPUTS}) != 1:
            return
        if __package__:
            from . import rtx
        else:
            import rtx
        self._pipeline = None
        try:
            # A warm decoder can be reused by other lanes. Never bind a
            # capture to another set of front ends or another fade length.
            cache = self._graphs["rvc"].pipelines
            refine = self.responsive_rms and window.local_overlap
            key = self._sessions["vec"], self._sessions["f0"], window, refine
            self._pipeline = cache.get(key)
            if self._pipeline is None:
                self._pipeline = rtx.Pipeline(self._sessions, window, refine=refine)
                cache.clear()
                cache[key] = self._pipeline
        except Exception as exc:
            self._pipeline_failed = True
            self._stages["rvc"]["pipelineFallback"] = type(exc).__name__

    def run_pipeline(self, state, options):
        plan = self._pipeline
        if not plan or plan.window != state.window or state.anchor_phase is None or self._parallel_lanes():
            return None
        try:
            decoded, raw, level = plan.run(state, options)
            self._stages["vec"]["runs"] += 1
            return self._checked_output("rvc", decoded), self._checked_output("f0", raw), level
        except Exception:
            # Let Engine reset the failed packet. Never consume the RNG twice.
            self._graphs["rvc"].pipelines.clear()
            self._pipeline = None
            self._pipeline_failed = True
            raise

    def enqueue_pitch(self, feed):
        pitch = self._sessions.get("f0")
        if self.rtx_model is not None:
            self._check_input("f0", feed)
            collect = pitch(feed, defer=True)
            return lambda: self._checked_output("f0", collect())
        if (not getattr(pitch, "deferred_pitch", False)
                or not getattr(self._sessions.get("vec"), "device_features", False)):
            return None
        self._check_input("f0", feed)
        collect = pitch(feed, defer=True)
        return lambda: self._checked_output("f0", collect())

    def info(self):
        devices = dict.fromkeys(stage["device"] for stage in self._stages.values())
        return dict(profile=self.profile, frames=self.frames, device="+".join(devices) or "unloaded",
                    **({"accelerator": "tensorrt-rtx"} if self.rtx_model is not None else {}),
                    **({"qualityTier": self.tier, "historyLimitMs": self.history // 48} if self.tier else {}),
                    **({"precision": self.profile[-1].upper()} if self.profile in PRECISION else
                       {"precision": "A"} if self.profile == "cuda-all" else {}),
                    **({"parallelMode": self.parallel} if self.parallel and self.can_share else {}),
                    requested=self.devices.copy(), stages=deepcopy(self._stages), fallback=self._reason)
