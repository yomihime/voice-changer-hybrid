"""Calibrate RVC synthesis stages without capturing speech."""
from collections import OrderedDict
import hashlib
import os
import re
import tempfile
import threading

import numpy as np


def _decoder_probes(frames=60):
    if frames not in (60, 80):
        raise ValueError("Unsupported CPU decoder window")
    # Fixed synthetic 10 ms hops. Include unvoiced regions, transitions,
    # changing pitch and correlated features. No audio or model inputs saved.
    rng = np.random.default_rng(6150)
    for i, hz in enumerate((0, 110, 185, 310, 480, 720, 145, 240)):
        pitch = np.linspace(hz, hz * 1.18, frames, dtype=np.float32)[None]
        if i % 2:
            pitch[:, :frames // 4] = 0
        if i > 5:
            pitch[:, frames - 22:] = 0
        mel = np.log1p(pitch / 700)
        low, high = np.log1p(np.array([50., 1100.]) / 700)
        features = rng.standard_normal((1, frames // 2, 768), dtype=np.float32)
        features += rng.standard_normal((1, 1, 768), dtype=np.float32)
        features *= np.float32(0.24 if i else 0)
        yield dict(feats=features.repeat(2, axis=1), p_len=np.array([frames], np.int64),
                   sid=np.array([0], np.int64), pitchf=pitch,
                   pitch=np.rint(np.clip((mel - low) * (254 / (high - low)) + 1, 1, 255)).astype(np.int64),
                   noise=rng.standard_normal((1, 192, frames), dtype=np.float32),
                   excitation=rng.standard_normal((1, frames * 480, 1), dtype=np.float32),
                   phase=np.array([[[i * 0.75]]], np.float32))


def _decoder_layers(model, ov, *, count=54):
    nodes = {}
    for node in model.get_ordered_ops():
        if node.get_type_name() != "Convolution":
            continue
        m = re.fullmatch(r"/dec/resblocks\.([0-9]+)/convs([12])\.([012])/Conv/WithoutBiases", node.friendly_name)
        if not m:
            continue
        block, group, depth = map(int, m.groups())
        index = 6 * block + 2 * depth + group - 1
        x, w = node.input_values()
        if (block >= 12 or index in nodes or w.get_node().get_type_name() != "Constant"
                or x.element_type != ov.Type.f32 or w.element_type != ov.Type.f32
                or tuple(w.shape) != (256 >> (block // 3),) * 2 + ((3, 7, 11)[block % 3],)):
            raise ValueError("Unexpected residual convolution")
        nodes[index] = node
    if len(nodes) != 72:
        raise ValueError("Expected 12 six-layer RVC residual blocks")
    return [nodes[i] for i in range(count)]


def _calibrate_decoder(core, model, layers, ov, cfg, *, channel_tail=False):
    ops = ov.opset13
    peaks = []
    for i, node in enumerate(layers):
        axes = [0, 2] if channel_tail and i >= 54 else [0, 1, 2]
        peak = ops.reduce_max(ops.absolute(node.input_value(0)), np.array(axes, np.int64), True)
        peaks.append(ops.reshape(peak, np.array([1, 1, -1], np.int64), False))
    graph = ov.Model([ops.concat(peaks, 2)], model.get_parameters())
    request = core.compile_model(graph, "CPU", cfg).create_infer_request()
    return np.max([request.infer(feed, share_inputs=True)[0].reshape(-1).copy()
                   for feed in _decoder_probes(model.input("feats").shape[1])], axis=0)


def _apply_decoder_ranges(layers, limits, ov):
    fq = ov.opset13.fake_quantize
    # 45 negative and 210 positive intervals. LeakyReLU attenuates the
    # negative tail. Keep zero exactly representable at code 45.
    for node, peak in zip(layers, limits, strict=True):
        x, w = node.input_values()
        scale = np.maximum(np.abs(w.get_node().data).max(axis=(1, 2), keepdims=True), np.float32(1e-8))
        lo = np.float32(-peak * 45 / 210)
        node.input(0).replace_source_output(fq(x, lo, peak, lo, peak, 256).output(0))
        node.input(1).replace_source_output(fq(w, -scale, scale, -scale, scale, 255).output(0))


# Last stage has 18 x 32 input channels. Balance activation and weight
# ranges along the input axis, preserving the convolution before rounding.
_CHANNELS = 54 + 18 * 32


def _apply_tail(layers, channels, ov):
    ops = ov.opset13
    for node, limits in zip(layers, channels.reshape(18, 1, 32, 1), strict=True):
        x, w = node.input_values()
        weights = w.get_node().data
        maxima = np.maximum(np.abs(weights).max(axis=(0, 2), keepdims=True), 1e-7)
        ratios = np.sqrt(np.maximum(limits, 1e-6) / maxima)
        ratios /= ratios.mean()
        if not np.isfinite(ratios).all() or ratios.min() <= 0:
            raise ValueError("Invalid residual channel scales")
        adjusted = ops.multiply(x, ops.constant(1 / ratios))
        node.input(0).replace_source_output(adjusted.output(0))
        node.input(1).replace_source_output(ops.constant(weights * ratios).output(0))
        # Reserve headroom for transients outside the synthetic corpus.
        _apply_decoder_ranges([node], [np.float32(1.15 * (limits / ratios).max())], ov)


# Only calibration ranges are retained. Compiled graphs and requests stay
# under the existing engine lifetime and per-stream isolation rules.
_recent = OrderedDict()
_lock = threading.Lock()


def _validate(peaks, count=54):
    if peaks.shape != (count,) or not np.all(np.isfinite(peaks) & (peaks > 1e-6) & (peaks < 1e5)):
        raise ValueError("Invalid RVC calibration")
    return peaks


def _read(path, key, count=54):
    size = count * 4
    with path.open("rb") as handle:
        data = handle.read(size + 33)
    if len(data) != size + 32 or data[size:] != hashlib.sha256(key + data[:size]).digest():
        raise ValueError("Invalid RVC calibration cache")
    return _validate(np.frombuffer(data[:size], dtype="<f4"), count)


def _write(path, key, peaks):
    data = peaks.astype("<f4").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with handle:
            handle.write(data + hashlib.sha256(key + data).digest())
        os.replace(handle.name, path)
    finally:
        try:
            os.unlink(handle.name)
        except FileNotFoundError:
            pass


def _limits(key, folder, calibrate, count=54):
    with _lock:
        if key in _recent:
            _recent.move_to_end(key)
            return _validate(_recent[key], count), "memory"
    path = folder / "decoder-v1" / (key.hex() + ".bin") if folder else None
    peaks = None
    if path:
        try:
            peaks = _read(path, key, count)
        except (OSError, ValueError):
            pass
    origin = "disk" if peaks is not None else "probes"
    if peaks is None:
        peaks = _validate(calibrate(), count)
        if path:
            try:
                _write(path, key, peaks)
            except OSError:
                pass
    with _lock:
        _recent[key] = peaks
        if len(_recent) > 32:
            _recent.popitem(last=False)
    return peaks, origin


def prepare(core, model, source, ov, cfg, folder, *, channel_tail=False):
    ports = {"feats", "p_len", "sid", "pitchf", "pitch", "noise", "excitation", "phase"}
    if not isinstance(source, bytes) or {p.any_name for p in model.inputs} != ports:
        raise ValueError("Expected a 48 kHz RVC graph with external sources")
    layers = _decoder_layers(model, ov, count=72 if channel_tail else 54)
    # Hash the already-cropped in-memory graph, including its actual weights.
    version = b"rvc-cpu-channel-v1:" if channel_tail else b"rvc-cpu-v1:"
    digest = hashlib.sha256(version + ov.get_version().encode())
    digest.update(source)

    def calibrate():
        return _calibrate_decoder(core, model, layers, ov, cfg, channel_tail=channel_tail)

    limits, origin = _limits(digest.digest(), folder, calibrate, _CHANNELS if channel_tail else 54)
    _apply_decoder_ranges(layers[:54], limits[:54], ov)
    if channel_tail:
        _apply_tail(layers[54:], limits[54:], ov)
    model.validate_nodes_and_infer_types()
    return origin
