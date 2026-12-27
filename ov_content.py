"""Calibrated CPU ContentVec projections for the 3 s CPU presets."""
from dataclasses import replace
import threading

import numpy as np

if __package__:
    from . import front_graph, ov_history
else:
    import front_graph
    import ov_history


_lock = threading.Lock()
_ranges = {}


def calibration_snapshot():
    """Small host-only maxima measured with synthetic probes. No voice data."""
    with _lock:
        return list(_ranges.items())


def reuse_calibration(records):
    # Matrices still undergo the normal checkpoint, producer, OV version
    # and shape checks in compile_content before any limits are consumed.
    with _lock:
        for key, limits in records:
            if (len(key) == 4 and key[1] == front_graph.PRODUCER and key[3] in (165, 175)
                    and len(limits) == 24 and all(0.2 < x < 1000 for x in limits.values())):
                _ranges.setdefault(tuple(key), limits)


def probes(samples):
    # Synthetic voiced sweeps, changing harmonics and broadband transients.
    rng = np.random.default_rng(713)
    t = np.arange(samples) / 16000.
    for j, pitch in enumerate((0, 85, 120, 180, 235, 330, 440, 600)):
        phase = 2 * np.pi * pitch * (t + 0.025 * np.sin(6 * t))
        wave = rng.normal(size=samples) * (0.06 if j == 0 else 0.002)
        for h in range(1, 13):
            wave += 0.12 * np.sin(h * phase) / h
        if j % 2:
            wave *= np.clip(3 * np.sin(8 * t), 0, 1)
        yield wave.astype(np.float32)[None]


def matrices(model, proj):
    def consumer(node):
        target, = node.output(0).get_target_inputs()
        return target.get_node()

    for port in model.get_parameters():
        key = port.output(0).any_name
        if key in proj:
            cast = consumer(port)
            mat = consumer(consumer(cast))
            if cast.get_type_name() != "Convert" or mat.get_type_name() != "MatMul":
                raise ValueError("Unexpected projection layout")
            yield key, port, cast, mat


def calibrate(core, model, proj, ov, cfg):
    ops = ov.opset13
    layers = {k: mat for k, _, _, mat in matrices(model, proj) if "feed_forward" in k}
    if len(layers) != 24:
        raise ValueError("Unexpected feed-forward depth")
    peaks = [ops.reduce_max(ops.absolute(node.input_value(0)), np.arange(3, dtype=np.int64), True)
             for node in layers.values()]
    graph = ov.Model([ops.concat(peaks, 2)], model.get_parameters())
    request = core.compile_model(graph, "CPU", cfg).create_infer_request()
    for k, a in proj.items():
        request.set_tensor(k, ov.Tensor(a, shared_memory=True))
    data = [request.infer({"audio": v}, share_inputs=True)[0].reshape(-1).copy()
            for v in probes(model.input("audio").shape[1])]
    limits = np.max(data, axis=0)
    if not np.all(np.isfinite(limits) & (limits > 0.2) & (limits < 1000)):
        raise ValueError("Invalid ContentVec calibration")
    return dict(zip(layers, limits.tolist(), strict=True))


def quantize(model, proj, limits, ov, protect=(9, 10, 11)):
    ops = ov.opset13
    bindings = []
    for k, port, cast, mat in list(matrices(model, proj)):
        # Bind the sensitive layers as FP16 inputs. Constants would be
        # expanded and packed again by the CPU plugin for each shape.
        if any(f".layers.{i}." in k for i in protect):
            bindings.append((k, ov.Tensor(proj[k], shared_memory=True)))
            continue
        w = proj[k].astype(np.float32)
        s = np.maximum(np.max(np.abs(w), axis=1, keepdims=True), np.float32(1e-9))
        if k in limits:
            y = ops.fake_quantize(ops.constant(w), -s, s, -s, s, 255)
            a = np.float32(limits[k])
            # GELU has a short negative tail. Keep an exact zero point.
            z = np.ceil(.18 * 255 / (float(a) + .18))
            b = np.float32(-a * z / (255 - z)) if "output_dense" in k else -a
            x = ops.fake_quantize(mat.input_value(0), b, a, b, a, 255 if b == -a else 256)
            mat.input(0).replace_source_output(x.output(0))
        else:
            scale = s / np.float32(127)
            u = (np.rint(w / scale) + 128).clip(0, 255).astype(np.uint8)
            compressed = ops.subtract(ops.convert(ops.constant(u), "f32"), np.float32(128))
            y = ops.multiply(compressed, ops.constant(scale))
        cast.output(0).replace(y.output(0))
        model.remove_parameter(port)
    model.validate_nodes_and_infer_types()
    return tuple(bindings)


def compile_content(core, path, threads, incremental, *, units=165, refresh=32):
    import openvino as ov

    if (units, refresh) not in ((165, 32), (175, 32), (165, 64)):
        raise ValueError("Unsupported CPU content window")
    samples = units * 320 + 160
    cfg = dict(INFERENCE_NUM_THREADS=threads, NUM_STREAMS=1, ENABLE_CPU_PINNING=False,
               PERFORMANCE_HINT="LATENCY", INFERENCE_PRECISION_HINT="f32")
    proj = {}
    # read verifies the archive digest even on a calibration cache hit.
    constants, _ = front_graph.read("vec", path, projections=proj)
    if len(proj) != 73:
        raise ValueError("Unexpected projection count")

    def build(shared):
        graph = front_graph._content(dict(constants), frames=units, refresh=refresh if shared else 0,
                                     split_history=True, projections=proj, shared=shared)
        return core.read_model(model=graph.SerializeToString(), weights=b"")

    key = (front_graph.checkpoint_digest("vec", path), front_graph.PRODUCER, ov.get_version(), units)
    with _lock:
        if key not in _ranges:
            _ranges[key] = calibrate(core, build(False), proj, ov, cfg)
        limits = _ranges[key]
    # Use the very same layout even without history. Specializing a static
    # output changes CPU fusions and therefore the full-refresh features.
    model = build(True)
    protect = (3, 5, 7, 9, 10, 11) if refresh == 64 else (9, 10, 11)
    bindings = quantize(model, proj, limits, ov, protect)
    compiled = core.compile_model(model, "CPU", cfg)
    if list(compiled.get_property("EXECUTION_DEVICES")) != ["CPU"]:
        raise RuntimeError("ContentVec requires CPU execution")
    layers = [op.get_rt_info() for op in compiled.get_runtime_model().get_ordered_ops()]
    count = sum(info["layerType"].value == "FullyConnected" and "i8" in info["primitiveType"].value.lower()
                for info in layers)
    if count != 2 * (12 - len(protect)):
        raise RuntimeError("Missing calibrated CPU projections")
    program = ov_history.Program(compiled, compiled if incremental else None, units,
                                 (refresh,) * 26 if incremental else (), bindings, combined=True)
    # Validate the enabled shapes before publishing a shared handle.
    request = program.create_infer_request()
    feed = {"audio": next(probes(samples))}
    if incremental:
        request.position = 0
    # Use the existing full-shape check to precompute digital silence. The
    # update is still exercised with nonzero audio, as is the lane warmup.
    cache_zero = incremental and units == 165
    seed_feed = {"audio": np.zeros((1, samples), np.float32)} if cache_zero else feed
    seed, = request.infer(seed_feed)
    if seed.shape != (1, units, 768) or not np.isfinite(seed).all():
        raise ValueError("Invalid ContentVec seed")
    if incremental:
        update = request._update(feed)[0]
        if update.shape != seed.shape or not np.isfinite(update).all():
            raise ValueError("Invalid ContentVec update")
    if cache_zero:
        seed.flags.writeable = False
        program = replace(program, zero_seed=seed)
    if incremental and units == 175:
        # Precompute a clean zero history once. No microphone or live stream
        # data is ever retained in the shared program.
        quiet = {"audio": np.zeros((1, samples), np.float32)}
        request.infer(quiet)
        planes = tuple(ring.view()[0].copy() for ring in request.rings)
        for plane in planes:
            if not np.isfinite(plane).all():
                raise ValueError("Invalid silence history")
            plane.flags.writeable = False
        request.extend = 32
        request._update(feed)
        program = replace(program, silence=planes)
    return program, dict(runtime="openvino", version=ov.get_version(), device="CPU", inputs={"audio": [1, samples]},
                         options=cfg, rewrites=count, stateless=True, contentInt8=count,
                         sharedProjectionBytes=sum(t.byte_size for _, t in bindings),
                         historyRing=incremental, sharedContentGraph=incremental,
                         **(dict(sharedZeroSeedBytes=program.zero_seed.nbytes) if program.zero_seed is not None else {}),
                         **(dict(onsetFrames=64, sharedSilenceBytes=sum(a.nbytes for a in program.silence))
                            if program.silence else {}),
                         **(dict(refreshFrames=refresh, historyBytes=2 * 26 * (units - refresh) * 768 * 2) if incremental else {}))
