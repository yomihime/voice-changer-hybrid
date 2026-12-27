"""OpenVINO GPU discovery and the RVC sine-source graph adaptation."""

import atexit
import hashlib
import os
from pathlib import Path
import re
import tempfile
from threading import Lock


class CompiledCache:
    """One private binary per stage, never a live graph or an infer request."""

    def __init__(self):
        self.entries = {}
        self.lock = Lock()

    def load(self, key, core, target, config):
        with self.lock:
            entry = self.entries.get(key[0])
            if not entry or entry[0] != key:
                return None
            try:
                entry[1].seek(0)
                blob = entry[1].read()
            except (MemoryError, OSError):
                return None
        try:
            return core.import_model(blob, target, config)
        except (MemoryError, RuntimeError, TypeError, ValueError):
            return None

    def store(self, key, compiled):
        # On Windows TemporaryFile uses delete-on-close, including Worker
        # termination. Never import a binary supplied by another process.
        try:
            blob = compiled.export_model().getbuffer()
            if not 0 < len(blob) <= 512 * 1024 * 1024:
                return
            file = tempfile.TemporaryFile()
            try:
                file.write(blob)
                file.flush()
            except OSError:
                file.close()
                return
        except (AttributeError, MemoryError, OSError, RuntimeError, TypeError, ValueError):
            return
        with self.lock:
            old = self.entries.get(key[0])
            self.entries[key[0]] = (key, file)
            if old:
                old[1].close()

    def close(self):
        with self.lock:
            for _, file in self.entries.values():
                file.close()
            self.entries.clear()


# Some Windows GPU drivers retain handles after every kernel compilation.
# Keep the cache local to the Worker, off the audio path and out of VRAM.
cache = CompiledCache()
atexit.register(cache.close)


def disk_cache():
    """Only use a dedicated, explicitly configured, local per-user directory."""
    folder = os.environ.get("VC_HYBRID_OV_CACHE_DIR")
    if not folder:
        return None
    root = Path(folder)
    if not root.is_absolute() or str(root).startswith(("//", "\\\\")):
        return None
    return root / "hybrid-ov-v1"


def prune(root, budget, keep=None):
    """Limit native cache entries, leaving unrelated files and active writers alone."""
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        return
    entries = []
    for path in root.glob("*/*"):
        if (not re.fullmatch("[a-f0-9]{64}", path.parent.name)
                or not re.fullmatch(r"[0-9]+\.(blob|cl_cache)", path.name)
                or path.parent.is_symlink() or path.is_symlink() or not path.is_file()
                or getattr(path.parent, "is_junction", lambda: False)()):
            continue
        stat = path.stat()
        entries.append((stat.st_mtime_ns, path, stat.st_size))
    total = sum(size for _, _, size in entries)
    for _, path, size in sorted(entries):
        if total <= budget:
            break
        if path.parent == keep:
            continue
        try:
            path.unlink()
            total -= size
        except OSError:
            continue
        try:
            path.parent.rmdir()
        except OSError:
            pass


def compile_cached(core, model, target, config, key, version):
    """Delegate blob format, graph validation and hardware checks to OpenVINO."""
    root = disk_cache()
    if root is None:
        return core.compile_model(model, target, config), None
    try:
        budget = max(0, int(os.environ.get("VC_HYBRID_OV_CACHE_MB", "1024"))) * 1024**2
        if budget:
            identity = (version, target, key, sorted(config.items()))
            folder = root / hashlib.sha256(repr(identity).encode()).hexdigest()
            if any(p.is_symlink() or getattr(p, "is_junction", lambda: False)() for p in (root, folder)):
                raise ValueError("Cache directory is redirected")
            folder.mkdir(parents=True, exist_ok=True)
            compiled = core.compile_model(model, target, dict(config, CACHE_DIR=str(folder)))
            try:
                hit = bool(compiled.get_property("LOADED_FROM_CACHE"))
            except RuntimeError:
                hit = None
            try:
                prune(root, budget)
            except OSError:
                pass
            return compiled, hit
    except (OSError, ValueError, RuntimeError):
        # A read-only path or unsupported cache must not disable the device.
        pass
    return core.compile_model(model, target, config), None


def single_alias(core):
    return [d for d in core.available_devices if d.split(".")[0] == "GPU"] == ["GPU"]


def cards(core=None):
    # Device numbering is independent from CUDA. Keep the actual OV ordinal
    # (including gaps), and never assume that GPU.0 is the integrated device.
    try:
        if core is None:
            import openvino as ov
            core = ov.Core()
        devices = core.available_devices
    except (ImportError, OSError, RuntimeError):
        return []
    result = []
    for device in devices:
        ordinal = "GPU.0" if device == "GPU" and single_alias(core) else device
        match = re.fullmatch(r"GPU\.([0-9]|1[0-5])", ordinal)
        if not match:
            continue
        try:
            name = core.get_property(device, "FULL_DEVICE_NAME")
            caps = core.get_property(device, "OPTIMIZATION_CAPABILITIES")
            if "FP32" in caps or "FP16" in caps:
                result.append(dict(id=int(match[1]), name=name, fp32="FP32" in caps, fp16="FP16" in caps))
        except (RuntimeError, OSError, TypeError):
            continue
    return sorted(result, key=lambda card: card["id"])


def tile_phase(model, ov):
    """Bound the length of the sample-rate scan without restarting phase."""
    import numpy as np

    ops = ov.opset13
    scans = [n for n in model.get_ordered_ops() if n.get_type_name() == "CumSum"]
    if len(scans) != 2:
        return 0
    for n in scans:
        if (n.friendly_name.removeprefix("vc_fp32_") != "/dec/m_source/l_sin_gen/CumSum_1"
                or any(n.get_attributes().values())):
            continue
        x, axis = n.input_values()
        if (x.partial_shape.is_dynamic or len(x.shape) != 3 or x.shape[0] != 1 or x.shape[2] != 1
                or x.element_type != ov.Type.f32 or x.shape[1] < 1600 or x.shape[1] % 160
                or axis.get_node().get_type_name() != "Constant" or axis.get_node().get_data().item() != 1):
            continue
        rows = ops.reshape(x, np.array([-1, 160], np.int64), False)
        local = ops.cum_sum(rows, np.int64(1))
        totals = ops.gather(local, np.array([159], np.int64), np.int64(1))
        carry = ops.cum_sum(totals, np.int64(0), exclusive=True)
        result = ops.reshape(ops.add(local, carry), np.array(x.shape, np.int64), False)
        n.output(0).replace(result.output(0))
        model.validate_nodes_and_infer_types()
        return 1
    return 0


def prepare_decoder(model, ov):
    """Preserve the scale tensor and align_corners on the 1-D RVC source."""
    import numpy as np

    ops = ov.opset13
    count = align_attention(model, ov)
    for node in model.get_ordered_ops():
        if (node.get_type_name() != "Interpolate" or node.get_type_info().version_id != "opset11"
                or len(node.input_values()) != 2):
            continue
        attrs = node.get_attributes()
        x, scales = node.input_values()
        if (attrs["mode"] != "linear_onnx" or attrs["shape_calculation_mode"] != "scales"
                or attrs["coordinate_transformation_mode"] != "align_corners"
                or any(attrs["pads_begin"] + attrs["pads_end"]) or attrs["antialias"]
                or x.partial_shape.is_dynamic or scales.partial_shape.is_dynamic
                or len(x.shape) != 3 or list(x.shape[:2]) != [1, 1] or list(scales.shape) != [3]
                or scales.element_type != ov.Type.f32 or node.output(0).partial_shape.is_dynamic
                or list(node.output(0).shape) not in ([1, 1, x.shape[2] * hop] for hop in (320, 400, 480))):
            continue
        attrs.update(pads_begin=[0] * 4, pads_end=[0] * 4)
        axis = np.array([0], np.int64)
        factors = ops.concat([ops.constant(np.ones(1, np.float32)), scales], 0)
        resized = ops.interpolate(ops.unsqueeze(x, axis), factors, **attrs)
        node.output(0).replace(ops.squeeze(resized, axis).output(0))
        count += 1
    if count:
        model.validate_nodes_and_infer_types()
    return count


def align_attention(model, ov):
    """Pad the relative-value reduction to prevent unstable odd-K GPU products."""
    import numpy as np

    ops = ov.opset13
    count = 0
    for node in model.get_ordered_ops():
        if (node.get_type_name() != "MatMul" or not node.friendly_name.endswith("/MatMul_3")
                or "/enc_p/encoder/attn_layers." not in node.friendly_name):
            continue
        x, y = node.input_values()
        if (any(node.get_attributes().values()) or x.partial_shape.is_dynamic or y.partial_shape.is_dynamic
                or x.element_type != ov.Type.f32 or y.element_type != ov.Type.f32 or len(x.shape) != 4
                or len(y.shape) != 4 or not 20 <= x.shape[2] <= 316
                or x.shape[3] != y.shape[2] or x.shape[3] != 2 * x.shape[2] - 1):
            continue
        pad = -x.shape[3] % 16
        if pad:
            left = ops.concat([x, ops.constant(np.zeros((*x.shape[:3], pad), np.float32))], 3)
            right = ops.concat([y, ops.constant(np.zeros((*y.shape[:2], pad, y.shape[3]), np.float32))], 2)
            node.output(0).replace(ops.matmul(left, right, False, False).output(0))
            count += 1
    return count


def expand_pitch_gru(model, ov):
    """Unroll the fixed RMVPE bidirectional GRU on plugins without a GRUSequence kernel."""
    import numpy as np

    nodes = [n for n in model.get_ordered_ops() if n.get_type_name() == "GRUSequence"]
    if len(nodes) != 1:
        return False
    node = nodes[0]
    attrs = node.get_attributes()
    x, initial, lengths, weights, recurrent, biases = node.input_values()
    if (attrs["direction"] != "bidirectional" or not attrs["linear_before_reset"] or attrs["clip"]
            or attrs["activations"] != ["sigmoid", "tanh"] or attrs["hidden_size"] != 256
            or x.partial_shape.is_dynamic or len(x.shape) != 3 or x.shape[0] != 1 or x.shape[2] != 384
            or x.shape[1] not in range(32, 321, 32)
            or x.element_type != ov.Type.f32 or node.output(1).get_target_inputs()):
        return False
    from openvino.passes import ConstantFolding, Manager
    manager = Manager()
    manager.register_pass(ConstantFolding())
    manager.run_passes(model)
    x, initial, lengths, weights, recurrent, biases = node.input_values()
    steps = x.shape[1]
    if lengths.get_node().get_type_name() != "Constant" or lengths.get_node().get_data().tolist() != [steps]:
        return False
    ops = ov.opset13

    def take(value, i, axis=0):
        return ops.gather(value, np.int64(i), np.int64(axis))

    def split(value, n):
        parts = ops.split(value, np.int64(1), n)
        return [parts.output(i) for i in range(n)]

    outputs = []
    for d in range(2):
        # OpenVINO gate order is update, reset, candidate. LBR keeps both candidate biases.
        h = take(initial, d, 1)
        w = take(weights, d)
        r = take(recurrent, d)
        bz, br, bh, bhr = split(ops.unsqueeze(take(biases, d), np.int64(0)), 4)
        projected = ops.matmul(x, w, False, True)
        states = []
        for t in (range(steps) if not d else reversed(range(steps))):
            xz, xr, xh = split(take(projected, t, 1), 3)
            hz, hr, hh = split(ops.matmul(h, r, False, True), 3)
            z = ops.sigmoid(ops.add(ops.add(xz, hz), bz))
            reset = ops.sigmoid(ops.add(ops.add(xr, hr), br))
            candidate = ops.tanh(ops.add(ops.add(xh, bh), ops.multiply(reset, ops.add(hh, bhr))))
            h = ops.add(ops.multiply(ops.subtract(np.float32(1), z), candidate), ops.multiply(z, h))
            states.append(ops.unsqueeze(h, np.int64(1)))
        if d:
            states.reverse()
        outputs.append(ops.unsqueeze(ops.concat(states, 1), np.int64(1)))
    node.output(0).replace(ops.concat(outputs, 1).output(0))
    model.validate_nodes_and_infer_types()
    return True


def integrated(core, device):
    if not device.startswith("GPU."):
        return False
    try:
        return str(core.get_property(device, "DEVICE_TYPE")).split(".")[-1] == "INTEGRATED"
    except (RuntimeError, AttributeError, TypeError, ValueError):
        return False


def low_cpu_options(core, device):
    cfg = dict(PERFORMANCE_HINT="LATENCY", INFERENCE_PRECISION_HINT="f16")
    props = core.get_property(device, "SUPPORTED_PROPERTIES")
    for key in ("GPU_QUEUE_THROTTLE", "GPU_HOST_TASK_PRIORITY"):
        if key in props:
            cfg[key] = "LOW"
    return cfg


def pack_source(model, ov):
    """Evaluate a two-stride excitation kernel as adjacent rows of a matrix."""
    import numpy as np

    ops = ov.opset13
    count = 0
    for node in model.get_ordered_ops():
        if node.get_type_name() != "Convolution" or not node.friendly_name.startswith("/dec/noise_convs."):
            continue
        x, w = node.input_values()
        attr = node.get_attributes()
        if (attr["strides"] not in ([40], [4], [2]) or attr["dilations"] != [1]
                or attr["auto_pad"] != "explicit" or x.element_type != ov.Type.f32
                or w.get_node().get_type_name() != "Constant" or len(w.shape) != 3):
            continue
        step = attr["strides"][0]
        pad = step // 2
        n = node.output(0).shape[2]
        if (attr["pads_begin"] != [pad] or attr["pads_end"] != [pad]
                or tuple(x.shape) != (1, 1, n * step) or tuple(w.shape)[1:] != (1, 2 * step)):
            continue
        y = ops.pad(x, [0, 0, pad], [0, 0, pad], "constant", np.float32(0))
        y = ops.reshape(y, np.array([1, n + 1, step], np.int64), False)
        pair = [ops.slice(y, *[np.array([v], np.int64) for v in (a, n+a, 1, 1)]) for a in (0, 1)]
        weights = ops.constant(w.get_node().data[:, 0, :].copy())
        z = ops.matmul(ops.concat(pair, 2), weights, False, True)
        z = ops.transpose(z, np.array([0, 2, 1], np.int64))
        if z.output(0).shape != node.output(0).shape:
            raise ValueError("Unexpected excitation output shape")
        node.output(0).replace(z.output(0))
        count += 1
    if count:
        model.validate_nodes_and_infer_types()
    return count


def split_sine(model, ov, *, hop=480):
    """Keep both pitch integrators in FP32. Only the final sine crosses devices."""
    nodes = [node for node in model.get_ordered_ops() if node.get_type_name() == "Sin"]
    if len(nodes) != 1 or nodes[0].output(0).element_type != ov.Type.f32:
        raise ValueError("Expected one FP32 RVC sine source")
    output = nodes[0].output(0)
    params = model.get_parameters()
    pitch = [v for v in params if v.output(0).any_name in ("pitchf", "phase")]
    # The lane advances noise on the 48 kHz clock. A native-rate decoder
    # integrates pitch and consumes its phase signal on its own sample grid.
    if len(pitch) != 2 or hop not in (400, 480):
        raise ValueError("Unsupported RVC excitation")
    frames = model.input("pitchf").shape[1]
    if (list(model.input("excitation").shape) != [1, frames * 480, 1]
            or list(output.shape) != [1, frames * hop, 1]):
        raise ValueError("Unsupported RVC excitation")
    branch = ov.Model([output], pitch).clone()
    external = ov.opset13.parameter(list(output.shape), ov.Type.f32, name="sine_fp")
    output.replace(external.output(0))
    external.output(0).get_tensor().set_names({"sine_fp"})
    body = ov.Model(model.outputs, [v for v in params if v.output(0).any_name != "phase"] + [external])
    return branch, body


class PhaseProgram:
    """The compiled graphs are immutable. All tensors belong to one lane."""
    def __init__(self, oscillator, decoder):
        self.oscillator = oscillator
        self.decoder = decoder

    def create_infer_request(self):
        return PhaseRequest(self)


class PhaseRequest:
    def __init__(self, program):
        self.source = program.oscillator.create_infer_request()
        self.decoder = program.decoder.create_infer_request()
        # CPU writes directly into the host tensor supplied to the GPU plugin.
        self.source.set_output_tensor(0, self.decoder.get_tensor("sine_fp"))

    def infer(self, feed, **kwargs):
        self.source.infer({k: feed[k] for k in ("pitchf", "phase")}, share_inputs=True, share_outputs=True)
        return self.decoder.infer({k: v for k, v in feed.items() if k != "phase"}, **kwargs)


def mobile_stage(runtime, core, name, path, frames, device, tail, width, key):
    import openvino as ov
    if __package__:
        from . import front_graph, ov_history
    else:
        import front_graph, ov_history

    cfg = low_cpu_options(core, device)
    target = "GPU" if single_alias(core) else device
    info = dict(device=device, stateless=True, runtime="openvino", options=cfg, version=ov.get_version(),
                integrated=True, rewrites=0)

    def compile_graph(graph, label):
        compiled, _ = compile_cached(core, graph, target, cfg, ("igpu-1", key, label), ov.get_version())
        actual = list(compiled.get_property("EXECUTION_DEVICES"))
        if actual != [device] and not (target == "GPU" and actual == ["GPU"]):
            raise ValueError("Unexpected OpenVINO device")
        return compiled

    if name == "vec":
        units = (frames // 3 + 3680) // 320
        widths = front_graph.history_widths(units, width)

        def build(refresh, resident=False):
            weights, _ = front_graph.read("vec", path)
            obj = front_graph._content(weights, frames=units, refresh=refresh, split_history=True)
            model = core.read_model(model=obj.SerializeToString(), weights=b"")
            if resident:
                model = ov_history.resident_graph(model, units, width, 20 if units == 175 else 10, ov)
                return compile_graph(model, ("resident", width, refresh))
            return compile_graph(model, refresh)

        from dataclasses import replace
        seed = build(0)
        program = ov_history.quiet_start(ov_history.Program(seed, None, units, widths), None)
        try:
            update = build(width, True)
            onset = build(64, True) if width < 64 else None
            remote = replace(program, update=update, onset=onset, context=core.get_default_context(target))
            # Verify bindings before publishing a graph to the shared pool.
            remote.create_infer_request()
            program = remote
        except (ValueError, RuntimeError, AttributeError, TypeError, MemoryError) as exc:
            info["residentFallback"] = type(exc).__name__
            program = replace(program, update=build(width), onset=build(64) if width < 64 else None)
        info.update(historyRing=True, residentHistory=program.context is not None,
                    refreshFrames=width, onsetFrames=64,
                    inputs={"audio": [1, frames // 3 + 3680]})
        return program, info

    if name == "f0":
        graph, inputs, _ = runtime.read_model(core, name, runtime.graph_path(name, path), frames)
        pitch_core = path if path.name == runtime.front_selection.PITCH_PT[2] else None
        count = runtime._quantize_deep_pitch(graph, ov, pitch_core)
        # All three mixed iGPU presets use exactly the same calibrated PT graph.
        # Keep per-preset fallback keys separate, but reuse the native binary.
        key = (*runtime._graph_key(name, device, path, frames, "h"), "igpu", "deep")
        compiled = compile_graph(graph, "deep")
        kernels = [n.get_rt_info() for n in compiled.get_runtime_model().get_ordered_ops()]
        if not any("i8" in d["primitiveType"].value.lower() for d in kernels if "primitiveType" in d):
            raise ValueError("No INT8 GPU kernel")
        info.update(inputs=inputs, deepInt8=count, rewrites=count)
        return compiled, info

    cuts = (20, 25, 25, 25)
    source = runtime._tail_graph(path, frames, tail, crop_stages=True, precise_cuts=cuts)
    graph, inputs, rewrites = runtime.read_model(core, name, source, frames)
    if not runtime._stateless(graph):
        raise ValueError("Stateful decoder")
    rewrites += prepare_decoder(graph, ov)
    tiled = tile_phase(graph, ov)
    if not runtime._polyphase_decoder(graph, ov):
        raise ValueError("Unsupported integrated upsampling")
    if width == "packed":
        info["packedSource"] = pack_source(graph, ov)
        rewrites += info["packedSource"]
    native = b"vc_excitation_grid" in source
    branch, body = split_sine(graph, ov, hop=400 if native else 480)
    osc = core.compile_model(branch, "CPU", dict(INFERENCE_NUM_THREADS=1, NUM_STREAMS=1,
                             INFERENCE_PRECISION_HINT="f32", ENABLE_CPU_PINNING=False))
    program = PhaseProgram(osc, compile_graph(body, width + "-native-v1" if native else width))
    info.update(inputs=inputs, rewrites=rewrites + 5 + int(tiled), waveformFrames=tail,
                phaseDevice="CPU", phaseThreads=1, polyphase=True)
    if b"vc_residual_0_0_start" in source:
        if native:
            info["sampleCuts"] = runtime.SAMPLE_CUTS_40K
        else:
            info["preciseCuts"] = cuts
    if tiled:
        info["phaseTile"] = 160
    return program, info


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description="Remove native OpenVINO cache entries with the Worker stopped.")
    cli.add_argument("--clear-cache", action="store_true", required=True)
    cli.parse_args()
    directory = disk_cache()
    if directory is None:
        cli.error("Set VC_HYBRID_OV_CACHE_DIR to a private absolute directory")
    prune(directory, 0)
