"""Shared ContentVec graphs with a private, ordered history per stream."""
from dataclasses import dataclass

import numpy as np


class Ring:
    """A linear view into a circular buffer, duplicated across its seam."""

    def __init__(self, length, channels=768):
        if length <= 0 or channels <= 0:
            raise ValueError("History dimensions must be positive")
        self.length = length
        self.head = 0
        self.pages = np.empty((2 * length, channels), np.float16)

    def reset(self, seed):
        if seed.shape != (self.length, self.pages.shape[1]):
            raise ValueError("Invalid history seed")
        self.pages[:self.length] = seed
        self.pages[self.length:] = self.pages[:self.length]
        self.head = 0

    def view(self):
        return self.pages[None, self.head:self.head + self.length]

    def append(self, rows, *, revised=0):
        """Replace the newest revised rows and advance by the remaining rows."""
        n, size = len(rows), self.length
        if rows.shape != (n, self.pages.shape[1]) or n > size or not 0 <= revised <= n:
            raise ValueError("Invalid history update")

        # A contiguous write across the seam casts the new FP32 values once.
        # Mirror only the two touched spans, leaving the older prefix in place.
        start = (self.head - revised) % size
        self.pages[start:start + n] = rows
        first = min(size - start, n)
        mirror = size + start
        self.pages[mirror:mirror + first] = self.pages[start:start + first]
        if first < n:
            self.pages[:n - first] = self.pages[size:size + n - first]
        self.head = (start + n) % size


@dataclass(frozen=True)
class Program:
    seed: object
    update: object
    units: int
    widths: tuple
    bindings: tuple = ()
    combined: bool = False
    silence: tuple = ()
    onset: object = None
    context: object = None
    zero_seed: object = None

    def create_infer_request(self):
        return Request(self)


def _tile_projections(projections):
    """Expose four contiguous views of each 3072-row FFN expansion."""
    for key in list(projections):
        if key.endswith(".feed_forward.intermediate_dense.weight") and projections[key].shape == (3072, 768):
            matrix = projections.pop(key)
            for i, part in enumerate(np.split(matrix, 4)):
                projections[f"{key}.{i}"] = part


def compile_program(core, path, frames, width, threads, *, compact, tiled, tier="g"):
    fallback = None
    if compact:
        try:
            if __package__:
                from . import ov_content
            else:
                import ov_content
            units = (frames // 3 + 23 * 160) // 320
            return ov_content.compile_content(core, path, threads, bool(width), units=units,
                                              refresh=64 if tier == "f" else 32)
        except (ValueError, RuntimeError, TypeError, MemoryError, ImportError, KeyError) as exc:
            if not width:
                raise
            # Drop the failed graph and its traceback before allocating a new one.
            fallback = type(exc).__name__
    if tiled:
        try:
            return compile_pair(core, path, frames, width, threads, tiled=True)
        except (ValueError, RuntimeError, TypeError, MemoryError):
            pass
    program, info = compile_pair(core, path, frames, width, threads)
    if fallback:
        info["contentFallback"] = fallback
    return program, info


def compile_pair(core, path, frames, width, threads, *, tiled=False):
    import openvino as ov
    if __package__:
        from . import front_graph
    else:
        import front_graph

    samples = frames // 3 + 23 * 160
    units = samples // 320
    wide, depth, narrow = front_graph.refresh_layout(units, width)
    widths = front_graph.history_widths(units, width)
    cfg = dict(INFERENCE_NUM_THREADS=threads, NUM_STREAMS=1, ENABLE_CPU_PINNING=False,
               PERFORMANCE_HINT="LATENCY", INFERENCE_PRECISION_HINT="f32")

    # Bind a single bank to both requests and all forks. OpenVINO otherwise
    # retains a separate packed copy of every matrix in each compiled graph.
    projections = {}
    constants, _ = front_graph.read("vec", path, projections=projections)
    if tiled:
        _tile_projections(projections)
    bindings = tuple((k, ov.Tensor(a, shared_memory=True)) for k, a in projections.items())

    def build(mode):
        graph = front_graph._content(dict(constants), frames=units, refresh=mode,
                                     split_history=True, projections=projections)
        model = core.read_model(model=graph.SerializeToString(), weights=b"")
        del graph
        compiled = core.compile_model(model, "CPU", cfg)
        for k, tensor in bindings:
            port = compiled.input(k)
            if tuple(port.shape) != tuple(tensor.shape) or port.element_type != ov.Type.f16:
                raise ValueError("Unexpected CPU projection binding")
        if list(compiled.get_property("EXECUTION_DEVICES")) != ["CPU"]:
            raise RuntimeError("Expected OpenVINO CPU for content history")
        if tuple(compiled.output("unit12").shape) != (1, units, 768):
            raise ValueError("Unexpected L12 shape")
        sizes = front_graph.history_widths(units, mode)
        if len(compiled.outputs) != len(sizes) + 1 or any(
                tuple(port.shape) != (1, length, 768) or port.element_type != ov.Type.f32
                for port, length in zip(compiled.outputs[1:], sizes)):
            raise ValueError("Unexpected history outputs")
        return compiled

    pair = Program(build(0), build(width), units, widths, bindings)
    # The graphs have no hidden state. Each request owns its own rings.
    return pair, dict(runtime="openvino", version=ov.get_version(), device="CPU",
                      inputs={"audio": [1, samples]}, options=cfg, rewrites=0, stateless=True,
                      sharedProjectionBytes=sum(a.nbytes for a in projections.values()),
                      projectionTileRows=768 if tiled else 0,
                      historyRing=True, refreshFrames=narrow, wideFrames=wide, wideLayers=depth,
                      historyBytes=2 * (26 * units - sum(widths)) * 768 * 2)


def resident_graph(model, units, width, hop, ov):
    """Keep a fixed prefix length across narrow updates and wider onset guards."""
    op = ov.opset13
    length = units - width
    outputs = [model.output(0).get_node().input_value(0)]
    if len(model.outputs) != 27 or hop not in (10, 20):
        raise ValueError("Unexpected GPU history layout")

    def cut(x, start, end):
        return op.slice(x, *[np.array([v], np.int64) for v in (start, end, 1, 1)])

    for i in range(26):
        port = model.input(f"history_{i}")
        prefix = port.shape[1]
        suffix = model.output(i + 1).get_node().input_value(0)
        if not hop <= prefix <= length or tuple(suffix.shape) != (1, units - prefix, 768):
            raise ValueError("Unexpected GPU history extent")
        if prefix < length:
            # A wider refresh reads less of the old bank, but writes a full bank.
            param = port.get_node()
            users = list(port.get_target_inputs())
            param.set_partial_shape(ov.PartialShape([1, length, 768]))
            param.validate_and_infer_types()
            port = cut(param, 0, prefix).output(0)
            for user in users:
                user.replace_source_output(port)
        full = op.concat([port, op.convert(suffix, ov.Type.f16)], 1)
        page = cut(full, hop, hop + length).output(0)
        page.get_tensor().set_names({f"next_{i}"})
        outputs.append(page)
    return ov.Model(outputs, model.get_parameters())


class DeviceHistory:
    """Two GPU banks per lane. Publish the write bank only after successful inference."""

    def __init__(self, program):
        import openvino as ov
        self.length = program.units - program.widths[0]
        shape = ov.Shape([1, self.length, 768])
        self.banks = [[program.context.create_tensor(ov.Type.f16, shape, {}) for _ in range(26)]
                      for _ in range(2)]
        self.current = 0
        self.normal = self._bind(program.update)
        self.onset = self._bind(program.onset) if program.onset is not None else None

    def _bind(self, graph):
        pair = [graph.create_infer_request() for _ in range(2)]
        for j, request in enumerate(pair):
            for i, page in enumerate(self.banks[j]):
                request.set_tensor(f"history_{i}", page)
                request.set_tensor(f"next_{i}", self.banks[1-j][i])
        return pair

    def reset(self, planes):
        import openvino as ov
        for target, plane in zip(self.banks[0], planes, strict=True):
            target.copy_from(ov.Tensor(np.asarray(plane, np.float16)[None]))
        self.current = 0

    def run(self, feed, extend):
        request = (self.onset if extend else self.normal)[self.current]
        request.start_async(feed, share_inputs=True)
        request.wait()
        result = request.get_tensor("unit12").data.copy()
        if not np.isfinite(result).all():
            raise ValueError("Invalid GPU history output")
        self.current = 1 - self.current
        return (result,)


def quiet_start(program, onset):
    from dataclasses import replace
    request = Request(program)
    request.position = 0
    request.infer({"audio": np.zeros((1, program.units * 320 + 160), np.float32)})
    planes = tuple(ring.view()[0].copy() for ring in request.rings)
    for plane in planes:
        if not np.isfinite(plane).all():
            raise ValueError("Non-finite quiet history")
        plane.flags.writeable = False
    return replace(program, silence=planes, onset=onset)


class Request:
    def __init__(self, program):
        self.seed = program.seed.create_infer_request()
        self.device = DeviceHistory(program) if program.context is not None else None
        self.update = program.update.create_infer_request() if program.update is not None and not self.device else None
        # Retain the tensor owners even if the original lane is closed.
        self.combined = program.combined
        self.silence = program.silence
        self.zero_seed = program.zero_seed
        self.onset = program.onset.create_infer_request() if program.onset is not None and not self.device else None
        self.ready = False
        self.extend = 0
        if self.combined:
            import openvino as ov
            for i in range(26):
                pad = np.zeros((1, 64 if i == 1 else 0, 768), np.float16)
                self.seed.set_tensor(f"history_{i}", ov.Tensor(pad))
        self.bindings = program.bindings
        for k, tensor in self.bindings:
            self.seed.set_tensor(k, tensor)
            if self.update is not None:
                self.update.set_tensor(k, tensor)
        self.rings = [] if self.device else [Ring(program.units - width) for width in program.widths]
        # Combined CPU graphs have no history planes when incremental mode is off.
        self.guard_extra = max(0, 64 - program.widths[0]) if program.widths else 0
        self.hop = 20 if program.units == 175 else 10
        self.position = None
        self.quiet = self.incremental = False
        self.guard = 0
        self.disabled = False

    def invalidate_history(self):
        """Discard the warmup clock even when real input reaches the same position."""
        self.position = None
        self.incremental = self.ready = False

    def begin(self, state):
        block = state.window.block
        if (self.disabled or block != self.hop * 960 or state.window.extra not in (144000, 480000)
                or (self.hop == 20 and state.window.extra != 144000)):
            self.position = None
            self.incremental = False
            return
        recent = state.audio[-block // 3:]
        reset = state.position == block or self.position != state.position - block
        if reset:
            self.ready = False
            # Silence is only a valid prefix on a clean timeline. In particular
            # a seek with speech or even a quiet breath must use the seed graph.
            if self.silence and not state.audio[:-len(recent)].any():
                try:
                    if self.device:
                        self.device.reset(self.silence)
                    else:
                        for ring, plane in zip(self.rings, self.silence, strict=True):
                            ring.reset(plane)
                    self.ready = True
                except (RuntimeError, ValueError, MemoryError):
                    self.disabled = True
                    self.position = None
                    self.incremental = False
                    return
        if reset or (self.quiet and recent.any()):
            self.guard = 3
        self.extend = self.guard_extra if self.guard and self.ready and self.silence else 0
        self.incremental = self.guard == 0 or (self.ready and bool(self.silence))
        if self.guard:
            self.guard -= 1
        self.quiet = np.max(np.abs(recent[-1280:])) < 1e-4
        self.position = state.position

    def infer(self, feed, **kwargs):
        # Without a timeline callback always take the full path.
        use_delta, self.incremental = self.incremental, False
        # During the first two guarded blocks the full graph does not publish
        # history. Reuse only its exact, all-zero result. Always run the third
        # block to seed the rings, and never approximate even a one-bit onset.
        if (self.zero_seed is not None and self.position is not None and self.guard
                and not use_delta and not feed["audio"].any()):
            return (self.zero_seed.copy(),)
        if use_delta:
            try:
                return self.device.run(feed, self.extend) if self.device else self._update(feed)
            except (RuntimeError, ValueError, MemoryError):
                # Never replay a partially written history after an error.
                self.disabled = True
                self.position = None
        self.seed.infer(feed, share_inputs=True, share_outputs=True)
        if self.position is not None and self.guard == 0:
            if self.device:
                try:
                    self.device.reset(self.seed.get_output_tensor(i).data[0, self.hop:self.hop + self.device.length]
                                      for i in range(1, 27))
                except (RuntimeError, ValueError, MemoryError):
                    self.disabled = True
                    self.position = None
            else:
                for i, ring in enumerate(self.rings, start=1):
                    plane = self.seed.get_output_tensor(i).data[0]
                    ring.reset(plane[self.hop:self.hop + ring.length])
            self.ready = not self.disabled
        return (self.seed.get_tensor("unit12").data.copy(),)

    def _update(self, feed):
        import openvino as ov
        request = self.onset if self.extend and self.onset is not None else self.update
        for i, ring in enumerate(self.rings):
            page = ring.view()[:, :ring.length - self.extend]
            if self.combined and i == 1:
                page = page[:, -64:]
            request.set_tensor(f"history_{i}", ov.Tensor(page, shared_memory=True))
        request.infer(feed, share_inputs=True, share_outputs=True)
        result = request.get_tensor("unit12").data.copy()
        if not np.isfinite(result).all():
            raise ValueError("Invalid incremental output")
        # A wider onset revises the previous suffix. Only the new hop (in
        # 20 ms frames) advances the clock, even when the write wraps around.
        count = self.hop + self.extend
        for i, ring in enumerate(self.rings, start=1):
            rows = request.get_output_tensor(i).data[0, :count]
            if len(rows) != count:
                raise ValueError("Incomplete ContentVec history update")
            ring.append(rows, revised=self.extend)
        return (result,)
