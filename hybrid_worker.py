"""Standalone Hybrid RVC Worker. The Host supplies a private IPC endpoint token."""

from collections import deque
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from uuid import uuid4

# Resolve every managed variant from this trusted package. The live
# transition and the active engine must share a single Timeline class.
if not __package__ and Path(__file__).resolve().parent.name == "hybrid":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "hybrid"

if __package__:
    from . import front_selection, rocm
    from .policy import NATIVE_RTX_RATES, TORCH_RTX_RATES, parse_mix, rtx_cache_value
    from .stream import BLOCKS, Window, preparation
    from .policy import Policy, RUNTIMES, uses_precision, beatrice_profiles, describe_beatrice
else:
    import front_selection
    import rocm
    from policy import NATIVE_RTX_RATES, TORCH_RTX_RATES, parse_mix, rtx_cache_value
    from stream import BLOCKS, Window, preparation
    from policy import Policy, RUNTIMES, uses_precision, beatrice_profiles, describe_beatrice


# Never accept paths from a slot or a remote client. All graphs use
# 16 kHz "audio" -> 768-channel "unit12" like the default ContentVec.
EMBEDDERS = {
    "hubert_base_l12": "hubert_base.onnx",
    "hubert_base_japanese_l12": "rinna_hubert_base-f.onnx",
    **{f"applio_{lang}_hubert_base_l12": f"applio_{lang}_hubert_base.onnx"
       for lang in ("chinese", "japanese", "korean")},
}


def join_job(name):
    # Assign the actual interpreter, which can differ from the Windows venv launcher.
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenJobObjectW.restype = wintypes.HANDLE
    kernel.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel.OpenJobObjectW(1, False, name)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(job)


ENGINE_ID = "rvc-hybrid"
CAPABILITIES = ["client_device", "pcm_v1"]
STOPPED = {"requested": False, "active": False, "ownsAudio": False, "state": "stopped"}


def _close(engine):
    if engine is not None:
        try:
            engine.close()
        except Exception:
            print("Hybrid engine cleanup failed", file=sys.stderr)


class Runtime:
    """One stream per instance. Only the base instance owns model selection and storage."""

    max_lanes = 5

    def __init__(self, data, pretrain, profile, requested, engine_type, options_type, *,
                 shared_from=None, lane=0, route_base=None, preference="auto", weights=None):
        if __package__:
            from . import catalog, library
        else:
            import catalog
            import library
        self.catalog = catalog
        self.shared = shared_from is not None
        self.parent = shared_from
        self.root_runtime = (shared_from.root_runtime if shared_from else route_base or self)
        self.policy = self.root_runtime.policy if self.root_runtime is not self else Policy(profile)
        self.live = None
        if __package__ and self.policy.enabled:
            from .seamless import Transition
            self.live = Transition()
        self.routes = {}
        self.preference = shared_from.preference if self.shared else preference
        self.effective = shared_from.effective if self.shared else ""
        self.prepare_needed = False
        self.rollback = None
        self.switch_state = ""
        self.warmed = {}
        pth = not self.shared and (self.policy.torch_cuda or bool(library.checkpoint_exporter()))
        self.capabilities = {
            "audioEpoch": True, "hybridContext": True, "hybridMultiBlockFade": True,
            "hybridWindow": self.policy.enabled and not self.shared,
            "hybridPredict": self.policy.enabled and self.root_runtime is self
                             and (self.policy.native_rtx or (self.policy.torch_cuda
                                  and os.environ.get("VC_HYBRID_PITCH_BATCH") != "1"
                                  and os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-rtx-")))
                             and os.environ.get("VC_HYBRID_RTX_VRAM") != "off"
                             and os.environ.get("VC_HYBRID_PREDICT", "1") != "0",
            "hybridLongContext": True, "hybridWideWindows": True, "hybridRvcV2": True, "hybridPthImport": pth,
            "modelFormats": {"RVC": ["onnx", "pth"] if pth else ["onnx"] if library.CAN_IMPORT else []},
            "coverUpload": library.CAN_UPLOAD_ICON and not self.shared,
        }
        self.beatrice_profiles = () if self.shared or not library.CAN_IMPORT else beatrice_profiles(self.policy)
        if self.policy.torch_only:
            self.capabilities["modelFormats"]["RVC"] = ["pth"]
        if self.beatrice_profiles:
            self.capabilities["modelFormats"]["BeatriceV2"] = ["zip", "onnx"]
            self.capabilities["hybridBeatrice"] = True
        self.root = data / "model_dir"
        self.pretrain = pretrain
        # Installation is locked while the worker runs. Only IDs cross the IPC boundary.
        self.weight_options = (front_selection.installed(pretrain) if self.root_runtime is self
                               else self.root_runtime.weight_options)
        self.default_weights = front_selection.preferred(self.weight_options)
        self.weights = (shared_from.weights if self.shared else
                        front_selection.check(self.weight_options, self.default_weights if weights is None else weights))
        self.embedders = {key: Path(pretrain) / name for key, name in EMBEDDERS.items()
                          if (Path(pretrain) / name).is_file() and not (Path(pretrain) / name).is_symlink()}
        self.profile = self.policy.initial if self.root_runtime is self else profile
        if self.policy.torch_only or self.policy.native_rtx:
            self.embedders = {}
        self.rvc_profile = self.profile
        self.auto_quality = (self.root_runtime is self and self.policy.enabled and self.profile == "cuda-all"
                             and "cuda-all-e" in self.policy.profiles
                             and os.environ.get("VC_HYBRID_PREFER_QUALITY") == "1")
        self.precision_supported = False
        self.engine_type = engine_type
        self.options_type = options_type
        self.engine = None
        self._standby = None
        self._timer = None
        self._cache_lock = threading.Lock()
        self.slot = -1
        self.chunk = 75
        self.options = options_type()
        self.error = "no_model"
        self.epoch = uuid4().hex
        self.times = deque(maxlen=100)
        self.count = self.failures = 0
        if self.shared:
            # Model library mutations are fenced until the final lane retires.
            self.unavailable = shared_from.unavailable
            self.occupied, self.slots = shared_from.occupied, shared_from.slots
            self.export_available = shared_from.export_available
            self.chunk, self.slot = shared_from.chunk, requested
            if self.slot == shared_from.slot:
                self.options = replace(self.root_runtime.options)
                if lane and shared_from.parallel == "streams":
                    self.engine = shared_from.engine.fork(separate_cuda=True)
                else:
                    self.engine = shared_from.engine.fork()
            else:
                self.options = replace(self.options, extra=shared_from.options.extra,
                                       overlap=shared_from.options.overlap)
                slot = self.slots[self.slot]
                key = self._key_for(slot)
                if __package__:
                    from .runtime import front_path
                else:
                    from runtime import front_path
                vec = self.weights.split(".")[0]
                if key:
                    path = self.embedders[key]
                elif vec == "full":
                    path = front_path(self.pretrain, "vec")
                else:
                    path = Path(self.pretrain) / front_selection.VARIANTS[vec][1]
                parent_key = getattr(shared_from.engine, "embedder_key", None)
                alternate = {"vec": path} if key != parent_key else {}
                if (getattr(getattr(shared_from.engine, "runtime", None), "rtx_model", None) is not None
                        and not slot.needs_export and slot.metadata.get("f0")
                        and slot.metadata.get("samplingRate") in TORCH_RTX_RATES and key is None):
                    alternate["rtx_model"] = slot.model
                model = slot.checkpoint if self.effective == "torch" else slot.model
                self.engine = shared_from.engine.fork(model, slot.index, **alternate)
            self.engine.embedder_key = self._key_for(self.slots[self.slot])
            self.error = None
        elif route_base:
            self.unavailable = route_base.unavailable
            self.occupied, self.slots = route_base.occupied, route_base.slots
            self.export_available = route_base.export_available
            self.chunk = route_base.chunk
            self.options = replace(route_base.options)
            self.select(route_base.slot if requested is None else requested, chunk=self.chunk)
        else:
            self.refresh_catalog()
        if not self.shared and not route_base and (requested is not None or self.slots):
            try:
                number = int(requested) if requested is not None else catalog.preferred_slot(data, self.slots)
                voice = self.slots[number]
                # Only on automatic startup, before any device has been pinned.
                # An ONNX-only voice cannot use a torch-only CUDA device.
                if (self.auto_quality and not voice.beatrice and not self.policy.ort_cuda
                        and "torch" not in self.runtime_choices(voice) and "cpu" in self.policy.profiles):
                    self.profile = self.rvc_profile = self.policy.cpu_default("cpu")
                    self.auto_quality = False
                self.select(number)
            except Exception as exc:
                self.error = "model_load_failed"
                print(f"Hybrid model selection failed ({type(exc).__name__}). Check model, weights and profile.",
                      file=sys.stderr)
        self.publish()

    @property
    def beatrice(self):
        return getattr(self.engine, "beatrice", False) is True

    def runtime_choices(self, slot):
        direct = slot.checkpoint is not None and not self._key_for(slot)
        graph = not slot.needs_export or self.export_available
        rates = NATIVE_RTX_RATES if self.policy.native_rtx else TORCH_RTX_RATES
        rtx = (graph and (direct or self.policy.native_rtx) and not self._key_for(slot)
               and slot.metadata.get("f0") and slot.metadata.get("samplingRate") in rates)
        choices = {"torch": direct, "rtx": rtx}
        return [r for r in self.policy.runtimes if choices.get(r, graph)]

    def allows_profile(self, name):
        return name in self.beatrice_profiles if self.beatrice else self.policy.permits(self, name)

    @property
    def parallel(self):
        return self.info["pipelineInfo"].get("parallelMode")

    @property
    def private_route(self):
        return bool(self.live and self.shared and
                    (self.profile != self.parent.profile or self.weights != self.parent.weights or
                     self.chunk != self.parent.chunk or
                     self.options.extra != self.parent.options.extra or
                     self.options.overlap != self.parent.options.overlap))

    def fork(self, slot=None, *, lane=0, preference=None):
        number = self.slot if slot is None else slot
        if ((self.shared and not self.private_route) or not self.status.get("shared_capacity") or type(number) is not int
                or (self.parallel == "streams" and number != self.slot)
                or number not in self.slots or self.slots[number].beatrice or self.catalog.read_slot(self.root, number) != self.slots[number]):
            raise ValueError("Shared model unavailable")
        if self.policy.enabled and self.policy.compatible(
                self.slots[number], self.profile, self.preference if preference is None else preference,
                embedder=self._key_for(self.slots[number])) != self.effective:
            raise ValueError("Shared route incompatible with voice")
        if self.slots[number].needs_export and (self.effective != "torch" or
                getattr(getattr(self.engine, "runtime", None), "rtx_model", None) is not None):
            self.slots[number] = self.catalog.materialize(self.root, self.slots[number])
        child = Runtime(self.root.parent, self.pretrain, self.profile, number,
                        self.engine_type, self.options_type, shared_from=self, lane=lane)
        try:
            if self.catalog.read_slot(self.root, number) != self.slots[number]:
                raise ValueError("Slot changed during admission")
        except Exception:
            child.close()
            raise
        return child

    def clear_warmed(self):
        if self.effective == "rtx":
            for engine in self.warmed.values():
                _close(engine)
        self.warmed.clear()

    def clear_routes(self):
        for route in self.routes.values():
            route.close()
        self.routes.clear()

    def create_route(self, profile, *, preference="auto", route_id=None, slot=None, weights=None):
        if self.beatrice or self.root_runtime is not self or not self.policy.enabled or not self.policy.permits(self, profile):
            raise ValueError("Profile not permitted")
        route = Runtime(self.root.parent, self.pretrain, profile, slot, self.engine_type,
                        self.options_type, route_base=self, preference=preference,
                        weights=self.weights if weights is None else weights)
        if not route.status.get("shared_capacity"):
            route.close()
            raise ValueError("Profile is not shareable")
        self.routes[route_id or profile] = route
        self.publish()
        return route

    def refresh_catalog(self):
        self.clear_routes()
        self.clear_warmed()
        self.prepare_needed = True
        if __package__:
            from . import library
        else:
            import library
        self.export_available = bool(library.checkpoint_exporter())
        self.occupied = self.catalog.occupied(self.root)
        self.slots = self.catalog.discover(self.root, self.occupied)
        if not self.beatrice_profiles:
            self.slots = {k: v for k, v in self.slots.items() if not v.beatrice}
        if self.policy.torch_only:
            self.slots = {k: v for k, v in self.slots.items() if v.checkpoint is not None}
        if self.policy.native_rtx:
            self.slots = {k: v for k, v in self.slots.items() if "rtx" in self.runtime_choices(v)}
        self.unavailable = self.catalog.unavailable(self.root, self.occupied, self.slots)

    @property
    def frames(self):
        return self.chunk * 128

    def _take_standby(self, number=None, chunk=None, *, running=False):
        with self._cache_lock:
            saved, self._standby = self._standby, None
            if self._timer:
                self._timer.cancel()
                self._timer = None
        if saved and self.policy.native_rtx:
            if running and self.live:
                self.live.release_native(saved[3])
            else:
                _close(saved[3])
            return None
        # A live dual-RTX candidate rechecks complete per-stage keys. A
        # different block may still use the same encoder or decoder.
        if running and saved and isinstance(saved[3], tuple) and time.monotonic() < saved[2]:
            return saved[3]
        if saved and saved[:2] == (number, chunk) and time.monotonic() < saved[2]:
            return saved[3]
        return None

    def expire_standby(self, now=None):
        # Release a stale decoder outside the audio lock and never let an old
        # timer evict the decoder from a later switch.
        with self._cache_lock:
            saved = self._standby
            if saved and saved[2] <= (time.monotonic() if now is None else now):
                self._standby = None
                self._timer.cancel()
                self._timer = None
                if self.policy.native_rtx:
                    _close(saved[3])

    def _remember(self, graph, *, chunk=None, headroom=None):
        if graph is None:
            return
        def watch():
            # Check only while a GPU standby exists. A stale watcher can never
            # discard a replacement. No polling on the audio thread.
            while self._timer is timer:
                if time.monotonic() >= deadline or not headroom():
                    with self._cache_lock:
                        if self._timer is not timer:
                            return
                        saved, self._standby, self._timer = self._standby, None, None
                    # Drop private pools before returning allocator pages to the driver.
                    if self.policy.native_rtx:
                        if self.live:
                            self.live.release_native(saved[3])
                        else:
                            _close(saved[3])
                        return
                    stages = list(saved[3]) if self.live and isinstance(saved[3], tuple) else []
                    del saved
                    if stages:
                        self.live.release_graphs(stages)
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except (ImportError, RuntimeError, OSError):
                        pass
                    return
                if timer.finished.wait(1):
                    return

        if headroom:
            mode = os.environ.get("VC_HYBRID_RTX_VRAM")
            if mode == "off":
                if self.policy.native_rtx:
                    _close(graph)
                return
            seconds = rtx_cache_value("VRAM_SECONDS", 5, 3600, 30)
            deadline = float("inf") if mode == "keep" else time.monotonic() + seconds
            timer = threading.Timer(1, watch)
        else:
            deadline = time.monotonic() + 30
            timer = threading.Timer(30, self.expire_standby)
        timer.daemon = True
        with self._cache_lock:
            if self._timer:
                self._timer.cancel()
            if self._standby and self.policy.native_rtx:
                _close(self._standby[3])
            self._standby = self.slot, chunk or self.chunk, deadline, graph
            self._timer = timer
        try:
            timer.start()
        except RuntimeError:
            self._take_standby()

    def _key_for(self, slot):
        key = slot.metadata.get("override_embedder")
        return key if key in self.embedders else None

    def _select_beatrice(self, slot, chunk=None, profile=None, options=None):
        if __package__:
            from . import beatrice
        else:
            import beatrice
        if self.shared or not self.beatrice_profiles or self.root_runtime is not self:
            raise ValueError("Beatrice requires a dedicated ONNX session")
        target = profile or (self.profile if self.beatrice else self.beatrice_profiles[0])
        fixed = slot.metadata["beatriceBlockMs"]
        size = chunk or (fixed * 48 // 128 if fixed else 60)
        if (size not in beatrice.CHUNKS or (fixed and size * 128 != fixed * 48)
                or target not in self.beatrice_profiles):
            raise ValueError("Invalid Beatrice execution settings")
        options = options or self.options_type(extra=self.options.extra, overlap=self.options.overlap)
        candidate = beatrice.Engine(slot, target, size, options.speaker)
        try:
            candidate.warmup(size * 128, options)
            if self.catalog.read_slot(self.root, slot.number) != slot:
                raise ValueError("Slot changed during Beatrice preparation")
        except Exception:
            _close(candidate)
            raise
        previous = self.engine
        self.clear_routes()
        self._take_standby()
        self.clear_warmed()
        if not self.beatrice:
            self.rvc_chunk = self.chunk
            # Beatrice has its own profile. A later bare RVC slot request must
            # not inherit an invisible pin from the previous voice family.
            self.preference, self.effective = "auto", ""
        self.engine, self.profile, self.chunk = candidate, target, size
        self.options, self.slot = options, slot.number
        self.precision_supported = self.prepare_needed = False
        self.error = None
        if not chunk or profile:
            self.epoch = uuid4().hex
            self.count = self.failures = 0
            self.times.clear()
        _close(previous)

    def predict(self, number, epoch, value):
        if (not self.capabilities["hybridPredict"] or self.beatrice or self.error
                or number != self.slot or epoch != self.epoch or not self.engine):
            return False
        value, weights = front_selection.unpack(self.weight_options, value, self.weights)
        pref, profile = self.selection("hybridWindow", value)
        _, _, size, extra, fade = value.split(":")
        chunk = int(size)
        options = replace(self.options, extra=int(extra), overlap=int(fade))
        if (pref != "auto" or not self.allows_profile(profile)
                or (profile == self.profile and self.preference == pref and chunk == self.chunk
                    and options.extra == self.options.extra and weights == self.weights)):
            return False
        return self.select(number, chunk=chunk, profile=profile, options=options, preference=pref,
                           preview=True, weights=weights)

    @preparation.track
    def select(self, number, *, chunk=None, profile=None, options=None, change=None, preference=None, preview=False, weights=None):
        self.cancel_live()
        slot = self.slots[number]
        if self.catalog.read_slot(self.root, number) != slot:
            raise ValueError("Slot changed on disk")
        if slot.beatrice:
            return self._select_beatrice(slot, chunk, profile, options)
        weights = self.weights if weights is None else front_selection.check(self.weight_options, weights)
        returning_to_rvc = self.beatrice
        recommended = profile == "recommended"
        if recommended:
            profile = "cuda-all"
        explicit = profile is not None
        if returning_to_rvc:
            profile = profile or self.rvc_profile
            chunk = self.rvc_chunk
        route = parse_mix(profile or self.profile)
        preference = self.preference if preference is None else preference
        key = change[0] if change else self._key_for(slot)
        selected = self.policy.compatible(slot, profile or self.profile, preference, embedder=key)
        direct = selected == "torch" or bool(route and route[0][2] == "ROCm" and rocm.use_hip() and slot.checkpoint)
        if preview and (selected not in ("torch", "rtx") or slot.needs_export or key or not self.capabilities["hybridPredict"]):
            return False
        if slot.needs_export and not direct:
            preparation.step("convert")
            slot = self.slots[number] = self.catalog.materialize(self.root, slot)
        # A shape change recompiles the sessions. Keep the last working engine
        # intact until the replacement has run a complete block.
        if options is None:
            options = self.options if chunk and not returning_to_rvc else self.options_type(extra=self.options.extra,
                                                                   overlap=self.options.overlap)
        previous = self.engine
        reusable = previous is not None and not self.error and not self.beatrice
        # Resolve automatic quality only after checking this model. Explicit profiles remain strict.
        supported = selected == "torch"
        if not supported and not slot.needs_export and (self.policy.mixed_precision or uses_precision(profile or self.profile)):
            # A PyTorch checkpoint says nothing about the oscillator in a
            # different voice or its exported ONNX graph.
            root = self.root_runtime
            if root is not self and number == root.slot and root.effective != "torch":
                supported = root.precision_supported
            elif reusable and number == self.slot and self.effective != "torch":
                supported = self.precision_supported
            else:
                if __package__:
                    from .precision import supports_decoder
                else:
                    from precision import supports_decoder
                supported = supports_decoder(slot.model)
        if recommended or (self.auto_quality and not explicit and (profile or self.profile).startswith("cuda-all")):
            target = "cuda-all-e" if supported else "cuda-all"
            if recommended or target != self.profile or returning_to_rvc:
                profile = target
        if uses_precision(profile or self.profile) and not supported:
            raise ValueError("Unsupported decoder for the selected precision")
        model = slot.checkpoint if direct else slot.model
        if selected == "rtx":
            from . import rtx_native
            from .policy import gpu_ids, rtx_preset
            target = profile or self.profile
            ordinal = gpu_ids(target)[0]
            root = self.root_runtime
            parent = next((source.engine for source in (self, root, *root.routes.values())
                           if source.engine and not source.error and source.engine.can_share
                           and source.engine.runtime.ordinal == ordinal), None)
            if preview and (not parent or not parent.runtime.pool.device.headroom(reserve=True)):
                return False
            # A standby lease pins only matching GPU stages, never a timeline.
            # Drop stale profiles before admission to avoid allocating three graphs.
            with self._cache_lock:
                spare = self._standby
            if spare and (spare[:2] != (number, chunk or self.chunk)
                          or spare[3].report_profile != target or not parent
                          or spare[3].pool is not parent.runtime.pool
                          or not parent.runtime.pool.device.headroom()):
                self._take_standby()
            candidate = rtx_native.create(model, self.pretrain, rtx_preset(target), index=slot.index,
                                          ordinal=ordinal, share_with=parent)
            candidate.runtime.report_profile = target
        else:
            candidate = self.engine_type(model=model, pretrain=self.pretrain,
                                         profile=profile or self.profile, index=slot.index)
        try:
            candidate.embedder_key = key
            front_selection.apply(candidate, self.pretrain, weights)
            if preview and selected != "rtx":
                if __package__:
                    from . import rtx
                else:
                    import rtx
                if (not rtx.eligible(candidate.runtime, preference, slot)
                        or not rtx.has_headroom(candidate.runtime.device_ids["rvc"], reserve=True)):
                    _close(candidate)
                    return False
            if key:
                candidate.runtime.paths["vec"] = self.embedders[key]
            if self.policy.enabled and selected != "rtx":
                root = self.root_runtime
                for source in (root, *root.routes.values()):
                    if source is not self and source.engine and not source.error:
                        candidate.reuse_from(source.engine, None)
            if reusable and selected != "rtx":
                candidate.reuse_from(previous, self._take_standby(number, chunk or self.chunk))
            elif selected != "rtx":
                self._take_standby()
            accelerated = False
            if selected == "torch" and os.environ.get("VC_HYBRID_VARIANT", "").startswith("torch-rtx-"):
                if __package__:
                    from . import rtx
                else:
                    import rtx
                try:
                    if rtx.eligible(candidate.runtime, preference, slot):
                        if slot.needs_export:
                            preparation.step("convert")
                            slot = self.slots[number] = self.catalog.materialize(self.root, slot)
                        candidate.runtime.rtx_model = slot.model
                        candidate.warmup((chunk or self.chunk) * 128, options)
                        accelerated = True
                except Exception as exc:
                    if preview or preference == "rtx":
                        raise
                    # Only preparation can retry. Never replay a live audio packet.
                    print("TensorRT-RTX unavailable, using PyTorch CUDA:", type(exc).__name__, file=sys.stderr)
                    candidate.runtime.close()
                    candidate.runtime.rtx_model = None
                    candidate._frames = None
            if preference == "rtx" and selected != "rtx" and not accelerated:
                raise ValueError("TensorRT-RTX unavailable for this GPU, model or profile")
            if preview and selected != "rtx" and not accelerated:
                _close(candidate)
                return False
            if not accelerated:
                candidate.warmup((chunk or self.chunk) * 128, options)
            candidate.reset()
            if self.catalog.read_slot(self.root, number) != slot:
                raise ValueError("Slot changed during warmup")
            if not candidate.info()["device"] or (self.policy.enabled and candidate.info().get("fallback")):
                raise ValueError("Unknown model device")
            if change:
                # Commit only after the candidate has processed a complete block.
                change[1]()
        except Exception:
            _close(candidate)
            raise
        if selected == "rtx":
            self._take_standby()
            device = candidate.runtime.pool.device
            try:
                if (self is self.root_runtime and os.environ.get("VC_HYBRID_RTX_VRAM") != "off"
                        and device.headroom() and (preview or (reusable and previous.can_share
                        and previous.runtime.pool is candidate.runtime.pool and number == self.slot
                        and (candidate.runtime.report_profile != previous.runtime.report_profile
                             or candidate._frames != previous._frames)))):
                    self._remember((candidate if preview else previous).runtime.fork(),
                                   chunk=chunk if preview else self.chunk, headroom=device.headroom)
            finally:
                if preview:
                    _close(candidate)
            if preview:
                return self._standby is not None
        if preview:
            try:
                graphs = candidate.runtime.standby_graphs()
                self._remember(graphs, chunk=chunk, headroom=candidate.runtime.standby_allowed)
                return bool(graphs)
            finally:
                _close(candidate)
        if (reusable and profile and profile != self.profile and number == self.slot
                and chunk == self.chunk and options.extra == self.options.extra
                and self is self.root_runtime and getattr(getattr(candidate, "runtime", None), "rtx_model", None)):
            # Keep one previous RTX preset briefly, never its audio history.
            self._remember(previous.runtime.standby_graphs(), headroom=previous.runtime.standby_allowed)
        elif (selected != "rtx" and reusable and not self.parallel and not profile and (number != self.slot or chunk)
              and not getattr(getattr(previous, "runtime", None), "rtx_model", None)):
            self._remember(previous.decoder())
        self.clear_routes()
        if profile:
            self.profile = self.rvc_profile = profile
        self.clear_warmed()
        self.prepare_needed = True
        self.engine, self.options, self.slot = candidate, options, number
        self.preference, self.effective = preference, selected
        self.weights = weights
        self.precision_supported = supported
        self.error = None
        if chunk:
            self.chunk = chunk
        if not chunk or returning_to_rvc:
            self.epoch = uuid4().hex
            self.count = self.failures = 0
            self.times.clear()
        _close(previous)
        info = candidate.info()
        if info.get("fallback"):
            print(info["fallback"], file=sys.stderr)
        print(f"Hybrid ready | slot {number} | {info['device']} | {self.frames // 48} ms", file=sys.stderr)

    def _restore(self):
        candidate = self.engine
        self.engine, self.options, self.slot = self.rollback
        self.rollback = None
        self.error = None
        _close(candidate)

    def _switch_shared(self, number):
        """Called under the lane lock and the shared decoder admission lock."""
        if number == self.slot:
            return
        if self.parallel == "streams" or number not in self.slots:
            raise ValueError("Unsupported shared slot")
        if self.rollback:
            # Until a real block succeeds only the original slot is known good.
            self._restore()
            if number == self.slot:
                self.switch_state = "ok"
                self.publish()
                return
        options = self.options_type(pitch=self.options.pitch, rms_mix=self.options.rms_mix,
                                    volume_mode=self.options.volume_mode, rmvpe_threshold=self.options.rmvpe_threshold,
                                    extra=self.options.extra, overlap=self.options.overlap)
        try:
            source = self if self.private_route else self.parent
            child = source.fork(number, preference=self.preference)
            try:
                child.engine.warmup(self.frames, options)
                if self.catalog.read_slot(self.root, number) != self.slots[number]:
                    raise ValueError("Slot changed during warmup")
                self.engine.reset()
            except Exception:
                child.close()
                raise
        except Exception as exc:
            self.switch_state = "failed"
            self.publish()
            raise RuntimeError("Shared model preparation failed") from exc
        self.rollback = self.engine, self.options, self.slot
        self.engine, self.options, self.slot = child.engine, options, number
        child.engine = None
        self.switch_state, self.error = "pending", None
        self.publish()

    def slot_request(self, value):
        parts = str(value).split(":")
        if len(parts) == 1:
            return self.preference, None, int(value)
        if not self.policy.enabled or len(parts) > 3 or parts[0] not in ("auto", *self.policy.runtimes):
            raise ValueError("Invalid slot runtime")
        number = int(parts[-1])
        profile = parts[1] if len(parts) == 3 else None
        if self.slots[number].beatrice or (profile is not None and
                not self.policy.permits_slot(profile)):
            raise ValueError("Invalid slot profile")
        return parts[0], profile, number

    def selection(self, key, value):
        value, _ = front_selection.unpack(self.weight_options, value, self.weights)
        pref, profile = self.preference, self.profile
        if key == "hybridWindow":
            pref, name, chunk, extra, overlap = value.split(":")
            profile = name or profile
            Window(int(chunk) * 128, int(extra), int(overlap))
        elif key == "hybridRuntime":
            pref = value
        elif ":" in value:
            pref, profile = value.split(":", 1)
        else:
            profile = value
        if pref not in ("auto", *self.policy.runtimes):
            raise ValueError("Invalid runtime selection")
        return pref, profile

    def update(self, key, value):
        self.cancel_live()
        if self.beatrice and key == "hybridProfile":
            if value not in self.beatrice_profiles:
                raise ValueError("Invalid Beatrice device")
            if value != self.profile:
                self.select(self.slot, chunk=self.chunk, profile=value, options=self.options)
                self.publish()
            return
        if self.beatrice and key not in ("modelSlotIndex", "tran", "dstId", "serverReadChunkSize"):
            raise ValueError("RVC control unavailable for Beatrice")
        if key in ("hybridRuntime", "hybridProfile", "hybridWindow"):
            value, weights = front_selection.unpack(self.weight_options, value, self.weights)
            pref, profile = self.selection(key, value)
            if (self.shared or not self.policy.enabled or not self.policy.permits(self, profile)
                    or self.engine is None):
                raise ValueError("Profile not permitted")
            chunk, options = self.chunk, self.options
            explicit = key == "hybridProfile"
            if key == "hybridWindow":
                _, name, size, extra, overlap = value.split(":")
                explicit = bool(name)
                chunk = int(size)
                options = replace(options, extra=int(extra), overlap=int(overlap))
            if (profile != self.profile or pref != self.preference or chunk != self.chunk
                    or options != self.options or weights != self.weights):
                self.select(self.slot, chunk=chunk, profile=profile, preference=pref, options=options, weights=weights)
                self.epoch = uuid4().hex
                self.count = self.failures = 0
                self.times.clear()
            if explicit:
                self.auto_quality = False
            self.publish()
            return
        if self.shared and key == "modelSlotIndex":
            self._switch_shared(int(value))
            return
        if self.shared and key == "serverReadChunkSize":
            if int(value) != self.info[key]:
                raise ValueError("Shared streams require the loaded block size")
            return
        if key == "modelSlotIndex":
            pref, profile, number = self.slot_request(value)
            self.select(number, profile=profile, preference=pref)
            if profile is not None:
                self.auto_quality = profile == "recommended"
            self.catalog.remember_slot(self.root.parent, self.slot)
        elif self.engine is None:
            raise ValueError("No active model")
        elif self.beatrice:
            if key == "serverReadChunkSize":
                if int(value) != self.chunk:
                    self.select(self.slot, chunk=int(value), options=self.options)
            elif key == "tran" and -24 <= int(value) <= 24:
                self.options = replace(self.options, pitch=int(value))
            elif key == "dstId" and 0 <= int(value) < len(self.slots[self.slot].metadata["speakers"]):
                if self.options.speaker != int(value):
                    self.select(self.slot, chunk=self.chunk, options=replace(self.options, speaker=int(value)))
            else:
                raise ValueError("Invalid Beatrice control")
        elif key == "indexScope":
            params = self.slots[self.slot].metadata["descriptor"]["parameters"]
            if "index_scope" not in params or value not in ("auto", "full", "recent", "short"):
                raise ValueError("Invalid index scope")
            self.options = replace(self.options, index_scope=value)
        elif key == "volumeMode":
            if value not in ("rms", "sqrt", "off"):
                raise ValueError("Invalid volume mode")
            self.options = replace(self.options, volume_mode=value)
        elif key == "extraConvertSize":
            extra = int(value)
            if extra != self.options.extra:
                if self.shared:
                    raise ValueError("Shared streams require the loaded context")
                self.select(self.slot, chunk=self.chunk, options=replace(self.options, extra=extra))
        elif key == "crossFadeOverlapSize":
            candidate = replace(self.options, overlap=int(value))
            if candidate != self.options:
                self.engine.reset()
                self.options = candidate
        elif key == "serverReadChunkSize":
            chunk = int(value)
            if chunk * 128 not in BLOCKS:
                raise ValueError("Invalid block size")
            if self.chunk != chunk:
                self.select(self.slot, chunk=chunk)
        else:
            slot = self.slots[self.slot]
            limits = {
                "tran": ("pitch", int, -24, 24),
                "dstId": ("speaker", int, 0, len(slot.metadata["speakers"]) - 1),
                "rmsMixRate": ("rms_mix", float, 0, 1),
            }
            if slot.metadata["f0"]:
                limits["rmvpeThreshold"] = ("rmvpe_threshold", float, 0, 1)
            if "index" in slot.metadata["descriptor"]["parameters"]:
                limits["indexRatio"] = ("index_rate", float, 0, 1)
                limits["protect"] = ("protect", float, 0, .5)
            if not slot.metadata["f0"]:
                limits.pop("tran")
                limits.pop("protect", None)
            field, parse, lower, upper = limits[key]
            parsed = parse(value)
            if not lower <= parsed <= upper:
                raise ValueError("Invalid setting")
            candidate = replace(self.options, **{field: parsed})
            if key in ("indexRatio", "dstId"):
                if candidate.index_rate and self.catalog.read_slot(self.root, self.slot) != slot:
                    raise ValueError("Slot changed on disk")
                self.engine.warmup(self.frames, candidate)
            self.options = candidate
        self.publish()

    def cancel_live(self):
        if self.live:
            self.live.cancel()

    def reset(self):
        self.cancel_live()
        if self.engine is None:
            raise ValueError("No active model")
        self.engine.reset()
        self.error = None
        self.publish()

    def process(self, pcm):
        import numpy as np
        started = time.perf_counter()
        self.count += 1
        try:
            output = self.live.process(self, pcm) if self.live else self.engine.process(pcm, self.options)
            if output.dtype != np.int16 or output.shape != pcm.shape:
                raise ValueError("Invalid engine output")
            audio = output.tobytes()
            self.error = None
            if self.rollback:
                previous, self.rollback = self.rollback, None
                self.switch_state = "ok"
                _close(previous[0])
        except Exception:
            self.failures += 1
            self.error = "inference_failed"
            audio = bytes(pcm.nbytes)
            if self.rollback:
                self._restore()
                self.switch_state = "failed"
            else:
                try:
                    self.engine.reset()
                except Exception:
                    self.close()
        self.times.append((time.perf_counter() - started) * 1000)
        self.publish()
        return audio

    def publish(self):
        options = self.options
        info = self.engine.info() if self.engine is not None else {}
        # Keep per-block audio levels and voicing in offline reports only.
        stream = info.pop("stream", {})
        ready_ms = stream.get("ms")
        if ready_ms and self.times and self.error is None:
            info["stageMs"] = {name: ready_ms[key] for name, key in (
                ("vec", "features"), ("f0", "pitch"), ("rvc", "decode")
            ) if key in ready_ms}
        ready = self.engine is not None and self.error is None
        device = info.get("device")
        durations = sorted(self.times)
        metrics = {
            "inferenceMetricsEpoch": self.epoch, "inferenceWindowSize": len(durations),
            "inferenceCount": self.count, "inferenceFailureCount": self.failures,
            "meanInferenceMs": sum(durations) / len(durations) if durations else None,
            "p50InferenceMs": durations[len(durations) // 2] if durations else None,
            "p95InferenceMs": durations[(len(durations) * 95 - 1) // 100] if durations else None,
        }
        capacity = self.max_lanes if ready and self.engine.can_share else 0
        self.status = {
            "engine_id": ENGINE_ID, "ipc_version": 1, "pid": os.getpid(), "capabilities": CAPABILITIES,
            "model_management": None if self.shared else {"version": 1},
            **({"shared_capacity": capacity} if capacity else {}),
            "model": {"ready": ready, "slot": self.slot, "backend": "hybrid", "device": device, "error": self.error},
            "server_device": STOPPED, "metrics": metrics,
        }
        inference = describe_beatrice(self) if self.beatrice else self.policy.describe(self.root_runtime, capacity)
        if inference and not self.beatrice and self.policy.enabled:
            reported = "rtx" if self.preference == "rtx" and getattr(
                getattr(self.engine, "runtime", None), "rtx_model", None) is not None else self.effective
            if self.live and ready:
                from .seamless import capabilities
                inference.update(capabilities(self))
            if self.weight_options:
                inference.update(weightOptions=self.weight_options, weights=self.weights,
                                 defaultWeights=self.default_weights,
                                 effectiveWeights=front_selection.effective(self.engine, self.weights))
            inference.update(runtime=reported, runtimePreference=self.preference, autoQuality=self.auto_quality)
        self.info = {
            "status": "OK", "clientCapabilities": self.capabilities, "occupiedModelSlots": self.occupied,
            "unavailableModelSlots": self.unavailable,
            "modelSlots": [slot.metadata if slot.beatrice else dict(slot.metadata, embedderOptions=list(self.embedders),
                                                        runtimes=self.runtime_choices(slot))
                           for slot in self.slots.values() if not (self.shared and slot.beatrice)], "modelSlotIndex": self.slot,
            "rvcBackend": "hybrid", "backendError": self.error,
            "pipelineInfo": {**info, **metrics, "backend": "hybrid", "ready": ready, "device": device,
                             "activeEmbedderOverride": getattr(self.engine, "embedder_key", None),
                             "inference": inference,
                             "warmSlots": sorted((self.parent or self).warmed),
                             "sharedSwitch": bool(capacity and info.get("parallelMode") != "streams"),
                             "switchState": self.switch_state},
            "hostRuntimeInfo": {"metricsEpoch": self.epoch},
            "serverDeviceRuntimeInfo": STOPPED, "enableServerAudio": 0, "serverAudioStated": 0,
            "recordIO": 0, "passThrough": False, "inputSampleRate": 48000, "outputSampleRate": 48000,
            "gpu": -1, "gpus": [], "serverReadChunkSize": self.chunk,
            "extraConvertSize": options.extra, "crossFadeOverlapSize": options.overlap, "f0Detector": "rmvpe_onnx",
            "tran": options.pitch, "dstId": options.speaker, "indexRatio": options.index_rate,
            "protect": options.protect, "rmsMixRate": options.rms_mix,
            "volumeMode": options.volume_mode, "rmvpeThreshold": options.rmvpe_threshold,
            "indexScope": options.index_scope,
        }

    def close(self):
        self.cancel_live()
        self.clear_routes()
        self.clear_warmed()
        self._take_standby()
        if self.rollback:
            _close(self.rollback[0])
            self.rollback = None
        _close(self.engine)
        self.engine = None


def configure_cuda_workspace():
    # A separate cuBLAS workspace is retained on each stage stream. Set the
    # default only in the dedicated worker, before CUDA initialization.
    # Keep the full 1 MiB requested by cuBLASLt in the pinned torch build.
    if (os.environ.get("VC_HYBRID_ACCEL") == "graph"
            and "torch" in RUNTIMES.get(os.environ.get("VC_HYBRID_VARIANT"), ())
            and "torch" in os.environ.get("VC_HYBRID_RUNTIMES", "torch,ort,ov").split(",")):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":1024:1")


def apply_cpu_affinity():
    """Limit only this worker, before creating any inference thread pools."""
    raw = os.environ.get("VC_HYBRID_CPU_MASK")
    if not raw or sys.platform != "win32":
        return
    import ctypes as ct
    api = ct.WinDLL("kernel32", use_last_error=True)
    proc = ct.c_void_p(-1)
    current, system = ct.c_size_t(), ct.c_size_t()
    if api.GetActiveProcessorGroupCount() != 1 or not api.GetProcessAffinityMask(
            proc, ct.byref(current), ct.byref(system)):
        raise RuntimeError("CPU topology changed. Select automatic CPU settings.")
    mask = int(raw)
    if mask <= 0 or mask & ~current.value:
        raise ValueError("CPU selection unavailable in this worker")
    if not api.SetProcessAffinityMask(proc, ct.c_size_t(mask)):
        raise ct.WinError(ct.get_last_error())


def main():
    # Only the negotiated IPC producer may write to the original pipe.
    reply = os.fdopen(os.dup(1), "w", encoding="ascii")
    os.dup2(2, 1)
    config = json.loads(sys.stdin.buffer.readline(16384))
    if config["ipc_version"] != 1 or config["engine_id"] != ENGINE_ID or not config["token"]:
        raise SystemExit("Unsupported Host IPC")
    if sys.platform == "win32":
        join_job(config["job"])
        apply_cpu_affinity()
    if config.get("preparation_v1") is True:
        def report(phase, stage="", done=0, total=0):
            try:
                reply.write(json.dumps(dict(preparation=phase, stage=stage, done=done, total=total)) + "\n")
                reply.flush()
            except (OSError, ValueError):
                preparation.send = None
        preparation.send = report
        report("runtime")
    configure_cuda_workspace()

    import uvicorn
    from functools import partial
    if __package__:
        from .engine import Engine, Options
        from .transport import Transport
    else:
        from engine import Engine, Options
        from transport import Transport

    if os.environ.get("VC_CHECK_RVC_IMPORTS") == "1":
        # Probe the managed installation on an empty data directory. Import
        # native extensions without constructing a model or opening a device.
        from importlib import import_module
        required = RUNTIMES[os.environ.get("VC_HYBRID_VARIANT", "cuda")]
        module = "hybrid.rtx_native" if os.environ.get("VC_HYBRID_VARIANT") == "rtx-only" else (
            "hybrid.runtime" if __package__ else "runtime")
        for name in (module, *required, "faiss", "PIL.Image", "voice_changer.RVC.onnx_tools",
                     "voice_changer.RVC.int8_graph"):
            import_module(name)

    fallback = os.environ.get("VC_HYBRID_FALLBACK") == "cpu" and "VC_HYBRID_POLICY" not in os.environ
    factory = partial(Engine, fallback="cpu") if fallback else Engine
    if preparation.send:
        preparation.send("load")
    runtime = Runtime(Path.cwd(), Path(config["pretrain_dir"]), os.environ.get("VC_HYBRID_PROFILE", "cpu"),
                      os.environ.get("VC_HYBRID_SLOT"), factory, Options)
    # On Windows the first FAISS DLL load on a lane thread can block while
    # GPU work is in flight. Load the extension once before accepting sessions.
    # The actual indexes stay lazy and are shared only by related engines.
    if sys.platform == "win32":
        try:
            import faiss  # noqa: F401 - preload its DLL before audio starts
        except (ImportError, OSError):
            print("FAISS unavailable. Index mixing requires FAISS.", file=sys.stderr)
    transport = Transport(runtime, config["token"], defer_profiles=True)
    try:
        server = uvicorn.Server(uvicorn.Config(
            transport, lifespan="off", proxy_headers=False, access_log=False,
            log_level="warning", timeout_graceful_shutdown=2, ws_max_queue=2, ws_per_message_deflate=False,
        ))

        def watch_host():
            os.read(sys.stdin.fileno(), 1)
            server.should_exit = True

        threading.Thread(target=watch_host, daemon=True).start()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            print(json.dumps({"ipc_version": 1, "engine_id": ENGINE_ID, "pid": os.getpid(),
                              "port": listener.getsockname()[1]}), file=reply, flush=True)
            if not preparation.send:
                reply.close()
            server.run(sockets=[listener])
    finally:
        transport.close()
        preparation.send = None
        reply.close()


if __name__ == "__main__":
    main()
