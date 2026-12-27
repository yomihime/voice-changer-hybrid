"""No CUDA required. Exercise child boundaries, cancellation and pool lifetime."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from hybrid import rtx_compile as compiler, rtx_native as native
from hybrid.tests.test_rtx_native import Device, Stage


class Compiler(TestCase):
    def test_driver_pacing_follows_active_stream_and_cleanup_always_finishes(self):
        event, gap = Event(), Mock()
        with compiler.live(None, cancel=event, between=gap):
            self.assertTrue(compiler.before_load())
            self.assertTrue(compiler.live_active())
            event.set()
            with self.assertRaises(compiler.Unavailable):
                compiler.before_load()
            self.assertTrue(compiler.pace_cleanup())
        self.assertFalse(compiler.live_active())
        self.assertFalse(compiler.before_load())
        self.assertFalse(compiler.pace_cleanup())
        self.assertEqual(gap.call_count, 3)

    def test_live_scope_is_nested_and_cancellable(self):
        event, report = Event(), Mock()
        with compiler.live(report, cancel=event):
            with compiler.live(None):
                self.assertIsNone(compiler.Batch(1, None, False).report)
            task = compiler.Batch(1, None, False)
        self.assertIs(task.report, report)
        self.assertIs(task.cancel, event)
        self.assertFalse(compiler.Batch(1, None, False).live)

    def test_affinity_ram_and_vram_cap_parallel_startup(self):
        def affinity(proc, mask, system):
            mask._obj.value = 255
            return True

        def memory(status):
            status._obj[2] = 13 << 30
            return True

        api = SimpleNamespace(GetProcessAffinityMask=affinity, GlobalMemoryStatusEx=memory)
        device = Mock()
        with patch.object(compiler.ct, "WinDLL", return_value=api, create=True):
            device.memory.return_value = 10 << 30, 24 << 30
            self.assertEqual(compiler._resources(device), 2)
            device.memory.return_value = 3 << 30, 24 << 30
            self.assertEqual(compiler._resources(device), 0)

    def test_child_uses_isolated_interpreter_and_kills_on_cancel(self):
        cancel = Event()

        def busy(input, timeout):
            cancel.set()
            raise subprocess.TimeoutExpired("compiler", timeout)

        args = ("vec", Path("voice with spaces.pt"), 480000, None, None, "layer")
        with patch.object(subprocess, "Popen") as launch, \
                patch.object(subprocess, "CREATE_NO_WINDOW", 1, create=True), \
                patch.object(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 2, create=True):
            child = launch.return_value.__enter__.return_value
            child.communicate.side_effect = busy
            child.poll.return_value = None
            with self.assertRaisesRegex(compiler.Unavailable, "cancelled"):
                compiler._run(2, True, args, cancel)
        child.kill.assert_called_once()
        self.assertEqual(launch.call_args.args[0][1], "-IBu")
        self.assertEqual(launch.call_args.kwargs["creationflags"], 3)
        self.assertEqual(launch.call_args.kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(launch.call_args.kwargs["env"]["VC_HYBRID_RTX_RAM"], "0")
        self.assertEqual(json.loads(child.communicate.call_args.kwargs["input"]),
                         [2, True, "vec", str(args[1]), 480000, None, None, "layer"])

    def test_seed_and_update_both_execute_and_finish_in_order(self):
        events = []

        def graph(label):
            stage = Mock()
            stage.engine.device_memory_size_v2 = 32
            stage.inputs = {"audio": (np.ones(2, np.float32), None)}
            stage.submit.side_effect = lambda feed: lambda: events.append((label, feed["audio"].sum()))
            return stage

        stage = graph("update")
        stage.seed = graph("seed")
        compiler._warm(stage)
        self.assertEqual(events, [("seed", 0), ("update", 0)])
        for part in stage.seed, stage:
            part.context.set_device_memory.assert_called_once()


class SharedPool(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"VC_HYBRID_RTX_CACHE": "test-cache",
                                                  "VC_HYBRID_RTX_DISK": "1",
                                                  "VC_HYBRID_RTX_PARALLEL": "1"}))
        self.enterContext(patch.object(native, "_Device", Device))
        self.pool = native._Pool(1)
        self.device = self.pool.device
        self.device.capture = True
        self.budget = self.enterContext(patch.object(compiler, "_budget", return_value=3))
        self.run = self.enterContext(patch.object(compiler, "_run"))
        self.ready = set()
        self.local = []

        def make(device, name, path, *args, require_hit=False):
            if require_hit and path not in self.ready:
                raise compiler.Miss("cold")
            if not require_hit and path not in self.ready:
                self.local.append(name)
            return Stage(device, name, path, *args)

        self.enterContext(patch.object(native, "_Stage", side_effect=make))

    def route(self, decoder="a.onnx"):
        paths = dict(vec=Path("v.pt"), f0=Path("p.pt"), rvc=Path(decoder))
        return SimpleNamespace(paths=paths, frames=1, pitch_frames=2, decoder_frames=3,
                               _waveform=60, _rtx_level=lambda *args: None)

    def prepare(self):
        route = self.route()
        self.ready.update(route.paths.values())
        stages = self.pool.acquire(route)
        self.run.assert_not_called()
        return stages

    def test_disk_disabled_allows_hot_stage_but_no_cold_compile(self):
        current = self.prepare()
        with patch.dict(os.environ, VC_HYBRID_RTX_DISK="0"), compiler.live(None):
            peer = self.pool.acquire(self.route())
            self.pool.release(peer)
            with self.assertRaisesRegex(compiler.Unavailable, "disk cache"):
                self.pool.acquire(self.route("b.onnx"))
        self.assertEqual(self.local, [])
        self.run.assert_not_called()
        self.assertTrue(all(s.users == 1 for s in current.values()))
        self.pool.release(current)

    def test_live_retry_requires_a_verified_hit(self):
        current = self.prepare()
        with compiler.live(None), self.assertRaises(compiler.Miss):
            self.pool.acquire(self.route("missing.onnx"))
        self.run.assert_called_once()
        self.assertEqual(self.local, [])
        self.assertTrue(all(s.users == 1 for s in current.values()))
        self.pool.release(current)

    def test_low_memory_skips_startup_child_and_refuses_live_miss(self):
        self.budget.return_value = 0
        current = self.pool.acquire(self.route())
        self.assertCountEqual(self.local, ["vec", "f0", "rvc"])
        with compiler.live(None), self.assertRaisesRegex(compiler.Unavailable, "resources"):
            self.pool.acquire(self.route("b.onnx"))
        self.run.assert_not_called()
        self.pool.release(current)

    def test_startup_child_failure_falls_back_locally(self):
        self.run.side_effect = OSError("cannot spawn")
        stages = self.pool.acquire(self.route())
        self.assertEqual(self.run.call_count, 3)
        self.assertCountEqual(self.local, ["vec", "f0", "rvc"])
        self.pool.release(stages)

    def test_cancel_while_waiting_for_another_builder(self):
        current = self.prepare()
        cancel = Event()
        cancel.set()
        with self.pool.builders, compiler.live(None, cancel=cancel):
            with self.assertRaisesRegex(compiler.Unavailable, "cancelled"):
                self.pool.acquire(self.route("b.onnx"))
        self.run.assert_not_called()
        self.pool.release(current)

    def test_failure_after_last_lane_closes_releases_pins_and_device(self):
        current = self.prepare()

        def fail(*args):
            self.pool.release(current)
            self.assertFalse(self.device.closed)
            raise RuntimeError("child failed")

        self.run.side_effect = fail
        with compiler.live(None), self.assertRaisesRegex(compiler.Unavailable, "child failed"):
            self.pool.acquire(self.route("b.onnx"))
        self.assertFalse(self.pool.stages)
        self.assertTrue(self.device.closed)

    def test_old_lane_can_pin_and_retire_while_live_compiler_is_busy(self):
        started, finish = Event(), Event()
        current = self.prepare()
        events = []

        def compile_one(ordinal, capture, args, cancel):
            started.set()
            self.assertTrue(finish.wait(5))
            self.ready.add(args[1])

        def switch():
            with compiler.live(lambda *args: events.append(args)):
                return self.pool.acquire(self.route("b.onnx"))

        self.run.side_effect = compile_one
        with ThreadPoolExecutor(2) as workers:
            pending = workers.submit(switch)
            try:
                self.assertTrue(started.wait(2))
                pin = workers.submit(self.pool.acquire, self.route(), cached_only=True).result(2)
                self.assertIs(pin["vec"], current["vec"])
                self.pool.release(pin)
                self.pool.release(current)
                self.assertTrue(current["rvc"].closed)
                self.assertFalse(self.device.closed)
            finally:
                finish.set()
            new = pending.result(2)
        self.assertEqual(events, [("compile", 2, 3), ("warm", 3, 3)])
        self.assertEqual(self.local, [])
        self.pool.release(new)
        self.assertTrue(self.device.closed)
