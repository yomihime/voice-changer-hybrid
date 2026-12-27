"""State isolation, FIFO admission and portable front-end execution."""
from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np

from hybrid import engine, runtime
from hybrid.scheduling import PitchQueue
from hybrid.stream import Preparation


class PreparationTests(unittest.TestCase):
    def test_nested_failure_finishes_once_and_does_not_leak(self):
        reporter = Preparation()
        events = []
        reporter.send = lambda *args: events.append(args)

        @reporter.track
        def compile_stage():
            reporter.step("compile", "vec")
            raise RuntimeError("aborted")

        @reporter.track
        def prepare(preview=False):
            compile_stage()

        with self.assertRaises(RuntimeError):
            prepare(preview=True)
        reporter.step("warm")
        self.assertEqual(events, [("predict", "", 0, 0), ("compile", "vec", 0, 0), ("idle", "", 0, 0)])


class PitchTests(unittest.TestCase):
    def run_queue(self, fail):
        started, release = threading.Event(), threading.Event()

        def single(feed):
            started.set()
            if not release.wait(5):
                raise TimeoutError()
            return np.full((1, 3), feed['waveform'][0, 0])

        def batch(feed):
            if fail:
                raise ValueError("batch failed")
            values = feed["waveform"][:, :1] + feed["threshold"]
            return values.repeat(3, axis=1)

        queue = PitchQueue(single, batch)

        def feed(i):
            return dict(waveform=np.full((1, 320), i, np.float32),
                        threshold=np.array([i / 10], np.float32))

        with ThreadPoolExecutor(4) as pool:
            first = pool.submit(queue, feed(1))
            self.assertTrue(started.wait(5))
            jobs = [pool.submit(queue, feed(i)) for i in (2, 3, 4)]
            end = time.monotonic() + 5
            while len(queue.pending) < 3 and time.monotonic() < end:
                time.sleep(.001)
            release.set()
            np.testing.assert_array_equal(first.result(), 1)
            for i, job in enumerate(jobs, 2):
                if fail:
                    with self.assertRaisesRegex(ValueError, "batch failed"):
                        job.result(timeout=5)
                else:
                    x = job.result(timeout=5)
                    np.testing.assert_allclose(x, 1.1 * i)
                    self.assertIsNone(x.base)
        np.testing.assert_array_equal(queue(feed(5)), 5)

    def test_thresholds_and_partial_batch(self):
        self.run_queue(False)

    def test_waiters_released_after_error(self):
        self.run_queue(True)


class ParallelTests(unittest.TestCase):
    def test_cpu_route_and_overrides(self):
        rt = runtime.Runtime("voice.pth", ".", "cpu")
        rt._stages.update({k: dict(device="CPU", runtime="onnxruntime") for k in ("vec", "f0")})
        with patch.dict(os.environ, VC_HYBRID_PARALLEL_FRONT=""), patch.object(os, "cpu_count") as count, \
                patch.object(runtime, "_available_cpus", side_effect=count):
            count.return_value = 4
            self.assertFalse(rt.parallel_front)
            count.return_value = 8
            self.assertTrue(rt.parallel_front)
            rt._stages["vec"]["runtime"] = "openvino"
            self.assertFalse(rt.parallel_front)
            os.environ["VC_HYBRID_PARALLEL_FRONT"] = "1"
            self.assertTrue(rt.parallel_front)
            rt.parallel = "serial"
            self.assertFalse(rt.parallel_front)
            rt.parallel = "threads"
            rt._stages["vec"]["device"] = "CUDA"
            os.environ["VC_HYBRID_PARALLEL_FRONT"] = "0"
            self.assertFalse(rt.parallel_front)


class IndexTests(unittest.TestCase):
    def test_live_ivf_budget_is_lane_local_and_restored_on_failure(self):
        class Index:
            nlist, nprobe, ntotal = 256, 1, 10000

        threads = threading.local()

        def set_limit(n):
            threads.limit = n

        faiss = SimpleNamespace(IndexIVFFlat=Index, omp_get_max_threads=lambda: threads.limit,
                                 omp_set_num_threads=set_limit)
        index = Index()
        rtx = SimpleNamespace(rtx_model=Path("live.onnx"), route=("CUDA",) * 3)
        native = SimpleNamespace(route=rtx)
        barrier = threading.Barrier(2)

        def query(rt, rows, expected):
            set_limit(20)
            with self.assertRaisesRegex(RuntimeError, "search"):
                with engine._index_threads(rt, index, rows):
                    barrier.wait(timeout=5)
                    self.assertEqual(threads.limit, expected)
                    raise RuntimeError("search")
            self.assertEqual(threads.limit, 20)

        with patch.dict("sys.modules", faiss=faiss), ThreadPoolExecutor(2) as pool:
            a = pool.submit(query, native, 16, 1)
            b = pool.submit(query, rtx, 260, 2)
            a.result(timeout=10)
            b.result(timeout=10)
            set_limit(1)
            with engine._index_threads(native, index, 500):
                self.assertEqual(threads.limit, 1)
            set_limit(20)
            with engine._index_threads(SimpleNamespace(rtx_model=None), index, 16):
                self.assertEqual(threads.limit, 20)
            index.nlist = 4096
            with engine._index_threads(native, index, 260):
                self.assertEqual(threads.limit, 4)
            self.assertEqual(threads.limit, 20)
            index.nprobe = 3
            with engine._index_threads(rtx, index, 260):
                self.assertEqual(threads.limit, 20)

    def test_shared_only_within_generation_and_engine_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.index"
            path.write_bytes(b"first")

            class Index:
                d, ntotal, is_trained = 768, 2, True
                def make_direct_map(self):
                    self.ready = True

            faiss = Mock(IndexIVFFlat=Index, read_index=Mock(side_effect=lambda path: Index()))
            bank = engine._Indexes()
            with patch.dict("sys.modules", faiss=faiss):
                with ThreadPoolExecutor(5) as pool:
                    items = list(pool.map(bank.load, [path]*5))
                self.assertEqual(faiss.read_index.call_count, 1)
                self.assertTrue(all(item is items[0] and item.ready for item in items))
                self.assertIsNot(engine._Indexes().load(path), items[0])
                path.write_bytes(b"second")
                self.assertIsNot(bank.load(path), items[0])
                ref = weakref.ref(items[0])
                del items
                gc.collect()
                self.assertIsNone(ref())

    def test_hip_bridge_requires_two_checked_graphs(self):
        rt = runtime.Runtime("voice.pth", ".", "mix-r-r-r-qe")
        audio = np.zeros((1, 52960), np.float32)
        vec = Mock(device_features=True)
        rt._sessions.update(vec=vec, rvc=Mock())
        rt._stages.update(vec=dict(inputs={"audio": list(audio.shape)}, runs=0, acceleration="hip-graph"),
                          rvc=dict(inputs={"feats": [1, 316, 768]}))
        self.assertIsNone(rt.gpu_features(audio))
        rt._stages["rvc"]["acceleration"] = "hip-graph"
        with patch.dict(os.environ, VC_HYBRID_TORCH_FEATURES="1"):
            self.assertIs(rt.gpu_features(audio), vec.return_value)
        vec.assert_called_once_with({"audio": audio}, feature_frames=316)
