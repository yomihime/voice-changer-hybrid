import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from hybrid.engine import Engine, Options, _correct_octaves
from hybrid.scheduling import ReplayQueue, Scheduler, Window


class Adaptation(unittest.TestCase):
    def test_requires_stable_pitch_and_waveform_evidence(self):
        hz = np.full((1, 11), 200, np.float32)
        hz[0, 5] = 400
        x = np.sin(np.arange(1600) * (2 * np.pi / 80)).astype(np.float32)
        corrected, count = _correct_octaves(hz, x)
        self.assertEqual(count, 1)
        self.assertTrue((corrected == 200).all())
        self.assertEqual(hz[0, 5], 400)
        for wave in (x*0, np.sin(np.arange(1600) * (2*np.pi/40))):
            self.assertIs(_correct_octaves(hz, wave)[0], hz)
        for pos, value in ((4, 0), (5, 0), (5, 300), (6, 400), (7, 270)):
            copy = hz.copy()
            copy[0, pos] = value
            self.assertIs(_correct_octaves(copy, x)[0], copy)

    def test_sparse_lists_and_consonants(self):
        class Index:
            metric_type = 1
            def search(self, x, k):
                assert k == 4
                return (np.array([[0,0,99,99],[8,9,10,11],[.5,2,99,99]],np.float32),
                        np.array([[0,1,-1,-1],[0,1,2,3],[2,3,-1,-1]]))

            def reconstruct_batch(self, ids):
                assert (ids >= 0).all()
                return (ids[:, None] + 1).astype(np.float32)

        e = Engine(None, None, index="fake", runtime=SimpleNamespace())
        e._index = Index()
        e.adaptive_index = True
        x = np.ones((3,1),np.float32)
        y = e._neighbors(x)
        self.assertAlmostEqual(y[0,0],1.5)
        self.assertEqual(y[1,0],1)
        self.assertTrue(2 < y[2,0] < 2.1)
        mixed = e._expand(x,y,np.array([0,0,0,200]),Options(index_rate=1,protect=0))
        self.assertTrue((mixed[:3] == 1).all())
        self.assertEqual(mixed[-1],y[-1])

    def test_replay_order_survives_failure(self):
        queue, order = ReplayQueue(), []
        def run(i):
            with queue:
                order.append(i)
                if i == 1:
                    raise ValueError()
        with ThreadPoolExecutor(5) as pool:
            with queue:
                futures = []
                for i in range(5):
                    futures.append(pool.submit(run,i))
                    until = time.monotonic() + 3
                    while len(queue.tickets) < i+2 and time.monotonic() < until:
                        time.sleep(.001)
                    self.assertEqual(len(queue.tickets),i+2)
            self.assertIsInstance(futures[1].exception(timeout=3),ValueError)
        self.assertEqual(order,list(range(5)))

    def test_pressure_is_local_to_the_target_card(self):
        s = Scheduler()
        s.sample = lambda cards: dict(cpu_percent=15, memory_free_mib=8000, vram_free_mib=8000)
        w = Window()
        now = time.perf_counter()
        for duration in (.24,.23,.12,.22):
            w.record(now-duration,now-.1,now,.2)
        status = {"metrics":{"inferenceCount":4,"inferenceFailureCount":0},"model":{"slot":2}}
        lane = SimpleNamespace(retired=False,writer=1,window=w,
                               runtime=SimpleNamespace(status=status,profile="cuda-all-e"))
        result = s.snapshot({"0":lane},"threads",monitor_cuda=(0,))
        self.assertEqual(result["reason"],"shared_overload")
        self.assertEqual(result["lanes"][0]["late_blocks"],3)
        self.assertEqual(result["lanes"][0]["longest_late_run"],2)
        self.assertFalse(s.snapshot({"0":lane},"threads",monitor_cuda=(1,),target="mix-g1a-g1a-g1a")["reason"])
        lane.runtime.profile = "mix-g0a-c-g0a"
        self.assertEqual(s.snapshot({"0":lane},"threads",monitor_cuda=(1,),target="mix-g1a-c-g1a")["reason"],
                         "shared_overload")
