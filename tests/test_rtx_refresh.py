"""Incremental RTX geometry, stream handoff and verified RMVPE padding."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch
from importlib.util import find_spec

import numpy as np

from hybrid import rtx, rtx_native
from hybrid.stream import Window


class Refresh(TestCase):
    def test_defaults_and_explicit_overrides(self):
        pt = Path("hubert_base.pt")
        win = Window(9600, 144000, 4080)
        select = rtx_native.refresh_frames
        with patch.dict(os.environ, clear=True):
            for profile, expected in (("cuda-all", (None, None)), ("cuda-all-e", (None, "layer")),
                                      ("cuda-all-d", (None, 64)), ("cuda-all-f", (None, 64)),
                                      ("cuda-all-g", (None, 32))):
                for extra, value in zip((144000, 480000), expected):
                    self.assertEqual(select(Window(9600, extra), profile, pt), value)
            os.environ["VC_HYBRID_RTX_REFRESH"] = "0"
            self.assertIsNone(select(Window(9600, 480000), "cuda-all-g", pt))
            os.environ["VC_HYBRID_RTX_REFRESH"] = "layer"
            self.assertEqual(select(win, "cuda-all-e", pt), "layer")
            self.assertIsNone(select(win, "cuda-all", pt))
            for width in (32, 64):
                os.environ["VC_HYBRID_RTX_REFRESH"] = str(width)
                for extra in (144000, 480000):
                    for tier in "edfg":
                        self.assertEqual(select(Window(9600, extra, 4080), "cuda-all-" + tier, pt), width)
                self.assertIsNone(select(win, "cuda-all", pt))
                self.assertIsNone(select(win, "cuda-all-e", Path("content_vec_500.onnx")))
                self.assertIsNone(select(Window(7680), "cuda-all-e", pt))
                self.assertIsNone(select(Window(9600, 96000), "cuda-all-e", pt))
            os.environ["VC_HYBRID_RTX_REFRESH"] = "165"
            self.assertIsNone(select(win, "cuda-all-e", pt))

    @patch.dict(os.environ, {"VC_HYBRID_ACCEL": "graph"}, clear=True)
    def test_resolved_preset_controls_refresh_even_with_custom_display_name(self):
        for preset, expected in (("cuda-all", None), ("cuda-all-d", 64)):
            client = rtx_native.Native(Path("a.onnx"), Path("weights"), preset, 1)
            client.route.paths["vec"] = Path("hubert_base.pt")
            client.report_profile = "custom"
            client.plan_window(Window(9600, 480000))
            self.assertEqual(client.route.refresh, expected)

    def test_silence_gap_reset_and_onset(self):
        lane = rtx_native._History()
        state = SimpleNamespace(position=0, window=Window(9600), audio=np.ones(3200, np.float32))

        def tick(value=1.0):
            state.position += 9600
            state.audio.fill(value)
            lane.begin(state)
            return lane.cold

        self.assertEqual([tick() for _ in range(4)], [True, True, True, False])
        self.assertFalse(tick(0))
        self.assertTrue(tick(1 / 32768))
        self.assertTrue(tick())
        for _ in range(4):
            tick()
        self.assertFalse(lane.cold)
        state.position += 9600
        self.assertTrue(tick())
        for _ in range(4):
            tick()
        state.position = 0
        self.assertTrue(tick())

    def test_lane_handoff(self):
        a, b = rtx_native._History(), rtx_native._History()
        device = Mock()
        vec = SimpleNamespace(owner=None, seed=SimpleNamespace(state=10),
                              stream=99, state_bytes=32, device=device)
        a.activate(vec)
        a.activate(vec)
        device.call.assert_not_called()
        b.activate(vec)
        self.assertIsNotNone(a.backup)
        a.cold = False
        a.activate(vec)
        self.assertIs(vec.owner, a)
        self.assertEqual([c.args[0] for c in device.call.call_args_list],
                         ["cuMemAlloc_v2", "cuMemcpyDtoDAsync_v2", "cuStreamSynchronize",
                          "cuMemAlloc_v2", "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync_v2",
                          "cuStreamSynchronize"])

    @patch.dict(os.environ, VC_HYBRID_ACCEL="graph")
    def test_failed_rolling_plan_reverts_to_standard(self):
        pool = Mock()
        pool.acquire.side_effect = [RuntimeError("build"), {"vec": object()}]
        route = SimpleNamespace(refresh=32)
        client = rtx_native.Native(Path("a.onnx"), Path("weights"), "cuda-all-e", 0)
        self.assertIn("vec", client._acquire(pool, route))
        self.assertIsNone(route.refresh)
        self.assertIsNone(client.rolling)
        self.assertEqual(client.refresh_fallback, "build")

    @patch.dict(os.environ, VC_HYBRID_ACCEL="graph")
    def test_low_memory_does_not_build_an_extra_encoder(self):
        pool = Mock()
        pool.device.headroom.return_value = False
        client = rtx_native.Native(Path("a.onnx"), Path("weights"), "cuda-all-e", 0)
        cached = {"vec": object()}
        pool.acquire.return_value = cached
        route = SimpleNamespace(refresh="layer")
        self.assertIs(client._acquire(pool, route), cached)
        pool.acquire.assert_called_once_with(route, cached_only=True)
        self.assertIsNotNone(client.rolling)
        pool.acquire.side_effect = [None, {"vec": object()}]
        client._acquire(pool, route)
        self.assertIsNone(route.refresh)
        self.assertIsNone(client.rolling)
        self.assertIn("memory", client.refresh_fallback)

    def test_warmup_failure_resets_the_timeline(self):
        from hybrid.engine import Engine
        engine = Engine(None, None, runtime=SimpleNamespace(warm_history=lambda: True))
        engine.process = Mock(side_effect=[None, None, None, RuntimeError("invalid plan")])
        engine.reset = Mock()
        with self.assertRaisesRegex(RuntimeError, "invalid plan"):
            engine.warmup(9600)
        self.assertEqual(engine.reset.call_count, 2)

    def test_pitch_shape(self):
        path = Path("rmvpe.pt")
        for hops in (23, 24, 25, 56):
            self.assertEqual(rtx.single_row("f0", path, hops * 480), hops == 24)
        self.assertFalse(rtx.single_row("f0", path.with_suffix(".onnx"), 24 * 480))
        self.assertFalse(rtx.single_row("vec", path, 24 * 480))

    @skipUnless(find_spec("onnx"), "optional ONNX")
    def test_refresh_reuses_matching_planes_and_shifts_by_one_block(self):
        from hybrid import front_graph
        # Check the constructed graph without loading a checkpoint.
        for units in (165, 515):
            for width in (0, 32, 64, "layer"):
                with patch.object(front_graph.Graph, "finish", autospec=True) as finish:
                    front_graph._content({}, frames=units, refresh=width)
                graph, inputs, out, shape, cache = finish.call_args.args
                self.assertEqual((out, shape), ("unit12", [1, units, 768]))
                self.assertEqual(inputs["audio"], [1, units * 320 + 160])
                self.assertEqual(inputs.get("history"), [26, units, 768] if width else None)
                packed = graph.nodes[-1]
                self.assertEqual((packed.output[0], len(packed.input)), ("cache", 26))
                by_output = {node.output[0]: node for node in graph.nodes}
                for key in packed.input:
                    self.assertEqual(by_output[key].op_type, "Cast")
                    self.assertEqual(by_output[key].attribute[0].i, front_graph.T.FLOAT16)
                if not width:
                    self.assertEqual(cache, [26, units, 768])
                    continue
                sizes = [32] + [128] * 17 + [32] * 8 if width == "layer" else [width] * 26
                self.assertEqual(cache, [1, sum(sizes), 768])
                reads = [n for n in graph.nodes if n.input and n.input[0] == "history"]
                self.assertEqual(len(reads), 26)
                for past in reads:
                    i = graph.weights[past.input[1]][0]
                    np.testing.assert_array_equal(graph.weights[past.input[1]], [i, 10])
                    np.testing.assert_array_equal(graph.weights[past.input[2]], [i + 1, units - sizes[i] + 10])

    def test_warmup_primes_both_graphs_without_leaking_the_tone(self):
        from hybrid.engine import Engine, Options
        engine = Engine(None, None, runtime=SimpleNamespace(warm_history=lambda: True))
        engine.process = Mock()
        engine.reset = Mock()
        engine.warmup(9600, Options(index_rate=.5))
        self.assertEqual([c.args[1].index_rate for c in engine.process.call_args_list], [.5, 0, 0, 0, 0])
        self.assertEqual(engine.reset.call_count, 2)
        engine.process.reset_mock()
        engine.runtime.warm_history = lambda: False
        engine.warmup(9600)
        engine.process.assert_called_once()

    @skipUnless(find_spec("onnx"), "optional ONNX")
    def test_middle_row_only(self):
        from hybrid import front_graph
        from hybrid.front_weights import Block
        blocks = [Block("/rmvpe/model/unet/intermediate/Conv", "Conv", ["x", str(i)], ["y"])
                  for i in range(32)]
        row = np.arange(9, dtype=np.float32).reshape(3, 3)
        weights = {str(i): np.broadcast_to(row, (512, 512 if i else 256, 3, 3)) for i in range(32)}
        with self.assertRaises(ValueError):
            front_graph._single_row(weights, blocks[:-1])
        front_graph._single_row(weights, blocks)
        for a in weights.values():
            self.assertEqual(a.shape[-2:], (1, 3))
            np.testing.assert_array_equal(a[0, 0, 0], [3, 4, 5])
