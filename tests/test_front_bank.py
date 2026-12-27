"""Small numeric fixtures for optional per-session front ends."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hybrid import front_bank as bank, front_selection as choice, front_weights, runtime


class FrontBankTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(choice.SIZES))

    def write(self, tag, data=b"fixture"):
        family, name, _ = choice.VARIANTS[tag]
        source = bytes.fromhex(front_weights.ARCHIVES[family][2])
        path = self.root / name
        choice.SIZES[tag] = bank.HEADER.size + len(data)
        path.write_bytes(bank.HEADER.pack(bank.MAGIC, tag.encode(), source, len(data), sha256(data).digest()) + data)
        return path

    def test_selection_and_resolved_window_are_private(self):
        self.write("core32")
        vec = self.write("v384")
        self.assertEqual(choice.installed(self.root), {})
        pitch = self.write("w256")
        opts = choice.installed(self.root)
        self.assertEqual(choice.preferred(opts), "v384.w256")
        self.assertEqual(runtime.front_path(self.root, "f0"), pitch)
        self.assertEqual(runtime.front_path(self.root, "vec"), vec)
        with self.assertRaises(ValueError):
            choice.check(opts, "v384.core32")
        for original in ("hubert_base.pt", "rmvpe.pt"):
            (self.root / original).touch()
        opts = choice.installed(self.root)
        self.assertEqual(choice.preferred(opts), "full.full")
        for vec_id in ("full", "v384"):
            for pitch_id in ("full", "w256", "core32"):
                pair = vec_id + "." + pitch_id
                self.assertEqual(choice.unpack(opts, "ov@"+pair, choice.DEFAULT), ("ov", pair))
        for invalid in ("", "full.w256@v384.full", "../rmvpe.pt", "full.v384", "v384.core32\n"):
            with self.assertRaises(ValueError):
                choice.unpack(opts, "ov@"+invalid, choice.DEFAULT)
        route = SimpleNamespace(paths={})
        engine = SimpleNamespace(runtime=SimpleNamespace(route=route))
        choice.apply(engine, self.root, "v384.core32")
        for frames, actual in ((11520, "core32"), (144000, "full"), (11520, "core32")):
            choice.resolve_pitch(route, frames)
            self.assertEqual(choice.effective(engine, "v384.core32"), "v384." + actual)
            self.assertEqual(route.paths["vec"], vec)
        engine.embedder_key = "local"
        self.assertEqual(choice.effective(engine, "v384.core32"), "override.core32")
        self.assertEqual(runtime.front_path(self.root, "f0").name, "rmvpe.pt")

    def test_effective_weight_on_direct_runtime_with_device_tuple(self):
        # Direct runtimes expose .paths and a tuple of devices in .route.
        # The standalone RTX adapter wraps that runtime in .route instead.
        for original in ("hubert_base.pt", "rmvpe.pt"):
            (self.root / original).touch()
        core = self.write("core32")
        for device in ("CPU", "CUDA", "GPU.0"):
            rt = SimpleNamespace(route=(device,) * 3, paths={})
            engine = SimpleNamespace(runtime=rt)
            choice.apply(engine, self.root, "full.core32")
            for frames, used in ((11520, "core32"), (26880, "full"), (11520, "core32")):
                choice.resolve_pitch(rt, frames)
                self.assertEqual(rt.paths["f0"] == core, used == "core32")
                self.assertEqual(choice.effective(engine, "full.core32"), "full." + used)
            engine.embedder_key = "local"
            self.assertEqual(choice.effective(engine, "full.core32"), "override.core32")

    def test_integrity_header_record_length_source_and_checksum(self):
        path = self.write("v384")
        self.assertTrue(bank.digest("vec", path).startswith("v1-v384-"))
        with self.assertRaises(ValueError):
            bank.arrays("vec", path)
        with self.assertRaises(ValueError):
            bank.digest("f0", path)
        good = path.read_bytes()
        for offset in (0, 8, 24, 56, 64, -1):
            damaged = bytearray(good)
            damaged[offset] ^= 1
            path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                bank.digest("vec", path)
        path.write_bytes(good + b"x")
        self.assertFalse(choice.present(path, "v384"))

    def test_bit_planes_and_scales(self):
        for bits in (6, 12):
            half = 1 << (bits - 1)
            q = np.arange(-half, half, dtype=np.int16).reshape(-1, 32)
            scales = np.linspace(.125, .5, len(q), dtype=np.float16)
            raw = bank.encode(bits, q, scales)
            expected = (q.astype(np.float32) * scales[:, None]).astype(np.float16)
            np.testing.assert_array_equal(bank._decode(raw, q.size, bits), expected)
            with self.assertRaises(ValueError):
                bank._decode(raw[:-2]+b"\0\0", q.size, bits)
            with self.assertRaises(ValueError):
                bank.encode(bits, q+1, scales)

    def test_core_keeps_3x3_ranges_for_quantized_backends(self):
        ranges = np.linspace(0, 2, 32*512, dtype="<f4")
        path = self.write("core32", ranges.tobytes())
        np.testing.assert_array_equal(bank.core_ranges(path).flatten(), ranges)
        for value in (-1, np.inf, np.nan):
            ranges[0] = value
            with self.assertRaises(ValueError):
                bank.core_ranges(self.write("core32", ranges.tobytes()))
