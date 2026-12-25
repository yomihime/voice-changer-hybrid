"""Standalone plan store tests. No GPU or external resources required."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from hybrid import rtx_store as store


class PlanStore(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"VC_HYBRID_RTX_DISK": "1", "VC_HYBRID_RTX_RAM": "0"}))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.a, self.b = root / "a.rtx", root / "b.rtx"
        self.db = root / "standalone.sqlite3"

    def test_round_trip_and_corrupt_shared_chunk(self):
        data = (b"abc" * 30000 + b"\x12\x3b") * 4
        for key in self.a, self.b:
            store.store(key, data)
            self.assertEqual(store.read(key), data)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM chunks").fetchone(), (1,))
            with db:
                db.execute("UPDATE chunks SET data=?", (b"Zbad",))
        self.assertIsNone(store.read(self.a))
        self.assertIsNone(store.read(self.b))
        store.store(self.b, data)
        self.assertEqual(store.read(self.a), data)
        store.store(self.a, b"replacement")
        self.assertEqual(store.read(self.b), data)

    def test_disabled_and_invalid_cache(self):
        with patch.dict(os.environ, {"VC_HYBRID_RTX_DISK": "0"}):
            store.store(self.a, b"absent")
            self.assertFalse(self.db.exists())
        self.db.write_bytes(b"invalid")
        self.assertIsNone(store.read(self.a))
        store.store(self.a, b"still safe")
        self.assertEqual(self.db.read_bytes(), b"invalid")

    def test_busy_timestamp_does_not_discard_verified_plan(self):
        store.store(self.a, b"known")
        with closing(sqlite3.connect(self.db)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            self.assertEqual(store.read(self.a), b"known")

    def test_lru(self):
        data = os.urandom(230000)
        with patch.object(store, "_LIMIT", 350000):
            store.store(self.a, data)
            store.store(self.b, data[::-1])
            self.assertIsNone(store.read(self.a))
            self.assertEqual(store.read(self.b), data[::-1])

    def test_codec_lengths(self):
        for n in (1, 3, 100, 65536, 1048576):
            for x in (bytes(n), os.urandom(n)):
                self.assertEqual(store._decode(store._encode(x)), x)
