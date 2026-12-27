"""Contiguous standalone plans share the existing cache and trust boundary."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from hybrid import rtx_store as store


class FastPlans(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VC_HYBRID_RTX_DISK="1", VC_HYBRID_RTX_RAM="0",
                                     VC_HYBRID_RTX_FAST="1"))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.db = root / "standalone.sqlite3"
        self.plan, self.jit = root / "plan.rtx", root / "jit.rtx"
        self.data = bytes(range(256)) * 8192

    def test_one_large_blob_is_verified_and_repaired(self):
        store.store(self.plan, self.data)
        self.assertEqual(store.read(self.plan), self.data)
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM parts").fetchone(), (1,))
            with db:
                db.execute("UPDATE chunks SET data=?", (b"R" + self.data[::-1],))
        self.assertIsNone(store.read(self.plan))
        store.store(self.plan, self.data)
        self.assertEqual(store.read(self.plan), self.data)

    def test_fast_and_compressed_entries_are_interoperable(self):
        store.store(self.plan, self.data)
        with patch.dict(os.environ, VC_HYBRID_RTX_FAST="0"):
            self.assertEqual(store.read(self.plan), self.data)
            store.store(self.jit, self.data[::-1])
        self.assertEqual(store.read(self.jit), self.data[::-1])
        self.assertEqual(store.read(self.plan), self.data)

    def test_disabled_and_oversized_never_write(self):
        with patch.dict(os.environ, VC_HYBRID_RTX_DISK="0"):
            store.store(self.plan, self.data)
        with patch.object(store, "_MAX", 4096):
            store.store(self.plan, self.data)
        self.assertFalse(self.db.exists())

    def test_rejected_ram_hit_does_not_mask_a_repaired_plan(self):
        with patch.dict(os.environ, VC_HYBRID_RTX_RAM="1"), patch.dict(store.rtx._ram, clear=True):
            store.store(self.plan, b"old")
            old = store.read(self.plan)
            with patch.dict(os.environ, VC_HYBRID_RTX_RAM="0"):
                store.store(self.plan, b"repaired")
            store.discard(self.plan, old)
            self.assertEqual(store.read(self.plan), b"repaired")
            store.discard(self.plan, old)
            self.assertIn(self.plan, store.rtx._ram)

    def test_replacement_failure_rolls_back_and_lru_limits_entries(self):
        with patch.object(store, "_LIMIT", len(self.data) * 3 // 2):
            store.store(self.plan, self.data)
            with patch.object(store, "_raw", side_effect=sqlite3.OperationalError("full")):
                store.store(self.plan, self.data[::-1])
            self.assertEqual(store.read(self.plan), self.data)
            store.store(self.jit, self.data[::-1])
            self.assertIsNone(store.read(self.plan))
            self.assertEqual(store.read(self.jit), self.data[::-1])

    def test_ignore_wrong_length_and_disallow_extra_parts(self):
        store.store(self.plan, self.data)
        with closing(sqlite3.connect(self.db)) as db:
            with db:
                db.execute("UPDATE plans SET size=size-1")
            self.assertIsNone(store.read(self.plan))
            with db:
                db.execute("UPDATE plans SET size=size+1")
                db.execute("INSERT INTO parts SELECT name,1,chunk FROM parts WHERE seq=0")
            self.assertIsNone(store.read(self.plan))
