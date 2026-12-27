"""Content-defined chunk storage for local, trusted standalone RTX plans."""
from contextlib import closing, suppress
from hashlib import sha256
import os
import sqlite3
import zlib
from time import time_ns

from . import rtx

_LIMIT = 2048 << 20
_MAX = 768 << 20
_MIN_CHUNK = 65536
_MAX_CHUNK = 1048576
_TIMEOUT = 1


def _parts(data):
    # A content anchor, rather than a fixed offset, resynchronizes after
    # TensorRT changes a header or inserts a new section. Equality is always
    # checked by digest, including the complete blob before deserialization.
    view = memoryview(data)
    start = 0
    while start < len(data):
        stop = start + _MAX_CHUNK
        pos = data.find(b"\x12\x3b", start + _MIN_CHUNK, stop)
        end = pos + 2 if pos >= 0 else stop
        yield view[start:end]
        start = end


def _encode(part):
    # Group equal byte positions to expose repetitive exponents. Only keep
    # compressed data if the saving justifies the cost of decompression.
    data = bytes(part)
    if len(zlib.compress(data[:4096], 1)) < min(len(data), 4096) * .88:
        blob = zlib.compress(b"".join(data[i::4] for i in range(4)), 1)
        if len(blob) < .9 * len(data):
            return b"Z" + blob
    return b"R" + data


def _decode(blob):
    if blob[:1] == b"R":
        return blob[1:]
    if blob[:1] != b"Z":
        raise ValueError("Invalid plan chunk")
    reader = zlib.decompressobj()
    data = reader.decompress(blob[1:], _MAX_CHUNK + 1)
    if not reader.eof or reader.unused_data or len(data) > _MAX_CHUNK:
        raise ValueError("Invalid plan chunk")
    out = bytearray(len(data))
    pos = 0
    for i in range(4):
        length = (len(data) + 3 - i) // 4
        out[i::4] = data[pos:pos+length]
        pos += length
    return out


def _database(path):
    db = sqlite3.connect(path, timeout=_TIMEOUT)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA foreign_keys=ON")
    return closing(db)


def _initialize(db):
    db.executescript("""
        PRAGMA auto_vacuum=INCREMENTAL;
        CREATE TABLE IF NOT EXISTS plans (
            name TEXT PRIMARY KEY, digest BLOB NOT NULL, size INTEGER NOT NULL, used INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY, digest BLOB UNIQUE NOT NULL, data BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS parts (
            name TEXT REFERENCES plans(name) ON DELETE CASCADE, seq INTEGER, chunk INTEGER REFERENCES chunks(id),
            PRIMARY KEY(name,seq)
        ) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS part_chunk ON parts(chunk);
    """)


def _prune(db):
    db.execute("DELETE FROM chunks WHERE NOT EXISTS (SELECT 1 FROM parts WHERE chunk=chunks.id)")
    page_size = db.execute("PRAGMA page_size").fetchone()[0]
    while True:
        pages = db.execute("PRAGMA page_count").fetchone()[0] - db.execute("PRAGMA freelist_count").fetchone()[0]
        if pages * page_size <= _LIMIT:
            return
        if not db.execute("DELETE FROM plans WHERE name=(SELECT name FROM plans ORDER BY used LIMIT 1)").rowcount:
            return
        db.execute("DELETE FROM chunks WHERE NOT EXISTS (SELECT 1 FROM parts WHERE chunk=chunks.id)")


def _payload(db, name, size):
    # Raw plans occupy one row in the same store, with the same transaction,
    # digest and eviction budget. Avoid a second full-size Python copy.
    cursor = db.execute("""SELECT id, length(data), CASE WHEN length(data)<=? THEN data END
                           FROM parts JOIN chunks ON chunk=id WHERE name=? ORDER BY seq""",
                        (_MAX_CHUNK + 1, name))
    output = None
    position = 0
    for chunk, length, encoded in cursor:
        if encoded is None and output is None and length == size + 1:
            with db.blobopen("chunks", "data", chunk, readonly=True) as blob:
                if blob.read(1) == b"R":
                    if cursor.fetchone() is not None:
                        raise ValueError("Unexpected extra plan chunks")
                    return blob.read(size)
        if encoded is None:
            raise ValueError("Invalid stored chunk length")
        part = _decode(encoded)
        if not 0 < len(part) <= min(_MAX_CHUNK, size-position):
            raise ValueError("Invalid chunk length")
        if output is None:
            output = bytearray(size)
        output[position:position + len(part)] = part
        position += len(part)
    if position != size:
        raise ValueError("Wrong plan size")
    return output


def read(key):
    if not key:
        return None
    # Keep the existing in-process RAM budget. There is no per-plan file.
    path = key.parent / "standalone.sqlite3"
    if os.environ.get("VC_HYBRID_RTX_RAM") == "1":
        with rtx._ram_lock:
            blob = rtx._ram.get(key)
            if blob is not None:
                rtx._ram.move_to_end(key)
                return blob
    if os.environ.get("VC_HYBRID_RTX_DISK") == "0" or not path.is_file() or path.is_symlink():
        return None
    try:
        with _database(path) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT size,digest FROM plans WHERE name=?", (key.name,)).fetchone()
            if not row or type(row[0]) is not int or not 0 < row[0] <= _MAX:
                return None
            size, digest = row
            output = _payload(db, key.name, size)
            db.commit()
            if len(output) != size or sha256(output).digest() != digest:
                return None
            # Parallel readers may still hold a snapshot of a much larger
            # plan. A busy LRU write must not turn a verified hit into a miss.
            db.execute("PRAGMA busy_timeout=0")
            with suppress(sqlite3.OperationalError), db:
                db.execute("UPDATE plans SET used=? WHERE name=?", (time_ns(), key.name))
            return rtx._remember(key, output)
    except (sqlite3.Error, OSError, TypeError, ValueError, zlib.error):
        return None


def discard(key, invalid):
    # A plan can pass its digest check but still be rejected by TensorRT.
    # Let the parent's retry see the child's repair without evicting newer hits.
    with rtx._ram_lock:
        if rtx._ram.get(key) is invalid:
            rtx._ram.pop(key, None)


def _raw(db, name, data, digest):
    row = db.execute("SELECT id FROM chunks WHERE digest=?", (digest,)).fetchone()
    if row:
        chunk = row[0]
        db.execute("UPDATE chunks SET data=zeroblob(?) WHERE id=?", (len(data) + 1, chunk))
    else:
        chunk = db.execute("INSERT INTO chunks(digest,data) VALUES(?,zeroblob(?))",
                           (digest, len(data) + 1)).lastrowid
    with db.blobopen("chunks", "data", chunk) as blob:
        blob.write(b"R")
        blob.write(data)
    db.execute("INSERT INTO parts VALUES(?,0,?)", (name, chunk))


def store(key, data):
    if not key or not 0 < len(data) <= _MAX:
        return
    rtx._remember(key, data)
    if os.environ.get("VC_HYBRID_RTX_DISK") == "0":
        return
    path = key.parent / "standalone.sqlite3"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            return
        with _database(path) as db:
            _initialize(db)
            with db:
                db.execute("DELETE FROM plans WHERE name=?", (key.name,))
                digest = sha256(data).digest()
                db.execute("INSERT INTO plans VALUES(?,?,?,?)", (key.name, digest, len(data), time_ns()))
                fast = os.environ.get("VC_HYBRID_RTX_FAST") == "1"
                if fast:
                    _raw(db, key.name, data, digest)
                for seq, part in enumerate(() if fast else _parts(data)):
                    digest = sha256(part).digest()
                    row = db.execute("SELECT id FROM chunks WHERE digest=?", (digest,)).fetchone()
                    if row:
                        chunk = row[0]
                        # Repair partial corruption on a miss, including shared pages.
                        old = db.execute("SELECT data FROM chunks WHERE id=?", (chunk,)).fetchone()[0]
                        try:
                            valid = _decode(old) == part
                        except (ValueError, TypeError, zlib.error):
                            valid = False
                        if not valid:
                            db.execute("UPDATE chunks SET data=? WHERE id=?", (_encode(part), chunk))
                    else:
                        chunk = db.execute("INSERT INTO chunks(digest,data) VALUES(?,?)", (digest, _encode(part))).lastrowid
                    db.execute("INSERT INTO parts VALUES(?,?,?)", (key.name, seq, chunk))
                _prune(db)
            db.execute("PRAGMA incremental_vacuum(1024)")
    except (sqlite3.Error, OSError):
        pass  # Cache pressure must not break a working stream.
