"""Hybrid front-end files. No pickle, executable code or caller-provided shapes.

Each v1 file has a fixed 96-byte header and an ordered stream of numeric
records in the reference reader's order. The loader derives every length,
precision, and shape from the architecture. The SHA-256 covers all records.
"""
import hashlib
import math
from pathlib import Path
import struct

import numpy as np

if __package__:
    from . import front_weights as fw
else:
    import front_weights as fw


if __package__:
    from .front_selection import VARIANTS, FILES, HEADER, MAGIC, SIZES
else:
    from front_selection import VARIANTS, FILES, HEADER, MAGIC, SIZES

RECORD = struct.Struct("<HI")
GROUP = 32
MID = (255, *range(269, 449, 12))
QUANT_PITCH = frozenset(j for i in MID for j in (i, i + 6))


def _bits(tag, i):
    if tag == "v384" and 16 <= i < 208 and (i - 16) % 16 in (0, 2, 4, 6, 10, 12):
        return 12
    return 6 if tag == "w256" and i in QUANT_PITCH else 0


def _header(fp, tag):
    base = fw.ARCHIVES[VARIANTS[tag][0]][2]
    raw = fp.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("Truncated Hybrid weight header")
    magic, kind, source, length, expected = HEADER.unpack(raw)
    if (magic != MAGIC or kind != tag.encode().ljust(16, b"\0") or source.hex() != base
            or length + HEADER.size != SIZES[tag] or fp.seek(0, 2) != length + HEADER.size):
        raise ValueError("Incompatible Hybrid weight file")
    fp.seek(HEADER.size)
    return expected


def _variant(name, path):
    tag = FILES.get(path.name)
    if tag is None or VARIANTS[tag][0] != name or path.is_symlink():
        raise ValueError("Unknown Hybrid weight selection")
    return tag


def digest(name, path):
    """Validate even on a compiled plan hit. Different banks cannot alias."""
    tag = _variant(name, path)
    with path.open("rb") as fp:
        expected = _header(fp, tag)
        h = hashlib.sha256()
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
        if h.digest() != expected:
            raise ValueError("Damaged Hybrid weight file")
    return "v1-" + tag + "-" + expected.hex()


def encode(bits, q, scale):
    """Low 8/4 bits first, followed by the remaining 4/2 bit planes."""
    u = q.ravel().astype(np.int16) + (1 << (bits - 1))
    if u.size % GROUP or u.min() < 0 or u.max() >= 1 << bits or scale.size != u.size // GROUP:
        raise ValueError("Invalid quantization group")
    if bits == 12:
        low = u
        high = (u[::2] >> 8) + ((u[1::2] >> 8) << 4)
    elif bits == 6:
        low = (u[::2] & 15) + ((u[1::2] & 15) << 4)
        v = u >> 4
        high = v[::4] + (v[1::4] << 2) + (v[2::4] << 4) + (v[3::4] << 6)
    else:
        raise ValueError("Unknown weight precision")
    return low.astype("u1").tobytes() + high.astype("u1").tobytes() + scale.astype("<f2").tobytes()


def _decode(raw, n, bits):
    if not bits:
        return np.frombuffer(raw, "<f2")
    split = n * bits // 8
    v = np.frombuffer(raw, "u1", split)
    scale = np.frombuffer(raw, "<f2", offset=split)
    if not (scale > 0).all():
        raise ValueError("Invalid weight scale")
    q = np.empty(n, np.int16)
    if bits == 12:
        q[:] = v[:n]
        q[::2] += (v[n:] & 15).astype(np.int16) << 8
        q[1::2] += (v[n:] >> 4).astype(np.int16) << 8
    else:
        q[::2], q[1::2] = v[:n//2] & 15, v[:n//2] >> 4
        for plane in range(4):
            q[plane::4] += ((v[n//2:] >> (2 * plane)) & 3).astype(np.int16) << 4
    q -= 1 << (bits - 1)
    return (q.reshape(-1, GROUP).astype(np.float32) * scale[:, None]).astype("<f2")


# In the 32-frame core only the middle row contributes to the output.
# Keep the original folded 3x3 channel maxima so INT8 rounding stays unchanged.
CORE_BYTES = 32 * 512 * 4


def _read_ranges(fp, h=None):
    raw = fp.read(CORE_BYTES)
    if h is not None:
        h.update(raw)
    values = np.frombuffer(raw, dtype="<f4").reshape(32, 512, 1, 1, 1)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid Hybrid channel ranges")
    return values


def core_ranges(path):
    # Called during compilation, after graph_path has verified the entire payload.
    with path.open("rb") as fp:
        _header(fp, "core32")
        return _read_ranges(fp)


def arrays(name, path, projections=None):
    tag = _variant(name, path)
    with path.open("rb") as fp:
        expected = _header(fp, tag)
        h = hashlib.sha256()
        seen = set()
        if tag == "core32":
            _read_ranges(fp, h)

        def tensor(i, *shape, compact=False):
            bits, n = _bits(tag, i), math.prod(shape)
            size = n * bits // 8 + n // GROUP * 2 if bits else 2 * n
            header = fp.read(RECORD.size)
            if i in seen or header != RECORD.pack(i, size):
                raise ValueError(f"Invalid {tag} tensor {i}")
            seen.add(i)
            raw = fp.read(size)
            if len(raw) != size:
                raise ValueError(f"Truncated {tag} tensor {i}")
            h.update(header)
            h.update(raw)
            a = _decode(raw, n, bits).reshape(shape)
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite {tag} tensor {i}")
            return a.copy() if compact else a.astype(np.float32)

        if name == "vec":
            result = fw._content(tensor, projections, channels=384)
        else:
            result = fw._pitch(tensor, hidden=256 if tag == "w256" else 512, rows=1 if tag == "core32" else 3)
        if len(seen) != VARIANTS[tag][2] or fp.read(1) or h.digest() != expected:
            raise ValueError("Damaged Hybrid weight records")
        if not all(np.isfinite(value).all() for value in result[0].values()):
            raise ValueError("Invalid normalized weights")
        return result


def write(path, tag, tensors, quantized, *, ranges=None):
    """The caller publishes only after an independent readback in a staging directory."""
    family, filename, count = VARIANTS[tag]
    if Path(path).name != filename or len(tensors) != count or set(quantized) != {
            k for k in tensors if _bits(tag, k)}:
        raise ValueError("Incomplete weight conversion")
    with path.open("xb") as fp:
        fp.write(bytes(HEADER.size))
        h = hashlib.sha256()
        if tag == "core32":
            raw = np.asarray(ranges, dtype="<f4").tobytes()
            if len(raw) != CORE_BYTES:
                raise ValueError("Missing Hybrid channel ranges")
            fp.write(raw)
            h.update(raw)
        for k, a in tensors.items():
            payload = quantized.get(k)
            if payload is None:
                payload = a.astype("<f2", copy=False).tobytes()
            record = RECORD.pack(k, len(payload))
            fp.write(record)
            fp.write(payload)
            h.update(record)
            h.update(payload)
        length = fp.tell() - HEADER.size
        fp.seek(0)
        fp.write(HEADER.pack(MAGIC, tag.encode(), bytes.fromhex(fw.ARCHIVES[family][2]), length, h.digest()))
    arrays(family, path)
