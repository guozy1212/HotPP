"""Export a prepared, frozen short-range model without pickling Python objects.

The v1 file is little endian. A 24-byte prefix (magic, version, engine ABI,
payload length) precedes the model and SHA-256(prefix + payload) follows it.
The return value is SHA-256 of the *entire* file, suitable for a trusted
manifest. The embedded digest detects damage but cannot authenticate a file.

The model stores only declared atomic numbers, the actual folded FP32 forward
matrices, one bias per affine map, the three-way Hermite table and all gate
parameters. Transposes and optional compensated halves are deterministic
derivatives, validated here and rebuilt by offline.cpp. No pointer, platform
struct, executable code, or pickled object is stored.
"""

import hashlib
import math
import os
from pathlib import Path
import struct
import tempfile

import numpy as np
import torch

_PREFIX = struct.Struct("<8sIIQ")
_TAG = (b"MiaoNet/node_j/TensorSilu;Z;angstrom;eV;eV/angstrom;eV/angstrom^3;"
        b"norm=folded;fp32;hermite3-inline;optional=fp16x3-v1\n")
_LIMIT = 256 << 20
_PATHS = (
    ((0, 0, 0), (0, 1, 1), (0, 2, 2)),
    ((0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 1), (1, 1, 0),
     (1, 1, 2), (1, 2, 1), (2, 0, 2), (2, 1, 1), (2, 2, 0), (2, 2, 2)),
    ((0, 0, 0), (1, 1, 0), (2, 2, 0)),
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


class _Writer:
    def __init__(self, weights):
        # Resolve descriptors strictly against the owning tensor registry.
        # Never dereference an arbitrary ctypes address.
        self.tensors = {(t.data_ptr(), tuple(t.shape), t.dtype): t for t in weights.storage}
        self.data = bytearray(_TAG)
        self.packed = 0

    def put(self, fmt, *values):
        self.data.extend(struct.pack("<" + fmt, *values))

    def array(self, ptr, shape, dtype=torch.float32, *, holes=False):
        t = self.tensors.get((ptr, tuple(shape), dtype))
        _check(t is not None and t.is_contiguous(), "Unowned tensor or unexpected shape/dtype")
        a = t.detach().cpu().numpy()
        if not holes:
            _check(np.isfinite(a).all(), "Nonfinite native weights")
        return a

    def floats(self, a):
        _check(len(self.data) + 4*a.size <= _LIMIT, "Archive exceeds 256 MiB payload limit")
        self.data.extend(a.astype("<f4", copy=False).tobytes(order="C"))

    def check_pack(self, desc, matrix):
        n, k = matrix.shape
        high = self.array(desc.hi, (n, k), torch.float16)
        low = self.array(desc.lo, (n, k), torch.float16)
        inv = self.array(desc.inverse, (n,))
        m = np.abs(matrix)
        _check(np.all((m == 0) | ((m >= 2.**-64) & (m <= 2.**64))), "Unsafe packed weight range")
        shift = np.clip(11 - np.frexp(m.max(axis=1))[1], -126, 126)
        scaled = np.ldexp(matrix, shift[:, None])
        h = scaled.astype(np.float16)
        l = ((scaled - h.astype(np.float32))*1024).astype(np.float16)
        _check(np.array_equal(high, h) and np.array_equal(low, l)
               and np.array_equal(inv, np.ldexp(np.ones_like(inv), -shift)),
               "Compensated matrices do not match the v1 packing rule")
        restored = (high.astype(np.float32) + low.astype(np.float32)/1024)*inv[:, None]
        _check(np.all(np.abs(restored-matrix) <= 2.e-6*m), "Unsafe compensated representation")

    def pair(self, pair, k, n, allow=True):
        f, r = pair.forward, pair.reverse
        _check((f.k, f.n, r.k, r.n) == (k, n, n, k) and not r.bias, "Invalid matrix pair")
        w = self.array(f.w, (n, k))
        wt = self.array(r.w, (k, n))
        _check(np.array_equal(w.T, wt), "Reverse matrix is not the forward transpose")
        packed = bool(f.hi)
        _check(all(bool(v) == packed for v in (f.lo, f.inverse, r.hi, r.lo, r.inverse)),
               "Incomplete compensated matrix pair")
        if packed:
            _check(allow and k in (64, 128, 192, 256) and n in (64, 128), "Bad packed dimensions")
            self.check_pack(f, w)
            self.check_pack(r, wt)
            self.packed += 1
        self.put("III", k, n, int(bool(f.bias)) | (int(packed) << 1))
        self.floats(w)
        if f.bias:
            self.floats(self.array(f.bias, (n,)))

    def encode(self, weights):
        p = weights.potential
        c, depth, nz = p.width, p.count, p.elements
        _check(c in (16, 32, 64, 128) and 2 <= depth <= 64 and 1 <= nz <= 119,
               "Unsupported native dimensions")
        _check(len(weights.layers) == depth, "Layer count mismatch")
        emb = self.array(p.embedding, (nz, c), holes=True)
        ground = self.array(p.ground, (nz,))
        active = np.isfinite(emb).all(axis=1)
        numbers = np.flatnonzero(active)
        _check(len(numbers) and numbers[-1] == nz-1 and np.isnan(emb[~active]).all()
               and (ground[~active] == 0).all(), "Invalid sparse embedding/ground table")
        cutoff = max(layer.radial.cutoff for layer in weights.layers)
        _check(all(math.isfinite(x) for x in (p.mean, p.stddev, p.bias, cutoff))
               and p.stddev >= 0., "Invalid model normalization")
        self.put("6I4f", c, depth, nz, len(numbers), int(weights.compensated), weights.packed,
                 p.mean, p.stddev, p.bias, cutoff)
        for z in numbers:
            self.put("If", int(z), ground[z])
            self.floats(emb[z])
        for i, layer in enumerate(weights.layers):
            kind = 0 if i == 0 else 2 if i+1 == depth else 1
            paths = _PATHS[kind]
            self.put("II", kind, len(paths))
            for path in paths:
                self.put("3B", *path)
            r = layer.radial
            _check(r.scale in (128, 256, 512, 1024, 2048) and 0 <= r.power <= 16
                   and 0 <= r.start < r.cutoff <= cutoff and (not r.power or r.start == 0)
                   and r.origin == math.ceil(r.cutoff*r.scale) and r.origin*3*c <= 4_000_000,
                   "Invalid radial parameters")
            self.put("IIIff", r.origin, r.scale, r.power, r.cutoff, r.start)
            if weights.vector_tables:
                table = self.array(r.table, (r.origin+1, 3, c, 4)).transpose(0, 3, 1, 2)
            else:
                table = self.array(r.table, (r.origin+1, 4, 3, c))
            self.floats(table)
            for rank in range(1 if kind == 0 else 3):
                self.pair(layer.channel[rank], c, c)
            for rank in range(1 if kind == 2 else 3):
                self.pair(layer.projection[rank], c*sum(t[2] == rank for t in paths), c)
                if rank:
                    self.floats(self.array(layer.gate_weight[rank], (c,)))
                    self.floats(self.array(layer.gate_bias[rank], (c,)))
        self.pair(p.readout, c, c, allow=False)
        self.floats(self.array(p.last, (1, c)))
        _check(self.packed == weights.packed and (not self.packed or weights.compensated),
               "Inconsistent compensation metadata")
        return self.data


def export_weights(weights, path) -> str:
    """Publish a new file, never overwrite a path, and return its file SHA-256."""
    if getattr(weights, "exact", None) is not None:
        raise ValueError("The v1 model archive supports only inline radial tables")
    payload = _Writer(weights).encode(weights)
    header = _PREFIX.pack(b"HOTPPN1\0", 1, 1, len(payload))
    sha = hashlib.sha256(header)
    sha.update(payload)
    digest = sha.digest()
    sha.update(digest)
    path = Path(path)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(header)
            tmp.write(payload)
            tmp.write(digest)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Same-directory hard link atomically fails if the destination exists.
        # A prior exists() check followed by replace() would have a race.
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return sha.hexdigest()


def export_model(model, path, *, compensated=False) -> str:
    """Export an already loaded model. No checkpoint deserialization is performed."""
    from ._binding import Weights

    return export_weights(Weights(model, compensated), path)
