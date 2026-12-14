"""CUDA inference kernels for all eleven MiaoNet rank 0/1/2 message paths.

The floating inputs are FP32 with channels last, including *all nine*
components of each rank-two tensor. The packed outputs contain these paths
in the same order as TensorProductLayer.combinations, grouped by output rank:

    scalar       000 110 220
    vector       011 101 121 211
    rank two     022 112 202 222

The last dimension lays out path, then channel. No dense edge-by-channel
tensor of angular products is saved. The reverse traversal differentiates
the messages once, for forces and cell derivatives of a frozen potential.
The optional table path evaluates radial factors within the same traversal
and reduces their adjoints directly into a distance derivative per edge.
"""
from typing import Tuple

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def supports_channels(channels: int) -> bool:
    """Widths using a single block and a full channel reduction per edge."""
    return channels in (16, 32, 64, 128)


def is_available() -> bool:
    """Check optional software support without initializing a CUDA device."""
    return triton is not None and hasattr(torch.library, "custom_op")


def _shapes(n, c):
    return (n, 3 * c), (n, 3, 4 * c), (n, 3, 3, 4 * c)


def _check_layout(x0, x1, x2, f0, f1, f2, u, i, j, ip, io, jp, jo, *grads, radial_table=None):
    """Check metadata only. Reading device values here would break graph capture."""
    if x0.ndim != 2 or i.ndim != 1:
        raise ValueError("Expected scalar features [N,C] and edge indices [E]")
    n, c = x0.shape
    e = i.numel()
    if not supports_channels(c):
        raise ValueError("Fused messages require 16, 32, 64 or 128 channels")
    if n < 1 or max(n * 36 * c, e * c) > 2**31 - 1:
        raise ValueError("Fused messages require a nonempty graph fitting int32 addressing")
    shapes = ((n, c), (n, 3, c), (n, 3, 3, c), (e, 3))
    tensors = (x0, x1, x2, u)
    names = ("x0", "x1", "x2", "u")
    if radial_table is None:
        shapes += ((e, c),) * 3
        tensors += (f0, f1, f2)
        names += ("f0", "f1", "f2")
    else:
        validate_inline(*radial_table, e, c, x0.device)
    for name, t, shape in zip(names + ("g0", "g1", "g2"), tensors + grads, shapes + _shapes(n, c)):
        if t.shape != shape or t.dtype != torch.float32 or t.device != x0.device or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous FP32 with shape {shape} on {x0.device}")
    sizes = (e, e, n + 1, e, n + 1, e)
    for name, t, size in zip(("i", "j", "ip", "io", "jp", "jo"), (i, j, ip, io, jp, jo), sizes):
        if t.shape != (size,) or t.dtype != torch.int32 or t.device != x0.device or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous int32 with shape ({size},) on {x0.device}")
    if not x0.is_cuda:
        raise ValueError("Fused messages require CUDA tensors")


if is_available():
    from .fused_radial_inline import inline_factors, validate_inline

    @triton.jit
    def _row(P, row, E):
        # Even malformed CSR offsets must never escape the allocation. The
        # topology producer guarantees a complete partition of [0, E).
        start = tl.load(P + row)
        stop = tl.load(P + row + 1)
        tl.device_assert((start >= 0) & (start <= stop) & (stop <= E), "invalid CSR row")
        return tl.maximum(start, 0), tl.minimum(stop, E)


    @triton.jit
    def _checked_load(P, offset, limit):
        index = tl.load(P + offset)
        tl.device_assert((index >= 0) & (index < limit), "invalid CSR index")
        return tl.minimum(tl.maximum(index, 0), limit - 1)


    @triton.jit
    def _forward(X0, X1, X2, F0, F1, F2, U, J, IP, ORDER, Y0, Y1, Y2, N, E, C: tl.constexpr,
                 D=None, TABLE=None, ORIGIN: tl.constexpr = 0, SCALE: tl.constexpr = 0,
                 CUT: tl.constexpr = 0., POWER: tl.constexpr = 0, START: tl.constexpr = 0.):
        i = tl.program_id(0)
        c = tl.arange(0, C)
        # Three scalar paths (a, b, d), four vector paths (l, m, n, o),
        # four matrix paths (r, w, z, h). All accumulators stay local.
        a = tl.full((C,), 0., tl.float32)
        b = tl.full((C,), 0., tl.float32)
        d = tl.full((C,), 0., tl.float32)
        l0 = tl.full((C,), 0., tl.float32)
        l1 = tl.full((C,), 0., tl.float32)
        l2 = tl.full((C,), 0., tl.float32)
        m0 = tl.full((C,), 0., tl.float32)
        m1 = tl.full((C,), 0., tl.float32)
        m2 = tl.full((C,), 0., tl.float32)
        n0 = tl.full((C,), 0., tl.float32)
        n1 = tl.full((C,), 0., tl.float32)
        n2 = tl.full((C,), 0., tl.float32)
        o0 = tl.full((C,), 0., tl.float32)
        o1 = tl.full((C,), 0., tl.float32)
        o2 = tl.full((C,), 0., tl.float32)
        r00 = tl.full((C,), 0., tl.float32)
        r01 = tl.full((C,), 0., tl.float32)
        r02 = tl.full((C,), 0., tl.float32)
        r10 = tl.full((C,), 0., tl.float32)
        r11 = tl.full((C,), 0., tl.float32)
        r12 = tl.full((C,), 0., tl.float32)
        r20 = tl.full((C,), 0., tl.float32)
        r21 = tl.full((C,), 0., tl.float32)
        r22 = tl.full((C,), 0., tl.float32)
        w00 = tl.full((C,), 0., tl.float32)
        w01 = tl.full((C,), 0., tl.float32)
        w02 = tl.full((C,), 0., tl.float32)
        w10 = tl.full((C,), 0., tl.float32)
        w11 = tl.full((C,), 0., tl.float32)
        w12 = tl.full((C,), 0., tl.float32)
        w20 = tl.full((C,), 0., tl.float32)
        w21 = tl.full((C,), 0., tl.float32)
        w22 = tl.full((C,), 0., tl.float32)
        z00 = tl.full((C,), 0., tl.float32)
        z01 = tl.full((C,), 0., tl.float32)
        z02 = tl.full((C,), 0., tl.float32)
        z10 = tl.full((C,), 0., tl.float32)
        z11 = tl.full((C,), 0., tl.float32)
        z12 = tl.full((C,), 0., tl.float32)
        z20 = tl.full((C,), 0., tl.float32)
        z21 = tl.full((C,), 0., tl.float32)
        z22 = tl.full((C,), 0., tl.float32)
        h00 = tl.full((C,), 0., tl.float32)
        h01 = tl.full((C,), 0., tl.float32)
        h02 = tl.full((C,), 0., tl.float32)
        h10 = tl.full((C,), 0., tl.float32)
        h11 = tl.full((C,), 0., tl.float32)
        h12 = tl.full((C,), 0., tl.float32)
        h20 = tl.full((C,), 0., tl.float32)
        h21 = tl.full((C,), 0., tl.float32)
        h22 = tl.full((C,), 0., tl.float32)
        it, end = _row(IP, i, E)
        while it < end:
            e = _checked_load(ORDER, it, E)
            it += 1
            j = _checked_load(J, e, N)
            s = tl.load(X0 + j * C + c)
            v0 = tl.load(X1 + (j * 3 + 0) * C + c)
            v1 = tl.load(X1 + (j * 3 + 1) * C + c)
            v2 = tl.load(X1 + (j * 3 + 2) * C + c)
            t00 = tl.load(X2 + (j * 9 + 0) * C + c)
            t01 = tl.load(X2 + (j * 9 + 1) * C + c)
            t02 = tl.load(X2 + (j * 9 + 2) * C + c)
            t10 = tl.load(X2 + (j * 9 + 3) * C + c)
            t11 = tl.load(X2 + (j * 9 + 4) * C + c)
            t12 = tl.load(X2 + (j * 9 + 5) * C + c)
            t20 = tl.load(X2 + (j * 9 + 6) * C + c)
            t21 = tl.load(X2 + (j * 9 + 7) * C + c)
            t22 = tl.load(X2 + (j * 9 + 8) * C + c)
            if ORIGIN > 0:
                f0, f1, f2, _, _, _ = inline_factors(
                    D, TABLE, e, c, C, ORIGIN, SCALE, CUT, POWER, START, False
                )
            else:
                f0 = tl.load(F0 + e * C + c)
                f1 = tl.load(F1 + e * C + c)
                f2 = tl.load(F2 + e * C + c)
            u0 = tl.load(U + e * 3 + 0)
            u1 = tl.load(U + e * 3 + 1)
            u2 = tl.load(U + e * 3 + 2)

            # p = v.u, q = T u. T has nine independent components.
            p = v0 * u0 + v1 * u1 + v2 * u2
            q0 = t00 * u0 + t01 * u1 + t02 * u2
            q1 = t10 * u0 + t11 * u1 + t12 * u2
            q2 = t20 * u0 + t21 * u1 + t22 * u2
            qdot = q0 * u0 + q1 * u1 + q2 * u2
            a += s*f0
            b += p*f1
            d += qdot*f2
            l0 += s*f1*u0
            m0 += v0*f0
            n0 += p*f2*u0
            o0 += q0*f1
            r00 += s*f2*u0*u0
            w00 += v0*f1*u0
            z00 += t00*f0
            h00 += q0*f2*u0
            r01 += s*f2*u0*u1
            w01 += v0*f1*u1
            z01 += t01*f0
            h01 += q0*f2*u1
            r02 += s*f2*u0*u2
            w02 += v0*f1*u2
            z02 += t02*f0
            h02 += q0*f2*u2
            l1 += s*f1*u1
            m1 += v1*f0
            n1 += p*f2*u1
            o1 += q1*f1
            r10 += s*f2*u1*u0
            w10 += v1*f1*u0
            z10 += t10*f0
            h10 += q1*f2*u0
            r11 += s*f2*u1*u1
            w11 += v1*f1*u1
            z11 += t11*f0
            h11 += q1*f2*u1
            r12 += s*f2*u1*u2
            w12 += v1*f1*u2
            z12 += t12*f0
            h12 += q1*f2*u2
            l2 += s*f1*u2
            m2 += v2*f0
            n2 += p*f2*u2
            o2 += q2*f1
            r20 += s*f2*u2*u0
            w20 += v2*f1*u0
            z20 += t20*f0
            h20 += q2*f2*u0
            r21 += s*f2*u2*u1
            w21 += v2*f1*u1
            z21 += t21*f0
            h21 += q2*f2*u1
            r22 += s*f2*u2*u2
            w22 += v2*f1*u2
            z22 += t22*f0
            h22 += q2*f2*u2
        tl.store(Y0 + (i * 3 + 0) * C + c, a)
        tl.store(Y0 + (i * 3 + 1) * C + c, b)
        tl.store(Y0 + (i * 3 + 2) * C + c, d)
        tl.store(Y1 + (i * 12 + 0) * C + c, l0)
        tl.store(Y1 + (i * 12 + 4) * C + c, l1)
        tl.store(Y1 + (i * 12 + 8) * C + c, l2)
        tl.store(Y1 + (i * 12 + 1) * C + c, m0)
        tl.store(Y1 + (i * 12 + 5) * C + c, m1)
        tl.store(Y1 + (i * 12 + 9) * C + c, m2)
        tl.store(Y1 + (i * 12 + 2) * C + c, n0)
        tl.store(Y1 + (i * 12 + 6) * C + c, n1)
        tl.store(Y1 + (i * 12 + 10) * C + c, n2)
        tl.store(Y1 + (i * 12 + 3) * C + c, o0)
        tl.store(Y1 + (i * 12 + 7) * C + c, o1)
        tl.store(Y1 + (i * 12 + 11) * C + c, o2)
        tl.store(Y2 + (i * 36 + 0) * C + c, r00)
        tl.store(Y2 + (i * 36 + 4) * C + c, r01)
        tl.store(Y2 + (i * 36 + 8) * C + c, r02)
        tl.store(Y2 + (i * 36 + 12) * C + c, r10)
        tl.store(Y2 + (i * 36 + 16) * C + c, r11)
        tl.store(Y2 + (i * 36 + 20) * C + c, r12)
        tl.store(Y2 + (i * 36 + 24) * C + c, r20)
        tl.store(Y2 + (i * 36 + 28) * C + c, r21)
        tl.store(Y2 + (i * 36 + 32) * C + c, r22)
        tl.store(Y2 + (i * 36 + 1) * C + c, w00)
        tl.store(Y2 + (i * 36 + 5) * C + c, w01)
        tl.store(Y2 + (i * 36 + 9) * C + c, w02)
        tl.store(Y2 + (i * 36 + 13) * C + c, w10)
        tl.store(Y2 + (i * 36 + 17) * C + c, w11)
        tl.store(Y2 + (i * 36 + 21) * C + c, w12)
        tl.store(Y2 + (i * 36 + 25) * C + c, w20)
        tl.store(Y2 + (i * 36 + 29) * C + c, w21)
        tl.store(Y2 + (i * 36 + 33) * C + c, w22)
        tl.store(Y2 + (i * 36 + 2) * C + c, z00)
        tl.store(Y2 + (i * 36 + 6) * C + c, z01)
        tl.store(Y2 + (i * 36 + 10) * C + c, z02)
        tl.store(Y2 + (i * 36 + 14) * C + c, z10)
        tl.store(Y2 + (i * 36 + 18) * C + c, z11)
        tl.store(Y2 + (i * 36 + 22) * C + c, z12)
        tl.store(Y2 + (i * 36 + 26) * C + c, z20)
        tl.store(Y2 + (i * 36 + 30) * C + c, z21)
        tl.store(Y2 + (i * 36 + 34) * C + c, z22)
        tl.store(Y2 + (i * 36 + 3) * C + c, h00)
        tl.store(Y2 + (i * 36 + 7) * C + c, h01)
        tl.store(Y2 + (i * 36 + 11) * C + c, h02)
        tl.store(Y2 + (i * 36 + 15) * C + c, h10)
        tl.store(Y2 + (i * 36 + 19) * C + c, h11)
        tl.store(Y2 + (i * 36 + 23) * C + c, h12)
        tl.store(Y2 + (i * 36 + 27) * C + c, h20)
        tl.store(Y2 + (i * 36 + 31) * C + c, h21)
        tl.store(Y2 + (i * 36 + 35) * C + c, h22)

    @triton.jit
    def _backward(X0, X1, X2, F0, F1, F2, U, I, JP, ORDER, G0, G1, G2,
                  DX0, DX1, DX2, DF0, DF1, DF2, DU, N, E, C: tl.constexpr,
                  D=None, TABLE=None, DD=None, ORIGIN: tl.constexpr = 0, SCALE: tl.constexpr = 0,
                  CUT: tl.constexpr = 0., POWER: tl.constexpr = 0, START: tl.constexpr = 0.):
        j = tl.program_id(0)
        c = tl.arange(0, C)
        # One source node owns all its feature gradients. Reverse CSR visits
        # each edge once, so df and du also require no atomic updates.
        s = tl.load(X0 + j * C + c)
        v0 = tl.load(X1 + (j * 3 + 0) * C + c)
        v1 = tl.load(X1 + (j * 3 + 1) * C + c)
        v2 = tl.load(X1 + (j * 3 + 2) * C + c)
        t00 = tl.load(X2 + (j * 9 + 0) * C + c)
        t01 = tl.load(X2 + (j * 9 + 1) * C + c)
        t02 = tl.load(X2 + (j * 9 + 2) * C + c)
        t10 = tl.load(X2 + (j * 9 + 3) * C + c)
        t11 = tl.load(X2 + (j * 9 + 4) * C + c)
        t12 = tl.load(X2 + (j * 9 + 5) * C + c)
        t20 = tl.load(X2 + (j * 9 + 6) * C + c)
        t21 = tl.load(X2 + (j * 9 + 7) * C + c)
        t22 = tl.load(X2 + (j * 9 + 8) * C + c)
        ds = tl.full((C,), 0., tl.float32)
        dv0 = tl.full((C,), 0., tl.float32)
        dv1 = tl.full((C,), 0., tl.float32)
        dv2 = tl.full((C,), 0., tl.float32)
        dt00 = tl.full((C,), 0., tl.float32)
        dt01 = tl.full((C,), 0., tl.float32)
        dt02 = tl.full((C,), 0., tl.float32)
        dt10 = tl.full((C,), 0., tl.float32)
        dt11 = tl.full((C,), 0., tl.float32)
        dt12 = tl.full((C,), 0., tl.float32)
        dt20 = tl.full((C,), 0., tl.float32)
        dt21 = tl.full((C,), 0., tl.float32)
        dt22 = tl.full((C,), 0., tl.float32)
        it, end = _row(JP, j, E)
        while it < end:
            e = _checked_load(ORDER, it, E)
            it += 1
            i = _checked_load(I, e, N)
            if ORIGIN > 0:
                f0, f1, f2, slope0, slope1, slope2 = inline_factors(
                    D, TABLE, e, c, C, ORIGIN, SCALE, CUT, POWER, START, True
                )
            else:
                f0 = tl.load(F0 + e * C + c)
                f1 = tl.load(F1 + e * C + c)
                f2 = tl.load(F2 + e * C + c)
            u0 = tl.load(U + e * 3 + 0)
            u1 = tl.load(U + e * 3 + 1)
            u2 = tl.load(U + e * 3 + 2)

            # p = v.u, q = T u. T has nine independent components.
            p = v0 * u0 + v1 * u1 + v2 * u2
            q0 = t00 * u0 + t01 * u1 + t02 * u2
            q1 = t10 * u0 + t11 * u1 + t12 * u2
            q2 = t20 * u0 + t21 * u1 + t22 * u2
            qdot = q0 * u0 + q1 * u1 + q2 * u2
            a = tl.load(G0 + (i * 3 + 0) * C + c)
            b = tl.load(G0 + (i * 3 + 1) * C + c)
            d = tl.load(G0 + (i * 3 + 2) * C + c)
            l0 = tl.load(G1 + (i * 12 + 0) * C + c)
            l1 = tl.load(G1 + (i * 12 + 4) * C + c)
            l2 = tl.load(G1 + (i * 12 + 8) * C + c)
            m0 = tl.load(G1 + (i * 12 + 1) * C + c)
            m1 = tl.load(G1 + (i * 12 + 5) * C + c)
            m2 = tl.load(G1 + (i * 12 + 9) * C + c)
            n0 = tl.load(G1 + (i * 12 + 2) * C + c)
            n1 = tl.load(G1 + (i * 12 + 6) * C + c)
            n2 = tl.load(G1 + (i * 12 + 10) * C + c)
            o0 = tl.load(G1 + (i * 12 + 3) * C + c)
            o1 = tl.load(G1 + (i * 12 + 7) * C + c)
            o2 = tl.load(G1 + (i * 12 + 11) * C + c)
            r00 = tl.load(G2 + (i * 36 + 0) * C + c)
            r01 = tl.load(G2 + (i * 36 + 4) * C + c)
            r02 = tl.load(G2 + (i * 36 + 8) * C + c)
            r10 = tl.load(G2 + (i * 36 + 12) * C + c)
            r11 = tl.load(G2 + (i * 36 + 16) * C + c)
            r12 = tl.load(G2 + (i * 36 + 20) * C + c)
            r20 = tl.load(G2 + (i * 36 + 24) * C + c)
            r21 = tl.load(G2 + (i * 36 + 28) * C + c)
            r22 = tl.load(G2 + (i * 36 + 32) * C + c)
            w00 = tl.load(G2 + (i * 36 + 1) * C + c)
            w01 = tl.load(G2 + (i * 36 + 5) * C + c)
            w02 = tl.load(G2 + (i * 36 + 9) * C + c)
            w10 = tl.load(G2 + (i * 36 + 13) * C + c)
            w11 = tl.load(G2 + (i * 36 + 17) * C + c)
            w12 = tl.load(G2 + (i * 36 + 21) * C + c)
            w20 = tl.load(G2 + (i * 36 + 25) * C + c)
            w21 = tl.load(G2 + (i * 36 + 29) * C + c)
            w22 = tl.load(G2 + (i * 36 + 33) * C + c)
            z00 = tl.load(G2 + (i * 36 + 2) * C + c)
            z01 = tl.load(G2 + (i * 36 + 6) * C + c)
            z02 = tl.load(G2 + (i * 36 + 10) * C + c)
            z10 = tl.load(G2 + (i * 36 + 14) * C + c)
            z11 = tl.load(G2 + (i * 36 + 18) * C + c)
            z12 = tl.load(G2 + (i * 36 + 22) * C + c)
            z20 = tl.load(G2 + (i * 36 + 26) * C + c)
            z21 = tl.load(G2 + (i * 36 + 30) * C + c)
            z22 = tl.load(G2 + (i * 36 + 34) * C + c)
            h00 = tl.load(G2 + (i * 36 + 3) * C + c)
            h01 = tl.load(G2 + (i * 36 + 7) * C + c)
            h02 = tl.load(G2 + (i * 36 + 11) * C + c)
            h10 = tl.load(G2 + (i * 36 + 15) * C + c)
            h11 = tl.load(G2 + (i * 36 + 19) * C + c)
            h12 = tl.load(G2 + (i * 36 + 23) * C + c)
            h20 = tl.load(G2 + (i * 36 + 27) * C + c)
            h21 = tl.load(G2 + (i * 36 + 31) * C + c)
            h22 = tl.load(G2 + (i * 36 + 35) * C + c)

            # Differentiate the four vector and matrix paths before the
            # shared contractions. dp and dq include every consumer.
            lu = l0*u0 + l1*u1 + l2*u2
            nu = n0*u0 + n1*u1 + n2*u2
            ru0 = r00*u0 + r01*u1 + r02*u2
            wu0 = w00*u0 + w01*u1 + w02*u2
            hu0 = h00*u0 + h01*u1 + h02*u2
            ru1 = r10*u0 + r11*u1 + r12*u2
            wu1 = w10*u0 + w11*u1 + w12*u2
            hu1 = h10*u0 + h11*u1 + h12*u2
            ru2 = r20*u0 + r21*u1 + r22*u2
            wu2 = w20*u0 + w21*u1 + w22*u2
            hu2 = h20*u0 + h21*u1 + h22*u2
            uru = ru0*u0 + ru1*u1 + ru2*u2
            dp = b*f1 + nu*f2
            ds += a*f0 + lu*f1 + uru*f2
            dq0 = d*f2*u0 + o0*f1 + hu0*f2
            dv0 += m0*f0 + wu0*f1 + dp*u0
            dt00 += z00*f0 + dq0*u0
            dt01 += z01*f0 + dq0*u1
            dt02 += z02*f0 + dq0*u2
            dq1 = d*f2*u1 + o1*f1 + hu1*f2
            dv1 += m1*f0 + wu1*f1 + dp*u1
            dt10 += z10*f0 + dq1*u0
            dt11 += z11*f0 + dq1*u1
            dt12 += z12*f0 + dq1*u2
            dq2 = d*f2*u2 + o2*f1 + hu2*f2
            dv2 += m2*f0 + wu2*f1 + dp*u2
            dt20 += z20*f0 + dq2*u0
            dt21 += z21*f0 + dq2*u1
            dt22 += z22*f0 + dq2*u2
            df0 = (a*s + m0*v0 + m1*v1 + m2*v2
                   + z00*t00 + z01*t01 + z02*t02 + z10*t10 + z11*t11 + z12*t12
                   + z20*t20 + z21*t21 + z22*t22)
            df1 = b*p + lu*s + o0*q0 + wu0*v0 + o1*q1 + wu1*v1 + o2*q2 + wu2*v2
            df2 = d*qdot + nu*p + uru*s + hu0*q0 + hu1*q1 + hu2*q2
            if ORIGIN > 0:
                tl.store(DD + e, tl.sum(df0*slope0 + df1*slope1 + df2*slope2, 0))
            else:
                tl.store(DF0 + e * C + c, df0)
                tl.store(DF1 + e * C + c, df1)
                tl.store(DF2 + e * C + c, df2)

            # u appears both inside p, q and in the outer products. Sum its
            # adjoint over channels, with no assumption that T is symmetric.
            du0 = (dp*v0 + d*f2*q0 + l0*f1*s + n0*f2*p + ru0*f2*s
                   + dq0*t00 + r00*u0*f2*s + w00*v0*f1 + h00*q0*f2
                   + dq1*t10 + r10*u1*f2*s + w10*v1*f1 + h10*q1*f2
                   + dq2*t20 + r20*u2*f2*s + w20*v2*f1 + h20*q2*f2)
            tl.store(DU + e * 3 + 0, tl.sum(du0, 0))
            du1 = (dp*v1 + d*f2*q1 + l1*f1*s + n1*f2*p + ru1*f2*s
                   + dq0*t01 + r01*u0*f2*s + w01*v0*f1 + h01*q0*f2
                   + dq1*t11 + r11*u1*f2*s + w11*v1*f1 + h11*q1*f2
                   + dq2*t21 + r21*u2*f2*s + w21*v2*f1 + h21*q2*f2)
            tl.store(DU + e * 3 + 1, tl.sum(du1, 0))
            du2 = (dp*v2 + d*f2*q2 + l2*f1*s + n2*f2*p + ru2*f2*s
                   + dq0*t02 + r02*u0*f2*s + w02*v0*f1 + h02*q0*f2
                   + dq1*t12 + r12*u1*f2*s + w12*v1*f1 + h12*q1*f2
                   + dq2*t22 + r22*u2*f2*s + w22*v2*f1 + h22*q2*f2)
            tl.store(DU + e * 3 + 2, tl.sum(du2, 0))
        tl.store(DX0 + j * C + c, ds)
        tl.store(DX1 + (j * 3 + 0) * C + c, dv0)
        tl.store(DX1 + (j * 3 + 1) * C + c, dv1)
        tl.store(DX1 + (j * 3 + 2) * C + c, dv2)
        tl.store(DX2 + (j * 9 + 0) * C + c, dt00)
        tl.store(DX2 + (j * 9 + 1) * C + c, dt01)
        tl.store(DX2 + (j * 9 + 2) * C + c, dt02)
        tl.store(DX2 + (j * 9 + 3) * C + c, dt10)
        tl.store(DX2 + (j * 9 + 4) * C + c, dt11)
        tl.store(DX2 + (j * 9 + 5) * C + c, dt12)
        tl.store(DX2 + (j * 9 + 6) * C + c, dt20)
        tl.store(DX2 + (j * 9 + 7) * C + c, dt21)
        tl.store(DX2 + (j * 9 + 8) * C + c, dt22)

    @torch.library.custom_op("hotpp::fused_message", mutates_args=())
    def message(
        x0: Tensor, x1: Tensor, x2: Tensor, f0: Tensor, f1: Tensor, f2: Tensor, u: Tensor,
        i: Tensor, j: Tensor, ip: Tensor, io: Tensor, jp: Tensor, jo: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Reduce the current graph's messages. Only first derivatives are supported.

        i and j are destination/source node indices in [0,N). ip/io and jp/jo
        are CSR offsets and edge permutations by i and j respectively. Both
        must cover every edge once, including zero-factor padding. Supply
        current offsets and permutations whenever the edge list changes.
        """
        _check_layout(x0, x1, x2, f0, f1, f2, u, i, j, ip, io, jp, jo)
        n, c = x0.shape
        if i.numel() == 0:
            return tuple(x0.new_zeros(shape) for shape in _shapes(n, c))
        out = tuple(x0.new_empty(shape) for shape in _shapes(n, c))
        with torch.cuda.device(x0.device):
            _forward[(n,)](
                x0, x1, x2, f0, f1, f2, u, j, ip, io, *out, n, i.numel(), c,
                num_warps=max(1, c // 32), num_stages=1,
            )
        return out

    @message.register_fake
    def _fake_message(x0, x1, x2, f0, f1, f2, u, i, j, ip, io, jp, jo):
        return tuple(x0.new_empty(shape) for shape in _shapes(*x0.shape))

    @torch.library.custom_op("hotpp::fused_message_vjp", mutates_args=())
    def _vjp(
        x0: Tensor, x1: Tensor, x2: Tensor, f0: Tensor, f1: Tensor, f2: Tensor, u: Tensor,
        i: Tensor, j: Tensor, ip: Tensor, io: Tensor, jp: Tensor, jo: Tensor,
        g0: Tensor, g1: Tensor, g2: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        grads = (g0.contiguous(), g1.contiguous(), g2.contiguous())
        _check_layout(x0, x1, x2, f0, f1, f2, u, i, j, ip, io, jp, jo, *grads)
        n, c = x0.shape
        if i.numel() == 0:
            return tuple(torch.zeros_like(t) for t in (x0, x1, x2, f0, f1, f2, u))
        out = tuple(torch.empty_like(t) for t in (x0, x1, x2, f0, f1, f2, u))
        with torch.cuda.device(x0.device):
            _backward[(n,)](
                x0, x1, x2, f0, f1, f2, u, i, jp, jo, *grads, *out, n, i.numel(), c,
                # Use warp-local reductions for the three components of du.
                num_warps=1 if c <= 64 else 4, num_stages=1,
            )
        return out

    @_vjp.register_fake
    def _fake_vjp(x0, x1, x2, f0, f1, f2, u, i, j, ip, io, jp, jo, g0, g1, g2):
        return tuple(torch.empty_like(t) for t in (x0, x1, x2, f0, f1, f2, u))

    def _setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)

    def _grad(ctx, g0, g1, g2):
        return (*_vjp(*ctx.saved_tensors, g0, g1, g2), None, None, None, None, None, None)

    message.register_autograd(_grad, setup_context=_setup_context)

    @torch.library.custom_op("hotpp::table_message", mutates_args=())
    def table_message(
        x0: Tensor, x1: Tensor, x2: Tensor, d: Tensor, u: Tensor, table: Tensor,
        scale: int, cutoff: float, power: int, start: float,
        i: Tensor, j: Tensor, ip: Tensor, io: Tensor, jp: Tensor, jo: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Same paths and CSR contract as message, with a frozen radial table.

        Look up radial factors in registers. The VJP recomputes them, including
        cutoff derivatives, and returns gradients only for x0, x1, x2, d and u.
        """
        if table.requires_grad:
            raise ValueError("Fused inference requires a frozen radial table")
        options = (scale, cutoff, power, start)
        _check_layout(x0, x1, x2, None, None, None, u, i, j, ip, io, jp, jo,
                      radial_table=(d, table, *options))
        n, c = x0.shape
        if i.numel() == 0:
            return tuple(x0.new_zeros(shape) for shape in _shapes(n, c))
        out = tuple(x0.new_empty(shape) for shape in _shapes(n, c))
        with torch.cuda.device(x0.device):
            neighbors, warps, prefetch = _forward_schedule(n, i.numel(), c)
            if neighbors:
                from .fused_forward import launch
                launch(x0,x1,x2,d,u,table,*options,i,j,ip,io,jp,jo,out,
                       neighbors=neighbors,warps=warps,prefetch=prefetch)
            else:
                _forward[(n,)](
                    x0, x1, x2, None, None, None, u, j, ip, io, *out, n, i.numel(), c,
                    d, table, table.shape[0] - 1, *options,
                    num_warps=max(1, c // 32), num_stages=1,
                )
        return out

    @table_message.register_fake
    def _fake_table_message(x0, x1, x2, d, u, table, scale, cutoff, power, start,
                            i, j, ip, io, jp, jo):
        return tuple(x0.new_empty(shape) for shape in _shapes(*x0.shape))

    @torch.library.custom_op("hotpp::table_message_vjp", mutates_args=())
    def _table_vjp(
        x0: Tensor, x1: Tensor, x2: Tensor, d: Tensor, u: Tensor, table: Tensor,
        i: Tensor, j: Tensor, ip: Tensor, io: Tensor, jp: Tensor, jo: Tensor,
        scale: int, cutoff: float, power: int, start: float,
        g0: Tensor, g1: Tensor, g2: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        options = (scale, cutoff, power, start)
        grads = (g0.contiguous(), g1.contiguous(), g2.contiguous())
        _check_layout(x0, x1, x2, None, None, None, u, i, j, ip, io, jp, jo, *grads,
                      radial_table=(d, table, *options))
        n, c = x0.shape
        if i.numel() == 0:
            return tuple(torch.zeros_like(t) for t in (x0, x1, x2, d, u))
        # The compact CSR skips out-of-cutoff edges, including stale graph slots.
        out = tuple(torch.empty_like(t) for t in (x0, x1, x2)) + (torch.zeros_like(d), torch.zeros_like(u))
        with torch.cuda.device(x0.device):
            if _center_adjoint(n, i.numel(), c):
                from .fused_adjoint import launch
                launch(x0,x1,x2,d,u,table,*options,i,j,ip,io,jp,jo,grads,out)
            else:
                _backward[(n,)](
                    x0, x1, x2, None, None, None, u, i, jp, jo, *grads,
                    *out[:3], None, None, None, out[4], n, i.numel(), c,
                    d, table, out[3], table.shape[0] - 1, *options,
                    num_warps=1 if c <= 64 else 4, num_stages=1,
                )
        return out

    @_table_vjp.register_fake
    def _fake_table_vjp(x0, x1, x2, d, u, table, i, j, ip, io, jp, jo,
                        scale, cutoff, power, start, g0, g1, g2):
        return tuple(torch.empty_like(t) for t in (x0, x1, x2, d, u))

    def _setup_table(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:6], *inputs[10:])
        ctx.options = inputs[6:10]

    def _table_grad(ctx, g0, g1, g2):
        dx = _table_vjp(*ctx.saved_tensors, *ctx.options, g0, g1, g2)
        return dx + (None,) * 11

    table_message.register_autograd(_table_grad, setup_context=_setup_table)
else:
    def message(x0, x1, x2, f0, f1, f2, u, i, j, ip, io, jp, jo):
        raise RuntimeError("Fused messages require Triton and torch.library.custom_op")

    def table_message(x0, x1, x2, d, u, table, scale, cutoff, power, start, i, j, ip, io, jp, jo):
        raise RuntimeError("Fused messages require Triton and torch.library.custom_op")


def _forward_schedule(n, capacity, c):
    """Tune work partitioning from shape only. All paths read the current CSR."""
    if c != 64 or n < 512:
        return 0, 0, False
    if capacity < 16*n:
        return 2, 1, False
    return 1, 2, True


def _center_adjoint(n, capacity, c):
    # At high degrees, load the larger adjoints once per center.
    return c == 64 and n >= 64 and capacity >= 16*n
