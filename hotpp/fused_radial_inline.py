"""Single-edge lookup for rank-0/1/2 kernels using frozen radial tables."""

import math

import torch
import triton
import triton.language as tl


def validate_inline(d, table, scale, cutoff, power, start, edge_count, channels, device):
    """Validate launch metadata without reading a GPU tensor or synchronizing."""
    if (not 1 <= channels <= 256 or channels & (channels - 1)
            or not 0 <= edge_count < 2**31):
        raise ValueError("Invalid inline radial channel count or edge count")
    if (type(scale) is not int or scale not in (128, 256, 512, 1024, 2048)
            or not math.isfinite(cutoff) or not 0 <= start < cutoff
            or cutoff * scale >= 2**31 or type(power) is not int
            or not 0 <= power <= 16 or (power and start != 0.)):
        raise ValueError("Invalid inline radial scale or cutoff metadata")
    shape = (math.ceil(cutoff * scale) + 1, 4, 3, channels)
    if (d.shape != (edge_count,) or table.shape != shape or table.numel() >= 2**31
            or any(x.device != device or x.dtype != torch.float32 or not x.is_contiguous()
                   for x in (d, table))):
        raise ValueError("Expected contiguous FP32 distances and matching radial table")


@triton.jit
def _order(base, t, env, deriv, C: tl.constexpr, SCALE: tl.constexpr, VJP: tl.constexpr):
    a = tl.load(base)
    b = tl.load(base + 3*C)
    h = tl.load(base + 6*C)
    k = tl.load(base + 9*C)
    value = a + t*(b + t*(h + t*k))
    if VJP:
        slope = (b + t*(2*h + 3*t*k)) * SCALE
        grad = slope*env + value*deriv
    else:
        grad = tl.full((C,), 0., tl.float32)
    return value*env, grad


@triton.jit
def inline_factors(D, TABLE, e, c, C: tl.constexpr, ORIGIN: tl.constexpr,
                   SCALE: tl.constexpr, CUT: tl.constexpr, POWER: tl.constexpr,
                   START: tl.constexpr, VJP: tl.constexpr):
    """Load a valid scalar edge e and a full vector of channel indices c.

    ORIGIN is the last table row, reserved for BesselPoly's isolated d=0
    convention. Inactive edges must produce zero gradients as well as values.
    """
    d = tl.load(D + e)
    active = (d >= 0.) & (d < CUT)
    r = tl.where(active, d, 0.)
    x = r * SCALE
    left = tl.minimum(x.to(tl.int32), ORIGIN - 1)
    t = x - left.to(tl.float32)
    idx = tl.where(r == 0., ORIGIN, left)
    if POWER > 0:
        u = r / CUT
        poly = 0.
        for i in tl.static_range(POWER):
            poly = poly*u + (POWER-i)*(POWER-i+1)*0.5
        s = 1. - u
        env = s*s*s*poly
        if VJP:
            up = 1.
            for i in tl.static_range(POWER - 1):
                up = up * u
            deriv = (-0.5 * POWER * (POWER+1) * (POWER+2) / CUT) * up * s*s
    else:
        omega: tl.constexpr = 3.141592653589793 / (CUT - START)
        phase = tl.maximum(r - START, 0.) * omega
        env = 0.5 * (tl.cos(phase) + 1.)
        if VJP:
            deriv = (-0.5 * omega) * tl.sin(phase)
    env = tl.where(active, env, 0.)
    if VJP:
        deriv = tl.where(active, deriv, 0.)
    else:
        deriv = 0.
    base = TABLE + idx * (12*C) + c
    f0, slope0 = _order(base, t, env, deriv, C, SCALE, VJP)
    f1, slope1 = _order(base + C, t, env, deriv, C, SCALE, VJP)
    f2, slope2 = _order(base + 2*C, t, env, deriv, C, SCALE, VJP)
    return f0, f1, f2, slope0, slope1, slope2
