"""Opt-in tables for frozen FP32 Bessel-MLP radial factors, first derivatives only.

The entire smooth network including the three mixing matrices is a function of
one distance. Fit local cubics in FP64, then check their *stored FP32* values
and slopes on independent points. This is an approximation, not a checkpoint
conversion. Keep the physical cutoff analytic. One CUDA program handles a tile
of edges, either writing three factors or contracting all three cotangents;
no per-edge MLP activations or Jacobians survive the forward pass.
"""

import copy
import math
from contextlib import nullcontext
from typing import Tuple

import torch
from torch import Tensor, nn

from .layer.cutoff import CosineCutoff, PolynomialCutoff, SmoothCosineCutoff
from .layer.radial import BesselPoly, MLPPoly
from .layer.utils import ElementIndependentLinear

try:
    import triton
    import triton.language as tl
except ImportError:  # Portable reference path, including native Windows.
    triton = None


def _fit(radial, weight, cutoff):
    # No parameters or state in the caller's module are modified.
    source = copy.deepcopy(radial).to(device="cpu", dtype=torch.float64)
    matrix = weight.detach().to(device="cpu", dtype=torch.float64)
    freq = source.radial_fn.freqs
    if not torch.isfinite(freq).all() or (freq == 0).any():
        raise ValueError("Bessel frequencies must be finite and nonzero")

    def evaluate(d, isolated_zero=False):
        def factors(r):
            if isolated_zero:
                # BesselPoly uses sin(d*w)/w exactly at d=0. Its value and
                # derivative there differ from the d -> 0+ continuation.
                basis = source.radial_fn(r)
            else:
                basis = torch.sinc(r[:, None] * freq / math.pi)
            return nn.functional.linear(source.mlp(basis), matrix)

        return torch.func.jvp(factors, (d,), (torch.ones_like(d),))

    # A power-of-two scale keeps FP32 knot selection and local subtraction
    # exact, even near the right endpoint. Do not difference FP32 samples.
    for scale in (128, 256, 512, 1024, 2048):
        count = math.ceil(cutoff * scale)
        if count * matrix.shape[0] > 4_000_000:
            break
        if float(freq.abs().max()) > scale / 8:
            continue
        knots = torch.arange(count + 1, dtype=torch.float64) / scale
        y, slope = evaluate(knots)
        m = slope / scale
        delta = y[1:] - y[:-1]
        coeff = torch.stack((y[:-1], m[:-1], 3*delta - 2*m[:-1] - m[1:],
                             m[:-1] + m[1:] - 2*delta), 1).float()
        a, b, c, e = coeff.unbind(1)
        for t in (0.25, 0.5, 0.75):
            v, g = evaluate(knots[:-1] + t / scale)
            val = a + t*(b + t*(c + t*e))
            grad = (b + t*(2*c + 3*t*e)) * scale
            if not ((val.double() - v).abs() <= 2e-7 + 1e-6*v.abs()).all():
                break
            if not ((grad.double() - g).abs() <= 2e-7 + 1e-6*g.abs()).all():
                break
        else:
            z, dz = evaluate(knots[:1], isolated_zero=True)
            origin = torch.stack((z, dz/scale, torch.zeros_like(z), torch.zeros_like(z)), 1)
            table = torch.cat((coeff, origin.float()))
            if torch.isfinite(table).all():
                return table.reshape(count + 1, 4, 3, -1).contiguous(), scale
            break
    raise ValueError("Frozen radial table failed FP64 value/derivative check or size limit")


def _reference(d, table, scale, cutoff, power, start):
    active = (d >= 0) & (d < cutoff)
    r = torch.where(active, d, 0.)
    x = r * scale
    index = x.long().clamp(max=table.shape[0] - 2)
    t = (x - index.float())[:, None, None]
    a, b, c, e = table[torch.where(r == 0, table.shape[0] - 1, index)].unbind(1)
    value = a + t*(b + t*(c + t*e))
    if power:
        # Factor out the triple zero at cutoff to avoid FP32 cancellation.
        u = r / cutoff
        poly = 0.
        for k in reversed(range(power)):
            poly = poly * u + (k+1)*(k+2)*0.5
        envelope = (1-u)**3 * poly
    else:
        angle = (r - start).clamp_min(0.) * (math.pi / (cutoff - start))
        envelope = 0.5 * (torch.cos(angle) + 1)
    result = value * torch.where(active, envelope, 0.)[:, None, None]
    return tuple(x.contiguous() for x in result.unbind(1))


if triton is not None:
    @triton.jit
    def _radial_kernel(D, TABLE, F0, F1, F2, DD, N, ORIGIN: tl.constexpr,
                       C: tl.constexpr, SCALE: tl.constexpr, CUT: tl.constexpr,
                       POWER: tl.constexpr, START: tl.constexpr, VJP: tl.constexpr,
                       BE: tl.constexpr, BC: tl.constexpr):
        edge = tl.program_id(0) * BE + tl.arange(0, BE)
        ch = tl.arange(0, BC)
        d = tl.load(D + edge, edge < N, 0.)
        active = (d >= 0.) & (d < CUT)
        r = tl.where(active, d, 0.)
        x = r * SCALE
        left = tl.minimum(x.to(tl.int32), ORIGIN - 1)
        t = (x - left.to(tl.float32))[:, None]
        idx = tl.where(r == 0., ORIGIN, left)
        if POWER > 0:
            u = r / CUT
            poly = 0.
            for i in tl.static_range(POWER):
                poly = poly*u + (POWER-i)*(POWER-i+1)*0.5
            s = 1. - u
            env = s*s*s*poly
            if VJP:
                up = tl.full((BE,), 1., tl.float32)
                for i in tl.static_range(POWER - 1):
                    up = up * u
                deriv = (-0.5 * POWER * (POWER+1) * (POWER+2) / CUT) * up * s*s
        else:
            omega: tl.constexpr = 3.141592653589793 / (CUT - START)
            phase = tl.maximum(r - START, 0.) * omega
            env = 0.5 * (tl.cos(phase) + 1.)
            if VJP:
                deriv = (-0.5 * omega) * tl.sin(phase)
        mask = (edge[:, None] < N) & (ch[None, :] < C)
        offsets = edge[:, None] * C + ch[None, :]
        accum = tl.full((BE, BC), 0., tl.float32)
        for way in tl.static_range(3):
            if way == 0:
                ptr = F0
            elif way == 1:
                ptr = F1
            else:
                ptr = F2
            base = TABLE + (idx[:, None] * 12 + way) * C + ch[None, :]
            a = tl.load(base, mask, 0.)
            b = tl.load(base + 3*C, mask, 0.)
            c = tl.load(base + 6*C, mask, 0.)
            e = tl.load(base + 9*C, mask, 0.)
            value = a + t*(b + t*(c + t*e))
            if VJP:
                slope = (b + t*(2*c + 3*t*e)) * SCALE
                grad = tl.load(ptr + offsets, mask, 0.)
                accum += grad * (slope*env[:, None] + value*deriv[:, None])
            else:
                tl.store(ptr + offsets, tl.where(active[:, None], value*env[:, None], 0.), mask)
        if VJP:
            tl.store(DD + edge, tl.where(active, tl.sum(accum, 1), 0.), edge < N)


def _launch(d, table, factors, dd, scale, cutoff, power, start):
    width = table.shape[-1]
    if (d.ndim != 1 or table.ndim != 4 or table.shape[1:3] != (4, 3)
            or table.shape[0] < 2 or not 1 <= width <= 256
            or d.numel()*width >= 2**31 or table.numel() >= 2**31
            or any(f.shape != (d.numel(), width) for f in factors)
            or any(t.device != d.device or t.dtype != torch.float32 or not t.is_contiguous()
                   for t in (d, table, *factors))):
        raise ValueError("Expected contiguous FP32 radial inputs fitting int32 addressing")
    if not d.numel():
        return
    bc = triton.next_power_of_2(width)
    be = max(1, 256 // bc)
    # CPU here is used only for Triton's interpreter in the kernel tests.
    with torch.cuda.device(d.device) if d.is_cuda else nullcontext():
        _radial_kernel[(triton.cdiv(d.numel(), be),)](
            d, table, *factors, dd, d.numel(), table.shape[0] - 1, width,
            scale, cutoff, power, start, dd is not None, be, bc,
        )


_radial = None
if triton is not None and hasattr(torch.library, "custom_op"):
    @torch.library.custom_op("hotpp::radial", mutates_args=())
    def _radial(d: Tensor, table: Tensor, scale: int, cutoff: float, power: int,
                start: float) -> Tuple[Tensor, Tensor, Tensor]:
        result = _output(d, table, scale, cutoff, power, start)
        _launch(d, table, result, None, scale, cutoff, power, start)
        return result

    @_radial.register_fake
    def _output(d, table, scale, cutoff, power, start):
        return tuple(d.new_empty((d.numel(), table.shape[-1])) for _ in range(3))

    @torch.library.custom_op("hotpp::radial_vjp", mutates_args=())
    def _vjp(d: Tensor, table: Tensor, scale: int, cutoff: float, power: int, start: float,
             a: Tensor, b: Tensor, c: Tensor) -> Tensor:
        dd = torch.empty_like(d)
        grads = (a.contiguous(), b.contiguous(), c.contiguous())
        _launch(d, table, grads, dd, scale, cutoff, power, start)
        return dd

    @_vjp.register_fake
    def _vjp_output(d, table, scale, cutoff, power, start, a, b, c):
        return torch.empty_like(d)

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs[:2])
        ctx.options = inputs[2:]

    def _backward(ctx, a, b, c):
        return _vjp(*ctx.saved_tensors, *ctx.options, a, b, c), None, None, None, None, None

    _radial.register_autograd(_backward, setup_context=_setup)


class _FrozenRadial(nn.Module):
    def __init__(self, table, scale, cutoff, power, start):
        super().__init__()
        self.register_buffer("table", table)
        self.scale, self.cutoff, self.power, self.start = scale, cutoff, power, start

    def forward(self, distances):
        if distances.ndim != 1 or distances.dtype != torch.float32:
            raise ValueError("Radial factors require a FP32 distance vector")
        if self.table.device != distances.device or self.table.dtype != torch.float32:
            raise ValueError("Expected FP32 table on the distance device")
        args = (distances.contiguous(), self.table, self.scale, self.cutoff, self.power, self.start)
        if distances.is_cuda and _radial is not None:
            return _radial(*args)
        return _reference(*args)


def build_radial(block):
    """Build before flattening linears, once per frozen rank-2 inference block."""
    conv = block.graph_conv
    radial = conv.radial_fn
    if (type(radial) is not MLPPoly or type(radial.radial_fn) is not BesselPoly
            or radial.radial_fn.cutoff_fn is not None
            or any(type(layer) not in (nn.Linear, nn.SiLU, nn.Tanh) for layer in radial.mlp)):
        raise ValueError("Expected Bessel MLP with smooth SiLU or tanh activations")
    if list(block.used_radial_ways) != [0, 1, 2] or len(conv.rbf_mixing_list) != 3:
        raise ValueError("Expected radial orders 0, 1 and 2")
    weights = []
    for mix in conv.rbf_mixing_list:
        if (type(mix.linear) is not ElementIndependentLinear
                or type(mix.linear.linear) is not nn.Linear or mix.linear.linear.bias is not None):
            raise ValueError("Expected element-independent bias-free radial mixing")
        weights.append(mix.linear.linear.weight)
    if len({w.shape for w in weights}) != 1 or not 1 <= weights[0].shape[0] <= 256:
        raise ValueError("All three mixing layers must have the same width (1–256)")
    if any(p.requires_grad or p.dtype != torch.float32 for p in [*radial.parameters(), *weights]):
        raise ValueError("Frozen FP32 radial weights are required")
    fn = radial.cutoff_fn
    if type(fn) not in (PolynomialCutoff, CosineCutoff, SmoothCosineCutoff):
        raise ValueError("A polynomial or cosine cutoff is required")
    cutoff = float(fn.cutoff)
    start = float(fn.cutoff_smooth) if type(fn) is SmoothCosineCutoff else 0.
    power = float(fn.p) if type(fn) is PolynomialCutoff else 0.
    if type(fn) is PolynomialCutoff and not (1 <= power <= 16 and power.is_integer()):
        raise ValueError("Polynomial cutoff power must be an integer from 1 to 16")
    if not (math.isfinite(cutoff) and 0 <= start < cutoff):
        raise ValueError("Invalid cutoff interval")
    with torch.inference_mode(False), torch.no_grad():
        table, scale = _fit(radial, torch.cat(weights), cutoff)
        return _FrozenRadial(table.to(weights[0].device), scale, cutoff, int(power), start).eval()
