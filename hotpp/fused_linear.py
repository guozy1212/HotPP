"""Experimental compensated projection for frozen FP32 models.

Each weight row and each 32- or 64-element strip of an input row is normalized
by a power of two. Store a rounded half and a rescaled residual half. Use
three half-input, FP32-accumulating products, adding the two cross terms
before the leading product. This omits low*low and is NOT bitwise FP32.
The adjoint uses its own row-normalized transpose of the original weight.
"""

import os
from contextlib import nullcontext
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _pack(w):
    # Normal entries map the row maximum to [1024, 2048). Exact powers of
    # two keep scaling lossless except at the limits of the FP32 range.
    peak = w.abs().amax(1)
    shift = (11 - torch.frexp(peak).exponent).clamp(-126, 126)
    scale = torch.ldexp(torch.ones_like(peak), shift)
    scaled = w * scale[:, None]
    high = scaled.half()
    low = ((scaled - high.float()) * 1024.).half()
    return high, low, scale.reciprocal()


_mm = None
_interpret = os.getenv("TRITON_INTERPRET") == "1"
if triton is not None and hasattr(torch.library, "custom_op"):
    @triton.jit
    def _projection(X, WH, WL, WS, BIAS, RESIDUAL, Y, M, K: tl.constexpr, N: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        ws = tl.load(WS + cols)
        acc = tl.full((BM, BN), 0., tl.float32)
        for j in range(0, K, BK):
            inner = j + tl.arange(0, BK)
            x = tl.load(X + rows[:, None]*K + inner[None, :], rows[:, None] < M, 0.)
            # For max |x| with biased exponent e, the scale exponent is
            # 127 + (10 - (e - 127)). Clamp so both factors are normal.
            peak = tl.max(tl.abs(x).to(tl.int32, bitcast=True), 1)
            exp = tl.minimum(253, 264 - (peak >> 23))
            scale = (exp << 23).to(tl.float32, bitcast=True)
            inverse = ((254-exp) << 23).to(tl.float32, bitcast=True)
            x = x * scale[:, None]
            ah = x.to(tl.float16)
            al = ((x - ah.to(tl.float32)) * 1024.).to(tl.float16)
            widx = cols[:, None]*K + inner[None, :]
            bh = tl.trans(tl.load(WH + widx))
            bl = tl.trans(tl.load(WL + widx))
            cross = tl.dot(ah, bl, out_dtype=tl.float32)
            cross = tl.dot(al, bh, cross, out_dtype=tl.float32)
            part = tl.dot(ah, bh, cross * (1./1024.), out_dtype=tl.float32)
            # Undo weight scaling before input scaling, so large inputs
            # paired with small weights do not overflow an intermediate.
            acc += (part * ws[None, :]) * inverse[:, None]
        if BIAS is not None:
            acc += tl.load(BIAS + cols)[None, :]
        if RESIDUAL is not None:
            acc += tl.load(RESIDUAL + rows[:, None]*N + cols[None, :], rows[:, None] < M, 0.)
        tl.store(Y + rows[:, None]*N + cols[None, :], acc, rows[:, None] < M)


    def _run(x, high, low, inverse, bias, residual=None):
        m, k = x.shape
        n = high.shape[0]
        if (m < 1 or max(m*k, m*n) >= 2**31 or k not in _WIDTHS or n not in _WIDTHS
                or not (x.is_cuda or (_interpret and x.device.type == "cpu"))
                or x.dtype != torch.float32 or not x.is_contiguous()):
            raise ValueError("Invalid input for frozen FP32 projection")
        for w, shape, dtype in ((high, (n,k), torch.float16), (low, (n,k), torch.float16),
                                (inverse, (n,), torch.float32), (bias, (n,), torch.float32)):
            if w is not None and (w.shape != shape or w.dtype != dtype or not w.is_contiguous()
                                  or w.device != x.device):
                raise ValueError("Invalid packed projection weight or bias")
        if residual is not None and (residual.shape != (m,n) or residual.dtype != x.dtype
                                     or residual.device != x.device or not residual.is_contiguous()):
            raise ValueError("Expected a contiguous FP32 residual")
        y = x.new_empty((m, n))
        # K-heavy forward products and the transposed input VJP have very
        # different reuse. Bound the accumulator tile to avoid register spills.
        bm, bn, bk, warps = 32, 64, 32, 4
        if k == 256 and m >= 32768:
            bk, warps = 64, 8
        elif n == 256 and k == 64:
            bn, bk, warps = 128, 64, 8
        with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
            _projection[(triton.cdiv(m, bm), n//bn)](
                x, high, low, inverse, bias, residual, y, m, k, n, bm, bn, bk,
                num_warps=warps, num_stages=1,
            )
        return y


    @torch.library.custom_op("hotpp::compensated_linear", mutates_args=())
    def _mm(x: Tensor, high: Tensor, low: Tensor, inverse: Tensor,
            ht: Tensor, lt: Tensor, it: Tensor, bias: Optional[Tensor]) -> Tensor:
        return _run(x, high, low, inverse, bias)


    @torch.library.custom_op("hotpp::compensated_residual_vjp", mutates_args=())
    def _with_skip(grad: Tensor, ht: Tensor, lt: Tensor, it: Tensor, skip: Tensor) -> Tensor:
        return _run(grad, ht, lt, it, None, skip)


    @_with_skip.register_fake
    def _fake_with_skip(grad, ht, lt, it, skip):
        return torch.empty_like(skip)


    class _ResidualChannel(torch.autograd.Function):
        """Keep the skip branch inside the VJP of the frozen channel transform."""
        @staticmethod
        def forward(ctx, x, high, low, inverse, ht, lt, it, bias):
            ctx.save_for_backward(ht, lt, it)
            return _mm(x, high, low, inverse, ht, lt, it, bias), x

        @staticmethod
        def backward(ctx, grad, skip):
            dx = _with_skip(grad.contiguous(), *ctx.saved_tensors, skip.contiguous())
            return (dx,) + (None,) * 7


    @_mm.register_fake
    def _fake(x, high, low, inverse, ht, lt, it, bias):
        return x.new_empty((x.shape[0], high.shape[0]))


    def _setup(ctx, inputs, output):
        # The VJP is G @ W. No node- or edge-sized activation must be saved.
        ctx.save_for_backward(*inputs[1:7])


    def _backward(ctx, grad):
        high, low, inverse, ht, lt, it = ctx.saved_tensors
        dx = _mm(grad.contiguous(), ht, lt, it, high, low, inverse, None)
        return dx, None, None, None, None, None, None, None


    _mm.register_autograd(_backward, setup_context=_setup)


_WIDTHS = (64, 128, 192, 256)


class _FrozenLinear(nn.Module):
    def __init__(self, weight, bias):
        super().__init__()
        self.register_buffer("weight", weight.detach().clone(memory_format=torch.contiguous_format))
        self.register_buffer("bias", bias.detach().contiguous().clone() if bias is not None else None)
        self.packed = False
        if _mm is None or any(size not in _WIDTHS for size in weight.shape):
            return
        # Unusually scaled or nonfinite model parameters stay on native FP32.
        # This check runs once before graph capture, never for live activations.
        peaks = self.weight.abs()
        if not bool(((peaks == 0) | ((peaks >= 2.**-64) & (peaks <= 2.**64))).all()):
            return
        packed = []
        for suffix, w in (("", self.weight), ("_t", self.weight.t().contiguous())):
            high, low, inverse = _pack(w)
            # A small entry relative to its row can disappear even if all
            # absolute magnitudes are normal. Check both orientations before
            # accepting either, including the transposed matrix used for VJPs.
            restored = (high.float() + low.float() / 1024.) * inverse[:, None]
            if not bool(((restored - w).abs() <= 2.e-6 * w.abs()).all()):
                return
            packed.append((suffix, (high, low, inverse)))
        for suffix, factors in packed:
            for name, value in zip(("high", "low", "inverse"), factors):
                self.register_buffer(name + suffix, value)
        self.packed = True

    def with_residual(self, x):
        return _ResidualChannel.apply(x, self.high, self.low, self.inverse,
                                      self.high_t, self.low_t, self.inverse_t, self.bias)

    def forward(self, x):
        if (x.ndim != 2 or x.shape[1] != self.weight.shape[1] or not x.is_contiguous()
                or x.dtype != torch.float32 or self.weight.dtype != torch.float32
                or self.weight.device != x.device):
            raise ValueError("Expected a contiguous FP32 matrix [M,K] on the weight device")
        if self.packed and (x.is_cuda or _interpret) and x.shape[0] > 0:
            return _mm(x, self.high, self.low, self.inverse,
                       self.high_t, self.low_t, self.inverse_t, self.bias)
        return F.linear(x, self.weight, self.bias)


def build_linear(weight, bias=None):
    """Snapshot an [N,K] FP32 matrix for x @ weight.T + bias and its input VJP.

    Supported tensor-core widths are 64, 128, 192 and 256. Other widths,
    CPU and systems without Triton use the original PyTorch operator.
    """
    if weight.ndim != 2 or weight.dtype != torch.float32 or min(weight.shape) < 1:
        raise ValueError("Expected a nonempty FP32 weight matrix [N,K]")
    if bias is not None and (bias.shape != (weight.shape[0],) or bias.dtype != torch.float32
                             or bias.device != weight.device):
        raise ValueError("Expected FP32 bias [N] on the weight device")
    return _FrozenLinear(weight, bias).eval()
