"""Frozen TensorSilu for channels-last vectors and full 3x3 tensors.

One lane owns an atom/channel pair. The backward pass recomputes the gate
from x. The residual adjoint is the incoming gradient itself.
"""

from contextlib import nullcontext
import os
from typing import Optional

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _check(x, previous, weight, bias):
    if not x.is_cuda and not (x.device.type == "cpu" and os.getenv("TRITON_INTERPRET") == "1"):
        raise ValueError("Fused TensorSilu requires CUDA")
    if x.shape[2:] not in ((3,), (3, 3)) or not 0 < x.numel() < 2**31:
        raise ValueError("Expected a nonempty vector or rank-two tensor fitting int32 indexing")
    for tensor in (x,) if previous is None else (x, previous):
        if (tensor.shape != x.shape or tensor.dtype != torch.float32 or tensor.device != x.device
                or tensor.stride(1) != 1 or not tensor.movedim(1, -1).is_contiguous()):
            raise ValueError("Expected matching channels-last FP32 TensorSilu inputs")
    for p in (weight, bias):
        if (p.shape != (x.shape[1],) or p.dtype != torch.float32 or p.device != x.device
                or not p.is_contiguous() or p.requires_grad):
            raise ValueError("TensorSilu requires frozen, contiguous FP32 weight and bias vectors")


_activate = None
if triton is not None and hasattr(torch.library, "custom_op"):
    @triton.jit
    def _gate(X, RES, W, B, G, OUT, COUNT, C: tl.constexpr, M: tl.constexpr,
              ADD: tl.constexpr, VJP: tl.constexpr, SN: tl.constexpr,
              SC: tl.constexpr, SR: tl.constexpr, SK: tl.constexpr, BLOCK: tl.constexpr):
        ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = ix < COUNT
        n, c = ix // C, ix % C
        base = n * (M * C) + c
        w = tl.load(W + c)
        b = tl.load(B + c)
        norm = tl.full((BLOCK,), 0., tl.float32)
        dot = tl.full((BLOCK,), 0., tl.float32)
        values = ()
        grads = ()
        for i in tl.static_range(M):
            x = tl.load(X + base + i*C, mask, 0.)
            values += (x,)
            norm += x * x
            if VJP:
                # The cotangent can be contiguous, transposed, or broadcast.
                offset = n*SN + c*SC + (i // 3)*SR + (i % 3)*SK
                g = tl.load(G + offset, mask, 0.)
                grads += (g,)
                dot += g * x
        gate = tl.sigmoid(w * norm + b)
        if VJP:
            scale = 2. * w * (dot * gate * (1. - gate))
        for i in tl.static_range(M):
            offset = base + i*C
            if VJP:
                y = gate * grads[i] + scale * values[i]
            else:
                y = gate * values[i]
                if ADD:
                    y += tl.load(RES + offset, mask, 0.)
            tl.store(OUT + offset, y, mask)


    def _run(x, previous, weight, bias, grad=None):
        _check(x, previous, weight, bias)
        n, c = x.shape[:2]
        m = 3 if x.ndim == 3 else 9
        strides = (0, 0, 0, 0)
        if grad is not None:
            if (grad.shape != x.shape or grad.device != x.device or grad.dtype != x.dtype
                    or sum((k-1)*s for k, s in zip(grad.shape, grad.stride())) >= 2**31):
                raise ValueError("Invalid TensorSilu output gradient")
            strides = (grad.stride(0), grad.stride(1), grad.stride(2) if m == 9 else 0,
                       grad.stride(-1))
        out = torch.empty_like(x)
        with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
            _gate[(triton.cdiv(n*c, 256),)](
                x, previous, weight, bias, grad, out, n*c, c, m,
                previous is not None, grad is not None, *strides, 256,
            )
        return out


    @torch.library.custom_op("hotpp::tensor_silu", mutates_args=())
    def _activate(x: Tensor, previous: Optional[Tensor], weight: Tensor, bias: Tensor) -> Tensor:
        return _run(x, previous, weight, bias)


    @_activate.register_fake
    def _fake(x, previous, weight, bias):
        return torch.empty_like(x)


    @torch.library.custom_op("hotpp::tensor_silu_vjp", mutates_args=())
    def _vjp(x: Tensor, weight: Tensor, bias: Tensor, grad: Tensor) -> Tensor:
        return _run(x, None, weight, bias, grad)


    @_vjp.register_fake
    def _fake_vjp(x, weight, bias, grad):
        return torch.empty_like(x)


    def _setup(ctx, inputs, output):
        x, previous, weight, bias = inputs
        ctx.save_for_backward(x, weight, bias)
        ctx.has_residual = previous is not None


    def _backward(ctx, grad):
        return _vjp(*ctx.saved_tensors, grad), grad if ctx.has_residual else None, None, None


    _activate.register_autograd(_backward, setup_context=_setup)


def activate(x, previous, weight, bias):
    """Apply only to TensorSilu's rank 1/2 channel gate with frozen parameters."""
    if _activate is None:
        raise ValueError("Fused TensorSilu requires Triton and torch.library.custom_op")
    return _activate(x, previous, weight, bias)
