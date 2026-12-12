"""TRITON_INTERPRET=1 runs the compensated kernel on CPU without a GPU."""

import os

import pytest
import torch
from torch.nn import functional as F

from hotpp.fused_linear import _interpret, _mm, _pack, build_linear


def test_frozen_fallback_and_contract():
    x = torch.randn(13, 9, requires_grad=True)
    w = torch.randn(9, 15).t().requires_grad_()
    b = torch.randn(15, requires_grad=True)
    layer = build_linear(w, b)
    assert not layer.packed and not list(layer.parameters())
    y = layer(x)
    assert y.is_contiguous()
    torch.testing.assert_close(y, F.linear(x, w, b))
    y.sum().backward()
    assert w.grad is None and b.grad is None
    torch.testing.assert_close(x.grad, w.sum(0).expand_as(x))
    with pytest.raises(ValueError):
        build_linear(w.double())
    with pytest.raises(ValueError):
        build_linear(w, b[:3])
    with pytest.raises(ValueError):
        layer(torch.zeros(9, 2).t())
    with pytest.raises(ValueError):
        layer(x.double())
    assert not build_linear(torch.full((64, 64), 1e34)).packed


@pytest.mark.parametrize("transpose", [False, True])
def test_skewed_weight_range_uses_fp32(transpose):
    w = torch.zeros(64, 64)
    w[0, :2] = torch.tensor([1., 2.**-48])
    if transpose:
        w = w.T
    layer = build_linear(w)
    assert not layer.packed
    x = torch.zeros(1, 64, requires_grad=True)
    x.detach()[0, 0 if transpose else 1] = 2.**48
    y = layer(x)
    assert y[0, 1 if transpose else 0] == 1.
    torch.testing.assert_close(y, F.linear(x, w), rtol=0, atol=0)


def test_split_weights():
    w = torch.randn(64, 256, generator=torch.Generator().manual_seed(33))
    w *= torch.logspace(-15, 15, 64)[:, None]
    w[0].zero_()
    h, l, inverse = _pack(w)
    assert torch.isfinite(h).all() and torch.isfinite(l).all()
    restored = (h.double() + l.double()/1024.) * inverse[:, None]
    torch.testing.assert_close(restored, w.double(), rtol=3e-7, atol=0.)


@pytest.fixture
def device():
    if _mm is None:
        pytest.skip("Triton not installed")
    if _interpret:
        return "cpu"
    if os.getenv("HOTPP_TEST_CUDA") == "1" and torch.cuda.is_available():
        return "cuda"
    pytest.skip("Set TRITON_INTERPRET=1 or HOTPP_TEST_CUDA=1")


@pytest.mark.parametrize("m,k,n,bias", [
    (1,64,64,False), (65,64,192,False), (72,192,64,True),
    (79,64,256,True), (64,256,64,False), (9,128,128,False),
])
def test_input_vjp_and_projection(device, m, k, n, bias):
    rng = torch.Generator().manual_seed(581)
    x = torch.randn(m, k, generator=rng).to(device).requires_grad_()
    w = (torch.randn(n, k, generator=rng) / k**0.5).to(device)
    b = torch.randn(n, generator=rng).to(device) if bias else None
    layer = build_linear(w, b)
    assert layer.packed
    if k == 192:
        layer = torch.compile(layer, backend="aot_eager" if device == "cpu" else "inductor",
                              fullgraph=True)
    y = layer(x)
    g = torch.randn(n, m, generator=rng).to(device).t()
    grad, = torch.autograd.grad(y, x, g)
    expected = F.linear(x.double(), w.double(), b.double() if bias else None)
    assert grad.is_contiguous() and y.is_contiguous()
    torch.testing.assert_close(y.double(), expected, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(grad.double(), g.double() @ w.double(), rtol=2e-6, atol=2e-6)


def test_large_small_and_zero_input_rows(device):
    w = torch.eye(64, device=device)
    layer = build_linear(w)
    levels = torch.tensor([0., 1.e-28, 1.e-12, .005, 1., 70000., 1.e12, 1.e28], device=device)
    x = (levels[:, None] * torch.linspace(-1., 1., 64, device=device)).requires_grad_()
    y = layer(x)
    grad, = torch.autograd.grad(y, x, x.detach())
    for result in (y, grad):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, x, rtol=3e-7, atol=0.)
