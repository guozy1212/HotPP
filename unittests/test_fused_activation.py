"""Use TRITON_INTERPRET=1 for CPU checks or HOTPP_TEST_CUDA=1 on an idle GPU."""

import os

import pytest
import torch

from hotpp.fused_activation import _activate, activate
from hotpp.layer.activate import TensorSilu


@pytest.fixture
def device():
    if _activate is None:
        pytest.skip("Triton and torch.library.custom_op are required")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if os.getenv("HOTPP_TEST_CUDA") == "1" and torch.cuda.is_available():
        return "cuda"
    pytest.skip("Use TRITON_INTERPRET=1 or HOTPP_TEST_CUDA=1")


def test_unavailable_cpu_error(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    x = torch.empty(2, 3, 16).movedim(-1, 1)
    with pytest.raises(ValueError, match="requires"):
        activate(x, None, torch.ones(16), torch.zeros(16))


@pytest.mark.parametrize("components,width", [((3,), 16), ((3, 3), 32), ((3, 3), 7)])
@pytest.mark.parametrize("residual", [False, True])
def test_gate_and_first_derivatives(device, components, width, residual):
    rng = torch.Generator().manual_seed(817)

    def draw():
        data = torch.randn((19, *components, width), generator=rng)
        data[0].zero_()
        return data.to(device).movedim(-1, 1).requires_grad_()

    x = draw()
    prev = draw() if residual else None
    inputs = (x, prev) if residual else (x,)
    layer = TensorSilu(width).requires_grad_(False).to(device)
    layer.weights.copy_(torch.linspace(-1., 1., width, device=device))
    layer.bias.copy_(torch.linspace(3., -3., width, device=device))
    ref = layer(x)
    if residual:
        ref = ref + prev
    run = activate
    if width == 32 and residual:
        run = torch.compile(activate, fullgraph=True, backend="aot_eager" if device == "cpu" else "inductor")
    y = run(x, prev, layer.weights, layer.bias)
    assert y.stride() == x.stride()
    torch.testing.assert_close(y, ref, rtol=2e-5, atol=2e-6)
    g = draw().detach()
    for grad in (g, g.contiguous(), g.new_ones(()).expand_as(g)):
        actual = torch.autograd.grad(y, inputs, grad, retain_graph=True)
        expected = torch.autograd.grad(ref, inputs, grad, retain_graph=True)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)
        if residual:
            assert torch.equal(actual[1], grad)


def test_reject_unsupported_activation_inputs(device):
    x = torch.zeros(2, 3, 16, device=device).movedim(-1, 1)
    w = torch.ones(16, device=device)
    with pytest.raises(ValueError, match="channels-last"):
        activate(x.contiguous(), None, w, w)
    with pytest.raises(ValueError, match="channels-last"):
        activate(x, x[:1], w, w)
    with pytest.raises(ValueError, match="frozen"):
        activate(x, None, w.clone().requires_grad_(), w)
    with pytest.raises(ValueError, match="rank-two"):
        activate(x[:, :, 0], None, w, w)
