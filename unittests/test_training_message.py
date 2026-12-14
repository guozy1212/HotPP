"""Flash training messages and mixed derivatives against FP64 PyTorch."""
import pytest
import torch

from hotpp.training_flash import message
from unittests.test_fused_message import _cuda, _inputs, _reference


def _derivatives(start, features, topology, flash):
    rng = torch.Generator().manual_seed(922)

    def direction(t):
        return torch.randn(t.shape, generator=rng, dtype=torch.float32).to(t)

    values = tuple((t.float().cuda() if flash else t.double()).requires_grad_()
                   for t in features)
    x = values[:1] if start else values[:3]
    args = (*x, *values[3:])
    if flash:
        out = message(start, x, values[3:6], values[6], tuple(t.cuda() for t in topology))
    else:
        out = _reference(values, topology)
        if start:
            # In each output rank the first path comes from scalar features.
            out = tuple(y[..., :x[0].size(1)] for y in out)
    if start is False:
        out = out[:1]

    # Differentiate w.r.t. both inputs and the incoming output gradients.
    g = tuple(direction(y).requires_grad_() for y in out)
    first = torch.autograd.grad(out, args, g, create_graph=True)
    second = torch.autograd.grad(first, args + g, tuple(direction(t) for t in first))
    return (*out, *first, *second)


@pytest.mark.skipif(not _cuda, reason="Set HOTPP_TEST_CUDA=1 for Flash training checks")
@pytest.mark.parametrize("start", [True, None, False], ids=["first", "body", "end"])
@pytest.mark.parametrize("width,edges", [(16, 13), (64, 29), (128, 17), (32, 0)])
def test_training_message_mixed_derivatives(start, width, edges):
    features, topology = _inputs(width, e=edges)
    expected = _derivatives(start, features, topology, False)
    actual = _derivatives(start, features, topology, True)
    torch.testing.assert_close(tuple(t.detach().cpu().double() for t in actual),
                               expected, rtol=3e-5, atol=1e-4)
