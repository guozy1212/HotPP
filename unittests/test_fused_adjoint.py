"""Reference checks for the center-owned table VJP, independent of dispatch."""

import os

import pytest
import torch

from hotpp import fused_adjoint as adj
from hotpp.fused_message import _shapes
from hotpp.fused_radial import _reference as radial
from unittests.test_fused_message import _inputs, _reference as messages


_CPU = adj.triton is not None and os.getenv("TRITON_INTERPRET") == "1"
_CUDA = (not _CPU and adj.triton is not None and os.getenv("HOTPP_TEST_CUDA") == "1"
         and torch.cuda.is_available())


def _case(width, power, start, seed=24, n=7, e=19):
    features, topology = _inputs(width, seed=seed, n=n, e=e)
    rng = torch.Generator().manual_seed(seed)
    table = torch.randn(129, 4, 3, width, generator=rng)
    table[:, 0] *= .25
    table[:, 1:] /= 128
    d = torch.rand(e, generator=rng)
    if e >= 6:
        d[:3] = torch.tensor([0., 1/128, .25])
        d[-3:] = torch.tensor([.999, 1., 2.])
    inputs = (*features[:3], d, features[6])
    gradients = tuple(torch.randn(shape, generator=rng) for shape in _shapes(n, width))
    return inputs, (table, 128, 1., power, start), topology, gradients


def _reference(case):
    inputs, (table, *params), topology, grads = case
    args = tuple(x.double().requires_grad_() for x in inputs)
    factors = radial(args[3], table.double(), *params)
    outputs = messages((*args[:3], *factors, args[4]), topology)
    return torch.autograd.grad(outputs, args, tuple(g.double() for g in grads))


def _to_device(case):
    if not _CUDA:
        return case
    return tuple(tuple(t.cuda() if isinstance(t, torch.Tensor) else t for t in group)
                 for group in case)


def _run(case, outputs):
    inputs, options, topology, grads = case
    adj.launch(*inputs, *options, *topology, grads, outputs)


def _check(case, outputs):
    for value, ref in zip(outputs, _reference(case)):
        got = value.cpu().double()
        torch.testing.assert_close(got, ref, rtol=3e-5, atol=5e-5)
        assert (got - ref).norm() <= 3e-6 * ref.norm().clamp_min(1)
    for value in outputs[3:]:
        assert not torch.count_nonzero(value[-2:])  # cutoff and padding


@pytest.mark.skipif(not (_CPU or _CUDA), reason="set TRITON_INTERPRET=1 or HOTPP_TEST_CUDA=1")
@pytest.mark.parametrize("width,power,start", [(16, 0, 0.), (32, 0, .25), (64, 5, 0.), (128, 1, 0.)])
def test_table_adjoint_all_paths(width, power, start):
    case = _case(width, power, start)
    device = _to_device(case)
    out = tuple(torch.full_like(t, float("nan")) for t in device[0])
    _run(device, out)
    _check(case, out)


@pytest.mark.skipif(not (_CPU or _CUDA), reason="set TRITON_INTERPRET=1 or HOTPP_TEST_CUDA=1")
def test_table_adjoint_dynamic_replay():
    # Reuse the same buffers as coordinates, endpoints, CSR and adjoints change.
    # High source degree also stresses many centers accumulating into one node.
    def dense(seed):
        return _case(64, 5, 0., seed=seed, n=9, e=257)

    device = _to_device(dense(31))
    out = tuple(torch.empty_like(t) for t in device[0])
    if _CUDA:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _run(device, out)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _run(device, out)
    for seed in (43, 79):
        case = dense(seed)
        for old, new in zip(device, case):
            for dest, src in zip(old, new):
                if isinstance(dest, torch.Tensor):
                    dest.copy_(src)
        if _CUDA:
            graph.replay()
        else:
            _run(device, out)
        _check(case, out)


@pytest.mark.skipif(adj.triton is None, reason="optional Triton backend")
def test_empty_adjoint_initializes_all_sources():
    case = _case(64, 5, 0., e=0)
    out = tuple(torch.full_like(t, float("nan")) for t in case[0])
    _run(case, out)
    assert all(not torch.count_nonzero(x) for x in out)
