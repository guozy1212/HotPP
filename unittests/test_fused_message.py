"""Packed message and first derivative checks against generic HotPP.

Set TRITON_INTERPRET=1 before importing Triton for CPU kernel checks.
Set HOTPP_TEST_CUDA=1 instead to exercise real CUDA, compilation and replay.
"""
import os

import pytest
import torch

from hotpp import fused_message as fm
from hotpp.utils import _aggregate_new


_interpreter = fm.is_available() and os.environ.get("TRITON_INTERPRET") == "1"
_cuda = (
    not _interpreter and fm.is_available() and os.environ.get("HOTPP_TEST_CUDA") == "1"
    and torch.cuda.is_available()
)


def _inputs(c, seed=301, n=7, e=29, device="cpu"):
    rng = torch.Generator().manual_seed(seed)
    # Unsorted, directed, with repeated pairs and isolated nodes.
    i = torch.randint(n - 1, (e,), generator=rng, dtype=torch.int32)
    j = torch.randint(n - 2, (e,), generator=rng, dtype=torch.int32)
    i[-2:] = j[-2:] = 0

    def csr(nodes):
        counts = torch.bincount(nodes, minlength=n)
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
        return offsets.int(), nodes.argsort(stable=True).int()

    x = [torch.randn(n, *([3] * rank), c, generator=rng) for rank in range(3)]
    f = [torch.randn(e, c, generator=rng) for _ in range(3)]
    for factor in f:
        factor[-2:] = 0.0  # self-edge padding
    u = torch.nn.functional.normalize(torch.randn(e, 3, generator=rng), dim=1)
    features = tuple(t.to(device) for t in (*x, *f, u))
    edges = tuple(t.to(device) for t in (i, j, *csr(i), *csr(j)))
    return features, edges


def _reference(features, edges):
    x0, x1, x2, f0, f1, f2, u = features
    i, j = edges[:2]
    n, c = x0.shape
    radial = (f0, f1[..., None] * u[:, None, :],
              f2[..., None, None] * (u[:, :, None] * u[:, None, :])[:, None])
    groups = [[], [], []]
    for a, x in enumerate((x0, x1, x2)):
        for b, y in enumerate(radial):
            for rank in range(abs(a - b), min(a + b, 2) + 1, 2):
                term = _aggregate_new(x[j].movedim(-1, 1), y, a, b, rank)
                out = term.new_zeros((n, c, *([3] * rank))).index_add(0, i, term)
                groups[rank].append(out.movedim(1, -1))
    return tuple(torch.cat(group, dim=-1) for group in groups)


def _interpreted(features, edges, grad):
    """Run the same Triton programs on CPU without a CUDA runtime."""
    n, c = features[0].shape
    i, j, ip, io, jp, jo = edges
    out = tuple(torch.empty_like(t) for t in grad)
    dx = tuple(torch.empty_like(t) for t in features)
    fm._forward[(n,)](*features, j, ip, io, *out, n, len(i), c)
    fm._backward[(n,)](*features, i, jp, jo, *grad, *dx, n, len(i), c)
    return out, dx


def _run(features, edges, grad, op):
    args = tuple(t.detach().requires_grad_() for t in features)
    out = op(*args, *edges)
    return out, torch.autograd.grad(out, args, grad)


def _compare(features, edges, grad, actual, table_args=None):
    args = tuple(t.double().requires_grad_() for t in features)
    if table_args is None:
        ref = _reference(args, edges)
    else:
        from hotpp.fused_radial import _reference as radial_reference
        table, *options = table_args
        factors = radial_reference(args[3], table.double(), *options)
        ref = _reference((*args[:3], *factors, args[4]), edges)
    dx = torch.autograd.grad(ref, args, tuple(t.double() for t in grad))
    for outputs, expected in zip(actual, (ref, dx)):
        assert len(outputs) == len(expected)
        for value, target in zip(outputs, expected):
            torch.testing.assert_close(value.double(), target, rtol=3e-5, atol=5e-5)
            err = (value.double() - target).norm()
            assert err <= 2e-6 * target.norm().clamp_min(1)


def test_channel_and_layout_checks():
    assert all(fm.supports_channels(c) for c in (16, 32, 64, 128))
    assert not any(fm.supports_channels(c) for c in (0, 8, 24, 48, 256))
    x, edges = _inputs(32)
    with pytest.raises(ValueError, match="CUDA"):
        fm._check_layout(*x, *edges)
    with pytest.raises(ValueError, match="x2"):
        fm._check_layout(x[0], x[1], x[2].transpose(1, 2), *x[3:], *edges)
    with pytest.raises(ValueError, match="f0"):
        fm._check_layout(*x[:3], x[3].double(), *x[4:], *edges)
    for idx, name in enumerate(("i", "j", "ip", "io", "jp", "jo")):
        with pytest.raises(ValueError, match=f"{name} must be"):
            fm._check_layout(*x, *edges[:idx], edges[idx].long(), *edges[idx + 1:])
        with pytest.raises(ValueError):
            fm._check_layout(*x, *edges[:idx], edges[idx][:-1], *edges[idx + 1:])


@pytest.mark.skipif(not fm.is_available(), reason="Requires Triton and torch.library.custom_op")
def test_meta_shapes_and_autograd():
    x, edges = _inputs(16, device="meta")
    grad = tuple(torch.empty(shape, device="meta") for shape in fm._shapes(7, 16))
    out, dx = _run(x, edges, grad, fm.message)
    assert [t.shape for t in out] == [(7, 48), (7, 3, 64), (7, 3, 3, 64)]
    assert [t.shape for t in dx] == [t.shape for t in x]
    table = torch.empty(129, 4, 3, 16, device="meta")
    inputs = (*x[:3], torch.empty(29, device="meta"), x[-1])
    out, dx = _run(inputs, (table, 128, 1., 3, 0., *edges), grad, fm.table_message)
    assert [t.shape for t in out] == [(7, 48), (7, 3, 64), (7, 3, 3, 64)]
    assert [t.shape for t in dx] == [t.shape for t in inputs]


@pytest.mark.skipif(not (_interpreter or _cuda), reason="Enable interpreter or GPU checks")
@pytest.mark.parametrize("channels", [16, 32, 64, 128])
def test_message_paths_and_gradients(channels):
    x, edges = _inputs(channels, device="cuda" if _cuda else "cpu")
    rng = torch.Generator().manual_seed(512)
    grad = tuple(torch.randn(shape, generator=rng).to(x[0].device) for shape in fm._shapes(7, channels))
    result = _interpreted(x, edges, grad) if _interpreter else _run(x, edges, grad, fm.message)
    _compare(x, edges, grad, result)


@pytest.mark.skipif(not (_interpreter or _cuda), reason="Enable interpreter or GPU checks")
@pytest.mark.parametrize("channels,power,start", [(16, 0, 0.), (32, 0, .25), (64, 5, 0.), (128, 1, 0.)])
def test_table_message_joint_distance_and_direction_gradients(channels, power, start):
    """No explicit [edges,channels] factors or cotangents in the tested path."""
    device = "cuda" if _cuda else "cpu"
    n, e, scale, cutoff = 7, 19, 128, 1.
    x, edges = _inputs(channels, n=n, e=e, device=device)
    rng = torch.Generator().manual_seed(391)
    table = torch.randn(scale + 1, 4, 3, channels, generator=rng)
    table[:, 0] *= .25
    table[:, 1:] /= scale
    table = table.to(device)
    options = (scale, cutoff, power, start)
    d = torch.rand(e, generator=rng)
    d[:3] = torch.tensor([0., 1. / scale, .25])
    d[-3:] = torch.tensor([.999, cutoff, cutoff + 1])
    features = (*x[:3], d.to(device), x[-1])
    grad = tuple(torch.randn(shape, generator=rng).to(device) for shape in fm._shapes(n, channels))
    if _interpreter:
        i, j, ip, io, jp, jo = edges
        out = tuple(torch.empty_like(t) for t in grad)
        dx = tuple(torch.empty_like(t) for t in features)
        src = (*features[:3], None, None, None, features[-1])
        fm._forward[(n,)](*src, j, ip, io, *out, n, e, channels,
                          d, table, table.shape[0] - 1, *options)
        fm._backward[(n,)](*src, i, jp, jo, *grad, *dx[:3], None, None, None, dx[4],
                           n, e, channels, d, table, dx[3], table.shape[0] - 1, *options)
        result = out, dx
    else:
        result = _run(features, (table, *options, *edges), grad, fm.table_message)
    _compare(features, edges, grad, result, (table, *options))
    for g in result[1][-2:]:
        assert torch.count_nonzero(g[-2:]) == 0


@pytest.mark.skipif(not _cuda, reason="Enable GPU checks")
@pytest.mark.parametrize("edges", [0, 513])
def test_cuda_empty_and_dense_graphs(edges):
    x, topology = _inputs(32, e=edges, device="cuda")
    grad = tuple(torch.randn(shape, device="cuda") for shape in fm._shapes(7, 32))
    _compare(x, topology, grad, _run(x, topology, grad, fm.message))


@pytest.mark.skipif(not _cuda, reason="Enable GPU checks")
def test_compiled_cuda_graph_reloads_both_adjacencies():
    x, edges = _inputs(32, device="cuda")
    grad = tuple(torch.randn(shape, device="cuda") for shape in fm._shapes(7, 32))
    op = torch.compile(fm.message, fullgraph=True, dynamic=False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _run(x, edges, grad, op)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = _run(x, edges, grad, op)
    for seed in (777, 102, 301):
        _, updated = _inputs(32, seed=seed, device="cuda")
        for dest, src in zip(edges, updated):
            dest.copy_(src)
        graph.replay()
        _compare(x, edges, grad, result)
