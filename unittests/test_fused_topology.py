"""Use HOTPP_TEST_CUDA=1 for GPU tests or TRITON_INTERPRET=1 for CPU kernels."""

import os

import pytest
import torch

from hotpp.fused_topology import build_topology


_CUDA = os.getenv("HOTPP_TEST_CUDA") == "1" and torch.cuda.is_available()
_GPU = pytest.mark.skipif(not _CUDA, reason="set HOTPP_TEST_CUDA=1 on CUDA")


def _check(result, src_i, src_j, n):
    i, j, ip, io, jp, jo = result
    for value in result:
        assert value.dtype == torch.int32 and value.is_contiguous()
        assert value.device == src_i.device
    for src, idx, ptr, order in ((src_i, i, ip, io), (src_j, j, jp, jo)):
        assert torch.equal(idx.cpu().long(), src.cpu().long())
        edges = src.numel()
        assert order.shape == (edges,) and ptr.shape == (n + 1,)
        order, ptr = order.cpu().long(), ptr.cpu().long()
        # Atomic slot assignment may permute the edges *within* each row.
        assert torch.equal(order.sort().values, torch.arange(edges))
        assert ptr[0] == 0 and ptr[-1] == edges
        assert (ptr.diff() >= 0).all()
        rows = torch.repeat_interleave(torch.arange(n), ptr.diff())
        assert torch.equal(src.cpu().long()[order], rows)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_GPU)])
@pytest.mark.parametrize("n,e", [(0, 0), (7, 0), (1, 1), (3, 2), (11, 257),
                                 (1, 4099), (13824, 122368)])
def test_dual_csr(device, n, e):
    gen = torch.Generator().manual_seed(128)
    # Unsorted, strided inputs with duplicates, empty rows and padding.
    pairs = torch.randint(max(n - 1, 1), (e, 2), generator=gen)
    pairs[e - min(e // 3, 7):] = max(n - 1, 0)
    i, j = pairs.to(device)[:, 0], pairs.int().to(device)[:, 1]
    _check(build_topology(i, j, n), i, j, n)


@pytest.mark.parametrize("a,b", [(-1, 0), (1, 4), (2**32, 1), (3, -(2**32))])
def test_out_of_range_rejected_before_narrowing(a, b):
    with pytest.raises(IndexError, match="edge endpoint"):
        build_topology(torch.tensor([a]), torch.tensor([b]), 4)


def test_metadata_and_input_ownership():
    x = torch.tensor([1, 0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="matching shape"):
        build_topology(x, x[:1], 2)
    with pytest.raises(ValueError, match="matching shape"):
        build_topology(x[:, None], x[:, None], 2)
    with pytest.raises(TypeError, match="int32 or int64"):
        build_topology(x.float(), x, 2)
    with pytest.raises(ValueError, match="int32"):
        build_topology(x, x, 2**31)
    with pytest.raises(ValueError, match="at least one"):
        build_topology(x, x, 0)
    topology = build_topology(x, x, 2)
    before = x.clone()
    x.zero_()
    _check(topology, before, before, 2)


def test_compile_and_same_shape_replacement():
    fn = torch.compile(build_topology, backend="eager", fullgraph=True)
    i = torch.tensor([3, 0, 3, 1, 0])
    j = torch.tensor([1, 2, 1, 0, 1])
    _check(fn(i, j, 4), i, j, 4)
    i.fill_(2)
    j.copy_(torch.arange(5) % 4)
    _check(fn(i, j, 4), i, j, 4)


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1",
                    reason="requires Triton CPU interpreter")
def test_kernel_bounds_without_poisoning_a_cuda_context():
    pytest.importorskip("triton")
    from hotpp.fused_topology import _cuda_topology

    for n, e in ((1, 1), (7, 255), (11, 256), (31, 257), (1024, 4097)):
        edge = torch.arange(e)
        i = (edge * 5 + 11) % n
        j = ((edge * 3 + 7) % n).int()
        _check(_cuda_topology(i, j, n), i, j, n)
    for a, b in ((-1, 0), (1, 5), (2**32, 1), (3, -(2**32))):
        with pytest.raises(RuntimeError, match="edge endpoint"):
            _cuda_topology(torch.tensor([0, a]), torch.tensor([1, b]), 5)


@_GPU
@pytest.mark.parametrize("compiled", [False, True])
def test_graph_replay_rebuilds_both_orders(compiled):
    fn = torch.compile(build_topology, fullgraph=True) if compiled else build_topology
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        i = torch.arange(517, device="cuda") % 17
        j = (i.int() * 3) % 17
        for _ in range(3):
            fn(i, j, 17)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn(i, j, 17)
        for iteration in range(4):
            if iteration == 1:
                i.fill_(16)
                j.zero_()
            elif iteration > 1:
                i.random_(0, 17)
                j.random_(0, 17)
            graph.replay()
            _check(result, i, j, 17)
