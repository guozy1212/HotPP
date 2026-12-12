"""Tiled forward against generic FP64 contractions with the same radial table.

Run with TRITON_INTERPRET=1 on CPU or HOTPP_TEST_CUDA=1 on CUDA.
"""
import os

import pytest
import torch

from hotpp.fused_radial import _reference as radial_reference
from unittests.test_fused_message import _inputs, _reference


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if os.getenv("HOTPP_TEST_CUDA") == "1" and torch.cuda.is_available():
        return "cuda"
    pytest.skip("Enable the Triton interpreter or CUDA tests")


def _csr(i, j, n):
    def adjacency(index):
        counts = torch.bincount(index, minlength=n)
        offsets = torch.nn.functional.pad(counts.cumsum(0), (1, 0))
        return offsets.int(), index.argsort(stable=True).int()
    return i, j, *adjacency(i), *adjacency(j)


@pytest.mark.parametrize("c,k,warps,prefetch,power,start", [
    (16, 1, 1, False, 0, .25),
    (16, 2, 1, True, 0, 0.),
    (32, 4, 1, True, 1, 0.),
    (64, 2, 1, True, 5, 0.),
    (64, 1, 2, True, 0, .125),
    (128, 2, 2, False, 5, 0.),
])
def test_tiled_rows(device, c, k, warps, prefetch, power, start):
    from hotpp.fused_forward import launch

    rng = torch.Generator().manual_seed(744)
    n, e = 5, 50
    x, _ = _inputs(c, n=n, e=e, device=device)
    table = torch.randn(129, 4, 3, c, generator=rng)
    table[:, 1:] /= 128
    table = table.to(device)
    options = (128, 1., power, start)
    d = torch.rand(e, generator=rng)
    d[:5] = torch.tensor([0., .25, .999, 1., 2.])
    d = d.to(device)
    factors = radial_reference(d.double(), table.double(), *options)
    reference_inputs = (*(t.double() for t in x[:3]), *factors, x[-1].double())
    outputs = tuple(torch.empty(shape, device=device)
                    for shape in [(n, 3*c), (n, 3, 4*c), (n, 3, 3, 4*c)])
    # Include 0-, 1-, 2-, 7- and 40-neighbor rows. Change both endpoints
    # at fixed capacity, keeping the same allocated output buffers.
    i = torch.tensor([0]*40 + [1]*7 + [2]*2 + [3], dtype=torch.int32)
    for step in range(2):
        centers = (i[torch.randperm(e, generator=rng)] + step) % n
        sources = torch.randint(n, (e,), generator=rng, dtype=torch.int32)
        edges = tuple(t.to(device) for t in _csr(centers, sources, n))
        expected = _reference(reference_inputs, edges)
        for output in outputs:
            output.fill_(float("nan"))
        launch(*x[:3], d, x[-1], table, *options, *edges, outputs,
               neighbors=k, warps=warps, prefetch=prefetch)
        for got, ref in zip(outputs, expected):
            torch.testing.assert_close(got.double(), ref, rtol=3e-5, atol=5e-5)
            assert (got.double() - ref).norm() <= 2e-6 * ref.norm().clamp_min(1.)


def test_empty_topology(device):
    from hotpp.fused_forward import launch

    x, edges = _inputs(16, n=3, e=0, device=device)
    out = tuple(torch.ones(shape, device=device)
                for shape in ((3, 48), (3, 3, 64), (3, 3, 3, 64)))
    table = torch.zeros(129, 4, 3, 16, device=device)
    launch(*x[:3], x[-1].new_empty(0), x[-1], table, 128, 1., 5, 0., *edges, out)
    assert all(t.count_nonzero() == 0 for t in out)
