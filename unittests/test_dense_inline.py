"""GPU regressions for the dense inline inference schedules."""

import copy
import os

import numpy as np
import pytest
import torch

from hotpp.inference import PreparedInference
from unittests.test_fused_trajectory import _model
from unittests.test_inference import batch, environment, fresh


pytestmark = pytest.mark.skipif(
    os.getenv("HOTPP_TEST_CUDA") != "1" or not torch.cuda.is_available(),
    reason="GPU opt-in",
)


def test_compensated_residual_channel_vjp():
    from hotpp.fused_linear import build_linear

    gen = torch.Generator().manual_seed(510)
    x = torch.randn(4101, 64, generator=gen).cuda().requires_grad_()
    layer = build_linear(torch.randn(64, 64, generator=gen).cuda())
    assert layer.packed
    g = torch.randn_like(x)
    residual = torch.randn_like(x)
    expected = torch.autograd.grad(layer(x), x, g)[0] + residual
    y, skip = layer.with_residual(x)
    torch.testing.assert_close(y, layer(x), atol=0, rtol=0)
    torch.testing.assert_close(skip, x, atol=0, rtol=0)
    actual = torch.autograd.grad((y, skip), x, (g, residual))[0]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_inline_topology_keeps_self_images_and_original_edge_numbers():
    from hotpp.fused_topology import _inline_topology

    # A pair can have multiple active and inactive images at the same time.
    i = torch.tensor([0, 0, 1, 0, 0, 2], device="cuda")
    j = torch.tensor([0, 1, 2, 1, 1, 2], device="cuda")
    d = torch.tensor([1., 2., 5., 2.1, 3., 4.], device="cuda")
    for distances, active in [(d, [0, 1, 3]), (d + 5., []), (d.flip(0), [2, 4, 5])]:
        ii, jj, ip, io, jp, jo = _inline_topology(i, j, 3, distances, 3.)
        for index, ptr, order in ((ii, ip, io), (jj, jp, jo)):
            assert ptr[-1].item() == len(active)
            for atom in range(3):
                got = order[ptr[atom].item():ptr[atom+1].item()].tolist()
                assert sorted(got) == [e for e in active if index[e].item() == atom]


@pytest.mark.parametrize("backend,n", [("flash", 96), ("native_cuda", 96),
                                       ("flash", 800), ("native_cuda", 800)])
def test_dense_replay_toggles_all_edges(backend, n, request):
    from ase import Atoms

    before = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(before))
    torch.set_float32_matmul_precision("highest")
    rng = np.random.default_rng(154)
    shape = (4, 4, 6) if n == 96 else (10, 10, 8)
    xyz = np.indices(shape).reshape(3, -1).T * 2.5
    atoms = Atoms(numbers=rng.choice([7, 31], n), positions=xyz, pbc=True,
                  cell=np.diag(shape) * 2.5)
    atoms.positions += rng.normal(0., .03, xyz.shape)
    inputs = batch(atoms, device="cuda")
    model = _model(64).cuda()
    oracle = copy.deepcopy(model).double()
    props = ["energy", "forces", "virial"]
    runtime = PreparedInference(model, backend=backend, radial_table="inline",
                                compensated=backend == "flash", compile_model=False,
                                staged_inputs=True, static_input_keys=("scaling",),
                                capacity_factor=1.3, properties=props)
    assert inputs["idx_i"].numel()*1.3 >= 24*n
    # Keep the shapes fixed while changing the actual cutoff mask. Reuse
    # graph buffers after every physical edge temporarily leaves the cutoff.
    for shift in (0., 100., 0.):
        frame = fresh(inputs)
        if shift:
            frame["offset"] = frame["offset"] + shift
        reference = {k: v.double() if v.is_floating_point() else v for k, v in fresh(frame).items()}
        expected = oracle(reference, props, False)
        result = runtime(frame)
        for k in props:
            delta = (result[k+"_p"].double() - expected[k+"_p"].detach()).abs().max()
            if k != "forces":
                delta /= n
            assert delta.item() < (1.e-4 if k == "energy" else 1.e-3), (k, delta)
    assert runtime.captures == 1
