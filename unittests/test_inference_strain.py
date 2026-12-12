"""Single-structure strain gradients and live Flash padding on periodic cells."""
import os

import numpy as np
import pytest
import torch
from ase import Atoms

from hotpp.inference import PreparedInference, _prepare_strained_geometry
from hotpp.utils import add_scaling
from unittests.test_fused_trajectory import _model, _predict
from unittests.test_inference import batch, environment, fresh


@pytest.mark.parametrize("structures,edges", [(1, 0), (1, 13), (2, 13)])
def test_strain_values_and_arbitrary_pullback(structures, edges):
    rng = torch.Generator().manual_seed(629)
    def noise(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    data = dict(coordinate=noise(7, 3), cell=noise(structures, 3, 3),
                offset=noise(edges, 3), scaling=noise(structures, 3, 3),
                batch=torch.arange(7) % structures, idx_i=torch.arange(edges) % 7)
    names = ("coordinate", "cell", "offset")
    upstream = tuple(noise(*data[k].shape) for k in names)

    def evaluate(transform):
        inputs = fresh(data)
        leaves = tuple(inputs[k].requires_grad_() for k in (*names, "scaling"))
        transform(inputs)
        values = tuple(inputs[k] for k in names)
        transform(inputs)
        assert inputs["has_add_scaling"] and all(inputs[k] is v for k, v in zip(names, values))
        return values, torch.autograd.grad(values, leaves, grad_outputs=upstream)

    torch.testing.assert_close(evaluate(_prepare_strained_geometry), evaluate(add_scaling),
                               atol=1e-12, rtol=1e-12)


def _frame(row, isolated):
    strain = torch.eye(3, dtype=torch.float64)
    strain[0] = strain.new_tensor(row)
    pos = np.array([[.5, 2., 2.], [22.1, 2.2, 2.1], [1.3, 3.8, 2.8], [.3, 1.7, 3.]])
    if isolated:
        pos[-1, 1] = 9.
    cell = np.diag([24., 17., 16.])
    # Determine neighbors and volume in the physical cell. Both models
    # receive the unstrained geometry so each applies the deformation once.
    data = batch(Atoms(numbers=[7, 31, 7, 31], positions=pos @ strain.numpy(),
                       cell=cell @ strain.numpy(), pbc=True))
    data.update(coordinate=torch.from_numpy(pos), cell=torch.from_numpy(cell)[None],
                scaling=strain[None], offset=data["offset"] @ torch.linalg.inv(strain))
    return data


@pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="explicit GPU opt-in")
@pytest.mark.parametrize("staged", [False, True])
def test_flash_padding_after_full_capture(staged, request):
    before = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(before))
    torch.set_float32_matmul_precision("highest")
    reference = _model(16)
    runtime = PreparedInference(reference.cuda(), backend="flash", compile_model=False,
                                properties=("energy", "forces", "virial", "stress"),
                                capacity_multiple=1, capacity_factor=1., staged_inputs=staged,
                                static_input_keys=("scaling",) if staged else ())
    reference = reference.cpu().double()
    strong = (.25, .17, .1)
    for row, isolated in [((1., 0., 0.), False), ((.54, .21, -.13), True),
                          (strong, True), ((1., 0., 0.), False)]:
        frame = _frame(strong if staged else row, isolated)
        edges = len(frame["idx_i"])
        assert edges == (6 if isolated else 12) and frame["offset"].abs().max() > 0
        expected = _predict(reference, frame)
        device = {k: (v.float() if v.is_floating_point() else v).cuda() for k, v in frame.items()}
        actual = runtime(device)
        assert runtime.capacity == 12 and runtime.captures == 1
        for prop, target in expected.items():
            torch.testing.assert_close(actual[prop+"_p"].cpu().double(), target, atol=1e-4, rtol=1e-5)
        if isolated:
            graph = runtime.graph.inputs
            assert torch.equal(graph["idx_i"][edges:], graph["idx_j"][edges:])
            length = (graph["offset"][edges:] @ graph["scaling"][0]).norm(dim=1)
            torch.testing.assert_close(length, length.new_full((6,), runtime.cutoff+1))
