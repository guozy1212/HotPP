"""Quadrupole PME against an independent reciprocal sum and eager autograd."""
import copy
import os

import pytest
import torch

from hotpp.inference import PreparedInference
from hotpp.long_range_inference import PreparedPME
from hotpp.loss import Loss
from hotpp.model import DifferentiablePME
from hotpp.model.pme import InterpolationMethod
from hotpp.model.quadrupole import hessian_weights
from hotpp.training import TrainingRuntime
from unittests.test_long_range import batch, build, environment, fresh, reciprocal_inputs
from unittests.test_pme_audit import full_reciprocal
from unittests.test_training_pme_element import _batch


CDQ = ("charge", "dipole", "quadrupole")


def test_stencil_hessian_matches_two_autograd_derivatives():
    offsets = torch.linspace(-.49, .49, 15, dtype=torch.float64).reshape(5, 3).requires_grad_()
    weights, _ = InterpolationMethod("PME", 7)._compute_1d_weights(offsets, 0)
    for weight, hess in zip(weights, hessian_weights(offsets, 7)):
        grad = torch.autograd.grad(weight.sum(), offsets, create_graph=True)[0]
        ref = torch.autograd.grad(grad.sum(), offsets, retain_graph=True)[0]
        torch.testing.assert_close(hess, ref, atol=1e-13, rtol=1e-13)


def moments():
    data = reciprocal_inputs(CDQ)
    Q = torch.randn(4, 3, 3, dtype=torch.float64) * .2
    trace = Q.diagonal(dim1=-2, dim2=-1).sum(-1)
    data["quadrupole_p"] = (Q - trace[:, None, None] * torch.eye(3) / 3).requires_grad_()
    return data


def test_cdq_direct_reciprocal_and_derivatives():
    data = moments()
    solver = DifferentiablePME(.28, .65, interpolation_order=7, self_interaction=True,
                               explicit_grid_size=(56, 57, 60)).double()
    ref = full_reciprocal(data, solver.alpha, solver.norm_factor)
    result = solver(data).sum()
    torch.testing.assert_close(result, ref, atol=2e-8, rtol=1e-6)
    inputs = (data["coordinate"], data["cell"], data["quadrupole_p"])
    for got, expected in zip(torch.autograd.grad(result, inputs), torch.autograd.grad(ref, inputs)):
        torch.testing.assert_close(got, expected, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("self_interaction", [False, True])
def test_prepared_cdq(optimized, self_interaction):
    data = moments()
    solver = DifferentiablePME(.28, .65, interpolation_order=7, self_interaction=self_interaction,
                               explicit_grid_size=(23, 24, 25)).double()
    prepared = PreparedPME(copy.deepcopy(solver), data["cell"][0].detach(), True, optimized)
    ref, result = solver(data), prepared(data)
    torch.testing.assert_close(result, ref, atol=1e-12, rtol=1e-10)
    inputs = (data["coordinate"], data["cell"], data["quadrupole_p"])
    for got, expected in zip(torch.autograd.grad(result.sum(), inputs), torch.autograd.grad(ref.sum(), inputs)):
        torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-9)


@pytest.mark.parametrize("mode", ["layout", "functional"])
def test_grouped_cdq_force_loss_gradients(mode):
    props = ["energy", "forces", "virial", "stress"]
    loss = Loss({key: 1. for key in props})
    model = build("pme", CDQ)
    solver = model.models["main"].lr_model
    solver.explicit_grid_size = None
    solver.grid_space.fill_(.7)
    reference = copy.deepcopy(model)
    rt = TrainingRuntime(model, props, loss, mode=mode, long_range=True)
    data = _batch(props, False)
    truth = reference(fresh(data), props, True)
    Q = truth["quadrupole_p"]
    assert Q.abs().max() > 0
    assert Q.diagonal(dim1=-2, dim2=-1).sum(-1).abs().max() < 1e-12
    loss.get_loss(truth).backward()
    actual, _ = rt(data)
    actual.backward()
    for key in props:
        torch.testing.assert_close(rt.last_predictions[key + "_p"], truth[key + "_p"], atol=1e-10, rtol=1e-8)
    assert len(rt.long_range[0].plan[1]) == 2
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, atol=1e-10, rtol=1e-8)


def test_cdq_rejects_unsupported_paths():
    with pytest.raises(ValueError, match="both charge and dipole"):
        build("ewald", ("dipole", "quadrupole"))
    with pytest.raises(ValueError, match="both charge and dipole"):
        build("pme", ("charge", "quadrupole"))
    with pytest.raises(ValueError, match="interpolation_order"):
        hessian_weights(torch.zeros(1), 4)


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in CUDA test")
@pytest.mark.parametrize("method", ["pme", "ewald"])
def test_cdq_replay(method):
    model = build(method, CDQ).cuda().eval().requires_grad_(False)
    model.register_buffer("cutoff", torch.tensor(3.6, device="cuda"))
    engine = PreparedInference(model, compile_model=False, staged_inputs=True,
                               static_input_keys=("cell", "scaling"))
    data = {k: v.cuda() for k, v in batch().items() if not k.endswith(("_t", "_weight"))}
    for _ in range(2):
        data["coordinate"][0, 1] += .02
        ref = model(fresh(data), ["energy", "forces"], False)
        result = engine(data)
        for key in ("energy_p", "forces_p"):
            torch.testing.assert_close(result[key], ref[key], atol=1e-9, rtol=1e-8)
    assert engine.captures == 1
