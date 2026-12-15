"""Numerical and replay contracts for long-range inference."""
import copy
import os

import pytest
import torch

from hotpp.entrypoints.train import get_model
from hotpp.inference import PreparedInference, _make_inference_variant, _StaticEnergyModel
from hotpp.long_range_inference import prepare_long_range
from hotpp.model import Ewald, DifferentiablePME
from unittests.test_long_range import environment, configuration, batch, fresh, reciprocal_inputs


def build(method, targets=("charge", "dipole")):
    p = configuration(method, targets)
    p["Model"].update(tensorReadout="dpa4c", nEmbedding=16, nHidden=16)
    p["Model"]["RadialLayer"]["nHidden"] = [16, 16]
    model = get_model(p, [7, 31], 0., [-2., -3.], 1., 4.).double()
    model.register_buffer("cutoff", torch.tensor(3.6, dtype=torch.float64))
    model.register_buffer("all_elements", torch.tensor([7, 31]))
    if method == "pme":
        model.models["main"].lr_model.explicit_grid_size = (24, 25, 27)
    return model


@pytest.mark.parametrize("method", ["ewald", "pme"])
@pytest.mark.parametrize("targets", [("charge",), ("dipole",), ("charge", "dipole")])
@pytest.mark.parametrize("optimized", [False, True])
def test_prepared_kernel_energy_and_derivatives(method, targets, optimized):
    data = reciprocal_inputs(targets)
    source = (Ewald(dl=.9, sigma=1.1) if method == "ewald" else
              DifferentiablePME(.28, [.65], interpolation_order=7,
                                explicit_grid_size=(24, 25, 27))).double()
    source.self_interaction = True
    expected = source(data)
    expected_grad = torch.autograd.grad(expected.sum(), (data["coordinate"], data["cell"]))
    for strain in (False, True):
        runtime = prepare_long_range(copy.deepcopy(source), data["cell"][0], strain, optimized)
        inputs = fresh(data)
        inputs["coordinate"].requires_grad_()
        inputs["cell"].requires_grad_()
        actual = runtime(inputs)
        derivatives = [inputs["coordinate"]] + ([inputs["cell"]] if strain else [])
        grads = torch.autograd.grad(actual.sum(), derivatives)
        torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)
        for actual_grad, expected_gradient in zip(grads, expected_grad):
            torch.testing.assert_close(actual_grad, expected_gradient, atol=2e-10, rtol=2e-10)


@pytest.mark.parametrize("method", ["ewald", "pme"])
@pytest.mark.parametrize("targets", [("charge", "dipole"), ("charge", "dipole", "quadrupole")])
def test_dpa4c_multipole_readout_training_and_inference(method, targets):
    model, data = build(method, targets), batch()
    assert len(model.models["main"].en_equivalent_blocks) == 1
    props = ["energy", "forces", "virial", "stress"]
    expected = model(fresh(data), props, False)
    # The copy must work even after PME has populated transient autograd caches.
    rewritten = _make_inference_variant(model)
    rewritten.models["main"].lr_model = prepare_long_range(
        rewritten.models["main"].lr_model, data["cell"][0], strain=True,
    )
    actual = _StaticEnergyModel(rewritten)(fresh(data), props, False)
    for prop in props:
        torch.testing.assert_close(actual[prop + "_p"], expected[prop + "_p"], atol=2e-9, rtol=2e-9)
    pred = model(fresh(data), props, True)
    sum(pred[prop + "_p"].square().mean() for prop in ("energy", "forces", "virial")).backward()
    main = model.models["main"]
    for head in [main.readout_layer] + list(main.multipole_readout.layer_dict.values()):
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in head.parameters())
        assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in idle GPU test")
@pytest.mark.parametrize("method,targets", [
    ("ewald", ("charge", "dipole")),
    ("pme", ("charge", "dipole")),
    ("ewald", ("charge", "dipole", "quadrupole")),
])
@pytest.mark.parametrize("compile_model,optimize_long_range", [(False, False), (False, True), (True, True)])
def test_cuda_long_range_replay_and_cell_recapture(method, targets, compile_model, optimize_long_range):
    model = build(method, targets).cuda().eval().requires_grad_(False)
    data = {key: value.cuda() for key, value in batch().items()
            if not (key.endswith("_t") or key.endswith("_weight"))}
    props = ["energy", "forces", "virial", "stress"]
    runtime = PreparedInference(model, properties=props, compile_model=compile_model,
                                staged_inputs=True, static_input_keys=("scaling",),
                                capacity_multiple=16, fuse_radial=True,
                                optimize_long_range=optimize_long_range)
    for action in ("initial", "move", "edges_shrink", "edges_restore", "cell"):
        moved = fresh(data)
        if action != "initial":
            moved["coordinate"][0, 0] += .031
        if action == "edges_shrink":
            for key in ("idx_i", "idx_j", "offset"):
                moved[key] = moved[key][:6]
        if action == "cell":
            moved["cell"] *= 1.02
        expected = model(fresh(moved), props, False)
        actual = runtime(moved)
        for prop in props:
            torch.testing.assert_close(actual[prop + "_p"], expected[prop + "_p"], atol=2e-8, rtol=2e-8)
        assert runtime.captures == (2 if action == "cell" else 1)
