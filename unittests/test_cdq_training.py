"""Full-graph compilation of CDQ training, including force-loss double backward."""
import copy
import os

import pytest
import torch

from hotpp.entrypoints.train import get_model
from hotpp.loss import Loss
from hotpp.training import TrainingRuntime
from hotpp.utils import EnvPara
from unittests.test_long_range import configuration, environment, fresh
from unittests.test_training_pme_element import _batch


CDQ = ("charge", "dipole", "quadrupole")
Q_TARGETS = [("quadrupole",), ("charge", "quadrupole"), ("dipole", "quadrupole"), CDQ]


def make_cdq(method, readout="none", targets=CDQ):
    EnvPara.ELEMENT_MODE = "node_i" if readout == "none" else "none"
    config = configuration(method, targets)
    config["Model"].update(nEmbedding=16, nHidden=16, nLayer=2,
                           eleMode=EnvPara.ELEMENT_MODE, tensorReadout=readout)
    config["Model"]["RadialLayer"]["nHidden"] = [16, 16]
    model = get_model(config, [7, 31], .2, [-2., -3.], 1.7, 4.)
    if method == "pme":
        model.models["main"].lr_model.grid_space.fill_(.7)
    return model


def compare_steps(method, mode, device, dtype, readout="none", targets=CDQ, graph=False):
    props = ["energy", "forces", "virial", "stress"]
    model = make_cdq(method, readout, targets).to(device=device, dtype=dtype)
    loss = Loss({prop: 1. for prop in props})
    runtime = TrainingRuntime(model, props, loss, mode=mode, long_range=True, cuda_graph=graph)
    opt = torch.optim.SGD(model.parameters(), lr=1e-5)
    for change in ((False, True, False) if graph else (False, True)):
        batch = _batch(props, change)
        # Keep spherical Ewald cutoffs away from shell crossings.
        batch["cell"] *= 1.035
        if change:
            batch["cell"][1, 0, 1] += .23
            batch["coordinate"][0, 0] += .018
            for name in ("idx_i", "idx_j", "offset"):
                batch[name] = batch[name][2:]
        data = {k: v.to(device, dtype) if v.is_floating_point() else v.to(device)
                for k, v in batch.items()}
        reference = copy.deepcopy(model).double()
        reference.zero_grad(set_to_none=True)
        truth = {k: v.double() if v.is_floating_point() else v.clone() for k, v in fresh(data).items()}
        reference(truth, props, True)
        assert ("charge_p" in truth) == ("charge" in targets)
        assert ("dipole_pme_p" in truth) == ("dipole" in targets)
        assert "quadrupole_p" in truth
        expected = loss.get_loss(truth)
        expected.backward()
        opt.zero_grad(set_to_none=True)
        actual, components = runtime(data)
        if mode == "compile":
            # Normalizing large energies can be sensitive to FP32 fusion.
            reported = dict(data, **runtime.last_predictions)
            recomputed = loss.structure_prop_loss(reported, "energy")
            torch.testing.assert_close(components["energy"], recomputed, atol=0, rtol=0)
        actual.backward()
        tol = dict(atol=2e-9, rtol=2e-8) if dtype == torch.float64 else dict(atol=3e-5, rtol=2e-4)
        torch.testing.assert_close(actual.double(), expected, **tol)
        for prop in props:
            key = prop + "_p"
            torch.testing.assert_close(runtime.last_predictions[key].double(), truth[key], **tol)
        main = model.models["main"]
        head = (main.multipole_readout or main.readout_layer).layer_dict["quadrupole"]
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in head.parameters())
        for name, p in model.named_parameters():
            target = reference.get_parameter(name).grad
            if target is None:
                assert p.grad is None, name
            else:
                torch.testing.assert_close(p.grad.double(), target, **tol, msg=lambda msg: name + ": " + msg)
        opt.step()
    if graph:
        assert runtime.graph.replays == 2


@pytest.mark.parametrize("method", ["pme", "ewald"])
@pytest.mark.parametrize("readout", ["none", "quadratic", "cubic", "dpa4c"])
def test_functional_cdq(method, readout):
    compare_steps(method, "functional", "cpu", torch.float64, readout)


@pytest.mark.parametrize("method", ["pme", "ewald"])
@pytest.mark.parametrize("mode", ["layout", "functional"])
@pytest.mark.parametrize("targets", Q_TARGETS[:-1], ids=["Q", "CQ", "DQ"])
def test_optional_multipoles(method, mode, targets):
    compare_steps(method, mode, "cpu", torch.float64, targets=targets)


def test_layout_ewald_cdq():
    compare_steps("ewald", "layout", "cpu", torch.float64)


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in CUDA test")
@pytest.mark.parametrize("method", ["pme", "ewald"])
@pytest.mark.parametrize("targets", Q_TARGETS, ids=["Q", "CQ", "DQ", "CDQ"])
def test_flash_quadrupole(method, targets):
    compare_steps(method, "flash", "cuda", torch.float32, targets=targets, graph=method == "pme")


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in CUDA compilation")
@pytest.mark.parametrize("method", ["pme", "ewald"])
@pytest.mark.parametrize("targets", Q_TARGETS, ids=["Q", "CQ", "DQ", "CDQ"])
def test_compiled_quadrupole(method, targets):
    compare_steps(method, "compile", "cuda", torch.float32, targets=targets)
