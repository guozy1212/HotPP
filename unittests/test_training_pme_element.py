"""Species-dependent PME training against the ordinary, double-precision model."""
import copy

import pytest
import torch
from ase import Atoms

from hotpp.data.utils import AtomsDataset, atoms_collate_fn
from hotpp.entrypoints.train import get_model
from hotpp.loss import Loss
from hotpp.training import TrainingRuntime
from hotpp.utils import EnvPara
from unittests.test_long_range import configuration, environment, fresh


def _model():
    EnvPara.ELEMENT_MODE = "node_i"
    config = configuration("pme", ("charge", "dipole"))
    config["Model"].update(eleMode="node_i", nLayer=2)
    model = get_model(config, [7, 31], .31, [-2., -3.], 1.7, 4.).double()
    main = model.models["main"]
    main.lr_model.grid_space.fill_(.7)
    with torch.no_grad():
        bias = main.readout_layer.layer_dict["site_energy"].layer2.bias
        bias[:, 0].copy_(bias.new_tensor([.57, -.43]))
    return model


def _batch(properties, change):
    frames = []
    # The first and last structure share a PME mesh but have different
    # compositions. Do not reuse the species counts when the batch changes.
    for numbers, side in [([31, 7, 31], 6.), ([7, 31, 7, 7], 9.), ([31, 7], 6.)]:
        if change:
            numbers = [38 - z for z in numbers]
        xyz = [[.16, .23, .37], [1.4, .5, .6], [.7, 1.8, .3], [2., .1, 1.5]]
        frame = Atoms(numbers=numbers, positions=xyz[:len(numbers)], cell=[side]*3, pbc=True)
        frames.append(AtomsDataset.atoms_to_data(frame, 3.6, properties))
    data = atoms_collate_fn(frames)
    if "scaling" in data:
        data["scaling"][1, 0, 1] = .02
    for prop in properties:
        data[prop + "_t"].fill_(.13)
    return data


@pytest.mark.parametrize("properties", [
    ["forces", "virial"],
    ["energy", "forces", "virial", "stress"],
])
def test_species_bias_and_mixed_parameter_gradients(properties):
    model = _model()
    reference = copy.deepcopy(model)
    names = tuple(model.state_dict())
    bias = model.models["main"].readout_layer.layer_dict["site_energy"].layer2.bias
    loss_fn = Loss({prop: 1. if prop == "energy" else 20. for prop in properties})
    opt = torch.optim.AdamW(model.parameters(), lr=.0001)
    ref_opt = torch.optim.AdamW(reference.parameters(), lr=.0001)
    runtime = TrainingRuntime(model, properties, loss_fn, mode="functional", long_range=True)
    assert tuple(model.state_dict()) == names
    assert model.models["main"].readout_layer.layer_dict["site_energy"].layer2.bias is bias
    for change in (False, True):
        data = _batch(properties, change)
        truth = fresh(data)
        ref_opt.zero_grad(set_to_none=True)
        reference(truth, properties, create_graph=True)
        expected = loss_fn.get_loss(truth)
        expected.backward()
        opt.zero_grad(set_to_none=True)
        actual, _ = runtime(data)
        actual.backward()
        assert len(runtime.long_range[0].plan[1]) == 2
        torch.testing.assert_close(actual, expected, atol=2e-9, rtol=2e-9)
        for prop in properties:
            key = prop + "_p"
            torch.testing.assert_close(runtime.last_predictions[key], truth[key], atol=2e-9, rtol=2e-9)
        if "energy" in properties:
            assert bias.grad is not None and torch.all(bias.grad.abs() > 1e-8)
        else:
            assert bias.grad is None
        for name, param in model.named_parameters():
            ref_param = reference.get_parameter(name)
            if ref_param.grad is None:
                assert param.grad is None, name
            else:
                torch.testing.assert_close(param.grad, ref_param.grad, atol=2e-8, rtol=2e-8)
        opt.step()
        ref_opt.step()
        assert tuple(model.state_dict()) == names
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, reference.get_parameter(name), atol=2e-8, rtol=2e-8)
