"""CPU numerical gates for the lr / hotpp-fast integration."""
import copy
import io
import itertools

import pytest
import torch
from ase import Atoms

from hotpp.data.utils import AtomsDataset, atoms_collate_fn
from hotpp.entrypoints.train import DefaultPara, get_model
from hotpp.inference import _make_inference_variant
from hotpp.long_range_inference import PreparedEwald
from hotpp.model import Ewald, DifferentiablePME, GroundEnergy, MultiAtomicModule
from hotpp.utils import EnvPara


@pytest.fixture(autouse=True)
def environment():
    settings = dict(ELEMENTS=[7, 31], ELEMENT_MODE="none", CONV_MODE="node_j",
                    EDGE_UPDATE_MODE="no_update", SHARE_RADIAL_PARA=False,
                    FLOAT_PRECISION=torch.float64)
    previous = {key: getattr(EnvPara, key) for key in settings}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(491)
    for key, value in settings.items():
        setattr(EnvPara, key, value)
    yield
    for key, value in previous.items():
        setattr(EnvPara, key, value)
    torch.set_num_threads(threads)


def configuration(method="", targets=()):
    p = copy.deepcopy(DefaultPara)
    p.update(device="cpu", cutoff=3.6)
    p["Model"].update(nEmbedding=4, nHidden=4, nLayer=1, maxRWay=2,
                      maxOutWay=2, longRange=dict(method=method, targetProp=list(targets)))
    p["Model"]["RadialLayer"]["nHidden"] = [4, 4]
    p["Train"]["targetProp"] = ["energy", "forces", "virial", "stress"]
    return p


def build(method="", targets=()):
    model = get_model(configuration(method, targets), [7, 31], 0., [-2., -3.], 1., 4.).double()
    if method == "pme":
        model.models["main"].lr_model.explicit_grid_size = (24, 24, 24)
    return model


def batch():
    atoms = Atoms(numbers=[31, 7, 7, 31],
                  positions=[[.3, .2, .1], [1.6, .3, .2], [.1, 1.7, .4], [.3, .2, 1.9]],
                  cell=[[6.1, 0, 0], [.4, 6.4, 0], [.2, -.3, 6.8]], pbc=True)
    return atoms_collate_fn([AtomsDataset.atoms_to_data(atoms, 3.6,
                            properties=["energy", "forces", "virial", "stress"])])


def fresh(data):
    return {key: value.detach().clone() for key, value in data.items()}


@pytest.mark.parametrize("method", ["ewald", "pme"])
@pytest.mark.parametrize("targets", [
    targets for count in (1, 2, 3)
    for targets in itertools.combinations(("charge", "dipole", "quadrupole"), count)
])
def test_model_energy_force_strain_training_and_roundtrip(method, targets):
    model, data = build(method, targets), batch()
    props = ["energy", "forces", "virial", "stress", "site_energy"]
    ref = model(fresh(data), props, False)
    assert ref["energy_lr"].shape == (1,)
    torch.testing.assert_close(ref["energy_p"], ref["site_energy_p"].sum().reshape(1) + ref["energy_lr"])
    for prop in ("forces", "virial", "stress"):
        actual = model(fresh(data), [prop], False)
        torch.testing.assert_close(actual[prop + "_p"], ref[prop + "_p"])
        assert "energy_p" not in actual
    # Differentiate all nine cell-strain entries, holding fractional positions fixed.
    # The energy-only evaluations strain cell, positions and image offsets explicitly.
    eps = 1e-5
    for i, j in itertools.product(range(3), repeat=2):
        energies = []
        for sign in (1, -1):
            perturbed = fresh(data)
            scaling = torch.eye(3, dtype=torch.float64)
            scaling[i, j] += sign * eps
            for key in ("coordinate", "offset", "cell"):
                perturbed[key] = perturbed[key] @ scaling
            energies.append(model(perturbed, ["energy"], False)["energy_p"])
        finite_difference = -(energies[0] - energies[1]) / (2 * eps)
        torch.testing.assert_close(finite_difference[0], ref["virial_p"][0, i, j], atol=2e-7, rtol=2e-5)
    plus, minus = fresh(data), fresh(data)
    plus["coordinate"][1, 0] += eps
    minus["coordinate"][1, 0] -= eps
    force_fd = -(model(plus, ["energy"], False)["energy_p"] - model(minus, ["energy"], False)["energy_p"]) / (2 * eps)
    torch.testing.assert_close(force_fd[0], ref["forces_p"][1, 0], atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(ref["stress_p"], -ref["virial_p"] / data["volume"][:, None, None])
    train = model(fresh(data), ["energy", "forces", "virial"], True)
    sum(train[prop + "_p"].square().mean() for prop in ("energy", "forces", "virial")).backward()
    readout = model.models["main"].readout_layer
    assert all(torch.isfinite(p.grad).all() for p in readout.parameters() if p.grad is not None)
    # Scalar activations carry unused tensor-only parameters; check the learned maps of every head.
    for head in readout.layer_dict.values():
        for layer in (head.layer1, head.layer2):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=False)
    pred = restored(fresh(data), props, False)
    for prop in props:
        torch.testing.assert_close(pred[prop + "_p"], ref[prop + "_p"])
    variant = _make_inference_variant(model)
    optimized = variant(fresh(data), props, False)
    for prop in props:
        torch.testing.assert_close(optimized[prop + "_p"], ref[prop + "_p"])


def reciprocal_inputs(targets):
    data = batch()
    data["coordinate"].requires_grad_()
    data["cell"].requires_grad_()
    if "charge" in targets:
        data["charge_p"] = torch.tensor([.8, -.5, .2, -.5], dtype=torch.float64)
    if "dipole" in targets:
        data["dipole_pme_p"] = torch.tensor([[.2, -.1, .3], [.1, .3, -.2],
                                            [-.2, .4, .1], [.1, .2, .3]], dtype=torch.float64)
    return data


@pytest.mark.parametrize("targets", [("charge",), ("dipole",), ("charge", "dipole")])
def test_pme_matches_direct_reciprocal_ewald(targets):
    data = reciprocal_inputs(targets)
    pme = DifferentiablePME(.28, .65, interpolation_order=7, self_interaction=True,
                            explicit_grid_size=(40, 40, 40)).double()
    sigma = 1 / (2**.5 * pme.alpha.item())
    ewald = Ewald(dl=.7, sigma=sigma, norm_factor=2 * torch.pi * pme.norm_factor.item(),
                  self_interaction=True)
    expected, actual = ewald(data), pme(data)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)
    for actual_grad, expected_grad in zip(
            torch.autograd.grad(actual.sum(), [data["coordinate"], data["cell"]]),
            torch.autograd.grad(expected.sum(), [data["coordinate"], data["cell"]])):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-7, rtol=2e-5)


@pytest.mark.parametrize("cdq,self_interaction", [(False, True), (True, True), (True, False)])
def test_ewald_half_shell_matches_independent_full_sum(cdq, self_interaction):
    data = reciprocal_inputs(("charge", "dipole"))
    cell = data["cell"][0]
    model = Ewald(dl=1., sigma=1.1, norm_factor=1.7, self_interaction=self_interaction)
    # Enumerate a deliberately oversized full cube, independently of the half-shell builder.
    indices = torch.tensor(list(itertools.product(range(-12, 13), repeat=3)), dtype=torch.float64)
    wave = 2 * torch.pi * indices @ torch.linalg.inv(cell).T
    k2 = wave.square().sum(1)
    mask = (k2 > 0) & (k2 <= (2 * torch.pi)**2)
    wave, k2 = wave[mask], k2[mask]
    phase = torch.exp(1j * (data["coordinate"] @ wave.T))
    q, d = data["charge_p"].requires_grad_(), data["dipole_pme_p"].requires_grad_()
    inputs = [data["coordinate"], q, d]
    amplitude = q[:, None] + 1j * (d @ wave.T)
    correction = q.square().sum() + d.square().sum() / (3 * 1.1**2)
    if cdq:
        Q = .2 * torch.randn(4, 3, 3, dtype=cell.dtype)
        Q -= Q.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None] * torch.eye(3) / 3
        data["quadrupole_p"] = Q.requires_grad_()
        inputs.append(Q)
        amplitude = amplitude - .5 * ((wave @ Q) * wave).sum(-1)
        correction = correction + Q.square().sum() / (10 * 1.1**4)
    structure = (amplitude * phase).sum(0)
    expected = (structure.abs().square() * torch.exp(-1.1**2 * k2 / 2) / k2).sum() / cell.det().abs()
    if self_interaction:
        expected = expected - correction / (1.1 * (2 * torch.pi)**1.5)
    expected = 1.7 * expected
    gradients = torch.autograd.grad(expected, inputs + [data["cell"]])

    def check(solver, strain):
        actual = solver(data)[0]
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        tensors = inputs + [data["cell"]] if strain else inputs
        for got, ref in zip(torch.autograd.grad(actual, tensors), gradients):
            torch.testing.assert_close(got, ref, atol=1e-11, rtol=1e-10)

    check(model, True)
    for strain, optimized in itertools.product((False, True), repeat=2):
        prepared = PreparedEwald(model, cell.detach(), strain, optimized, cache_quadrupole=cdq)
        assert (prepared.products is not None) == (cdq and not strain)
        check(prepared, strain)


@pytest.mark.parametrize("method", ["ewald", "pme"])
def test_batched_cells_and_composite_components(method):
    model = build(method, ("charge", "dipole"))
    main = model.models["main"]
    combined = MultiAtomicModule({"offset": GroundEnergy([7, 31], [-2., -3.]).double(), "potential": main})
    data = batch()
    single = model(fresh(data), ["energy", "forces"], False)
    ref = combined(fresh(data), ["energy", "forces"], False)
    torch.testing.assert_close(ref["energy_p"], single["energy_p"])
    second = fresh(data)
    second["cell"] = second["cell"] * 1.2
    second["coordinate"] += .27
    one = main(fresh(data), ["energy", "forces"], False)
    two = main(fresh(second), ["energy", "forces"], False)
    stacked = {key: torch.cat([data[key], second[key]], dim=0)
               for key in ("atomic_number", "coordinate", "offset", "cell", "scaling", "volume", "n_atoms")}
    stacked.update(idx_i=torch.cat([data["idx_i"], second["idx_i"] + 4]),
                   idx_j=torch.cat([data["idx_j"], second["idx_j"] + 4]),
                   batch=torch.tensor([0]*4 + [1]*4))
    actual = main(stacked, ["energy", "forces"], False)
    assert actual["energy_lr"].shape == (2,)
    for prop in ("energy_p", "forces_p"):
        torch.testing.assert_close(actual[prop], torch.cat([one[prop], two[prop]], dim=0))


def test_old_short_range_config_and_force_only():
    p = configuration()
    del p["Model"]["longRange"]
    model = get_model(p, [7, 31], 0., [-2., -3.], 1., 4.).double()
    del model.models["main"].lr_model  # Pre-lr eager pickles have no such attribute.
    data = batch()
    ref = model(fresh(data), ["energy", "forces"], False)
    for variant in (model, torch.jit.script(model), _make_inference_variant(model)):
        pred = variant(fresh(data), ["forces"], False)
        torch.testing.assert_close(pred["forces_p"], ref["forces_p"], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("method,targets", [("", ["charge"]), ("pme", []), ("invalid", ["charge"]),
                                           ("", ["quadrupole"]), ("pme", ["octupole"])])
def test_invalid_configuration_fails_early(method, targets):
    with pytest.raises(ValueError):
        build(method, targets)
