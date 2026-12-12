"""Changing ASE neighbors in one graph. Run CUDA cases with HOTPP_TEST_CUDA=1."""

import copy
import os

import pytest
import torch
from ase import Atoms

from hotpp.entrypoints.train import get_model
from hotpp.inference import PreparedInference, _StaticEnergyModel, _make_inference_variant
from unittests.test_inference import batch, configuration, environment, fresh


_PROPS = ["energy", "forces", "virial", "stress"]
_PERM = [2, 6, 4, 1, 5, 0, 3]
_GPU = pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1",
                          reason="opt in with HOTPP_TEST_CUDA=1")


def _model(width):
    cfg = configuration(layers=3)
    cfg["Model"].update(nEmbedding=width, nHidden=width)
    model = get_model(cfg, [7, 31], 0., [-6.7, -1.9], 10., 3.)
    model.register_buffer("cutoff", torch.tensor(5.))
    model.register_buffer("all_elements", torch.tensor([7, 31]))
    return model.float().eval().requires_grad_(False)


def _frames():
    # Atom 6 can see the left or right pair, or neither. The other atoms
    # also have neighbors across the periodic x face. Distances deliberately
    # avoid exact equality at cutoff so the FP32/FP64 graphs agree.
    atoms = Atoms(numbers=[7, 31, 31, 7, 31, 7, 7], pbc=True, cell=[16, 13, 12],
                  positions=[[.25, 4., 4.05], [14.55, 4.25, 4.2],
                             [10.25, 4.2, 4.05], [11.95, 3.81, 4.2],
                             [0., 5.6, 4.2], [10.5, 5.46, 4.1],
                             [3.65, 4.35, 4.55]])
    frames = {"left": batch(atoms)}
    shuffled = fresh(frames["left"])
    order = torch.randperm(len(shuffled["idx_i"]), generator=torch.Generator().manual_seed(27))
    for key in ("idx_i", "idx_j", "offset"):
        shuffled[key] = shuffled[key][order]
    frames["shuffled"] = shuffled

    for name, x in (("right", 6.85), ("isolated", 5.25), ("restored", 6.85)):
        atoms.positions[6, 0] = x
        frames[name] = batch(atoms)
    atoms.translate([1.9, -.1, .25])
    atoms.wrap()
    frames["wrapped"] = batch(atoms)
    atoms.set_cell([[16.4, 1.92, .16], [-.65, 12.74, .26], [1.08, .48, 12.]],
                   scale_atoms=True)
    frames["tilted"] = batch(atoms)
    frames["reordered"] = batch(atoms[_PERM])
    frames["return"] = fresh(frames["left"])
    return frames


def _neighbors(frame):
    return set(frame["idx_j"][frame["idx_i"] == 6].tolist())


def _predict(model, inputs):
    # The plain model writes distance caches and gradients into its dictionary.
    # CUDA Graph results are borrowed and overwritten at the next replay.
    result = model(fresh(inputs), _PROPS, create_graph=False)
    return {p: result[p + "_p"].detach().clone() for p in _PROPS}


def _references(model, frames):
    plain = copy.deepcopy(model).double()
    return {name: _predict(plain, frame) for name, frame in frames.items()}


def test_periodic_neighbor_changes_and_fp64_symmetries():
    frames = _frames()
    left, right = frames["left"], frames["right"]
    assert _neighbors(left) == {0, 4} and _neighbors(right) == {2, 5}
    assert len(left["idx_i"]) == len(right["idx_i"])
    assert not torch.equal(left["idx_i"], frames["shuffled"]["idx_i"])
    assert not _neighbors(frames["isolated"])
    assert len(frames["isolated"]["idx_i"]) == len(right["idx_i"]) - 4
    assert frames["wrapped"]["coordinate"][1, 0] < 1
    assert frames["tilted"]["offset"][:, 1].abs().max() > 1
    assert not torch.equal(frames["tilted"]["atomic_number"],
                           frames["reordered"]["atomic_number"])

    model = _model(16)
    refs = _references(model, frames)
    fast = _StaticEnergyModel(_make_inference_variant(model.double()))
    for name, frame in frames.items():
        result = _predict(fast, frame)
        for p in _PROPS:
            torch.testing.assert_close(result[p], refs[name][p], atol=1e-10, rtol=1e-10)
    for a, b in (("left", "shuffled"), ("right", "wrapped"), ("tilted", "reordered")):
        for p in _PROPS:
            ref = refs[a][p]
            if b == "reordered" and p == "forces":
                ref = ref[_PERM]
            torch.testing.assert_close(ref, refs[b][p], atol=1e-10, rtol=1e-10)
    assert torch.count_nonzero(refs["isolated"]["forces"][6]) == 0
    assert refs["right"]["forces"][6].abs().max() > 1e-8


@_GPU
@pytest.mark.parametrize("width,staged", [(16, True), (32, False), (64, True), (128, False)])
@pytest.mark.parametrize("table", [True, "inline"])
def test_fused_periodic_trajectory(width, staged, table):
    original_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        model = _model(width)
        frames = _frames()
        refs = _references(model, frames)
        runtime = PreparedInference(model.cuda(), backend="fused", radial_table=table,
                                    properties=_PROPS, compile_model=False,
                                    capacity_multiple=64, staged_inputs=staged,
                                    static_input_keys=("scaling",) if staged else ())
        assert runtime.fused_layers == (0, 1, 2)
        observed = {}
        for name, frame in frames.items():
            # Staging takes FP64 geometry and int32 indices as a PyDyn consumer
            # would. Direct replay receives model-dtype geometry and int64 edges.
            inputs = {}
            for key, value in frame.items():
                if staged and key in ("idx_i", "idx_j"):
                    value = value.int()
                elif not staged and value.is_floating_point():
                    value = value.float()
                inputs[key] = value.cuda()
            result = runtime(inputs)
            assert runtime.captures == 1
            n = len(frame["coordinate"])
            for p in _PROPS:
                got = result[p + "_p"].detach().cpu().double()
                target = refs[name][p]
                assert got.shape == target.shape
                # Express virial and stress on the same per-atom energy scale.
                scale = {"energy": 1 / n, "forces": 1., "virial": 1 / n,
                         "stress": frame["volume"].item() / n}[p]
                error = (got - target).abs().max().item() * scale
                assert error < (1e-4 if p == "energy" else 1e-3), (width, name, p, error)
                if p == "forces":
                    observed[name] = got
        # A stale graph can pass absolute tolerances on weak random forces.
        # Check that atom 6 actually gains and loses its neighbors on replay.
        assert observed["isolated"][6].abs().max() < 1e-8
        for name in ("left", "right", "restored", "return"):
            ref = refs[name]["forces"][6]
            assert ref.abs().max() > 1e-8
            assert (observed[name][6] - ref).abs().max() < .01 * ref.abs().max()
    finally:
        torch.set_float32_matmul_precision(original_precision)
