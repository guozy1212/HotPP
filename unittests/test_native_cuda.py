"""Native CUDA acceptance on synthetic weights only. Opt in with HOTPP_TEST_CUDA=1."""

import copy
import os

import numpy as np
import pytest
import torch
from ase import Atoms

from unittests.test_fused_trajectory import _frames, _model
from unittests.test_inference import batch, environment, fresh


_PROPS = ("energy", "forces", "virial", "stress")
_GPU = pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="explicit GPU opt-in")


def _oracle(model, data, props=_PROPS):
    result = model(fresh(data), list(props), create_graph=False)
    return {k: result[k + "_p"].detach().clone() for k in props}


def _check(outputs, reference, frame):
    assert set(outputs) == {key + "_p" for key in reference}
    n = len(frame["coordinate"])
    scales = {"energy": 1/n, "forces": 1., "virial": 1/n, "stress": frame["volume"].item()/n}
    actual = {}
    for key in reference:
        scale = scales[key]
        value = outputs[key + "_p"]
        assert value.is_cuda and value.shape == reference[key].shape
        actual[key] = value.detach().double().cpu()
        error = (actual[key] - reference[key].cpu()).abs().max().item() * scale
        assert error < (1e-4 if key == "energy" else 1e-3), (key, error)
    if "stress" in actual and "virial" in actual:
        torch.testing.assert_close(actual["stress"] * frame["volume"].item(),
                                   -actual["virial"], atol=1e-6, rtol=2e-5)
    return actual


def _device(frame):
    return {k: t.cuda() for k, t in frame.items()}


def test_native_oracle_finite_differences():
    """Check the force and virial sign conventions without using a fused path."""
    reference = _model(64).double()
    data = _frames()["tilted"]
    expected = _oracle(reference, data)
    h = 1e-5
    for field, index, key in (("coordinate", (6, 0), "forces"),
                              ("scaling", (0, 0, 1), "virial")):
        energies = []
        for step in (-h, h):
            request = fresh(data)
            request[field][index] += step
            # Scaling is applied by the ordinary model when virial is requested.
            energies.append(_oracle(reference, request)["energy"].item())
        derivative = (energies[0] - energies[1]) / (2*h)
        assert derivative == pytest.approx(expected[key][index].item(), abs=2e-8, rel=2e-6)


@pytest.fixture
def runtime_factory(request):
    from hotpp.native_cuda import NativeInference

    saved = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(saved))
    torch.set_float32_matmul_precision("highest")
    src = _model(getattr(request, "param", 64))
    model = copy.deepcopy(src).cuda()
    state = {name: value.clone() for name, value in model.state_dict().items()}

    def make(multiple, props=_PROPS, compensated=None):
        options = {} if compensated is None else {"compensated": compensated}
        rt = NativeInference(model, properties=props, capacity_factor=1.,
                             capacity_multiple=multiple, **options)
        assert rt.compensated == bool(compensated and torch.cuda.get_device_capability()[0] >= 8)
        return rt

    yield src.double(), make
    assert model.state_dict().keys() == state.keys()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, state[name]), name


@_GPU
@pytest.mark.parametrize("fp,index", [(torch.float32, torch.int64), (torch.float64, torch.int32)])
def test_native_moving_neighbors_and_atom_relabeling(runtime_factory, fp, index):
    reference, make = runtime_factory
    rt = make(64, compensated=fp == torch.float32)
    forces = {}
    for name, frame in _frames().items():
        expected = _oracle(reference, frame)
        device = {k: t.to("cuda", dtype=fp if t.is_floating_point() else t.dtype)
                  for k, t in frame.items()}
        for k in ("idx_i", "idx_j"):
            device[k] = device[k].to(index)
        result = rt(device)
        forces[name] = _check(result, expected, frame)["forces"]
        # Avoid accepting a stale replay just because a weak random force is
        # smaller than the general 1 meV/Angstrom acceptance bound.
        if name in ("left", "right", "restored", "return"):
            target = expected["forces"][6]
            assert target.abs().max() > 1e-8
            assert (forces[name][6] - target).abs().max() < .02 * target.abs().max()
        assert rt.captures == 1 and rt.capacity >= len(frame["idx_i"])
    assert forces["isolated"][6].abs().max() < 1e-8
    torch.testing.assert_close(forces["left"], forces["return"], atol=2e-6, rtol=1e-4)


@_GPU
def test_native_grow_then_reuse(runtime_factory):
    reference, make = runtime_factory
    rt = make(1)
    frames = _frames()
    for name, captures in (("isolated", 1), ("left", 2), ("isolated", 2), ("right", 2)):
        frame = frames[name]
        out = rt({k: value.cuda() for k, value in frame.items()})
        _check(out, _oracle(reference, frame), frame)
        assert rt.captures == captures


@_GPU
@pytest.mark.parametrize("radial_table", [False, "inline"])
def test_native_large_translation_and_input_precision(radial_table):
    from hotpp.native_cuda import NativeInference

    atoms, model = _difference_case()
    frame = batch(atoms)
    ref = _oracle(copy.deepcopy(model).double(), frame)
    engine = NativeInference(model.cuda(), properties=_PROPS, radial_table=radial_table)
    data = _device(frame)
    data["coordinate"] = data["coordinate"].double()
    data["offset"] = data["offset"].double()
    base = _check(engine(data), ref, frame)
    assert engine.geometry_dtype == torch.float64
    assert engine.inputs["offset"].dtype == torch.float64
    shifted = dict(data, coordinate=data["coordinate"] + 2**19)
    translated = _check(engine(shifted), ref, frame)
    assert engine.captures == 1
    torch.testing.assert_close(translated["forces"], base["forces"], atol=2e-5, rtol=1e-5)
    single = dict(data, coordinate=data["coordinate"].float(), offset=data["offset"].float())
    _check(engine(single), ref, frame)
    assert engine.geometry_dtype == torch.float32 and engine.captures == 2
    _check(engine(shifted), ref, frame)
    assert engine.captures == 3


@_GPU
@pytest.mark.parametrize("radial_table", [False, "inline"])
def test_native_public_api_and_radial_modes(radial_table):
    from hotpp.inference import PreparedInference

    model = _model(64).cuda()
    model.cutoff = model.cutoff.double()
    oracle = copy.deepcopy(model).double().cpu()
    engine = PreparedInference(model, backend="native_cuda", properties=_PROPS,
                               radial_table=radial_table, capacity_multiple=64)
    assert engine.backend == "native_cuda" and not engine.compensated
    assert engine.native.radial_table == radial_table
    second = engine.fresh_native()
    for key in ("left", "isolated", "shuffled", "right", "return"):
        frame = _frames()[key]
        _check(engine(_device(frame)), _oracle(oracle,frame), frame)
        assert engine.captures == 1
        if key == "left":
            saved = second(_device(frame))
            snapshot = saved["forces_p"].clone()
    assert torch.equal(saved["forces_p"], snapshot)
    assert engine.native.raw_cuda_graph_exec() != second.native.raw_cuda_graph_exec()
    assert engine.native.inputs["idx_i"].data_ptr() != second.native.inputs["idx_i"].data_ptr()
    assert model.cutoff.dtype == torch.float64


@_GPU
def test_fresh_native_waits_for_shared_weights_and_replays(monkeypatch):
    """A second stream can consume the frozen weights before the first call."""
    from hotpp.inference import PreparedInference

    frames = _frames()
    model = _model(64)
    reference = copy.deepcopy(model).double()
    stream = torch.cuda.Stream()
    parent = PreparedInference(model.cuda(), backend="native_cuda", properties=_PROPS,
                               radial_table="inline", capacity_multiple=64)
    # Capture can synchronize implicitly. Check the dependency itself as well
    # as numerical results so a fast setup cannot hide a missing stream wait.
    waits = []
    wait_event = torch.cuda.Stream.wait_event

    def observe_wait(current, event):
        if current == stream:
            waits.append(event)
        return wait_event(current, event)

    with torch.cuda.stream(stream), monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "wait_event", observe_wait)
        child = parent.fresh_native()
    assert any(event is parent.native._weights_ready for event in waits)
    assert child.native._weights is parent.native._weights
    assert child.captures == parent.captures == 0
    for a, b in (("right", "left"), ("isolated", "tilted"), ("left", "right")):
        with torch.cuda.stream(stream):
            other = child(_device(frames[b]))
        own = parent(_device(frames[a]))
        _check(own, _oracle(reference, frames[a]), frames[a])
        with torch.cuda.stream(stream):
            _check(other, _oracle(reference, frames[b]), frames[b])
        assert child.captures == parent.captures == 1
        assert child.native.raw_cuda_graph_exec() != parent.native.raw_cuda_graph_exec()
        assert own["forces_p"].data_ptr() != other["forces_p"].data_ptr()


@_GPU
def test_native_failed_growth_clears_graph_and_recovers():
    """A failed replacement invalidates the old graph without counting a capture."""
    from hotpp.inference import PreparedInference

    model = _model(64)
    reference = copy.deepcopy(model).double()
    engine = PreparedInference(model.cuda(), backend="native_cuda", properties=_PROPS,
                               radial_table="inline", capacity_factor=1., capacity_multiple=1)
    frames = _frames()
    small, large = frames["isolated"], frames["left"]
    _check(engine(_device(small)), _oracle(reference, small), small)
    native = engine.native
    old = native._finalizer
    assert old.alive and native.raw_cuda_graph_exec() and native.workspace_bytes > 0
    assert 0 < engine.capacity == native.capacity < len(large["idx_i"])
    # The native descriptor check rejects this before any packing kernel.
    projection = native._weights.layers[1].projection[0].forward
    address = projection.w
    try:
        projection.w = None
        with pytest.raises(RuntimeError, match="body projection"):
            engine(_device(large))
    finally:
        projection.w = address
    assert not old.alive
    assert native._finalizer is native._handle is None
    assert native.inputs is native.outputs is native.geometry_dtype is None
    assert engine.capacity == native.capacity == native.n == native._active == native.workspace_bytes == 0
    assert engine.captures == native.captures == 1
    with pytest.raises(RuntimeError, match="Missing native CUDA graph"):
        native.raw_cuda_graph_exec()
    for frame in (large, small):
        _check(engine(_device(frame)), _oracle(reference, frame), frame)
        assert engine.captures == native.captures == 2
        assert engine.capacity == native.capacity == len(large["idx_i"])
        assert native.raw_cuda_graph_exec() and native.workspace_bytes > 0


@_GPU
def test_independent_knot_spacing_and_energy_workspace(monkeypatch):
    """One finer layer must not change the other layers' interval indices."""
    from hotpp.native_cuda import NativeInference, _binding
    original = _binding.build_radial
    scales = []

    def mixed_grid(node):
        grid = original(node)
        if len(scales) == 1:
            # Split each cubic p(t) into p(t/2) and p(1/2+t/2) exactly.
            a, b, c, d = grid.table[:-1].double().unbind(1)
            low = torch.stack((a, b/2, c/4, d/8), dim=1)
            high = torch.stack((a+b/2+c/4+d/8, b/2+c/2+3*d/8,
                                c/4+3*d/8, d/8), dim=1)
            table = torch.stack((low, high), dim=1).flatten(0, 1).float()
            origin = grid.table[-1:].clone()
            origin[:, 1].mul_(.5)
            grid.table = torch.cat((table, origin))
            grid.scale *= 2
        scales.append(grid.scale)
        return grid

    monkeypatch.setattr(_binding, "build_radial", mixed_grid)
    model = _model(64).cuda()
    full = NativeInference(model, properties=_PROPS, radial_table="inline")
    assert len(set(scales)) > 1
    scales.clear()
    only = NativeInference(model, properties=("energy",), radial_table="inline")
    reference = copy.deepcopy(model).cpu().double()
    for name in ("left", "right", "tilted", "isolated"):
        frame = _frames()[name]
        expected = _oracle(reference, frame)
        _check(full(_device(frame)), expected, frame)
        actual = only(_device(frame))
        assert set(actual) == {"energy_p"}
        torch.testing.assert_close(actual["energy_p"].cpu(), expected["energy"], atol=1e-4, rtol=0)
    assert full.captures == only.captures == 1
    assert only.workspace_bytes < full.workspace_bytes


@_GPU
def test_native_bad_table_fails_before_packing(runtime_factory):
    """A rejected descriptor leaves the device and runtime usable."""
    reference, make = runtime_factory
    rt = make(64)
    frame = _frames()["tilted"]
    source = _device(frame)
    radial = rt._weights.layers[1].radial
    address = radial.table
    for pointer in (None, address+1):
        radial.table = pointer
        with pytest.raises(RuntimeError, match="radial table"):
            rt(source)
        assert rt.captures == 0
    radial.table = address
    projection = rt._weights.layers[1].projection[0].forward
    address = projection.w
    for pointer in (None, address+1):
        projection.w = pointer
        with pytest.raises(RuntimeError, match="body projection"):
            rt(source)
        assert rt.captures == 0
    projection.w = address
    _check(rt(source), _oracle(reference, frame), frame)
    assert rt.captures == 1


@_GPU
def test_native_long_row_prefetch_and_cutoff(runtime_factory):
    """Decode more than one strip and skip retained, inactive edge payloads."""
    reference, make = runtime_factory
    rng = np.random.default_rng(3078)
    grid = np.indices((4, 4, 4)).reshape(3, -1).T
    atoms = Atoms(numbers=rng.choice([7, 31], len(grid)),
                  positions=grid*1.75 + rng.normal(0., .015, grid.shape),
                  cell=np.eye(3)*7., pbc=True)
    frame = batch(atoms)
    assert torch.bincount(frame["idx_i"]).min() > 64
    rt = make(1)
    for scale in (1., 1.05, 1.):
        data = fresh(frame)
        data["scaling"] *= scale
        dr = (data["coordinate"][data["idx_j"]] + data["offset"]
              - data["coordinate"][data["idx_i"]]) * scale
        if scale > 1.:
            assert (torch.linalg.vector_norm(dr, dim=1) >= 5.).any()
        _check(rt(_device(data)), _oracle(reference, data), data)
        assert rt.captures == 1


@_GPU
@pytest.mark.parametrize("spacing", [2.60, 3.70])
def test_native_body_tile_boundary(runtime_factory, spacing):
    """The final five centers must read global sources, including periodic images."""
    reference, make = runtime_factory
    n = 2048 + 5
    rng = np.random.default_rng(927)
    grid = np.indices((13, 13, 13)).reshape(3, -1).T[:n]
    grid = grid[rng.permutation(n)]
    atoms = Atoms(numbers=rng.choice([7, 31], n),
                  positions=grid*spacing + rng.normal(0., .03, (n, 3)),
                  cell=np.eye(3)*spacing*13, pbc=True)
    frame = batch(atoms)
    i, j = frame["idx_i"], frame["idx_j"]
    assert len(i) > 16*n if spacing < 3 else len(i) < 16*n
    assert torch.any((i < 2048) & (j >= 2048))
    assert torch.any((j < 2048) & (i >= 2048))
    assert torch.count_nonzero(frame["offset"]) > 0
    engine = make(1)
    reference.cuda()
    for step in range(2):
        if step:
            # Reassign both tail and bulk centers. Replay the same graph.
            frame = batch(atoms[rng.permutation(n)])
        source = _device(frame)
        result = _oracle(reference, source)
        _check(engine(source), result, frame)
        assert engine.captures == 1


@_GPU
def test_sparse_graph_with_long_rows_and_isolated_atoms(runtime_factory):
    """A low global edge count does not guarantee short individual CSR rows."""
    reference, make = runtime_factory
    rng = np.random.default_rng(5598)
    # 34 atoms within a ball of radius 1.8, plus 64 isolated atoms.
    cloud = rng.uniform(-1., 1., (34, 3)) + 4.
    far = np.indices((4, 4, 4)).reshape(3, -1).T * 7. + 14.
    atoms = Atoms(numbers=rng.choice([7, 31], 98), positions=np.vstack((cloud, far)),
                  cell=np.eye(3)*42., pbc=True)
    frame = batch(atoms)
    assert len(frame["idx_i"]) == 34 * 33 < 16 * len(atoms)
    rt = make(1)
    for step in (0., 5., 0.):
        atoms.positions[0] = cloud[0] + step
        frame = batch(atoms)
        _check(rt(_device(frame)), _oracle(reference, frame), frame)
    assert rt.captures == 1


@_GPU
def test_native_predict_atoms_preserves_geometry():
    from hotpp.inference import PreparedInference

    atoms, model = _difference_case()
    engine = PreparedInference(model.cuda(), backend="native_cuda",
                               properties=_PROPS, radial_table="inline")
    expected = engine.predict_atoms(atoms)
    atoms.translate([2**18, 0., 0.])
    shifted = engine.predict_atoms(atoms)
    assert engine.native.geometry_dtype == torch.float64 and engine.captures == 1
    torch.testing.assert_close(shifted["forces_p"], expected["forces_p"], atol=2e-5, rtol=1e-5)


@_GPU
@pytest.mark.parametrize("spacing", [3.57, 2.51])
@pytest.mark.parametrize("compensated", [False, True])
def test_native_production_width_dynamic_density(runtime_factory, spacing, compensated):
    """Exercise the sparse and dense regimes with changing positions and CSR."""
    reference, make = runtime_factory
    rng = np.random.default_rng(8391)
    xyz = np.indices((8, 8, 8)).reshape(3, -1).T * spacing
    atoms = Atoms(numbers=rng.choice([7, 31], len(xyz)), positions=xyz,
                  cell=spacing*8*np.eye(3), pbc=True)
    noise = rng.normal(0., .055, xyz.shape)
    frames = []
    for factor in (1., .4, 1.2, 1.):
        atoms.positions = xyz + noise*factor
        atoms.wrap()
        frames.append(batch(atoms))
    counts = [len(d["idx_i"]) for d in frames]
    assert len(set(counts)) > 1
    rt = make(max(counts), compensated=compensated)
    reference.cuda()
    for frame in frames:
        expected = _oracle(reference, {k: t.cuda() for k, t in frame.items()})
        inputs = {k: t.to("cuda", dtype=torch.float32 if t.is_floating_point() else t.dtype)
                  for k, t in frame.items()}
        _check(rt(inputs), expected, frame)
        assert rt.captures == 1


@_GPU
@pytest.mark.parametrize("runtime_factory", [16, 32, 64, 128], indirect=True)
@pytest.mark.parametrize("compensated", [False, True])
def test_native_widths_and_precision_modes(runtime_factory, compensated):
    reference, make = runtime_factory
    rt = make(64, compensated=compensated)
    frames = _frames()
    for name in ("left", "right", "isolated", "reordered", "return"):
        frame = frames[name]
        expected = _oracle(reference, frame)
        actual = _check(rt(_device(frame)), expected, frame)
        # A missing reverse path could otherwise pass the absolute bound on
        # a small random network. Also check relative force and virial norms.
        for key in ("forces", "virial"):
            norm = expected[key].norm()
            assert norm > 1e-7
            assert (actual[key] - expected[key]).norm() < .01 * norm
    assert rt.captures == 1


@_GPU
def test_native_property_selection_and_interleaved_replay(runtime_factory):
    """Each graph must honor its own outputs and leave other graphs intact."""
    reference, make = runtime_factory
    subsets = [("energy",), ("energy", "forces"), ("energy", "forces", "virial"),
               ("forces",), ("virial",), ("stress",)]
    runtimes = [make(64, props) for props in subsets]
    frames = _frames()
    borrowed = []
    for k, (rt, props) in enumerate(zip(runtimes, subsets)):
        frame = frames["right" if k % 2 else "tilted"]
        request = _device(frame)
        if "stress" not in props:
            del request["volume"]
        if not {"stress", "virial"}.intersection(props):
            del request["scaling"]
        outputs = rt(request)
        _check(outputs, _oracle(reference, frame, props), frame)
        borrowed.append((outputs, fresh(outputs)))
    for outputs, snapshot in borrowed:
        for key in outputs:
            assert torch.equal(outputs[key], snapshot[key])
    for rt, props in zip(reversed(runtimes), reversed(subsets)):
        frame = frames["isolated"]
        _check(rt(_device(frame)), _oracle(reference, frame, props), frame)
        assert rt.captures == 1


def _transformed_frames():
    base = _frames()["tilted"]
    rotation = base["coordinate"].new_tensor([[-2, -2, 1], [1, -2, -2], [2, -1, 2]]) / 3
    moved = fresh(base)
    moved["coordinate"] = moved["coordinate"] @ rotation.T + rotation.new_tensor([1.7, -.4, .25])
    moved["offset"] = moved["offset"] @ rotation.T
    strained = fresh(base)
    scaling = strained["scaling"][0]
    scaling[0, 0] = 1.013
    scaling[0, 1] = .024
    scaling[2, 0] = -.017
    explicit = fresh(base)
    explicit["coordinate"] = base["coordinate"] @ scaling
    explicit["offset"] = base["offset"] @ scaling
    explicit["volume"] *= torch.linalg.det(scaling)
    return (base, moved, strained, explicit), rotation, scaling


def _check_symmetries(results, rotation, scaling, atol):
    base, moved, strained, explicit = results
    check = lambda a, b: torch.testing.assert_close(a, b, rtol=2e-4, atol=atol)
    check(base["energy"], moved["energy"])
    check(base["forces"] @ rotation.T, moved["forces"])
    check(rotation @ base["virial"] @ rotation.T, moved["virial"])
    check(rotation @ base["stress"] @ rotation.T, moved["stress"])
    check(strained["energy"], explicit["energy"])
    # The model returns forces in the strained frame. Its virial is the
    # negative derivative with respect to the original scaling tensor.
    check(strained["forces"], explicit["forces"])
    check(scaling.T @ strained["virial"], explicit["virial"])
    for result in results:
        torch.testing.assert_close(result["forces"].sum(0), torch.zeros(3, dtype=torch.float64),
                                   atol=atol, rtol=0.)


@_GPU
def test_native_rotation_translation_and_strain(runtime_factory):
    reference, make = runtime_factory
    rt = make(64)
    frames, rotation, scaling = _transformed_frames()
    results = [_check(rt(_device(frame)), _oracle(reference, frame), frame) for frame in frames]
    _check_symmetries(results, rotation, scaling, atol=4e-6)
    assert rt.captures == 1


def _boundary_frames():
    atoms = Atoms(numbers=[7, 31], positions=[[0., 0., 0.], [2., 0., 0.]],
                  cell=[14., 14., 14.], pbc=True)
    pair = batch(atoms)
    # Pass a retained neighbor on and beyond cutoff, then really remove it.
    on_cut, outside = fresh(pair), fresh(pair)
    on_cut["coordinate"][1, 0] = 5.
    outside["coordinate"][1, 0] = 5.25
    atoms.positions[1, 0] = 5.25
    empty = batch(atoms)
    atoms.positions[1] = [0., 6., 0.]
    atoms.set_cell([3., 13., 12.])
    images = batch(atoms)
    assert len(empty["idx_i"]) == 0
    assert len(images["idx_i"]) == 4 and torch.equal(images["idx_i"], images["idx_j"])
    return empty, pair, on_cut, outside, images


@_GPU
def test_native_empty_cutoff_and_periodic_images(runtime_factory):
    reference, make = runtime_factory
    rt = make(16)
    empty, pair, on_cut, outside, images = _boundary_frames()
    seq = (empty, pair, on_cut, outside, empty, images, empty, pair)
    results = [_check(rt(_device(frame)), _oracle(reference, frame), frame) for frame in seq]
    assert rt.captures == 1
    for k in (0, 2, 3, 4, 6):
        assert torch.count_nonzero(results[k]["forces"]) == 0
        assert torch.count_nonzero(results[k]["virial"]) == 0
        torch.testing.assert_close(results[k]["energy"], results[0]["energy"], rtol=0., atol=2e-6)
    assert results[1]["forces"].abs().max() > 1e-5
    torch.testing.assert_close(results[1]["forces"], results[-1]["forces"], rtol=1e-4, atol=1e-7)
    # Opposite periodic self images cancel force, but the cell bears load.
    assert torch.count_nonzero(results[5]["forces"]) == 0
    assert results[5]["virial"].abs().max() > 1e-5


def _difference_case():
    atoms = Atoms(numbers=[7, 31, 7, 31],
                  positions=[[.2, .1, 0.], [4.4, 1.2, .3], [1.5, 4.5, .6], [3.1, 3.7, 1.4]],
                  cell=[[6., .6, .1], [.2, 6.5, .4], [0., .1, 7.]], pbc=True)
    model = _model(64)
    # Boost the geometric signal above FP32 site-energy rounding without
    # changing the radial tables or using any trained data.
    for block in model.models["main"].en_equivalent_blocks:
        for layer in block.node_block.self_interact.linear_list:
            layer.weight.mul_(8.)
    return atoms, model


def _finite_differences(atoms, center, energy, *, fp32):
    # Row-vector convention H' = H S at fixed fractional coordinates:
    # virial = -dE/dS = -H.T @ dE/dH. Perturb H itself, rebuilding Cartesian
    # coordinates, volume and every periodic offset at each stencil point.
    h = torch.tensor(atoms.cell.array, dtype=torch.float64)
    cell_force = torch.linalg.solve(h.T, center["virial"][0])
    for field, index, derivative, step in [
        ("positions", (0, 0), center["forces"], .02),
        ("cell", (1, 1), cell_force, .04),
        ("cell", (0, 1), cell_force, .04),
    ]:
        step = step if fp32 else 1e-5
        values = []
        for sign in (-1, 1):
            perturbed = atoms.copy()
            if field == "positions":
                perturbed.positions[index] += sign*step
            else:
                cell = perturbed.cell.array.copy()
                cell[index] += sign*step
                perturbed.set_cell(cell, scale_atoms=True)
            values.append(energy(batch(perturbed)))
        fd = (values[0] - values[1]) / (2*step)
        target = derivative[index].item()
        assert abs(target) > .005
        assert fd == pytest.approx(target, abs=2.5e-4 if fp32 else 2e-8,
                                   rel=.01 if fp32 else 2e-6), (field, index, fd, target)


def test_native_oracle_cell_and_symmetry_conventions():
    atoms, model = _difference_case()
    model.double()
    _finite_differences(atoms, _oracle(model, batch(atoms)),
                        lambda frame: _oracle(model, frame, ("energy",))["energy"].item(),
                        fp32=False)
    frames, rotation, scaling = _transformed_frames()
    _check_symmetries([_oracle(model, frame) for frame in frames], rotation, scaling, atol=1e-10)


@_GPU
@pytest.mark.parametrize("compensated", [False, True])
def test_native_coordinate_and_cell_finite_differences(compensated):
    from hotpp.native_cuda import NativeInference

    atoms, model = _difference_case()
    frame = batch(atoms)
    reference = _oracle(copy.deepcopy(model).double(), frame)
    runtime = NativeInference(model.cuda(), properties=_PROPS, compensated=compensated)
    center = _check(runtime(_device(frame)), reference, frame)
    _finite_differences(atoms, center,
                        lambda data: runtime(_device(data))["energy_p"].item(), fp32=True)


@_GPU
def test_native_grouped_sources_split_images_and_replay(runtime_factory):
    """Cross multiple hash segments, then reuse the graph after relabeling."""
    reference, make = runtime_factory
    n = 2051
    engine = make(24*n, compensated=False)
    assert engine._weights.vector_tables
    rng = torch.Generator().manual_seed(735)
    # Keep two centers close in spatial order and a distinct active triplet
    # at the opposite end. The other atoms expose stale or permuted forces.
    axis = torch.arange(13, dtype=torch.float64)
    xyz = torch.cartesian_prod(axis, axis, axis)[:n]*7 + 12
    xyz[:2] = torch.tensor([[1., 1., 1.], [1.125, 1.125, 1.]])
    sources = torch.arange(2, 19)
    pos = sources.double()
    xyz[sources, 0] = 5.125 + (pos-2)/64
    xyz[sources, 1] = 1. + (pos-10)/16
    xyz[sources, 2] = 1. + (pos%3)/32
    xyz[-3:] = torch.tensor([[112., 112., 112.], [114., 112.5, 112.],
                             [112., 114.5, 112.75]])
    species = torch.where(torch.arange(n)%3 == 0, 7, 31)
    for radius in (32, 0):
        # Give each source 65 distinct images at center zero. All 1105
        # edges lie inside cutoff, so this one row needs several segments.
        images = torch.arange(-radius, radius+1, dtype=torch.float64)/32
        j = torch.cat((sources.repeat_interleave(len(images)), sources,
                       torch.tensor([n-2, n-1, n-1])))
        i = torch.cat((torch.zeros(len(sources)*len(images), dtype=torch.long),
                       torch.ones_like(sources), torch.tensor([n-3, n-3, n-2])))
        shift = xyz.new_zeros(len(i), 3)
        shift[:len(sources)*len(images), 2] = images.repeat(len(sources))
        assert ((i == 0).sum() > 1024) == (radius > 0)
        assert torch.linalg.vector_norm(xyz[j] + shift - xyz[i], dim=1).max() < 5.
        # Both directions, arbitrary edge order and a fresh input atom order.
        perm = torch.randperm(n, generator=rng)
        dest = perm.argsort()
        edges = torch.randperm(2*len(i), generator=rng)
        frame = dict(atomic_number=species[perm], coordinate=xyz[perm],
                     idx_i=dest[torch.cat((i, j))[edges]],
                     idx_j=dest[torch.cat((j, i))[edges]],
                     offset=torch.cat((shift, -shift))[edges],
                     n_atoms=torch.tensor([n]), batch=torch.zeros(n, dtype=torch.long),
                     scaling=torch.eye(3, dtype=torch.float64)[None],
                     volume=xyz.new_tensor([128.**3]))
        expected = _oracle(reference, frame)
        inputs = {k: (t.float() if t.is_floating_point() else t).cuda()
                  for k, t in frame.items()}
        actual = _check(engine(inputs), expected, frame)
        assert engine.captures == 1 and engine.capacity == 24*n
        for key in ("forces", "virial"):
            assert torch.isfinite(actual[key]).all()
            assert (actual[key] - expected[key]).norm() < .01 * expected[key].norm()
        # Check each active region separately in its original input slots.
        for ids in (dest[:19], dest[-3:]):
            force = expected["forces"][ids]
            assert 1e-8 < force.abs().max() < 100.
            assert (actual["forces"][ids] - force).norm() < .01 * force.norm()
        assert torch.count_nonzero(actual["forces"][dest[19:-3]]) == 0


@_GPU
def test_native_grouped_large_candidate_list_and_replay(runtime_factory):
    """Rebuild the source order after the grouped VJP borrowed its buffer."""
    reference, make = runtime_factory
    n = 2051
    grid = np.indices((13, 13, 13)).reshape(3, -1).T[:n]
    positions = grid * 8. + 1.
    positions[1] = positions[0] + [1., 1.25, .5]
    positions[-1] = positions[-2] + [-1., -.5, 1.5]
    atoms = Atoms(numbers=np.where(np.arange(n) % 3, 7, 31), positions=positions,
                  cell=np.eye(3)*128., pbc=True)
    small = batch(atoms)
    assert len(small["idx_i"]) == 4
    # The graph has 240 candidate slots per atom but only four active edges.
    # Add only distant pairs. Their exact contribution and derivative are
    # zero, so the FP64 reference can omit these extra candidates.
    i = torch.arange(n).repeat_interleave(120)
    j = (i + torch.arange(2, 122).repeat(n)) % n
    assert torch.linalg.vector_norm(small["coordinate"][j] - small["coordinate"][i], dim=-1).min() > 5.
    large = dict(small)
    large["idx_i"] = torch.cat((i, j, small["idx_i"]))
    large["idx_j"] = torch.cat((j, i, small["idx_j"]))
    large["offset"] = small["offset"].new_zeros(len(large["idx_i"]), 3)
    rt = make(1, compensated=False)
    for frame, delta in ((large, 0.), (small, .25), (large, -.125)):
        current = small["coordinate"].clone()
        current[1, 0] += delta
        current[-1, 1] -= delta
        physical = dict(small, coordinate=current)
        inputs = dict(frame, coordinate=current)
        expected = _oracle(reference, physical)
        actual = _check(rt(_device(inputs)), expected, physical)
        assert rt.captures == 1
        for ids in ([0, 1], [n-2, n-1]):
            force = expected["forces"][ids]
            assert force.abs().max() > 1e-8
            assert (actual["forces"][ids] - force).norm() < .01 * force.norm()
        assert torch.count_nonzero(actual["forces"][2:-2]) == 0


@_GPU
def test_native_grouped_full_segment_length(runtime_factory):
    """A single neighbor can fill two entire segments and spill into a third."""
    reference, make = runtime_factory
    n = 2051
    xyz = torch.cartesian_prod(*([torch.arange(13, dtype=torch.float64)] * 3))[:n]*8 + 15
    xyz[0] = torch.tensor([1., 1., 1.])
    xyz[-1] = torch.tensor([5.4, 1.25, 1.])
    engine = make(24*n, compensated=False)
    for count in (1024, 1023, 1025):
        i = torch.zeros(count, dtype=torch.long)
        j = torch.full_like(i, n-1)
        shift = xyz.new_zeros(count, 3)
        shift[:, 2] = torch.linspace(-.5, .5, count, dtype=xyz.dtype)
        frame = dict(atomic_number=torch.where(torch.arange(n) % 2 == 0, 7, 31),
                     coordinate=xyz, idx_i=torch.cat((i, j)), idx_j=torch.cat((j, i)),
                     offset=torch.cat((shift, -shift)), n_atoms=torch.tensor([n]),
                     batch=torch.zeros(n, dtype=torch.long), scaling=torch.eye(3, dtype=xyz.dtype)[None],
                     volume=xyz.new_tensor([128.**3]))
        expected = _oracle(reference, frame)
        actual = _check(engine(_device(frame)), expected, frame)
        assert engine.captures == 1
        assert expected["forces"].norm() > 1e-8
        assert (actual["forces"] - expected["forces"]).norm() < .01 * expected["forces"].norm()


@_GPU
@pytest.mark.parametrize("runtime_factory", [32, 64], indirect=True)
@pytest.mark.parametrize("unaligned", ["projection", "next_channel"])
@pytest.mark.parametrize("props", [_PROPS, ("energy",)])
def test_native_compact_body_alignment_fallback(runtime_factory, unaligned, props):
    """Only one center fits in the compact fallback buffer at this size."""
    reference, make = runtime_factory
    rt = make(1, props=props, compensated=False)
    layers = rt._weights.layers
    weight = (layers[1].projection[1] if unaligned == "projection"
              else layers[2].channel[1]).reverse
    source = next(t for t in rt._weights.storage if t.data_ptr() == weight.w)
    storage = source.new_empty(source.numel() + 1)
    storage[1:].copy_(source.flatten())
    weight.w = storage[1:].data_ptr()
    rt._weights.storage.append(storage)
    assert weight.w % 16 == 4
    atoms = Atoms(numbers=[7, 31, 7, 31], cell=np.eye(3)*11., pbc=True,
                  positions=[[0., 0., 0.], [1.5, 1.8, 1.], [3., 0., 0.], [10., 2., 1.]])
    for shift in (0., .1):
        atoms.positions[1, 0] += shift
        frame = batch(atoms)
        expected = _oracle(reference, frame)
        actual = _check(rt(_device(frame)), {k: expected[k] for k in props}, frame)
        assert rt.captures == 1
        if "forces" in props:
            assert (actual["forces"] - expected["forces"]).norm() < .01 * expected["forces"].norm()
        torch.testing.assert_close(actual["energy"], expected["energy"], atol=1e-4, rtol=0)


@_GPU
@pytest.mark.parametrize("width,depth", [(32, 2), (32, 5), (64, 2), (64, 4), (64, 5)])
def test_native_energy_and_force_tape_lifetimes(width, depth):
    """Alternate inactive input banks and cross-layer transforms for both parities."""
    from hotpp.entrypoints.train import get_model
    from hotpp.native_cuda import NativeInference
    from unittests.test_inference import configuration

    cfg = configuration(layers=depth)
    cfg["Model"].update(nEmbedding=width, nHidden=width)
    model = get_model(cfg, [7, 31], 0., [-6.7, -1.9], 10., 3.)
    model.register_buffer("cutoff", torch.tensor(5.))
    model.register_buffer("all_elements", torch.tensor([7, 31]))
    model = model.float().eval().requires_grad_(False)
    reference = copy.deepcopy(model).double()
    device = model.cuda()
    opts = dict(radial_table="inline", compensated=False, capacity_multiple=256)
    full = NativeInference(device, properties=_PROPS, **opts)
    energy = NativeInference(device, properties=("energy",), **opts)
    assert len(full._weights.layers) == len(energy._weights.layers) == depth
    for name in ("left", "tilted", "isolated", "right", "return"):
        frame = _frames()[name]
        data = _device(frame)
        expected = _oracle(reference, frame)
        u = energy(data)["energy_p"].clone()
        actual = _check(full(data), expected, frame)
        torch.testing.assert_close(u.cpu(), expected["energy"], atol=1e-4, rtol=0)
        torch.testing.assert_close(u.cpu(), actual["energy"], atol=1e-4, rtol=0)
        assert (actual["forces"] - expected["forces"]).norm() < .01 * expected["forces"].norm()
        assert full.captures == energy.captures == 1
        assert energy.workspace_bytes < full.workspace_bytes
    # A change of atom count must rebuild both instances for the new sizes.
    for count in (4, 5, 9, 17):
        positions = np.indices((3, 3, 3)).reshape(3, -1).T[:count]*2.2
        frame = batch(Atoms(numbers=np.where(np.arange(count)%2, 7, 31), positions=positions,
                            cell=np.eye(3)*12, pbc=True))
        data = _device(frame)
        captures = full.captures
        expected = _oracle(reference, frame)
        _check(full(data), expected, frame)
        torch.testing.assert_close(energy(data)["energy_p"].cpu(), expected["energy"], atol=1e-4, rtol=0)
        assert full.captures == energy.captures == captures+1
