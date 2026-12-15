"""Bounded native inference on changing frames with synthetic weights."""
import copy
import os
from unittest.mock import Mock

import pytest
import torch

from hotpp.entrypoints.train import get_model
from hotpp.inference import PreparedInference
from hotpp.native_cuda import NativeInference
from unittests.test_fused_trajectory import _frames
from unittests.test_inference import configuration, environment
from unittests.test_native_cuda import _PROPS, _check, _device, _oracle


_GPU = pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="explicit GPU opt-in")


def _model(width, depth):
    cfg = configuration(layers=depth)
    cfg["Model"].update(nEmbedding=width, nHidden=width)
    model = get_model(cfg, [7, 31], 0., [-6.7, -1.9], 10., 3.)
    model.register_buffer("cutoff", torch.tensor(5.))
    model.register_buffer("all_elements", torch.tensor([7, 31]))
    return model.float().eval().requires_grad_(False)


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, 2**64])
def test_invalid_native_workspace(invalid):
    with pytest.raises(ValueError, match="workspace_limit_bytes"):
        NativeInference(None, workspace_limit_bytes=invalid)


def _copies(frame, ref, copies, rng):
    """Disjoint translated copies allow a small, independent FP64 oracle."""
    n = len(frame["coordinate"])
    indices = torch.arange(copies)
    delta = torch.stack((indices % 13, (indices // 13) % 13, indices // 169), 1) * 32.
    order = torch.randperm(n*copies, generator=rng)
    rank = order.argsort()
    edges = torch.randperm(len(frame["idx_i"])*copies, generator=rng)
    d = dict(frame)
    d["coordinate"] = (frame["coordinate"][None] + delta[:, None]).reshape(-1, 3)[order]
    d["atomic_number"] = frame["atomic_number"].repeat(copies)[order]
    d["batch"] = frame["batch"].repeat(copies)
    d["n_atoms"] = frame["n_atoms"] * copies
    d["volume"] = frame["volume"] * copies
    d["offset"] = frame["offset"].repeat(copies, 1)[edges]
    for key in ("idx_i", "idx_j"):
        d[key] = rank[(frame[key] + n*indices[:, None]).flatten()[edges]]
    expected = dict(ref, energy=ref["energy"] * copies, virial=ref["virial"] * copies,
                    forces=ref["forces"].repeat(copies, 1)[order])
    return d, expected


@_GPU
@pytest.mark.parametrize("width,depth,keep", [(32, 5, 1), (64, 5, 2), (32, 7, 3), (64, 3, 1)])
def test_checkpointed_adjoint_on_reordered_frames(width, depth, keep):
    # Partial tiles, excess capacity and both sizes of grouped backward on
    # capable GPUs. Rebuild the permutation and reverse CSR on every replay.
    copies = 2341 if (width, depth) == (64, 5) else 1171
    n = 7*copies
    options = dict(backend="native_cuda", radial_table="inline", properties=_PROPS,
                   capacity_factor=1., capacity_multiple=24*n)
    model = _model(width, depth)
    oracle = copy.deepcopy(model).double()
    full = PreparedInference(model.cuda(), **options)
    rng = torch.Generator().manual_seed(719)
    frames = _frames()
    for k, name in enumerate(("left", "isolated", "tilted", "shuffled", "return")):
        small = frames[name]
        data, expected = _copies(small, _oracle(oracle, small), copies, rng)
        device = _device(data)
        baseline = _check(full(device), expected, data)
        if not k:
            size = full.native.workspace_bytes
            assert full.native.retained_layers == 0 and full.native.full_workspace_bytes == size
            # One rolling plan stores 27 + 26*K columns, full uses 15 +
            # 26*(depth-1). Leave two columns of slack for allocation alignment.
            saved = 15 + 26*(depth-1) - (27 + 26*keep)
            cap = size - (saved-2)*n*width*4
            limited = PreparedInference(model, workspace_limit_bytes=cap, **options)
            assert limited.fresh_native().native.workspace_limit_bytes == cap
        actual = _check(limited(device), expected, data)
        assert limited.native.retained_layers == keep
        assert limited.native.full_workspace_bytes == size
        assert limited.native.workspace_bytes <= cap < size
        assert limited.captures == full.captures == 1
        for key in ("forces", "virial"):
            error = (actual[key] - baseline[key]).norm()
            assert error < .001 * expected[key].norm()


@_GPU
@pytest.mark.parametrize("compensated", [False, True])
@pytest.mark.parametrize("width", [32, 64])
def test_inline_five_layer_replay(width, compensated, monkeypatch):
    """Exercise partial groups, changing atom labels, and the one-layer tape."""
    if compensated and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("compensated Tensor Core path requires SM80+")
    copies = 1171  # 8197 atoms, with an incomplete five-center tile.
    model = _model(width, 5)
    oracle = copy.deepcopy(model).double()
    options = dict(radial_table="inline", compensated=compensated,
                   capacity_factor=1., capacity_multiple=24*7*copies)
    full = NativeInference(model.cuda(), properties=_PROPS, **options)
    energy = NativeInference(model, properties=("energy",), **options)
    assert full.compensated == energy.compensated == compensated
    # A stale library silently falls back to the ordinary entry point.
    prepare = Mock(wraps=full._lib.hotpp_prepare_sized_tc)
    monkeypatch.setattr(full._lib, "hotpp_prepare_sized_tc", prepare)
    rng = torch.Generator().manual_seed(339)
    frames = _frames()
    for i, name in enumerate(("left", "tilted", "isolated", "return")):
        frame = frames[name]
        data, expected = _copies(frame, _oracle(oracle, frame), copies, rng)
        device = _device(data)
        _check(full(device), expected, data)
        _check(energy(device), {"energy": expected["energy"]}, data)
        if not i:
            cap = full.workspace_bytes - 64*len(data["coordinate"])*width*4
            limited = NativeInference(model, properties=_PROPS, workspace_limit_bytes=cap, **options)
        _check(limited(device), expected, data)
        assert limited.retained_layers == 1 and limited.workspace_bytes <= cap
        assert full.captures == limited.captures == energy.captures == 1
    assert prepare.called == compensated


@_GPU
@pytest.mark.parametrize("width", [32, 64])
def test_prefix_reconstruction_with_unaligned_projection(width):
    """The fallback tile and its output must not overwrite the incoming gradients."""
    model = _model(width, 5)
    oracle = copy.deepcopy(model).double()
    full = NativeInference(model.cuda(), properties=_PROPS)
    frames = _frames()
    full(_device(frames["left"]))
    limit = full.workspace_bytes - 60*7*width*4
    small = NativeInference(model, properties=_PROPS, workspace_limit_bytes=limit)
    # Force the non-fused projection for an unsaved layer and for the final
    # layer of a prefix. Both use the rolling input buffers as scratch.
    for h in (1, 2):
        w = small._weights.layers[h].projection[1].reverse
        original = next(t for t in small._weights.storage if t.data_ptr() == w.w)
        data = original.new_empty(original.numel() + 1)
        data[1:].copy_(original.flatten())
        small._weights.storage.append(data)
        w.w = data[1:].data_ptr()
    for name in ("left", "tilted", "isolated", "shuffled"):
        data = frames[name]
        expected = _oracle(oracle, data)
        got = _check(small(_device(data)), expected, data)
        assert small.retained_layers == 1 and small.workspace_bytes <= limit
        assert (got["forces"] - expected["forces"]).norm() < .01 * expected["forces"].norm()


@_GPU
def test_impossible_workspace_cap_and_retry():
    model = _model(32, 5).cuda()
    d = _device(_frames()["left"])
    with pytest.raises(ValueError, match="workspace_limit_bytes"):
        PreparedInference(model, backend="flash", workspace_limit_bytes=1024)
    rt = NativeInference(model, workspace_limit_bytes=1)
    with pytest.raises(RuntimeError, match="workspace needs at least"):
        rt(d)
    assert rt.captures == rt.workspace_bytes == rt.full_workspace_bytes == 0
    assert rt.inputs is rt.outputs is None
    rt.workspace_limit_bytes = 64 << 20
    assert torch.isfinite(rt(d)["forces_p"]).all()
    assert rt.captures == 1 and 0 < rt.workspace_bytes <= rt.workspace_limit_bytes


@_GPU
@pytest.mark.parametrize("table", ["inline", False])
def test_width32_small_frame_without_repacked_weights(table, monkeypatch):
    # The C++ API may receive ordinary [interval, coefficient, rank, channel]
    # tables. Tiny structures also exercise the non-compact message path.
    from hotpp.native_cuda._binding import Weights
    from unittests.test_native_cuda import _boundary_frames

    monkeypatch.setattr(Weights, "prepare_layout", lambda self, lib: None)
    model = _model(32, 5)
    oracle = copy.deepcopy(model).double()
    rt = NativeInference(model.cuda(), properties=_PROPS, radial_table=table)
    assert not rt._weights.vector_tables
    for frame in (*_boundary_frames(), _frames()["right"]):
        _check(rt(_device(frame)), _oracle(oracle, frame), frame)


@_GPU
@pytest.mark.parametrize("width,slots", [(32, 24), (32, 56)])
def test_directed_replay_and_property_subsets(width, slots):
    """Replay with sparse one-way rows, shuffled labels and periodic offsets."""
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("compensated Tensor Core path requires SM80+")
    frames = _frames()
    # Only one of 21 atoms has outgoing edges. At least one whole group
    # is empty even after spatial sorting. Its neighbors still receive force.
    f = frames["left"]
    edge = torch.nonzero(f["offset"].abs().sum(1) > 0)[0, 0].item()
    sparse = dict(f, coordinate=torch.cat([f["coordinate"] + 32.*i for i in range(3)]),
                  atomic_number=f["atomic_number"].repeat(3), n_atoms=3*f["n_atoms"],
                  batch=f["batch"].repeat(3))
    for key in ("idx_i", "idx_j", "offset"):
        sparse[key] = f[key][[edge, edge]]
    n = 8211  # Partial groups above the spatial sort threshold.
    model = _model(width, 5)
    oracle = copy.deepcopy(model).double()
    options = dict(radial_table="inline", compensated=True, capacity_factor=1.,
                   capacity_multiple=slots*n)
    model.cuda()
    full = NativeInference(model, properties=_PROPS, **options)
    energy = NativeInference(model, properties=("energy",), **options)
    force = NativeInference(model, properties=("forces",), **options)
    rng = torch.Generator().manual_seed(853)
    for i, frame in enumerate((f, frames["shuffled"], sparse, frames["isolated"], frames["return"])):
        data, expected = _copies(frame, _oracle(oracle, frame), n//len(frame["coordinate"]), rng)
        device = _device(data)
        _check(full(device), expected, data)
        _check(energy(device), {"energy": expected["energy"]}, data)
        _check(force(device), {"forces": expected["forces"]}, data)
        if not i:
            budget = full.workspace_bytes - 64*n*width*4
            limited = NativeInference(model, properties=_PROPS, workspace_limit_bytes=budget, **options)
        _check(limited(device), expected, data)
        assert limited.retained_layers == 1 and limited.workspace_bytes <= budget
        assert all(r.captures == 1 and r.capacity == slots*n for r in (full, energy, force, limited))
