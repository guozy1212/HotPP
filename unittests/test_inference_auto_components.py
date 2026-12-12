"""Automatic routing must preserve the complete energy and its derivatives."""
import copy
import os

import pytest
import torch

from hotpp.inference import PreparedInference
from hotpp.layer.activate import TensorTanh
from hotpp.model.repulsion import TwoBody
from hotpp.native_cuda.compatibility import flash_reason
from unittests.test_fused_trajectory import _model
from unittests.test_inference import batch, environment, fresh
from unittests.test_inference_auto import _device, _precision
from unittests.test_long_range import batch as periodic_batch
from unittests.test_long_range_inference import build as long_range
from unittests.test_native_cuda import _check


_PROPS = ["energy", "forces", "virial"]


def _repulsive_model():
    model = _model(64)
    main = model.models["main"]
    pair = TwoBody(main.embedding_layer, main.radial_fn.cutoff_fn, k_max=2)
    # MultiAtomicModule sums only the targets declared by each component.
    pair.target_way = {"site_energy": 0}
    with torch.no_grad():
        pair.poly_layer.weight.zero_()
        pair.poly_layer.bias.fill_(.4)
    model.models["repulsion"] = pair
    return model.eval().requires_grad_(False)


def _reference(model, frame):
    result = model(fresh(frame), _PROPS, create_graph=False)
    return {key: result[key + "_p"].detach() for key in _PROPS}


def test_repulsion_changes_all_three_observables():
    model = _repulsive_model()
    assert "TwoBody" in flash_reason(model)
    full = _reference(model.double(), batch())
    del model.models["repulsion"]
    without_pair = _reference(model, batch())
    for key in _PROPS:
        assert (full[key] - without_pair[key]).abs().max() > .01, key


@pytest.mark.parametrize("method", ["ewald", "pme"])
def test_long_range_requires_flash(method):
    assert "long-range" in flash_reason(long_range(method).float())


def test_nonstandard_hidden_activation_requires_flash():
    model = _model(64)
    layers = model.models["main"].en_equivalent_blocks
    layers[1].node_block.non_linear.activate_list[1] = TensorTanh(64)
    assert "TensorSilu" in flash_reason(model)


@pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="explicit GPU opt-in")
@pytest.mark.parametrize("component", ["repulsion", "ewald", "pme"])
def test_auto_flash_keeps_complete_model(component):
    if component == "repulsion":
        model, frame = _repulsive_model(), batch()
    else:
        # The DPA4C template retains the complete rank-two first block,
        # so Flash can fuse it while preserving both multipole heads.
        model = long_range(component).float().eval().requires_grad_(False)
        frame = {k: v for k, v in periodic_batch().items()
                 if not k.endswith(("_t", "_weight"))}
    oracle = copy.deepcopy(model).double()
    reason = flash_reason(model)
    runtime = PreparedInference(model.cuda(), backend="auto", radial_table="inline",
                                properties=_PROPS, compile_model=False, capacity_multiple=16)
    assert runtime.requested_backend == "auto" and runtime.backend == "flash"
    assert runtime.fallback_reason == reason and runtime.fused_layers
    for shift in (0., .031):
        data = fresh(frame)
        data["coordinate"][0, 0] += shift
        for k, v in data.items():
            if v.is_floating_point():
                data[k] = v.float().double()
        ref = _reference(oracle, data)
        _check(runtime(_device(data)), ref, data)
        assert runtime.captures == 1
