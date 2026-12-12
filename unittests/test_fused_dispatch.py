"""Replay eligibility, frozen coefficients and geometry refresh at production widths."""
import copy
import os

import numpy as np
import pytest
import torch
from ase import Atoms

from hotpp.fused_inference import _ChannelMap
from hotpp.fused_message import _center_adjoint, _forward_schedule
from hotpp.inference import PreparedInference
from unittests.test_fused_trajectory import _model
from unittests.test_inference import batch, environment, fresh


def test_dispatch_and_precision_contract():
    assert not _center_adjoint(4096, 4096*8, 64)
    assert _center_adjoint(4096, 4096*40, 64)
    assert _forward_schedule(4096, 4096*8, 64)[0] in (1, 2, 4)
    assert _forward_schedule(4096, 4096*8, 32)[0] == 0
    assert _forward_schedule(100, 4000, 64)[0] == 0
    with pytest.raises(ValueError, match="Compensated"):
        PreparedInference(None, compensated=True)


def test_projection_threshold_uses_flattened_rows():
    original = torch.nn.Linear(64, 64).requires_grad_(False)
    layer = _ChannelMap(original)
    seen = []
    layer.matrix.register_forward_hook(lambda module, args, output: seen.append(args[0].shape))
    for count in (455, 456):
        x = torch.randn(count, 64, 9).transpose(1, 2)
        torch.testing.assert_close(layer(x), original(x))
    assert seen == [(4104, 64)]


@pytest.mark.skipif(os.getenv("HOTPP_TEST_CUDA") != "1", reason="GPU opt-in")
@pytest.mark.parametrize("spacing,dense", [(3.57, False), (2.51, True)])
def test_dispatch_moving_structure(spacing, dense, request):
    # The same topology capacity will see different pairs and row lengths.
    before = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(before))
    torch.set_float32_matmul_precision("highest")
    rng = np.random.default_rng(8391)
    xyz = np.indices((8,8,8)).reshape(3,-1).T*spacing
    n = len(xyz)
    a = Atoms(numbers=rng.choice([7,31],n),positions=xyz,cell=spacing*8*np.eye(3),pbc=True)
    model = _model(64).cuda()
    saved = {k:t.clone() for k,t in model.state_dict().items()}
    oracle = copy.deepcopy(model).double()
    props = ["energy","forces","virial","stress"]
    rt = PreparedInference(model,backend="fused",radial_table="inline",
                           compensated=True,compile_model=False,staged_inputs=True,
                           static_input_keys=("scaling",),capacity_factor=1.3,
                           properties=props)
    assert rt.fused_layers == (0,1,2)
    assert rt._lr_main.en_equivalent_blocks[1].node_block.maps[2].compensated.packed
    displacements = rng.normal(0,.055,size=xyz.shape)
    counts = []
    for delta in (1.,.4,1.2,1.):
        a.positions = xyz + displacements*delta
        a.wrap()
        inputs = batch(a, device="cuda")
        expected = oracle(fresh(inputs),props,False)
        counts.append(len(inputs["idx_i"]))
        actual = rt(inputs)
        for key in props:
            scale = {"energy":1/n,"forces":1.,"virial":1/n,"stress":a.get_volume()/n}[key]
            err = float((actual[key+"_p"].double()-expected[key+"_p"].detach()).abs().max())*scale
            assert err < (1e-4 if key=="energy" else 1e-3), (key,err)
    assert _center_adjoint(n,rt.capacity,64) == dense
    assert len(set(counts)) > 1 and rt.captures == 1
    assert all(torch.equal(saved[k],v) for k,v in model.state_dict().items())
