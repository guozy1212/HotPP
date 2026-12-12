"""End-to-end graph and numerical regression tests for the opt-in backend."""
import copy
import os

import pytest
import torch

from hotpp.inference import PreparedInference, _make_inference_variant
from hotpp.fused_inference import _Projection
from unittests.test_inference import atoms, build, batch, fresh, environment


GPU = pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1",
                         reason="opt in with HOTPP_TEST_CUDA=1")


def test_combined_frozen_projection():
    """Verify packed paths, including the scalar bias and the original norm."""
    model = _make_inference_variant(build("none", 3))
    for block in model.models["main"].en_equivalent_blocks:
        node = block.node_block
        tp = node.graph_conv.tensor_product
        for r, affine in enumerate(node.self_interact.linear_list):
            layers = [layer for spec, layer in zip(tp.combinations, tp.linear_list) if spec[-1] == r]
            values = [torch.randn(7, *([3] * r), layer.linear.in_features, dtype=torch.float64)
                      for layer in layers]
            summed = sum(layer.linear(v) for layer, v in zip(layers, values))
            expected = affine(summed / node.norm_factor).movedim(-1, 1)
            projection = _Projection(node, r)
            torch.testing.assert_close(projection(torch.cat(values, dim=-1)), expected,
                                       rtol=1e-10, atol=1e-11)


def test_invalid_fused_config():
    with pytest.raises(ValueError, match="backend"):
        PreparedInference(None, backend="unknown")
    with pytest.raises(ValueError, match="radial_table"):
        PreparedInference(None, radial_table=True)
    for backend in ("flash", "fused"):
        with pytest.raises(ValueError, match="refreshes"):
            PreparedInference(None, backend=backend, static_input_keys=("idx_j",))
        with pytest.raises(ValueError, match="radial_table"):
            PreparedInference(None, backend=backend, radial_table="inline", fuse_radial=True)


@GPU
@pytest.mark.parametrize("options", [{}, {"radial_table": "inline", "compensated": True}])
def test_flash_alias_and_ase_single_point(options):
    torch.set_float32_matmul_precision("highest")
    model = build("none", 3).float().cuda().eval().requires_grad_(False)
    reference = copy.deepcopy(model).double()
    props = ("energy", "forces", "virial", "stress")
    flash, fused = [
        PreparedInference(model, backend=name, compile_model=False, properties=props, **options)
        for name in ("flash", "fused")
    ]
    assert flash.fused_layers == fused.fused_layers == (0, 1, 2)
    assert flash.radial_table == fused.radial_table == options.get("radial_table", False)
    assert flash.compensated == fused.compensated == options.get("compensated", False)
    frame = atoms()
    first = flash.predict_atoms(frame)
    saved = first["forces_p"].clone()
    for displacement in (0., .023):
        frame.positions[0, 1] += displacement
        expected = reference(batch(frame, device="cuda"), list(props), False)
        direct = fused(batch(frame, device="cuda", dtype=torch.float32))
        predicted = flash.predict_atoms(frame)
        for name in props:
            key = name + "_p"
            torch.testing.assert_close(predicted[key], direct[key], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(predicted[key].double(), expected[key], atol=1e-4, rtol=1e-5)
    assert not torch.equal(saved, predicted["forces_p"])
    assert torch.equal(saved, first["forces_p"])
    assert flash.captures == fused.captures == 1


@GPU
@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("width", [16, 32, 64, 128])
def test_scalar_endpoints(start, width):
    from hotpp.fused_endpoints import endpoint
    from hotpp.fused_topology import build_topology
    n, e = 37, 257
    torch.manual_seed(3104)
    i, j = torch.randint(0, n-1, (2,e), device="cuda")
    topo = build_topology(i, j, n)
    def noise(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)
    x = [noise(n,width)]
    if not start:
        x.extend([noise(n,3,width), noise(n,3,3,width)])
    f = [noise(e,width) for _ in range(3)]
    u = torch.nn.functional.normalize(noise(e,3),dim=-1).detach().requires_grad_()
    ys = endpoint(x, f, u, topo, start)
    inputs = x+f+[u]
    args = [t.detach().double().requires_grad_() for t in inputs]
    v = args[-1]
    moments = [torch.ones_like(v[:,0]), v, v[:,:,None]*v[:,None,:]]
    expected = []
    for r in range(3):
        radial = args[-4+r].view(e,*([1]*r),width)
        result = args[0][j].view(e,*([1]*r),width) if start else args[r][j]
        result = radial * moments[r][...,None] * result
        if not start:
            result = result.reshape(e,-1,width).sum(1)
        expected.append(result.new_zeros((n,*result.shape[1:])).index_add(0,i,result))
    if not start:
        expected = [torch.cat(expected,dim=-1)]
    used = ys[:len(expected)]
    cot = [torch.randn_like(y) for y in used]
    got = torch.autograd.grad(used, inputs, cot)
    want = torch.autograd.grad(expected, args, [a.double() for a in cot])
    for actual, ref in zip((*used,*got),(*expected,*want)):
        torch.testing.assert_close(actual.double(), ref, atol=2e-5, rtol=3e-5)


@GPU
@pytest.mark.parametrize("table,compiled,staged", [
    (False,False,False), (True,True,True), ("inline",True,False),
])
def test_fused_runtime_live_topology(table, compiled, staged):
    torch.set_float32_matmul_precision("highest")
    model = build("none",3).cuda().float().eval().requires_grad_(False)
    saved = copy.deepcopy(model.state_dict())
    reference = copy.deepcopy(model).double()
    props = ["energy","forces","virial","stress"]
    runtime = PreparedInference(model, backend="fused", radial_table=table, properties=props,
                                staged_inputs=staged, static_input_keys=("scaling",) if staged else (),
                                compile_model=compiled, capacity_multiple=8)
    assert runtime.fused_layers == (0,1,2)
    data = batch(device="cuda",dtype=torch.float32)
    data["scaling"][0,0,1] = .017
    def check(b):
        target = reference({k:v.double() if v.is_floating_point() else v
                            for k,v in fresh(b).items()}, props, False)
        result = runtime(b)
        for p in props:
            norm = len(b["coordinate"]) if p in ("energy","virial") else 1
            err = (result[p+"_p"].double()-target[p+"_p"]).abs().max()/norm
            assert err < (1e-4 if p=="energy" else 1e-3), (p,err)
        return result["forces_p"].clone()
    initial = check(data)
    with pytest.raises(ValueError, match="fresh geometry"):
        runtime(dict(data, dij=torch.ones_like(data["idx_i"])))
    with pytest.raises(ValueError, match="integer"):
        runtime(dict(data, idx_i=data["idx_i"].float()))
    with pytest.raises(ValueError, match="edge shape"):
        runtime(dict(data, offset=data["offset"][:-1]))
    for count in (len(data["idx_i"]), 5, 1, len(data["idx_i"])):
        moved = fresh(data)
        moved["coordinate"][0,2] += .014
        order = torch.randperm(len(data["idx_i"]),device="cuda")[:count]
        for k in ("idx_i","idx_j","offset"):
            moved[k] = moved[k][order]
        # Change actual neighbor identities as well as the permutation.
        moved["idx_i"],moved["idx_j"] = moved["idx_j"],moved["idx_i"]
        moved["offset"].neg_()
        assert not torch.equal(check(moved),initial)
        if staged and count == 5:
            invalid = fresh(data)
            invalid["volume"] = invalid["volume"].repeat(2)
            with pytest.raises(ValueError, match="volume"):
                runtime(invalid)
            check(moved)
    check(data)
    assert runtime.captures == 1
    if not compiled:
        more = fresh(data)
        for k in ("idx_i","idx_j","offset"):
            more[k] = torch.cat([data[k]]*3)
        check(more)
        assert runtime.captures == 2
    assert all(torch.equal(t,model.state_dict()[k]) for k,t in saved.items())
