"""Frozen radial contracts. TRITON_INTERPRET=1 exercises the kernels on CPU."""

import copy
import os
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hotpp.fused_radial import _radial, build_radial, triton
from hotpp.layer.cutoff import CosineCutoff, PolynomialCutoff, SmoothCosineCutoff
from hotpp.layer.radial import BesselPoly, MLPPoly
from hotpp.layer.utils import ElementIndependentLinear

if triton is not None:
    import triton.language as tl

    from hotpp.fused_radial_inline import inline_factors, validate_inline

    @triton.jit
    def _sample_inline(D, TABLE, OUT, C: tl.constexpr, ORIGIN: tl.constexpr,
                       SCALE: tl.constexpr, CUT: tl.constexpr, POWER: tl.constexpr,
                       START: tl.constexpr, VJP: tl.constexpr):
        e = tl.program_id(0)
        c = tl.arange(0, C)
        values = inline_factors(D, TABLE, e, c, C, ORIGIN, SCALE, CUT, POWER, START, VJP)
        for i in tl.static_range(6):
            tl.store(OUT + (e*6 + i)*C + c, values[i])


def _block(width, cutoff, activation=None):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(727)
        radial = MLPPoly([16, 24, 16], BesselPoly(5.1), activation or nn.SiLU(), cutoff)
        radial.requires_grad_(False)
        mixing = [SimpleNamespace(linear=ElementIndependentLinear(16, width, False)
                                  .requires_grad_(False)) for _ in range(3)]
    conv = SimpleNamespace(radial_fn=radial, rbf_mixing_list=mixing)
    return SimpleNamespace(used_radial_ways=[0, 1, 2], graph_conv=conv)


def _exact(block, d):
    conv = copy.deepcopy(block.graph_conv)
    y = conv.radial_fn.double()(d)
    return tuple(mix.linear.double()(y, {}) for mix in conv.rbf_mixing_list)


def _check(block, d, apply):
    inputs = d.detach().requires_grad_()
    ref_inputs = d.detach().double().requires_grad_()
    actual = apply(inputs)
    expected = _exact(block, ref_inputs)
    cotangents = []
    for i, (got, ref) in enumerate(zip(actual, expected)):
        assert got.is_contiguous() and got.dtype == torch.float32
        torch.testing.assert_close(got.double(), ref, rtol=2e-5, atol=4e-7)
        cotangents.append(torch.sin(torch.arange(got.numel()).reshape_as(got) + i))
    grad, = torch.autograd.grad(actual, inputs, cotangents)
    oracle, = torch.autograd.grad(expected, ref_inputs, [g.double() for g in cotangents])
    torch.testing.assert_close(grad.double(), oracle, rtol=3e-5, atol=3e-6)
    inactive = inputs >= block.graph_conv.radial_fn.cutoff_fn.cutoff
    assert all(torch.count_nonzero(g[inactive]) == 0 for g in actual)
    assert torch.count_nonzero(grad[inactive]) == 0


@pytest.mark.parametrize("width,cutoff", [
    (7, PolynomialCutoff(5.1, 1)), (16, PolynomialCutoff(5., 5)),
    (32, CosineCutoff(5.)), (64, SmoothCosineCutoff(5., 3.1)),
])
def test_frozen_values_and_distance_gradient(width, cutoff):
    block = _block(width, cutoff)
    original = copy.deepcopy(block.graph_conv.radial_fn.state_dict())
    module = build_radial(block)
    d = torch.cat((torch.tensor([0., 1e-8, 1e-5, 3.1, 4.999999, 5., 5.1, 6., 100.]),
                   torch.linspace(0., 5.2, 2113)))
    _check(block, d, module)
    assert not list(module.parameters()) and module.table.dtype == torch.float32
    for key, value in block.graph_conv.radial_fn.state_dict().items():
        assert torch.equal(value, original[key])
    assert all(t.shape == (0, width) for t in module(d[:0]))


def test_tanh_and_noncontiguous_edges():
    block = _block(13, PolynomialCutoff(5., 5), nn.Tanh())
    _check(block, torch.linspace(0., 6., 272)[::2], build_radial(block))


def test_unsupported_or_unsafe_inputs_fail_before_inference():
    with pytest.raises(ValueError, match="smooth"):
        build_radial(_block(8, CosineCutoff(5.), nn.ReLU()))
    block = _block(8, CosineCutoff(5.))
    with pytest.raises(ValueError, match="FP32 distance"):
        build_radial(block)(torch.ones(3, dtype=torch.float64))
    freq = block.graph_conv.radial_fn.radial_fn.freqs
    freq.requires_grad_(True)
    with pytest.raises(ValueError, match="Frozen"):
        build_radial(block)
    freq.requires_grad_(False).fill_(1e6)
    with pytest.raises(ValueError, match="FP64"):
        build_radial(block)
    block.used_radial_ways = [0, 1]
    with pytest.raises(ValueError, match="orders"):
        build_radial(block)


@pytest.mark.skipif(_radial is None or os.getenv("TRITON_INTERPRET") != "1",
                    reason="Run with TRITON_INTERPRET=1 for CPU kernel emulation")
@pytest.mark.parametrize("width,cutoff", [
    (7, PolynomialCutoff(5., 1)), (16, PolynomialCutoff(5., 5)),
    (32, CosineCutoff(5.)), (64, SmoothCosineCutoff(5., 3.1)),
])
def test_kernel_interpreter(width, cutoff):
    block = _block(width, cutoff)
    m = build_radial(block)
    d = torch.cat((torch.tensor([0., 1e-8, 3.1, 4.999999, 5., 5.1]), torch.linspace(0., 6., 61)))

    def apply(x):
        return _radial(x, m.table, m.scale, m.cutoff, m.power, m.start)

    _check(block, d, apply)
    if width == 16:
        _check(block, d, torch.compile(apply, backend="aot_eager", fullgraph=True))


@pytest.mark.skipif(triton is None, reason="Triton not installed")
def test_inline_metadata():
    d = torch.zeros(16)
    table = torch.empty(641, 4, 3, 16)
    args = (128, 5., 5, 0., 16, 16, d.device)
    validate_inline(d, table, *args)
    for bad_d, bad_table in [(d.double(), table), (d, table[:-1]), (d, table.double()),
                             (d, table.transpose(2, 3)), (torch.zeros(32)[::2], table)]:
        with pytest.raises(ValueError):
            validate_inline(bad_d, bad_table, *args)
    with pytest.raises(ValueError):
        validate_inline(d, table, 128, 5., 0, 5., 16, 16, d.device)


@pytest.mark.skipif(triton is None or os.getenv("TRITON_INTERPRET") != "1",
                    reason="Run with TRITON_INTERPRET=1 for CPU kernel emulation")
@pytest.mark.parametrize("cutoff", [PolynomialCutoff(5., 5), SmoothCosineCutoff(5., 3.1)])
def test_inline_values_and_slopes(cutoff):
    m = build_radial(_block(16, cutoff))
    d = torch.tensor([0., 1e-8, 0.0001, 1.11, 2., 3.1, 4.5, 4.999999, 5., 6.])
    values, slopes = torch.func.jvp(m, (d,), (torch.ones_like(d),))
    out = torch.empty(d.numel(), 6, 16)
    for vjp in (True, False):
        _sample_inline[(d.numel(),)](d, m.table, out, 16, m.table.shape[0]-1, m.scale,
                                     m.cutoff, m.power, m.start, vjp)
        torch.testing.assert_close(out[:, :3], torch.stack(values, dim=1), atol=2e-7, rtol=2e-6)
        if vjp:
            torch.testing.assert_close(out[:, 3:], torch.stack(slopes, dim=1), atol=2e-7, rtol=2e-6)
        else:
            assert torch.count_nonzero(out[:, 3:]) == 0
