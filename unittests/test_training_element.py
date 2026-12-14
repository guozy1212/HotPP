"""Element-dependent layouts must preserve the force-loss parameter gradient."""

import copy

import pytest
import torch
from torch import nn

from hotpp.layer.cutoff import PolynomialCutoff
from hotpp.layer.equivalent import ElementTensorLinear, GraphConvLayer
from hotpp.layer.radial import BesselPoly, MLPPoly
from hotpp.layer.utils import ElementTypeLinear
from hotpp.training_element import element_radial_factors, optimize_element_linears
from hotpp.utils import EnvPara
from unittests.test_inference import environment


def _sample(rows, rank):
    data = dict(atomic_number=torch.tensor([7, 31, 7, 31, 31]),
                idx_i=torch.arange(rows).flip(0).remainder(5))
    # Non-contiguous inputs and a third type without samples in this batch.
    x = torch.randn((rows, 9) + (3,) * rank, dtype=torch.float64)
    return x[:, 1:], data


def _force_objective(linear, x, data):
    def energy(activations):
        output = linear(activations, data)
        return output.square().sum(), output

    dx, result = torch.func.grad(energy, has_aux=True)(x)
    return result, dx, dx.square().sum() + result.square().sum()


@pytest.mark.parametrize("rows,rank", [(0, 0), (5, 0), (19, 0), (5, 1), (5, 2)])
@pytest.mark.parametrize("bias", [False, True])
def test_element_linear_mixed_derivatives(rows, rank, bias):
    cls = ElementTensorLinear if rank else ElementTypeLinear
    reference = cls([7, 31, 8], 8, 4, bias=bias).double()
    block = nn.ModuleList([copy.deepcopy(reference)])
    saved = dict(block.named_parameters())
    state = block.state_dict()
    optimize_element_linears(block)
    assert type(block[0]) is not cls
    assert block.state_dict().keys() == state.keys()
    for name, param in block.named_parameters():
        assert param is saved[name]
    for _ in range(2):
        x, data = _sample(rows, rank)
        actual = _force_objective(block[0], x, data)
        expected = _force_objective(reference, x, data)
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
        g = torch.autograd.grad(actual[-1], tuple(block.parameters()))
        ref = torch.autograd.grad(expected[-1], tuple(reference.parameters()))
        torch.testing.assert_close(g, ref, atol=1e-11, rtol=1e-11)
        with torch.no_grad():
            reference.weights.add_(.01)
            block[0].weights.add_(.01)


def test_keep_specialized_indexing_and_large_species_sets():
    class CustomLinear(ElementTypeLinear):
        def get_indices(self, input_features, batch_data):
            return batch_data["types"]

    layers = nn.ModuleList([CustomLinear([7, 31], 32, 8),
                            ElementTypeLinear(list(range(10)), 32, 8)])
    originals = tuple(layers)
    optimize_element_linears(layers)
    assert tuple(layers) == originals


def test_element_projection_dynamic_fullgraph():
    reference = ElementTypeLinear([7, 31], 8, 4, bias=False).double()
    block = nn.ModuleList([copy.deepcopy(reference)])
    optimize_element_linears(block)
    kernel = torch.compile(_force_objective, backend="aot_eager", dynamic=True, fullgraph=True)
    for rows in (19, 12):
        x, data = _sample(rows, 0)
        actual = kernel(block[0], x, data)
        expected = _force_objective(reference, x, data)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual[-1], block[0].weights),
                                   torch.autograd.grad(expected[-1], reference.weights))


def _convolution(mode, hidden, cutoff=True):
    EnvPara.ELEMENT_MODE = mode
    envelope = PolynomialCutoff(5., 5) if cutoff else None
    radial = MLPPoly(hidden, BesselPoly(5., 8), cutoff_fn=envelope)
    return GraphConvLayer(radial, envelope, 8, 8).double()


def _radial_loss(conv, distance, data, fused):
    def objective(d):
        if fused:
            factors = element_radial_factors(conv, d, data)
        else:
            radial = conv.radial_fn(d)
            factors = tuple(m(radial, data) for m in conv.rbf_mixing_list)
        return sum(x.square().sum() for x in factors), factors

    gradient, result = torch.func.grad(objective, has_aux=True)(distance)
    return result, gradient, gradient.square().sum()


@pytest.mark.parametrize("mode", ["none", "node_i"])
@pytest.mark.parametrize("hidden,cutoff", [([8], False), ([13, 8], True)])
def test_radial_mixed_derivatives(mode, hidden, cutoff):
    conv = _convolution(mode, hidden, cutoff)
    if mode == "node_i":
        # A distinct mapping for each order must survive packing.
        table = conv.rbf_mixing_list[1].linear.atomic_number_to_type
        table[[7, 31]] = table[[31, 7]]
    reference = copy.deepcopy(conv)
    args = tuple(conv.radial_fn.parameters()) + tuple(conv.rbf_mixing_list.parameters())
    for rows in (17, 9):
        _, data = _sample(rows, 0)
        distance = torch.linspace(.2, 5.2, rows, dtype=torch.float64)
        actual = _radial_loss(conv, distance, data, True)
        expected = _radial_loss(reference, distance, data, False)
        assert len(actual[0]) == 3 and all(v.is_contiguous() for v in actual[0])
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
        baseline = tuple(reference.radial_fn.parameters()) + tuple(reference.rbf_mixing_list.parameters())
        torch.testing.assert_close(torch.autograd.grad(actual[-1], args),
                                   torch.autograd.grad(expected[-1], baseline),
                                   atol=1e-11, rtol=1e-11)
        optimize_element_linears(conv)
        with torch.no_grad():
            conv.radial_fn.mlp[-1].weight.add_(.05)
            reference.radial_fn.mlp[-1].weight.add_(.05)


def test_radial_dynamic_fullgraph():
    conv = _convolution("node_i", [13, 8])
    optimize_element_linears(conv)
    kernel = torch.compile(_radial_loss, backend="aot_eager", dynamic=True, fullgraph=True)
    for rows in (17, 11):
        _, data = _sample(rows, 0)
        distance = torch.linspace(.2, 5.2, rows, dtype=torch.float64)
        actual = kernel(conv, distance, data, True)
        expected = _radial_loss(conv, distance, data, False)
        torch.testing.assert_close(actual, expected)
        args = tuple(conv.radial_fn.parameters()) + tuple(conv.rbf_mixing_list.parameters())
        torch.testing.assert_close(torch.autograd.grad(actual[-1], args),
                                   torch.autograd.grad(expected[-1], args))


def test_biased_radial_mixing_falls_back():
    conv = _convolution("node_i", [8, 8])
    conv.rbf_mixing_list[1].linear.bias = nn.Parameter(torch.zeros(2, 8))
    assert element_radial_factors(conv, torch.ones(2), {}) is None
