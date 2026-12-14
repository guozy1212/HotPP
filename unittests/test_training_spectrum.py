"""Reciprocal PME training kernel against the differentiable RFFT expression."""
import math
import os

import pytest
import torch


def _reference(density, inverse, frequencies, influence, multiplicity, alpha):
    spectrum = torch.fft.rfftn(density, dim=(-3, -2, -1))
    waves = 2 * math.pi * torch.einsum("xyzk,bjk->bxyzj", frequencies, inverse)
    k2 = waves.square().sum(-1)
    safe = torch.where(k2 == 0, 1., k2)
    green = 4 * math.pi * torch.exp(-safe / (4 * alpha.square())) / safe
    green = torch.where(k2 == 0, 0., green) * influence
    power = spectrum.real.square() + spectrum.imag.square()
    return .5 * (power * green * multiplicity).sum((-3, -2, -1), dtype=torch.float64)


def _case(shape, dc):
    gen = torch.Generator().manual_seed(975)
    cells = torch.tensor([[[6., .7, -.4], [.9, 7., .2], [.1, .2, 6.4]],
                          [[7., 0., .1], [-.1, 6.3, .4], [.6, .5, 7.1]]])
    inverse = torch.linalg.inv(cells).contiguous()
    density = torch.randn((2, *shape), generator=gen) * .02
    if dc:
        density[0].fill_(.5)
        density[1].fill_(-1.)
    x, y, z = shape
    axes = (torch.fft.fftfreq(x, d=1/x), torch.fft.fftfreq(y, d=1/y),
            torch.fft.rfftfreq(z, d=1/z))
    frequencies = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    influence = .8 + torch.rand(frequencies.shape[:-1], generator=gen)
    multiplicity = torch.full_like(axes[2], 2.)
    multiplicity[0] = 1.
    if z % 2 == 0:
        multiplicity[-1] = 1.
    alpha = torch.tensor([.6388])
    # Keep the mixed derivatives visible even with zero power at every
    # nonconstant mode. The density Hessian need not vanish at that point.
    tangent = (torch.randn(density.shape, generator=gen) * .01,
               torch.randn(inverse.shape, generator=gen) * .01)
    return (density, inverse, frequencies, influence, multiplicity, alpha), tangent


def _differentiate(fn, args, tangent):
    density, inverse = (x.detach().requires_grad_() for x in args[:2])
    energy = fn(density, inverse, *args[2:])
    assert energy.shape == (2,) and energy.dtype == torch.float64
    upstream = energy.new_tensor([-.73, 1.17], requires_grad=True)
    inputs = (density, inverse)
    gradients = torch.autograd.grad(energy, inputs, upstream, create_graph=True)
    # Derivatives w.r.t. the incoming multiplier matter when an outer
    # loss depends on other differentiable outputs.
    hvp = torch.autograd.grad(gradients, (*inputs, upstream), tangent)
    return tuple(x.detach().cpu().double() for x in (energy, *gradients, *hvp))


@pytest.mark.skipif(os.environ.get("HOTPP_TEST_CUDA") != "1", reason="opt-in CUDA training test")
@pytest.mark.parametrize("shape,dc", [((9, 10, 11), False), ((10, 11, 12), False),
                                      ((8, 8, 8), True)])
def test_spectrum_energy_gradient_and_hessian_vector_product(shape, dc):
    from hotpp.training_spectrum import spectral_energy

    args, tangent = _case(shape, dc)
    reference = _differentiate(_reference, [x.double() for x in args], [x.double() for x in tangent])
    actual = _differentiate(spectral_energy, [x.cuda() for x in args], [x.cuda() for x in tangent])
    for value, expected in zip(actual, reference):
        torch.testing.assert_close(value, expected, atol=5e-5, rtol=5e-5)
        assert (value - expected).norm() < 1e-5 * expected.norm().clamp_min(1.)
    if dc:
        for value in actual[:3]:
            assert torch.count_nonzero(value) == 0
        assert actual[3].norm() > 1e-5
