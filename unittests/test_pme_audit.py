"""Independent FP64 oracle for legacy PME, without charge conditioning."""
import itertools
import pytest
import torch
from hotpp.model.pme import DifferentiablePME
from unittests.test_long_range import environment, reciprocal_inputs


def full_reciprocal(data, alpha, norm, background=False):
    # Independent full integer cube, no production wave/grid/Green helpers.
    cell, r = data['cell'][0], data['coordinate']
    indices = torch.tensor(list(itertools.product(range(-10,11), repeat=3)), dtype=r.dtype)
    indices = indices[indices.square().sum(1) > 0]
    k = 2*torch.pi*torch.linalg.solve(cell, indices.T).T
    k2 = k.square().sum(1)
    q, d = data['charge_p'], data['dipole_pme_p']
    amplitude = q[:, None] + 1j * (d @ k.T)
    if 'quadrupole_p' in data:
        Q = data['quadrupole_p']
        amplitude = amplitude - .5 * torch.einsum('ka,nab,kb->nk', k, Q, k)
    structure = (amplitude * torch.exp(1j * (r @ k.T))).sum(0)
    volume = torch.linalg.det(cell).abs()
    energy = 2*torch.pi/volume*(torch.exp(-k2/(4*alpha**2))/k2*structure.abs().square()).sum()
    energy = energy-alpha/torch.pi**.5*q.square().sum()-2*alpha**3/(3*torch.pi**.5)*d.square().sum()
    if 'quadrupole_p' in data:
        energy = energy - 2 * alpha**5 * Q.square().sum() / (5 * torch.pi**.5)
    if background:
        energy = energy-torch.pi*q.sum().square()/(2*alpha**2*volume)
    return norm*energy


@pytest.mark.parametrize('skew', [False, True])
@pytest.mark.parametrize('net_charge', [0., 1.7, -2.3])
def test_pme_independent_convergence_and_derivatives(skew, net_charge):
    background = False
    data = reciprocal_inputs(('charge','dipole'))
    if not skew:
        data['cell'] = torch.diag(torch.tensor([6.1,6.4,6.8], dtype=torch.float64))[None].requires_grad_()
    data['charge_p'] = (data['charge_p']+net_charge/4).requires_grad_()
    data['dipole_pme_p'].requires_grad_()
    kernel = DifferentiablePME(.28, .65, interpolation_order=7, self_interaction=True,
                              norm_factor=14.3996454784255).double()
    expected = full_reciprocal(data, kernel.alpha, kernel.norm_factor, background)
    inputs = [data[name] for name in ('coordinate','cell','charge_p','dipole_pme_p')]
    oracle_grad = torch.autograd.grad(expected.sum(), inputs, retain_graph=True)
    errors = []
    for grid in (12, 20, 32):
        kernel.explicit_grid_size = (grid, grid+1, grid+3)
        actual = kernel(data)
        errors.append(abs((actual-expected).item()))
    assert errors[-1] < errors[0]
    torch.testing.assert_close(actual.reshape(()), expected.reshape(()), atol=2e-5, rtol=2e-6)
    for grad, ref in zip(torch.autograd.grad(actual.sum(), inputs), oracle_grad):
        torch.testing.assert_close(grad, ref, atol=2e-5, rtol=2e-5)
