"""Trace-free Cartesian quadrupoles in the PME charge density."""
import torch


def traceless(moment: torch.Tensor) -> torch.Tensor:
    """Apply the same projection in both passes of split PME training."""
    trace = moment.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, device=moment.device, dtype=moment.dtype)
    return moment - trace[:, None, None] * eye / 3


def hessian_weights(x, order):
    if order != 7:
        raise ValueError("Quadrupole PME requires interpolation_order=7")
    x2, x3, x4 = x.square(), x.pow(3), x.pow(4)
    # Second derivatives of the same centered cardinal B-splines as PME.
    return torch.stack([
        (120 - 960*x + 2880*x2 - 3840*x3 + 1920*x4) / 46080,
        (4440 - 9600*x + 2880*x2 + 7680*x3 - 5760*x4) / 23040,
        (948 + 4128*x - 4896*x2 - 1920*x3 + 2880*x4) / 4608,
        (-924 + 2016*x2 - 960*x4) / 1152,
        (948 - 4128*x - 4896*x2 + 1920*x3 + 2880*x4) / 4608,
        (4440 + 9600*x + 2880*x2 - 7680*x3 - 5760*x4) / 23040,
        (120 + 960*x + 2880*x2 + 3840*x3 + 1920*x4) / 46080,
    ])


def assign(Q, inverse, grid, shifts, weights, gradients, hess):
    """Return 1/2 Q:H(W) on each stencil, with a shared or per-atom inverse cell."""
    # Only the symmetric part contracts with a Hessian. Keep the original
    # trace-free tensor, including its antisymmetric part, for the self term.
    transform = inverse * grid
    frac = transform.transpose(-2, -1) @ ((Q + Q.transpose(-2, -1)) * .5) @ transform
    sx, sy, sz = shifts.unbind(0)
    x, y, z = weights[sx, :, 0], weights[sy, :, 1], weights[sz, :, 2]
    dx, dy, dz = gradients[sx, :, 0], gradients[sy, :, 1], gradients[sz, :, 2]
    diagonal = (frac[:, 0, 0] * hess[sx, :, 0] * y * z
                + frac[:, 1, 1] * x * hess[sy, :, 1] * z
                + frac[:, 2, 2] * x * y * hess[sz, :, 2])
    return (.5 * diagonal + frac[:, 0, 1] * dx * dy * z
            + frac[:, 0, 2] * dx * y * dz + frac[:, 1, 2] * x * dy * dz)


def self_energy(norm_squared, alpha):
    return -2 * alpha.pow(5) * norm_squared / (5 * torch.pi**0.5)
