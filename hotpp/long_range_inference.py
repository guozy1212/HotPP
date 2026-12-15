"""Shape-prepared Ewald/PME kernels for frozen, single-structure inference.

The owner rebuilds these modules when the cell/grid changes. Geometry remains
differentiable when strain derivatives are requested. No electrostatic parameter,
cutoff, assignment order or mesh resolution is changed by this optimization.
"""
import math

import torch
from torch import nn

from .model.ewald import Ewald
from .model import quadrupole
from .model.pme import DifferentiablePME, InterpolationMethod
from .model.electrostatics import cell_geometry, coulomb_green, charge_self_energy, dipole_self_energy


@torch.compiler.disable
def native_sum(tensor, dim=None):
    # Keep long reductions out of Inductor; the calls are still CUDA-graph captured.
    return tensor.sum(dim=dim, dtype=torch.float64)


@torch.compiler.disable
def structure_sum(tensor):
    # Match the reference complex structure factor's component precision.
    # Only the final energy reduction needs promotion to FP64.
    return tensor.sum(dim=0)


def project_three(vectors, waves):
    # Three-component dot products fuse with trig/weighting under Inductor.
    return (vectors[:, 0, None] * waves[None, :, 0]
            + vectors[:, 1, None] * waves[None, :, 1]
            + vectors[:, 2, None] * waves[None, :, 2])


def inverse_volume(cell):
    return cell_geometry(cell)


class PreparedEwald(nn.Module):
    def __init__(self, source, cell, strain=False, optimized=True, cache_quadrupole=False):
        super().__init__()
        if source.exponent != 1:
            raise ValueError("Prepared Ewald requires exponent=1")
        self.strain, self.optimized = strain, optimized
        self.sigma = source.sigma
        self.self_interaction = source.self_interaction
        self.norm_factor = source.norm_factor
        indices = source._integer_wave_grid(cell, cell.device).to(cell.dtype)
        waves = indices @ source._reciprocal_basis(cell)
        k2 = waves.square().sum(-1)
        first = (indices != 0).long().argmax(1)
        leading = indices.gather(1, first[:, None]).squeeze(1)
        keep = (k2 > 0) & (k2 <= source.k_sq_max) & (leading > 0)
        self.register_buffer("indices", indices[keep])
        waves = waves[keep]
        self.register_buffer("waves", waves)
        products = quadrupole.wave_products(waves) if cache_quadrupole and not strain else None
        self.register_buffer("products", products)
        self.register_buffer("kernel", self._kernel(waves, cell.det().abs()))

    def _kernel(self, waves, volume):
        k2 = waves.square().sum(-1)
        return 2 * torch.exp(-self.sigma**2 * k2 / 2) / k2 / volume

    def forward(self, batch):
        waves, kernel = self.waves, self.kernel
        if self.strain:
            inverse, volume = inverse_volume(batch["cell"][0])
            waves = 2 * torch.pi * (self.indices @ inverse.T)
            kernel = self._kernel(waves, volume)
        positions = batch["coordinate"]
        phase = project_three(positions, waves) if self.optimized else positions @ waves.T
        self_energy = positions.new_zeros(())
        q = batch.get("charge_p")
        d = batch.get("dipole_pme_p")
        Q = batch.get("quadrupole_p")
        amplitude = q[:, None] if q is not None else None
        if Q is not None:
            # Strain requires the derivative of k^T Q k through the live cell.
            products = self.products if self.products is not None else quadrupole.wave_products(waves)
            correction = quadrupole.ewald_amplitude(Q, products)
            amplitude = correction if amplitude is None else amplitude + correction
        if self.optimized:
            cosine, sine = torch.cos(phase), torch.sin(phase)
            real, imag = torch.zeros_like(phase[0]), torch.zeros_like(phase[0])
            if amplitude is not None:
                real = structure_sum(amplitude * cosine)
                imag = structure_sum(amplitude * sine)
            if d is not None:
                projection = project_three(d, waves)
                real = real - structure_sum(projection * sine)
                imag = imag + structure_sum(projection * cosine)
            structure_sq = real.square() + imag.square()
        else:
            factor = torch.exp(1j * phase)
            structure = torch.zeros_like(factor[0])
            if amplitude is not None:
                structure = structure + (amplitude * factor).sum(0)
            if d is not None:
                structure = structure + 1j * ((d @ waves.T) * factor).sum(0)
            structure_sq = structure.abs().square()
        if self.self_interaction:
            if q is not None:
                self_energy = self_energy - native_sum(q.square()) / (self.sigma * (2 * torch.pi)**1.5)
            if d is not None:
                self_energy = self_energy - native_sum(d.square()) / (3 * self.sigma**3 * (2 * torch.pi)**1.5)
            if Q is not None:
                self_energy = self_energy + quadrupole.ewald_self_energy(native_sum(Q.square()), self.sigma)
        energy = native_sum(kernel * structure_sq) + self_energy
        return (energy * self.norm_factor).reshape(1)


class PreparedPME(nn.Module):
    def __init__(self, source, cell, strain=False, optimized=True):
        super().__init__()
        self.strain, self.optimized = strain, optimized
        self.order = source.interpolation_order
        self.self_interaction = source.self_interaction
        self.register_buffer("alpha", source.alpha.detach().clone())
        self.register_buffer("norm_factor", source.norm_factor.detach().clone())
        # Resolve dynamic mesh policy and all CPU reads exactly once per preparation.
        source.device = cell.device
        source._compute_green_function(cell)
        self.shape = tuple(int(n) for n in source.grid_size.tolist())
        self.size = math.prod(self.shape)
        self.register_buffer("grid_size", source.grid_size.detach().clone())
        self.register_buffer("inverse", source.icell.detach().clone())
        self.register_buffer("green", source.green_k.detach().clone())
        self.register_buffer("volume", cell.det().abs())
        self.interpolator = InterpolationMethod("PME", self.order)
        self.interpolator.newer(self.grid_size)
        shifts = torch.cartesian_prod(*[torch.arange(self.order, device=cell.device)] * 3)
        self.register_buffer("shifts", shifts.T)
        axes = [torch.fft.fftfreq(n, d=1/n, dtype=cell.dtype, device=cell.device)
                for n in self.shape[:2]]
        axes.append(torch.fft.rfftfreq(self.shape[2], d=1/self.shape[2], dtype=cell.dtype, device=cell.device))
        self.register_buffer("frequencies", torch.stack(torch.meshgrid(*axes, indexing="ij"), -1))
        influence = (source._compute_influence_factor(*axes) if source.apply_influence_correction
                     else torch.ones_like(self.green))
        self.register_buffer("influence", influence.detach())
        multiplicity = torch.full_like(axes[2], 2.)
        multiplicity[0] = 1
        if self.shape[2] % 2 == 0:
            multiplicity[-1] = 1
        self.register_buffer("multiplicity", multiplicity)

    def _geometry(self, batch):
        if not self.strain:
            return self.inverse, self.volume, self.green
        inverse, volume = inverse_volume(batch["cell"][0])
        waves = 2 * torch.pi * (self.frequencies @ inverse.T)
        k2 = waves.square().sum(-1)
        return inverse, volume, coulomb_green(k2, self.alpha) * self.influence

    def _density(self, positions, q, d, inverse, Q=None):
        relative = self.grid_size * (positions @ inverse)
        index = (torch.floor(relative) if self.order % 2 == 0 else torch.round(relative)).long()
        offsets = relative - (index + .5 if self.order % 2 == 0 else index)
        weights, gradients = self.interpolator._compute_1d_weights(offsets, int(d is not None or Q is not None))
        sx, sy, sz = self.shifts.unbind(0)
        wx, wy, wz = weights[sx, :, 0], weights[sy, :, 1], weights[sz, :, 2]
        values = wx * wy * wz * q if q is not None else torch.zeros_like(wx)
        if d is not None:
            fractional = (d @ inverse) * self.grid_size
            values = (values + fractional[:, 0] * gradients[sx, :, 0] * wy * wz
                      + fractional[:, 1] * wx * gradients[sy, :, 1] * wz
                      + fractional[:, 2] * wx * wy * gradients[sz, :, 2])
        if Q is not None:
            values = values + quadrupole.assign(
                Q, inverse, self.grid_size, self.shifts, weights, gradients,
                quadrupole.hessian_weights(offsets, self.order),
            )
        shift = 1 - (self.order + 1) // 2
        ix = (index[:, 0] + sx[:, None] + shift) % self.shape[0]
        iy = (index[:, 1] + sy[:, None] + shift) % self.shape[1]
        iz = (index[:, 2] + sz[:, None] + shift) % self.shape[2]
        flat = (ix * self.shape[1] + iy) * self.shape[2] + iz
        return positions.new_zeros(self.size).scatter_add(0, flat.reshape(-1), values.reshape(-1)).reshape(self.shape)

    def forward(self, batch):
        inverse, volume, green = self._geometry(batch)
        positions = batch["coordinate"]
        q, d = batch.get("charge_p"), batch.get("dipole_pme_p")
        if self.optimized:
            density = self._density(positions, q, d, inverse, batch.get("quadrupole_p"))
        else:
            density = positions.new_zeros(self.shape)
            for field in (q, d, batch.get("quadrupole_p")):
                if field is not None:
                    self.interpolator.compute_weights(positions, inverse, field.ndim - 1)
                    contribution = positions.new_zeros(self.shape)
                    if field.ndim == 1:
                        values = self.interpolator._scalar_assignment_values(field)
                        self.interpolator._add_mesh_contribution(contribution, values)
                    elif field.ndim == 2:
                        for axis in range(3):
                            values = self.interpolator._dipole_assignment_values(field, inverse, axis)
                            self.interpolator._add_mesh_contribution(contribution, values)
                    else:
                        values = quadrupole.assign(
                            field, inverse, self.grid_size, self.interpolator.shifts,
                            self.interpolator.interpolation_weights,
                            self.interpolator.interpolation_weights_grad, self.interpolator.hess,
                        )
                        self.interpolator._add_mesh_contribution(contribution, values)
                    density = density + contribution
        spectrum = torch.fft.rfftn(density, dim=(0, 1, 2))
        if self.optimized:
            energy = .5 * native_sum((spectrum.real.square() + spectrum.imag.square()) * green * self.multiplicity) / volume
        else:
            potential = torch.fft.irfftn(spectrum * green, s=self.shape, dim=(0, 1, 2), norm="forward")
            energy = .5 * native_sum(density * potential) / volume
        if self.self_interaction:
            if q is not None:
                energy = energy + charge_self_energy(native_sum(q.square()), self.alpha)
            if d is not None:
                energy = energy + dipole_self_energy(native_sum(d.square()), self.alpha)
            if "quadrupole_p" in batch:
                energy = energy + quadrupole.self_energy(native_sum(batch["quadrupole_p"].square()), self.alpha)
        return (energy * self.norm_factor).reshape(1)


def prepare_long_range(source, cell, strain=False, optimized=True, cache_quadrupole=False):
    cell = cell.detach()
    if cell.shape != (3, 3) or not torch.isfinite(cell).all() or abs(cell.det().item()) < 1e-12:
        raise ValueError("Long-range inference requires a finite nonsingular 3x3 periodic cell")
    if type(source) is Ewald:
        return PreparedEwald(source, cell, strain, optimized, cache_quadrupole)
    if type(source) is DifferentiablePME:
        return PreparedPME(source, cell, strain, optimized)
    raise TypeError("Only Ewald and DifferentiablePME long-range modules are supported")
