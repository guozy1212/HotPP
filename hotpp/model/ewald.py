# This implementation references the CACE repository associated with the
# "Latent Ewald summation for machine learning of long-range interactions" paper,
# with extensions for the requirements of multipole:
# https://github.com/BingqingCheng/cace

import torch
import torch.nn as nn

from . import quadrupole


class Ewald(nn.Module):
    def __init__(
        self,
        dl=2.0,
        sigma=1.0,
        exponent=1,
        compute_field=False,
        self_interaction=False,
        norm_factor=90.0474,
    ):
        super().__init__()
        self.dl = dl
        self.exponent = exponent
        self.compute_field = compute_field
        self.self_interaction = self_interaction
        self.sigma = sigma
        self.norm_factor = norm_factor
        self.twopi = 2.0 * torch.pi
        self.sigma_sq_half = sigma**2 / 2.0
        self.k_sq_max = (self.twopi / self.dl) ** 2


    @staticmethod
    def _atom_offsets(n_atoms):
        counts = [int(value) for value in n_atoms.detach().cpu().tolist()]
        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        return offsets

    def _reciprocal_basis(self, cell):
        """Rows are reciprocal lattice vectors for the given real-space cell."""
        if cell.is_cuda:
            inverse_cell = torch.linalg.inv_ex(cell)[0]
        else:
            inverse_cell = torch.linalg.inv(cell)
        return 2.0 * torch.pi * inverse_cell.T

    def _integer_wave_grid(self, cell, device):
        """Integer reciprocal indices covering the spherical Ewald cutoff."""
        axis_lengths = torch.linalg.norm(cell, dim=1)
        index_limits = [max(1, int(length.item() / self.dl)) for length in axis_lengths]
        index_axes = [
            torch.arange(-limit, limit + 1, device=device)
            for limit in index_limits
        ]
        return torch.stack(torch.meshgrid(*index_axes, indexing="ij"), dim=-1).reshape(-1, 3)

    def _reciprocal_half_shell(self, cell, positions):
        """Return one representative from each +/- k pair and its degeneracy."""
        reciprocal_basis = self._reciprocal_basis(cell)
        integer_indices = self._integer_wave_grid(cell, positions.device).to(reciprocal_basis.dtype)
        wave_vectors = (integer_indices @ reciprocal_basis).to(device=positions.device, dtype=positions.dtype)
        integer_indices = integer_indices.to(device=positions.device)

        wave_sq = torch.sum(wave_vectors * wave_vectors, dim=1)
        cutoff_mask = (wave_sq > 0.0) & (wave_sq <= self.k_sq_max)
        wave_vectors = wave_vectors[cutoff_mask]
        wave_sq = wave_sq[cutoff_mask]
        integer_indices = integer_indices[cutoff_mask]

        nonzero_flags = (integer_indices != 0).to(torch.int64)
        first_nonzero_axis = torch.argmax(nonzero_flags, dim=1)
        leading_index = torch.gather(integer_indices, 1, first_nonzero_axis.unsqueeze(1)).squeeze(1)
        half_shell_mask = leading_index > 0

        wave_vectors = wave_vectors[half_shell_mask]
        wave_sq = wave_sq[half_shell_mask]
        pair_degeneracy = torch.full_like(wave_sq, 2.0)
        return wave_vectors, wave_sq, pair_degeneracy

    def _screened_reciprocal_kernel(self, wave_sq):
        if self.exponent != 1:
            raise ValueError("Only exponent=1 is currently implemented for reciprocal Ewald.")
        return torch.exp(-self.sigma_sq_half * wave_sq) / wave_sq

    def _compute_charge_structure(self, batch_data, atom_slice, phase):
        if "charge_p" not in batch_data:
            return phase.new_zeros(phase.shape[1]), phase.real.new_zeros(())

        charges = batch_data["charge_p"][atom_slice].unsqueeze(-1)
        structure = torch.sum(charges * phase, dim=0)
        self_energy = phase.real.new_zeros(())
        if self.self_interaction:
            self_energy = -torch.sum(charges * charges) / (self.sigma * (2.0 * torch.pi) ** 1.5)
        return structure, self_energy

    def _compute_dipole_structure(self, batch_data, atom_slice, wave_vectors, phase):
        if "dipole_pme_p" not in batch_data:
            return phase.new_zeros(phase.shape[1]), phase.real.new_zeros(())

        dipoles = batch_data["dipole_pme_p"][atom_slice]
        dipole_projection = dipoles @ wave_vectors.T
        structure = 1j * torch.sum(dipole_projection * phase, dim=0)
        self_energy = phase.real.new_zeros(())
        if self.self_interaction:
            self_energy = (
                -torch.sum(dipoles * dipoles)
                / (3.0 * self.sigma**2)
                / (self.sigma * (2.0 * torch.pi) ** 1.5)
            )
        return structure, self_energy

    def _multipole_structure_factor(self, batch_data, atom_slice, positions, wave_vectors):
        phase = torch.exp(1j * (positions @ wave_vectors.T))
        charge_part, charge_self = self._compute_charge_structure(batch_data, atom_slice, phase)
        dipole_part, dipole_self = self._compute_dipole_structure(batch_data, atom_slice, wave_vectors, phase)
        structure = charge_part + dipole_part
        self_energy = charge_self + dipole_self
        if "quadrupole_p" in batch_data:
            Q = batch_data["quadrupole_p"][atom_slice]
            projection = torch.einsum("ka,nab,kb->nk", wave_vectors, Q, wave_vectors)
            structure = structure - .5 * (projection * phase).sum(0)
            if self.self_interaction:
                self_energy = self_energy + quadrupole.ewald_self_energy(Q.square().sum(), self.sigma)
        return structure, self_energy

    def _reciprocal_energy_for_structure(self, batch_data, atom_slice, cell, positions):
        wave_vectors, wave_sq, pair_degeneracy = self._reciprocal_half_shell(cell, positions)
        structure, self_energy = self._multipole_structure_factor(
            batch_data, atom_slice, positions, wave_vectors
        )
        reciprocal_kernel = self._screened_reciprocal_kernel(wave_sq)
        reciprocal_energy = (
            pair_degeneracy * reciprocal_kernel * torch.abs(structure) ** 2
        ).sum() / torch.abs(torch.det(cell))
        return reciprocal_energy + self_energy

    def forward(self, batch_data):
        atom_offsets = self._atom_offsets(batch_data["n_atoms"])
        energies = []

        for structure_index in range(len(atom_offsets) - 1):
            atom_slice = slice(atom_offsets[structure_index], atom_offsets[structure_index + 1])
            positions = batch_data["coordinate"][atom_slice]
            cell = batch_data["cell"][structure_index].squeeze()
            energy = self._reciprocal_energy_for_structure(batch_data, atom_slice, cell, positions)
            energies.append(energy * self.norm_factor)

        return torch.stack(energies, dim=0).reshape(-1)
