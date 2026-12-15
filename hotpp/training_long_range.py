"""Batched multipole kernels for training; geometry remains differentiable.

Prepare discrete mesh/index shapes before differentiating. Meshes are grouped
only when their original shapes match, and the original electrostatic parameters
and Ewald cutoffs are retained. Derived caches never belong to model checkpoints.
"""
import math
from collections import OrderedDict, defaultdict
import torch
from torch import nn
from hotpp.model.ewald import Ewald
from hotpp.model import quadrupole
from hotpp.model.pme import DifferentiablePME, compute_mesh_size, InterpolationMethod
from hotpp.model.electrostatics import cell_geometry, coulomb_green, charge_self_energy, dipole_self_energy


def geometry(cell):
    return cell_geometry(cell)


class Mesh(nn.Module):
    def __init__(self, source, shape, device, dtype, flash=False):
        super().__init__()
        self.flash = flash
        self.shape = shape
        self.size = math.prod(shape)
        self.order = source.interpolation_order
        self.register_buffer('grid', torch.tensor(shape, device=device))
        self.register_buffer('shifts', torch.cartesian_prod(*[torch.arange(self.order, device=device)]*3).T)
        axes = [torch.fft.fftfreq(n, d=1/n, dtype=dtype, device=device) for n in shape[:2]]
        axes.append(torch.fft.rfftfreq(shape[2], d=1/shape[2], dtype=dtype, device=device))
        self.register_buffer('frequencies', torch.stack(torch.meshgrid(*axes, indexing='ij'), -1))
        source.grid_size = self.grid
        influence = source._compute_influence_factor(*axes) if source.apply_influence_correction else torch.ones(tuple(len(axis) for axis in axes), device=device, dtype=dtype)
        self.register_buffer('influence', influence)
        multiplicity = torch.full_like(axes[-1], 2)
        multiplicity[0] = 1
        if shape[-1] % 2 == 0: multiplicity[-1] = 1
        self.register_buffer('multiplicity', multiplicity)
        self.interpolator = InterpolationMethod('PME', self.order)
        self.interpolator.newer(self.grid)

    def bind(self, batch):
        for name in ('grid', 'shifts', 'frequencies', 'influence', 'multiplicity'):
            batch['_pme_' + name] = getattr(self, name)
        # Only the dimensions are consumed. No dense mesh allocation is needed.
        batch['_pme_shape'] = self.grid.new_empty(()).expand(self.shape)

    def forward(self, positions, cell, atom_batch, q, d, alpha, norm, self_interaction, Q=None):
        return pme_energy(positions, cell, atom_batch, q, d, alpha, norm,
                          self_interaction, self.grid, self.shifts, self.frequencies,
                          self.influence, self.multiplicity, self.shape, self.interpolator,
                          flash=self.flash, Q=Q)


def pme_energy(positions, cell, atom_batch, q, d, alpha, norm, self_interaction,
               grid, shifts, frequencies, influence, multiplicity, shape, interpolator, flash=False, Q=None):
        """One mesh group; all variable mesh dimensions enter as tensor inputs."""
        order = interpolator.interpolation_order
        size = math.prod(shape)
        inverse, volume = geometry(cell)
        per_atom_inverse = inverse[atom_batch]
        relative = torch.bmm(positions[:, None, :], per_atom_inverse).squeeze(1) * grid
        index = (torch.floor(relative) if order % 2 == 0 else torch.round(relative)).long()
        offsets = relative - (index+.5 if order % 2 == 0 else index)
        weights, gradients = interpolator._compute_1d_weights(offsets, int(d is not None or Q is not None))
        sx, sy, sz = shifts.unbind(0)
        wx, wy, wz = weights[sx,:,0], weights[sy,:,1], weights[sz,:,2]
        values = wx*wy*wz*q if q is not None else torch.zeros_like(wx)
        if d is not None:
            fractional = torch.bmm(d[:,None,:], per_atom_inverse).squeeze(1) * grid
            values = (values + fractional[:,0]*gradients[sx,:,0]*wy*wz
                      + fractional[:,1]*wx*gradients[sy,:,1]*wz
                      + fractional[:,2]*wx*wy*gradients[sz,:,2])
        if Q is not None:
            values = values + quadrupole.assign(
                Q, per_atom_inverse, grid, shifts, weights, gradients,
                quadrupole.hessian_weights(offsets, order),
            )
        shift = 1-(order+1)//2
        ix = (index[:,0]+sx[:,None]+shift) % shape[0]
        iy = (index[:,1]+sy[:,None]+shift) % shape[1]
        iz = (index[:,2]+sz[:,None]+shift) % shape[2]
        flat = atom_batch[None]*size+(ix*shape[1]+iy)*shape[2]+iz
        density = positions.new_zeros(cell.shape[0]*size).scatter_add(0, flat.reshape(-1), values.reshape(-1)).reshape((cell.shape[0],)+shape)
        if flash:
            from .training_spectrum import spectral_energy
            energy = spectral_energy(density, inverse, frequencies, influence, multiplicity, alpha) / volume
        else:
            spectrum = torch.fft.rfftn(density, dim=(-3,-2,-1))
            waves = 2*torch.pi*torch.einsum('xyzk,bjk->bxyzj', frequencies, inverse)
            k2 = waves.square().sum(-1)
            green = coulomb_green(k2, alpha)*influence
            energy = .5*((spectrum.real.square()+spectrum.imag.square())*green*multiplicity).sum((-3,-2,-1), dtype=torch.float64)/volume
        if self_interaction:
            if q is not None:
                energy = energy + charge_self_energy(torch.zeros_like(energy).index_add(0, atom_batch, q.square().double()), alpha)
            if d is not None:
                energy = energy + dipole_self_energy(torch.zeros_like(energy).index_add(0, atom_batch, d.square().sum(-1).double()), alpha)
            if Q is not None:
                sq = torch.zeros_like(energy).index_add(0, atom_batch, Q.square().sum((-2, -1)).double())
                energy = energy + quadrupole.self_energy(sq, alpha)
        return energy*norm


class BatchedLongRange(nn.Module):
    def __init__(self, source, flash=False):
        super().__init__()
        self.flash = flash
        self.source = source
        self.meshes = OrderedDict()
        self.plan = None
        if type(source) is DifferentiablePME:
            self.interpolator = InterpolationMethod('PME', source.interpolation_order)
            self.interpolator.newer(source.grid_space)

    def prepare(self, batch):
        counts = batch['n_atoms'].detach().cpu().tolist()
        cells = batch['cell'].detach().cpu()
        if cells.shape != (len(counts),3,3) or not torch.isfinite(cells).all() or (cells.det().abs() < 1e-12).any():
            raise ValueError('Long-range training requires finite nonsingular periodic cells')
        if any(count <= 0 for count in counts) or sum(counts) != batch['coordinate'].shape[0]:
            raise ValueError('Long-range training requires positive consistent atom counts')
        device, dtype = batch['coordinate'].device, batch['coordinate'].dtype
        key = (tuple(counts), tuple(cells.reshape(-1).tolist()), device, dtype)
        if self.plan is not None and self.plan[0] == key: return
        if type(self.source) is DifferentiablePME:
            by_shape = defaultdict(list)
            grid_space = float(self.source.grid_space.detach().cpu())
            for index, cell in enumerate(cells):
                shape = tuple(compute_mesh_size(cell, grid_space, explicit_grid_size=self.source.explicit_grid_size,
                                               strategy=self.source.mesh_strategy, smooth_primes=self.source.smooth_primes).tolist())
                by_shape[shape].append(index)
            offsets = [0]
            for count in counts: offsets.append(offsets[-1]+count)
            groups = []
            for shape, ids in (sorted(by_shape.items()) if self.flash else by_shape.items()):
                mesh_key = (shape, device, dtype)
                if mesh_key not in self.meshes:
                    self.meshes[mesh_key] = Mesh(self.source, shape, device, dtype, flash=self.flash)
                    if len(self.meshes) > 32: self.meshes.popitem(last=False)
                atom_ids, local_batch = [], []
                for local, global_id in enumerate(ids):
                    atom_ids.extend(range(offsets[global_id], offsets[global_id+1]))
                    local_batch.extend([local]*counts[global_id])
                groups.append((self.meshes[mesh_key], torch.tensor(ids,device=device), torch.tensor(atom_ids,device=device), torch.tensor(local_batch,device=device)))
            self.plan = key, groups
        elif type(self.source) is Ewald:
            if self.source.exponent != 1: raise ValueError('exponent must be 1')
            indices = []
            for cell in cells:
                grid = self.source._integer_wave_grid(cell, 'cpu')
                leading = grid.gather(1, (grid != 0).long().argmax(1)[:,None]).squeeze(1)
                indices.append(grid[leading > 0])
            max_k = max(len(item) for item in indices)
            waves = torch.zeros((len(counts),max_k,3),device=device,dtype=dtype)
            for index, grid in enumerate(indices): waves[index,:len(grid)] = grid.to(device=device,dtype=dtype)
            max_n = max(counts)
            slots = torch.cat([torch.arange(count,device=device)+index*max_n for index,count in enumerate(counts)])
            # Shape-only tensor: passing its dimension through the batch lets
            # Dynamo symbolize max_n, instead of specializing a Python attribute.
            shape = torch.empty(max_n, device=device, dtype=dtype)
            self.plan = key, (waves,slots,shape)
        else:
            raise TypeError('Only Ewald/PME supported')

    def bind(self, batch):
        """Put variable Ewald topology tensors on the compiled input boundary."""
        if type(self.source) is Ewald:
            batch['_lr_waves'], batch['_lr_slots'], batch['_lr_shape'] = self.plan[1]

    def forward(self, data):
        positions, cell = data['coordinate'], data['cell']
        q, d = data.get('charge_p'), data.get('dipole_pme_p')
        Q = data.get("quadrupole_p")
        if '_pme_shape' in data:
            return pme_energy(positions, cell, data['batch'], q, d,
                self.source.alpha, self.source.norm_factor, self.source.self_interaction,
                data['_pme_grid'], data['_pme_shifts'], data['_pme_frequencies'],
                data['_pme_influence'], data['_pme_multiplicity'],
                data['_pme_shape'].shape, self.interpolator, flash=self.flash, Q=Q)
        if self.plan is None: raise RuntimeError('prepare(batch) before derivatives')
        if type(self.source) is DifferentiablePME:
            total = torch.zeros(cell.shape[0],device=positions.device,dtype=torch.float64)
            for mesh, ids, atom_ids, local_batch in self.plan[1]:
                values = mesh(positions[atom_ids],cell[ids],local_batch,None if q is None else q[atom_ids],
                              None if d is None else d[atom_ids],self.source.alpha,self.source.norm_factor,self.source.self_interaction,
                              Q=None if Q is None else Q[atom_ids])
                total = total.index_add(0,ids,values)
            return total
        indices, slots = data['_lr_waves'], data['_lr_slots']
        max_n = data['_lr_shape'].shape[0]
        inverse, volume = geometry(cell)
        waves = 2*torch.pi*torch.bmm(indices,inverse.transpose(-2,-1))
        k2 = waves.square().sum(-1)
        valid = (k2 > 0) & (k2 <= self.source.k_sq_max)
        safe = torch.where(valid,k2,torch.ones_like(k2))
        kernel = torch.where(valid,2*torch.exp(-self.source.sigma**2*safe/2)/safe/volume[:,None],torch.zeros_like(k2))
        def pad(tensor):
            shape = (cell.shape[0]*max_n,)+tensor.shape[1:]
            return tensor.new_zeros(shape).index_add(0,slots,tensor).reshape((cell.shape[0],max_n)+tensor.shape[1:])
        phase = torch.bmm(pad(positions),waves.transpose(-2,-1))
        cosine, sine = phase.cos(), phase.sin()
        real, imag = torch.zeros_like(k2), torch.zeros_like(k2)
        self_energy = torch.zeros_like(volume,dtype=torch.float64)
        if q is not None or Q is not None:
            amplitude = 0.
            if q is not None:
                qp = pad(q)
                amplitude = qp[:, :, None]
                if self.source.self_interaction:
                    self_energy = self_energy-qp.square().sum(1,dtype=torch.float64)/(self.source.sigma*(2*torch.pi)**1.5)
            if Q is not None:
                moments = pad(Q)
                amplitude = amplitude + quadrupole.ewald_amplitude(moments, quadrupole.wave_products(waves))
                if self.source.self_interaction:
                    norm = moments.square().sum((1, 2, 3), dtype=torch.float64)
                    self_energy = self_energy + quadrupole.ewald_self_energy(norm, self.source.sigma)
            real = (amplitude * cosine).sum(1)
            imag = (amplitude * sine).sum(1)
        if d is not None:
            dp = pad(d)
            projection = torch.bmm(dp,waves.transpose(-2,-1))
            real = real-(projection*sine).sum(1)
            imag = imag+(projection*cosine).sum(1)
            if self.source.self_interaction:
                self_energy = self_energy-dp.square().sum((1,2),dtype=torch.float64)/(3*self.source.sigma**3*(2*torch.pi)**1.5)
        return ((kernel*(real.square()+imag.square())).sum(1,dtype=torch.float64)+self_energy)*self.source.norm_factor
