"""PME training with two neural-network passes per complete batch.

PME evaluates energy and explicit geometry/multipole derivatives per original
mesh group. A full-batch NN VJP combines the multipole derivatives with short-
range forces. Each compiled boundary needs only one outer autograd backward.
"""
import torch
from torch import nn
from .training import TrainingPredictions, training_layout, _compiler_source_location_compat
from .training_long_range import BatchedLongRange
from .model.quadrupole import traceless



def physical_inputs(batch, strain):
    data = dict(batch)
    if strain:
        scaling = data['scaling']
        data['coordinate'] = torch.matmul(batch['coordinate'][:,None,:], scaling[data['batch']]).squeeze(1)
        data['offset'] = torch.matmul(batch['offset'][:,None,:], scaling[data['batch'][data['idx_i']]]).squeeze(1)
        data['cell'] = batch['cell'] @ scaling
    return data


class Multipoles(nn.Module):
    def __init__(self, main, strain):
        super().__init__()
        self.main, self.strain = main, strain

    def forward(self, batch):
        data = physical_inputs(batch, self.strain)
        nodes, edges = self.main.get_init_info(data)
        for block in self.main.en_equivalent_blocks:
            nodes, edges = block(nodes, edges, data)
        head = self.main.multipole_readout if self.main.multipole_readout is not None else self.main.readout_layer
        output = head(nodes, data)
        q = output.get('charge', data['coordinate'].new_zeros(data['coordinate'].shape[0]))
        d = output.get('dipole_pme', torch.zeros_like(data['coordinate']))
        Q = traceless(output['quadrupole']) if 'quadrupole' in output else None
        return q, d, Q


class ExplicitPME(nn.Module):
    def __init__(self, part, charge, dipole, strain):
        super().__init__()
        self.part, self.charge, self.dipole, self.strain = part, charge, dipole, strain

    def energy(self, coordinate, scaling, q, d, Q, inputs):
        data = dict(inputs)
        if self.strain:
            data['coordinate'] = torch.matmul(inputs['coordinate'][:,None,:], scaling[data['batch']]).squeeze(1) + coordinate
            data['cell'] = inputs['cell'] @ scaling
        else:
            data['coordinate'] = coordinate
        if self.charge:
            data['charge_p'] = q
        if self.dipole:
            data['dipole_pme_p'] = d
        if Q is not None:
            data['quadrupole_p'] = Q
        energy = self.part(data)
        return energy.sum(), energy

    def forward(self, batch, q, d, Q=None):
        coordinate = torch.zeros_like(batch['coordinate']) if self.strain else batch['coordinate']
        scaling = batch.get('scaling', torch.eye(3,device=coordinate.device,dtype=coordinate.dtype)[None].expand(batch['n_atoms'].shape[0],3,3))
        args = (0, 1, 2, 3, 4) if Q is not None else (0, 1, 2, 3)
        gradients, energy = torch.func.grad(self.energy, argnums=args, has_aux=True)(
            coordinate, scaling, q, d, Q, batch
        )
        dQ = gradients[4] if Q is not None else None
        return energy, -gradients[0], -gradients[1], gradients[2], gradients[3], dQ


class NeuralResponse(TrainingPredictions):
    def energy(self, coordinate, scaling, inputs):
        data = dict(inputs)
        if self.strain:
            data['coordinate'] = torch.matmul(inputs['coordinate'][:,None,:], scaling[data['batch']]).squeeze(1) + coordinate
            data['offset'] = torch.matmul(inputs['offset'][:,None,:], scaling[data['batch'][data['idx_i']]]).squeeze(1)
            data['cell'] = inputs['cell'] @ scaling
        else:
            data['coordinate'] = coordinate
        output = self.model.calculate(data)
        site = output['site_energy']
        energy = site.new_zeros(inputs['n_atoms'].shape[0]).index_add(0, inputs['batch'], site)
        total = site.sum()
        # These coefficients are held fixed only for the inner spatial VJP.
        # The outer parameter backward differentiates through them and through
        # the first NN pass, including the PME multipole Hessian terms.
        if 'charge' in output:
            total = total + (output['charge'] * inputs['_lr_dq']).sum()
        if 'dipole_pme' in output:
            total = total + (output['dipole_pme'] * inputs['_lr_dd']).sum()
        if 'quadrupole' in output:
            total = total + (output['quadrupole'] * inputs['_lr_dQ']).sum()
        return total, energy


class PMETrainingRuntime:
    def __init__(self, model, properties, loss_calculator, mode='functional', compile_mode='default', **unused):
        self.model = training_layout(model)
        main = self.model.models['main'] if hasattr(self.model, 'models') else self.model
        part = BatchedLongRange(main.lr_model)
        main.lr_model = None
        self.long_range = [part]
        self.properties, self.loss_calculator, self.mode = list(properties), loss_calculator, mode
        self.strain = 'virial' in properties or 'stress' in properties
        # Preserve eager's per-site bias addition for CDQ. Moving the bias
        # past the FP32 sum over large atomic reference energies can erase
        # small training residuals before the energy loss is evaluated.
        self.response = NeuralResponse(self.model, properties,
                                       separate_energy_bias="quadrupole" not in main.target_way)
        self.multipoles = Multipoles(main, self.strain)
        self.pme = ExplicitPME(part, 'charge' in main.target_way, 'dipole_pme' in main.target_way, self.strain)
        if mode == 'compile':
            _compiler_source_location_compat()
            self.response = torch.compile(self.response,dynamic=True,fullgraph=True,mode=compile_mode)
            self.multipoles = torch.compile(self.multipoles,dynamic=True,fullgraph=True,mode=compile_mode)
            self.pme = torch.compile(self.pme,dynamic=True,fullgraph=True,mode=compile_mode)

    def calculate(self, batch):
        data = dict(batch)
        part = self.long_range[0]
        part.prepare(dict(data,cell=data['cell']@data['scaling']) if self.strain else data)
        q, d, Q = self.multipoles(data)
        total_e = data['coordinate'].new_zeros(data['n_atoms'].shape[0], dtype=torch.float64)
        total_f = torch.zeros_like(data['coordinate'])
        total_v = torch.zeros_like(data['cell'])
        total_q, total_d = torch.zeros_like(q), torch.zeros_like(d)
        total_Q = torch.zeros_like(Q) if Q is not None else None
        for mesh, ids, atom_ids, local_batch in part.plan[1]:
            group = {key:data[key][ids] for key in ('cell','scaling','n_atoms') if key in data}
            group.update(coordinate=data['coordinate'][atom_ids], batch=local_batch)
            mesh.bind(group)
            energy, force, virial, dq, dd, dQ = self.pme(
                group, q[atom_ids], d[atom_ids], Q[atom_ids] if Q is not None else None
            )
            total_e = total_e.index_copy(0,ids,energy)
            total_f = total_f.index_copy(0,atom_ids,force)
            total_v = total_v.index_copy(0,ids,virial)
            total_q = total_q.index_copy(0,atom_ids,dq)
            total_d = total_d.index_copy(0,atom_ids,dd)
            if Q is not None:
                total_Q = total_Q.index_copy(0, atom_ids, dQ)
        data.update(_lr_dq=total_q, _lr_dd=total_d)
        if Q is not None:
            data['_lr_dQ'] = total_Q
        predictions = self.response(data)
        if 'energy' in self.properties:
            predictions['energy_p'] = predictions['energy_p'] + total_e.to(predictions['energy_p'].dtype)
        if 'forces' in self.properties:
            predictions['forces_p'] = predictions['forces_p'] + total_f
        if 'virial' in self.properties:
            predictions['virial_p'] = predictions['virial_p'] + total_v
        if 'stress' in self.properties:
            predictions['stress_p'] = predictions['stress_p'] - total_v/data['volume'][:,None,None]
        self.last_predictions = {key:value.detach() for key,value in predictions.items()}
        data.update(predictions)
        return self.loss_calculator.get_loss(data,verbose=True)

    def __call__(self, batch):
        if self.mode == 'compile':
            from torch.fx.experimental import _config as symbolic_config
            with symbolic_config.patch(use_duck_shape=False):
                return self.calculate(batch)
        return self.calculate(batch)
