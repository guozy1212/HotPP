"""Opt-in training layouts and differentiable force graphs.

The ordinary model remains the owner of parameters and checkpoint state. This
runtime borrows those tensors; it never folds trainable factors or freezes a head.
"""
from __future__ import annotations

import copy
import dataclasses
import warnings

import torch
from torch import nn

from .inference import _InferenceMiaoNet
from .model.miao import MiaoNet


def _compiler_source_location_compat():
    """Backport only SLoc's null-location formatting fix, when needed.

    PyTorch 2.11 may emit a shape guard without a source location. Formatting
    its diagnostic comment then raises before the guard can be installed.
    Match upstream torch/_guards.py; no guard expressions/checks are changed.
    """
    from torch import _guards
    location_type = getattr(_guards, "SLoc", None)
    if location_type is None:
        return
    try:
        str(location_type(None, None))
    except AttributeError:
        original = location_type.__str__

        def format_location(location):
            if location.framework_loc is None:
                location = dataclasses.replace(location, framework_loc="")
            return original(location)

        location_type.__str__ = format_location
        warnings.warn("Applied PyTorch SLoc null-location formatting compatibility fix for training compilation.", stacklevel=2)


def training_layout(model):
    """Build an equivalent layout sharing the original parameters and buffers."""
    variant = copy.deepcopy(model)
    if hasattr(variant, "models"):
        if type(variant.models["main"]) is not MiaoNet:
            raise TypeError("Training acceleration requires an ordinary MiaoNet main model")
        variant.models["main"] = _InferenceMiaoNet(variant.models["main"])
    elif type(variant) is MiaoNet:
        variant = _InferenceMiaoNet(variant)
    else:
        raise TypeError("Training acceleration requires an ordinary MiaoNet")
    # Preserve frozen embeddings, parameter identity, optimizer state and names.
    parameters = dict(model.named_parameters(remove_duplicate=False))
    for name, _ in variant.named_parameters(remove_duplicate=False):
        owner, _, field = name.rpartition(".")
        variant.get_submodule(owner)._parameters[field] = parameters[name]
    buffers = dict(model.named_buffers(remove_duplicate=False))
    for name, _ in variant.named_buffers(remove_duplicate=False):
        owner, _, field = name.rpartition(".")
        variant.get_submodule(owner)._buffers[field] = buffers[name]
    from .training_element import optimize_element_linears
    optimize_element_linears(variant)
    return variant


class TrainingPredictions(nn.Module):
    """Expose forces as tensor operations before compiling the loss backward."""

    def __init__(self, model, properties, separate_energy_bias=False):
        super().__init__()
        self.model = model
        self.properties = tuple(properties)
        if any(prop not in ("energy", "forces", "virial", "stress") for prop in properties):
            raise ValueError("Functional training supports energy, forces, virial and stress")
        from .training_long_range import BatchedLongRange
        if any(getattr(part, "lr_model", None) is not None and not isinstance(part.lr_model, BatchedLongRange) for part in model.modules()):
            raise ValueError("Functional training of long-range models needs a prepared long-range layout")
        self.forces = "forces" in properties
        self.strain = "virial" in properties or "stress" in properties
        self.energy_bias = None
        self.register_buffer('energy_mean', None)
        self.register_buffer('energy_bias_types', None)
        if separate_energy_bias:
            from .layer.tensor_readout import _InvariantEnergyReadout
            from .layer.readout import ElementReadoutMLP, ReadoutLayer, ReadoutMLP
            main = model.models['main'] if hasattr(model, 'models') else model
            if isinstance(main.readout_layer, _InvariantEnergyReadout):
                final_linear = main.readout_layer.output_layer
            elif (isinstance(main.readout_layer, ReadoutLayer)
                  and isinstance(main.readout_layer.layer_dict['site_energy'], ReadoutMLP)):
                final_linear = main.readout_layer.layer_dict['site_energy'].layer2.linear
            elif (isinstance(main.readout_layer, ReadoutLayer)
                  and isinstance(main.readout_layer.layer_dict['site_energy'], ElementReadoutMLP)):
                final_linear = main.readout_layer.layer_dict['site_energy'].layer2
                self.energy_bias_types = final_linear.atomic_number_to_type
            else:
                raise TypeError('Unsupported grouped PME energy readout')
            # Constant site-energy terms have no coordinate/cell derivative.
            # Sum them using actual count tensors, outside the force graph.
            # This also avoids Inductor's incorrect symbolic bias reduction
            # observed when several variable-size PME groups precede backward.
            self.energy_bias = final_linear.bias
            self.register_buffer('energy_bias_scale', main.std)
            self.energy_mean = main.mean
            final_linear.bias = None
            main.mean = torch.zeros_like(main.mean)

    def energy(self, coordinate, scaling, inputs):
        data = dict(inputs)
        if self.strain:
            # Here coordinate is an independent displacement, initially zero.
            # Differentiate it for physical forces, and scaling for the virial.
            # This also matches AtomicModule when scaling is not the identity.
            data["coordinate"] = torch.matmul(inputs["coordinate"][:, None, :], scaling[data["batch"]]).squeeze(1) + coordinate
            data["offset"] = torch.matmul(inputs["offset"][:, None, :], scaling[data["batch"][data["idx_i"]]]).squeeze(1)
            if "cell" in inputs:
                data["cell"] = inputs["cell"] @ scaling
        else:
            data["coordinate"] = coordinate
        output = self.model.calculate(data)
        site = output["site_energy"]
        # Explicit output size avoids idx.max().item() and works for empty edges.
        energy = site.new_zeros(inputs["n_atoms"].shape[0]).index_add(0, inputs["batch"], site)
        if "energy_lr" in output:
            energy = energy + output["energy_lr"]
            return site.sum() + output["energy_lr"].sum(), energy
        return site.sum(), energy

    def forward(self, batch):
        coordinate = torch.zeros_like(batch["coordinate"]) if self.strain else batch["coordinate"]
        scaling = batch.get("scaling")
        result = {}
        if self.forces and self.strain:
            gradients, energy = torch.func.grad(self.energy, argnums=(0, 1), has_aux=True)(coordinate, scaling, batch)
            result["forces_p"], virial = -gradients[0], -gradients[1]
        elif self.forces:
            gradient, energy = torch.func.grad(self.energy, argnums=0, has_aux=True)(coordinate, scaling, batch)
            result["forces_p"] = -gradient
        elif self.strain:
            gradient, energy = torch.func.grad(self.energy, argnums=1, has_aux=True)(coordinate, scaling, batch)
            virial = -gradient
        else:
            _, energy = self.energy(coordinate, scaling, batch)
        if "energy" in self.properties:
            if self.energy_mean is not None:
                offset = self.energy_mean
                if self.energy_bias is not None:
                    if self.energy_bias_types is None:
                        offset = offset + self.energy_bias * self.energy_bias_scale
                    else:
                        # ElementReadoutMLP owns one scalar per species. Keep
                        # the original parameter live for the outer backward.
                        types = self.energy_bias_types[batch['atomic_number']]
                        biases = self.energy_bias[:, 0] * self.energy_bias_scale
                        energy = energy.index_add(0, batch['batch'], biases[types])
                energy = energy + batch['n_atoms'] * offset
            result["energy_p"] = energy
        if "virial" in self.properties:
            result["virial_p"] = virial
        if "stress" in self.properties:
            result["stress_p"] = -virial / batch["volume"].reshape(-1, 1, 1)
        return result


class TrainingLoss(nn.Module):
    def __init__(self, predictions, loss_calculator):
        super().__init__()
        self.predictions = predictions
        self.loss_calculator = loss_calculator

    def forward(self, batch):
        data = dict(batch)
        predictions = self.predictions(data)
        data.update(predictions)
        loss, components = self.loss_calculator.get_loss(data, verbose=True)
        return loss, components, predictions


class TrainingRuntime:
    """Create lazily after device/dtype placement; keep outside checkpoint state."""

    def __init__(self, model, properties, loss_calculator, mode="layout", compile_mode="default",
                 long_range=False, cuda_graph=False):
        if mode not in ("layout", "functional", "compile", "flash"):
            raise ValueError("Training acceleration mode must be layout, functional, compile or flash")
        if cuda_graph and mode != "flash":
            raise ValueError("Training cudaGraph requires mode=flash")
        self.graph = None
        self.fused_layers = ()
        from .model.pme import DifferentiablePME
        self._pme_runtime = None
        main = model.models['main'] if hasattr(model, 'models') else model
        if long_range and mode in ('functional', 'compile') and isinstance(getattr(main, 'lr_model', None), DifferentiablePME):
            from .training_pme import PMETrainingRuntime
            self._pme_runtime = PMETrainingRuntime(model, properties, loss_calculator, mode, compile_mode)
            self.model = self._pme_runtime.model
            self.long_range = self._pme_runtime.long_range
            self.mode, self.properties, self.loss_calculator = mode, list(properties), loss_calculator
            return
        self.model = training_layout(model)
        if mode == "flash":
            from .training_flash import install
            self.fused_layers = install(self.model)
        self.long_range = []
        if long_range:
            from .training_long_range import BatchedLongRange
            for part in list(self.model.modules()):
                if getattr(part, "lr_model", None) is not None:
                    part.lr_model = BatchedLongRange(part.lr_model, flash=mode == "flash")
                    self.long_range.append(part.lr_model)
            if len(self.long_range) > 1:
                raise ValueError("Training acceleration supports one long-range main potential")
        self.properties = list(properties)
        self.loss_calculator = loss_calculator
        self.mode = mode
        self.kernel = None
        if cuda_graph:
            from .training_graph import FlashGraph
            self.graph = FlashGraph(self)
        if mode in ("functional", "compile"):
            predictions = TrainingPredictions(self.model, properties)
            self.kernel = TrainingLoss(predictions, loss_calculator)
            if mode == "compile":
                _compiler_source_location_compat()
                if long_range and "quadrupole" in main.target_way:
                    # As in split PME, keep the loss on materialized predictions.
                    # Fusing per-atom normalization and subtraction can change
                    # small FP32 residuals for large absolute energies.
                    self.kernel.predictions = torch.compile(
                        predictions, dynamic=True, fullgraph=True, mode=compile_mode
                    )
                else:
                    self.kernel = torch.compile(self.kernel, dynamic=True, fullgraph=True, mode=compile_mode)

    def __call__(self, batch):
        if self.mode == "flash" and (torch.is_autocast_enabled() or
                                     torch.get_float32_matmul_precision() != "highest"):
            raise ValueError("Flash training requires FP32 highest without autocast")
        if self.mode == "flash" and any(k in batch for k in (
                "rij", "dij", "uij", "has_add_scaling", "_fused_csr", "_flash_valid")):
            raise ValueError("Flash training requires fresh batches without cached geometry")
        if self._pme_runtime is not None:
            result = self._pme_runtime(batch)
            self.last_predictions = self._pme_runtime.last_predictions
            return result
        # DataLoader batches are fresh dictionaries. Cloning coordinates avoids
        # attaching requires_grad or cached geometry to a reusable dataset tensor.
        data = dict(batch)
        for part in self.long_range:
            prepared = data
            if "virial" in self.properties or "stress" in self.properties:
                prepared = dict(data, cell=data["cell"] @ data["scaling"])
            part.prepare(prepared)
            part.bind(data)
        if self.graph is not None:
            result = self.graph(data)
            if result is not None:
                loss, components, self.last_predictions = result
                return loss, components
        if self.kernel is None:
            data["coordinate"] = data["coordinate"].detach().clone()
            if "scaling" in data:
                data["scaling"] = data["scaling"].detach().clone()
            self.model(data, self.properties, True)
            self.last_predictions = {prop+"_p":data[prop+"_p"].detach() for prop in self.properties}
            return self.loss_calculator.get_loss(data, verbose=True)
        loss, components, predictions = self.kernel(data)
        self.last_predictions = {key:value.detach() for key,value in predictions.items()}
        return loss, components
