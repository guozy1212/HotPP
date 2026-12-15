"""Optimized, opt-in inference for frozen ordinary MiaoNet potentials.

This module is deliberately separate from training and from the legacy
TorchScript deployment route. It preserves the supplied checkpoint while
using algebraically equivalent message-passing layouts, stable FP64 total
energy reduction, ``torch.compile`` and fixed-shape CUDA Graph replay.

The supported contract is intentionally narrow: one non-empty structure,
ordinary ``MiaoNet`` in ``node_j`` mode, no edge updates, no spin, frozen
parameters, first derivatives only, and E/F/virial/stress outputs. Returned
buffers belong to the CUDA Graph and are overwritten by the next call.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional

import torch
from torch import nn
import torch.nn.functional as F

from hotpp.model.miao import MiaoNet
from hotpp.layer.radial import MLPPoly
from hotpp.layer.utils import ElementIndependentLinear
from hotpp.utils import (
    _aggregate_new,
    _scatter_add,
    add_scaling,
    expand_to,
    find_distances,
    find_moment,
    res_add,
)


class _InferenceNodeBlock(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.graph_conv = source.graph_conv
        self.self_interact = source.self_interact
        self.non_linear = source.non_linear
        self.register_buffer("norm_factor", source.norm_factor)
        self.radial_factors = None
        self.used_radial_ways = sorted({p[1] for p in self.graph_conv.tensor_product.combinations})
        if self.graph_conv.conv_mode != "node_j":
            raise ValueError("Optimized inference supports only conv_mode=node_j")
        for linear in self.graph_conv.tensor_product.linear_list:
            if linear.linear.bias is not None:
                raise ValueError("Moving linear after scatter requires bias-free paths")

    def forward(
        self,
        node_info: Dict[int, torch.Tensor],
        edge_info: Dict[int, torch.Tensor],
        batch_data: Dict[str, torch.Tensor],
    ) -> Dict[int, torch.Tensor]:
        idx_i, idx_j = batch_data["idx_i"], batch_data["idx_j"]
        n_atoms = batch_data["atomic_number"].shape[0]
        _, dij, _ = find_distances(batch_data)
        factors = None
        if self.radial_factors is not None:
            factors = self.radial_factors(dij)
            radial = dij
        else:
            radial = self.graph_conv.radial_fn(dij)

        # U(h[j]) = U(h)[j]: apply the channel map once per atom.
        node_linear = self.graph_conv.U(node_info)
        x = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for way in range(self.graph_conv.max_in_way + 1):
            x[way] = node_linear[way][idx_j]

        y = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for way, mixing in enumerate(self.graph_conv.rbf_mixing_list):
            if way in self.used_radial_ways:
                factor = factors[way] if factors is not None else mixing(radial, batch_data)
                y[way] = find_moment(batch_data, way).unsqueeze(1) * expand_to(
                    factor, way + 2
                )

        reduced = torch.jit.annotate(Dict[int, torch.Tensor], {})
        # A bias-free channel map commutes with the neighbor sum.
        for p, linear in enumerate(self.graph_conv.tensor_product.linear_list):
            x_way, y_way, out_way = self.graph_conv.tensor_product.combinations[p]
            product = _aggregate_new(x[x_way], y[y_way], x_way, y_way, out_way)
            node_product = _scatter_add(product, idx_i, dim_size=n_atoms)
            output = linear(node_product)
            if out_way in reduced:
                reduced[out_way] = reduced[out_way] + output
            else:
                reduced[out_way] = output

        normalized = torch.jit.annotate(Dict[int, torch.Tensor], {})
        for way in reduced:
            normalized[way] = reduced[way] / self.norm_factor
        result = self.non_linear(self.self_interact(normalized))
        return res_add(node_info, result)


class _InferenceMiaoNet(MiaoNet):
    def __init__(self, source):
        nn.Module.__init__(self)
        self.register_buffer("mean", source.mean)
        self.register_buffer("std", source.std)
        self.embedding_layer = source.embedding_layer
        self.target_way = dict(source.target_way)
        self.readout_layer = source.readout_layer
        self.multipole_readout = getattr(source, "multipole_readout", None)
        self.lr_model = getattr(source, "lr_model", None)
        self.en_equivalent_blocks = source.en_equivalent_blocks
        for block in self.en_equivalent_blocks:
            if block.edge_block is not None:
                raise ValueError("Optimized inference supports only no_update edges")
            block.node_block = _InferenceNodeBlock(block.node_block)

    def get_init_info(self, batch_data: Dict[str, torch.Tensor]):
        if getattr(self, "_fused_topology", False):
            # Build inside capture, once per step, even when only the identities
            # of neighbors change. The graph owns a fresh dictionary each call.
            from .fused_topology import _inline_topology, build_topology
            i, j = batch_data["idx_i"], batch_data["idx_j"]
            n = batch_data["coordinate"].shape[0]
            cutoff = getattr(self, "_inline_cutoff", None)
            if cutoff is not None and i.is_cuda and i.numel():
                dist = find_distances(batch_data)[1]
                batch_data["_fused_csr"] = _inline_topology(i, j, n, dist.detach(), cutoff)
            else:
                batch_data["_fused_csr"] = build_topology(i, j, n)
        nodes = {0: self.embedding_layer(batch_data=batch_data)}
        edges = torch.jit.annotate(Dict[int, torch.Tensor], {})
        return nodes, edges


def _make_inference_variant(reference):
    """Return the validated algebraic rewrite as a frozen deep copy."""
    model = copy.deepcopy(reference)
    if hasattr(model, "models") and "main" in model.models:
        source = model.models["main"]
        if type(source) is not MiaoNet:
            raise TypeError("Only an ordinary MiaoNet main potential is supported")
        model.models["main"] = _InferenceMiaoNet(source)
    elif type(model) is MiaoNet:
        source = model
        model = _InferenceMiaoNet(source)
        for name in ("cutoff", "all_elements"):
            if hasattr(source, name):
                model.register_buffer(name, getattr(source, name))
    else:
        raise TypeError("Expected a MiaoNet or a composite with a MiaoNet main potential")
    return model.eval().requires_grad_(False)


@torch.compiler.disable
def _prepare_strained_geometry(batch_data):
    if "has_add_scaling" in batch_data:
        return
    scaling = batch_data["scaling"]
    if scaling.shape[0] != 1:
        add_scaling(batch_data)
        return
    # All atoms and periodic images share this strain. The backward pass
    # contracts X.T @ dX directly instead of scattering E separate 3x3s.
    matrix = scaling[0]
    batch_data["coordinate"] = batch_data["coordinate"] @ matrix
    if "cell" in batch_data:
        batch_data["cell"] = batch_data["cell"] @ scaling
    if "offset" in batch_data:
        batch_data["offset"] = batch_data["offset"] @ matrix
    batch_data["has_add_scaling"] = torch.tensor(True)


@torch.compiler.disable
def _stable_reduce(values, batch_index, batch_count):
    if batch_count == 1:
        return values.sum(dim=0, dtype=torch.float64, keepdim=True)
    return _scatter_add(values.double(), batch_index, dim_size=batch_count)


class _StaticEnergyModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(
        self,
        batch_data: Dict[str, torch.Tensor],
        properties: List[str],
        create_graph: bool = False,
    ) -> Dict[str, torch.Tensor]:
        for prop in properties:
            if prop not in ["energy", "forces", "virial", "stress"]:
                raise ValueError("Optimized inference supports only E/F/virial/stress")
        derivatives = torch.jit.annotate(List[torch.Tensor], [])
        if "forces" in properties:
            batch_data["coordinate"].requires_grad_()
        if "virial" in properties or "stress" in properties:
            batch_data["scaling"].requires_grad_()
            if torch.jit.is_scripting():
                add_scaling(batch_data)
            else:
                _prepare_strained_geometry(batch_data)
        if "forces" in properties:
            derivatives.append(batch_data["coordinate"])
        if "virial" in properties or "stress" in properties:
            derivatives.append(batch_data["scaling"])

        output = self.model.calculate(batch_data)
        site = output["site_energy"]
        result = torch.jit.annotate(Dict[str, torch.Tensor], {})
        if "energy" in properties:
            if torch.jit.is_scripting():
                result["energy_p"] = _scatter_add(
                    site.double(),
                    batch_data["batch"],
                    dim_size=batch_data["n_atoms"].shape[0],
                )
            else:
                result["energy_p"] = _stable_reduce(
                    site, batch_data["batch"], batch_data["n_atoms"].shape[0]
                )
            if "energy_lr" in output:
                result["energy_p"] = result["energy_p"] + output["energy_lr"].double()

        grads = torch.jit.annotate(List[Optional[torch.Tensor]], [])
        if len(derivatives) > 0:
            total = site.sum()
            if "energy_lr" in output:
                total = total + output["energy_lr"].sum()
            grads = list(
                torch.autograd.grad(
                    [total], derivatives, create_graph=create_graph
                )
            )
        if "forces" in properties:
            force_grad = grads[0]
            if force_grad is not None:
                result["forces_p"] = -force_grad
        if "virial" in properties or "stress" in properties:
            strain_grad = grads[-1]
            if strain_grad is not None:
                if "virial" in properties:
                    result["virial_p"] = -strain_grad
                if "stress" in properties:
                    result["stress_p"] = (
                        strain_grad / batch_data["volume"][:, None, None]
                    )
        return result


class _GraphReplay(nn.Module):
    """Fixed-shape CUDA Graph replay including per-call device input copies."""

    def __init__(
        self,
        model,
        batch,
        properties,
        static_input_keys=(),
        physical_edge_count=None,
        padding_offset=None,
        padding_indices=None,
    ):
        super().__init__()
        self.model = model
        self.properties = tuple(properties)
        self.static_input_keys = frozenset(static_input_keys)
        unknown = self.static_input_keys - set(batch)
        if unknown:
            raise ValueError(f"Unknown static input keys: {sorted(unknown)}")
        self.inputs = {key: value.detach().clone() for key, value in batch.items()}
        self.physical_edge_count = (
            self.inputs["idx_i"].numel()
            if physical_edge_count is None
            else int(physical_edge_count)
        )
        self.padding_offset = padding_offset
        self.padding_indices = padding_indices
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        needs_grad = any(p in properties for p in ("forces", "virial", "stress"))
        with torch.cuda.stream(stream), torch.set_grad_enabled(needs_grad):
            for _ in range(10):
                self.model(dict(self.inputs), list(self.properties), create_graph=False)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph, stream=stream), torch.set_grad_enabled(needs_grad):
            self.outputs = self.model(
                dict(self.inputs), list(self.properties), create_graph=False
            )
        torch.cuda.synchronize()

    def forward(self, batch_data, properties, create_graph=False):
        if create_graph or tuple(properties) != self.properties:
            raise ValueError(
                "CUDA replay requires the captured properties and create_graph=False"
            )
        with torch.no_grad():
            for key, target in self.inputs.items():
                source = batch_data[key]
                if (
                    source.shape != target.shape
                    or source.dtype != target.dtype
                    or source.device != target.device
                ):
                    raise ValueError(
                        f"CUDA replay input contract changed for {key}; recapture required"
                    )
                if key not in self.static_input_keys:
                    target.copy_(source)
        self.graph.replay()
        return self.outputs

    def forward_staged(self, batch_data, properties, create_graph=False):
        """Copy variable-length edges into persistent graph input buffers."""
        if create_graph or tuple(properties) != self.properties:
            raise ValueError(
                "CUDA replay requires the captured properties and create_graph=False"
            )
        edge_count = int(batch_data["idx_i"].numel())
        capacity = int(self.inputs["idx_i"].numel())
        if edge_count > capacity or batch_data["idx_j"].numel() != edge_count:
            raise ValueError("Staged edge input exceeds the captured capacity")
        # Validate the whole call before growing the active prefix. A failed
        # longer call must never leave live edges in a future short replay.
        for key, target in self.inputs.items():
            source = batch_data[key]
            if source.device != target.device or source.layout != torch.strided:
                raise ValueError(f"CUDA replay device or layout changed for {key}")
            if key in ("idx_i", "idx_j", "offset"):
                if source.shape != (edge_count, *target.shape[1:]):
                    raise ValueError(f"Invalid staged edge shape for {key}")
            elif source.shape != target.shape:
                raise ValueError(f"CUDA replay input shape changed for {key}")
        with torch.no_grad():
            for key, target in self.inputs.items():
                source = batch_data[key]
                if key in ("idx_i", "idx_j", "offset"):
                    target[:edge_count].copy_(source)
                elif key not in self.static_input_keys:
                    target.copy_(source)
            if edge_count < self.physical_edge_count:
                for name in ("idx_i", "idx_j"):
                    tail = self.inputs[name][edge_count : self.physical_edge_count]
                    if self.padding_indices is None:
                        tail.zero_()
                    else:
                        tail.copy_(self.padding_indices[edge_count : self.physical_edge_count])
                if self.padding_offset is None:
                    raise RuntimeError("Missing staged padding offset")
                self.inputs["offset"][edge_count : self.physical_edge_count].copy_(
                    self.padding_offset
                )
        self.physical_edge_count = edge_count
        self.graph.replay()
        return self.outputs


class _FusedRadialFactors(nn.Module):
    """Fold adjacent frozen linear maps and pack the required radial orders.

    (A x + b) times a scalar cutoff, followed by bias-free B, equals
    (B A x + B b) times that cutoff. Build the coefficients in FP64, then
    return to the original network dtype; geometry gradients remain live.
    """

    def __init__(self, node_block):
        super().__init__()
        radial = node_block.graph_conv.radial_fn
        if type(radial) is not MLPPoly or type(radial.mlp[-1]) is not nn.Linear:
            raise ValueError("Radial folding requires MLPPoly ending in an ordinary Linear")
        self.basis = radial.radial_fn
        self.prefix = radial.mlp[:-1]
        self.cutoff_fn = radial.cutoff_fn
        self.ways = node_block.used_radial_ways
        last = radial.mlp[-1]
        weights, biases = [], []
        self.widths = []
        for way in self.ways:
            wrapper = node_block.graph_conv.rbf_mixing_list[way].linear
            if type(wrapper) is not ElementIndependentLinear:
                raise ValueError("Radial folding requires element-independent bias-free mixing")
            mixing = wrapper.linear
            if type(mixing) is not nn.Linear or mixing.bias is not None:
                raise ValueError("Radial folding requires element-independent bias-free mixing")
            weights.append((mixing.weight.double() @ last.weight.double()).to(last.weight.dtype))
            if last.bias is not None:
                biases.append((mixing.weight.double() @ last.bias.double()).to(last.weight.dtype))
            self.widths.append(mixing.out_features)
        self.register_buffer("weight", torch.cat(weights, dim=0))
        self.register_buffer("bias", torch.cat(biases) if biases else None)

    def forward(self, distances):
        basis = self.basis(distances)
        packed = F.linear(self.prefix(basis), self.weight, self.bias)
        if self.cutoff_fn is not None:
            packed = packed * self.cutoff_fn(distances.unsqueeze(-1))
        pieces = torch.split(packed, self.widths, dim=-1)
        return {way: part for way, part in zip(self.ways, pieces)}


def _fuse_radial_factors(model):
    main = model.models["main"] if hasattr(model, "models") else model
    for block in main.en_equivalent_blocks:
        block.node_block.radial_factors = _FusedRadialFactors(block.node_block)


class _FlatLinear(nn.Linear):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() <= 2:
            return F.linear(inputs, self.weight, self.bias)
        shape = list(inputs.shape)
        shape[-1] = self.out_features
        flattened = inputs.reshape(-1, self.in_features)
        return F.linear(flattened, self.weight, self.bias).reshape(shape)


def _flatten_linears(model):
    """Replace Linear layouts on the already detached inference copy."""
    def replace(parent):
        for name, child in list(parent.named_children()):
            if type(child) is nn.Linear:
                layer = _FlatLinear(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
                layer.weight = child.weight
                layer.bias = child.bias
                setattr(parent, name, layer)
            else:
                replace(child)

    replace(model)
    return model.eval().requires_grad_(False)


def _auto_flash_reason(reference, radial_table, compensated, staged_inputs, static_input_keys, fuse_radial):
    """Pick a compatible plan once. Never switch plans on an execution error."""
    if staged_inputs or static_input_keys:
        return "staged or static inputs use the Flash input contract"
    if fuse_radial or radial_table != "inline":
        return "automatic native selection requires radial_table='inline'"
    if compensated:
        return "preserving the requested Flash compensated projections"
    from .native_cuda.compatibility import flash_reason
    reason = flash_reason(reference)
    if reason is not None:
        return reason
    device = next(reference.parameters()).device
    if device.type != "cuda" or any(p.device != device for p in reference.parameters()):
        return "native execution requires a single CUDA device"
    # Check just the toolchain / shared library here. Errors in weight packing,
    # graph capture or execution must reach the caller, including CUDA OOM.
    import subprocess
    from .native_cuda import library
    major, minor = torch.cuda.get_device_capability(device)
    try:
        library(10 * major + minor)
    except (OSError, subprocess.CalledProcessError, RuntimeError, AttributeError, ValueError) as error:
        return f"native library unavailable: {error}"
    return None


class PreparedInference:
    """Prepare one frozen ordinary MiaoNet for repeated CUDA inference.

    ``reference`` must be an eager HotPP module, not a frozen TorchScript
    archive. ``properties`` and atom count are fixed for a captured graph;
    changing edge count within the reserved capacity does not recapture.
    The default "fast" backend preserves the original execution path.
    "auto" uses the verified inline 64-channel native plan when compatible,
    otherwise Flash. Inspect backend and fallback_reason after construction.
    "flash" and "fused" are interchangeable names for the same HotPP Flash
    rank-0/1/2 kernels. Both approximations below are opt-in under either name.
    radial_table=True opts into validated radial interpolation. The "inline"
    option evaluates the same interpolant inside the CUDA message kernels.
    With compensated=True, eligible frozen channel maps use three FP16
    products with FP32 accumulation. Validate both approximations for new models.
    ``static_input_keys`` is an advanced deployment option: callers must
    rebuild the runtime before any named tensor value changes.
    For native_cuda, workspace_limit_bytes optionally caps the internal CUDA
    arena. Inputs, outputs and model weights are outside that arena.
    """

    def __init__(
        self,
        reference,
        *,
        compile_model=True,
        flatten=True,
        properties=("energy", "forces"),
        capacity_multiple=256,
        capacity_factor=1.2,
        static_input_keys=(),
        staged_inputs=False,
        fuse_radial=False,
        distribute_padding=True,
        optimize_long_range=True,
        backend="fast",
        radial_table=False,
        compensated=False,
        workspace_limit_bytes=None,
    ):
        if backend not in ("fast", "fused", "flash", "native_cuda", "auto"):
            raise ValueError("backend must be 'fast', 'fused', 'flash', 'native_cuda' or 'auto'")
        self.requested_backend = backend
        self.fallback_reason = None
        if compensated and backend == "fast":
            raise ValueError("Compensated projections require 'fused', 'flash' or 'native_cuda'")
        static_input_keys = tuple(static_input_keys)
        if radial_table not in (True, False, "inline"):
            raise ValueError("Expected radial_table=True, False or 'inline'")
        if radial_table and (backend == "fast" or fuse_radial):
            raise ValueError("radial_table requires a fused or native backend without fuse_radial")
        if backend != "fast" and {"idx_i", "idx_j", "offset"}.intersection(static_input_keys):
            raise ValueError("fused inference refreshes all edge inputs on every call")
        if capacity_multiple < 1 or capacity_factor < 1:
            raise ValueError(
                "capacity_multiple must be positive and capacity_factor >= 1"
            )
        if torch.get_float32_matmul_precision() != "highest":
            raise ValueError(
                "Validated inference requires torch float32 matmul precision 'highest'"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("PreparedInference requires CUDA")
        self.cutoff = float(reference.cutoff)
        self.properties = list(properties)
        self.capacity_multiple = int(capacity_multiple)
        self.capacity_factor = float(capacity_factor)
        self.static_input_keys = static_input_keys
        self.staged_inputs = bool(staged_inputs)
        self.distribute_padding = bool(distribute_padding)
        if (
            self.staged_inputs
            and any(p in properties for p in ("virial", "stress"))
            and "scaling" not in self.static_input_keys
        ):
            raise ValueError(
                "Staged virial/stress inference requires scaling to be static"
            )
        if backend == "auto":
            self.fallback_reason = _auto_flash_reason(
                reference, radial_table, compensated, staged_inputs, static_input_keys, fuse_radial
            )
            backend = "flash" if self.fallback_reason else "native_cuda"
        if workspace_limit_bytes is not None and backend != "native_cuda":
            raise ValueError("workspace_limit_bytes requires the native_cuda backend")
        self.backend = backend
        self._use_fused = backend in ("fused", "flash")
        if backend == "native_cuda":
            if fuse_radial or radial_table not in (False, "inline"):
                raise ValueError("native_cuda requires radial_table=False or 'inline' without fuse_radial")
            from .native_cuda import NativeInference
            self.native = NativeInference(
                reference, properties=self.properties, compensated=compensated, radial_table=radial_table,
                capacity_multiple=self.capacity_multiple, capacity_factor=self.capacity_factor,
                workspace_limit_bytes=workspace_limit_bytes,
            )
            self.model = self.native._weights
            self.model_device, self.model_dtype = self.native.device, torch.float32
            self._lr_source = self.graph = self.key = None
            self.fused_layers = ()
            self.radial_table, self.compensated = radial_table, self.native.compensated
            self.capacity = self.captures = 0
            return
        source = _make_inference_variant(reference)
        main = source.models["main"] if hasattr(source, "models") else source
        self._lr_main = main
        self._lr_source = getattr(main, "lr_model", None)
        self._lr_cell_key = None
        self.optimize_long_range = optimize_long_range
        if hasattr(source, "models"):
            for name, component in source.models.items():
                if name != "main" and getattr(component, "lr_model", None) is not None:
                    raise ValueError("PreparedInference supports a long-range module only on the main MiaoNet")
        for block in main.en_equivalent_blocks:
            for mixing in block.node_block.graph_conv.rbf_mixing_list:
                inner = getattr(mixing.linear, "linear", mixing.linear)
                if inner.bias is not None:
                    raise ValueError(
                        "Zero-message padding requires bias-free radial mixing"
                    )
                if self._use_fused and type(mixing.linear) is not ElementIndependentLinear:
                    raise ValueError("Fused messages require element-independent radial mixing")
        if fuse_radial:
            _fuse_radial_factors(source)
        self.fused_layers = ()
        self.radial_table = radial_table
        self.compensated = compensated
        if self._use_fused:
            from .fused_inference import prepare_fused
            self.fused_layers = prepare_fused(main, self.radial_table, self.compensated)
        if flatten:
            source = _flatten_linears(source)
        self.model_dtype = next(source.parameters()).dtype
        self.model_device = next(source.parameters()).device
        self.model = _StaticEnergyModel(source)
        if compile_model:
            self.model = torch.compile(self.model, dynamic=False)
        self.graph = None
        self.key = None
        self.captures = 0
        self.capacity = 0

    def fresh_native(self):
        """Give a resident consumer its own graph and immutable execution layout."""
        if self.backend != "native_cuda":
            raise ValueError("fresh_native is only available with native_cuda")
        clone = copy.copy(self)
        clone.native = self.native.fresh()
        clone.capacity = clone.captures = 0
        return clone

    def predict_atoms(self, atoms):
        """Evaluate one ASE Atoms object and return independent device tensors.

        This convenience path builds neighbors on the CPU for every frame.
        Call the runtime with a GPU batch directly if neighbors are available.
        """
        from .data.utils import AtomsDataset, atoms_collate_fn

        if set(self.static_input_keys) - {"scaling"}:
            raise ValueError("predict_atoms only supports static scaling")
        if not len(atoms):
            raise ValueError("predict_atoms expects a nonempty ASE structure")
        # Never request labels from the attached ASE calculator.
        geometry_dtype = torch.float64 if self.backend == "native_cuda" else None
        frame = AtomsDataset.atoms_to_data(atoms, self.cutoff, properties=(),
                                          geometry_dtype=geometry_dtype)
        batch = atoms_collate_fn([frame])
        batch["scaling"] = torch.eye(3, dtype=self.model_dtype).unsqueeze(0)
        if "stress" in self.properties:
            batch["volume"] = torch.tensor([atoms.get_volume()], dtype=self.model_dtype)
        inputs = {
            key: value.to(device=self.model_device,
                          dtype=geometry_dtype if geometry_dtype and key in ("coordinate", "offset")
                          else self.model_dtype if value.is_floating_point() else value.dtype)
            for key, value in batch.items()
        }
        with torch.enable_grad():
            output = self(inputs)
        return {key: value.detach().clone() for key, value in output.items()}

    def _normalize_for_model(self, batch):
        normalized = dict(batch)
        for name in ("atomic_number", "idx_i", "idx_j", "n_atoms", "batch"):
            normalized[name] = batch[name].to(dtype=torch.int64)
        for name in ("coordinate", "offset", "scaling"):
            normalized[name] = batch[name].to(dtype=self.model_dtype)
        if "volume" in batch:
            normalized["volume"] = batch["volume"].to(dtype=self.model_dtype)
        if "cell" in batch:
            normalized["cell"] = batch["cell"].to(dtype=self.model_dtype)
        return normalized

    def __call__(self, batch):
        if self._use_fused or self.backend == "native_cuda":
            if any(k in batch for k in ("rij", "dij", "uij", "has_add_scaling", "_fused_csr")) or any(
                name.startswith("moment") for name in batch
            ):
                raise ValueError("Pass fresh geometry without cached features to fused inference")
        if self.backend == "native_cuda":
            if not self.native.capacity:
                self.native.capacity_factor = self.capacity_factor
                self.native.capacity_multiple = self.capacity_multiple
            try:
                return self.native(batch)
            finally:
                self.capacity, self.captures = self.native.capacity, self.native.captures
        if batch["n_atoms"].numel() != 1 or batch["coordinate"].shape[0] == 0:
            raise ValueError("PreparedInference expects one nonempty structure per call")
        edge_count = batch["idx_i"].numel()
        if self._use_fused:
            if batch["coordinate"].device != self.model_device or torch.cuda.current_device() != self.model_device.index:
                raise ValueError("Fused inputs, model and current CUDA device must match")
            if (batch["idx_i"].shape != (edge_count,) or batch["idx_j"].shape != (edge_count,)
                    or batch["offset"].shape != (edge_count, 3)
                    or batch["coordinate"].shape != (batch["atomic_number"].shape[0], 3)):
                raise ValueError("Invalid atom or directed edge shape for fused inference")
            for key in ("idx_i", "idx_j"):
                if batch[key].dtype not in (torch.int32, torch.int64):
                    raise ValueError("Expected integer edge indices")
            if not self.staged_inputs and any(batch[k].dtype != torch.float32 for k in ("coordinate", "offset", "scaling")):
                raise ValueError("Use FP32 inputs or staged_inputs=True for fused inference")
        same_atoms = self.key is not None and self.key[0] == batch["coordinate"].shape
        capacity = self.capacity if same_atoms else 0
        if edge_count > capacity:
            capacity = (
                math.ceil(
                    edge_count * self.capacity_factor / self.capacity_multiple
                )
                * self.capacity_multiple
            )
        capacity = max(capacity, self.capacity_multiple)
        extra = capacity - edge_count
        key = (
            batch["coordinate"].shape,
            batch["n_atoms"].shape,
            capacity,
            self.model_dtype if self.staged_inputs else batch["coordinate"].dtype,
            batch["coordinate"].device,
        )
        if self._lr_source is not None:
            if "cell" not in batch or batch["cell"].shape != (1, 3, 3):
                raise ValueError("Long-range inference needs cell with shape [1, 3, 3]")
            geometry_keys = ["cell"]
            if any(p in self.properties for p in ("virial", "stress")):
                geometry_keys.append("scaling")
            if self._lr_cell_key is None or any(name not in self.static_input_keys for name in geometry_keys):
                cell_key = tuple(tuple(batch[name].detach().cpu().reshape(-1).tolist()) for name in geometry_keys)
            else:
                cell_key = self._lr_cell_key
            key += (cell_key,)
        padded = None
        padding_vector = None
        padding_indices = None
        if not self.staged_inputs or self.key != key:
            model_batch = (
                self._normalize_for_model(batch) if self.staged_inputs else batch
            )
            padded = dict(model_batch)
            if self.distribute_padding:
                if self.key == key:
                    padding_indices = self.graph.padding_indices
                else:
                    padding_indices = torch.arange(
                        capacity, dtype=model_batch["idx_i"].dtype,
                        device=model_batch["idx_i"].device,
                    ) % batch["coordinate"].shape[0]
            if extra or self.staged_inputs:
                padding_vector = model_batch["offset"].new_zeros((1, 3))
                distance = self.cutoff + 1
                if any(p in self.properties for p in ("virial", "stress")):
                    # A dummy self-edge along x maps to the first row of S.
                    # Only its length matters. Avoid a synchronizing inverse
                    # and refresh the length on every dynamic strain change.
                    row = model_batch["scaling"].detach()[0, 0]
                    distance = distance / torch.linalg.vector_norm(row)
                padding_vector[:, 0] = distance
            if extra:
                for name in ("idx_i", "idx_j"):
                    indices = (
                        model_batch[name].new_zeros(extra) if padding_indices is None
                        else padding_indices[edge_count:]
                    )
                    padded[name] = torch.cat(
                        (model_batch[name], indices)
                    )
                padded["offset"] = torch.cat(
                    (model_batch["offset"], padding_vector.expand(extra, 3))
                )
        if self.key != key:
            if self._use_fused and (
                torch.get_float32_matmul_precision() != "highest" or torch.is_autocast_enabled()
            ):
                raise ValueError("Use FP32 highest without autocast when capturing fused inference")
            self.graph = None
            # A failed resize cannot reuse the key of the discarded graph.
            self.key = None
            self.capacity = 0
            if self._lr_source is not None:
                from hotpp.long_range_inference import prepare_long_range
                strain = any(p in self.properties for p in ("virial", "stress"))
                cell = padded["cell"][0].detach()
                if strain:
                    cell = cell @ padded["scaling"][0].detach()
                self._lr_main.lr_model = prepare_long_range(
                    self._lr_source, cell, strain, self.optimize_long_range,
                )
                self._lr_cell_key = cell_key
            with torch._dynamo.config.patch(
                recompile_limit=64, fail_on_recompile_limit_hit=True
            ):
                self.graph = _GraphReplay(
                    self.model,
                    padded,
                    self.properties,
                    static_input_keys=self.static_input_keys,
                    physical_edge_count=edge_count,
                    padding_offset=padding_vector,
                    padding_indices=padding_indices,
                )
            self.key = key
            self.capacity = capacity
            self.captures += 1
        if self.staged_inputs:
            return self.graph.forward_staged(
                batch, self.properties, create_graph=False
            )
        return self.graph(padded, self.properties, create_graph=False)


__all__ = ["PreparedInference"]
