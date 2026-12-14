"""Frozen rank-0/1/2 message blocks for the opt-in fused inference backend.

The parameterized HotPP model remains the only checkpoint format. All packed
maps and interpolation tables are private to a PreparedInference instance.
"""
import torch
from torch import nn

from .layer.activate import TensorSilu
from .utils import find_distances, res_add


# Ordering here is part of the kernel ABI, including within each output rank.
_START = ((0, 0, 0), (0, 1, 1), (0, 2, 2))
_END = ((0, 0, 0), (1, 1, 0), (2, 2, 0))
_BODY = ((0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 1), (1, 1, 0),
         (1, 1, 2), (1, 2, 1), (2, 0, 2), (2, 1, 1), (2, 2, 0), (2, 2, 2))


class _Projection(nn.Module):
    """Combine bias-free per-path maps with the following affine channel map."""

    def __init__(self, block, rank, compensated=False):
        super().__init__()
        tp = block.graph_conv.tensor_product
        affine = block.self_interact.linear_list[rank]
        paths = [layer.linear for spec, layer in zip(tp.combinations, tp.linear_list)
                 if spec[-1] == rank]
        if any(path.bias is not None for path in paths):
            raise ValueError("Fused path projections must be bias-free")
        # Sum over paths before the activation. Apply the bias exactly once.
        weight = torch.cat([p.weight.detach().double() for p in paths], dim=1)
        packed = (affine.weight.detach().double() @ weight) / block.norm_factor.double()
        self.register_buffer("weight", packed.to(affine.weight.dtype).contiguous())
        self.register_buffer("bias", affine.bias.detach() if affine.bias is not None else None)
        self.compensated = None
        if compensated:
            from .fused_linear import build_linear
            self.compensated = build_linear(self.weight, self.bias)

    def forward(self, packed):
        shape = packed.shape[:-1]
        matrix = packed.reshape(-1, packed.shape[-1])
        if self.compensated is not None and matrix.shape[0] >= 4096:
            y = self.compensated(matrix)
        else:
            y = torch.nn.functional.linear(matrix, self.weight, self.bias)
        return y.view(*shape, self.weight.shape[0]).movedim(-1, 1)


class _ChannelMap(nn.Module):
    def __init__(self, layer):
        super().__init__()
        from .fused_linear import build_linear
        self.original = layer
        self.matrix = build_linear(layer.weight, layer.bias)

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] < 4096:
            return self.original(x)
        y = self.matrix(flat.contiguous())
        return y.view(*x.shape[:-1], y.shape[-1])


class _FusedNode(nn.Module):
    def __init__(self, block, kind, table, compensated):
        super().__init__()
        self.kind = kind
        self.channels = block.graph_conv.U.linear_list
        if compensated:
            self.channels = nn.ModuleList(_ChannelMap(layer) for layer in self.channels)
        self.maps = nn.ModuleList(_Projection(block, r, compensated) for r in range(1 if kind == "end" else 3))
        self.non_linear = block.non_linear
        self.gate = all(type(a) is TensorSilu for a in self.non_linear.activate_list)
        self.table = None
        self.inline = table == "inline"
        self.folded = block.radial_factors
        if table:
            from .fused_radial import build_radial
            self.table = build_radial(block)
        elif self.folded is None:
            self.radial_fn = block.graph_conv.radial_fn
            self.mixing = block.graph_conv.rbf_mixing_list

    def forward(self, node_info, edge_info, batch_data):
        _, d, u = find_distances(batch_data)
        x = []
        for k, layer in enumerate(self.channels):
            h = node_info[k].movedim(1, -1)
            if (k and self.kind == "body" and self.gate and self.inline
                    and isinstance(layer, _ChannelMap) and layer.matrix.packed
                    and h.is_cuda and h.is_contiguous() and h.shape[-1] == 64
                    and h.numel() >= 4096*64):
                value, skip = layer.matrix.with_residual(h.view(-1, 64))
                x.append(value.view_as(h))
                node_info[k] = skip.view_as(h).movedim(-1, 1)
            else:
                x.append(layer(h).contiguous())
        topo = batch_data["_fused_csr"]
        if self.inline:
            radial = self.table
            if self.kind == "body":
                from .fused_message import table_message
                packed = table_message(*x, d.contiguous(), u.contiguous(), radial.table,
                                       radial.scale, radial.cutoff, radial.power, radial.start, *topo)
            else:
                from .fused_endpoints import table_endpoint
                packed = table_endpoint(x, d.contiguous(), u.contiguous(), topo,
                                        self.kind == "start", radial)
        else:
            packed = self._message(x, d, u, topo, batch_data)
        output = {r: layer(packed[r]) for r, layer in enumerate(self.maps)}
        if self.gate:
            from .fused_activation import activate
            for r, activation in enumerate(self.non_linear.activate_list):
                x_r = output[r]
                if r == 0:
                    node_info[r] = node_info[r] + torch.nn.functional.silu(x_r)
                else:
                    previous = node_info.get(r)
                    if previous is not None:
                        previous = previous.movedim(1, -1).contiguous().movedim(-1, 1)
                    node_info[r] = activate(x_r, previous, activation.weights, activation.bias)
            return node_info
        return res_add(node_info, self.non_linear(output))

    def _message(self, x, d, u, topo, batch_data):
        if self.table is not None:
            factors = self.table(d)
        elif self.folded is not None:
            factors = self.folded(d)
        else:
            radial = self.radial_fn(d)
            factors = [layer(radial, batch_data) for layer in self.mixing]
        f = [factors[r].contiguous() for r in range(3)]
        if self.kind == "body":
            from .fused_message import message
            packed = message(x[0], x[1], x[2], f[0], f[1], f[2], u.contiguous(), *topo)
        else:
            from .fused_endpoints import endpoint
            packed = endpoint(x, f, u.contiguous(), topo, self.kind == "start")
        return packed


def prepare_fused(main, table=False, compensated=False):
    """Replace compatible blocks in the frozen copy. Leave other ranks alone."""
    from .fused_message import is_available, supports_channels
    if not is_available():
        raise RuntimeError("Fused inference requires CUDA, Triton and torch.library.custom_op")
    parameter = next(main.parameters())
    if parameter.dtype != torch.float32 or not parameter.is_cuda:
        raise ValueError("Fused inference requires a CUDA FP32 model")
    selected = []
    for index, block in enumerate(main.en_equivalent_blocks):
        node = block.node_block
        conv = node.graph_conv
        spec = tuple(conv.tensor_product.combinations)
        kind = {_START: "start", _BODY: "body", _END: "end"}.get(spec)
        if kind is None:
            continue
        width = conv.U.linear_list[0].out_features
        if (len(conv.U.linear_list) != (1 if kind == "start" else 3)
                or len(node.self_interact.linear_list) != (1 if kind == "end" else 3)
                or len(conv.tensor_product.linear_list) != len(spec)
                or not supports_channels(width)
                or any(layer.out_features != width for layer in conv.U.linear_list)
                or any(layer.linear.in_features != width for layer in conv.tensor_product.linear_list)
                or len(conv.rbf_mixing_list) != 3):
            continue
        block.node_block = _FusedNode(node, kind, table, compensated)
        selected.append(index)
    if not selected:
        raise ValueError("No compatible rank-0/1/2 blocks. Use backend='fast' for this model.")
    main._fused_topology = True
    if table == "inline" and len(selected) == len(main.en_equivalent_blocks):
        main._inline_cutoff = max(b.node_block.table.cutoff for b in main.en_equivalent_blocks)
    return tuple(selected)
