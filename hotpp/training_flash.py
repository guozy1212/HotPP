"""Trainable rank 0/1/2 messages with explicit first and second pullbacks.

Unlike the frozen inference blocks, every projection, activation and radial
map reads the current parameters on each forward, with gradients enabled.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

from .fused_inference import _START, _BODY, _END
from .utils import find_distances, res_add


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, start, *args):
        ctx.start = start
        ctx.save_for_backward(*args)
        if start is None:
            from .fused_message import _vjp
            return _vjp(*args)
        from .fused_endpoints import _vjp
        return _vjp(*args[:13], start, *args[13:])

    @staticmethod
    @once_differentiable
    def backward(ctx, *tangents):
        from .training_adjoint import second_vjp
        a = ctx.saved_tensors
        dx, df, du, dg = second_vjp(
            ctx.start, a[:3], a[3:6], a[6], a[7:13], a[13:],
            tangents[:3], tangents[3:6], tangents[6],
        )
        return (None, *dx, *df, du, *([None] * 6), *dg)


class _Message(torch.autograd.Function):
    @staticmethod
    def forward(ctx, start, *args):
        ctx.start = start
        ctx.save_for_backward(*args)
        if start is None:
            from .fused_message import message
            return message(*args)
        from .fused_endpoints import _endpoint
        return _endpoint(*args, start)

    @staticmethod
    def backward(ctx, *g):
        grads = _Pullback.apply(ctx.start, *ctx.saved_tensors, *g)
        return (None, *grads, *([None] * 6))


def message(start, x, factors, u, topology):
    """None selects the full body. True/False select first/last layer."""
    if start:
        x = (x[0], x[0].new_empty(0), x[0].new_empty(0))
    return _Message.apply(start, *x, *factors, u, *topology)


class _TrainNode(nn.Module):
    def __init__(self, node, start):
        super().__init__()
        self.start = start
        self.graph_conv = node.graph_conv
        self.self_interact = node.self_interact
        self.non_linear = node.non_linear
        self.register_buffer("norm_factor", node.norm_factor)
        paths = self.graph_conv.tensor_product.combinations
        self.groups = tuple(tuple(i for i, spec in enumerate(paths) if spec[2] == rank)
                            for rank in range(len(self.self_interact.linear_list)))

    def forward(self, node_info, edge_info, batch_data):
        from .training_element import element_radial_factors
        conv = self.graph_conv
        _, d, u = find_distances(batch_data)
        x = [linear(node_info[r].movedim(1, -1)).contiguous()
             for r, linear in enumerate(conv.U.linear_list)]
        factors = element_radial_factors(conv, d, batch_data)
        if factors is None:
            radial = conv.radial_fn(d)
            factors = tuple(layer(radial, batch_data).contiguous()
                            for layer in conv.rbf_mixing_list)
        if "_flash_valid" in batch_data:
            factors = tuple(f * batch_data["_flash_valid"] for f in factors)
        products = message(self.start, x, factors, u.contiguous(), batch_data["_fused_csr"])
        # Paths with the same output rank share one GEMM. Pack parameters
        # inside autograd so both the input and each path get their gradients.
        paths = conv.tensor_product.linear_list
        out = {}
        for rank, group in enumerate(self.groups):
            weights = [paths[i].linear.weight for i in group]
            weight = weights[0] if len(group) == 1 else torch.cat(weights, dim=1)
            merged = F.linear(products[rank], weight) / self.norm_factor
            out[rank] = self.self_interact.linear_list[rank](merged).movedim(-1, 1)
        return res_add(node_info, self.non_linear(out))


def install(model):
    """Rewrite only matching training blocks on the shared-parameter copy."""
    from .fused_message import is_available, supports_channels
    if not is_available():
        raise RuntimeError("Flash training requires Triton and torch.library.custom_op")
    main = model.models["main"] if hasattr(model, "models") else model
    param = next(main.parameters())
    if not param.is_cuda or param.dtype != torch.float32:
        raise ValueError("Flash training requires a CUDA FP32 model")
    selected = []
    for index, block in enumerate(main.en_equivalent_blocks):
        node = block.node_block
        conv = node.graph_conv
        spec = tuple(conv.tensor_product.combinations)
        # Dipole heads end with ranks 0 and 1. Their paths are exactly
        # the scalar and vector groups of the body. Discard its rank 2.
        if spec not in (_START, _BODY, _END, tuple(p for p in _BODY if p[2] <= 1)):
            continue
        start = True if spec == _START else False if spec == _END else None
        width = conv.U.linear_list[0].out_features
        if (not supports_channels(width) or len(conv.rbf_mixing_list) != 3
                or len(conv.U.linear_list) != (1 if start else 3)
                or len(node.self_interact.linear_list) != 1 + max(p[2] for p in spec)
                or any(m.out_features != width for m in conv.U.linear_list)
                or any(m.linear.in_features != width for m in conv.tensor_product.linear_list)):
            continue
        block.node_block = _TrainNode(node, start)
        selected.append(index)
    if not selected:
        raise ValueError("No supported Flash training blocks. Use layout for this model.")
    main._fused_topology = True
    return tuple(selected)
