"""Element-dependent channel maps for differentiable MiaoNet training."""

import torch
from torch import nn

from .layer.equivalent import ElementTensorLinear
from .layer.radial import MLPPoly
from .layer.utils import ElementIndependentLinear, ElementLinear, ElementTypeLinear


class _TrainingElementLinear(ElementTypeLinear):
    """Use one shared matrix product instead of a weight matrix per row.

    With few elements, selecting *after* projection trades extra arithmetic
    for much less memory traffic. All operations remain in the derivative
    graph, including the packing of the trainable weights.
    """

    def __init__(self, original):
        nn.Module.__init__(self)
        self.weights = original.weights
        self.register_parameter("bias", original.bias)
        self.register_buffer("atomic_number_to_type", original.atomic_number_to_type)
        self.train(original.training)

    def forward(self, input_features, batch_data):
        # Keep the original node/edge routing, including when N == E.
        types = self.get_indices(input_features, batch_data)
        x = input_features.movedim(1, -1)
        elements, _, outputs = self.weights.shape
        packed = self.weights.transpose(0, 1).flatten(1)
        values = (x @ packed).unflatten(-1, (elements, outputs)).movedim(-2, 1)
        rows = torch.arange(x.shape[0], device=x.device)
        selected = values[rows, types].movedim(-1, 1)
        if self.bias is None:
            return selected
        bias = self.bias[types]
        return selected + bias.reshape(bias.shape + (1,) * (selected.ndim - 2))


def optimize_element_linears(variant):
    """Rewrite the training copy after rebinding its parameters to the owner."""
    for name, layer in list(variant.named_modules(remove_duplicate=False)):
        if not name or type(layer) not in (ElementTypeLinear, ElementTensorLinear):
            continue
        elements, inputs, _ = layer.weights.shape
        # The output temporary replaces [rows, inputs, outputs] by
        # [rows, ..., elements, outputs]. Keep the direct path for many types.
        if elements > 8 or elements >= inputs:
            continue
        if layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks:
            continue
        owner, _, field = name.rpartition(".")
        setattr(variant.get_submodule(owner), field, _TrainingElementLinear(layer))


def element_radial_factors(conv, distances, batch):
    """Return the three radial orders as contiguous [edge, channel] tensors.

    The final MLP affine and bias-free mixing commute with the scalar cutoff.
    Contract their weights anew in each forward so the optimizer still owns
    both maps and a force loss can differentiate through both of them.
    Return None for layouts that require the original radial implementation.
    """
    radial = conv.radial_fn
    mixing = conv.rbf_mixing_list
    if (type(radial) is not MLPPoly or type(radial.mlp) is not nn.Sequential
            or not len(radial.mlp) or type(radial.mlp[-1]) is not nn.Linear
            or len(mixing) != 3 or not all(type(m) is ElementLinear for m in mixing)):
        return None
    last = radial.mlp[-1]
    layers = [m.linear for m in mixing]
    if all(type(m) is ElementIndependentLinear for m in layers):
        if not all(type(m.linear) is nn.Linear and m.linear.bias is None
                   and m.linear.weight.shape == layers[0].linear.weight.shape for m in layers):
            return None
        width = layers[0].linear.out_features
        elements = 0
        matrix = torch.cat([m.linear.weight for m in layers])
    elif all(type(m) in (ElementTypeLinear, _TrainingElementLinear) for m in layers):
        if not all(m.bias is None and m.weights.shape == layers[0].weights.shape for m in layers):
            return None
        elements, inputs, width = layers[0].weights.shape
        if elements > 8 or elements >= inputs:
            return None
        matrix = torch.cat([m.weights.transpose(1, 2) for m in layers]).flatten(0, 1)
    else:
        return None

    hidden = radial.radial_fn(distances)
    for index, layer in enumerate(radial.mlp):
        if index < len(radial.mlp) - 1:
            hidden = layer(hidden)
    weight = matrix @ last.weight
    bias = None if last.bias is None else matrix @ last.bias
    values = nn.functional.linear(hidden, weight, bias)
    if elements:
        # A per-order lookup also respects checkpoints whose type tables
        # have different row orderings. Select all three orders in one pass.
        types = torch.stack([m.get_indices(hidden, batch) for m in layers])
        edges = torch.arange(hidden.shape[0], device=hidden.device)
        orders = torch.arange(3, device=hidden.device)
        values = values.unflatten(-1, (3, elements, width))[edges, orders[:, None], types]
    else:
        values = values.unflatten(-1, (3, width)).transpose(0, 1)
    if radial.cutoff_fn is not None:
        values = values * radial.cutoff_fn(distances.unsqueeze(-1))
    return values.contiguous().unbind(0)
