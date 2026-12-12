"""Metadata-only routing for the ordinary 64-channel inline CUDA engine."""

from __future__ import annotations

from numbers import Integral

import torch
from torch import nn

from ..fused_inference import _BODY, _END, _START
from ..layer.activate import TensorSilu
from ..layer.cutoff import CosineCutoff, PolynomialCutoff, SmoothCosineCutoff
from ..layer.embedding import AtomicEmbedding, AtomicOneHot
from ..layer.equivalent import (
    GraphConvLayer, NonLinearLayer, SelfInteractionLayer, TensorLinear, TensorProductLayer,
)
from ..layer.radial import BesselPoly, MLPPoly
from ..layer.readout import ReadoutLayer, ReadoutMLP
from ..layer.utils import ElementIndependentLinear, ElementLinear
from ..model.base import MultiAtomicModule
from ..model.ground_energy import GroundEnergy
from ..model.miao import MiaoBlock, MiaoNet, UpdateNodeBlock


_C = 64
_ENERGY = {"site_energy": 0}


def _linear(layer, inputs, outputs, *, bias=True):
    return (type(layer) is nn.Linear and layer.in_features == inputs
            and layer.out_features == outputs and layer.weight.shape == (outputs, inputs)
            and (layer.bias is None or (bias and layer.bias.shape == (outputs,))))


def _channels(layer, ranks):
    return (type(layer) is SelfInteractionLayer and type(layer.linear_list) is nn.ModuleList
            and len(layer.linear_list) == ranks
            and all(_linear(m, _C, _C, bias=(q == 0)) for q, m in enumerate(layer.linear_list)))


def _silu(layer):
    return (type(layer) is TensorSilu and layer.weights.shape == (_C,)
            and layer.bias.shape == (_C,))


def _atomic_numbers(elements):
    return (isinstance(elements, (list, tuple)) and bool(elements)
            and all(isinstance(z, Integral) and z >= 0 for z in elements)
            and len(set(elements)) == len(elements))


def _radial_reason(conv, cutoff):
    radial = conv.radial_fn
    if (type(radial) is not MLPPoly or type(radial.radial_fn) is not BesselPoly
            or radial.radial_fn.cutoff_fn is not None or type(radial.mlp) is not nn.Sequential):
        return "expected a Bessel basis followed by a smooth radial MLP"
    # Independently trained MLPs are fine. The envelope must be shared.
    # Identity is a sufficient check without reading device scalars.
    if radial.cutoff_fn is not cutoff or conv.cutoff_fn is not cutoff:
        return "radial layers do not share one cutoff"
    width = radial.radial_fn.n_channel
    if width < 1 or radial.radial_fn.freqs.shape != (width,) or len(radial.mlp) % 2 != 1:
        return "unsupported Bessel basis or radial MLP layout"
    for index, layer in enumerate(radial.mlp):
        if index % 2:
            if type(layer) not in (nn.SiLU, nn.Tanh):
                return "inline radial interpolation requires SiLU or tanh"
        else:
            if type(layer) is not nn.Linear or not _linear(layer, width, layer.out_features):
                return "unsupported radial projection"
            width = layer.out_features
    if (radial.n_channel != width or type(conv.rbf_mixing_list) is not nn.ModuleList
            or len(conv.rbf_mixing_list) != 3):
        return "expected three radial orders with a common MLP width"
    for mix in conv.rbf_mixing_list:
        if (type(mix) is not ElementLinear or type(mix.linear) is not ElementIndependentLinear
                or not _linear(mix.linear.linear, width, _C, bias=False)):
            return "expected element-independent bias-free radial mixing to 64 channels"
    return None


def _block_reason(block, paths, cutoff):
    if type(block) is not MiaoBlock or block.edge_block is not None:
        return "expected an ordinary MiaoBlock without edge updates"
    node = block.node_block
    if type(node) is not UpdateNodeBlock or node.norm_factor.numel() != 1:
        return "expected an ordinary training node block with scalar normalization"
    conv = node.graph_conv
    if type(conv) is not GraphConvLayer or conv.conv_mode != "node_j":
        return "expected node_j graph convolution"
    inputs, outputs = (1 if paths is _START else 3), (1 if paths is _END else 3)
    if (conv.max_in_way != inputs - 1 or conv.max_r_way != 2 or not _channels(conv.U, inputs)
            or not _channels(node.self_interact, outputs)):
        return "expected 64-channel rank-0/1/2 channel and self-interaction maps"
    tp = conv.tensor_product
    if (type(tp) is not TensorProductLayer or tuple(tp.combinations) != paths
            or type(tp.linear_list) is not nn.ModuleList or len(tp.linear_list) != len(paths)
            or any(type(m) is not TensorLinear or not _linear(m.linear, _C, _C, bias=False)
                   for m in tp.linear_list)):
        return "unsupported tensor paths or path projections"
    activation = node.non_linear
    if (type(activation) is not NonLinearLayer or type(activation.activate_list) is not nn.ModuleList
            or len(activation.activate_list) != outputs
            or not all(_silu(a) for a in activation.activate_list)):
        return "expected TensorSilu on every output rank"
    return _radial_reason(conv, cutoff)


def _model_reason(reference):
    # Native packing bypasses the outer calculate() method entirely. In
    # particular, never discard a repulsion term or a custom combination.
    if type(reference) is MultiAtomicModule:
        modules = reference.models
        if type(modules) is not nn.ModuleDict or "main" not in modules:
            return "expected a standard composite with a main MiaoNet"
        main = modules["main"]
        for name, component in modules.items():
            if name != "main" and type(component) is not GroundEnergy:
                return (f"unsupported component {name!r} ({type(component).__name__}), "
                        "only GroundEnergy can accompany main")
    elif type(reference) is MiaoNet:
        modules = {"main": reference}
        main = reference
    else:
        return "expected an ordinary MiaoNet or standard MultiAtomicModule"
    if type(main) is not MiaoNet:
        return "expected an ordinary MiaoNet main potential"
    if getattr(main, "lr_model", None) is not None or getattr(main, "multipole_readout", None) is not None:
        return "long-range or multipole models need Flash"
    if reference.target_way != _ENERGY or main.target_way != _ENERGY:
        return "expected only a scalar site_energy target"
    if main.mean.numel() != 1 or main.std.numel() != 1:
        return "expected scalar energy normalization"
    emb = main.embedding_layer
    if type(emb) is not AtomicEmbedding or type(emb.z_weights) is not nn.Embedding:
        return "expected an ordinary atomic number embedding"
    elements = emb.elements
    if not _atomic_numbers(elements):
        return "expected an explicit list of unique atomic numbers"
    nz = max(elements) + 1
    if (emb.n_channel != _C or emb.z_weights.weight.shape != (nz, _C)
            or emb.z_weights.max_norm is not None):
        return "expected a standard 64-channel embedding"
    for name, component in modules.items():
        if name == "main":
            continue
        one_hot = component.embedding_layer
        if (component.target_way != _ENERGY or type(one_hot) is not AtomicOneHot
                or type(one_hot.z_weights) is not nn.Embedding
                or one_hot.z_weights.max_norm is not None
                or not _atomic_numbers(one_hot.elements) or set(one_hot.elements) != set(elements)
                or one_hot.z_weights.weight.shape != (nz, len(elements))
                or component.ground_energy.shape != (len(elements),)):
            return "incompatible GroundEnergy embedding or energy table"
    readout = main.readout_layer
    if (type(readout) is not ReadoutLayer or readout.target_way != _ENERGY
            or type(readout.layer_dict) is not nn.ModuleDict
            or tuple(readout.layer_dict) != ("site_energy",)):
        return "expected a scalar energy readout without tensor invariants"
    head = readout.layer_dict["site_energy"]
    if (type(head) is not ReadoutMLP or not _silu(head.activate_fn)
            or type(head.layer1) is not TensorLinear or type(head.layer2) is not TensorLinear
            or not _linear(head.layer1.linear, _C, _C) or not _linear(head.layer2.linear, _C, 1)):
        return "expected an element-independent scalar TensorSilu readout"
    blocks = main.en_equivalent_blocks
    if type(blocks) is not nn.ModuleList or len(blocks) < 2:
        return "expected at least two ordinary MiaoNet message layers"
    cutoff = blocks[0].node_block.graph_conv.radial_fn.cutoff_fn
    if type(cutoff) not in (PolynomialCutoff, CosineCutoff, SmoothCosineCutoff):
        return "expected a polynomial or cosine cutoff"
    if (cutoff.cutoff.numel() != 1
            or (type(cutoff) is PolynomialCutoff and cutoff.p.numel() != 1)
            or (type(cutoff) is SmoothCosineCutoff and cutoff.cutoff_smooth.numel() != 1)):
        return "expected scalar cutoff parameters"
    for index, block in enumerate(blocks):
        paths = _START if index == 0 else _END if index == len(blocks) - 1 else _BODY
        reason = _block_reason(block, paths, cutoff)
        if reason:
            return f"block {index}: {reason}"
    for module in reference.modules():
        if ("forward" in vars(module) or "calculate" in vars(module)
                or module._forward_hooks or module._forward_pre_hooks):
            return "custom module methods or forward hooks need Flash"
    if any(p.dtype != torch.float32 for p in reference.parameters()):
        return "expected FP32 model parameters"
    return None


def flash_reason(reference) -> str | None:
    """Return why a training model should stay on Flash, or None for a candidate.

    Inspect only type, shape and Python metadata. Device, runtime options and
    numerical validation of the actual weights and table belong to preparation.
    Neither the model nor any tensor is copied, executed or moved here.
    """
    try:
        return _model_reason(reference)
    except (AttributeError, KeyError, IndexError, TypeError):
        return "incomplete or nonstandard MiaoNet training layout"
