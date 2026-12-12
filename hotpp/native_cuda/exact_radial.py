"""Describe the original frozen radial network for interpolation-free CUDA.

Keep the returned ctypes descriptor alive until graph construction completes.
The tensor owner supplied via keep() must live through every graph replay.
"""

import ctypes as ct
import math

import torch
from torch import nn

from ..layer.cutoff import CosineCutoff, PolynomialCutoff, SmoothCosineCutoff
from ..layer.radial import BesselPoly, MLPPoly
from ..layer.utils import ElementIndependentLinear


_MAX_LAYERS = 32
_ACTIVATION = {nn.SiLU: 1, nn.Tanh: 2, nn.ReLU: 3}


class _Affine(ct.Structure):
    _fields_ = [("k", ct.c_int), ("n", ct.c_int), ("activation", ct.c_int),
                ("w", ct.c_void_p), ("bias", ct.c_void_p)]


class ExactRadial(ct.Structure):
    _fields_ = [("basis", ct.c_int), ("depth", ct.c_int), ("frequencies", ct.c_void_p),
                ("layers", _Affine * _MAX_LAYERS), ("mixing", ct.c_void_p)]


@torch.no_grad()
def exact_layer(node, c, keep):
    """Return (host descriptor, cutoff, polynomial power, cosine start)."""
    conv = node.graph_conv
    radial = conv.radial_fn
    if (type(radial) is not MLPPoly or type(radial.radial_fn) is not BesselPoly
            or radial.radial_fn.cutoff_fn is not None or type(radial.mlp) is not nn.Sequential):
        raise ValueError("Exact radial requires BesselPoly followed by a plain MLP")
    if c not in (16, 32, 64, 128) or len(conv.rbf_mixing_list) != 3:
        raise ValueError("Expected three native radial orders at a supported channel width")
    fn = radial.cutoff_fn
    if type(fn) not in (PolynomialCutoff, CosineCutoff, SmoothCosineCutoff):
        raise ValueError("Unsupported exact radial cutoff")
    cutoff = float(fn.cutoff)
    start = float(fn.cutoff_smooth) if type(fn) is SmoothCosineCutoff else 0.
    power = float(fn.p) if type(fn) is PolynomialCutoff else 0.
    if not (math.isfinite(cutoff) and 0 <= start < cutoff):
        raise ValueError("Invalid radial cutoff interval")
    if type(fn) is PolynomialCutoff and not (1 <= power <= 16 and power.is_integer()):
        raise ValueError("Expected integer cutoff power in 1..16")

    freq = radial.radial_fn.freqs

    def check(t, shape):
        if (t.shape != shape or t.dtype != torch.float32 or t.device != freq.device
                or t.requires_grad or not bool(torch.isfinite(t).all())):
            raise ValueError(f"Expected finite frozen FP32 parameters of shape {shape}")
        return t

    basis = freq.numel()
    check(freq, (basis,))
    if not (1 <= basis <= 65536) or bool((freq == 0).any()):
        raise ValueError("Invalid Bessel frequencies")
    layers = list(radial.mlp)
    if not (1 <= len(layers) < 2*_MAX_LAYERS and len(layers) % 2):
        raise ValueError("Expected between 1 and 32 radial affine layers")
    desc = ExactRadial()
    desc.basis = basis
    desc.depth = (len(layers)+1)//2
    desc.frequencies = keep(freq)
    k = basis
    for i, layer in enumerate(layers[::2]):
        if type(layer) is not nn.Linear or layer.in_features != k or not 1 <= layer.out_features <= 65536:
            raise ValueError("Invalid radial MLP dimensions")
        activation = 0
        if i+1 < desc.depth:
            activation = _ACTIVATION.get(type(layers[2*i+1]))
            if activation is None:
                raise ValueError("Expected SiLU, tanh or ReLU between radial affine maps")
        n = layer.out_features
        w = keep(check(layer.weight, (n, k)))
        b = keep(check(layer.bias, (n,))) if layer.bias is not None else None
        desc.layers[i] = _Affine(k, n, activation, w, b)
        k = n
    projections = []
    for mix in conv.rbf_mixing_list:
        if (type(mix.linear) is not ElementIndependentLinear
                or type(mix.linear.linear) is not nn.Linear or mix.linear.linear.bias is not None):
            raise ValueError("Exact radial requires element-independent bias-free mixing")
        projections.append(check(mix.linear.linear.weight, (c, k)))
    # Concatenation only. Do not fold this matrix into the final affine map.
    desc.mixing = keep(torch.cat(projections, dim=0))
    return desc, cutoff, int(power), start
