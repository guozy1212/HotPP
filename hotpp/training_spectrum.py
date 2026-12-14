"""Analytic first and second derivatives of the real-FFT PME quadratic form.

The FFT layout, assignment weights, influence correction and cutoff are those
of the original mesh. Only density and the inverse cell are variable here.
Volume, source moments and their self energies stay in ordinary autograd.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _spectrum(S, INV, FREQ, INFL, MULT, ALPHA, DS, DINV, FIELD, PART,
              n, nz, HVP: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    block = tl.program_id(0)
    j = block * BLOCK + tl.arange(0, BLOCK)
    valid = j < n
    offset = b * n + j
    re = tl.load(S + 2 * offset, valid, 0.)
    im = tl.load(S + 2 * offset + 1, valid, 0.)
    power = re * re + im * im
    f = ()
    for i in tl.static_range(3):
        f += (6.283185307179586 * tl.load(FREQ + 3 * j + i, valid, 0.),)
    w = ()
    dw = ()
    k2 = tl.full((BLOCK,), 0., tl.float32)
    dk2 = tl.full((BLOCK,), 0., tl.float32)
    for i in tl.static_range(3):
        row = b * 9 + 3 * i
        v = (f[0] * tl.load(INV + row) + f[1] * tl.load(INV + row + 1)
             + f[2] * tl.load(INV + row + 2))
        w += (v,)
        k2 += v * v
        if HVP:
            dv = (f[0] * tl.load(DINV + row) + f[1] * tl.load(DINV + row + 1)
                  + f[2] * tl.load(DINV + row + 2))
            dw += (dv,)
            dk2 += 2. * v * dv

    alpha = tl.load(ALPHA)
    a = 0.25 / (alpha * alpha)
    t = tl.where(k2 == 0., 1., k2)
    influence = tl.load(INFL + j, valid, 0.)
    mult = tl.load(MULT + j % nz)
    green = tl.where(k2 == 0., 0., 12.566370614359172 * tl.exp(-a * t) / t) * influence
    q = -a - 1. / t
    gp = green * q
    weight = power * gp * mult
    if HVP:
        dre = tl.load(DS + 2 * offset, valid, 0.)
        dim = tl.load(DS + 2 * offset + 1, valid, 0.)
        dot = re * dre + im * dim
        gpp = green * (q * q + 1. / (t * t))
        dweight = mult * (2. * dot * gp + power * gpp * dk2)
        fr = dre * green + re * gp * dk2
        fi = dim * green + im * gp * dk2
    else:
        er = 0.5 * power * green * mult
        fr = re * green
        fi = im * green
    # irfftn already supplies the multiplicity of internal frequencies.
    tl.store(FIELD + 2 * offset, fr, valid)
    tl.store(FIELD + 2 * offset + 1, fi, valid)
    dest = PART + (b * tl.num_programs(0) + block) * 10
    if not HVP:
        tl.store(dest, tl.sum(er.to(tl.float64), 0))
    else:
        tl.store(dest, 0.)
    for i in tl.static_range(3):
        if HVP:
            vcell = dweight * w[i] + weight * dw[i]
        else:
            vcell = weight * w[i]
        for l in tl.static_range(3):
            tl.store(dest + 1 + 3*i + l, tl.sum(vcell * f[l], 0))


_DIMS = (-3, -2, -1)


def _evaluate(shape, spectrum, inverse, frequencies, influence, mult, alpha, dr=None, di=None):
    b, x, y, nz = spectrum.shape
    n = x * y * nz
    block = 512
    bins = triton.cdiv(n, block)
    partial = spectrum.real.new_empty((b, bins, 10), dtype=torch.float64)
    field = torch.empty_like(spectrum)
    direction = None if dr is None else torch.fft.rfftn(dr.contiguous(), dim=_DIMS).contiguous()
    with torch.cuda.device(spectrum.device):
        _spectrum[(bins, b)](
            torch.view_as_real(spectrum), inverse, frequencies, influence, mult, alpha,
            torch.view_as_real(direction) if direction is not None else None,
            di.contiguous() if di is not None else None, torch.view_as_real(field), partial,
            n, nz, direction is not None, block, num_warps=4,
        )
    sums = partial.sum(1)
    grad = torch.fft.irfftn(field, s=shape, dim=_DIMS, norm="forward")
    return sums[:, 0], grad, sums[:, 1:].float().reshape(b, 3, 3)


class _Energy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, density, inverse, frequencies, influence, mult, alpha):
        shape = density.shape[1:]
        spectrum = torch.fft.rfftn(density, dim=_DIMS).contiguous()
        args = (spectrum, inverse, frequencies, influence, mult, alpha)
        energy, dr, di = _evaluate(shape, *args)
        ctx.shape = shape
        ctx.set_materialize_grads(False)
        # Returning both derivatives makes their mixed derivatives visible to
        # autograd, even though the public API exposes the energy alone.
        ctx.save_for_backward(dr, di, *args)
        return energy, dr, di

    @staticmethod
    def backward(ctx, grad, hr, hi):
        dr, di, *args = ctx.saved_tensors
        gr = gi = None
        if grad is not None:
            gr = dr * grad.float().view(-1, 1, 1, 1)
            gi = di * grad.float().view(-1, 1, 1)
        if hr is not None or hi is not None:
            if torch.is_grad_enabled():
                raise RuntimeError("PME Flash training supports up to second derivatives")
            _, vr, vi = _evaluate(ctx.shape, *args,
                                  torch.zeros_like(dr) if hr is None else hr,
                                  torch.zeros_like(di) if hi is None else hi)
            gr = vr if gr is None else gr + vr
            gi = vi if gi is None else gi + vi
        return gr, gi, None, None, None, None


def spectral_energy(density, inverse, frequencies, influence, multiplicity, alpha):
    """Return unnormalised reciprocal energies for one group of equal grids."""
    args = (density, inverse, frequencies, influence, multiplicity, alpha)
    if not density.is_cuda or any(x.device != density.device or x.dtype != torch.float32 for x in args):
        raise ValueError("Flash PME needs CUDA FP32 inputs on a single device")
    if any(x.requires_grad for x in args[2:]):
        raise ValueError("Flash PME requires fixed mesh constants and alpha")
    b, x, y, z = density.shape
    nz = z // 2 + 1
    n = x * y * nz
    if (min(density.shape) < 1 or b > 65535 or max(3*n, 2*b*n) >= 2**31 - 2048
            or inverse.shape != (b, 3, 3) or frequencies.shape != (x, y, nz, 3)
            or influence.numel() != n or multiplicity.numel() != nz or alpha.numel() != 1):
        raise ValueError("Invalid or oversized Flash PME mesh")
    return _Energy.apply(*(value.contiguous() for value in args))[0]
