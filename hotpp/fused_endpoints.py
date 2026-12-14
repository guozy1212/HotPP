"""Fused scalar-to-tensor and tensor-to-scalar MiaoNet paths.

These use the same directed graph as the eleven-path body. Coordinate
gradients include the angular and radial factors. No edge tensor products
are retained for backward. Only imported when Triton is available.
"""
from typing import Tuple

import torch
from torch import Tensor
import triton
import triton.language as tl

from .fused_message import supports_channels
from .fused_radial_inline import inline_factors, validate_inline


@triton.jit
def _end_scatter(X, V, T, D, TABLE, U, I, PTR, ORDER, OUT, N, E,
                 C: tl.constexpr, ORIGIN: tl.constexpr, SCALE: tl.constexpr,
                 CUT: tl.constexpr, POWER: tl.constexpr, START: tl.constexpr,
                 PARTS: tl.constexpr):
    # The last layer contracts a full, generally asymmetric rank-two feature.
    # Read it once per source, send only the three scalars to each center.
    j = tl.program_id(0) // PARTS
    part = tl.program_id(0) % PARTS
    c = tl.arange(0, C)
    s = tl.load(X + j*C + c)
    vx = tl.load(V + j*3*C + c)
    vy = tl.load(V + (j*3+1)*C + c)
    vz = tl.load(V + (j*3+2)*C + c)
    a = T + j*9*C + c
    xx, yy, zz = tl.load(a), tl.load(a+4*C), tl.load(a+8*C)
    xy = tl.load(a+C) + tl.load(a+3*C)
    xz = tl.load(a+2*C) + tl.load(a+6*C)
    yz = tl.load(a+5*C) + tl.load(a+7*C)
    begin = tl.maximum(tl.load(PTR+j), 0)
    end = tl.minimum(tl.load(PTR+j+1), E)
    for k in tl.range(begin+part, end, PARTS, num_stages=1):
        e = tl.minimum(tl.maximum(tl.load(ORDER+k), 0), E-1)
        i = tl.minimum(tl.maximum(tl.load(I+e), 0), N-1)
        x, y, z = tl.load(U+3*e), tl.load(U+3*e+1), tl.load(U+3*e+2)
        f, g, h, _, _, _ = inline_factors(D, TABLE, e, c, C, ORIGIN, SCALE, CUT, POWER, START, False)
        v = vx*x + vy*y + vz*z
        q = xx*x*x + yy*y*y + zz*z*z + xy*x*y + xz*x*z + yz*y*z
        dst = OUT + i*3*C + c
        tl.atomic_add(dst, s*f, sem="relaxed")
        tl.atomic_add(dst+C, v*g, sem="relaxed")
        tl.atomic_add(dst+2*C, q*h, sem="relaxed")


@triton.jit
def _endpoint_forward(X, V, T, F0, F1, F2, U, J, PTR, ORDER, A, B, D,
                      N, E, C: tl.constexpr, START: tl.constexpr,
                      ORIGIN: tl.constexpr = 0, SCALE: tl.constexpr = 0,
                      CUT: tl.constexpr = 0., POWER: tl.constexpr = 0, SMOOTH: tl.constexpr = 0.):
    i = tl.program_id(0)
    c = tl.arange(0, C)
    s = tl.full((C,), 0., tl.float32)
    vx = tl.full((C,), 0., tl.float32)
    vy = tl.full((C,), 0., tl.float32)
    vz = tl.full((C,), 0., tl.float32)
    xx = tl.full((C,), 0., tl.float32)
    xy = tl.full((C,), 0., tl.float32)
    xz = tl.full((C,), 0., tl.float32)
    yy = tl.full((C,), 0., tl.float32)
    yz = tl.full((C,), 0., tl.float32)
    zz = tl.full((C,), 0., tl.float32)
    start = tl.maximum(0, tl.load(PTR + i))
    end = tl.minimum(E, tl.load(PTR + i + 1))
    for pos in tl.range(start, end, num_stages=1):
        e = tl.minimum(tl.maximum(tl.load(ORDER + pos), 0), E - 1)
        j = tl.minimum(tl.maximum(tl.load(J + e), 0), N - 1)
        x = tl.load(U + e * 3)
        y = tl.load(U + e * 3 + 1)
        z = tl.load(U + e * 3 + 2)
        a = tl.load(X + j * C + c)
        if ORIGIN:
            r, f, g, _, _, _ = inline_factors(F0, F1, e, c, C, ORIGIN, SCALE, CUT, POWER, SMOOTH, False)
        else:
            r = tl.load(F0 + e * C + c)
            f = tl.load(F1 + e * C + c)
            g = tl.load(F2 + e * C + c)
        s += a * r
        if START:
            v = a * f
            t = a * g
            vx += v * x
            vy += v * y
            vz += v * z
            xx += t * x * x
            xy += t * x * y
            xz += t * x * z
            yy += t * y * y
            yz += t * y * z
            zz += t * z * z
        else:
            vptr = V + j * 3 * C + c
            tptr = T + j * 9 * C + c
            vx += f * (tl.load(vptr) * x + tl.load(vptr+C) * y + tl.load(vptr+2*C) * z)
            # Full input tensor, including all off-diagonal entries.
            qx = tl.load(tptr) * x + tl.load(tptr+C) * y + tl.load(tptr+2*C) * z
            qy = tl.load(tptr+3*C) * x + tl.load(tptr+4*C) * y + tl.load(tptr+5*C) * z
            qz = tl.load(tptr+6*C) * x + tl.load(tptr+7*C) * y + tl.load(tptr+8*C) * z
            vy += g * (qx*x + qy*y + qz*z)
    if START:
        tl.store(A + i*C + c, s)
        b = B + i*3*C + c
        tl.store(b, vx)
        tl.store(b+C, vy)
        tl.store(b+2*C, vz)
        d = D + i*9*C + c
        tl.store(d, xx)
        tl.store(d+C, xy)
        tl.store(d+2*C, xz)
        tl.store(d+3*C, xy)
        tl.store(d+4*C, yy)
        tl.store(d+5*C, yz)
        tl.store(d+6*C, xz)
        tl.store(d+7*C, yz)
        tl.store(d+8*C, zz)
    else:
        out = A + i*3*C + c
        tl.store(out, s)
        tl.store(out+C, vx)
        tl.store(out+2*C, vy)


@triton.jit
def _sum4(a,b,c,d,e,f,g,h):
    return a+e,b+f,c+g,d+h


@triton.jit
def _endpoint_backward(X,V,T,F0,F1,F2,U,I,PTR,ORDER,A,B,D,DX,DV,DT,DF0,DF1,DF2,DU,
                       N, E, C: tl.constexpr, START: tl.constexpr,
                       ORIGIN: tl.constexpr = 0, SCALE: tl.constexpr = 0,
                       CUT: tl.constexpr = 0., POWER: tl.constexpr = 0, SMOOTH: tl.constexpr = 0.):
    # Dually, incoming scalar adjoints generate vector and matrix gradients.
    j = tl.program_id(0)
    c = tl.arange(0, C)
    s = tl.load(X + j*C + c)
    ds = tl.full((C,), 0., tl.float32)
    dx = tl.full((C,), 0., tl.float32)
    dy = tl.full((C,), 0., tl.float32)
    dz = tl.full((C,), 0., tl.float32)
    xx = tl.full((C,), 0., tl.float32)
    xy = tl.full((C,), 0., tl.float32)
    xz = tl.full((C,), 0., tl.float32)
    yy = tl.full((C,), 0., tl.float32)
    yz = tl.full((C,), 0., tl.float32)
    zz = tl.full((C,), 0., tl.float32)
    start = tl.maximum(0, tl.load(PTR + j))
    end = tl.minimum(E, tl.load(PTR + j + 1))
    for pos in tl.range(start, end, num_stages=1):
        e = tl.minimum(tl.maximum(tl.load(ORDER + pos), 0), E - 1)
        i = tl.minimum(tl.maximum(tl.load(I + e), 0), N - 1)
        x = tl.load(U + e*3)
        y = tl.load(U + e*3 + 1)
        z = tl.load(U + e*3 + 2)
        if ORIGIN:
            r, f, g, dr, df, dg = inline_factors(F0, F1, e, c, C, ORIGIN, SCALE, CUT, POWER, SMOOTH, True)
        else:
            r = tl.load(F0 + e*C + c)
            f = tl.load(F1 + e*C + c)
            g = tl.load(F2 + e*C + c)
        if START:
            a = tl.load(A + i*C + c)
            b = s
            d = s
            vptr = B + i*3*C + c
            tptr = D + i*9*C + c
        else:
            a = tl.load(A + i*3*C + c)
            b = tl.load(A + (i*3+1)*C + c)
            d = tl.load(A + (i*3+2)*C + c)
            vptr = V + j*3*C + c
            tptr = T + j*9*C + c
        vx = tl.load(vptr)
        vy = tl.load(vptr+C)
        vz = tl.load(vptr+2*C)
        txx = tl.load(tptr)
        tyy = tl.load(tptr+4*C)
        tzz = tl.load(tptr+8*C)
        txy = tl.load(tptr+C) + tl.load(tptr+3*C)
        txz = tl.load(tptr+2*C) + tl.load(tptr+6*C)
        tyz = tl.load(tptr+5*C) + tl.load(tptr+7*C)
        p = vx*x + vy*y + vz*z
        q = txx*x*x + tyy*y*y + tzz*z*z + txy*x*y + txz*x*z + tyz*y*z
        ds += r * a
        if ORIGIN:
            radial = dr*a*s + df*b*p + dg*d*q
        else:
            tl.store(DF0 + e*C + c, a*s)
            tl.store(DF1 + e*C + c, b*p)
            tl.store(DF2 + e*C + c, d*q)
        vf = b*f
        tg = d*g
        ux = vf*vx + tg*(2*txx*x + txy*y + txz*z)
        uy = vf*vy + tg*(2*tyy*y + txy*x + tyz*z)
        uz = vf*vz + tg*(2*tzz*z + txz*x + tyz*y)
        if ORIGIN:
            dd, du0, du1, du2 = tl.reduce((radial, ux, uy, uz), 0, _sum4)
            tl.store(DF0 + e, dd)
        else:
            du0, du1, du2 = tl.sum(ux, 0), tl.sum(uy, 0), tl.sum(uz, 0)
        tl.store(DU + e*3, du0)
        tl.store(DU + e*3+1, du1)
        tl.store(DU + e*3+2, du2)
        if START:
            ds += f*p + g*q
        else:
            dx += vf*x
            dy += vf*y
            dz += vf*z
            xx += tg*x*x
            xy += tg*x*y
            xz += tg*x*z
            yy += tg*y*y
            yz += tg*y*z
            zz += tg*z*z
    tl.store(DX + j*C + c, ds)
    if not START:
        dv = DV + j*3*C + c
        tl.store(dv, dx)
        tl.store(dv+C, dy)
        tl.store(dv+2*C, dz)
        dt = DT + j*9*C + c
        tl.store(dt, xx)
        tl.store(dt+C, xy)
        tl.store(dt+2*C, xz)
        tl.store(dt+3*C, xy)
        tl.store(dt+4*C, yy)
        tl.store(dt+5*C, yz)
        tl.store(dt+6*C, xz)
        tl.store(dt+7*C, yz)
        tl.store(dt+8*C, zz)

def _output_shapes(n, c, start):
    if start:
        return ((n, c), (n, 3, c), (n, 3, 3, c))
    return ((n, 3*c), (0,), (0,))


def _validate(x, v, t, f0, f1, f2, u, i, j, ip, io, jp, jo, start, *grads, inline=False):
    n, c = x.shape
    e = i.numel()
    if not x.is_cuda or not supports_channels(c) or n < 1 or max(n*9*c, e*c) >= 2**31:
        raise ValueError("Unsupported fused endpoint size or device")
    nodes = ((n,c), (0,), (0,)) if start else _output_shapes(n, c, True)
    shapes = nodes + ((e,3),) + _output_shapes(n, c, start)
    check = list(zip((x,v,t,u,*grads), shapes))
    if not inline:
        check.extend((f, (e,c)) for f in (f0, f1, f2))
    for a, shape in check:
        if a.shape != shape or a.dtype != torch.float32 or a.device != x.device or not a.is_contiguous():
            raise ValueError(f"Expected contiguous FP32 input of shape {shape} on {x.device}")
    for a, size in zip((i,j,ip,io,jp,jo), (e,e,n+1,e,n+1,e)):
        if a.shape != (size,) or a.dtype != torch.int32 or a.device != x.device or not a.is_contiguous():
            raise ValueError("Invalid index layout for fused endpoint")


@torch.library.custom_op("hotpp::endpoint", mutates_args=())
def _endpoint(x: Tensor, v: Tensor, t: Tensor, f0: Tensor, f1: Tensor, f2: Tensor, u: Tensor,
              i: Tensor, j: Tensor, ip: Tensor, io: Tensor, jp: Tensor, jo: Tensor,
              start: bool) -> Tuple[Tensor,Tensor,Tensor]:
    _validate(x,v,t,f0,f1,f2,u,i,j,ip,io,jp,jo,start)
    n, c = x.shape
    out = tuple(x.new_empty(shape) for shape in _output_shapes(n, c, start))
    with torch.cuda.device(x.device):
        _endpoint_forward[(n,)](x,v,t,f0,f1,f2,u,j,ip,io,*out,n,i.numel(),c,start,
                                 num_warps=max(1, c//32), num_stages=1)
    return out


@_endpoint.register_fake
def _fake(x,v,t,f0,f1,f2,u,i,j,ip,io,jp,jo,start):
    return tuple(x.new_empty(shape) for shape in _output_shapes(*x.shape, start))


@torch.library.custom_op("hotpp::endpoint_vjp", mutates_args=())
def _vjp(x: Tensor, v: Tensor, t: Tensor, f0: Tensor, f1: Tensor, f2: Tensor, u: Tensor,
         i: Tensor, j: Tensor, ip: Tensor, io: Tensor, jp: Tensor, jo: Tensor,
         start: bool, a: Tensor, b: Tensor, d: Tensor) -> Tuple[Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor]:
    grads = (a.contiguous(), b.contiguous(), d.contiguous())
    _validate(x,v,t,f0,f1,f2,u,i,j,ip,io,jp,jo,start,*grads)
    n, c = x.shape
    out = tuple(torch.empty_like(q) for q in (x,v,t,f0,f1,f2,u))
    with torch.cuda.device(x.device):
        _endpoint_backward[(n,)](x,v,t,f0,f1,f2,u,i,jp,jo,*grads,*out,n,i.numel(),c,start,
                                  num_warps=1 if c <= 64 else 4, num_stages=1)
    return out


@_vjp.register_fake
def _fake_vjp(x,v,t,f0,f1,f2,u,i,j,ip,io,jp,jo,start,a,b,d):
    return tuple(torch.empty_like(q) for q in (x,v,t,f0,f1,f2,u))


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-1])
    ctx.start = inputs[-1]


def _grad(ctx, a, b, d):
    return (*_vjp(*ctx.saved_tensors, ctx.start, a, b, d), None,None,None,None,None,None,None)


_endpoint.register_autograd(_grad, setup_context=_setup)


def endpoint(x, factors, direction, topology, start):
    """Return channels-last features in the projection's path order."""
    if start:
        return _endpoint(x[0], x[0].new_empty(0), x[0].new_empty(0),
                         *factors, direction, *topology, True)
    return _endpoint(*x, *factors, direction, *topology, False)


@torch.library.custom_op("hotpp::table_endpoint", mutates_args=())
def _table(x: Tensor, v: Tensor, t: Tensor, dist: Tensor, u: Tensor, table: Tensor,
           i: Tensor, j: Tensor, ip: Tensor, io: Tensor, jp: Tensor, jo: Tensor,
           start: bool, scale: int, cutoff: float, power: int, smooth: float
           ) -> Tuple[Tensor,Tensor,Tensor]:
    n, c = x.shape
    _validate(x,v,t,None,None,None,u,i,j,ip,io,jp,jo,start,inline=True)
    validate_inline(dist,table,scale,cutoff,power,smooth,i.numel(),c,x.device)
    out = tuple(x.new_empty(shape) for shape in _output_shapes(n, c, start))
    with torch.cuda.device(x.device):
        if not start and c == 64 and i.numel() >= n*16:
            parts = 4 if n < 512 else 2
            out[0].zero_()
            _end_scatter[(n*parts,)](x, v, t, dist, table, u, i, jp, jo, out[0], n, i.numel(),
                                      c, table.shape[0]-1, scale, cutoff, power, smooth, parts,
                                      num_warps=2, num_stages=1)
            return out
        _endpoint_forward[(n,)](x,v,t,dist,table,None,u,j,ip,io,*out,n,i.numel(),c,start,
                                 table.shape[0]-1,scale,cutoff,power,smooth,
                                 num_warps=max(1, c//32), num_stages=1)
    return out


@_table.register_fake
def _fake_table(x,v,t,dist,u,table,i,j,ip,io,jp,jo,start,scale,cutoff,power,smooth):
    return tuple(x.new_empty(shape) for shape in _output_shapes(*x.shape, start))


@triton.jit
def _frozen_embedding_vjp(X, DIST, U, TABLE, A, B, H, I, J, DD, DU,
                          N, E, C: tl.constexpr, ORIGIN: tl.constexpr,
                          SCALE: tl.constexpr, CUT: tl.constexpr,
                          POWER: tl.constexpr, SMOOTH: tl.constexpr):
    # The initial embedding depends only on atom types, never on positions.
    # With no source gradient to sum, edge programs can run independently.
    e = tl.program_id(0)
    if tl.load(DIST + e) >= CUT:
        tl.store(DD + e, 0.)
        for k in tl.static_range(3):
            tl.store(DU + 3*e + k, 0.)
        return
    c = tl.arange(0, C)
    i = tl.minimum(tl.maximum(tl.load(I + e), 0), N-1)
    j = tl.minimum(tl.maximum(tl.load(J + e), 0), N-1)
    x = tl.load(U + 3*e)
    y = tl.load(U + 3*e + 1)
    z = tl.load(U + 3*e + 2)
    s = tl.load(X + j*C + c)
    a = tl.load(A + i*C + c)
    v = B + i*3*C + c
    t = H + i*9*C + c
    vx = tl.load(v)
    vy = tl.load(v+C)
    vz = tl.load(v+2*C)
    xx = tl.load(t)
    yy = tl.load(t+4*C)
    zz = tl.load(t+8*C)
    xy = tl.load(t+C) + tl.load(t+3*C)
    xz = tl.load(t+2*C) + tl.load(t+6*C)
    yz = tl.load(t+5*C) + tl.load(t+7*C)
    _, f1, f2, da, db, dh = inline_factors(
        DIST, TABLE, e, c, C, ORIGIN, SCALE, CUT, POWER, SMOOTH, True
    )
    p = vx*x + vy*y + vz*z
    q = xx*x*x + yy*y*y + zz*z*z + xy*x*y + xz*x*z + yz*y*z
    tl.store(DD+e, tl.sum(s*(da*a + db*p + dh*q), 0))
    tl.store(DU+3*e, tl.sum(s*(f1*vx + f2*(2*xx*x + xy*y + xz*z)), 0))
    tl.store(DU+3*e+1, tl.sum(s*(f1*vy + f2*(2*yy*y + xy*x + yz*z)), 0))
    tl.store(DU+3*e+2, tl.sum(s*(f1*vz + f2*(2*zz*z + xz*x + yz*y)), 0))


@torch.library.custom_op("hotpp::embedding_vjp", mutates_args=())
def _embedding_vjp(x: Tensor, dist: Tensor, u: Tensor, table: Tensor, i: Tensor, j: Tensor,
                   scale: int, cutoff: float, power: int, smooth: float,
                   a: Tensor, b: Tensor, h: Tensor) -> Tuple[Tensor,Tensor]:
    n,c = x.shape
    edges = i.numel()
    grads = (a.contiguous(), b.contiguous(), h.contiguous())
    validate_inline(dist,table,scale,cutoff,power,smooth,edges,c,x.device)
    if not x.is_cuda or not supports_channels(c) or n < 1 or n*9*c >= 2**31 or edges*3 >= 2**31:
        raise ValueError("Invalid shape for the frozen embedding gradient")
    for value, shape in zip((x,u,*grads), ((n,c),(edges,3),*_output_shapes(n,c,True))):
        if (value.dtype != torch.float32 or value.shape != shape or value.device != x.device
                or not value.is_contiguous()):
            raise ValueError("Invalid frozen embedding input layout")
    for index in (i,j):
        if (index.dtype != torch.int32 or index.device != x.device or index.shape != (edges,)
                or not index.is_contiguous()):
            raise ValueError("Invalid frozen embedding indices")
    dd, du = torch.empty_like(dist), torch.empty_like(u)
    if edges:
        with torch.cuda.device(x.device):
            _frozen_embedding_vjp[(edges,)](
                x,dist,u,table,*grads,i,j,dd,du,n,edges,c,table.shape[0]-1,
                scale,cutoff,power,smooth,num_warps=1 if c <= 64 else 4,
            )
    return dd,du


@_embedding_vjp.register_fake
def _fake_embedding_vjp(x, dist, u, table, i, j, scale, cutoff, power, smooth, a, b, h):
    return torch.empty_like(dist), torch.empty_like(u)


@torch.library.custom_op("hotpp::table_endpoint_vjp", mutates_args=())
def _table_vjp(x: Tensor,v: Tensor,t: Tensor,dist: Tensor,u: Tensor,table: Tensor,
               i: Tensor,j: Tensor,ip: Tensor,io: Tensor,jp: Tensor,jo: Tensor,
               start: bool,scale: int,cutoff: float,power: int,smooth: float,
               a: Tensor,b: Tensor,d: Tensor) -> Tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
    n, c = x.shape
    grads = (a.contiguous(), b.contiguous(), d.contiguous())
    _validate(x,v,t,None,None,None,u,i,j,ip,io,jp,jo,start,*grads,inline=True)
    validate_inline(dist,table,scale,cutoff,power,smooth,i.numel(),c,x.device)
    out = tuple(torch.empty_like(q) for q in (x,v,t)) + (torch.zeros_like(dist), torch.zeros_like(u))
    with torch.cuda.device(x.device):
        _endpoint_backward[(n,)](x,v,t,dist,table,None,u,i,jp,jo,*grads,*out[:4],None,None,out[4],
                                  n,i.numel(),c,start,table.shape[0]-1,scale,cutoff,power,smooth,
                                  num_warps=1 if c <= 64 else 4,num_stages=1)
    return out


@_table_vjp.register_fake
def _fake_table_grad(x,v,t,dist,u,table,i,j,ip,io,jp,jo,start,scale,cutoff,power,smooth,a,b,d):
    return tuple(torch.empty_like(q) for q in (x,v,t,dist,u))


def _setup_table(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:12])
    ctx.options = inputs[12:]


def _grad_table(ctx, a, b, d):
    if ctx.options[0] and not ctx.needs_input_grad[0]:
        x, _, _, dist, u, table, i, j = ctx.saved_tensors[:8]
        dd, du = _embedding_vjp(x,dist,u,table,i,j,*ctx.options[1:],a,b,d)
        return (None, None, None, dd, du) + (None,) * 12
    return (*_table_vjp(*ctx.saved_tensors, *ctx.options, a, b, d), *((None,) * 12))


_table.register_autograd(_grad_table, setup_context=_setup_table)


def table_endpoint(x, dist, u, topology, start, radial):
    if start:
        x = (x[0],x[0].new_empty(0),x[0].new_empty(0))
    return _table(*x, dist, u, radial.table, *topology, start,
                  radial.scale, radial.cutoff, radial.power, radial.start)
