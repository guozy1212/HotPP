"""Second backward of the un-tabulated rank 0/1/2 message on a fixed graph.

Let M(x,f,u) be the message, g its output cotangent and h=(hx,hf,hu)
the cotangent of its first VJP. By symmetry of the polynomial Hessian,

    grad_g <h, J_M^T g> = D_h M
    grad_(x,f,u) <h, J_M^T g> = D_h (J_M^T g)  (holding g fixed).

Both derivatives use the product rule directly, with no finite differences,
normalization of h, or materialized edge tensor products. Differentiating
the radial network and the normalized direction belongs to PyTorch. These
kernels operate on the actual current f and u, independently of their source.
"""
from contextlib import nullcontext
from typing import List

import torch
from torch import Tensor
import triton
import triton.language as tl


@triton.jit
def _load(ptr, stride: tl.constexpr, size: tl.constexpr):
    values = ()
    for k in tl.static_range(size):
        values += (tl.load(ptr + k*stride),)
    return values


@triton.jit
def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@triton.jit
def _mv(a, v):
    result = ()
    for k in tl.static_range(3):
        result += (a[k*3]*v[0] + a[k*3+1]*v[1] + a[k*3+2]*v[2],)
    return result


@triton.jit
def _column_dot(a, v, k: tl.constexpr):
    return a[k]*v[0] + a[k+3]*v[1] + a[k+6]*v[2]


@triton.jit
def _zero(z, count: tl.constexpr):
    result = ()
    for k in tl.static_range(count):
        result += (z,)
    return result


@triton.jit
def _edge(order, other, pos, n, edges):
    e = tl.minimum(tl.maximum(tl.load(order + pos), 0), edges - 1)
    j = tl.minimum(tl.maximum(tl.load(other + e), 0), n - 1)
    return e, j


@triton.jit
def _project(v, t, u, dv, dt, du):
    p = _dot(v, u)
    dp = _dot(dv, u) + _dot(v, du)
    q = _mv(t, u)
    a = _mv(dt, u)
    b = _mv(t, du)
    dq = (a[0]+b[0], a[1]+b[1], a[2]+b[2])
    return p, dp, q, dq


@triton.jit
def _jvp(X, V, T, F0, F1, F2, U, J, IP, IO, XS, VS, TS, K0, K1, K2, US,
         A, B, D, N, E, C: tl.constexpr, W: tl.constexpr, KIND: tl.constexpr):
    # KIND 1 is the first layer, 2 the final scalar layer, 0 the full body.
    i = tl.program_id(0) // (C // W)
    c = tl.program_id(0) % (C // W) * W + tl.arange(0, W)
    zero = tl.full((W,), 0., tl.float32)
    scalar = _zero(zero, 3)
    NV: tl.constexpr = 3 if KIND == 1 else 12
    NT: tl.constexpr = 9 if KIND == 1 else 36
    vector = _zero(zero, NV)
    matrix = _zero(zero, NT)
    pos = tl.maximum(tl.load(IP + i), 0)
    stop = tl.minimum(tl.load(IP + i + 1), E)
    while pos < stop:
        e, j = _edge(IO, J, pos, N, E)
        pos += 1
        s = tl.load(X + j*C + c)
        ds = tl.load(XS + j*C + c)
        f0 = tl.load(F0 + e*C + c)
        f1 = tl.load(F1 + e*C + c)
        f2 = tl.load(F2 + e*C + c)
        k0 = tl.load(K0 + e*C + c)
        k1 = tl.load(K1 + e*C + c)
        k2 = tl.load(K2 + e*C + c)
        u = _load(U + 3*e, 1, 3)
        r = _load(US + 3*e, 1, 3)
        a = scalar[0] + ds*f0 + s*k0
        if KIND != 1:
            v = _load(V + j*3*C + c, C, 3)
            t = _load(T + j*9*C + c, C, 9)
            dv = _load(VS + j*3*C + c, C, 3)
            dt = _load(TS + j*9*C + c, C, 9)
            p, dp, q, dq = _project(v, t, u, dv, dt, r)
            scalar = (a, scalar[1]+dp*f1+p*k1,
                      scalar[2]+(_dot(dq,u)+_dot(q,r))*f2+_dot(q,u)*k2)
        else:
            scalar = (a, zero, zero)
        if KIND != 2:
            vb = ()
            mb = ()
            for b in tl.static_range(3):
                l = (ds*f1+s*k1)*u[b] + s*f1*r[b]
                if KIND == 1:
                    vb += (vector[b]+l,)
                else:
                    vb += (vector[4*b]+l, vector[4*b+1]+dv[b]*f0+v[b]*k0,
                           vector[4*b+2]+(dp*f2+p*k2)*u[b]+p*f2*r[b],
                           vector[4*b+3]+dq[b]*f1+q[b]*k1)
                for d in tl.static_range(3):
                    z = (ds*f2+s*k2)*u[b]*u[d] + s*f2*(r[b]*u[d]+u[b]*r[d])
                    if KIND == 1:
                        mb += (matrix[3*b+d]+z,)
                    else:
                        mb += (matrix[12*b+4*d]+z,
                               matrix[12*b+4*d+1]+(dv[b]*f1+v[b]*k1)*u[d]+v[b]*f1*r[d],
                               matrix[12*b+4*d+2]+dt[3*b+d]*f0+t[3*b+d]*k0,
                               matrix[12*b+4*d+3]+(dq[b]*f2+q[b]*k2)*u[d]+q[b]*f2*r[d])
            vector = vb
            matrix = mb
    if KIND == 1:
        tl.store(A+i*C+c, scalar[0])
    else:
        for k in tl.static_range(3):
            tl.store(A+(i*3+k)*C+c, scalar[k])
    if KIND != 2:
        for k in tl.static_range(NV):
            tl.store(B+(i*NV+k)*C+c, vector[k])
        for k in tl.static_range(NT):
            tl.store(D+(i*NT+k)*C+c, matrix[k])


@triton.jit
def _add_diag(m, value):
    return (m[0]+value, m[1], m[2], m[3], m[4]+value, m[5], m[6], m[7], m[8]+value)


@triton.jit
def _sym_mv(m, v):
    p = _mv(m, v)
    return (p[0]+_column_dot(m,v,0), p[1]+_column_dot(m,v,1), p[2]+_column_dot(m,v,2))


@triton.jit
def _hvp(X, V, T, F0, F1, F2, U, I, JP, JO, XS, VS, TS, K0, K1, K2, US,
         A, B, D, DX, DV, DT, DF0, DF1, DF2, DU, N, E, C: tl.constexpr, KIND: tl.constexpr):
    # The scalar pairing <g,M> per edge/channel, p=v.u and q=T u, is
    # f0(a s + m.v + Z:T) + f1(s l.u + v.Wu + o.q)
    # + f2(s u.Ru + p n.u + q.Hu). W and H absorb paths 110 and 220.
    # Traverse by j for exclusive ownership of both node and edge gradients.
    j = tl.program_id(0)
    c = tl.arange(0,C)
    zero = tl.full((C,), 0., tl.float32)
    s = tl.load(X + j*C + c)
    ds = tl.load(XS + j*C + c)
    if KIND == 1:
        v = _zero(zero,3)
        dv = _zero(zero,3)
        t = _zero(zero,9)
        dt = _zero(zero,9)
    else:
        v = _load(V + 3*j*C + c,C,3)
        dv = _load(VS + 3*j*C + c,C,3)
        t = _load(T + 9*j*C + c,C,9)
        dt = _load(TS + 9*j*C + c,C,9)
    xs = zero
    xv = _zero(zero,3)
    xt = _zero(zero,9)
    pos = tl.maximum(tl.load(JP + j), 0)
    stop = tl.minimum(tl.load(JP + j + 1), E)
    while pos < stop:
        e,i = _edge(JO,I,pos,N,E)
        pos += 1
        u = _load(U+e*3,1,3)
        r = _load(US+e*3,1,3)
        f1 = tl.load(F1 + e*C + c)
        f2 = tl.load(F2 + e*C + c)
        k0 = tl.load(K0 + e*C + c)
        k1 = tl.load(K1 + e*C + c)
        k2 = tl.load(K2 + e*C + c)
        m = _zero(zero,3)
        n = _zero(zero,3)
        o = _zero(zero,3)
        w = _zero(zero,9)
        z = _zero(zero,9)
        h = _zero(zero,9)
        if KIND == 1:
            a = tl.load(A+i*C+c)
            l = _load(B+i*3*C+c,C,3)
            mat = _load(D+i*9*C+c,C,9)
        else:
            a,trace_w,trace_h = _load(A+i*3*C+c,C,3)
            if KIND == 0:
                l = _load(B+i*12*C+c,4*C,3)
                m = _load(B+i*12*C+C+c,4*C,3)
                n = _load(B+i*12*C+2*C+c,4*C,3)
                o = _load(B+i*12*C+3*C+c,4*C,3)
                mat = _load(D+i*36*C+c,4*C,9)
                w = _load(D+i*36*C+C+c,4*C,9)
                z = _load(D+i*36*C+2*C+c,4*C,9)
                h = _load(D+i*36*C+3*C+c,4*C,9)
            else:
                l = _zero(zero,3)
                mat = _zero(zero,9)
            w = _add_diag(w,trace_w)
            h = _add_diag(h,trace_h)
        p, dp, q, dq = _project(v,t,u,dv,dt,r)
        lu = _dot(l,u)
        lr = _dot(l,r)
        ru = _sym_mv(mat,u)
        rr = _sym_mv(mat,r)
        uru = .5*_dot(ru,u)
        duru = _dot(ru,r)
        nu = _dot(n,u)
        nr = _dot(n,r)
        wu = _mv(w,u)
        wr = _mv(w,r)
        hu = _mv(h,u)
        hr = _mv(h,r)
        xs += a*k0 + lu*k1 + lr*f1 + uru*k2 + duru*f2
        df0 = a*ds + _dot(m,dv)
        for k in tl.static_range(9):
            df0 += z[k]*dt[k]
        df1 = ds*lu + s*lr + _dot(dv,wu) + _dot(v,wr) + _dot(o,dq)
        df2 = ds*uru + s*duru + dp*nu + p*nr + _dot(dq,hu) + _dot(q,hr)
        tl.store(DF0+e*C+c,df0)
        tl.store(DF1+e*C+c,df1)
        tl.store(DF2+e*C+c,df2)
        bp = f2*nu
        dbp = k2*nu + f2*nr
        bq = ()
        dbq = ()
        nv = ()
        nt = ()
        for k in tl.static_range(3):
            bq += (o[k]*f1 + hu[k]*f2,)
            dbq += (o[k]*k1 + hu[k]*k2 + hr[k]*f2,)
            nv += (xv[k] + m[k]*k0 + wu[k]*k1 + wr[k]*f1 + dbp*u[k] + bp*r[k],)
            for b in tl.static_range(3):
                nt += (xt[k*3+b] + z[k*3+b]*k0 + dbq[k]*u[b] + bq[k]*r[b],)
        xv = nv
        xt = nt
        # Both appearances of u matter; T need not be symmetric.
        for k in tl.static_range(3):
            du = (k1*(s*l[k]+_column_dot(w,v,k)) + f1*(ds*l[k]+_column_dot(w,dv,k))
                  + k2*(s*ru[k]+p*n[k]+_column_dot(h,q,k))
                  + f2*(ds*ru[k]+s*rr[k]+dp*n[k]+_column_dot(h,dq,k))
                  + dbp*v[k]+bp*dv[k]+_column_dot(t,dbq,k)+_column_dot(dt,bq,k))
            tl.store(DU+e*3+k, tl.sum(du,0))
    tl.store(DX+j*C+c,xs)
    if KIND != 1:
        for k in tl.static_range(3):
            tl.store(DV+(j*3+k)*C+c,xv[k])
        for k in tl.static_range(9):
            tl.store(DT+(j*9+k)*C+c,xt[k])


@torch.library.custom_op("hotpp::training_second_vjp", mutates_args=())
def _second(args: List[Tensor], kind: int) -> List[Tensor]:
    # Validate raw pointer layouts even when the dispatcher is called directly.
    if kind not in (0, 1, 2) or len(args) != 23:
        raise ValueError("Invalid training message derivative signature")
    x = args[0]
    i, j, ip, io, jp, jo = args[7:13]
    if x.is_cuda:
        if kind == 0:
            from .fused_message import _check_layout
            _check_layout(*args[:16])
        else:
            from .fused_endpoints import _validate
            _validate(*args[:13], kind == 1, *args[13:16])
    elif not triton.knobs.runtime.interpret:
        raise ValueError("Training message derivatives require CUDA")
    for primal, tangent in zip(args[:7], args[16:]):
        if (tangent.shape != primal.shape or tangent.device != x.device
                or tangent.dtype != torch.float32 or not tangent.is_contiguous()):
            raise ValueError("Expected matching contiguous FP32 message tangents")
    n, c = x.shape
    e = i.numel()
    outputs = [torch.empty_like(value) for value in args[:7] + args[13:16]]
    if not e:
        return [value.zero_() for value in outputs]
    with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
        width = min(c, 32)
        _jvp[(n * (c // width),)](
            *args[:7], j, ip, io, *args[16:], *outputs[7:], n, e, c, width, kind,
            num_warps=1, num_stages=1,
        )
        _hvp[(n,)](
            *args[:7], i, jp, jo, *args[16:], *args[13:16], *outputs[:7], n, e, c, kind,
            num_warps=max(1, c // 32), num_stages=1,
        )
    return outputs


@_second.register_fake
def _fake_second(args, kind):
    return [torch.empty_like(value) for value in args[:7] + args[13:16]]


def second_vjp(start, x, f, u, topo, g, hx, hf, hu):
    """Use the validated forward layout, including empty endpoint tensors."""
    kind = 0 if start is None else 1 if start else 2
    grads = [a.contiguous() for a in (*g, *hx, *hf, hu)]
    outputs = _second([*x, *f, u, *topo, *grads], kind)
    return tuple(outputs[:3]), tuple(outputs[3:6]), outputs[6], tuple(outputs[7:])
