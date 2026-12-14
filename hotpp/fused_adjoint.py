"""Alternative table-message VJP for moving graphs, with one owner per center.

The reverse CSR traversal in fused_message owns the feature gradients and
gathers 51 cotangent components per edge and channel. Here each program
loads those 51 values once per center i, then follows the current i-CSR.
It gathers 13 source features per edge and channel and scatters their
adjoints to j. Edge distance and direction gradients have unique owners.
No geometry, ordering or message buffers are saved between invocations.
"""

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    from .fused_radial_inline import inline_factors

    @triton.jit
    def _vec(p, STRIDE: tl.constexpr):
        return tl.load(p), tl.load(p + STRIDE), tl.load(p + 2*STRIDE)

    @triton.jit
    def _mat(p, STRIDE: tl.constexpr):
        a, b, c = _vec(p, STRIDE)
        d, e, f = _vec(p + 3*STRIDE, STRIDE)
        g, h, k = _vec(p + 6*STRIDE, STRIDE)
        return a, b, c, d, e, f, g, h, k

    @triton.jit
    def _sum4(a, b, c, d, e, f, g, h):
        return a+e, b+f, c+g, d+h

    @triton.jit
    def _scatter3(p, a, b, c, C: tl.constexpr):
        # No consumer reads the destination until this kernel completes.
        tl.atomic_add(p, a, sem="relaxed")
        tl.atomic_add(p + C, b, sem="relaxed")
        tl.atomic_add(p + 2*C, c, sem="relaxed")

    @triton.jit
    def _adjoint(X0, X1, X2, D, U, TABLE, J, IP, IO, G0, G1, G2,
                 DX0, DX1, DX2, DD, DU, N, E, C: tl.constexpr,
                 ORIGIN: tl.constexpr, SCALE: tl.constexpr, CUT: tl.constexpr,
                 POWER: tl.constexpr, START: tl.constexpr, PARTS: tl.constexpr):
        i = tl.program_id(0) // PARTS
        part = tl.program_id(0) % PARTS
        c = tl.arange(0, C)
        begin = tl.maximum(tl.load(IP + i), 0)
        end = tl.minimum(tl.load(IP + i + 1), E)
        if begin >= end:
            return

        # Contract the adjoint once per center. With p=v.u and q=T u, the
        # scalar pairing with all eleven paths is
        #   f0 (a s + m.v + Z:T)
        # + f1 (s l.u + v.Wu + o.q)
        # + f2 (s u.Ru + p n.u + q.Hu).
        # W absorbs 110, H absorbs 220, and only 022 permits symmetrizing.
        a, b, k = _vec(G0 + i*3*C + c, C)
        g1 = G1 + i*12*C + c
        l0, l1, l2 = _vec(g1, 4*C)
        m0, m1, m2 = _vec(g1 + C, 4*C)
        n0, n1, n2 = _vec(g1 + 2*C, 4*C)
        o0, o1, o2 = _vec(g1 + 3*C, 4*C)
        g2 = G2 + i*36*C + c
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mat(g2, 4*C)
        w00, w01, w02, w10, w11, w12, w20, w21, w22 = _mat(g2 + C, 4*C)
        z00, z01, z02, z10, z11, z12, z20, z21, z22 = _mat(g2 + 2*C, 4*C)
        h00, h01, h02, h10, h11, h12, h20, h21, h22 = _mat(g2 + 3*C, 4*C)
        w00, w11, w22 = w00+b, w11+b, w22+b
        h00, h11, h22 = h00+k, h11+k, h22+k
        r00, r11, r22 = 2*r00, 2*r11, 2*r22
        r01, r02, r12 = r01+r10, r02+r20, r12+r21

        pos = begin + part
        while pos < end:
            e = tl.minimum(tl.maximum(tl.load(IO + pos), 0), E-1)
            pos += PARTS
            j = tl.minimum(tl.maximum(tl.load(J + e), 0), N-1)
            distance = tl.load(D + e)
            if (distance >= 0.) & (distance < CUT):
                x, y, z = _vec(U + e*3, 1)
                s = tl.load(X0 + j*C + c)
                v0, v1, v2 = _vec(X1 + j*3*C + c, C)
                t00, t01, t02, t10, t11, t12, t20, t21, t22 = _mat(X2 + j*9*C + c, C)
                f0, f1, f2, df0, df1, df2 = inline_factors(
                    D, TABLE, e, c, C, ORIGIN, SCALE, CUT, POWER, START, True)

                rv0 = r00*x + r01*y + r02*z
                rv1 = r01*x + r11*y + r12*z
                rv2 = r02*x + r12*y + r22*z
                ur = .5*(rv0*x + rv1*y + rv2*z)
                lu = l0*x + l1*y + l2*z
                tl.atomic_add(DX0 + j*C + c, a*f0 + lu*f1 + ur*f2, sem="relaxed")

                nu = n0*x + n1*y + n2*z
                w0 = w00*x + w01*y + w02*z
                w1 = w10*x + w11*y + w12*z
                w2 = w20*x + w21*y + w22*z
                dp = nu*f2
                _scatter3(DX1 + j*3*C + c, m0*f0 + w0*f1 + dp*x,
                          m1*f0 + w1*f1 + dp*y, m2*f0 + w2*f1 + dp*z, C)

                h0 = h00*x + h01*y + h02*z
                h1 = h10*x + h11*y + h12*z
                h2 = h20*x + h21*y + h22*z
                dq0 = o0*f1 + h0*f2
                dq1 = o1*f1 + h1*f2
                dq2 = o2*f1 + h2*f2
                dt = DX2 + j*9*C + c
                _scatter3(dt, z00*f0 + dq0*x, z01*f0 + dq0*y, z02*f0 + dq0*z, C)
                _scatter3(dt + 3*C, z10*f0 + dq1*x, z11*f0 + dq1*y, z12*f0 + dq1*z, C)
                _scatter3(dt + 6*C, z20*f0 + dq2*x, z21*f0 + dq2*y, z22*f0 + dq2*z, C)

                p = v0*x + v1*y + v2*z
                q0 = t00*x + t01*y + t02*z
                q1 = t10*x + t11*y + t12*z
                q2 = t20*x + t21*y + t22*z
                g0 = (s*a + m0*v0 + m1*v1 + m2*v2
                      + z00*t00 + z01*t01 + z02*t02 + z10*t10 + z11*t11
                      + z12*t12 + z20*t20 + z21*t21 + z22*t22)
                g1r = s*lu + v0*w0 + v1*w1 + v2*w2 + o0*q0 + o1*q1 + o2*q2
                g2r = s*ur + p*nu + q0*h0 + q1*h1 + q2*h2
                dr = df0*g0 + df1*g1r + df2*g2r

                # T need not be symmetric. The inner q=T u contributes
                # T^T dq in addition to the explicit R, W and H terms.
                du0 = (f1*(s*l0 + v0*w00 + v1*w10 + v2*w20)
                       + f2*(s*rv0 + p*n0 + q0*h00 + q1*h10 + q2*h20)
                       + dp*v0 + dq0*t00 + dq1*t10 + dq2*t20)
                du1 = (f1*(s*l1 + v0*w01 + v1*w11 + v2*w21)
                       + f2*(s*rv1 + p*n1 + q0*h01 + q1*h11 + q2*h21)
                       + dp*v1 + dq0*t01 + dq1*t11 + dq2*t21)
                du2 = (f1*(s*l2 + v0*w02 + v1*w12 + v2*w22)
                       + f2*(s*rv2 + p*n2 + q0*h02 + q1*h12 + q2*h22)
                       + dp*v2 + dq0*t02 + dq1*t12 + dq2*t22)
                dd, dx, dy, dz = tl.reduce((dr, du0, du1, du2), 0, _sum4)
                tl.store(DD + e, dd)
                tl.store(DU + e*3, dx)
                tl.store(DU + e*3 + 1, dy)
                tl.store(DU + e*3 + 2, dz)
            else:
                # Padded slots can be physical edges on the previous step.
                tl.store(DD + e, 0.)
                tl.store(DU + e*3, 0.)
                tl.store(DU + e*3 + 1, 0.)
                tl.store(DU + e*3 + 2, 0.)


def launch(x0, x1, x2, d, u, table, scale, cutoff, power, start,
           i, j, ip, io, jp, jo, grads, outputs):
    """Fill preallocated (dx0, dx1, dx2, dd, du) on the caller's stream.

    The custom op checks contiguous FP32/int32 layouts and device selection.
    Only i-CSR is needed here. Source accumulation uses relaxed FP32 atomics,
    so roundoff can vary with traversal order. No second derivatives.
    """
    if triton is None:
        raise RuntimeError("Fused table adjoints require Triton")
    n, c = x0.shape
    for t in outputs[:3]:
        t.zero_()
    if not i.numel():
        return
    # Each row partition owns disjoint edges. Feature adjoints remain
    # atomic across the centers and partitions sharing the same source.
    parts = 4 if n < 256 and i.numel() >= 16*n else (2 if n >= 4096 else 1)
    _adjoint[(n*parts,)](x0, x1, x2, d, u, table, j, ip, io, *grads, *outputs,
                   n, i.numel(), c, table.shape[0]-1, scale, cutoff, power, start, parts,
                   num_warps=max(1, c // 32), num_stages=1)
