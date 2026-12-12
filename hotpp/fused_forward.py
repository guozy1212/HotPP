"""Optional tiled forward for the frozen rank-0/1/2 table message.

Split the channel dimension across programs. Each program traverses one
live CSR row in small groups of edges. In the one-warp configuration the
partial sums exchange lanes only within a warp. Both radial interpolation
and the final reductions stay inside the program, with one writer per
output. The original reverse-CSR VJP applies to both traversals.
"""
import triton
import triton.language as tl

from .fused_radial_inline import inline_factors


@triton.jit
def _edge_group(ORDER, J, pos, end, N, E):
    # A partial tile borrows a valid edge number for loads only. Suppress
    # these lanes in the radial factors before any contraction.
    edge = tl.load(ORDER + tl.minimum(pos, end - 1), end > 0, 0)
    edge = tl.minimum(tl.maximum(edge, 0), E - 1)
    other = tl.minimum(tl.maximum(tl.load(J + edge), 0), N - 1)
    return edge, other


@triton.jit
def _tiled(X0, X1, X2, D, U, TABLE, J, IP, IO, Y0, Y1, Y2, N, E,
           C: tl.constexpr, ORIGIN: tl.constexpr, SCALE: tl.constexpr,
           CUT: tl.constexpr, POWER: tl.constexpr, START: tl.constexpr,
           B: tl.constexpr, K: tl.constexpr, PREFETCH: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // (C // B)
    col = (pid % (C // B)) * B + tl.arange(0, B)
    c = col[None, :]
    row = tl.maximum(tl.load(IP + i), 0)
    end = tl.minimum(tl.load(IP + i + 1), E)
    lanes = tl.arange(0, K)
    zero = tl.full((K, B), 0., tl.float32)
    scalar = (zero, zero, zero)
    vector = ()
    matrix = ()
    for k in tl.static_range(12):
        vector += (zero,)
    for k in tl.static_range(36):
        matrix += (zero,)

    if PREFETCH:
        next_edge, next_j = _edge_group(IO, J, row + lanes, end, N, E)
    while row < end:
        valid = (row + lanes < end)[:, None]
        if PREFETCH:
            edge, j = next_edge, next_j
            next_edge, next_j = _edge_group(IO, J, row + K + lanes, end, N, E)
        else:
            edge, j = _edge_group(IO, J, row + lanes, end, N, E)
        row += K
        e = edge[:, None]
        src = j[:, None]
        u = (tl.load(U + 3*e), tl.load(U + 3*e + 1), tl.load(U + 3*e + 2))
        f0, f1, f2, _, _, _ = inline_factors(
            D, TABLE, e, c, C, ORIGIN, SCALE, CUT, POWER, START, False
        )
        f0 = tl.where(valid, f0, 0.)
        f1 = tl.where(valid, f1, 0.)
        f2 = tl.where(valid, f2, 0.)
        s = tl.load(X0 + src*C + c)
        v = ()
        t = ()
        q = ()
        for a in tl.static_range(3):
            v += (tl.load(X1 + (3*src + a)*C + c),)
            for b in tl.static_range(3):
                t += (tl.load(X2 + (9*src + 3*a + b)*C + c),)
            # Full nonsymmetric T. Reuse q = T u for 211, 220 and 222.
            q += (t[3*a]*u[0] + t[3*a + 1]*u[1] + t[3*a + 2]*u[2],)
        p = v[0]*u[0] + v[1]*u[1] + v[2]*u[2]
        h = q[0]*u[0] + q[1]*u[1] + q[2]*u[2]
        scalar = (scalar[0] + s*f0, scalar[1] + p*f1, scalar[2] + h*f2)
        new_vector = ()
        new_matrix = ()
        for a in tl.static_range(3):
            # Packed path order 011, 101, 121, 211.
            new_vector += (vector[4*a] + s*f1*u[a],
                           vector[4*a + 1] + v[a]*f0,
                           vector[4*a + 2] + p*f2*u[a],
                           vector[4*a + 3] + q[a]*f1)
            for b in tl.static_range(3):
                # Packed path order 022, 112, 202, 222.
                new_matrix += (matrix[12*a + 4*b] + s*f2*u[a]*u[b],
                               matrix[12*a + 4*b + 1] + v[a]*f1*u[b],
                               matrix[12*a + 4*b + 2] + t[3*a + b]*f0,
                               matrix[12*a + 4*b + 3] + q[a]*f2*u[b])
        vector = new_vector
        matrix = new_matrix
    for k in tl.static_range(3):
        tl.store(Y0 + (3*i + k)*C + col, tl.sum(scalar[k], axis=0))
    for k in tl.static_range(12):
        tl.store(Y1 + (12*i + k)*C + col, tl.sum(vector[k], axis=0))
    for k in tl.static_range(36):
        tl.store(Y2 + (36*i + k)*C + col, tl.sum(matrix[k], axis=0))


def launch(x0, x1, x2, d, u, table, scale, cutoff, power, start,
           i, j, ip, io, jp, jo, outputs, *, neighbors=2, warps=None, prefetch=True):
    """Fill prevalidated table_message outputs on the caller's active stream."""
    if neighbors not in (1, 2, 4):
        raise ValueError("neighbors must be 1, 2 or 4")
    if warps is None:
        warps = 1
    if warps not in (1, 2, 4):
        raise ValueError("warps must be 1, 2 or 4")
    n, c = x0.shape
    if not i.numel():
        for output in outputs:
            output.zero_()
        return
    width = min(c, (32 * warps) // neighbors)
    _tiled[(n * (c // width),)](
        x0, x1, x2, d, u, table, j, ip, io, *outputs, n, i.numel(), c,
        table.shape[0] - 1, scale, cutoff, power, start, width, neighbors, prefetch,
        num_warps=warps, num_stages=1,
    )
