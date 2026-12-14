"""Build both CSR views of a changing, fixed-capacity directed edge list.

Each row stores original edge numbers. Its internal order is unspecified on
CUDA because the histogram atomics also assign the within-row positions.
Edges are never deduplicated, including self edges used for cutoff padding.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only PyTorch installations
    triton = None


_LIMIT = 2**31 - 1
_BAD_EDGE = "edge endpoint outside [0, n_atoms)"
_Topology = tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                  torch.Tensor, torch.Tensor, torch.Tensor]


if triton is not None:
    @triton.jit
    def _count_ranks(src_i, src_j, i, j, count_i, count_j, rank_i, rank_j,
                     invalid, n_atoms, n_edges, dist, cutoff, BLOCK: tl.constexpr):
        e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = e < n_edges
        a = tl.load(src_i + e, mask=active, other=0)
        b = tl.load(src_j + e, mask=active, other=0)
        # Check before narrowing int64. Keep every memory access safe even
        # when the asynchronous assertion has not yet surfaced on the host.
        ok = (a >= 0) & (a < n_atoms) & (b >= 0) & (b < n_atoms)
        if tl.max((active & ~ok).to(tl.int32), axis=0) != 0:
            tl.atomic_xchg(invalid, 1, sem="relaxed")
        a = tl.where(ok, a, 0).to(tl.int32)
        b = tl.where(ok, b, 0).to(tl.int32)
        keep = active
        if dist is not None:
            # Do not infer padding from i == j. Periodic self images may be active.
            keep = active & (tl.load(dist + e, mask=active, other=0.) < cutoff)
        ra = tl.atomic_add(count_i + a + 1, 1, mask=keep, sem="relaxed")
        rb = tl.atomic_add(count_j + b + 1, 1, mask=keep, sem="relaxed")
        rb = tl.where(keep, rb, 0)
        tl.store(i + e, a, mask=active)
        tl.store(j + e, b, mask=active)
        tl.store(rank_i + e, tl.where(keep, ra, -1), mask=active)
        tl.store(rank_j + e, rb, mask=active)

    @triton.jit
    def _write_orders(i, j, ip, jp, rank_i, rank_j, io, jo, n_edges,
                      BLOCK: tl.constexpr):
        e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = e < n_edges
        a = tl.load(i + e, mask=active, other=0)
        b = tl.load(j + e, mask=active, other=0)
        ia = tl.load(ip + a, mask=active, other=0)
        ib = tl.load(jp + b, mask=active, other=0)
        ra = tl.load(rank_i + e, mask=active, other=0)
        rb = tl.load(rank_j + e, mask=active, other=0)
        active = active & (ra >= 0)
        tl.store(io + ia + ra, e, mask=active)
        tl.store(jo + ib + rb, e, mask=active)


def _reference(idx_i, idx_j, n_atoms):
    def group(idx):
        if not bool(((idx >= 0) & (idx < n_atoms)).all()):
            raise IndexError(_BAD_EDGE)
        # Explicit copy keeps custom-op outputs independent of the inputs.
        index = idx.to(torch.int32, copy=True).contiguous()
        counts = torch.bincount(index, minlength=n_atoms)
        ptr = torch.empty(n_atoms + 1, device=idx.device, dtype=torch.int32)
        ptr[0] = 0
        torch.cumsum(counts, 0, dtype=torch.int32, out=ptr[1:])
        return index, ptr, torch.argsort(index, stable=True).int()

    i, ip, io = group(idx_i)
    j, jp, jo = group(idx_j)
    return i, j, ip, io, jp, jo


def _cuda_topology(idx_i, idx_j, n_atoms, dist=None, cutoff=0.):
    device = idx_i.device
    n_edges = idx_i.numel()
    block = 256
    grid = (triton.cdiv(n_edges, block),)
    i = torch.empty(n_edges, device=device, dtype=torch.int32)
    j, io, jo = torch.empty_like(i), torch.empty_like(i), torch.empty_like(i)
    # Temporary storage has fixed sizes and gets reset on every graph replay.
    bins = torch.zeros(2 * (n_atoms + 1) + 1, device=device, dtype=torch.int32)
    ci, cj, invalid = bins.split((n_atoms + 1, n_atoms + 1, 1))
    ri, rj = torch.empty((2, n_edges), device=device, dtype=torch.int32).unbind()
    _count_ranks[grid](idx_i.contiguous(), idx_j.contiguous(), i, j, ci, cj,
                       ri, rj, invalid, n_atoms, n_edges, dist, cutoff, BLOCK=block)
    torch._assert_async(invalid[0] == 0, _BAD_EDGE)
    ip = torch.cumsum(ci, dim=0, dtype=torch.int32)
    jp = torch.cumsum(cj, dim=0, dtype=torch.int32)
    _write_orders[grid](i, j, ip, jp, ri, rj, io, jo, n_edges, BLOCK=block)
    return i, j, ip, io, jp, jo


# Keep the histogram mutation and the device assertion inside one operation.
# Dynamo only needs the six output shapes. No host edge counts or cached
# endpoint values participate in tracing or graph replay.
@torch.library.custom_op("hotpp::build_topology", mutates_args=())
def _build_topology(idx_i: torch.Tensor, idx_j: torch.Tensor,
                    n_atoms: int) -> _Topology:
    if not idx_i.is_cuda:
        return _reference(idx_i, idx_j, n_atoms)
    if idx_i.numel() == 0:
        ptr = torch.zeros(n_atoms + 1, device=idx_i.device, dtype=torch.int32)
        empty = torch.empty(0, device=idx_i.device, dtype=torch.int32)
        return empty, empty.clone(), ptr, empty.clone(), ptr.clone(), empty.clone()
    if triton is None:
        raise RuntimeError("CUDA topology construction requires Triton")
    with torch.cuda.device(idx_i.device):
        return _cuda_topology(idx_i, idx_j, n_atoms)


@_build_topology.register_fake
def _fake_topology(idx_i, idx_j, n_atoms):
    def empty(size):
        return idx_i.new_empty((size,), dtype=torch.int32)

    e = idx_i.numel()
    return empty(e), empty(e), empty(n_atoms + 1), empty(e), empty(n_atoms + 1), empty(e)


def build_topology(idx_i: torch.Tensor, idx_j: torch.Tensor, n_atoms: int) -> _Topology:
    """Return contiguous int32 (i, j, ip, io, jp, jo) on the input device.

    For atom a, io[ip[a]:ip[a+1]] indexes all edges with i == a. The j
    view is analogous. Build once per forward and reuse across layers.
    Reuse across forwards is safe only for an immutable pair of edge arrays.
    Invalid CUDA endpoints trigger a device assertion, reported asynchronously.
    """
    if idx_i.ndim != 1 or idx_i.shape != idx_j.shape:
        raise ValueError("edge endpoints must have matching shape [E]")
    if idx_i.device != idx_j.device:
        raise ValueError("edge endpoints must share one device")
    if idx_i.dtype not in (torch.int32, torch.int64) or idx_j.dtype not in (torch.int32, torch.int64):
        raise TypeError("edge endpoints must be int32 or int64")
    if not isinstance(n_atoms, int) or isinstance(n_atoms, bool):
        raise TypeError("n_atoms must be an integer")
    if not 0 <= n_atoms <= _LIMIT or idx_i.numel() > _LIMIT:
        raise ValueError("atom and edge counts must fit nonnegative int32")
    if not n_atoms and idx_i.numel():
        raise ValueError("nonempty edges require at least one atom")
    return _build_topology(idx_i, idx_j, n_atoms)


@torch.library.custom_op("hotpp::inline_topology", mutates_args=())
def _inline_topology(i: torch.Tensor, j: torch.Tensor, n: int,
                     dist: torch.Tensor, cutoff: float) -> _Topology:
    """CSR rows contain only active edges. Original edge numbers remain stable."""
    if (not i.is_cuda or not 0 < n <= _LIMIT or not 0 < i.numel() <= _LIMIT
            or i.shape != j.shape or dist.shape != i.shape or i.ndim != 1
            or i.dtype not in (torch.int32, torch.int64)
            or j.dtype not in (torch.int32, torch.int64)
            or dist.dtype != torch.float32 or j.device != i.device or dist.device != i.device
            or cutoff <= 0. or triton is None):
        raise ValueError("Invalid inline topology inputs")
    with torch.cuda.device(i.device):
        return _cuda_topology(i, j, n, dist.contiguous(), cutoff)


@_inline_topology.register_fake
def _fake_inline(i, j, n, dist, cutoff):
    return _fake_topology(i, j, n)
