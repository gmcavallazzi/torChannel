"""Batched tridiagonal solves: Thomas (Triton, GPU) and parallel cyclic reduction.

Solves  a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i  (a_0, c_{n-1} ignored), one
system per column, for the implicit z-diffusion and similar wall-normal problems.

Two algorithms:

* **Thomas** (`thomas_factor` + `thomas_solve`): O(n) work and one forward and one
  backward sweep -- the least memory traffic possible, which is what decides the
  cost of a bandwidth-bound step. Parallel only ACROSS columns, so it needs many
  columns (a 3-D grid has nx*ny of them). Runs as two Triton kernels, one thread
  per column; the factors depend on the matrix only, so callers can keep them
  while dt and the geometry do not change.
* **PCR** (`pcr_solve`): pure PyTorch, ~log2(n) vectorised levels, each a pass
  over every array: ~10x the traffic of Thomas. Kept as the fallback on CPU or
  without Triton, and as the reference in tests.

Neither pivots, so both need the diagonally dominant systems used here (implicit
diffusion with any solid mask, the FFT-Poisson z-operator). Coefficients may be
1-D (n,), shared by all columns, or one row per column; Thomas works for any
per-column coefficients, so nothing here assumes a particular geometry or grid.

A distributed version (z split across GPUs) would replace `thomas_solve` with a
partition method -- local Thomas per block plus a small reduced system -- behind
the same interface; with z kept whole on each GPU it is used as is.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except ImportError:                                          # CPU-only installs
    _HAVE_TRITON = False

# TORCHANNEL_TRIDIAG=pcr forces the old solver everywhere (A/B tests, debugging).
_METHOD = os.environ.get("TORCHANNEL_TRIDIAG", "thomas").lower()
if _METHOD not in ("thomas", "pcr"):
    raise ValueError(f"TORCHANNEL_TRIDIAG={_METHOD!r}: use 'thomas' or 'pcr'")


_triton_failed = False


def use_thomas(t: torch.Tensor) -> bool:
    """Whether the Triton Thomas path applies to a tensor on this device."""
    return _METHOD == "thomas" and _HAVE_TRITON and not _triton_failed and t.is_cuda


def _launch(kernel, grid, *args, **kw):
    """Launch a Triton kernel; if it cannot be built (e.g. Triton's launcher stub
    compiled with nvc: set CC=gcc), say so once and return False so the caller
    falls back, instead of killing a run over a speed-up."""
    global _triton_failed
    try:
        kernel[grid](*args, **kw)
        return True
    except Exception as e:                                  # build / launch failure
        _triton_failed = True
        print(f"WARNING: Triton kernel unavailable ({type(e).__name__}: "
              f"{str(e).splitlines()[-1][:120]}); using the PyTorch paths (PCR for the "
              f"tridiagonal solves). On the GB10 set CC=gcc.", flush=True)
        return False


# -- PCR ------------------------------------------------------------------------

def _shift(x: torch.Tensor, s: int, down: bool, fill: float):
    """Shift along the last axis by s. down=True: y[i]=x[i-s] (low end filled);
    down=False: y[i]=x[i+s] (high end filled). Out-of-range entries set to fill."""
    n = x.shape[-1]
    y = torch.full_like(x, fill)
    if s < n:
        if down:
            y[..., s:] = x[..., :n - s]
        else:
            y[..., :n - s] = x[..., s:]
    return y


def pcr_solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
              d: torch.Tensor) -> torch.Tensor:
    """Solve batched tridiagonal systems. Returns x with the same shape as d.

    a, b, c are (n,) or (batch, n); d is (batch, n). Real or complex."""
    n = d.shape[-1]
    # Work copies; broadcast 1-D diagonals to d's batch lazily via ops.
    a = a.clone(); b = b.clone(); c = c.clone(); d = d.clone()

    s = 1
    while s < n:
        # neighbour rows i-s and i+s; b padded with 1 (avoid /0 at boundaries),
        # a/c/d padded with 0 so absent neighbours contribute nothing.
        a_dn = _shift(a, s, True, 0.0); b_dn = _shift(b, s, True, 1.0)
        c_dn = _shift(c, s, True, 0.0)
        a_up = _shift(a, s, False, 0.0); b_up = _shift(b, s, False, 1.0)
        c_up = _shift(c, s, False, 0.0)
        d_dn = _shift(d, s, True, 0.0); d_up = _shift(d, s, False, 0.0)

        alpha = -a / b_dn
        gamma = -c / b_up
        b = b + alpha * c_dn + gamma * a_up
        d = d + alpha * d_dn + gamma * d_up
        a = alpha * a_dn
        c = gamma * c_up
        s *= 2

    return d / b


# -- Thomas ---------------------------------------------------------------------
#
# Factors, row by row:  ip_k = 1 / (b_k - a_k u_{k-1}),  u_k = c_k ip_k
# Solve:   forward  y_k = (d_k - a_k y_{k-1}) ip_k
#          backward x_k = y_k - u_k x_{k+1}
# y is written into the output and overwritten by x on the way back, so the
# output may be the RHS itself (in place) or any strided view, e.g. the interior
# of a field with ghost layers: no reshape copies on either side.

_BLOCK = 128          # columns per Triton program


if _HAVE_TRITON:
    @triton.jit
    def _factor_kernel(a_ptr, b_ptr, c_ptr, u_ptr, ip_ptr, R, N,
                       BLOCK: tl.constexpr):
        r = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = r < R
        base = r * N
        ip = 1.0 / tl.load(b_ptr + base, mask=m, other=1.0)
        u = tl.load(c_ptr + base, mask=m, other=0.0) * ip
        tl.store(ip_ptr + base, ip, mask=m)
        tl.store(u_ptr + base, u, mask=m)
        for k in range(1, N):
            ak = tl.load(a_ptr + base + k, mask=m, other=0.0)
            bk = tl.load(b_ptr + base + k, mask=m, other=1.0)
            ck = tl.load(c_ptr + base + k, mask=m, other=0.0)
            ip = 1.0 / (bk - ak * u)
            u = ck * ip
            tl.store(ip_ptr + base + k, ip, mask=m)
            tl.store(u_ptr + base + k, u, mask=m)

    @triton.jit
    def _solve_kernel(d_ptr, x_ptr, a_ptr, u_ptr, ip_ptr, R, NY, N,
                      ds0, ds1, ds2, xs0, xs1, xs2, cs,
                      BLOCK: tl.constexpr):
        # column r = (i, j); cs is the row stride of the factors (0 = shared)
        r = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = r < R
        i = r // NY
        j = r - i * NY
        dp = d_ptr + i * ds0 + j * ds1
        xp = x_ptr + i * xs0 + j * xs1
        cb = r * cs
        y = tl.load(dp, mask=m, other=0.0) * tl.load(ip_ptr + cb, mask=m, other=1.0)
        tl.store(xp, y, mask=m)
        for k in range(1, N):
            dk = tl.load(dp + k * ds2, mask=m, other=0.0)
            ak = tl.load(a_ptr + cb + k, mask=m, other=0.0)
            ipk = tl.load(ip_ptr + cb + k, mask=m, other=1.0)
            y = (dk - ak * y) * ipk
            tl.store(xp + k * xs2, y, mask=m)
        x = y
        for t in range(1, N):
            k = N - 1 - t
            yk = tl.load(xp + k * xs2, mask=m, other=0.0)
            uk = tl.load(u_ptr + cb + k, mask=m, other=0.0)
            x = yk - uk * x
            tl.store(xp + k * xs2, x, mask=m)


def thomas_factor(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    """Factors of the matrices (a, b, c), each (n,) or (rows, n). Returns an opaque
    tuple for `thomas_solve`; it stays valid while the matrices do not change."""
    shape = b.shape
    n = shape[-1]
    a, b, c = (t.reshape(-1, n).contiguous() for t in (a, b, c))
    rows = b.shape[0]
    u, ip = torch.empty_like(b), torch.empty_like(b)
    if not (use_thomas(b) and _launch(_factor_kernel, (triton.cdiv(rows, _BLOCK),),
                                      a, b, c, u, ip, rows, n, BLOCK=_BLOCK)):
        # reference, any device
        ip[:, 0] = 1.0 / b[:, 0]
        u[:, 0] = c[:, 0] * ip[:, 0]
        for k in range(1, n):
            ip[:, k] = 1.0 / (b[:, k] - a[:, k] * u[:, k - 1])
            u[:, k] = c[:, k] * ip[:, k]
    return (a, u, ip, len(shape) == 1)


def thomas_solve(factors, d: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    """Solve with factors from `thomas_factor`. d is (rows, n) or (nx, ny, n), any
    strides; out (default: new tensor) has d's shape and may be d itself. With
    per-column factors, the columns of d are taken in row-major (i, j) order."""
    a, u, ip, shared = factors
    if out is None:
        out = torch.empty_like(d)
    n = d.shape[-1]
    d3 = d if d.dim() == 3 else d.unsqueeze(0)
    o3 = out if out.dim() == 3 else out.unsqueeze(0)
    nx, ny = d3.shape[0], d3.shape[1]
    rows = nx * ny
    if not shared and a.shape[0] != rows:
        raise ValueError(f"factors have {a.shape[0]} columns, the right-hand side {rows}")
    if use_thomas(d) and _launch(_solve_kernel, (triton.cdiv(rows, _BLOCK),),
                                 d3, o3, a, u, ip, rows, ny, n,
                                 *d3.stride(), *o3.stride(), 0 if shared else n,
                                 BLOCK=_BLOCK):
        return out
    # reference, any device: same recurrences, vectorised over the columns
    dd = d3.reshape(rows, n)
    y = torch.empty_like(dd)
    y[:, 0] = dd[:, 0] * ip[..., 0]
    for k in range(1, n):
        y[:, k] = (dd[:, k] - a[..., k] * y[:, k - 1]) * ip[..., k]
    for k in range(n - 2, -1, -1):
        y[:, k] = y[:, k] - u[..., k] * y[:, k + 1]
    o3.copy_(y.reshape(o3.shape))
    return out


def tridiagonal_solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
                      d: torch.Tensor) -> torch.Tensor:
    """One-shot solve, (batch, n) right-hand side: Thomas on a GPU with Triton,
    PCR otherwise. For repeated solves with the same matrix, keep the factors."""
    if use_thomas(d):
        return thomas_solve(thomas_factor(a, b, c), d)
    return pcr_solve(a, b, c, d)


# -- In-place sweep along a contiguous axis ---------------------------------------
#
# The Thomas kernels above give one thread per column and walk along z one level
# per load. With z the contiguous axis (the field layout), neighbouring threads read
# addresses a whole column apart and each 8-byte load uses a quarter of the 32-byte
# sector it fetches. `sweep_` keeps one thread per column and the plain Thomas
# recurrences (least arithmetic: fp64 runs at 1/64 rate on the GB10) but loads four
# contiguous levels per thread at a time, a whole sector, unpacked in registers.
#
# With a stencil (cm, c0, cp) the right-hand side is formed in the kernel from the
# column itself, d_k = cm_k x_{k-1} + c0_k x_k + cp_k x_{k+1}: the explicit half of
# Crank-Nicolson. The column then carries one boundary row at each end (ghost or
# wall), read but not written, and the solve is in place: the field is read twice
# and written twice, against ~10 passes for the same thing in PyTorch.

_SWEEP_BC = 128       # columns per program, one per thread


if _HAVE_TRITON:
    @triton.jit
    def _split4(t, BC: tl.constexpr):
        # (BC, 4) -> four (BC,): levels 0..3, each column's levels in one thread
        e, o = tl.split(tl.reshape(t, (BC, 2, 2)))
        x0, x2 = tl.split(e)
        x1, x3 = tl.split(o)
        return x0, x1, x2, x3

    @triton.jit
    def _join4(x0, x1, x2, x3, BC: tl.constexpr):
        return tl.reshape(tl.join(tl.join(x0, x2), tl.join(x1, x3)), (BC, 4))

    @triton.jit
    def _sweep_kernel(x_ptr, NCOL, N1, NQ, s0, s1, sq, sz,
                      lo_ptr, ip_ptr, up_ptr, f0, f1,
                      cm_ptr, c0_ptr, cp_ptr, add_ptr, N,
                      STENCIL: tl.constexpr, ADD: tl.constexpr, BC: tl.constexpr):
        # columns (i, j, q): q = real/imaginary part of a complex column
        col = tl.program_id(0).to(tl.int64) * BC + tl.arange(0, BC)
        cmask = col < NCOL
        q = col % NQ
        ij = col // NQ
        i = ij // N1
        j = ij - i * N1
        xb = x_ptr + i * s0 + j * s1 + q * sq            # row 0 of each column
        ab = add_ptr + i * s0 + j * s1 + q * sq          # same strides as x (checked)
        fb = i * f0 + j * f1                             # its factors (0: shared)
        k4 = tl.arange(0, 4)
        ct = ip_ptr.dtype.element_ty             # arithmetic in the factors' dtype
        n_tiles = tl.cdiv(N, 4)

        y = tl.zeros([BC], dtype=ct)
        prev = tl.zeros([BC], dtype=ct)
        if STENCIL:
            prev = tl.load(xb - sz, mask=cmask, other=0.0).to(ct)
        for t in range(0, n_tiles):
            z0 = t * 4
            k = z0 + k4
            m = cmask[:, None] & (k < N)[None, :]
            p = xb[:, None] + k[None, :] * sz
            # with a stencil, row N (the boundary) is the upper neighbour of row N-1
            # and may fall inside this tile: load it, store only rows < N
            ml = cmask[:, None] & (k < N + STENCIL)[None, :]
            x0, x1, x2, x3 = _split4(tl.load(p, mask=ml, other=0.0).to(ct), BC)
            i0, i1, i2, i3 = _split4(tl.load(ip_ptr + fb[:, None] + k[None, :], mask=m, other=0.0), BC)
            l0 = tl.load(lo_ptr + z0, mask=z0 < N, other=0.0)
            l1 = tl.load(lo_ptr + z0 + 1, mask=z0 + 1 < N, other=0.0)
            l2 = tl.load(lo_ptr + z0 + 2, mask=z0 + 2 < N, other=0.0)
            l3 = tl.load(lo_ptr + z0 + 3, mask=z0 + 3 < N, other=0.0)
            if STENCIL:
                # d_k = cm_k x_{k-1} + c0_k x_k + cp_k x_{k+1}; x_{k-1} of the first level
                # is the previous tile's last one, kept from before it was overwritten
                nxt = tl.load(xb + (z0 + 4) * sz, mask=cmask & (z0 + 4 <= N), other=0.0).to(ct)
                x0, x1, x2, x3, prev = (
                    tl.load(cm_ptr + z0, mask=z0 < N, other=0.0) * prev
                    + tl.load(c0_ptr + z0, mask=z0 < N, other=0.0) * x0
                    + tl.load(cp_ptr + z0, mask=z0 < N, other=0.0) * x1,
                    tl.load(cm_ptr + z0 + 1, mask=z0 + 1 < N, other=0.0) * x0
                    + tl.load(c0_ptr + z0 + 1, mask=z0 + 1 < N, other=0.0) * x1
                    + tl.load(cp_ptr + z0 + 1, mask=z0 + 1 < N, other=0.0) * x2,
                    tl.load(cm_ptr + z0 + 2, mask=z0 + 2 < N, other=0.0) * x1
                    + tl.load(c0_ptr + z0 + 2, mask=z0 + 2 < N, other=0.0) * x2
                    + tl.load(cp_ptr + z0 + 2, mask=z0 + 2 < N, other=0.0) * x3,
                    tl.load(cm_ptr + z0 + 3, mask=z0 + 3 < N, other=0.0) * x2
                    + tl.load(c0_ptr + z0 + 3, mask=z0 + 3 < N, other=0.0) * x3
                    + tl.load(cp_ptr + z0 + 3, mask=z0 + 3 < N, other=0.0) * nxt,
                    x3)
            if ADD:
                # d_k += add_k: an explicit increment that the stencil must not see
                a0, a1, a2, a3 = _split4(tl.load(ab[:, None] + k[None, :] * sz,
                                                 mask=m, other=0.0).to(ct), BC)
                x0, x1, x2, x3 = x0 + a0, x1 + a1, x2 + a2, x3 + a3
            y0 = (x0 - l0 * y) * i0
            y1 = (x1 - l1 * y0) * i1
            y2 = (x2 - l2 * y1) * i2
            y3 = (x3 - l3 * y2) * i3
            y = y3
            tl.store(p, _join4(y0, y1, y2, y3, BC).to(x_ptr.dtype.element_ty), mask=m)

        # The backward sweep reads y back, possibly from other threads than those
        # that wrote it (the join): make the writes visible to the whole program.
        # (Within a sweep a tile never reads what an earlier tile wrote.)
        tl.debug_barrier()
        x = tl.zeros([BC], dtype=ct)
        for t in range(0, n_tiles):
            z0 = (n_tiles - 1 - t) * 4                   # top down; levels >= N give 0
            k = z0 + k4
            m = cmask[:, None] & (k < N)[None, :]
            p = xb[:, None] + k[None, :] * sz
            y0, y1, y2, y3 = _split4(tl.load(p, mask=m, other=0.0).to(ct), BC)
            u0, u1, u2, u3 = _split4(tl.load(up_ptr + fb[:, None] + k[None, :], mask=m, other=0.0), BC)
            x3 = y3 - u3 * x
            x2 = y2 - u2 * x3
            x1 = y1 - u1 * x2
            x0 = y0 - u0 * x1
            x = x0
            tl.store(p, _join4(x0, x1, x2, x3, BC).to(x_ptr.dtype.element_ty), mask=m)


def sweep_factors(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor):
    """Thomas factors (ip, up) of the matrices (a, b, c), along the last axis:
    ip_k = 1 / (b_k - a_k up_{k-1}), up_k = c_k ip_k. Any leading shape."""
    n = b.shape[-1]
    if use_thomas(b):                                    # one kernel launch
        _, up, ip, _ = thomas_factor(a.expand_as(b), b, c.expand_as(b))
        return ip.view(b.shape), up.view(b.shape)
    ip, up = torch.empty_like(b), torch.empty_like(b)
    ip[..., 0] = 1.0 / b[..., 0]
    up[..., 0] = c[..., 0] * ip[..., 0]
    for k in range(1, n):
        ip[..., k] = 1.0 / (b[..., k] - a[..., k] * up[..., k - 1])
        up[..., k] = c[..., k] * ip[..., k]
    return ip, up


def sweep_(x: torch.Tensor, a: torch.Tensor, ip: torch.Tensor, up: torch.Tensor,
           stencil=None, add=None) -> torch.Tensor:
    """Solve tridiagonal systems along the last axis of x, in place.

    x: (n0, n1, L), real or complex, any strides. a: (N,) lower diagonal, shared by
    all columns (a[0] unused). ip, up: factors from `sweep_factors`, (N,) shared or
    (n0, n1, N) one row per column, contiguous along the last axis.
    stencil None: L = N, x is the right-hand side and becomes the solution.
    stencil (cm, c0, cp), each (N,): L = N + 2, rows 1..N are replaced by the
    solution for d_k = cm_k x_{k-1} + c0_k x_k + cp_k x_{k+1}; rows 0 and N+1 are
    boundary values, read only.
    add (with a stencil only, real x): an array of x's shape and strides whose rows
    1..N are added to d_k after the stencil -- the explicit increment of a
    Crank-Nicolson step, which must not pass through the explicit half of the operator.
    """
    N = a.shape[0]
    inner = x[..., 1:N + 1] if stencil is not None else x
    if add is not None:
        assert stencil is not None and not x.is_complex(), "add needs a stencil and real x"
        assert add.shape == x.shape and add.stride() == x.stride(), "add must match x's layout"
    if use_thomas(x):
        if x.is_complex():
            xr = torch.view_as_real(inner)               # (n0, n1, N, 2)
            nq, sq, sz = 2, xr.stride(3), xr.stride(2)
        else:
            xr, nq, sq, sz = inner, 1, 0, inner.stride(2)
        n0, n1 = inner.shape[0], inner.shape[1]
        shared = ip.dim() == 1
        f0, f1 = (0, 0) if shared else (ip.stride(0), ip.stride(1))
        cm, c0, cp = stencil if stencil is not None else (a, a, a)   # unused without
        add_inner = add[..., 1:N + 1] if add is not None else xr     # unused without
        ncol = n0 * n1 * nq
        if _launch(_sweep_kernel, (triton.cdiv(ncol, _SWEEP_BC),),
                   xr, ncol, n1, nq, xr.stride(0), xr.stride(1), sq, sz,
                   a, ip, up, f0, f1, cm, c0, cp, add_inner, N,
                   STENCIL=stencil is not None, ADD=add is not None, BC=_SWEEP_BC):
            return x
    # reference, any device
    if stencil is not None:
        cm, c0, cp = stencil
        d = cm * x[..., 0:N] + c0 * x[..., 1:N + 1] + cp * x[..., 2:N + 2]
        if add is not None:
            d = d + add[..., 1:N + 1]
    else:
        d = x.clone()
    y = torch.empty_like(d)
    y[..., 0] = d[..., 0] * ip[..., 0]
    for k in range(1, N):
        y[..., k] = (d[..., k] - a[k] * y[..., k - 1]) * ip[..., k]
    for k in range(N - 2, -1, -1):
        y[..., k] = y[..., k] - up[..., k] * y[..., k + 1]
    inner.copy_(y)
    return x
