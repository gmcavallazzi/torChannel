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

# Fused multiply-add in the Triton kernels, pinned: Triton announced that its default
# will change from on to off, which would alter speed and the last digits of results.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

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


# -- In-place sweeps ----------------------------------------------------------------
#
# The Thomas recurrences (the least arithmetic: fp64 runs at 1/64 rate on the GB10), one
# thread per column, with a kernel for each memory layout:
#
# * z contiguous, the velocity fields (`_sweep_kernel`): neighbouring threads read
#   addresses a whole column apart, so each thread loads a tile of K consecutive levels
#   at a time and unpacks it in registers. With one level per load most of every cache
#   line fetched would be thrown away.
# * z strided, the FFT modes (`_level_kernel`): each transform leaves its own direction
#   contiguous, so the modes arrive with y contiguous, neighbouring threads read
#   neighbouring addresses and one level per load is right. The factors should have the
#   same layout (see projection_fft.initialize_fft_solver).
#
# The first one forms the right-hand side itself from the column,
# d_k = cm_k x_{k-1} + c0_k x_k + cp_k x_{k+1}: the explicit half of Crank-Nicolson. The
# column then carries one boundary row at each end (ghost or wall), read but not
# written, and the solve is in place: the field is read twice and written twice,
# against ~10 passes for the same thing in PyTorch.

_SWEEP_BC = 32                    # columns per program, one per thread: a single warp
_SWEEP_LEVELS = {4: 32, 8: 16}    # K by element size: 128 bytes per column and load


if _HAVE_TRITON:
    @triton.jit
    def _unpack(t, BC: tl.constexpr, K: tl.constexpr):
        # (BC, K) -> K tensors (BC,), in order: each column's levels in one thread
        if K == 1:
            out = (tl.reshape(t, (BC,)),)
        else:
            e, o = tl.split(tl.reshape(t, (BC, K // 2, 2)))
            ev = _unpack(e, BC, K // 2)
            od = _unpack(o, BC, K // 2)
            out = ()
            for n in tl.static_range(K // 2):
                out = out + (ev[n], od[n])
        return out

    @triton.jit
    def _pack(x, BC: tl.constexpr, K: tl.constexpr):
        # the inverse of _unpack
        if K == 1:
            out = tl.reshape(x[0], (BC, 1))
        else:
            ev = ()
            od = ()
            for n in tl.static_range(K // 2):
                ev = ev + (x[2 * n],)
                od = od + (x[2 * n + 1],)
            out = tl.reshape(tl.join(_pack(ev, BC, K // 2), _pack(od, BC, K // 2)), (BC, K))
        return out

    @triton.jit
    def _coef(ptr, k, m, BC: tl.constexpr, K: tl.constexpr):
        # K levels of a coefficient: ptr (BC,) is each column's first one
        return _unpack(tl.load(ptr[:, None] + k[None, :], mask=m, other=0.0), BC, K)

    @triton.jit
    def _sweep_kernel(x_ptr, NCOL, N1, s0, s1, lo_ptr, ip_ptr, up_ptr, f0, f1,
                      cm_ptr, c0_ptr, cp_ptr, add_ptr, N,
                      ADD: tl.constexpr, BC: tl.constexpr, K: tl.constexpr):
        col = tl.program_id(0).to(tl.int64) * BC + tl.arange(0, BC)
        cmask = col < NCOL
        i = col // N1
        j = col - i * N1
        xb = x_ptr + i * s0 + j * s1                     # row 0 of each column
        ab = add_ptr + i * s0 + j * s1                   # same strides as x (checked)
        fb = i * f0 + j * f1                             # its factors (0: shared)
        zb = fb * 0                                      # shared by all columns
        kk = tl.arange(0, K)
        ct = ip_ptr.dtype.element_ty                     # arithmetic in the factors' dtype
        xt = x_ptr.dtype.element_ty
        n_tiles = tl.cdiv(N, K)

        y = tl.zeros([BC], dtype=ct)
        prev = tl.load(xb - 1, mask=cmask, other=0.0).to(ct)
        for t in range(0, n_tiles):
            k = t * K + kk
            m = cmask[:, None] & (k < N)[None, :]
            # row N (the boundary) is the upper neighbour of row N-1 and may fall
            # inside this tile: load it, store only rows < N
            ml = cmask[:, None] & (k <= N)[None, :]
            p = xb[:, None] + k[None, :]
            x = _unpack(tl.load(p, mask=ml, other=0.0).to(ct), BC, K)
            nxt = tl.load(xb + (t + 1) * K, mask=cmask & ((t + 1) * K <= N), other=0.0).to(ct)
            lo = _coef(lo_ptr + zb, k, m, BC, K)
            ip = _coef(ip_ptr + fb, k, m, BC, K)
            cm = _coef(cm_ptr + zb, k, m, BC, K)
            c0 = _coef(c0_ptr + zb, k, m, BC, K)
            cp = _coef(cp_ptr + zb, k, m, BC, K)
            if ADD:                                      # an increment the stencil must not see
                a = _unpack(tl.load(ab[:, None] + k[None, :], mask=m, other=0.0).to(ct), BC, K)
            # prev: the previous tile's last level, kept from before it was overwritten
            xx = (prev,) + x + (nxt,)
            out = ()
            for n in tl.static_range(K):
                d = cm[n] * xx[n] + c0[n] * xx[n + 1] + cp[n] * xx[n + 2]
                if ADD:
                    d = d + a[n]
                y = (d - lo[n] * y) * ip[n]
                out = out + (y,)
            prev = x[K - 1]
            tl.store(p, _pack(out, BC, K).to(xt), mask=m)

        # The backward sweep reads y back, possibly from other threads than those
        # that wrote it (the join): make the writes visible to the whole program.
        # (Within a sweep a tile never reads what an earlier tile wrote.)
        tl.debug_barrier()
        y = tl.zeros([BC], dtype=ct)
        for t in range(0, n_tiles):
            k = (n_tiles - 1 - t) * K + kk               # top down; levels >= N give 0
            m = cmask[:, None] & (k < N)[None, :]
            p = xb[:, None] + k[None, :]
            x = _unpack(tl.load(p, mask=m, other=0.0).to(ct), BC, K)
            up = _coef(up_ptr + fb, k, m, BC, K)
            out = ()
            for n in tl.static_range(K):
                y = x[K - 1 - n] - up[K - 1 - n] * y
                out = (y,) + out
            tl.store(p, _pack(out, BC, K).to(xt), mask=m)

    @triton.jit
    def _level_kernel(x_ptr, NCOL, N1, s0, s1, sz, lo_ptr, ip_ptr, up_ptr, f0, f1, fz, N,
                      NQ: tl.constexpr, BC: tl.constexpr):
        # NQ = 2: a complex column, real and imaginary part in the same thread
        col = tl.program_id(0).to(tl.int64) * BC + tl.arange(0, BC)
        m = col < NCOL
        i = col // N1
        j = col - i * N1
        xb = (x_ptr + i * s0 + j * s1)[:, None] + tl.arange(0, NQ)[None, :]
        fb = i * f0 + j * f1
        mq = m[:, None]
        ct = ip_ptr.dtype.element_ty
        xt = x_ptr.dtype.element_ty
        y = tl.zeros([BC, NQ], dtype=ct)
        for k in range(0, N):
            d = tl.load(xb + k * sz, mask=mq, other=0.0).to(ct)
            ip = tl.load(ip_ptr + fb + k * fz, mask=m, other=0.0)[:, None]
            y = (d - tl.load(lo_ptr + k) * y) * ip
            tl.store(xb + k * sz, y.to(xt), mask=mq)
        tl.debug_barrier()
        y = tl.zeros([BC, NQ], dtype=ct)
        for t in range(0, N):
            k = N - 1 - t
            up = tl.load(up_ptr + fb + k * fz, mask=m, other=0.0)[:, None]
            y = tl.load(xb + k * sz, mask=mq, other=0.0).to(ct) - up * y
            tl.store(xb + k * sz, y.to(xt), mask=mq)


def _launch_sweep(x, a, ip, up, stencil, add):
    """The sweep on the GPU, x without its boundary rows; False if no kernel applies."""
    N = a.shape[0]
    n0, n1 = x.shape[0], x.shape[1]
    f0, f1, fz = (0, 0, ip.stride(0)) if ip.dim() == 1 else ip.stride()
    grid = (triton.cdiv(n0 * n1, _SWEEP_BC),)
    if stencil is None:
        nq = 2 if x.is_complex() else 1
        xr = torch.view_as_real(x) if nq == 2 else x
        return _launch(_level_kernel, grid, xr, n0 * n1, n1, *xr.stride()[:3], a, ip, up,
                       f0, f1, fz, N, NQ=nq, BC=_SWEEP_BC, num_warps=1)
    if x.is_complex() or x.stride(2) != 1 or fz != 1:
        return False
    return _launch(_sweep_kernel, grid, x, n0 * n1, n1, x.stride(0), x.stride(1), a, ip, up,
                   f0, f1, *stencil, add if add is not None else x, N, ADD=add is not None,
                   BC=_SWEEP_BC, K=_SWEEP_LEVELS[ip.element_size()], num_warps=1)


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
    (n0, n1, N) one row per column, any strides without a stencil (fastest: x's own).
    stencil None: L = N, x is the right-hand side and becomes the solution.
    stencil (cm, c0, cp), each (N,): L = N + 2, rows 1..N are replaced by the
    solution for d_k = cm_k x_{k-1} + c0_k x_k + cp_k x_{k+1}; rows 0 and N+1 are
    boundary values, read only. The kernel needs z contiguous (else: PyTorch).
    add (with a stencil only, real x): an array of x's shape and strides whose rows
    1..N are added to d_k after the stencil -- the explicit increment of a
    Crank-Nicolson step, which must not pass through the explicit half of the operator.
    """
    N = a.shape[0]
    inner = x[..., 1:N + 1] if stencil is not None else x
    if add is not None:
        assert stencil is not None and not x.is_complex(), "add needs a stencil and real x"
        assert add.shape == x.shape and add.stride() == x.stride(), "add must match x's layout"
    if use_thomas(x) and _launch_sweep(inner, a, ip, up, stencil,
                                       None if add is None else add[..., 1:N + 1]):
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
