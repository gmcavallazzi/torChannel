"""Fused Triton kernels for the explicit stencils of the IMEX step.

* `momentum_rhs_imex_`: advection (divergence form) + xy-diffusion of u, v, w,
  the same arithmetic as operators._momentum_rhs_imex, in ONE kernel that reads
  the three ghosted fields and writes the interiors of the three right-hand
  sides. In PyTorch + Inductor the same thing allocates zeroed outputs, copies the
  fields to append the periodic seam (torch.cat), and splits into several
  kernels with temporaries.
* `project_`: u <- u - dt grad p for the three components in one kernel.

Layout: z contiguous, one program per (x index, tile of BJ y x BK z). Neighbours
come through the caches. The periodic seam (u[nx+1] == u[1], v[:, ny+1] == v[:, 1],
see CLAUDE.md) is index arithmetic, not a copy.

All spacings enter as reciprocals and the kernels only multiply: fp64 division is
slow on the GB10 (CLAUDE.md). Arithmetic in the fields' dtype. Scalar constants go
in through a small device tensor of that dtype: Triton passes a Python float as
fp32, which would truncate 1/dx and nu/dx^2 in an fp64 run.
"""
import torch

from torchannel.tridiag import _HAVE_TRITON, _launch, use_thomas

if _HAVE_TRITON:
    import triton
    import triton.language as tl

# (y, z) per program, z contiguous. fp64 is arithmetic-bound and likes a square
# tile (more neighbour reuse in cache), fp32 is memory-bound and likes long z rows.
_TILE = {8: (16, 16), 4: (2, 128)}


def available(*tensors) -> bool:
    """Whether the Triton kernels apply: CUDA, Triton usable, z contiguous."""
    return all(use_thomas(t) and t.stride(-1) == 1 for t in tensors)


if _HAVE_TRITON:
    @triton.jit
    def _ld(ptr, s0, s1, i, j, k, m):
        return tl.load(ptr + i * s0 + j[:, None] * s1 + k[None, :], mask=m, other=0.0)

    @triton.jit
    def _rhs_kernel(u, v, w, ru, rv, rw, idzf, idzc,
                    us0, us1, vs0, vs1, ws0, ws1,
                    rus0, rus1, rvs0, rvs1, rws0, rws1,
                    nx, ny, nz, cst,
                    BJ: tl.constexpr, BK: tl.constexpr):
        # The same discrete operator as operators._momentum_rhs_imex, with fewer
        # fp64 operations (bound by fp64 arithmetic on the GB10, not by memory):
        # * each cross flux on an edge, e.g. E_xy = (u[i,j] + u[i,j+1]) (v[i,j] + v[i+1,j]),
        #   enters both momentum equations that share the edge: formed once for both;
        # * a^2 - b^2 = (a - b)(a + b) for the normal fluxes;
        # * the factors 1/2 of the interpolations folded into the constants (0.25/dx...).
        cx = tl.load(cst)                                         # 0.25 / dx
        cy = tl.load(cst + 1)                                     # 0.25 / dy
        nu_dx2 = tl.load(cst + 2)
        nu_dy2 = tl.load(cst + 3)
        i = tl.program_id(0) + 1                                  # 1..nx
        j = tl.program_id(1) * BJ + 1 + tl.arange(0, BJ)          # 1..ny
        k = tl.program_id(2) * BK + 1 + tl.arange(0, BK)          # 1..nz
        m = (j <= ny)[:, None] & (k <= nz)[None, :]
        mw = (j <= ny)[:, None] & (k <= nz - 1)[None, :]
        jp, jm, kp, km = j + 1, j - 1, k + 1, k - 1
        ip = i + 1
        im = i - 1
        ipu = tl.where(i < nx, i + 1, 1)                          # u[nx+1] == u[1]
        jpv = tl.where(j < ny, j + 1, 1)                          # v[:, ny+1] == v[:, 1]
        cz = 0.25 * tl.load(idzf + km, mask=k <= nz, other=0.0)[None, :]      # u, v rows
        czw = 0.25 * tl.load(idzc + k, mask=k <= nz - 1, other=0.0)[None, :]  # w rows

        uc = _ld(u, us0, us1, i, j, k, m)
        vc = _ld(v, vs0, vs1, i, j, k, m)
        wc = _ld(w, ws0, ws1, i, j, k, m)
        u_y = _ld(u, us0, us1, i, jp, k, m)                       # u[i, j+1]
        u_z = _ld(u, us0, us1, i, j, kp, m)                       # u[i, j, k+1]
        v_x = _ld(v, vs0, vs1, ip, j, k, m)                       # v[i+1, j]
        v_z = _ld(v, vs0, vs1, i, j, kp, m)
        w_x = _ld(w, ws0, ws1, ip, j, k, m)
        w_y = _ld(w, ws0, ws1, i, jp, k, m)

        # cross fluxes on the edges at the upper corner of node (i, j, k) ...
        exy = (uc + u_y) * (vc + v_x)                             # x-face i, y-face j
        exz = (uc + u_z) * (wc + w_x)                             # x-face i, z-face k
        eyz = (vc + v_z) * (wc + w_y)                             # y-face j, z-face k
        # ... and the lower ones each equation needs
        u_ym = _ld(u, us0, us1, i, jm, k, m)
        exy_jm = (u_ym + uc) * (_ld(v, vs0, vs1, i, jm, k, m) + _ld(v, vs0, vs1, ip, jm, k, m))
        u_zm = _ld(u, us0, us1, i, j, km, m)
        exz_km = (u_zm + uc) * (_ld(w, ws0, ws1, i, j, km, m) + _ld(w, ws0, ws1, ip, j, km, m))
        v_zm = _ld(v, vs0, vs1, i, j, km, m)
        eyz_km = (v_zm + vc) * (_ld(w, ws0, ws1, i, j, km, m) + _ld(w, ws0, ws1, i, jp, km, m))
        v_xm = _ld(v, vs0, vs1, im, j, k, m)
        exy_im = (_ld(u, us0, us1, im, j, k, m) + _ld(u, us0, us1, im, jp, k, m)) * (v_xm + vc)
        w_xm = _ld(w, ws0, ws1, im, j, k, mw)
        exz_im = (_ld(u, us0, us1, im, j, k, mw) + _ld(u, us0, us1, im, j, kp, mw)) * (w_xm + wc)
        w_ym = _ld(w, ws0, ws1, i, jm, k, mw)
        eyz_jm = (_ld(v, vs0, vs1, i, jm, k, mw) + _ld(v, vs0, vs1, i, jm, kp, mw)) * (w_ym + wc)

        # ---- u at its x-face i
        uxp = _ld(u, us0, us1, ipu, j, k, m)
        uxm = _ld(u, us0, us1, im, j, k, m)
        sx = uxp + uxm
        adv = (cx * (uxp - uxm) * (sx + 2.0 * uc)
               + cy * (exy - exy_jm) + cz * (exz - exz_km))
        diff = (sx - 2.0 * uc) * nu_dx2 + (u_y + u_ym - 2.0 * uc) * nu_dy2
        tl.store(ru + i * rus0 + j[:, None] * rus1 + k[None, :], diff - adv, mask=m)

        # ---- v at its y-face j
        vyp = _ld(v, vs0, vs1, i, jpv, k, m)
        vym = _ld(v, vs0, vs1, i, jm, k, m)
        sy = vyp + vym
        adv = (cx * (exy - exy_im) + cy * (vyp - vym) * (sy + 2.0 * vc)
               + cz * (eyz - eyz_km))
        diff = (v_x + v_xm - 2.0 * vc) * nu_dx2 + (sy - 2.0 * vc) * nu_dy2
        tl.store(rv + i * rvs0 + j[:, None] * rvs1 + k[None, :], diff - adv, mask=m)

        # ---- w at its z-face k (1..nz-1; the walls stay)
        wzp = _ld(w, ws0, ws1, i, j, kp, mw)
        wzm = _ld(w, ws0, ws1, i, j, km, mw)
        adv = (cx * (exz - exz_im) + cy * (eyz - eyz_jm)
               + czw * (wzp - wzm) * (wzp + wzm + 2.0 * wc))
        diff = (w_x + w_xm - 2.0 * wc) * nu_dx2 + (w_y + w_ym - 2.0 * wc) * nu_dy2
        tl.store(rw + i * rws0 + j[:, None] * rws1 + k[None, :], diff - adv, mask=mw)

    @triton.jit
    def _project_kernel(u, v, w, p, dt_ptr, idzc,
                        us0, us1, vs0, vs1, ws0, ws1, ps0, ps1,
                        nx, ny, nz, cst,
                        BJ: tl.constexpr, BK: tl.constexpr):
        idx = tl.load(cst)
        idy = tl.load(cst + 1)
        i = tl.program_id(0) + 1
        j = tl.program_id(1) * BJ + 1 + tl.arange(0, BJ)
        k = tl.program_id(2) * BK + 1 + tl.arange(0, BK)
        m = (j <= ny)[:, None] & (k <= nz)[None, :]
        mw = (j <= ny)[:, None] & (k <= nz - 1)[None, :]
        ty = u.dtype.element_ty
        dt = tl.load(dt_ptr).to(ty)
        pc = _ld(p, ps0, ps1, i, j, k, m).to(ty)
        gx = (_ld(p, ps0, ps1, i + 1, j, k, m).to(ty) - pc) * idx
        gy = (_ld(p, ps0, ps1, i, j + 1, k, m).to(ty) - pc) * idy
        gz = (_ld(p, ps0, ps1, i, j, k + 1, mw).to(ty) - pc) * tl.load(idzc + k, mask=k <= nz - 1, other=0.0)[None, :]
        pu = u + i * us0 + j[:, None] * us1 + k[None, :]
        pv = v + i * vs0 + j[:, None] * vs1 + k[None, :]
        pw = w + i * ws0 + j[:, None] * ws1 + k[None, :]
        tl.store(pu, tl.load(pu, mask=m) - dt * gx, mask=m)
        tl.store(pv, tl.load(pv, mask=m) - dt * gy, mask=m)
        tl.store(pw, tl.load(pw, mask=mw) - dt * gz, mask=mw)


_CONSTANTS = {}


def _constants(values, like):
    """The scalars as a device tensor of like's dtype, made once per set of values
    (creating it in the time loop would be a blocking host->device copy)."""
    key = (tuple(values), like.dtype, like.device)
    if key not in _CONSTANTS:
        _CONSTANTS[key] = torch.tensor(values, dtype=like.dtype, device=like.device)
    return _CONSTANTS[key]


def _tile(t):
    return _TILE.get(t.element_size(), (4, 64))


def _grid(nx, ny, nz, bj, bk):
    return (nx, triton.cdiv(ny, bj), triton.cdiv(nz, bk))


def momentum_rhs_imex_(u, v, w, out, nx, ny, nz, dx, dy, idz_c, idz_f, nu) -> bool:
    """Advection + xy-diffusion into the interiors of out = (ru, rv, rw), which have
    the shapes of u, v, w; their other entries are not touched. idz_c, idz_f: the
    reciprocal spacings, in the fields' dtype. Returns False if the kernel cannot
    run (the caller then uses the PyTorch path)."""
    ru, rv, rw = out
    if not available(u, v, w, ru, rv, rw):
        return False
    bj, bk = _tile(u)
    return _launch(_rhs_kernel, _grid(nx, ny, nz, bj, bk), u, v, w, ru, rv, rw, idz_f, idz_c,
                   u.stride(0), u.stride(1), v.stride(0), v.stride(1), w.stride(0), w.stride(1),
                   ru.stride(0), ru.stride(1), rv.stride(0), rv.stride(1),
                   rw.stride(0), rw.stride(1),
                   nx, ny, nz, _constants((0.25 / dx, 0.25 / dy, nu / (dx * dx), nu / (dy * dy)), u),
                   BJ=bj, BK=bk)


def project_(u, v, w, p, dt, nx, ny, nz, dx, dy, idz_c) -> bool:
    """u <- u - dt grad p on the interiors, in place. dt: 0-D tensor on the device.
    idz_c: 1/dz_c in the fields' dtype. Returns False if the kernel cannot run."""
    if not (available(u, v, w, p) and torch.is_tensor(dt) and dt.is_cuda):
        return False
    bj, bk = _tile(u)
    return _launch(_project_kernel, _grid(nx, ny, nz, bj, bk), u, v, w, p, dt, idz_c,
                   u.stride(0), u.stride(1), v.stride(0), v.stride(1), w.stride(0), w.stride(1),
                   p.stride(0), p.stride(1), nx, ny, nz, _constants((1.0 / dx, 1.0 / dy), u),
                   BJ=bj, BK=bk)
