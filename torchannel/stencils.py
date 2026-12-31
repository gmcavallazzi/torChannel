"""Fused Triton kernels for the explicit stencils of the IMEX step.

* `momentum_rhs_imex_`: advection (divergence form) + xy-diffusion of u, v, w,
  the same arithmetic as operators._momentum_rhs_imex, in ONE kernel that reads
  the three ghosted fields and writes the interiors of the three right-hand
  sides. In PyTorch + Inductor the same thing allocates zeroed outputs and splits
  into several kernels with temporaries.
  Optionally also the explicit increment of the Crank-Nicolson step,
  A = a N + b N_prev - dt grad p (+ dt f), into N_prev's storage.
* `scalar_rhs_`: the right-hand side of a scalar (three advection schemes, nu_t and
  solids as variants), or directly the Euler step or the second half of Heun's step;
  on slabs the limited scheme takes the cells two away from the neighbours' layers.
* `buoyancy_`: the buoyancy of a scalar into the increment of w, in one pass.
* `project_`: u <- u - dt grad p for the three components in one kernel.
* `divergence_`: div u into a given (nx, ny, nz) buffer (the Poisson solve's input).
* `project_update_`: u <- u - grad phi (+ a uniform shift of u), and p <- p + phi/dt
  over the whole ghosted array: the end of a projection in one pass.
* `copy_`: a copy between memory layouts (a transpose), in tiles.

Layout: z contiguous, one program per (x index, tile of BJ y x BK z). Neighbours
come through the caches. Every field has a ghost plane at both ends of x and y (u at 0
and nx+1, v at 0 and ny+1 too), so the kernels never wrap an index: the planes are
periodic images on one GPU and the neighbours' on several.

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
                    iu, iv, iw, p, ps0, ps1, coef,
                    BJ: tl.constexpr, BK: tl.constexpr,
                    STORE_N: tl.constexpr, INCR: tl.constexpr, HAS_PREV: tl.constexpr,
                    HAS_P: tl.constexpr, ADD_F: tl.constexpr):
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
        uxp = _ld(u, us0, us1, ip, j, k, m)
        uxm = _ld(u, us0, us1, im, j, k, m)
        sx = uxp + uxm
        adv = (cx * (uxp - uxm) * (sx + 2.0 * uc)
               + cy * (exy - exy_jm) + cz * (exz - exz_km))
        diff = (sx - 2.0 * uc) * nu_dx2 + (u_y + u_ym - 2.0 * uc) * nu_dy2
        n_u = diff - adv
        if STORE_N:
            tl.store(ru + i * rus0 + j[:, None] * rus1 + k[None, :], n_u, mask=m)

        # ---- v at its y-face j
        vyp = _ld(v, vs0, vs1, i, jp, k, m)
        vym = _ld(v, vs0, vs1, i, jm, k, m)
        sy = vyp + vym
        adv = (cx * (exy - exy_im) + cy * (vyp - vym) * (sy + 2.0 * vc)
               + cz * (eyz - eyz_km))
        diff = (v_x + v_xm - 2.0 * vc) * nu_dx2 + (sy - 2.0 * vc) * nu_dy2
        n_v = diff - adv
        if STORE_N:
            tl.store(rv + i * rvs0 + j[:, None] * rvs1 + k[None, :], n_v, mask=m)

        # ---- w at its z-face k (1..nz-1; the walls stay)
        wzp = _ld(w, ws0, ws1, i, j, kp, mw)
        wzm = _ld(w, ws0, ws1, i, j, km, mw)
        adv = (cx * (exz - exz_im) + cy * (eyz - eyz_jm)
               + czw * (wzp - wzm) * (wzp + wzm + 2.0 * wc))
        diff = (w_x + w_xm - 2.0 * wc) * nu_dx2 + (w_y + w_ym - 2.0 * wc) * nu_dy2
        n_w = diff - adv
        if STORE_N:
            tl.store(rw + i * rws0 + j[:, None] * rws1 + k[None, :], n_w, mask=mw)

        if INCR:
            # A = a N + b N_prev - dt grad p (+ dt f on u), in place over N_prev; the
            # increment buffers have the right-hand sides' strides (checked)
            ty = u.dtype.element_ty
            a_now = tl.load(coef)
            pu = iu + i * rus0 + j[:, None] * rus1 + k[None, :]
            pv = iv + i * rvs0 + j[:, None] * rvs1 + k[None, :]
            pw = iw + i * rws0 + j[:, None] * rws1 + k[None, :]
            au = a_now * n_u
            av = a_now * n_v
            aw = a_now * n_w
            if HAS_PREV:
                a_prev = tl.load(coef + 1)
                au += a_prev * tl.load(pu, mask=m, other=0.0)
                av += a_prev * tl.load(pv, mask=m, other=0.0)
                aw += a_prev * tl.load(pw, mask=mw, other=0.0)
            if HAS_P:
                dtp = tl.load(coef + 2)
                pc = _ld(p, ps0, ps1, i, j, k, m).to(ty)
                au -= dtp * (4.0 * cx) * (_ld(p, ps0, ps1, ip, j, k, m).to(ty) - pc)     # 4 cx = 1/dx
                av -= dtp * (4.0 * cy) * (_ld(p, ps0, ps1, i, jp, k, m).to(ty) - pc)
                aw -= dtp * (4.0 * czw) * (_ld(p, ps0, ps1, i, j, kp, mw).to(ty) - pc)
            if ADD_F:
                au += tl.load(coef + 3)
            tl.store(pu, au, mask=m)
            tl.store(pv, av, mask=m)
            tl.store(pw, aw, mask=mw)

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

    @triton.jit
    def _half_slope_of(dm, dp, weight):
        # monotonized-central limiter, as Scalar._face_values: weight is 1/4 on a uniform grid
        size = tl.minimum(tl.minimum(tl.abs(dm), tl.abs(dp)), tl.abs(weight * (dm + dp)))
        return tl.where(dm * dp > 0, tl.where(dp > 0, size, -size), 0.0)

    @triton.jit
    def _scalar_rhs_kernel(c, u, v, w, out, nut, fl, idzf, idzc, rz,
                           cs0, cs1, us0, us1, vs0, vs1, ws0, ws1, os0, os1,
                           ns0, ns1, fs0, fs1, nx, ny, nz, cst,
                           far, ffar, qs0, qs1, gs0, gs1, dtp,
                           BJ: tl.constexpr, BK: tl.constexpr, SCHEME: tl.constexpr,
                           HAS_NUT: tl.constexpr, HAS_SOLID: tl.constexpr,
                           CUT: tl.constexpr, UPDATE: tl.constexpr):
        # out[i-1, j-1, k-1] = -div(u c) + div(D grad c) at cell (i, j, k), the operator
        # of Scalar.rhs: the six face fluxes of each cell, each formed by both its cells.
        # SCHEME: 0 central, 1 upwind, 2 limited. fl: 1 in fluid cells, ghosts included.
        # CUT: the axis along which the domain is cut into slabs (0 or 1), or -1. The
        # limited scheme reaches two cells: across a cut those are in `far` (c) and
        # `ffar` (fl), two layers along that axis, what is below and what is above.
        # UPDATE, r being that right-hand side and dt = *dtp:
        #   0  out = r           1  out = c + dt r (an Euler step)
        #   2  out = (out + c + dt r) / 2 (the second half of Heun's step, on c = c*)
        idx = tl.load(cst)
        idy = tl.load(cst + 1)
        alpha = tl.load(cst + 2)
        hsct = tl.load(cst + 3)                                   # 0.5 / Sc_t
        i = tl.program_id(0) + 1
        j = tl.program_id(1) * BJ + 1 + tl.arange(0, BJ)
        k = tl.program_id(2) * BK + 1 + tl.arange(0, BK)
        m = (j <= ny)[:, None] & (k <= nz)[None, :]
        im, ip, jm, jp, km, kp = i - 1, i + 1, j - 1, j + 1, k - 1, k + 1

        cc = _ld(c, cs0, cs1, i, j, k, m)
        cxm = _ld(c, cs0, cs1, im, j, k, m)
        cxp = _ld(c, cs0, cs1, ip, j, k, m)
        cym = _ld(c, cs0, cs1, i, jm, k, m)
        cyp = _ld(c, cs0, cs1, i, jp, k, m)
        czm = _ld(c, cs0, cs1, i, j, km, m)
        czp = _ld(c, cs0, cs1, i, j, kp, m)
        uxm = _ld(u, us0, us1, im, j, k, m)
        uxp = _ld(u, us0, us1, i, j, k, m)
        vym = _ld(v, vs0, vs1, i, jm, k, m)
        vyp = _ld(v, vs0, vs1, i, j, k, m)
        wzm = _ld(w, ws0, ws1, i, j, km, m)
        wzp = _ld(w, ws0, ws1, i, j, k, m)
        dxm, dxp, dym, dyp, dzm, dzp = cc - cxm, cxp - cc, cc - cym, cyp - cc, cc - czm, czp - cc

        if HAS_SOLID:
            fc = _ld(fl, fs0, fs1, i, j, k, m)
            fxm = _ld(fl, fs0, fs1, im, j, k, m)
            fxp = _ld(fl, fs0, fs1, ip, j, k, m)
            fym = _ld(fl, fs0, fs1, i, jm, k, m)
            fyp = _ld(fl, fs0, fs1, i, jp, k, m)
            fzm = _ld(fl, fs0, fs1, i, j, km, m)
            fzp = _ld(fl, fs0, fs1, i, j, kp, m)

        # ---- the scalar that each face carries
        if SCHEME == 0:
            axm, axp = 0.5 * (cxm + cc), 0.5 * (cc + cxp)
            aym, ayp = 0.5 * (cym + cc), 0.5 * (cc + cyp)
            azm, azp = 0.5 * (czm + cc), 0.5 * (cc + czp)
        elif SCHEME == 1:
            axm, axp = tl.where(uxm > 0, cxm, cc), tl.where(uxp > 0, cc, cxp)
            aym, ayp = tl.where(vym > 0, cym, cc), tl.where(vyp > 0, cc, cyp)
            azm, azp = tl.where(wzm > 0, czm, cc), tl.where(wzp > 0, cc, czp)
        else:
            # two cells away: periodic in x and y (index 0 is the ghost of nx), and
            # beyond the walls no slope
            imm = tl.where(i >= 2, i - 2, nx - 1)
            ipp = tl.where(i <= nx - 1, i + 2, 2)
            jmm = tl.where(j >= 2, j - 2, ny - 1)
            jpp = tl.where(j <= ny - 1, j + 2, 2)
            low = (k >= 2)[None, :]                               # cell k-1 is interior
            high = (k <= nz - 1)[None, :]                         # cell k+1 is interior
            cxmm = _ld(c, cs0, cs1, imm, j, k, m)
            cxpp = _ld(c, cs0, cs1, ipp, j, k, m)
            cymm = _ld(c, cs0, cs1, i, jmm, k, m)
            cypp = _ld(c, cs0, cs1, i, jpp, k, m)
            if HAS_SOLID:
                fxmm = _ld(fl, fs0, fs1, imm, j, k, m)
                fxpp = _ld(fl, fs0, fs1, ipp, j, k, m)
                fymm = _ld(fl, fs0, fs1, i, jmm, k, m)
                fypp = _ld(fl, fs0, fs1, i, jpp, k, m)
            if CUT == 0:        # only the first and the last plane of the slab read `far`
                below, above = m & (i < 2), m & (i > nx - 1)
                cxmm = tl.where(below, _ld(far, qs0, qs1, 0, j, k, below), cxmm)
                cxpp = tl.where(above, _ld(far, qs0, qs1, 1, j, k, above), cxpp)
                if HAS_SOLID:
                    fxmm = tl.where(below, _ld(ffar, gs0, gs1, 0, j, k, below), fxmm)
                    fxpp = tl.where(above, _ld(ffar, gs0, gs1, 1, j, k, above), fxpp)
            if CUT == 1:
                below, above = m & (j < 2)[:, None], m & (j > ny - 1)[:, None]
                j0 = j * 0
                cymm = tl.where(below, _ld(far, qs0, qs1, i, j0, k, below), cymm)
                cypp = tl.where(above, _ld(far, qs0, qs1, i, j0 + 1, k, above), cypp)
                if HAS_SOLID:
                    fymm = tl.where(below, _ld(ffar, gs0, gs1, i, j0, k, below), fymm)
                    fypp = tl.where(above, _ld(ffar, gs0, gs1, i, j0 + 1, k, above), fypp)
            dxmm, dxpp, dymm, dypp = cxm - cxmm, cxpp - cxp, cym - cymm, cypp - cyp
            dzmm = czm - _ld(c, cs0, cs1, i, j, k - 2, m & low)
            dzpp = _ld(c, cs0, cs1, i, j, k + 2, m & high) - czp
            # the slope of the cell upstream of each face only: a third fewer than one
            # per cell. Beyond the walls the weight read is 0, and with it the slope.
            rm = tl.load(rz + k - 2, mask=(k >= 2) & (k <= nz), other=0.0)[None, :]
            rc = tl.load(rz + k - 1, mask=k <= nz, other=0.0)[None, :]
            rp = tl.load(rz + k, mask=k <= nz - 1, other=0.0)[None, :]
            pxm, pxp, pym, pyp, pzm, pzp = uxm > 0, uxp > 0, vym > 0, vyp > 0, wzm > 0, wzp > 0
            hxm = _half_slope_of(tl.where(pxm, dxmm, dxm), tl.where(pxm, dxm, dxp), 0.25)
            hxp = _half_slope_of(tl.where(pxp, dxm, dxp), tl.where(pxp, dxp, dxpp), 0.25)
            hym = _half_slope_of(tl.where(pym, dymm, dym), tl.where(pym, dym, dyp), 0.25)
            hyp = _half_slope_of(tl.where(pyp, dym, dyp), tl.where(pyp, dyp, dypp), 0.25)
            hzm = _half_slope_of(tl.where(pzm, dzmm, dzm), tl.where(pzm, dzm, dzp), tl.where(pzm, rm, rc))
            hzp = _half_slope_of(tl.where(pzp, dzm, dzp), tl.where(pzp, dzp, dzpp), tl.where(pzp, rc, rp))
            if HAS_SOLID:       # no slope in a cell that touches a solid along the direction
                sx, sy, sz = fxm * fc * fxp, fym * fc * fyp, fzm * fc * fzp
                hxm *= tl.where(pxm, fxmm * fxm * fc, sx)
                hxp *= tl.where(pxp, sx, fc * fxp * fxpp)
                hym *= tl.where(pym, fymm * fym * fc, sy)
                hyp *= tl.where(pyp, sy, fc * fyp * fypp)
                hzm *= tl.where(pzm, _ld(fl, fs0, fs1, i, j, k - 2, m & low) * fzm * fc, sz)
                hzp *= tl.where(pzp, sz, fc * fzp * _ld(fl, fs0, fs1, i, j, k + 2, m & high))
            axm, axp = tl.where(pxm, cxm + hxm, cc - hxm), tl.where(pxp, cc + hxp, cxp - hxp)
            aym, ayp = tl.where(pym, cym + hym, cc - hym), tl.where(pyp, cc + hyp, cyp - hyp)
            azm, azp = tl.where(pzm, czm + hzm, cc - hzm), tl.where(pzp, cc + hzp, czp - hzp)

        # ---- advective minus diffusive flux
        izm = tl.load(idzc + km, mask=k <= nz, other=0.0)[None, :]
        izp = tl.load(idzc + k, mask=k <= nz, other=0.0)[None, :]
        if HAS_NUT:
            nc = alpha + hsct * _ld(nut, ns0, ns1, i, j, k, m)    # half of each face's diffusivity
            kxm = nc + hsct * _ld(nut, ns0, ns1, im, j, k, m)
            kxp = nc + hsct * _ld(nut, ns0, ns1, ip, j, k, m)
            kym = nc + hsct * _ld(nut, ns0, ns1, i, jm, k, m)
            kyp = nc + hsct * _ld(nut, ns0, ns1, i, jp, k, m)
            kzm = nc + hsct * _ld(nut, ns0, ns1, i, j, km, m)
            kzp = nc + hsct * _ld(nut, ns0, ns1, i, j, kp, m)
            gxm, gxp = axm * uxm - kxm * idx * dxm, axp * uxp - kxp * idx * dxp
            gym, gyp = aym * vym - kym * idy * dym, ayp * vyp - kyp * idy * dyp
            gzm, gzp = azm * wzm - kzm * izm * dzm, azp * wzp - kzp * izp * dzp
        else:
            gxm, gxp = axm * uxm - alpha * idx * dxm, axp * uxp - alpha * idx * dxp
            gym, gyp = aym * vym - alpha * idy * dym, ayp * vyp - alpha * idy * dyp
            gzm, gzp = azm * wzm - alpha * izm * dzm, azp * wzp - alpha * izp * dzp
        if HAS_SOLID:           # nothing crosses a face of a solid cell
            gxm, gxp = gxm * fxm, gxp * fxp
            gym, gyp = gym * fym, gyp * fyp
            gzm, gzp = gzm * fzm, gzp * fzp
        r = ((gxm - gxp) * idx + (gym - gyp) * idy
             + (gzm - gzp) * tl.load(idzf + km, mask=k <= nz, other=0.0)[None, :])
        if HAS_SOLID:
            r = r * fc
        po = out + (i - 1) * os0 + (j[:, None] - 1) * os1 + (k[None, :] - 1)
        if UPDATE == 1:
            r = cc + tl.load(dtp) * r
        if UPDATE == 2:
            r = 0.5 * (tl.load(po, mask=m) + cc + tl.load(dtp) * r)
        tl.store(po, r, mask=m)

    @triton.jit
    def _buoyancy_kernel(w, half, c, ws0, ws1, hs0, hs1, cs0, cs1, nx, ny, nz, cst,
                         BJ: tl.constexpr, BK: tl.constexpr):
        # w[i, j, k] += a (half[i-1, j-1, k-1] + c[i, j, k] + c[i, j, k+1]) - b at the
        # interior w nodes, k = 1..nz-1: the buoyancy of Scalar.add_buoyancy in one pass
        a = tl.load(cst)
        b = tl.load(cst + 1)
        i = tl.program_id(0) + 1
        j = tl.program_id(1) * BJ + 1 + tl.arange(0, BJ)
        k = tl.program_id(2) * BK + 1 + tl.arange(0, BK)
        m = (j <= ny)[:, None] & (k <= nz - 1)[None, :]
        h = tl.load(half + (i - 1) * hs0 + (j[:, None] - 1) * hs1 + (k[None, :] - 1), mask=m, other=0.0)
        f = a * (h + _ld(c, cs0, cs1, i, j, k, m) + _ld(c, cs0, cs1, i, j, k + 1, m)) - b
        pw = w + i * ws0 + j[:, None] * ws1 + k[None, :]
        tl.store(pw, tl.load(pw, mask=m) + f, mask=m)

    @triton.jit
    def _div_kernel(u, v, w, out, idzf,
                    us0, us1, vs0, vs1, ws0, ws1, os0, os1,
                    nx, ny, nz, cst,
                    BJ: tl.constexpr, BK: tl.constexpr):
        # out[i-1, j-1, k-1] = div u at cell (i, j, k), as utils._divergence
        idx = tl.load(cst)
        idy = tl.load(cst + 1)
        i = tl.program_id(0) + 1
        j = tl.program_id(1) * BJ + 1 + tl.arange(0, BJ)
        k = tl.program_id(2) * BK + 1 + tl.arange(0, BK)
        m = (j <= ny)[:, None] & (k <= nz)[None, :]
        d = ((_ld(u, us0, us1, i, j, k, m) - _ld(u, us0, us1, i - 1, j, k, m)) * idx
             + (_ld(v, vs0, vs1, i, j, k, m) - _ld(v, vs0, vs1, i, j - 1, k, m)) * idy
             + (_ld(w, ws0, ws1, i, j, k, m) - _ld(w, ws0, ws1, i, j, k - 1, m))
             * tl.load(idzf + k - 1, mask=k <= nz, other=0.0)[None, :])
        po = out + (i - 1) * os0 + (j[:, None] - 1) * os1 + (k[None, :] - 1)
        tl.store(po, d.to(out.dtype.element_ty), mask=m)

    @triton.jit
    def _project_update_kernel(u, v, w, phi, p, dt_ptr, shift_ptr, idzc,
                               us0, us1, vs0, vs1, ws0, ws1, fs0, fs1, ps0, ps1,
                               nx, ny, nz, cst,
                               BJ: tl.constexpr, BK: tl.constexpr, HAS_SHIFT: tl.constexpr):
        # Over the WHOLE ghosted array (i 0..nx+1, j 0..ny+1, k 0..nz+1): p += phi/dt
        # is pointwise, and phi's ghosts are valid, so p's stay valid. The velocity
        # update u -= grad phi (+ shift) on the interiors only.
        idx = tl.load(cst)
        idy = tl.load(cst + 1)
        i = tl.program_id(0)
        j = tl.program_id(1) * BJ + tl.arange(0, BJ)
        k = tl.program_id(2) * BK + tl.arange(0, BK)
        ty = u.dtype.element_ty
        mext = (j <= ny + 1)[:, None] & (k <= nz + 1)[None, :]
        inside = (i >= 1) & (i <= nx)
        jin = ((j >= 1) & (j <= ny))[:, None]
        m = jin & ((k >= 1) & (k <= nz))[None, :] & inside
        mw = jin & ((k >= 1) & (k <= nz - 1))[None, :] & inside
        dt = tl.load(dt_ptr).to(ty)
        pc = _ld(phi, fs0, fs1, i, j, k, mext).to(ty)
        pp = p + i * ps0 + j[:, None] * ps1 + k[None, :]
        tl.store(pp, tl.load(pp, mask=mext) + pc * (1.0 / dt), mask=mext)
        gx = (_ld(phi, fs0, fs1, i + 1, j, k, m).to(ty) - pc) * idx
        gy = (_ld(phi, fs0, fs1, i, j + 1, k, m).to(ty) - pc) * idy
        gz = (_ld(phi, fs0, fs1, i, j, k + 1, mw).to(ty) - pc) * tl.load(idzc + k, mask=(k >= 1) & (k <= nz - 1), other=0.0)[None, :]
        if HAS_SHIFT:
            gx -= tl.load(shift_ptr).to(ty)
        pu = u + i * us0 + j[:, None] * us1 + k[None, :]
        pv = v + i * vs0 + j[:, None] * vs1 + k[None, :]
        pw = w + i * ws0 + j[:, None] * ws1 + k[None, :]
        tl.store(pu, tl.load(pu, mask=m) - gx, mask=m)
        tl.store(pv, tl.load(pv, mask=m) - gy, mask=m)
        tl.store(pw, tl.load(pw, mask=mw) - gz, mask=mw)


    @triton.jit
    def _copy_kernel(a, b, as0, as1, as2, bs0, bs1, bs2, NX, NZ, B: tl.constexpr):
        # x-z tiles: whole cache lines on both sides, whichever of the two is contiguous
        i = tl.program_id(0) * B + tl.arange(0, B)
        k = tl.program_id(1) * B + tl.arange(0, B)
        j = tl.program_id(2)
        m = (i < NX)[:, None] & (k < NZ)[None, :]
        v = tl.load(a + i[:, None] * as0 + j * as1 + k[None, :] * as2, mask=m)
        tl.store(b + i[:, None] * bs0 + j * bs1 + k[None, :] * bs2, v, mask=m)


def copy_(src, dst):
    """dst <- src, 3-D real arrays of any strides. PyTorch's own copy walks along dst
    and takes one element per cache line of a src contiguous in x: 2-3 times slower."""
    nx, ny, nz = src.shape
    if not (use_thomas(src) and src.dtype == dst.dtype and src.shape == dst.shape
            and _launch(_copy_kernel, (triton.cdiv(nx, 16), triton.cdiv(nz, 16), ny),
                        src, dst, *src.stride(), *dst.stride(), nx, nz, B=16, num_warps=4)):
        dst.copy_(src)
    return dst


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


def momentum_rhs_imex_(u, v, w, out, nx, ny, nz, dx, dy, idz_c, idz_f, nu,
                       incr=None, coef=None, p=None, has_prev=False, store_n=True,
                       add_f=False) -> bool:
    """Advection + xy-diffusion N into the interiors of out = (ru, rv, rw), which have
    the shapes of u, v, w; their other entries are not touched. idz_c, idz_f: the
    reciprocal spacings, in the fields' dtype. Returns False if the kernel cannot
    run (the caller then uses the PyTorch path).

    incr = (iu, iv, iw), with out's strides: also the increment of the
    Crank-Nicolson step into its interiors,
        incr <- coef[0] N + coef[1] incr - coef[2] grad p + (coef[3] on u),
    the second term if has_prev, the third if p is given, the last if add_f.
    coef: device tensor of the fields' dtype. store_n=False skips writing N.
    """
    ru, rv, rw = out
    if not available(u, v, w, ru, rv, rw):
        return False
    if incr is not None:
        if not (available(*incr) and all(a.stride() == b.stride() for a, b in zip(incr, out))
                and (p is None or available(p))):
            return False
    else:
        incr = out
    bj, bk = _tile(u)
    pp = p if p is not None else u
    return _launch(_rhs_kernel, _grid(nx, ny, nz, bj, bk), u, v, w, ru, rv, rw, idz_f, idz_c,
                   u.stride(0), u.stride(1), v.stride(0), v.stride(1), w.stride(0), w.stride(1),
                   ru.stride(0), ru.stride(1), rv.stride(0), rv.stride(1),
                   rw.stride(0), rw.stride(1),
                   nx, ny, nz, _constants((0.25 / dx, 0.25 / dy, nu / (dx * dx), nu / (dy * dy)), u),
                   *incr, pp, pp.stride(0), pp.stride(1), coef if coef is not None else idz_c,
                   BJ=bj, BK=bk, STORE_N=store_n, INCR=incr is not out, HAS_PREV=has_prev,
                   HAS_P=p is not None, ADD_F=add_f)


def scalar_rhs_(c, u, v, w, out, nx, ny, nz, dx, dy, idz_c, idz_f, rz, alpha, sc_t, scheme,
                nut=None, fluid=None, cut=None, far=None, fluid_far=None, update=0, dt=None) -> bool:
    """out[:] = -div(u c) + div((alpha + nut / sc_t) grad c) at the cell centres, out:
    (nx, ny, nz), which may be the interior of a field with ghosts. scheme: 'central',
    'upwind' or 'limited'. idz_c, idz_f, rz: 1-D, in c's dtype. fluid: 1 in the fluid
    cells and 0 in the solid ones, shaped like c with its ghosts filled (the walls' as 1).

    cut: the axis along which the domain is cut into slabs, 0 or 1 (None: the periodic
    images are in the field itself). The limited scheme then takes the cells two away
    across the cut from `far`, and their fluid flags from `fluid_far`: shaped like c
    with two layers along that axis, what lies below the slab and what lies above.

    update, with dt a 0-D tensor of c's dtype on the device: 1 writes c + dt rhs, an Euler
    step; 2 writes (out + c + dt rhs) / 2, the second half of Heun's step when c is the
    result of the first and out still holds the start.

    Returns False if the kernel cannot run."""
    reach = scheme == 'limited' and cut is not None
    if reach and (far is None or (fluid is not None and fluid_far is None)):
        return False
    optional = [t for t in (nut, fluid) if t is not None]
    optional += [t for t in (far, fluid_far) if reach and t is not None]
    if not (available(c, u, v, w, out, *optional) and tuple(out.shape) == (nx, ny, nz)):
        return False
    if update and not (torch.is_tensor(dt) and dt.is_cuda and dt.dtype == c.dtype):
        return False
    bj, bk = _tile(c)
    pn, pf = (nut if nut is not None else c), (fluid if fluid is not None else c)
    pq, pg = (far if reach else c), (fluid_far if reach and fluid is not None else c)
    return _launch(_scalar_rhs_kernel, _grid(nx, ny, nz, bj, bk), c, u, v, w, out, pn, pf,
                   idz_f, idz_c, rz,
                   c.stride(0), c.stride(1), u.stride(0), u.stride(1), v.stride(0), v.stride(1),
                   w.stride(0), w.stride(1), out.stride(0), out.stride(1),
                   pn.stride(0), pn.stride(1), pf.stride(0), pf.stride(1), nx, ny, nz,
                   _constants((1.0 / dx, 1.0 / dy, alpha, 0.5 / sc_t), c),
                   pq, pg, pq.stride(0), pq.stride(1), pg.stride(0), pg.stride(1),
                   dt if update else c, BJ=bj, BK=bk,
                   SCHEME=('central', 'upwind', 'limited').index(scheme),
                   HAS_NUT=nut is not None, HAS_SOLID=fluid is not None,
                   CUT=cut if reach else -1, UPDATE=update)


def buoyancy_(w, half, c, coef, nx, ny, nz) -> bool:
    """w += coef[0] (half + c[k] + c[k+1]) - coef[1] at the interior w nodes: the
    buoyancy of a scalar, `half` (nx, ny, nz-1) holding c[k] + c[k+1] of the level
    before. coef: two numbers on the device, in the fields' dtype. Returns False if the
    kernel cannot run."""
    if not (available(w, half, c) and coef.is_cuda and coef.dtype == w.dtype == c.dtype == half.dtype):
        return False
    bj, bk = _tile(w)
    return _launch(_buoyancy_kernel, _grid(nx, ny, nz - 1, bj, bk), w, half, c,
                   w.stride(0), w.stride(1), half.stride(0), half.stride(1), c.stride(0), c.stride(1),
                   nx, ny, nz, coef, BJ=bj, BK=bk)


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


def divergence_(u, v, w, out, nx, ny, nz, dx, dy, idz_f) -> bool:
    """out[:] = div u at the cell centres, out: (nx, ny, nz), any dtype (cast on store).
    idz_f: 1/dz_f in the fields' dtype. Returns False if the kernel cannot run."""
    if not (available(u, v, w, out) and tuple(out.shape) == (nx, ny, nz)):
        return False
    bj, bk = _tile(u)
    return _launch(_div_kernel, _grid(nx, ny, nz, bj, bk), u, v, w, out, idz_f,
                   u.stride(0), u.stride(1), v.stride(0), v.stride(1), w.stride(0), w.stride(1),
                   out.stride(0), out.stride(1), nx, ny, nz,
                   _constants((1.0 / dx, 1.0 / dy), u), BJ=bj, BK=bk)


def project_update_(u, v, w, phi, p, dt, nx, ny, nz, dx, dy, idz_c, shift=None) -> bool:
    """u <- u - grad phi (+ shift on u, a 0-D device tensor) on the interiors, and
    p <- p + phi / dt over the whole ghosted arrays (phi, p: (nx+2, ny+2, nz+2)).
    dt: 0-D device tensor. Returns False if the kernel cannot run."""
    if not (available(u, v, w, phi, p) and torch.is_tensor(dt) and dt.is_cuda
            and phi.shape == p.shape == (nx + 2, ny + 2, nz + 2)):
        return False
    bj, bk = _tile(u)
    return _launch(_project_update_kernel, (nx + 2, triton.cdiv(ny + 2, bj), triton.cdiv(nz + 2, bk)),
                   u, v, w, phi, p, dt, shift if shift is not None else dt, idz_c,
                   u.stride(0), u.stride(1), v.stride(0), v.stride(1), w.stride(0), w.stride(1),
                   phi.stride(0), phi.stride(1), p.stride(0), p.stride(1),
                   nx, ny, nz, _constants((1.0 / dx, 1.0 / dy), u),
                   BJ=bj, BK=bk, HAS_SHIFT=shift is not None)
