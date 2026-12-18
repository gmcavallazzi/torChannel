"""Time-and-space averaged statistics for flow over obstacles.

``TurbulenceStats`` averages over x-y planes, which is a Reynolds average only
when those planes are homogeneous. Between buildings they are not: the steady
spatial variation of the mean flow would be booked as turbulence. Here the TIME
mean is kept in 3-D and the momentum flux is split accordingly,

    <u w>  =  <u'w'>            Reynolds stress   (u' = u - ubar(x,y,z))
            + <u~ w~>           dispersive stress (u~ = ubar - <ubar>)

Conventions
    *_sup  superficial: averaged over the whole plane, solids counted as zero.
           These are the ones that close the momentum budget.
    U_int  intrinsic: averaged over the fluid only (= U_sup / phi).
    Normal stresses are taken at each component's own node, like TurbulenceStats.
    Everything linear in u or p (form drag, friction, viscous flux) is evaluated
    once from the time mean, so it costs nothing during the run.

The (nx, ny, nz) means are stored at the staggered nodes: u on x-faces (index i is
the face between cells i and i+1), v on y-faces, w on upper z-faces, p at centres.
"""

import numpy as np
import torch

_SUMS = ('U', 'V', 'W', 'P', 'uu', 'vv', 'ww', 'uw', 'forcing')


class ObstacleStats:

    def __init__(self, obstacles, nu):
        ob = self.ob = obstacles
        self.nu = nu
        self.n_samples = 0
        kw = dict(dtype=torch.float64, device=ob.device)
        shape = (ob.nx, ob.ny, ob.nz)
        self.sums = {k: torch.zeros(shape, **kw) for k in ('U', 'V', 'W', 'P')}
        self.sums.update({k: torch.zeros(ob.nz, **kw) for k in ('uu', 'vv')})
        self.sums.update({k: torch.zeros(ob.nz + 1, **kw) for k in ('ww', 'uw')})
        self.sums['forcing'] = torch.zeros((), **kw)

    def accumulate_statistics(self, u, v, w, p, forcing):
        nx, ny, nz = self.ob.nx, self.ob.ny, self.ob.nz
        X, Y, Z = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)
        s, pm = self.sums, lambda f: f.mean(dim=(0, 1)).to(torch.float64)
        ui, vi, wi = u[X, Y, Z], v[X, Y, Z], w[X, Y, Z]
        s['U'] += ui
        s['V'] += vi
        s['W'] += wi
        s['P'] += p[X, Y, Z]
        s['uu'] += pm(ui * ui)
        s['vv'] += pm(vi * vi)
        s['ww'][1:] += pm(wi * wi)
        # At the (x-face, z-face) edge: exactly the flux the momentum equation uses.
        s['uw'] += pm(0.5 * (u[X, Y, :-1] + u[X, Y, 1:]) * 0.5 * (w[X, Y] + w[2:nx + 2, Y]))
        s['forcing'] += forcing
        self.n_samples += 1

    # -- results ------------------------------------------------------------

    def finalize(self):
        if self.n_samples == 0:
            raise RuntimeError("no samples accumulated")
        ob, n, nz = self.ob, self.n_samples, self.ob.nz
        m = {k: t / n for k, t in self.sums.items()}
        U, V, W, P = m['U'], m['V'], m['W'], m['P']
        pm = lambda f: f.mean(dim=(0, 1))
        phi = 1.0 - ob.solid.double().mean(dim=(0, 1))
        phi_f = torch.ones(nz + 1, dtype=torch.float64, device=ob.device)
        phi_f[1:nz] = 1.0 - ob.solid_w.double().mean(dim=(0, 1))

        # Pad the mean back to z-faces: U=0 on the ground (odd ghost), lid by BC.
        top = U[:, :, -1:] if ob.top_wall_bc_type == 'neumann' else -U[:, :, -1:]
        Ug = torch.cat([-U[:, :, :1], U, top], dim=2)
        Wg = torch.cat([torch.zeros_like(W[:, :, :1]), W], dim=2)      # faces 0..nz
        Ue = 0.5 * (Ug[:, :, :-1] + Ug[:, :, 1:])
        We = 0.5 * (Wg + Wg.roll(-1, 0))
        UWe = pm(Ue * We)

        def split(total, F, frac):
            """(Reynolds, dispersive) parts of a superficial second moment."""
            mean, sq = pm(F), pm(F * F)
            return total - sq, sq - mean ** 2 / frac.clamp(min=1e-12)

        uu_r, uu_d = split(m['uu'], U, phi)
        vv_r, vv_d = split(m['vv'], V, phi)
        ww_r, ww_d = split(m['ww'], Wg, phi_f)

        # Viscous flux through z-faces, fluid-fluid links only: the flux into a
        # roof is friction and is counted there.
        solid = ob.solid_u
        link = torch.ones(ob.nx, ob.ny, nz + 1, dtype=torch.float64, device=ob.device)
        link[:, :, 1:nz] = (~(solid[:, :, :-1] | solid[:, :, 1:])).double()
        link[:, :, 0] = (~solid[:, :, 0]).double()
        visc = self.nu * pm((Ug[:, :, 1:] - Ug[:, :, :-1]) * link) / ob.dz_c

        area = ob.Lx * ob.Ly
        ghost = torch.nn.functional.pad(P, (1, 1, 1, 1, 1, 1))
        ghost[-1] = ghost[1]
        full_u = torch.nn.functional.pad(U, (1, 1, 1, 1, 1, 0))
        form = ob.form_drag_profile(ghost) / area
        fric = ob.friction_drag_profile(full_u, self.nu) / area
        f = m['forcing']

        ground = float(visc[0])
        total = float(f) * ob.fluid_volume_u / area
        out = dict(
            n_samples=n, nu=self.nu, forcing=float(f), u_tau=np.sqrt(max(total, 0.0)),
            h_max=ob.h_max, plan_density=ob.plan_density,
            frontal_density=ob.frontal_density, Lx=ob.Lx, Ly=ob.Ly, Lz=ob.Lz,
            z_c=ob.z_c[1:-1], z_f=ob.z_f, dz_f=ob.dz_f, phi=phi,
            phi_u=1.0 - solid.double().mean(dim=(0, 1)),
            U_sup=pm(U), U_int=pm(U) / phi.clamp(min=1e-12),
            uu_reynolds=uu_r, vv_reynolds=vv_r, ww_reynolds=ww_r, uw_reynolds=m['uw'] - UWe,
            uu_dispersive=uu_d, vv_dispersive=vv_d, ww_dispersive=ww_d,
            # superficial <W> is zero by continuity, so <U~W~> is just <UW>
            uw_dispersive=UWe, tau_viscous=visc,
            form_drag=form, friction_drag=fric,        # per unit plan area, per level
            drag_form=float(form.sum()), drag_friction=float(fric.sum()),
            drag_ground=ground, drag_total=total,
            U=U, V=V, W=W, P=P, solid=ob.solid)
        return {k: (t.cpu().numpy() if torch.is_tensor(t) else t) for k, t in out.items()}

    def save_statistics(self, path):
        r = self.finalize()
        np.savez_compressed(path, **r)
        T = r['drag_total']
        closed = r['drag_form'] + r['drag_friction'] + r['drag_ground']
        # a flow at rest has no drag: no shares to print
        pct = (lambda x: f"{100 * x / T:.1f}%") if T != 0 else (lambda x: 'n/a')
        print(f"Obstacle statistics ({self.n_samples} samples) saved to {path}\n"
              f"  u_tau = {r['u_tau']:.5f}; share of the total drag: form "
              f"{pct(r['drag_form'])}, obstacle friction {pct(r['drag_friction'])}, "
              f"ground {pct(r['drag_ground'])} (sum {pct(closed)})", flush=True)

    # -- restart ------------------------------------------------------------

    def save_state(self, path):
        np.savez(path, n_samples=self.n_samples,
                 **{k: t.cpu().numpy() for k, t in self.sums.items()})

    def load_state(self, path):
        with np.load(path) as d:
            for k in _SUMS:
                if k not in d or d[k].shape != tuple(self.sums[k].shape):
                    raise ValueError(f"{path} does not match this grid (field {k!r})")
                self.sums[k] = torch.as_tensor(d[k], device=self.ob.device)
            self.n_samples = int(d['n_samples'])
        print(f"  Loaded obstacle statistics: {self.n_samples} samples", flush=True)
