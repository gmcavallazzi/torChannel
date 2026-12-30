"""Large-eddy simulation: eddy-viscosity subgrid-scale (SGS) models.

The resolved momentum equation gains the divergence of the (deviatoric) SGS
stress, modelled as  tau_ij = 2 nu_t S_ij :

    du_i/dt = ... + d/dx_j [ nu_t (du_i/dx_j + du_j/dx_i) ]

Both halves of the strain are kept. nu_t varies in space, so the transpose part
does NOT vanish by continuity the way it does for the constant molecular term.

Discretisation. nu_t lives at cell centres. Normal stresses are formed at cell
centres and shear stresses on cell edges, where the two velocity differences
that make up S_ij are naturally co-located, so the divergence telescopes and the
SGS term conserves momentum to round-off.

Walls. nu_t is linearly reflected across a no-slip wall, so its edge value ON
the wall is exactly zero: the wall stress stays purely molecular and every
wall-stress diagnostic in the solver keeps its meaning. This is wall-RESOLVED
LES -- there is no wall model, and dz+ ~ 1 at the wall is still required.

Time integration. The term is explicit (added to the AB2 right-hand side) and so
carries a viscous time-step limit, which compute_cfl_dt() applies.

Custom closures. ``SubgridModel.model`` is any callable ``f(g, d) -> nu_t``
where ``g[i][j] = du_i/dx_j`` are nine (nx, ny, nz) tensors and ``d`` the three
filter widths. Assigning a wrapped ``torch.nn.Module`` there is all it takes to
test a learned eddy viscosity a posteriori.
"""

import os

import numpy as np
import torch

from torchannel.parallel import fill_periodic


def velocity_gradient(u, v, w, nx, ny, nz, dx, dy, dz_c, dz_f):
    """All nine du_i/dx_j at the interior cell centres, as g[i][j].

    Diagonal entries are the same face differences as the divergence, so
    g00 + g11 + g22 equals compute_divergence exactly. Ghosts must be current.
    """
    X, Y, Z = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)

    # Cell-centred velocities, keeping the ghosts of the other two directions.
    uc = 0.5 * (u[0:nx] + u[1:nx + 1])                  # (nx, ny+2, nz+2)
    vc = 0.5 * (v[:, 0:ny] + v[:, 1:ny + 1])            # (nx+2, ny, nz+2)
    wc = 0.5 * (w[:, :, 0:nz] + w[:, :, 1:nz + 1])      # (nx+2, ny+2, nz)

    def ddz(f):
        # Mean of the two face gradients; exact wall gradient via the ghosts.
        s = (f[:, :, 1:] - f[:, :, :-1]) / dz_c
        return 0.5 * (s[:, :, 1:] + s[:, :, :-1])

    g00 = (u[1:nx + 1, Y, Z] - u[0:nx, Y, Z]) / dx
    g01 = (uc[:, 2:, Z] - uc[:, :-2, Z]) / (2.0 * dy)
    g02 = ddz(uc[:, Y, :])
    g10 = (vc[2:, :, Z] - vc[:-2, :, Z]) / (2.0 * dx)
    g11 = (v[X, 1:ny + 1, Z] - v[X, 0:ny, Z]) / dy
    g12 = ddz(vc[X, :, :])
    g20 = (wc[2:, Y, :] - wc[:-2, Y, :]) / (2.0 * dx)
    g21 = (wc[X, 2:, :] - wc[X, :-2, :]) / (2.0 * dy)
    g22 = (w[X, Y, 1:nz + 1] - w[X, Y, 0:nz]) / dz_f
    return ((g00, g01, g02), (g10, g11, g12), (g20, g21, g22))


def _strain_sq(g):
    """S_ij S_ij."""
    return (g[0][0] ** 2 + g[1][1] ** 2 + g[2][2] ** 2
            + 0.5 * ((g[0][1] + g[1][0]) ** 2
                     + (g[0][2] + g[2][0]) ** 2
                     + (g[1][2] + g[2][1]) ** 2))


def smagorinsky(g, d, c):
    """(c Delta)^2 |S|. Undamped, hence O(1) wrong at a wall: a baseline only."""
    delta2 = (d[0] * d[1] * d[2]) ** (2.0 / 3.0)
    return c * c * delta2 * torch.sqrt(2.0 * _strain_sq(g))


def wale(g, d, c):
    """Nicoud & Ducros (1999). nu_t ~ z^3 at a wall, zero in pure shear."""
    delta2 = (d[0] * d[1] * d[2]) ** (2.0 / 3.0)
    # g2 = g.g ; Sd = sym(g2) - tr(g2)/3 I
    g2 = [[g[i][0] * g[0][j] + g[i][1] * g[1][j] + g[i][2] * g[2][j]
           for j in range(3)] for i in range(3)]
    tr = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0
    sd2 = ((g2[0][0] - tr) ** 2 + (g2[1][1] - tr) ** 2 + (g2[2][2] - tr) ** 2
           + 0.5 * ((g2[0][1] + g2[1][0]) ** 2
                    + (g2[0][2] + g2[2][0]) ** 2
                    + (g2[1][2] + g2[2][1]) ** 2))
    s2 = _strain_sq(g)
    # 1e-30 only guards 0/0 in quiescent fluid; representable in fp32.
    return c * c * delta2 * sd2 ** 1.5 / (s2 ** 2.5 + sd2 ** 1.25 + 1e-30)


def vreman(g, d, c):
    """Vreman (2004). Vanishes in pure shear; uses the anisotropic cell sizes
    directly rather than a single Delta. c ~ 2.5 Cs^2."""
    b = [[sum(d[m] ** 2 * g[i][m] * g[j][m] for m in range(3))
          for j in range(3)] for i in range(3)]
    bb = (b[0][0] * b[1][1] - b[0][1] ** 2
          + b[0][0] * b[2][2] - b[0][2] ** 2
          + b[1][1] * b[2][2] - b[1][2] ** 2)
    aa = sum(g[i][j] ** 2 for i in range(3) for j in range(3))
    # bb is non-negative analytically; round-off can make it slightly negative.
    return c * torch.sqrt(torch.clamp(bb, min=0.0) / (aa + 1e-30))


MODELS = {
    # name: (function, default coefficient)
    "smagorinsky": (smagorinsky, 0.1),
    "wale": (wale, 0.325),
    "vreman": (vreman, 0.07),
}


def _sgs_terms(u, v, w, nut, open_xy, open_xz, open_yz, nx, ny, nz, idx, idy, idz_c, idz_f):
    """sgs_rhs with the reciprocal spacings (idx, idy floats; idz_c, idz_f tensors)."""
    X, Y, Z = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)
    FX, FY = slice(0, nx + 1), slice(0, ny + 1)        # the faces 0..n of an edge axis

    # Normal stresses at cell centres (one periodic ghost cell past the seam).
    t11 = 2.0 * nut[1:nx + 2, Y, Z] * (u[1:nx + 2, Y, Z] - u[0:nx + 1, Y, Z]) * idx
    t22 = 2.0 * nut[X, 1:ny + 2, Z] * (v[X, 1:ny + 2, Z] - v[X, 0:ny + 1, Z]) * idy
    t33 = 2.0 * nut[X, Y, Z] * (w[X, Y, 1:nz + 1] - w[X, Y, 0:nz]) * idz_f

    # Shear stresses on edges. Index e of an edge axis is the face between cells
    # e and e+1, e = 0..n. The edge viscosity is the mean of the four cells around it.
    nx_ = 0.5 * (nut[:-1] + nut[1:])                       # x-faces 0..nx
    n12 = 0.5 * (nx_[:, :-1, Z] + nx_[:, 1:, Z]) * open_xy
    t12 = n12 * ((u[FX, 1:, Z] - u[FX, :-1, Z]) * idy + (v[1:, FY, Z] - v[:-1, FY, Z]) * idx)
    n13 = 0.5 * (nx_[:, Y, :-1] + nx_[:, Y, 1:]) * open_xz
    t13 = n13 * ((u[FX, Y, 1:] - u[FX, Y, :-1]) * idz_c + (w[1:, Y, :] - w[:-1, Y, :]) * idx)
    ny_ = 0.5 * (nut[X, :-1] + nut[X, 1:])                 # y-faces 0..ny
    n23 = 0.5 * (ny_[:, :, :-1] + ny_[:, :, 1:]) * open_yz
    t23 = n23 * ((v[X, FY, 1:] - v[X, FY, :-1]) * idz_c + (w[X, 1:, :] - w[X, :-1, :]) * idy)

    rhs_u = ((t11[1:] - t11[:-1]) * idx
             + (t12[1:, 1:] - t12[1:, :-1]) * idy
             + (t13[1:, :, 1:] - t13[1:, :, :-1]) * idz_f)
    rhs_v = ((t12[1:, 1:] - t12[:-1, 1:]) * idx
             + (t22[:, 1:] - t22[:, :-1]) * idy
             + (t23[:, 1:, 1:] - t23[:, 1:, :-1]) * idz_f)
    rhs_w = ((t13[1:, :, 1:nz] - t13[:-1, :, 1:nz]) * idx
             + (t23[:, 1:, 1:nz] - t23[:, :-1, 1:nz]) * idy
             + (t33[:, :, 1:] - t33[:, :, :-1]) * idz_c[1:nz])
    return rhs_u, rhs_v, rhs_w, t13


def _sgs_add(ru, rv, rw, u, v, w, nut, open_xy, open_xz, open_yz,
             nx, ny, nz, idx, idy, idz_c, idz_f):
    """Add the SGS force to the interiors of ru, rv, rw in place; returns t13."""
    fu, fv, fw, t13 = _sgs_terms(u, v, w, nut, open_xy, open_xz, open_yz,
                                 nx, ny, nz, idx, idy, idz_c, idz_f)
    ru[1:nx + 1, 1:ny + 1, 1:nz + 1] += fu
    rv[1:nx + 1, 1:ny + 1, 1:nz + 1] += fv
    rw[1:nx + 1, 1:ny + 1, 1:nz] += fw
    return t13


def sgs_rhs(u, v, w, nut, open_xy, open_xz, open_yz,
            nx, ny, nz, dx, dy, dz_c, dz_f, out=None):
    """Divergence of tau_ij = nu_t (du_i/dx_j + du_j/dx_i) on the staggered nodes.

    nut is ghosted, (nx+2, ny+2, nz+2). open_* are 0/1 edge masks (or the float
    1.0) that zero nu_t on edges touching an obstacle, which is the same
    statement as the reflection at the channel walls.

    Returns (rhs_u, rhs_v, rhs_w, t13): the first three on the interior nodes
    [1:nx+1, 1:ny+1, 1:nz+1] (w: [..., 1:nz]), t13 on z-faces for statistics.
    With out = (rhs_u, rhs_v, rhs_w), full ghosted arrays, the three are added to
    their interiors instead, in place (one pass fewer over each), and returned.

    The spacings enter as reciprocals formed HERE, outside the compiled code. In
    fp64 on the GB10 a division is a long instruction sequence at 1/64 rate, and
    Inductor fuses a 1/dz computed inside into every element of the 3-D kernel:
    116 -> 89 ms at 576 x 432 x 230 (with the add folded in, from 135).
    """
    r = (1.0 / dx, 1.0 / dy, 1.0 / dz_c, 1.0 / dz_f)
    if out is None:
        return _sgs_terms(u, v, w, nut, open_xy, open_xz, open_yz, nx, ny, nz, *r)
    t13 = _sgs_add(*out, u, v, w, nut, open_xy, open_xz, open_yz, nx, ny, nz, *r)
    return (*out, t13)


# Same opt-in torch.compile layer as operators.py.
if os.environ.get("TORCHANNEL_COMPILE", "0") == "1":
    velocity_gradient = torch.compile(velocity_gradient)
    _sgs_terms = torch.compile(_sgs_terms)
    _sgs_add = torch.compile(_sgs_add)
    MODELS = {k: (torch.compile(f), c) for k, (f, c) in MODELS.items()}


class SubgridModel:
    """Owns nu_t and adds the SGS term to the explicit momentum RHS."""

    def __init__(self, cfg, nx, ny, nz, dx, dy, dz_c, dz_f, nu,
                 top_wall_bc_type, obstacles=None, slabs=None):
        self.slabs = slabs          # several processes: nx, ny are the slab's
        name = str(cfg.get("model", "wale")).lower()
        if name not in MODELS:
            raise ValueError(f"Unknown les.model: {name!r}. Choose from {sorted(MODELS)}")
        fn, default = MODELS[name]
        self.name = name
        self.coefficient = float(cfg.get("coefficient", default))
        self.model = lambda g, d: fn(g, d, self.coefficient)

        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx, self.dy, self.dz_c, self.dz_f = dx, dy, dz_c, dz_f
        self.nu = nu
        self.top_wall_bc_type = top_wall_bc_type
        # nu_t is a model coefficient: evaluated in fp32 whatever the field dtype.
        # On the GB10 fp64 runs at 1/64 of fp32 and the WALE/Vreman algebra is
        # flop-bound there: 376 ms -> 12 ms per step at 576x432x230, nu_t within
        # 1e-6. The stress divergence (sgs_rhs) stays in the field dtype.
        self.model_dtype = getattr(torch, str(cfg.get("model_dtype", "float32")))
        self.widths = (dx, dy, dz_f.view(1, 1, -1).to(self.model_dtype))
        self._dz_c_m = dz_c.to(self.model_dtype)
        self._dz_f_m = dz_f.to(self.model_dtype)
        self.nu_t = torch.zeros(nx + 2, ny + 2, nz + 2, dtype=dz_f.dtype, device=dz_f.device)

        self.solid = None
        self._open = (1.0, 1.0, 1.0)
        if obstacles is not None:
            self.solid = obstacles.solid
            self._open = tuple(m.to(dz_f.dtype) for m in obstacles.open_edges())

        acc = dict(dtype=torch.float64, device=dz_f.device)
        self.n_samples = 0
        self.nut_sum = torch.zeros(nz, **acc)
        self.t13_sum = torch.zeros(nz + 1, **acc)
        self._t13 = None
        print(f"LES: {name} (coefficient {self.coefficient}), wall-resolved, "
              f"explicit SGS term, nu_t in {str(self.model_dtype).replace('torch.', '')}", flush=True)

    def update(self, u, v, w):
        """Recompute nu_t from the current velocity (ghosts must be current)."""
        md = self.model_dtype
        g = velocity_gradient(u.to(md), v.to(md), w.to(md), self.nx, self.ny, self.nz,
                              self.dx, self.dy, self._dz_c_m, self._dz_f_m)
        nut = self.model(g, self.widths)
        if self.solid is not None:
            nut = nut.masked_fill(self.solid, 0.0)
        n = self.nu_t
        n[1:-1, 1:-1, 1:-1] = nut
        fill_periodic(self.slabs, n)
        # Odd reflection: exactly zero ON a no-slip wall. Even at a free-slip lid.
        n[:, :, 0] = -n[:, :, 1]
        n[:, :, -1] = n[:, :, -2] if self.top_wall_bc_type == 'neumann' else -n[:, :, -2]

    def add_rhs(self, u, v, w, rhs_u, rhs_v, rhs_w, update=True):
        """Update nu_t and add the SGS force to the explicit RHS, in place.
        update=False when nu_t is already that of this velocity (the scalar asked first)."""
        if update:
            self.update(u, v, w)
        nx, ny, nz = self.nx, self.ny, self.nz
        *_, self._t13 = sgs_rhs(u, v, w, self.nu_t, *self._open, nx, ny, nz,
                                self.dx, self.dy, self.dz_c, self.dz_f,
                                out=(rhs_u, rhs_v, rhs_w))

    def diffusive_dt(self, safety=0.5):
        """Largest stable dt for the explicit viscous terms.

        AB2 is stable on the negative real axis down to -1, and the discrete
        Laplacian's largest eigenvalue is 4 sum(1/d^2). Molecular z-diffusion is
        implicit and so does not enter.
        """
        rh = 1.0 / self.dx ** 2 + 1.0 / self.dy ** 2
        nut = self.nu_t[1:-1, 1:-1, 1:-1]
        rate = 4.0 * (nut * (rh + 1.0 / self.dz_f ** 2)).max().item() + 4.0 * self.nu * rh
        return safety / rate

    # -- statistics ---------------------------------------------------------

    def accumulate(self):
        """Sample plane-mean nu_t and SGS shear stress from the latest step.

        Without the SGS part the resolved <u'w'> does not close the total-stress
        balance, so a correct LES would look like one with a momentum leak.
        """
        if self._t13 is None:
            return
        self.nut_sum += self.nu_t[1:-1, 1:-1, 1:-1].mean(dim=(0, 1)).to(torch.float64)
        self.t13_sum += self._t13[1:].mean(dim=(0, 1)).to(torch.float64)
        self.n_samples += 1

    def save(self, path, z_c, z_f):
        n = max(self.n_samples, 1)
        np.savez(path, n_samples=self.n_samples, model=self.name,
                 coefficient=self.coefficient, nu=self.nu,
                 z_c=z_c[1:-1].cpu().numpy(), z_f=z_f.cpu().numpy(),
                 nu_t=(self.nut_sum / n).cpu().numpy(),
                 tau_sgs_xz=(self.t13_sum / n).cpu().numpy())

    def load(self, path):
        with np.load(path) as d:
            n = int(d["n_samples"])
            if d["nu_t"].shape[0] != self.nz:
                raise ValueError(f"{path}: nz={d['nu_t'].shape[0]}, expected {self.nz}")
            dev = self.nut_sum.device
            self.nut_sum = torch.as_tensor(d["nu_t"] * n, device=dev)
            self.t13_sum = torch.as_tensor(d["tau_sgs_xz"] * n, device=dev)
        self.n_samples = n
