"""A passive scalar at the cell centres.

    dc/dt = -div(u c) + alpha lap(c),    alpha = nu / Sc

Second-order central fluxes on the staggered grid: each face carries the mean of
the two cells it separates times its own velocity, so the volume integral of c
changes only by what crosses the walls. Advection and ALL the diffusion are
explicit and advance with AB2 (Euler on the first step); `diffusive_dt` is the
limit that the explicit z-diffusion puts on the time step.

Periodic in x and y. At each wall either the value or the gradient dc/dz is
given, through the ghost cell.

With `buoyancy` the scalar acts on the flow (Boussinesq): the vertical momentum
gets the acceleration buoyancy * (c - reference), as g * beta * (T - T_ref) for a
temperature. The scalar is advanced before the velocity, so the force can be taken
at the middle of the step, from c^n and c^{n+1}, with no history. It sits at the
w nodes as the mean of the two cells, the same mean that the advective flux
carries: a profile c(z) is then balanced by the pressure exactly and leaves a
fluid at rest at rest.

With obstacles nothing crosses a face of a solid cell: the fluxes there are cut,
which is a zero-gradient condition on every building surface, and the scalar
stays zero inside the solids.

With LES the diffusivity at each face gains nu_t / Sc_t, nu_t being the mean of
the two cells.

Sources act on the cells whose centres lie in a box [x0, x1, y0, y1, z0, z1]:
`rate` adds to dc/dt, `relax` pulls c towards a value over the time tau (tau = 0
holds it there: a held concentration, or a zone that removes the scalar before it
comes back through a periodic side). `wall` holds the bottom wall at a value over
the rectangle [x0, x1, y0, y1], whatever `bottom` says elsewhere.

Statistics (`accumulate`, when the flow's are sampled): the mean and the mean square
of c, as 3-D fields with obstacles and as profiles otherwise, and the plane means
of the three advective fluxes, formed at the faces as the transport does. They are
totals: the part carried by the mean flow is still in them.

So far: AB2 only, with or without obstacles and LES (no canopy yet).

Config::

    scalar:
      enabled: true
      Sc: 1.0                                   # nu / alpha
      Sc_t: 0.9                                 # nu_t / eddy diffusivity (LES only)
      initial: 0.0                              # uniform starting value
      bottom: {type: dirichlet, value: 1.0}     # dirichlet (value) | neumann (dc/dz)
      top:    {type: neumann, value: 0.0}       # the default at both walls
      buoyancy: 0.0                             # acceleration along z per unit of c
      reference: 0.0                            # the c that feels no buoyancy
      sources:
        - {type: rate,  box: [0, 1, 0, 1, 0, 0.5], rate: 2.0}
        - {type: relax, box: [3, 4, 0, 1, 0, 2], value: 0.0, tau: 0.05}
        - {type: wall,  box: [1, 2, 0, 1], value: 1.0}
"""

import math

import numpy as np
import torch


class Scalar:

    def __init__(self, cfg, nx, ny, nz, dx, dy, z_c, dz_c, dz_f, nu, device,
                 dtype=torch.float64, solid=None):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx, self.dy = dx, dy
        self.alpha = nu / float(cfg.get('Sc', 1.0))
        self._isct = 1.0 / float(cfg.get('Sc_t', 0.9))
        self.bc = []
        for side in ('bottom', 'top'):
            wall = cfg.get(side, {})
            kind = wall.get('type', 'neumann')
            if kind not in ('dirichlet', 'neumann'):
                raise ValueError(f"Unknown scalar.{side}.type: {kind!r} (dirichlet or neumann)")
            self.bc.append((kind, float(wall.get('value', 0.0))))

        # reciprocal spacings in the compute dtype: the kernels only multiply
        self._idx, self._idy = 1.0 / dx, 1.0 / dy
        self._idz_c = (1.0 / dz_c).to(dtype).view(1, 1, -1)     # nz+1 faces, walls included
        self._idz_f = (1.0 / dz_f).to(dtype).view(1, 1, -1)     # nz cells
        self._rate = 4.0 * (1.0 / dx ** 2 + 1.0 / dy ** 2 + self._idz_f ** 2)   # per unit diffusivity
        self._dz_ghost = (float(dz_c[0]), float(dz_c[-1]))      # ghost centre to first centre
        self._vol = (dx * dy * dz_f).to(torch.float64).view(1, 1, -1)

        self.c = torch.full((nx + 2, ny + 2, nz + 2), float(cfg.get('initial', 0.0)),
                            device=device, dtype=dtype)
        self._rhs_prev = None       # AB2 history
        self._open = None           # per direction: 1 on the faces between two fluid cells
        self._fluid = None          # 1 in the fluid cells
        if solid is not None:
            self._open = tuple(m.to(dtype) for m in self._open_faces(~solid))
            self._fluid = (~solid).to(dtype)
            self.c[1:-1, 1:-1, 1:-1].masked_fill_(solid, 0.0)
        self._read_sources(cfg.get('sources') or [], z_c)
        self.apply_bc()

        acc = dict(dtype=torch.float64, device=device)
        field = (nz,) if solid is None else (nx, ny, nz)
        self.n_samples = 0
        self.sums = {'C': torch.zeros(field, **acc), 'CC': torch.zeros(field, **acc),
                     'uc': torch.zeros(nz, **acc), 'vc': torch.zeros(nz, **acc),
                     'wc': torch.zeros(nz + 1, **acc)}

        # dt * buoyancy * (c - reference) at the interior w nodes, mid-step; None if passive
        self.buoyancy = float(cfg.get('buoyancy', 0.0))
        self.reference = float(cfg.get('reference', 0.0))
        self.force_w = None
        if self.buoyancy != 0.0:
            self.force_w = torch.zeros(nx, ny, nz - 1, device=device, dtype=dtype)

    def _read_sources(self, sources, z_c):
        """Each source as the index ranges of its cells: (slices, number[, tau])."""
        centres = ((torch.arange(self.nx, dtype=torch.float64) + 0.5) * self.dx,
                   (torch.arange(self.ny, dtype=torch.float64) + 0.5) * self.dy,
                   z_c[1:-1].to(torch.float64).cpu())
        self._rates, self._relax, self._patches = [], [], []
        for n, src in enumerate(sources):
            kind, box = src.get('type'), [float(b) for b in src.get('box', [])]
            if kind not in ('rate', 'relax', 'wall') or len(box) != (4 if kind == 'wall' else 6):
                raise ValueError(f"scalar.sources[{n}]: type rate or relax with box [x0, x1, y0, y1, "
                                 f"z0, z1], or type wall with box [x0, x1, y0, y1]")
            cells = []
            for x, lo, hi in zip(centres, box[0::2], box[1::2]):
                inside = ((x >= lo) & (x < hi)).nonzero().flatten()
                if len(inside) == 0:
                    raise ValueError(f"scalar.sources[{n}]: no cell centre inside the box {box}")
                cells.append(slice(int(inside[0]), int(inside[-1]) + 1))
            if kind == 'rate':
                self._rates.append((tuple(cells), float(src['rate'])))
            elif kind == 'relax':
                self._relax.append((tuple(cells), float(src['value']), float(src.get('tau', 0.0))))
            else:       # interior indices of c, which has a ghost layer
                self._patches.append((tuple(slice(s.start + 1, s.stop + 1) for s in cells),
                                      float(src['value'])))

    @staticmethod
    def _open_faces(fluid):
        """Faces a flux may cross, shaped like the fluxes of `rhs`: both cells fluid
        (cyclic in x and y), and at the two walls the cell next to the wall."""
        ox = torch.cat([fluid[-1:] & fluid[:1], fluid[:-1] & fluid[1:], fluid[-1:] & fluid[:1]], dim=0)
        side = fluid[:, -1:] & fluid[:, :1]
        oy = torch.cat([side, fluid[:, :-1] & fluid[:, 1:], side], dim=1)
        oz = torch.cat([fluid[:, :, :1], fluid[:, :, :-1] & fluid[:, :, 1:], fluid[:, :, -1:]], dim=2)
        return ox, oy, oz

    def apply_bc(self):
        """Ghost cells: periodic in x and y, value or gradient at the two walls."""
        c = self.c
        c[0] = c[-2];        c[-1] = c[1]
        c[:, 0] = c[:, -2];  c[:, -1] = c[:, 1]
        (kind_b, val_b), (kind_t, val_t) = self.bc
        if kind_b == 'dirichlet':
            c[:, :, 0] = 2.0 * val_b - c[:, :, 1]
        else:
            c[:, :, 0] = c[:, :, 1] - val_b * self._dz_ghost[0]
        if kind_t == 'dirichlet':
            c[:, :, -1] = 2.0 * val_t - c[:, :, -2]
        else:
            c[:, :, -1] = c[:, :, -2] + val_t * self._dz_ghost[1]
        for (i, j), value in self._patches:
            c[i, j, 0] = 2.0 * value - c[i, j, 1]

    def rhs(self, u, v, w, nut=None):
        """-div(u c) + div((alpha + nut / Sc_t) grad c) at the cell centres; the ghosts
        of c, and of nut if given, must be current."""
        nx, ny, nz = self.nx, self.ny, self.nz
        c, a = self.c, self.alpha
        I, J, K = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)

        def diffusivity(lo, hi):
            return a if nut is None else a + (0.5 * self._isct) * (nut[lo] + nut[hi])

        # advective minus diffusive flux at every face of the interior cells
        lo, hi = (slice(None, -1), J, K), (slice(1, None), J, K)
        fx = 0.5 * (c[lo] + c[hi]) * u[:, J, K] - diffusivity(lo, hi) * self._idx * (c[hi] - c[lo])
        lo, hi = (I, slice(None, -1), K), (I, slice(1, None), K)
        fy = 0.5 * (c[lo] + c[hi]) * v[I, :, K] - diffusivity(lo, hi) * self._idy * (c[hi] - c[lo])
        lo, hi = (I, J, slice(None, -1)), (I, J, slice(1, None))
        fz = 0.5 * (c[lo] + c[hi]) * w[I, J, :] - diffusivity(lo, hi) * self._idz_c * (c[hi] - c[lo])
        if self._open is not None:
            fx, fy, fz = (f * m for f, m in zip((fx, fy, fz), self._open))
        rhs = ((fx[:-1] - fx[1:]) * self._idx + (fy[:, :-1] - fy[:, 1:]) * self._idy
               + (fz[:, :, :-1] - fz[:, :, 1:]) * self._idz_f)
        for cells, rate in self._rates:
            if self._fluid is None:
                rhs[cells] += rate
            else:
                rhs[cells].add_(self._fluid[cells], alpha=rate)
        return rhs

    def step(self, u, v, w, dt, nut=None):
        """c^{n+1} = c^n + dt (3/2 R^n - 1/2 R^{n-1}), with R from c^n and the velocity
        (and eddy viscosity) given."""
        rhs = self.rhs(u, v, w, nut)
        inner = self.c[1:-1, 1:-1, 1:-1]
        if self.force_w is not None:        # the two cells of each w node, at level n
            torch.add(inner[:, :, :-1], inner[:, :, 1:], out=self.force_w)
        if self._rhs_prev is None:
            inner.add_(rhs, alpha=dt)
        else:
            inner.add_(rhs, alpha=1.5 * dt).add_(self._rhs_prev, alpha=-0.5 * dt)
        self._rhs_prev = rhs
        for cells, value, tau in self._relax:       # exact over the step, c -> value
            q = 1.0 if tau <= 0.0 else -math.expm1(-dt / tau)
            if self._fluid is None:
                inner[cells].mul_(1.0 - q).add_(q * value)
            else:                                   # the solid cells stay at zero
                inner[cells].mul_(1.0 - q).add_(self._fluid[cells], alpha=q * value)
        self.apply_bc()
        if self.force_w is not None:        # ... plus level n+1: four values per node
            g = dt * self.buoyancy
            self.force_w.add_(inner[:, :, :-1]).add_(inner[:, :, 1:]).mul_(0.25 * g).sub_(g * self.reference)

    def diffusive_dt(self, nut=None, safety=0.5):
        """Largest stable dt of the explicit diffusion: AB2 is stable on the negative
        real axis down to -1, and the Laplacian's largest eigenvalue is 4 sum(1/d^2)."""
        if nut is None:
            return safety / (self.alpha * float(self._rate.max()))
        k = self.alpha + self._isct * nut[1:-1, 1:-1, 1:-1]
        return safety / float((k * self._rate).max())

    def total(self):
        """Volume integral of c."""
        return float((self.c[1:-1, 1:-1, 1:-1].to(torch.float64) * self._vol).sum())

    # -- statistics ---------------------------------------------------------

    def accumulate(self, u, v, w):
        nx, ny, nz = self.nx, self.ny, self.nz
        c, s = self.c, self.sums
        I, J, K = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)
        pm = lambda f: f.mean(dim=(0, 1)).to(torch.float64)
        inner = c[I, J, K]
        whole = (lambda f: f) if self._fluid is not None else pm
        s['C'] += whole(inner)
        s['CC'] += whole(inner * inner)
        fx = 0.5 * (inner + c[2:, J, K]) * u[I, J, K]           # each face once
        fy = 0.5 * (inner + c[I, 2:, K]) * v[I, J, K]
        fz = 0.5 * (c[I, J, :-1] + c[I, J, 1:]) * w[I, J, :]
        if self._open is not None:
            ox, oy, oz = self._open
            fx, fy, fz = fx * ox[1:], fy * oy[:, 1:], fz * oz
        s['uc'] += pm(fx)
        s['vc'] += pm(fy)
        s['wc'] += pm(fz)
        self.n_samples += 1

    def save_stats(self, path, z_c, z_f):
        """Means over the samples so far; with n_samples they restore the sums."""
        n = max(self.n_samples, 1)
        np.savez(path, n_samples=self.n_samples, z_c=z_c[1:-1].cpu().numpy(),
                 z_f=z_f.cpu().numpy(), **{k: (t / n).cpu().numpy() for k, t in self.sums.items()})

    def load_stats(self, path):
        with np.load(path) as d:
            n = int(d['n_samples'])
            for k, t in self.sums.items():
                if d[k].shape != tuple(t.shape):
                    raise ValueError(f"{path}: {k} has shape {d[k].shape}, expected {tuple(t.shape)}")
                t.copy_(torch.as_tensor(d[k] * n, device=t.device))
            self.n_samples = n

    def load(self, path):
        """Take c from a saved field file; False if the file has none."""
        with np.load(path) as data:
            if 'c' not in data:
                return False
            c = torch.tensor(data['c'], device=self.c.device).to(self.c.dtype)
        if c.shape != self.c.shape:
            raise ValueError(f"scalar in {path} has shape {tuple(c.shape)}, "
                             f"expected {tuple(self.c.shape)}")
        self.c.copy_(c)
        self._rhs_prev = None
        self.apply_bc()
        return True
