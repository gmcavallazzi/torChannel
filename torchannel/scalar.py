"""A passive scalar at the cell centres.

    dc/dt = -div(u c) + alpha lap(c),    alpha = nu / Sc

Second-order central fluxes on the staggered grid: each face carries the mean of
the two cells it separates times its own velocity, so the volume integral of c
changes only by what crosses the walls. Advection and ALL the diffusion are
explicit and advance with AB2 (Euler on the first step); `diffusive_dt` is the
limit that the explicit z-diffusion puts on the time step.

`scheme` chooses the advection. The central one is not bounded: where the grid
does not resolve the gradients, next to a source for one, it leaves grid-scale
oscillations and values outside the range of the data. The other two are:

    upwind   the face takes the value of the cell upstream. First order: it is the
             central scheme plus a diffusivity |u| d / 2 along each direction.
    limited  the upstream value plus a limited slope (MUSCL with the monotonized
             central limiter, van Leer 1977): second order where c is smooth,
             upwind at its extrema. The limiter has no division.

They are advanced by forward Euler steps with the velocity of the start of the
step, one for `upwind` and the mean of two for `limited` (Heun), which keep c
within its bounds while the Courant numbers of the three directions add up to
less than 1 (`upwind`) or 1/2 (`limited`); `time.CFL_target` is that sum. With
obstacles the slope vanishes in the cells that touch a solid.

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
      scheme: central                           # central | limited | upwind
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

from torchannel import stencils
from torchannel.parallel import fill_periodic


class Scalar:

    def __init__(self, cfg, nx, ny, nz, dx, dy, z_c, dz_c, dz_f, nu, device,
                 dtype=torch.float64, solid=None, solid_ghosted=None, slabs=None, whole=None):
        """With `slabs` on several processes nx, ny are those of this process's slab,
        `whole` = (nx, ny) of the domain, and solid_ghosted is the solid with one more
        layer of cells around it in x and y (Obstacles.solid_ghosted)."""
        self.nx, self.ny, self.nz = nx, ny, nz
        self.slabs = slabs
        self._cut = None if slabs is None or slabs.size == 1 else slabs.axis
        self._whole = (nx, ny) if whole is None else tuple(whole)
        self._origin = [0, 0]                       # of this slab, in cells of the domain
        if self._cut is not None:
            self._origin[self._cut] = slabs.part(self._whole[self._cut]).start
        self.dx, self.dy = dx, dy
        self.alpha = nu / float(cfg.get('Sc', 1.0))
        self._isct = 1.0 / float(cfg.get('Sc_t', 0.9))
        self.scheme = cfg.get('scheme', 'central')
        if self.scheme not in ('central', 'limited', 'upwind'):
            raise ValueError(f"Unknown scalar.scheme: {self.scheme!r} (central, limited or upwind)")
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
        # half a cell over the distance between its two neighbours: 1/4 on a uniform grid
        self._rz = (0.5 * dz_f / (dz_c[:-1] + dz_c[1:])).to(dtype).view(1, 1, -1)
        self._dz_ghost = (float(dz_c[0]), float(dz_c[-1]))      # ghost centre to first centre
        self._vol = (dx * dy * dz_f).to(torch.float64).view(1, 1, -1)

        self.c = torch.full((nx + 2, ny + 2, nz + 2), float(cfg.get('initial', 0.0)),
                            device=device, dtype=dtype)
        self._rhs_prev = None       # AB2 history
        self._buffers = [None, None]    # where the fused kernel writes the right-hand side
        self._fluid_ghosted = None      # the fluid cells in the shape of c, for that kernel
        self._open = None           # per direction: 1 on the faces between two fluid cells
        self._fluid = None          # 1 in the fluid cells
        self._smooth = None         # per direction: 1 in the cells with two fluid neighbours
        if solid is not None:
            if solid_ghosted is None:               # the whole domain: periodic images
                g = torch.cat([solid[-1:], solid, solid[:1]], dim=0)
                solid_ghosted = torch.cat([g[:, -1:], g, g[:, :1]], dim=1)
            fluid, g = ~solid, ~solid_ghosted       # g: with a layer more in x and y
            self._open = tuple(m.to(dtype) for m in self._open_faces(fluid, g))
            self._fluid = fluid.to(dtype)
            self._fluid_ghosted = torch.nn.functional.pad(g.to(dtype), (1, 1), value=1.0).contiguous()
            if self.scheme == 'limited':
                wall = torch.ones_like(fluid[:, :, :1])
                below, above = torch.cat([wall, fluid[:, :, :-1]], 2), torch.cat([fluid[:, :, 1:], wall], 2)
                self._smooth = tuple(m.to(dtype) for m in (
                    fluid & g[:-2, 1:-1] & g[2:, 1:-1],
                    fluid & g[1:-1, :-2] & g[1:-1, 2:], fluid & below & above))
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
        centres = ((torch.arange(self._whole[0], dtype=torch.float64) + 0.5) * self.dx,
                   (torch.arange(self._whole[1], dtype=torch.float64) + 0.5) * self.dy,
                   z_c[1:-1].to(torch.float64).cpu())
        mine = [(o, o + n) for o, n in zip(self._origin, (self.nx, self.ny))] + [(0, self.nz)]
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
            # the part of the box in this process's slab, in its own cells
            cells = [slice(max(s.start, lo) - lo, min(s.stop, hi) - lo) for s, (lo, hi) in zip(cells, mine)]
            if any(s.stop <= s.start for s in cells[:2]):
                continue
            if kind == 'rate':
                self._rates.append((tuple(cells), float(src['rate'])))
            elif kind == 'relax':
                self._relax.append((tuple(cells), float(src['value']), float(src.get('tau', 0.0))))
            else:       # interior indices of c, which has a ghost layer
                self._patches.append((tuple(slice(s.start + 1, s.stop + 1) for s in cells),
                                      float(src['value'])))

    @staticmethod
    def _open_faces(fluid, g):
        """Faces a flux may cross, shaped like the fluxes of `rhs`: both cells fluid
        (g is fluid with a layer more in x and y), and at the two walls the cell next
        to the wall."""
        ox = g[:-1, 1:-1] & g[1:, 1:-1]
        oy = g[1:-1, :-1] & g[1:-1, 1:]
        oz = torch.cat([fluid[:, :, :1], fluid[:, :, :-1] & fluid[:, :, 1:], fluid[:, :, -1:]], dim=2)
        return ox, oy, oz

    def apply_bc(self):
        """Ghost cells: periodic in x and y, value or gradient at the two walls."""
        c = self.c
        fill_periodic(self.slabs, c)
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

    def _face_values(self, u, v, w):
        """The scalar that each face carries, for the face velocities given."""
        nx, ny, nz = self.nx, self.ny, self.nz
        c = self.c
        I, J, K = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)
        lo = (c[:-1, J, K], c[I, :-1, K], c[I, J, :-1])
        hi = (c[1:, J, K], c[I, 1:, K], c[I, J, 1:])
        if self.scheme == 'central':
            return tuple(0.5 * (a + b) for a, b in zip(lo, hi))
        if self.scheme == 'upwind':
            return tuple(torch.where(q > 0, a, b) for q, a, b in zip((u, v, w), lo, hi))

        def half_slope(dm, dp, centred):
            """From a cell centre to its face: the smallest of the two one-sided
            differences and half the centred one, zero at an extremum."""
            size = torch.minimum(torch.minimum(dm.abs(), dp.abs()), centred.abs())
            return torch.where(dm * dp > 0, torch.copysign(size, dp), torch.zeros_like(size))

        d = [hi[n] - lo[n] for n in range(3)]           # differences across the faces
        dm, dp = (d[0][:-1], d[1][:, :-1], d[2][:, :, :-1]), (d[0][1:], d[1][:, 1:], d[2][:, :, 1:])
        weight = (0.25, 0.25, self._rz)
        h = [half_slope(dm[n], dp[n], weight[n] * (dm[n] + dp[n])) for n in range(3)]
        if self._smooth is not None:
            h = [s * m for s, m in zip(h, self._smooth)]
        # the slopes of the ghost cells: periodic in x and y, none beyond the walls
        hx = torch.cat([h[0][-1:], h[0], h[0][:1]], dim=0)       # the slopes one cell beyond:
        hy = torch.cat([h[1][:, -1:], h[1], h[1][:, :1]], dim=1)    # periodic images ...
        if self._cut is not None:                                   # ... or the neighbours' slopes
            self.slabs.halo(hx if self._cut == 0 else hy)
        hz = torch.nn.functional.pad(h[2], (1, 1))
        return (torch.where(u > 0, lo[0] + hx[:-1], hi[0] - hx[1:]),
                torch.where(v > 0, lo[1] + hy[:, :-1], hi[1] - hy[:, 1:]),
                torch.where(w > 0, lo[2] + hz[:, :, :-1], hi[2] - hz[:, :, 1:]))

    def rhs(self, u, v, w, nut=None):
        """-div(u c) + div((alpha + nut / Sc_t) grad c) at the cell centres; the ghosts
        of c, and of nut if given, must be current."""
        rhs = self._rhs_fused(u, v, w, nut)
        if rhs is None:
            rhs = self._rhs_eager(u, v, w, nut)
        for cells, rate in self._rates:
            if self._fluid is None:
                rhs[cells] += rate
            else:
                rhs[cells].add_(self._fluid[cells], alpha=rate)
        return rhs

    def _rhs_fused(self, u, v, w, nut):
        """One Triton kernel, into a buffer of its own; None if it cannot run. Two
        buffers alternate, so that the AB2 history is not overwritten."""
        c = self.c
        if not stencils.available(c, u, v, w):
            return None
        if self.scheme == 'limited' and self._cut is not None:
            return None     # the kernel takes the cells two away by wrapping the index
        n = 0 if self._rhs_prev is not self._buffers[0] else 1
        if self._buffers[n] is None:
            self._buffers[n] = torch.empty(self.nx, self.ny, self.nz, dtype=c.dtype, device=c.device)
        out = self._buffers[n]
        ok = stencils.scalar_rhs_(c, u, v, w, out, self.nx, self.ny, self.nz, self.dx, self.dy,
                                  self._idz_c.view(-1), self._idz_f.view(-1), self._rz.view(-1),
                                  self.alpha, 1.0 / self._isct, self.scheme,
                                  nut=nut, fluid=self._fluid_ghosted)
        return out if ok else None

    def _rhs_eager(self, u, v, w, nut):
        """The same in PyTorch operations: the CPU path and the reference of the kernel."""
        nx, ny, nz = self.nx, self.ny, self.nz
        c, a = self.c, self.alpha
        I, J, K = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)
        if nut is not None:
            nut = nut.to(c.dtype)       # the model's may be float32: no silent promotion

        def diffusivity(lo, hi):
            return a if nut is None else a + (0.5 * self._isct) * (nut[lo] + nut[hi])

        # advective minus diffusive flux at every face of the interior cells
        ux, vy = u[0:nx + 1, J, K], v[I, 0:ny + 1, K]         # the faces 0..n of each cell row
        cx, cy, cz = self._face_values(ux, vy, w[I, J, :])
        lo, hi = (slice(None, -1), J, K), (slice(1, None), J, K)
        fx = cx * ux - diffusivity(lo, hi) * self._idx * (c[hi] - c[lo])
        lo, hi = (I, slice(None, -1), K), (I, slice(1, None), K)
        fy = cy * vy - diffusivity(lo, hi) * self._idy * (c[hi] - c[lo])
        lo, hi = (I, J, slice(None, -1)), (I, J, slice(1, None))
        fz = cz * w[I, J, :] - diffusivity(lo, hi) * self._idz_c * (c[hi] - c[lo])
        if self._open is not None:
            fx, fy, fz = (f * m for f, m in zip((fx, fy, fz), self._open))
        return ((fx[:-1] - fx[1:]) * self._idx + (fy[:, :-1] - fy[:, 1:]) * self._idy
                + (fz[:, :, :-1] - fz[:, :, 1:]) * self._idz_f)

    def step(self, u, v, w, dt, nut=None):
        """One step with the velocity (and eddy viscosity) given, R being `rhs`:

            central   c^{n+1} = c^n + dt (3/2 R^n - 1/2 R^{n-1})        (AB2)
            upwind    c^{n+1} = c^n + dt R(c^n)                          (Euler)
            limited   c* = c^n + dt R(c^n),  c^{n+1} = (c^n + c* + dt R(c*)) / 2
        """
        inner = self.c[1:-1, 1:-1, 1:-1]
        if self.force_w is not None:        # the two cells of each w node, at level n
            torch.add(inner[:, :, :-1], inner[:, :, 1:], out=self.force_w)
        if self.scheme == 'central':
            rhs = self.rhs(u, v, w, nut)
            if self._rhs_prev is None:
                inner.add_(rhs, alpha=dt)
            else:
                inner.add_(rhs, alpha=1.5 * dt).add_(self._rhs_prev, alpha=-0.5 * dt)
            self._rhs_prev = rhs
        elif self.scheme == 'upwind':
            inner.add_(self.rhs(u, v, w, nut), alpha=dt)
        else:
            start = inner.clone()
            inner.add_(self.rhs(u, v, w, nut), alpha=dt)
            self.apply_bc()
            inner.add_(self.rhs(u, v, w, nut), alpha=dt).add_(start).mul_(0.5)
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
            c = torch.tensor(data['c'])
        if self._cut is not None:                   # the file holds the whole domain
            c = self.slabs.of_field(c, self._whole[self._cut])
        c = c.to(self.c.device).to(self.c.dtype)
        if c.shape != self.c.shape:
            raise ValueError(f"scalar in {path} has shape {tuple(c.shape)}, "
                             f"expected {tuple(self.c.shape)}")
        self.c.copy_(c)
        self._rhs_prev = None
        self.apply_bc()
        return True
