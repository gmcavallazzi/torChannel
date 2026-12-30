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
stays zero inside the solids. `surfaces` then says what the faces of the buildings
and the ground give the fluid: a held value, a flux or an exchange coefficient,
per building if need be (`surfaces.py`).

With LES the diffusivity at each face gains nu_t / Sc_t, nu_t being the mean of
the two cells.

Sources act on the cells whose centres lie in a box [x0, x1, y0, y1, z0, z1]:
`rate` adds to dc/dt, `relax` pulls c towards a value over the time tau (tau = 0
holds it there: a held concentration, or a zone that removes the scalar before it
comes back through a periodic side). `wall` holds the bottom wall at a value over
the rectangle [x0, x1, y0, y1], whatever `bottom` says elsewhere.

In a periodic box sources and surfaces that give more than they take raise c for
ever. `hold_mean` takes the net input out again, evenly over the fluid, after each
step: a shift of the whole field that restores the volume mean, of the starting
field (`true`) or the number given. `shift` is the last one.

Statistics (`accumulate`, when the flow's are sampled): the mean and the mean square
of c and the means of the three advective fluxes, formed at the faces as the
transport does: `uc` at the x-face on the high side of each cell, `vc` likewise in
y, `wc` at the z-faces, walls included. Profiles (plane means) without obstacles
and 3-D fields with them, where the plane mean would hide the part that the mean
flow carries between the buildings. They are totals: subtract the product of the
means, c taken at the face as the mean of its two cells, for the turbulent part.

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
      hold_mean: false                          # true, or the mean to keep: see below
      surfaces: []                              # see surfaces.py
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
from torchannel.surfaces import Surfaces


class Scalar:

    def __init__(self, cfg, nx, ny, nz, dx, dy, z_c, dz_c, dz_f, nu, device,
                 dtype=torch.float64, solid=None, solid_ghosted=None, slabs=None, whole=None,
                 labels=None, solid_far=None, masks=None, sun=None, leaves=None):
        """With `slabs` on several processes nx, ny are those of this process's slab,
        `whole` = (nx, ny) of the domain, solid_ghosted is the solid with one more
        layer of cells around it in x and y (Obstacles.solid_ghosted) and solid_far its
        two layers beyond that along the cut (Obstacles.solid_far). labels: an
        integer per column of the whole domain, for `surfaces` (Obstacles.labels).
        sun: where the sun is and which cells see it (Obstacles.sun), for them too.
        leaves: the Vegetation, for a scalar with a `vegetation` section.
        masks: a dict that the scalars of one flow share, where the fields made from
        the solid are kept: they are the same for all, and as large as the scalar."""
        self.nx, self.ny, self.nz = nx, ny, nz
        self.name = cfg.get('name')                 # of one among several (`scalars`)
        self.key, self.stats_file = 'c', 'scalar_stats.npz'     # in the field files; its statistics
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
        self._stage = None          # c* of Heun's step, a field like c, when the kernel writes it
        self._far = None            # on slabs: the neighbours' cells two away (limited scheme)
        self._dt = (None, torch.zeros((), device=device, dtype=dtype))     # the kernels' dt, on the device
        # From the solid, all in the compute dtype and made when first needed: the time
        # loop on a GPU wants only the first, which the kernel reads.
        #   _fluid_ghosted  1 in the fluid cells, in the shape of c (walls and beyond: 1)
        #   _fluid          its interior, a view
        #   _fluid_far      the same two cells beyond a cut
        #   _open           per direction: 1 on the faces between two fluid cells
        #   _smooth         per direction: 1 in the cells with two fluid neighbours
        self._fluid_ghosted = self._fluid = self._fluid_far = None
        self._solid = None
        if solid is not None:
            if solid_ghosted is None:               # the whole domain: periodic images
                g = torch.cat([solid[-1:], solid, solid[:1]], dim=0)
                solid_ghosted = torch.cat([g[:, -1:], g, g[:, :1]], dim=1)
            self._solid = (solid, solid_ghosted)
            self._masks = masks = {} if masks is None else masks
            if ('fluid', dtype) not in masks:
                pad = torch.nn.functional.pad
                far = None
                if solid_far is not None:           # no ghosts along the other axis: unused there
                    around = (1, 1, 1, 1, 0, 0) if self._cut == 0 else (1, 1, 0, 0, 1, 1)
                    far = pad((~solid_far).to(dtype), around, value=1.0).contiguous()
                masks['fluid', dtype] = (pad((~solid_ghosted).to(dtype), (1, 1), value=1.0).contiguous(), far)
            self._fluid_ghosted, self._fluid_far = masks['fluid', dtype]
            self._fluid = self._fluid_ghosted[1:-1, 1:-1, 1:-1]
            self.c[1:-1, 1:-1, 1:-1].masked_fill_(solid, 0.0)
        self._read_sources(cfg.get('sources') or [], z_c)
        self._leaves, self.leaves_take = None, None     # what the leaves of trees take up or exchange
        if cfg.get('vegetation'):
            if leaves is None:
                raise ValueError("scalar.vegetation needs vegetation: {enabled: true}")
            unknown = set(cfg['vegetation']) - {'deposition', 'exchange', 'value'}
            if unknown:
                raise ValueError(f"scalar.vegetation: unknown keys {sorted(unknown)}")
            take, give = (float(cfg['vegetation'].get(k, 0.0)) for k in ('deposition', 'exchange'))
            if take < 0.0 or give < 0.0 or take + give == 0.0:
                raise ValueError("scalar.vegetation needs a positive deposition or exchange")
            # c -> target at the rate (deposition + exchange) a: towards 0 and towards `value`
            self._leaves = (leaves.cells, (take + give) * leaves.cell_a,
                            give * float(cfg['vegetation'].get('value', 0.0)) / (take + give), leaves.cell_volume)
            self.leaves_take = torch.zeros((), dtype=torch.float64, device=device)
        self.surfaces = None        # what crosses the buildings' faces and the ground
        if cfg.get('surfaces'):
            self.surfaces = Surfaces(cfg['surfaces'], self.alpha, nx, ny, nz, dx, dy, dz_f, device,
                                     dtype, solid_ghosted=solid_ghosted, labels=labels,
                                     origin=self._origin, whole=self._whole, slabs=slabs, sun=sun)
        self.apply_bc()

        acc = dict(dtype=torch.float64, device=device)
        self.n_samples = 0
        self._sums = None           # made with the first sample: 3-D with obstacles

        # Buoyancy: dt * buoyancy * (c - reference) at the interior w nodes, mid-step.
        # force_w holds c[k] + c[k+1] of the level before, which `add_buoyancy`
        # completes with the new level; None if the scalar is passive.
        self.buoyancy = float(cfg.get('buoyancy', 0.0))
        self.reference = float(cfg.get('reference', 0.0))
        self.force_w = None
        self._force_is_half = False
        self._force_coef = (None, torch.zeros(2, device=device, dtype=dtype))
        if self.buoyancy != 0.0:
            self.force_w = torch.zeros(nx, ny, nz - 1, device=device, dtype=dtype)

        # hold_mean: the volume mean of the fluid is kept, by a uniform shift after each
        # step. True keeps the mean of the starting field, a number is the mean to keep.
        hold = cfg.get('hold_mean', False)
        self.held = None if hold is False else hold     # then the total to keep, 0-D
        self.shift = torch.zeros((), **acc)             # the last one: what was added to c
        self._last_dt = None
        volume = self._vol.sum() * nx * ny if solid is None else (self._fluid * self._vol).sum()
        self._fluid_volume = float(volume if self._cut is None else slabs.over_all(volume))

    @property
    def sums(self):
        """The running sums of the statistics, allocated when first asked for."""
        if self._sums is None:
            nx, ny, nz = self.nx, self.ny, self.nz
            plane = () if self._solid is None else (nx, ny)     # with obstacles nothing is averaged in space
            zeros = lambda n: torch.zeros(plane + (n,), dtype=torch.float64, device=self.c.device)
            self._sums = {'C': zeros(nz), 'CC': zeros(nz), 'uc': zeros(nz), 'vc': zeros(nz),
                          'wc': zeros(nz + 1)}
        return self._sums

    @property
    def _open(self):
        if self._solid is None:
            return None
        key = ('open', self.c.dtype)
        if key not in self._masks:
            solid, ghosted = self._solid
            self._masks[key] = tuple(m.to(self.c.dtype) for m in self._open_faces(~solid, ~ghosted))
        return self._masks[key]

    @property
    def _smooth(self):
        if self._solid is None or self.scheme != 'limited':
            return None
        key = ('smooth', self.c.dtype)
        if key not in self._masks:
            solid, ghosted = self._solid
            fluid, g = ~solid, ~ghosted
            wall = torch.ones_like(fluid[:, :, :1])
            below, above = torch.cat([wall, fluid[:, :, :-1]], 2), torch.cat([fluid[:, :, 1:], wall], 2)
            self._masks[key] = tuple(m.to(self.c.dtype) for m in (
                fluid & g[:-2, 1:-1] & g[2:, 1:-1],
                fluid & g[1:-1, :-2] & g[1:-1, 2:], fluid & below & above))
        return self._masks[key]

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

    def apply_bc(self, c=None):
        """Ghost cells: periodic in x and y, value or gradient at the two walls. Of
        the scalar, or of the field given (the intermediate one of a step)."""
        c = self.c if c is None else c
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
        if self.surfaces is not None:
            self.surfaces.apply_bc(c)

    def _face_values(self, u, v, w, c):
        """The scalar that each face carries, for the face velocities given."""
        nx, ny, nz = self.nx, self.ny, self.nz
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
        smooth = self._smooth
        if smooth is not None:
            h = [s * m for s, m in zip(h, smooth)]
        # the slopes of the ghost cells: periodic in x and y, none beyond the walls
        hx = torch.cat([h[0][-1:], h[0], h[0][:1]], dim=0)       # the slopes one cell beyond:
        hy = torch.cat([h[1][:, -1:], h[1], h[1][:, :1]], dim=1)    # periodic images ...
        if self._cut is not None:                                   # ... or the neighbours' slopes
            self.slabs.halo(hx if self._cut == 0 else hy)
        hz = torch.nn.functional.pad(h[2], (1, 1))
        return (torch.where(u > 0, lo[0] + hx[:-1], hi[0] - hx[1:]),
                torch.where(v > 0, lo[1] + hy[:, :-1], hi[1] - hy[:, 1:]),
                torch.where(w > 0, lo[2] + hz[:, :, :-1], hi[2] - hz[:, :, 1:]))

    def rhs(self, u, v, w, nut=None, c=None):
        """-div(u c) + div((alpha + nut / Sc_t) grad c) at the cell centres, plus the
        sources; the ghosts of c, and of nut if given, must be current. Of the scalar,
        or of the field given."""
        c = self.c if c is None else c
        rhs = self._rhs_fused(u, v, w, nut, c)
        if rhs is None:
            rhs = self._rhs_eager(u, v, w, nut, c)
        self._add_sources(rhs, c, 1.0)
        return rhs

    def _add_sources(self, out, c, scale, ghosted=False):
        """out += scale * (the `rate` sources + what the surfaces give at c). out: the
        cells, or with `ghosted` a field like c."""
        for cells, rate in self._rates:
            at = tuple(slice(s.start + 1, s.stop + 1) for s in cells) if ghosted else cells
            if self._fluid is None:
                out[at] += rate * scale
            else:
                out[at].add_(self._fluid[cells], alpha=rate * scale)
        if self.surfaces is not None:
            self.surfaces.add_to(out, c, scale, ghosted)

    def _kernel(self, c, u, v, w, out, nut, update=0):
        """The Triton kernel on c, into out: the right-hand side, or with `update`
        the step itself (stencils.scalar_rhs_). False if it cannot run. On slabs the
        limited scheme first takes the neighbours' cells two away."""
        if not stencils.available(c, u, v, w):
            return False
        far = None
        if self.scheme == 'limited' and self._cut is not None:
            if self._far is None:
                shape = list(c.shape)
                shape[self._cut] = 2
                self._far = torch.empty(shape, dtype=c.dtype, device=c.device)
            far = self.slabs.beyond(c, self._far)
        return stencils.scalar_rhs_(c, u, v, w, out, self.nx, self.ny, self.nz, self.dx, self.dy,
                                    self._idz_c.view(-1), self._idz_f.view(-1), self._rz.view(-1),
                                    self.alpha, 1.0 / self._isct, self.scheme,
                                    nut=nut, fluid=self._fluid_ghosted, cut=self._cut, far=far,
                                    fluid_far=self._fluid_far, update=update, dt=self._dt[1])

    def _rhs_fused(self, u, v, w, nut, c=None):
        """One Triton kernel, into a buffer of its own; None if it cannot run. Two
        buffers alternate, so that the AB2 history is not overwritten."""
        c = self.c if c is None else c
        if not stencils.available(c, u, v, w):
            return None
        n = 0 if self._rhs_prev is not self._buffers[0] else 1
        if self._buffers[n] is None:
            self._buffers[n] = torch.empty(self.nx, self.ny, self.nz, dtype=c.dtype, device=c.device)
        out = self._buffers[n]
        return out if self._kernel(c, u, v, w, out, nut) else None

    def _heun_fused(self, u, v, w, dt, nut):
        """Heun's step in two kernels that write their results themselves: c* into a
        second field, then the mean of the two Euler steps back into c. No copy of the
        start, no separate updates. False, with nothing changed, if they cannot run."""
        c = self.c
        if not stencils.available(c, u, v, w):
            return False
        if self._stage is None:
            self._stage = torch.zeros_like(c)
        if self._dt[0] != dt:
            self._dt = (dt, self._dt[1].fill_(dt))
        star = self._stage
        if not self._kernel(c, u, v, w, star[1:-1, 1:-1, 1:-1], nut, update=1):
            return False
        self._add_sources(star, c, dt, ghosted=True)
        self.apply_bc(star)
        if self._kernel(star, u, v, w, c[1:-1, 1:-1, 1:-1], nut, update=2):
            self._add_sources(c, star, 0.5 * dt, ghosted=True)
        else:                       # the second kernel could not be built: the same by hand
            c[1:-1, 1:-1, 1:-1].add_(star[1:-1, 1:-1, 1:-1]).add_(
                self.rhs(u, v, w, nut, star), alpha=dt).mul_(0.5)
        return True

    def _rhs_eager(self, u, v, w, nut, c=None):
        """The same in PyTorch operations: the CPU path and the reference of the kernel."""
        nx, ny, nz = self.nx, self.ny, self.nz
        c, a = self.c if c is None else c, self.alpha
        I, J, K = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)
        if nut is not None:
            nut = nut.to(c.dtype)       # the model's may be float32: no silent promotion

        def diffusivity(lo, hi):
            return a if nut is None else a + (0.5 * self._isct) * (nut[lo] + nut[hi])

        # advective minus diffusive flux at every face of the interior cells
        ux, vy = u[0:nx + 1, J, K], v[I, 0:ny + 1, K]         # the faces 0..n of each cell row
        cx, cy, cz = self._face_values(ux, vy, w[I, J, :], c)
        lo, hi = (slice(None, -1), J, K), (slice(1, None), J, K)
        fx = cx * ux - diffusivity(lo, hi) * self._idx * (c[hi] - c[lo])
        lo, hi = (I, slice(None, -1), K), (I, slice(1, None), K)
        fy = cy * vy - diffusivity(lo, hi) * self._idy * (c[hi] - c[lo])
        lo, hi = (I, J, slice(None, -1)), (I, J, slice(1, None))
        fz = cz * w[I, J, :] - diffusivity(lo, hi) * self._idz_c * (c[hi] - c[lo])
        if self._solid is not None:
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
        self._last_dt = dt
        if self.held is True:               # the first step: the total of the starting field
            self._total_before = self._total()
        if self.force_w is not None:        # the two cells of each w node, at level n
            torch.add(inner[:, :, :-1], inner[:, :, 1:], out=self.force_w)
            self._force_is_half = True
        if self.scheme == 'central':
            rhs = self.rhs(u, v, w, nut)
            if self._rhs_prev is None:
                inner.add_(rhs, alpha=dt)
            else:
                inner.add_(rhs, alpha=1.5 * dt).add_(self._rhs_prev, alpha=-0.5 * dt)
            self._rhs_prev = rhs
        elif self.scheme == 'upwind':
            inner.add_(self.rhs(u, v, w, nut), alpha=dt)
        elif not self._heun_fused(u, v, w, dt, nut):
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
        if self._leaves is not None:                # exact over the step, like a relax source in each cell
            cells, rate, target, volume = self._leaves
            flat = self.c.view(-1)
            here = flat.index_select(0, cells)
            new = torch.addcmul(here, torch.expm1(rate * (-dt)), here - target)
            self.leaves_take = ((here - new).to(torch.float64) * volume).sum() / dt
            flat.index_copy_(0, cells, new)
        if self.held is not None:
            self._hold_mean(inner)
        self.apply_bc()

    def add_buoyancy(self, incr_w):
        """The buoyancy of the step just made into the increment of w, a field like w:
        dt * buoyancy * (c - reference) at the interior w nodes, c being the mean of the
        two cells of the node (the mean that the advective flux carries) at the two
        levels. One kernel on a GPU."""
        if self.force_w is None:
            return
        nx, ny, nz = self.nx, self.ny, self.nz
        g = self._last_dt * self.buoyancy
        values = (0.25 * g, g * self.reference)
        if self._force_is_half:
            if self._force_coef[0] != values:       # only when dt changes
                self._force_coef[1][0].fill_(values[0])
                self._force_coef[1][1].fill_(values[1])
                self._force_coef = (values, self._force_coef[1])
            if stencils.buoyancy_(incr_w, self.force_w, self.c, self._force_coef[1], nx, ny, nz):
                return
            inner = self.c[1:-1, 1:-1, 1:-1]        # ... plus level n+1: four values per node
            self.force_w.add_(inner[:, :, :-1]).add_(inner[:, :, 1:]).mul_(values[0]).sub_(values[1])
            self._force_is_half = False
        incr_w[1:nx + 1, 1:ny + 1, 1:nz] += self.force_w

    def _total(self):
        """Volume integral of c over the whole domain, on the device: 0-D, float64."""
        here = (self.c[1:-1, 1:-1, 1:-1].sum(dim=(0, 1)).to(torch.float64) * self._vol.view(-1)).sum()
        return here if self._cut is None else self.slabs.over_all(here)

    def _hold_mean(self, inner):
        """Shift the fluid uniformly so that the total is the one to keep: what the
        sources and the surfaces gave in this step goes out evenly, an exact one-step
        constraint like the one on the bulk velocity. The pressure takes the buoyancy
        of a uniform shift."""
        if not torch.is_tensor(self.held):          # first step: the mean asked for, or the field's
            mean = self.shift.new_tensor(float(self.held))
            self.held = self._total_before if self.held is True else mean * self._fluid_volume
        torch.sub(self.held, self._total(), out=self.shift).div_(self._fluid_volume)
        if self._fluid is None:
            inner.add_(self.shift.to(inner.dtype))
        else:
            inner.addcmul_(self._fluid, self.shift.to(inner.dtype))

    def buoyancy_dt(self, safety=0.25):
        """The time step that resolves the buoyancy: safety / N, with N^2 = |buoyancy|
        times the largest |dc/dz| between two fluid cells, the frequency of the
        internal waves where the stratification is stable and the growth rate of
        convection where it is not. Infinite for a passive scalar."""
        if self.force_w is None:
            return math.inf
        inner = self.c[1:-1, 1:-1, 1:-1]
        slope = (inner[:, :, 1:] - inner[:, :, :-1]) * self._idz_c[:, :, 1:-1]
        if self._fluid is not None:         # not the jump to a solid cell
            slope = slope * self._fluid[:, :, 1:] * self._fluid[:, :, :-1]
        n2 = abs(self.buoyancy) * float(slope.abs().max())
        return safety / math.sqrt(n2) if n2 > 0.0 else math.inf

    def diffusive_dt(self, nut=None, safety=0.5):
        """Largest stable dt of the explicit diffusion: AB2 is stable on the negative
        real axis down to -1, and the Laplacian's largest eigenvalue is 4 sum(1/d^2)."""
        extra = 0.0 if self.surfaces is None else self.surfaces.rate    # of an exchange
        if nut is None:
            return safety / (self.alpha * float(self._rate.max()) + extra)
        k = self.alpha + self._isct * nut[1:-1, 1:-1, 1:-1]
        return safety / (float((k * self._rate).max()) + extra)

    def total(self):
        """Volume integral of c."""
        return float((self.c[1:-1, 1:-1, 1:-1].to(torch.float64) * self._vol).sum())

    def diagnostics(self):
        """Numbers of the current field for the time series, by column name: the mean
        of the fluid, the uniform rate that holds it (`hold_mean`) and, per entry of
        `surfaces`, the mean flux into the fluid per unit area. With a name the
        columns carry it: c_mean and flux_<entry>, or <name>_mean and flux_<name>_<entry>."""
        tag = 'c' if self.name is None else self.name
        out = {f'{tag}_mean': float(self._total()) / self._fluid_volume}
        if self.held is not None:
            out[f'{tag}_hold'] = float(self.shift) / self._last_dt if self._last_dt else 0.0
        if self._leaves is not None:                # what the leaves take from the fluid per unit time
            taken = self.leaves_take if self._cut is None else self.slabs.total(self.leaves_take.reshape(1).clone())[0]
            out[f'{tag}_leaves'] = float(taken)
        if self.surfaces is not None:
            given = self.surfaces.fluxes(self.c)
            if self._cut is not None:
                given = self.slabs.total(given)
            for entry, area, flux in zip(self.surfaces.names, self.surfaces.areas, given.tolist()):
                key = f'flux_{entry}' if self.name is None else f'flux_{self.name}_{entry}'
                out[key] = flux / area if area > 0.0 else 0.0
        return out

    def columns(self):
        """The names of `diagnostics`."""
        return tuple(self.diagnostics())

    # -- statistics ---------------------------------------------------------

    def accumulate(self, u, v, w):
        nx, ny, nz = self.nx, self.ny, self.nz
        c, s = self.c, self.sums
        I, J, K = slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1)
        pm = lambda f: f.mean(dim=(0, 1)).to(torch.float64)
        inner = c[I, J, K]
        whole = (lambda f: f) if self._solid is not None else pm
        s['C'] += whole(inner)
        s['CC'] += whole(inner * inner)
        fx = 0.5 * (inner + c[2:, J, K]) * u[I, J, K]           # each face once
        fy = 0.5 * (inner + c[I, 2:, K]) * v[I, J, K]
        fz = 0.5 * (c[I, J, :-1] + c[I, J, 1:]) * w[I, J, :]
        if self._solid is not None:
            ox, oy, oz = self._open
            fx, fy, fz = fx * ox[1:], fy * oy[:, 1:], fz * oz
        s['uc'] += whole(fx)
        s['vc'] += whole(fy)
        s['wc'] += whole(fz)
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
            if self.key not in data:
                return False
            c = torch.tensor(data[self.key])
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
