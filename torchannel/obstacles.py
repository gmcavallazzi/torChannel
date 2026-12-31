"""Grid-aligned solid obstacles (cubes, buildings, arbitrary cell masks).

A cell is solid or fluid; there are no cut cells. A velocity node is solid if it
touches a solid cell, so the wall-normal velocity nodes lie exactly ON the
obstacle surface and impermeability is imposed where it belongs.

Tangential velocity is the subtle part. The fluid node nearest a surface sits
HALF a cell from it, but its neighbour inside the solid is a whole cell away, so
simply holding solid nodes at zero puts the no-slip plane half a cell too deep
and halves the wall stress. Each such link therefore gets the missing part of the
flux: nu*u/(d/2) in place of nu*u/d. The extra term is linear in u and goes on
the diagonal of the implicit solve. Links at an obstacle edge, where only one of
the two cells behind the face is solid, get half weight.

The Poisson solver is untouched: it still solves over the whole box, solids
included, so the FFT path survives and the velocity stays divergence-free to
round-off. The price is a small residual velocity at solid nodes after the
projection ("leak"). It scales with the pressure INCREMENT, hence with dt.
Repeating the (enforce, project) pair ``n_iter`` times reduces it further: both
are orthogonal projections, so the alternation converges to the constrained
solution (von Neumann).

Config::

    obstacles:
      enabled: true
      n_iter: 1                 # (enforce, project) sweeps per step
      type: cubes               # cubes | boxes | file
      h: 1.0                    # cubes: side
      n_x: 2                    # cubes: streamwise rows ...
      n_y: 2                    # ... and cubes per row
      layout: staggered         # staggered | aligned
      boxes: [[x0, x1, y0, y1, z0, z1], ...]   # type: boxes
      file: city.npy            # type: file. (nx, ny) heights or (nx, ny, nz) mask
      labels: buildings.npy     # (nx, ny) integers: which building each column is
      sun: {elevation: 50, azimuth: 120}       # where the sun is, for `surfaces` with `lit`

`labels` names the buildings for whatever treats them one by one (the scalar's
`surfaces`). Left out, boxes and cubes are numbered from 1 in their order, the
later of two that overlap having the column, and 0 is open ground; a file has no
labels of its own. The columns of open ground can carry labels too.

`sun` says where the sun is: `elevation` in degrees above the horizon and `azimuth`
of the sun as seen from the ground, in degrees from +x towards +y (or `direction:
[x, y, z]`, towards it). The cells that see it are found once (`surfaces.sunlit`),
on the whole domain, shadows crossing the cuts between processes; the sides of the
domain let the sun through, or with `periodic: true` the buildings repeat. Nothing
changes in the flow: it is there for the scalar's `surfaces`, whose entries can
select the faces in the sun or out of it.
"""

import math
import os

import numpy as np
import torch

from torchannel.tridiag import pcr_solve, sweep_, thomas_factor, use_thomas


def masked_z_laplacian(f, fluid, lower, upper, diag):
    """(L f)_k = lower_k f_{k-1} + upper_k f_{k+1} - diag_k f_k on fluid nodes.

    f is taken as zero on solid nodes. The wall closures and the obstacle
    corrections are already inside diag, so no ghost values are needed.
    """
    f = f * fluid
    z = torch.zeros_like(f[:, :, :1])
    below = torch.cat([z, f[:, :, :-1]], dim=2)
    above = torch.cat([f[:, :, 1:], z], dim=2)
    return fluid * (lower * below + upper * above - diag * f)


def masked_implicit_solve(f, fluid, lower, upper, diag, alpha):
    """Solve (1 - alpha L) x = f on fluid nodes, x = 0 on solid ones."""
    d = f * fluid
    n = f.shape[2]
    x = pcr_solve((-alpha * lower * fluid).reshape(-1, n),
                  (1.0 + alpha * diag * fluid).reshape(-1, n),
                  (-alpha * upper * fluid).reshape(-1, n),
                  d.reshape(-1, n))
    return x.reshape(f.shape)


def masked_matrix(fluid, lower, upper, diag, alpha):
    """Diagonals of (1 - alpha L): identity rows on solid nodes."""
    return -alpha * lower * fluid, 1.0 + alpha * diag * fluid, -alpha * upper * fluid


if os.environ.get("TORCHANNEL_COMPILE", "0") == "1":
    masked_z_laplacian = torch.compile(masked_z_laplacian)
    masked_implicit_solve = torch.compile(masked_implicit_solve)
    masked_matrix = torch.compile(masked_matrix)


class Obstacles:

    PAD = 2     # cells beyond a slab that its node tables depend on

    def __init__(self, cfg, nx, ny, nz, Lx, Ly, Lz, z_f, z_c, dz_c, dz_f,
                 top_wall_bc_type, dtype=torch.float64, slabs=None, shade=None):
        """nx, ny, Lx, Ly are those of the whole domain. With `slabs` on several
        processes the mask is built for the whole domain and this object then keeps
        its slab: afterwards nx, ny and every table are the slab's, and the numbers
        that describe the geometry (volumes, densities, h_max) the domain's. shade:
        cells of the whole domain that stop the sun without being solid (Vegetation)."""
        self.nx, self.ny, self.nz = nx, ny, nz
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.dx, self.dy = Lx / nx, Ly / ny
        self.dz_c, self.dz_f = dz_c, dz_f          # float64
        self.z_f, self.z_c = z_f, z_c
        self.device, self.dtype = z_f.device, dtype
        self.top_wall_bc_type = top_wall_bc_type
        self.n_iter = int(cfg.get("n_iter", 1))
        if self.n_iter < 1:
            raise ValueError("obstacles.n_iter must be >= 1")

        self.labels = None                                   # (nx, ny) of the whole domain
        self.solid, nominal = self._build_mask(cfg)          # (nx, ny, nz) bool
        if cfg.get("labels") is not None:
            self.labels = self._labels_from_file(cfg["labels"])
        if not self.solid.any():
            raise ValueError("obstacles are enabled but no grid cell is solid")
        self.sun = None             # (the unit vector towards the sun, the cells that see it), for `surfaces`
        if cfg.get("sun"):
            from torchannel.surfaces import sun_direction, sunlit
            towards = sun_direction(cfg["sun"])
            opaque = self.solid if shade is None else self.solid | shade.to(self.solid.device)     # crowns of trees too
            lit = sunlit(opaque, self.dx, self.dy, z_f, towards, bool(cfg["sun"].get("periodic", False)))
            if slabs is not None and slabs.size > 1:        # a shadow crosses the cuts: found on the whole, then cut
                lit = slabs.of_cells(lit, (nx, ny)[slabs.axis])
            self.sun = (towards, lit.cpu())
        if self.solid.all(dim=2).all():
            raise ValueError("obstacles fill the whole domain")

        cell = self.dx * self.dy * self.dz_f
        s = self.solid
        self.fluid_volume = float(((~s).sum(dim=(0, 1)) * cell).sum())
        self.fluid_volume_u = float(((~(s | s.roll(-1, 0))).sum(dim=(0, 1)) * cell).sum())
        self._cell = cell
        self._report(nominal)

        ghosted = lambda m: torch.cat([m[-1:], m, m[:1]], dim=0)        # periodic, one layer
        self.solid_far = None           # on slabs: the cells two beyond the cut, below and above
        if slabs is None or slabs.size == 1:
            self.solid_ghosted = ghosted(ghosted(s).transpose(0, 1)).transpose(0, 1).contiguous()
            self._build_nodes()
            return
        # This process's slab: the tables from PAD more cells at each end of the cut
        # axis, which is as far as they reach, then without them.
        a, n, pad = slabs.axis, (nx, ny)[slabs.axis], self.PAD
        near = slabs.of_cells(s, n, pad=1).transpose(0, 1 - a)          # the uncut axis first
        self.solid_ghosted = ghosted(near).transpose(0, 1 - a).contiguous()
        self.solid = slabs.of_cells(s, n, pad=pad)
        ends = torch.tensor([0, self.solid.shape[a] - 1], device=s.device)
        self.solid_far = self.solid.index_select(a, ends)       # (2, ny, nz) for a cut along x
        self._build_nodes()
        inner = lambda t: t.narrow(a, pad, t.shape[a] - 2 * pad).contiguous()
        self.solid, self.solid_u, self.solid_v, self.solid_w, self.fric_u = (
            inner(t) for t in (self.solid, self.solid_u, self.solid_v, self.solid_w, self.fric_u))
        self._cn = {k: (inner(fluid), lo, up, inner(dg)) for k, (fluid, lo, up, dg) in self._cn.items()}
        self.nx, self.ny = self.solid.shape[:2]

    # -- geometry -----------------------------------------------------------

    def _build_mask(self, cfg):
        kind = cfg.get("type", "cubes")
        if kind == "cubes":
            boxes = self._cube_boxes(cfg)
        elif kind == "boxes":
            boxes = cfg["boxes"]
        elif kind == "file":
            return self._mask_from_file(cfg["file"]), None
        else:
            raise ValueError(f"Unknown obstacles.type: {kind!r} (cubes, boxes or file)")

        dev = self.device
        xc = (torch.arange(self.nx, dtype=torch.float64, device=dev) + 0.5) * self.dx
        yc = (torch.arange(self.ny, dtype=torch.float64, device=dev) + 0.5) * self.dy
        zc = self.z_c[1:-1]
        solid = torch.zeros(self.nx, self.ny, self.nz, dtype=torch.bool, device=dev)
        self.labels = torch.zeros(self.nx, self.ny, dtype=torch.long)
        volume = 0.0
        for n, (x0, x1, y0, y1, z0, z1) in enumerate(boxes):
            if not (x1 > x0 and y1 > y0 and z1 > z0):
                raise ValueError(f"degenerate obstacle box {[x0, x1, y0, y1, z0, z1]}")
            # Distance from the low face modulo the period, so a box may straddle
            # the periodic seam.
            ix = torch.remainder(xc - x0, self.Lx) < (x1 - x0)
            iy = torch.remainder(yc - y0, self.Ly) < (y1 - y0)
            iz = (zc > z0) & (zc < z1)
            solid |= ix[:, None, None] & iy[None, :, None] & iz[None, None, :]
            if iz.any():
                self.labels[(ix[:, None] & iy[None, :]).cpu()] = n + 1
            volume += (x1 - x0) * (y1 - y0) * (z1 - z0)
        return solid, volume

    def _cube_boxes(self, cfg):
        h = float(cfg.get("h", 1.0))
        n_x, n_y = int(cfg.get("n_x", 2)), int(cfg.get("n_y", 2))
        layout = cfg.get("layout", "staggered")
        if layout not in ("staggered", "aligned"):
            raise ValueError(f"Unknown obstacles.layout: {layout!r}")
        if layout == "staggered" and n_x % 2:
            raise ValueError("a staggered array needs an even n_x to be periodic")
        px, py = self.Lx / n_x, self.Ly / n_y
        if h >= self.Lz or h > px or h > py:
            raise ValueError("cubes do not fit the array pitch / domain height")
        boxes = []
        for i in range(n_x):
            shift = 0.5 * py if (layout == "staggered" and i % 2) else 0.0
            for j in range(n_y):
                x0, y0 = i * px + 0.5 * (px - h), j * py + 0.5 * (py - h) + shift
                boxes.append([x0, x0 + h, y0, y0 + h, 0.0, h])
        return boxes

    def _mask_from_file(self, path):
        a = np.load(path)
        if not isinstance(a, np.ndarray):          # .npz
            a = a[a.files[0]]
        if a.shape == (self.nx, self.ny):
            height = torch.as_tensor(a, dtype=torch.float64, device=self.device)
            return self.z_c[1:-1].view(1, 1, -1) < height.unsqueeze(-1)
        if a.shape == (self.nx, self.ny, self.nz):
            return torch.as_tensor(a.astype(bool), device=self.device)
        raise ValueError(f"{path}: shape {a.shape} is neither {(self.nx, self.ny)} "
                         f"(heights) nor {(self.nx, self.ny, self.nz)} (cell mask)")

    def _labels_from_file(self, path):
        a = np.load(path)
        if not isinstance(a, np.ndarray):          # .npz
            a = a[a.files[0]]
        if a.shape != (self.nx, self.ny) or not np.issubdtype(a.dtype, np.integer):
            raise ValueError(f"{path}: obstacles.labels must be integers of shape "
                             f"{(self.nx, self.ny)}, not {a.dtype} {a.shape}")
        return torch.as_tensor(a.astype(np.int64))

    def _build_nodes(self):
        s = self.solid
        # Node index n along a staggered axis is the face between cells n and n+1
        # (cyclic in x and y), matching the interior slices u[1:nx+1] etc.
        self.solid_u = s | s.roll(-1, 0)
        self.solid_v = s | s.roll(-1, 1)
        self.solid_w = s[:, :, :-1] | s[:, :, 1:]             # faces 1..nz-1

        D = torch.float64
        S = s.to(D)
        half_u = 0.5 * (S + S.roll(-1, 0))      # solid fraction behind each u-link
        half_v = 0.5 * (S + S.roll(-1, 1))
        half_w = 0.5 * (S[:, :, :-1] + S[:, :, 1:])
        dzf, dzc, nz = self.dz_f, self.dz_c, self.nz
        idx2, idy2 = 1.0 / self.dx ** 2, 1.0 / self.dy ** 2

        def lateral(h, axis, i2):
            return i2 * (h.roll(1, axis) + h.roll(-1, axis))

        def vertical(h):
            lo, up = torch.zeros_like(h), torch.zeros_like(h)
            lo[:, :, 1:] = h[:, :, :-1]
            up[:, :, :-1] = h[:, :, 1:]
            return lo, up

        # What the plain stencil is missing (goes on the CN diagonal), per unit nu.
        def zlinks(h):
            lo, up = vertical(h)
            return (lo * (2.0 / dzf - 1.0 / dzc[:nz]) + up * (2.0 / dzf - 1.0 / dzc[1:])) / dzf

        eu, ev = zlinks(half_u), zlinks(half_v)
        eu = eu + lateral(half_u, 1, idy2)
        ev = ev + lateral(half_v, 0, idx2)
        ew = lateral(half_w, 0, idx2) + lateral(half_w, 1, idy2)

        # Viscous force on the solids (diagnostic): everything the discrete
        # operator passes from a fluid u-node to a solid one, i.e. the plain flux
        # over each fluid-solid link plus the correction above. Counting links by
        # solid NODE matters at obstacle edges, where the plain flux is there in
        # full although only half the area behind it is solid.
        su = self.solid_u.to(D)
        lo, up = vertical(su)
        plain = (lateral(su, 0, idx2) + lateral(su, 1, idy2)
                 + (lo / dzc[:nz] + up / dzc[1:]) / dzf)
        self.fric_u = ((plain + eu) * (~self.solid_u)).to(self.dtype)

        # z-diffusion coefficients, (L f)_k = lo f_{k-1} + up f_{k+1} - diag f_k
        def column(left, right, cell, wall_bottom, wall_top):
            lo, up = 1.0 / (left * cell), 1.0 / (right * cell)
            dg = lo + up
            if wall_bottom:                       # ghost u0 = -u1
                dg[0] += lo[0]
            if wall_top == 'dirichlet':
                dg[-1] += up[-1]
            elif wall_top == 'neumann':           # ghost u_{nz+1} = u_nz
                dg[-1] -= up[-1]
            lo, up = lo.clone(), up.clone()
            lo[0], up[-1] = 0.0, 0.0
            return lo, up, dg

        cc = column(dzc[:nz], dzc[1:], dzf, True, self.top_wall_bc_type)
        cw = column(dzf[:-1], dzf[1:], dzc[1:nz], False, None)     # w = 0 at walls
        c = lambda t: t.to(self.dtype)
        self._cn = {}
        for name, (lo, up, dg), extra, solid in (
                ('u', cc, eu, self.solid_u), ('v', cc, ev, self.solid_v),
                ('w', cw, ew, self.solid_w)):
            self._cn[name] = (c(~solid), c(lo), c(up), c(dg + extra))


    def _report(self, nominal):
        s = self.solid
        zf_top = self.z_f[1:]
        self.h_max = float(zf_top[s.any(dim=0).any(dim=0)].max())
        self.plan_density = float(s.any(dim=2).double().mean())
        frontal = (s & ~s.roll(1, 0)).sum(dim=(0, 1)) * self.dy * self.dz_f
        self.frontal_density = float(frontal.sum() / (self.Lx * self.Ly))
        solid_volume = self.Lx * self.Ly * self.Lz - self.fluid_volume
        print(f"Obstacles: h_max = {self.h_max:.4f}, plan density = {self.plan_density:.4f}, "
              f"frontal density = {self.frontal_density:.4f}, "
              f"solid volume = {100 * solid_volume / (self.Lx * self.Ly * self.Lz):.2f}%, "
              f"n_iter = {self.n_iter}", flush=True)
        if nominal and abs(solid_volume / nominal - 1.0) > 1e-6:
            print(f"WARNING: obstacle volume on the grid is {solid_volume:.5f} against a "
                  f"nominal {nominal:.5f}. Either boxes overlap or their faces do not "
                  f"coincide with grid faces and have been snapped.", flush=True)

    def open_edges(self):
        """Cell-edge masks (xy, xz, yz): True where no adjacent cell is solid.

        Used by the SGS stress, so nu_t is zero on obstacle surfaces. Edge index
        e = 0..n runs over faces between cells e and e+1; channel walls are
        handled by the reflection of nu_t and count as open here.
        """
        n = torch.nn.functional.pad(self.solid_ghosted, (1, 1))
        fx, fy = n[:-1] | n[1:], n[:, :-1] | n[:, 1:]
        xy = ~(fx[:, :-1] | fx[:, 1:])[:, :, 1:-1]
        xz = ~(fx[:, :, :-1] | fx[:, :, 1:])[:, 1:-1]
        yz = ~(fy[:, :, :-1] | fy[:, :, 1:])[1:-1]
        return xy, xz, yz

    # -- time stepping ------------------------------------------------------

    def _interior(self, u, v, w):
        nx, ny, nz = self.nx, self.ny, self.nz
        return (u[1:nx + 1, 1:ny + 1, 1:nz + 1], v[1:nx + 1, 1:ny + 1, 1:nz + 1],
                w[1:nx + 1, 1:ny + 1, 1:nz])

    def enforce(self, u, v, w):
        """Zero the velocity on solid nodes, in place. Ghosts are NOT refreshed."""
        ui, vi, wi = self._interior(u, v, w)
        ui.masked_fill_(self.solid_u, 0.0)
        vi.masked_fill_(self.solid_v, 0.0)
        wi.masked_fill_(self.solid_w, 0.0)

    def explicit_diffusion(self, u, v, w):
        """L u^n for the three components: z-diffusion + obstacle friction, per
        unit nu. To be evaluated BEFORE the explicit update. Applying it to the
        updated velocity instead would leave an O(dt) splitting error in the wall
        stress that survives at steady state."""
        return [masked_z_laplacian(f, *self._cn[name])
                for f, name in zip(self._interior(u, v, w), 'uvw')]

    def implicit_diffusion(self, u, v, w, lap_n, dt, nu, dt_value=None):
        """Crank-Nicolson update, in place: (1 - aL) u = u* + aL u^n.

        On a GPU the Thomas factors of the three matrices are kept while dt does
        not change; pass dt_value, a plain float, to let them be reused (dt itself
        may be a device tensor, and comparing it would stall the CPU). Without
        dt_value they are rebuilt on every call. The solve is the in-place sweep
        of the plain channel (tridiag.sweep_), which reads the columns in tiles."""
        a = 0.5 * dt * nu
        fields = self._interior(u, v, w)
        if not use_thomas(fields[0]):
            for f, lap, name in zip(fields, lap_n, 'uvw'):
                f.copy_(masked_implicit_solve(f + a * lap, *self._cn[name], a))
            return
        key = None if dt_value is None else (float(dt_value), float(nu))
        if key is None or key != getattr(self, '_factor_key', None):
            self._factors = {name: self._sweep_factors(name, a) for name in 'uvw'}
            self._factor_key = key
        nx, ny = self.nx, self.ny
        for full, f, lap, name in zip((u, v, w), fields, lap_n, 'uvw'):
            lower, ip, up, identity = self._factors[name]
            if torch.is_tensor(a):
                f.addcmul_(lap, a)
            else:
                f.add_(lap, alpha=a)
            # the columns with their two boundary rows, which the identity stencil ignores
            sweep_(full[1:nx + 1, 1:ny + 1, :f.shape[2] + 2], lower, ip, up, stencil=identity)

    def _sweep_factors(self, name, a):
        """(1 - aL) with identity rows on the solid nodes, for `tridiag.sweep_`: the
        lower diagonal shared by all columns, the factors of each column, and the
        stencil that takes the column as the right-hand side.

        The sweep wants one lower diagonal for all columns, and the masked matrix
        has none on solid rows. A factor ip = 0 there does the same: the forward
        sweep leaves 0 on the solid node whatever it is given, so the node above
        does not see the lower diagonal, and the right-hand side need not be masked."""
        fluid, lower, upper, diag = self._cn[name]
        _, up, ip, _ = thomas_factor(*masked_matrix(fluid, lower, upper, diag, a))
        lower = (-a * lower).reshape(-1).contiguous()
        zero = torch.zeros_like(lower)
        return (lower, (ip.view(fluid.shape) * fluid).contiguous(), up.view(fluid.shape),
                (zero, torch.ones_like(lower), zero))

    def add_uniform(self, u, du):
        """Shift u by du on FLUID nodes only (body force)."""
        nx, ny, nz = self.nx, self.ny, self.nz
        u[1:nx + 1, 1:ny + 1, 1:nz + 1] += du * self._cn['u'][0]

    # -- diagnostics --------------------------------------------------------

    def form_drag_profile(self, p):
        """Pressure force on the obstacles per z-level, (nz,), positive downwind.

        Summing -dp/dx over the solid u-nodes telescopes to the pressure
        difference between the fluid cells either side of each obstacle, so
        whatever the pressure does inside the solid cancels.
        """
        nx, ny, nz = self.nx, self.ny, self.nz
        dp = p[2:nx + 2, 1:ny + 1, 1:nz + 1] - p[1:nx + 1, 1:ny + 1, 1:nz + 1]
        return -((dp * self.solid_u).sum(dim=(0, 1)).to(torch.float64)
                 * self.dy * self.dz_f)

    def friction_drag_profile(self, u, nu):
        """Viscous force on the obstacles per z-level, (nz,), positive downwind."""
        ui = u[1:self.nx + 1, 1:self.ny + 1, 1:self.nz + 1]
        return nu * (ui * self.fric_u).sum(dim=(0, 1)).to(torch.float64) * self._cell

    def leak(self, u, v, w):
        """Largest residual speed component on any solid node (0-D tensor)."""
        ui, vi, wi = self._interior(u, v, w)
        return torch.stack([(f.abs() * m).max() for f, m in
                            ((ui, self.solid_u), (vi, self.solid_v), (wi, self.solid_w))]).max()

    def friction_velocity(self, forcing):
        """u_tau of the TOTAL drag, from the body force on the fluid volume."""
        return math.sqrt(max(float(forcing), 0.0) * self.fluid_volume_u / (self.Lx * self.Ly))

    def save_geometry(self, folder):
        np.savez_compressed(
            os.path.join(folder, 'obstacles.npz'), solid=self.solid.cpu().numpy(),
            z_f=self.z_f.cpu().numpy(), Lx=self.Lx, Ly=self.Ly, Lz=self.Lz,
            h_max=self.h_max, plan_density=self.plan_density,
            frontal_density=self.frontal_density)
