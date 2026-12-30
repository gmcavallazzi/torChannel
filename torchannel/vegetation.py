"""Leaves in the air: a drag on the flow and something the scalars exchange with.

A PROTOTYPE. Trees are not solid: the air goes through the crown and is slowed by
it. A crown is described by its leaf area density a (leaf area, one side, per
volume of air: 1 / length), and what the leaves do scales with it:

    du/dt = ... - drag a |u| u            the drag of the leaves on the flow
    dc/dt = ... - deposition a c          a scalar the leaves take up (a pollutant)
    dc/dt = ... + exchange a (value - c)  one they exchange (heat: the leaves near `value`)

`drag` is the drag coefficient of the leaves (0.2 is usual), `deposition` and
`exchange` are velocities. Both are applied after the step they belong to, each
node or cell by itself and implicitly: u <- u / (1 + dt drag a |u|) between the
implicit diffusion and the projection (like the canopy's forcing, never in the
AB2 history), c <- value' + (c - value') exp(-dt rate) at the end of the scalar's
step. So neither limits the time step, and both are first order in time.

With `obstacles.sun` the crowns also cast shadows (`shade: true`, the default):
a cell with leaves stops the sun like a solid one, so the ground and the walls
behind a tree are out of the sun for `surfaces` with `lit`.

Config::

    vegetation:
      enabled: true
      drag: 0.2
      shade: true
      file: trees.npz           # `lad` (nx, ny, nz), or `height` (nx, ny) with `base` and `lad`
      boxes: [[x0, x1, y0, y1, z0, z1, lad], ...]       # or crowns as boxes
    scalar:
      vegetation: {deposition: 0.003}                   # or {exchange: 0.01, value: 0.0}

A file with `height` gives the top of the crown per column of the whole domain (0:
no tree), `base` where it starts (a number or an array) and `lad` its leaf area
density (a number or an array). The nodes and cells with leaves are kept as lists:
nothing here is as large as a field. On several processes the lists are the
slab's, and the node values use the ghosts the velocity already has.

`drag_x` is what the leaves take from the streamwise momentum per unit time, and
each scalar's `leaves` what they take from it per unit time. In timeseries.npz:
`veg_drag`, the first per unit plan area of the domain like `form_drag` and
`fric_drag`, and `<scalar>_leaves`, the total.
"""
import numpy as np
import torch


class Vegetation:

    def __init__(self, cfg, nx, ny, nz, Lx, Ly, z_c, dz_f, device, dtype=torch.float64, slabs=None):
        """nx, ny, Lx, Ly: of the whole domain. Builds the leaf area density of the
        whole domain on the CPU; `attach` then keeps this process's part."""
        self.drag = float(cfg.get('drag', 0.2))
        self.shade = bool(cfg.get('shade', True))
        self.device, self.dtype, self.slabs = device, dtype, slabs
        self.dx, self.dy = Lx / nx, Ly / ny
        self.plan_area = Lx * Ly
        z = z_c[1:-1].to(torch.float64).cpu()
        self._dz = dz_f.to(torch.float64).cpu()
        a = torch.zeros(nx, ny, nz, dtype=torch.float64)
        if cfg.get('file'):
            data = np.load(cfg['file'])
            if 'lad' in data.files and data['lad'].shape == (nx, ny, nz):
                a += torch.as_tensor(data['lad'], dtype=torch.float64)
            elif 'height' in data.files and data['height'].shape == (nx, ny):
                full = lambda key, default: torch.as_tensor(np.broadcast_to(
                    data[key] if key in data.files else default, (nx, ny)).copy(), dtype=torch.float64).unsqueeze(-1)
                crown = (z.view(1, 1, -1) < full('height', 0.0)) & (z.view(1, 1, -1) >= full('base', 0.0))
                a += crown * full('lad', 1.0)
            else:
                raise ValueError(f"{cfg['file']}: needs lad {(nx, ny, nz)} or height {(nx, ny)}")
        x, y = (torch.arange(nx) + 0.5) * self.dx, (torch.arange(ny) + 0.5) * self.dy
        for x0, x1, y0, y1, z0, z1, lad in cfg.get('boxes') or []:
            inside = (((x >= x0) & (x <= x1)).view(-1, 1, 1) & ((y >= y0) & (y <= y1)).view(1, -1, 1)
                      & ((z >= z0) & (z <= z1)).view(1, 1, -1))
            a = torch.where(inside, torch.full_like(a, float(lad)), a)
        if not (a > 0).any():
            raise ValueError("vegetation is enabled but no cell has leaves")
        if (a < 0).any():
            raise ValueError("vegetation: the leaf area density cannot be negative")
        self._whole = a
        self.opaque = (a > 0) if self.shade else None       # for obstacles.sun, on the whole domain
        self.drag_x = torch.zeros((), dtype=torch.float64, device=device)

    def attach(self, nx, ny, nz, solid_ghosted=None):
        """Keep this process's leaves: nx, ny its cells, solid_ghosted the solid with a
        layer more in x and y (None: no buildings). No leaves in the solid."""
        a, slabs = self._whole, self.slabs
        ghosted = lambda m: torch.cat([m[-1:], m, m[:1]], dim=0)        # periodic, one layer
        if slabs is None or slabs.size == 1:
            a = ghosted(ghosted(a).transpose(0, 1)).transpose(0, 1)
        else:
            axis = slabs.axis
            near = slabs.of_cells(a, a.shape[axis], pad=1).transpose(0, 1 - axis)
            a = ghosted(near).transpose(0, 1 - axis)
        a = a.contiguous()
        if solid_ghosted is not None:
            a = a.masked_fill(solid_ghosted.cpu(), 0.0)
        self._whole = None
        self.nx, self.ny, self.nz = nx, ny, nz
        inner = a[1:-1, 1:-1]
        volume = self.dx * self.dy * self._dz.view(1, 1, -1).expand_as(inner)
        i, j, k = inner.nonzero(as_tuple=True)
        over_all = (lambda x: x) if slabs is None else slabs.over_all
        self.leaf_area = over_all(float((inner * volume).sum()))        # of the whole domain, like n_cells
        self.n_cells = int(over_all(float(len(i))))
        # the cells with leaves, as places in a field with ghosts like c, and their a and volume
        self.cells = (((i + 1) * (ny + 2) + j + 1) * (nz + 2) + k + 1).to(self.device)
        self.cell_a = inner[i, j, k].to(self.device, self.dtype)
        self.cell_volume = volume[i, j, k].to(self.device)              # float64
        self._nodes = self._build_nodes(a)

    def _build_nodes(self, a):
        """Per component: the nodes with leaves (a there: the mean of the two cells),
        and the four nodes of each of the other two components around each of them."""
        nx, ny, nz = self.nx, self.ny, self.nz
        dev = self.device
        flat = lambda shape: (lambda i, j, k: (i * shape[1] + j) * shape[2] + k)
        fu, fv, fw = flat((nx + 2, ny + 2, nz + 2)), flat((nx + 2, ny + 2, nz + 2)), flat((nx + 2, ny + 2, nz + 1))
        out = {}
        # u(i, j, k): the face between the cells i and i + 1 (cells and nodes from 1)
        au = 0.5 * (a[1:-1, 1:-1] + a[2:, 1:-1])
        i, j, k = (t + 1 for t in au.nonzero(as_tuple=True))
        out['u'] = (fu(i, j, k), au[i - 1, j - 1, k - 1],
                    torch.stack([fv(i, j - 1, k), fv(i, j, k), fv(i + 1, j - 1, k), fv(i + 1, j, k)]),
                    torch.stack([fw(i, j, k - 1), fw(i, j, k), fw(i + 1, j, k - 1), fw(i + 1, j, k)]),
                    self.dx * self.dy * self._dz[k - 1])
        av = 0.5 * (a[1:-1, 1:-1] + a[1:-1, 2:])
        i, j, k = (t + 1 for t in av.nonzero(as_tuple=True))
        out['v'] = (fv(i, j, k), av[i - 1, j - 1, k - 1],
                    torch.stack([fu(i - 1, j, k), fu(i, j, k), fu(i - 1, j + 1, k), fu(i, j + 1, k)]),
                    torch.stack([fw(i, j, k - 1), fw(i, j, k), fw(i, j + 1, k - 1), fw(i, j + 1, k)]), None)
        aw = 0.5 * (a[1:-1, 1:-1, :-1] + a[1:-1, 1:-1, 1:])                # the faces between the levels k and k + 1
        i, j, k = (t + 1 for t in aw.nonzero(as_tuple=True))
        out['w'] = (fw(i, j, k), aw[i - 1, j - 1, k - 1],
                    torch.stack([fu(i - 1, j, k), fu(i, j, k), fu(i - 1, j, k + 1), fu(i, j, k + 1)]),
                    torch.stack([fv(i, j - 1, k), fv(i, j, k), fv(i, j - 1, k + 1), fv(i, j, k + 1)]), None)
        return {name: (node.to(dev), (self.drag * lad).to(dev, self.dtype), first.to(dev), second.to(dev),
                       None if volume is None else volume.to(dev))
                for name, (node, lad, first, second, volume) in out.items()}

    def drag_(self, u, v, w, dt):
        """u <- u / (1 + dt drag a |u|) at the nodes with leaves, the speed there from the
        field as it comes in (ghosts current). In place; the ghosts are then stale."""
        fields = {'u': u.view(-1), 'v': v.view(-1), 'w': w.view(-1)}
        others = {'u': ('v', 'w'), 'v': ('u', 'w'), 'w': ('u', 'v')}
        new = {}
        for name, (node, coef, first, second, volume) in self._nodes.items():
            if len(node) == 0:
                continue
            own = fields[name].index_select(0, node)
            a, b = (fields[other].index_select(0, index.reshape(-1)).view(4, -1).mean(dim=0)
                    for other, index in zip(others[name], (first, second)))
            speed = torch.sqrt(own * own + a * a + b * b)
            new[name] = (node, own / (1.0 + dt * coef * speed))
            if name == 'u':                         # what the leaves take from the momentum along x, per unit time
                self.drag_x = ((own - new[name][1]).to(torch.float64) * volume).sum() / dt
        for name, (node, value) in new.items():
            fields[name].index_copy_(0, node, value)

    def diagnostics(self):
        alone = self.slabs is None or self.slabs.size == 1
        total = self.drag_x if alone else self.slabs.total(self.drag_x.reshape(1).clone())[0]
        return {'veg_drag': float(total) / self.plan_area}       # a stress, like form_drag

    def describe(self):
        return (f"Vegetation: {self.n_cells} cells with leaves, leaf area {self.leaf_area:.4g}, "
                f"drag {self.drag:g}" + (", casting shadows" if self.shade else ""))
