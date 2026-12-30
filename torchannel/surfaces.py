"""What a scalar exchanges with the surfaces of the buildings and with the ground.

A surface is made of cell faces: those between a fluid cell and a solid one, and
those of the bottom wall under a fluid cell. Left alone, a face of a building is
insulating (`scalar.py` cuts the fluxes through it) and the ground follows
`scalar.bottom`. Each entry of `scalar.surfaces` selects faces and says what
crosses them, per unit area and time, positive into the fluid:

    value      alpha (value - c) / (d / 2)    the surface is held at `value`, and the
                                              cell centre is half a cell from it
    flux       flux                           whatever the fluid does
    exchange   coefficient (value - c)        a transfer velocity towards `value`

c being the scalar in the fluid cell that touches the face and d the size of that
cell across the face. `value` is `exchange` with the coefficient 2 alpha / d: it
resolves the conduction to the surface, and is only as good as the grid there.
Where the grid does not resolve that layer (a city at metres per cell) give the
flux, or a coefficient.

Faces are named by the side of the building they are on, which is where their
normal points:

    +x  -x  +y  -y     the four sides: `+x` looks downstream, `-x` upstream
    roof  under        the top of a solid cell, and its underside (overhangs)
    ground             the bottom wall, where no building stands
    walls = the four sides, buildings = walls + roof + under (the default), all

An entry takes the faces of its kinds whose centres lie in `box` (periodic in x and
y, ends included, so the box of a building selects that building), that belong to
one of `labels`, and that are in the sun (`lit: true`) or out of it (`lit: false`).
A face is in the sun when it looks towards it and nothing stands between the cell
in front of it and the sun (`obstacles.sun`, `sunlit` below). The label of a face is that of the column of the solid cell
behind it, or of its own column for the ground: `obstacles.labels`, which numbers
the boxes from 1 when the buildings are boxes and comes from a file otherwise.
Where two entries select the same face the later one has it.

Each entry is added to the right-hand side of the cells that touch its faces, after
the kernel, as `S - K c`; a cell that touches several faces has their sum. The
ground faces of an entry are made insulating through the ghost cell and treated
like the others. `fluxes` is what each entry gives the fluid per unit time.

For pictures and checks, `faces` lists every face of this process, with the entry
that has it or -1, and `flux_density` is what crosses each per unit area (both on
the CPU, outside the time loop). `Surfaces([], ...)` just lists the faces.

Config::

    scalar:
      surfaces:
        - {name: sunlit, faces: [-x, roof], labels: [3, 7], type: flux, flux: 0.02}
        - {faces: roof, box: [1, 2, 1, 2, 0, 1], type: value, value: 1.0}
        - {faces: ground, type: exchange, coefficient: 0.01, value: 0.5}
        - {name: sun, faces: all, lit: true, type: exchange, coefficient: 0.01, value: 1.0}
"""
import math

import torch

SIDES = ('+x', '-x', '+y', '-y')
FACES = SIDES + ('roof', 'under', 'ground')
GROUPS = {'walls': SIDES, 'buildings': SIDES + ('roof', 'under'), 'all': FACES}
NEEDS = {'value': ('value',), 'flux': ('flux',), 'exchange': ('coefficient', 'value')}
# the solid cell behind a side face, from the fluid cell, and where the face is in that cell
BEHIND = {'+x': (-1, 0), '-x': (1, 0), '+y': (0, -1), '-y': (0, 1)}
# where each face looks: the normal that points into the fluid
NORMAL = {'+x': (1, 0, 0), '-x': (-1, 0, 0), '+y': (0, 1, 0), '-y': (0, -1, 0),
          'roof': (0, 0, 1), 'under': (0, 0, -1), 'ground': (0, 0, 1)}


def sun_direction(cfg):
    """The unit vector towards the sun from `obstacles.sun`: `direction: [x, y, z]`, or
    `elevation` (degrees above the horizon) and `azimuth` (of the sun as seen from the
    ground, degrees from +x towards +y)."""
    if 'direction' in cfg:
        d = [float(v) for v in cfg['direction']]
    else:
        if 'elevation' not in cfg or 'azimuth' not in cfg:
            raise ValueError("obstacles.sun needs elevation and azimuth, or direction")
        e, a = math.radians(float(cfg['elevation'])), math.radians(float(cfg['azimuth']))
        d = [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]
    size = math.sqrt(sum(v * v for v in d))
    if len(d) != 3 or size == 0.0 or d[2] <= 0.0:
        raise ValueError(f"obstacles.sun: the sun must be above the horizon, direction {d}")
    return tuple(v / size for v in d)


def sunlit(solid, dx, dy, z_f, direction, periodic=False):
    """Which cells see the sun: (nx, ny, nz) bool, False where a solid cell lies on the
    ray from the centre of the cell towards the sun (the solid cells themselves
    included). solid: the cells of the WHOLE domain, a shadow being cast across any
    cut; the sides of the domain let the sun through unless `periodic`. The ray is
    followed in steps of half a cell, so the edge of a shadow is right to a cell."""
    nx, ny, nz = solid.shape
    sx, sy, sz = direction
    z_f = z_f.to(torch.float64).to(solid.device)
    z_c = 0.5 * (z_f[1:] + z_f[:-1])
    filled = solid.any(dim=0).any(dim=0).nonzero()
    lit = ~solid
    if len(filled) == 0:
        return lit
    top = int(filled.max()) + 1                     # levels that hold a solid cell: below this one
    step = 0.5 / max(abs(sx) / dx, abs(sy) / dy, sz / float((z_f[1:] - z_f[:-1])[:top].min()))
    below = torch.cat([solid[:, :, :top], torch.zeros_like(solid[:, :, :1])], dim=2)    # and one clear level
    shaded = torch.zeros_like(below[:, :, :top])
    last, m = None, 0
    while True:
        m += 1
        height = z_c[:top] + m * step * sz
        if float(height[0]) >= float(z_f[top]):     # the lowest ray is above every roof
            break
        level = (torch.searchsorted(z_f, height, right=True) - 1).clamp(max=top)
        di, dj = math.floor(0.5 + m * step * sx / dx), math.floor(0.5 + m * step * sy / dy)
        now = (di, dj, level)
        if last is not None and last[:2] == now[:2] and bool((last[2] == level).all()):
            continue
        last = now
        if periodic:
            there = below.roll((-di, -dj), (0, 1))
        else:                                       # below[i + di, j + dj], nothing beyond the sides
            there = torch.zeros_like(below)
            if abs(di) < nx and abs(dj) < ny:
                there[max(-di, 0):nx - max(di, 0), max(-dj, 0):ny - max(dj, 0)] = \
                    below[max(di, 0):nx - max(-di, 0), max(dj, 0):ny - max(-dj, 0)]
        shaded |= there.index_select(2, level)
    lit[:, :, :top] &= ~shaded
    return lit


def _entry(n, cfg):
    """One entry of the list, checked: (name, kinds, box, labels, type, numbers)."""
    where = f"scalar.surfaces[{n}]"
    known = {'name', 'faces', 'box', 'labels', 'label', 'lit', 'type', 'value', 'flux', 'coefficient'}
    if set(cfg) - known:
        raise ValueError(f"{where}: unknown keys {sorted(set(cfg) - known)}")
    kind = cfg.get('type')
    if kind not in NEEDS:
        raise ValueError(f"{where}: type must be value, flux or exchange, not {kind!r}")
    missing = [k for k in NEEDS[kind] if k not in cfg]
    if missing:
        raise ValueError(f"{where}: type {kind} needs {' and '.join(missing)}")
    faces = cfg.get('faces', 'buildings')
    kinds = []
    for f in ([faces] if isinstance(faces, str) else faces):
        if f not in FACES and f not in GROUPS:
            raise ValueError(f"{where}: unknown face {f!r} ({', '.join(FACES + tuple(GROUPS))})")
        kinds += GROUPS.get(f, (f,))
    box = cfg.get('box')
    if box is not None:
        box = [float(b) for b in box]
        if len(box) != 6:
            raise ValueError(f"{where}: box is [x0, x1, y0, y1, z0, z1]")
    labels = cfg.get('labels', cfg.get('label'))
    if labels is not None:
        labels = [int(v) for v in (labels if isinstance(labels, (list, tuple)) else [labels])]
    numbers = {k: float(cfg.get(k, 0.0)) for k in ('value', 'flux', 'coefficient')}
    if kind == 'exchange' and numbers['coefficient'] < 0.0:
        raise ValueError(f"{where}: the coefficient cannot be negative")
    lit = cfg.get('lit')
    if lit is not None and not isinstance(lit, bool):
        raise ValueError(f"{where}: lit is true or false, not {lit!r}")
    return str(cfg.get('name', f'surface{n}')), sorted(set(kinds)), box, labels, kind, numbers, lit


class Surfaces:

    def __init__(self, entries, alpha, nx, ny, nz, dx, dy, dz_f, device, dtype,
                 solid_ghosted=None, labels=None, origin=(0, 0), whole=None, slabs=None, sun=None):
        """nx, ny: this process's cells, `origin` their place in the domain of `whole`
        = (nx, ny) cells. solid_ghosted: the solid cells with a layer more in x and y
        (None: no buildings). labels: one integer per column of the whole domain.
        sun: (the unit vector towards it, the cells of this process that see it), as
        `Obstacles.sun` has them, for the entries with `lit`."""
        D = torch.float64
        whole = (nx, ny) if whole is None else tuple(whole)
        Lx, Ly = whole[0] * dx, whole[1] * dy
        dz = dz_f.to(D).cpu()
        z_f = torch.cat([torch.zeros(1, dtype=D), torch.cumsum(dz, 0)])
        entries = [_entry(n, e) for n, e in enumerate(entries)]
        self.names = [e[0] for e in entries]
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"scalar.surfaces: the names must differ, {self.names}")
        if labels is None and any(e[3] is not None for e in entries):
            raise ValueError("scalar.surfaces: labels need obstacles with boxes, or obstacles.labels")
        if sun is None and any(e[6] is not None for e in entries):
            raise ValueError("scalar.surfaces: lit needs the sun, obstacles.sun")

        # -- every face of this process: its fluid cell, its centre, its label
        g = (torch.zeros(nx + 2, ny + 2, nz, dtype=torch.bool) if solid_ghosted is None
             else solid_ghosted.cpu())
        s = g[1:-1, 1:-1]
        none, floor = torch.zeros_like(s[:, :, :1]), torch.zeros_like(s)
        floor[:, :, 0] = True
        behind = {'+x': g[:-2, 1:-1], '-x': g[2:, 1:-1], '+y': g[1:-1, :-2], '-y': g[1:-1, 2:],
                  'roof': torch.cat([none, s[:, :, :-1]], 2), 'under': torch.cat([s[:, :, 1:], none], 2),
                  'ground': floor}
        cols = {k: [] for k in ('kind', 'i', 'j', 'k', 'x', 'y', 'z', 'label', 'inv_d', 'lit')}
        for n, kind in enumerate(FACES):
            i, j, k = (~s & behind[kind]).nonzero(as_tuple=True)
            I, J = i + origin[0], j + origin[1]             # in the cells of the domain
            x, y, z = (I.to(D) + 0.5) * dx, (J.to(D) + 0.5) * dy, 0.5 * (z_f[k] + z_f[k + 1])
            di, dj = BEHIND.get(kind, (0, 0))
            if kind in ('+x', '-x'):
                x, d = (I + (di > 0)).to(D) * dx, torch.full_like(x, dx)
            elif kind in ('+y', '-y'):
                y, d = (J + (dj > 0)).to(D) * dy, torch.full_like(y, dy)
            else:
                z, d = {'roof': z_f[k], 'under': z_f[k + 1], 'ground': torch.zeros_like(z)}[kind], dz[k]
            label = (torch.zeros_like(i) if labels is None
                     else labels.cpu()[(I + di) % whole[0], (J + dj) % whole[1]])
            if sun is None:
                lit = torch.zeros_like(i, dtype=torch.bool)
            else:                                           # it looks at the sun, and the cell in front sees it
                looks = sum(a * b for a, b in zip(NORMAL[kind], sun[0])) > 1e-12
                lit = sun[1].cpu()[i, j, k] if looks else torch.zeros_like(i, dtype=torch.bool)
            for name, column in zip(cols, (torch.full_like(i, n), i, j, k, x, y, z, label, 1.0 / d, lit)):
                cols[name].append(column)
        f = {name: torch.cat(parts) for name, parts in cols.items()}
        volume = dx * dy * dz[f['k']]

        # -- which entry has each face
        def within(x, lo, hi, period):
            tol = 1e-9 * period
            return torch.remainder(x - lo + tol, period) <= (hi - lo) + 2.0 * tol

        owner = torch.full_like(f['kind'], -1)
        found = torch.zeros(len(entries), dtype=D)
        for n, (name, kinds, box, chosen_labels, kind, numbers, lit) in enumerate(entries):
            chosen = torch.isin(f['kind'], torch.tensor([FACES.index(k) for k in kinds]))
            if box is not None:
                tol = 1e-9 * float(z_f[-1])
                chosen &= (within(f['x'], box[0], box[1], Lx) & within(f['y'], box[2], box[3], Ly)
                           & (f['z'] >= box[4] - tol) & (f['z'] <= box[5] + tol))
            if chosen_labels is not None:
                chosen &= torch.isin(f['label'], torch.tensor(chosen_labels))
            if lit is not None:
                chosen &= f['lit'] == lit
            found[n] = int(chosen.sum())
            owner[chosen] = n
        self.entries = [{'name': e[0], 'type': e[4], **e[5]} for e in entries]
        self.faces = {'kind': f['kind'], 'i': f['i'], 'j': f['j'], 'k': f['k'], 'owner': owner, 'lit': f['lit']}
        mine = owner >= 0
        self._mine = mine
        owner, volume = owner[mine], volume[mine]
        f = {name: column[mine] for name, column in f.items()}

        # -- per face: S - K c into the cell, K and S per unit volume of the cell
        number = lambda key: torch.tensor([e[5][key] for e in entries], dtype=D)[owner]
        held = torch.tensor([e[4] == 'value' for e in entries], dtype=torch.bool)[owner]
        passive = torch.tensor([e[4] == 'flux' for e in entries], dtype=torch.bool)[owner]
        k_exchange = torch.where(held | passive, torch.zeros_like(volume), number('coefficient') * f['inv_d'])
        K = torch.where(held, 2.0 * alpha * f['inv_d'] ** 2, k_exchange)
        S = K * number('value') + torch.where(passive, number('flux') * f['inv_d'], torch.zeros_like(K))

        self._per_area = (S / f['inv_d'], K / f['inv_d'])       # of each face, on the CPU

        in_c = ((f['i'] + 1) * (ny + 2) + f['j'] + 1) * (nz + 2) + f['k'] + 1      # c has ghosts
        in_rhs = (f['i'] * ny + f['j']) * nz + f['k']
        cells, face_cell = torch.unique(in_rhs, return_inverse=True)
        per_cell = lambda t: torch.zeros(len(cells), dtype=D).index_add_(0, face_cell, t)
        first = torch.zeros(len(cells), dtype=torch.long).index_copy_(0, face_cell, in_c)
        self._rhs_cells = cells.to(device)
        self._c_cells = first.to(device)
        self._K = per_cell(K).to(device, dtype)
        self._S = per_cell(S).to(device, dtype)
        # what the explicit step must resolve beyond the diffusion: the largest rate of a cell
        self.rate = float(per_cell(k_exchange).max()) if len(cells) else 0.0

        # -- the ground under an entry: insulating for the kernel, through the ghost cell
        ground = f['kind'] == FACES.index('ground')
        self._ghost = (in_c[ground] - 1).to(device)
        self._above = in_c[ground].to(device)

        # -- for `fluxes`: per entry, the constant part and the part that follows c
        n = len(entries)
        self._face_c, self._face_owner = in_c.to(device), owner.to(device)
        self._face_kv = (K * volume).to(device)
        self._constant = torch.zeros(n, dtype=D).index_add_(0, owner, S * volume).to(device)
        totals = torch.cat([found, torch.zeros(n, dtype=D).index_add_(0, owner, volume * f['inv_d'])])
        totals = totals.to(device)
        if slabs is not None and slabs.size > 1:
            totals = slabs.total(totals)
        self.areas = [float(a) for a in totals[n:]]
        for name, count in zip(self.names, totals[:n]):
            if count == 0:
                raise ValueError(f"scalar.surfaces: '{name}' selects no face")

    def apply_bc(self, c):
        """No flux through the ground faces of the entries: the ghost takes the value
        of the cell above. After the walls' own conditions."""
        if len(self._ghost):
            flat = c.view(-1)
            flat.index_copy_(0, self._ghost, flat.index_select(0, self._above))

    def add_to(self, out, c, scale=1.0, ghosted=False):
        """out += scale (S - K c) on the cells that touch a surface. out: the cells
        (nx, ny, nz), or with `ghosted` a field like c."""
        if len(self._rhs_cells):
            given = torch.addcmul(self._S, self._K, c.view(-1).index_select(0, self._c_cells), value=-1.0)
            if scale != 1.0:
                given.mul_(scale)
            out.view(-1).index_add_(0, self._c_cells if ghosted else self._rhs_cells, given)

    def fluxes(self, c):
        """What each entry gives the fluid per unit time through this process's faces
        (the scalar times volume over time): 1-D, float64, in the order of `names`."""
        here = c.view(-1).index_select(0, self._face_c).to(torch.float64)
        return self._constant.clone().index_add_(0, self._face_owner, -self._face_kv * here)

    def flux_density(self, c):
        """What crosses each face of `faces` per unit area and time, into the fluid:
        1-D, float64, on the CPU, zero where no entry has the face. Not for the time loop."""
        source, rate = self._per_area
        here = c.reshape(-1).cpu().index_select(0, self._face_c.cpu()).to(torch.float64)
        out = torch.zeros(len(self._mine), dtype=torch.float64)
        out[self._mine] = source - rate * here
        return out

    def describe(self):
        return ", ".join(f"{name} ({area:.4g})" for name, area in zip(self.names, self.areas))
