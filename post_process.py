"""Figures of one saved field and of the time series of a run.

    python post_process.py results/fields.npz --config config.yaml
    python post_process.py results/timeseries.npz --timeseries-only --config config.yaml

The first writes slices of u, v, w in the three planes, the mean profile and the time
series; the second only the time series. Re_tau needs --config, for nu and delta.
"""
import argparse
import os

import matplotlib

matplotlib.use('Agg')  # files only, never a display
import matplotlib.pyplot as plt
import numpy as np
import yaml

plt.rcParams.update({
    'text.usetex': True, 'font.family': 'serif', 'font.serif': ['Computer Modern'],
    'axes.labelsize': 14, 'axes.titlesize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
    'legend.fontsize': 12, 'figure.titlesize': 16, 'text.latex.preamble': r'\usepackage{amsmath}'})


def outer_scale(config):
    """delta in Re_tau = u_tau delta / nu, with the conventions of the solver."""
    Lz = config['domain']['Lz']
    canopy, obstacles = config.get('canopy') or {}, config.get('obstacles') or {}
    if canopy.get('enabled', False):
        return Lz - float(canopy.get('h', 0.25))
    if obstacles.get('enabled', False):
        raise SystemExit("post_process.py does not know the drag of obstacles: "
                         "use scripts/plot_urban.py")
    top = (config.get('boundary_conditions') or {}).get('top_wall') or {}
    return Lz if top.get('type') == 'neumann' else Lz / 2.0


def load_interior(path):
    """The field without ghosts: {name: (values, x, y, z)} with the coordinates of the
    nodes of each component, plus the open file.

    u is on x-faces, v on y-faces and w on z-faces, everything else at cell centres.
    Along x and y the first face is the periodic copy of the last one.
    """
    d = np.load(path)
    nx, ny, nz = d['u'].shape[0] - 1, d['v'].shape[1] - 1, d['w'].shape[2] - 1
    dx, dy = float(d['Lx']) / nx, float(d['Ly']) / ny
    x_c, y_c, z_c = (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy, d['z_c'][1:nz+1]
    x_f, y_f = (np.arange(nx) + 1.0) * dx, (np.arange(ny) + 1.0) * dy
    return {'u': (d['u'][1:nx+1, 1:ny+1, 1:nz+1], x_f, y_c, z_c),
            'v': (d['v'][1:nx+1, 1:ny+1, 1:nz+1], x_c, y_f, z_c),
            'w': (d['w'][1:nx+1, 1:ny+1, :], x_c, y_c, d['z_f'])}, d


def plot_slices(fields, d, folder, z=None):
    """One image per plane, with u, v and w; the planes cross the middle of the domain,
    or the height z for the xy one."""
    at = (float(d['Lx']) / 2, float(d['Ly']) / 2, float(d['z_f'][-1]) / 2 if z is None else z)
    for normal, plane, size in ((2, (0, 1), (10, 12)), (1, (0, 2), (10, 8)), (0, (1, 2), (6, 8))):
        a, b = ('xyz'[i] for i in plane)
        fig, axes = plt.subplots(3, 1, figsize=size, constrained_layout=True)
        for ax, (name, (f, *coords)), cmap in zip(axes, fields.items(), ('plasma', 'seismic', 'RdBu_r')):
            cut = int(np.argmin(np.abs(coords[normal] - at[normal])))
            im = ax.pcolormesh(coords[plane[0]], coords[plane[1]], np.take(f, cut, axis=normal).T,
                               shading='gouraud', cmap=cmap, rasterized=True)
            fig.colorbar(im, ax=ax, shrink=0.9, label=f'${name}$')
            ax.set(title=f'${name}$', xlabel=f'${a}$', ylabel=f'${b}$', aspect='equal')
            if name == 'u':         # heights differ from cell to cell: name the one shown
                where = coords[normal][cut]
        fig.suptitle(f'${"xyz"[normal]} = {where:.3f}$, $t = {float(d["time"]):.3f}$')
        _save(fig, folder, f'post_slices_{a}{b}.png')


def plot_profile(fields, folder):
    u, _, _, z = fields['u']
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.plot(u.mean(axis=(0, 1)), z, 'ko-', linewidth=1.5, markersize=3, markevery=2)
    ax.set(xlabel=r'$\langle u \rangle$', ylabel='$z$', title='Mean Velocity')
    ax.grid(True, linestyle='--', alpha=0.6)
    _save(fig, folder, 'post_profile.png')


def plot_timeseries(path, folder, t_start, nu=None, delta=None):
    """Bulk and friction velocity and body force, with averages for t > t_start.

    In a steady flow the force balances the wall drag, u_tau^2 = f delta: the last panel
    and the two values of Re_tau show how far from it the run is.
    """
    if not os.path.exists(path):
        print(f"WARNING: no time series at {path}")
        return
    ts = np.load(path)
    t, u_tau, force = ts['time'], ts['u_tau'], ts['forcing']
    late = t > t_start
    if not late.any():
        print(f"WARNING: No data points found for t > {t_start}")
    else:
        mean = u_tau[late].mean()
        print(f"\nAverages for t > {t_start} ({late.sum()} points)\n  u_tau, wall gradient: {mean:.6e}")
        if delta is not None:
            balance = np.sqrt(max(force[late].mean() * delta, 0.0))
            print(f"  u_tau, body force:    {balance:.6e}  ({balance / mean - 1:+.2%})")
            if nu is not None:
                print(f"  Re_tau: {mean * delta / nu:.2f} and {balance * delta / nu:.2f}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    panels = [('Bulk Velocity', [(ts['u_bulk'], 'b', r'$u_b$')]),
              ('Friction Velocity', [(u_tau, 'r', r'$u_\tau$')]),
              ('Body Force', [(force, 'g', '$f$')])]
    if delta is not None:
        panels.append(('Momentum Balance', [(force * delta, 'orange', r'$f \delta$'),
                                            (u_tau ** 2, 'teal', r'$u_\tau^2$')]))
    for ax, (title, curves) in zip(axes.flat, panels):
        for y, color, label in curves:
            ax.plot(t, y, color=color, linewidth=1.5, label=label)
        ax.set(title=title, xlabel='$t$')
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(frameon=False)
    for ax in axes.flat[len(panels):]:
        ax.axis('off')
    _save(fig, folder, 'post_timeseries.png')


def _save(fig, folder, name):
    path = os.path.join(folder, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('file', nargs='?', help='fields*.npz, or timeseries.npz with --timeseries-only '
                                           '(default: the one in results/)')
    p.add_argument('--config', help='config file of the run, for nu and delta')
    p.add_argument('--Re', type=float, help='1/nu, instead of the value in the config')
    p.add_argument('--out', help='output folder (default: that of the input)')
    p.add_argument('--timeseries-only', action='store_true', help='plot only the time series')
    p.add_argument('--t-threshold', type=float, default=50.0,
                   help='start of the averages of the time series (default: 50)')
    p.add_argument('--canopy_h', type=float, help='height of the xy slice (default: mid-height)')
    args = p.parse_args()

    nu = delta = None
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
        nu, delta = 1.0 / config['flow']['Re'], outer_scale(config)
    if args.Re is not None:
        nu = 1.0 / args.Re

    path = args.file or f"results/{'timeseries' if args.timeseries_only else 'fields'}.npz"
    source = os.path.dirname(path) or '.'
    folder = args.out or source
    os.makedirs(folder, exist_ok=True)
    plot_timeseries(path if args.timeseries_only else os.path.join(source, 'timeseries.npz'),
                    folder, args.t_threshold, nu, delta)
    if not args.timeseries_only:
        fields, d = load_interior(path)
        plot_slices(fields, d, folder, z=args.canopy_h)
        plot_profile(fields, folder)


if __name__ == "__main__":
    main()
