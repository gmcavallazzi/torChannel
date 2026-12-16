"""Flow over obstacles: profiles of one or more runs, and the mean flow of the first.

    module load texlive
    python scripts/plot_urban.py results_urban_dns32 results_urban_les32 \
        --labels "DNS h/32" "LES h/32" --out figures_local/urban

Writes <out>_profiles.png and <out>_mean.png, and prints each run's differences
from the FIRST one. Everything is normalised by h and u_tau = sqrt(f Lz), f being the
driving force: the convention of Coceal et al. (2006). Profiles are averages over the
WHOLE plane, buildings counting as zero, like theirs: their total stress is continuous
at roof height, and an average over the fluid alone would jump there. --reference overlays digitised curves from an .npz holding <name>_x and
<name>_z pairs, for the names in REF below.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.size': 11})
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']
# reference curve -> panel
REF = {'U_64': 0, 'uu_64': 1, 'vv_64': 2, 'ww_64': 3, 'rey_64': 4, 'disp_64': 5}


def load(folder):
    d = dict(np.load(os.path.join(folder, 'turbulence_stats.npz')))
    p = os.path.join(folder, 'sgs_stats.npz')
    d['sgs'] = np.load(p)['tau_sgs_xz'] if os.path.exists(p) else np.zeros(len(d['z_f']))
    d['u_ref'] = float(np.sqrt(d['forcing'] * d['Lz']))
    return d


def budget(d):
    """(flux + drag above, applied force above) on z-faces, in u_tau^2.

    Integrating the mean momentum equation down from the lid: whatever body force
    acts above z is carried across z by the fluxes or taken by the buildings.
    """
    above = lambda f: np.append(np.cumsum(f[::-1])[::-1], 0.0)
    flux = -d['uw_reynolds'] - d['uw_dispersive'] + d['tau_viscous'] + d['sgs']
    lhs = flux + above(d['form_drag'] + d['friction_drag'])
    rhs = d['forcing'] * above(d['phi_u'] * d['dz_f'])
    return lhs / d['u_tau'] ** 2, rhs / d['u_tau'] ** 2


def curves(d):
    """The six plane-averaged profiles, in u_ref units, as (z/h, values)."""
    h, u2, zc, zf = d['h_max'], d['u_ref'] ** 2, d['z_c'] / d['h_max'], d['z_f'] / d['h_max']
    return [(zc, d['U_sup'] / d['u_ref']),
            (zc, d['uu_reynolds'] / u2),
            (zc, d['vv_reynolds'] / u2),
            (zf, d['ww_reynolds'] / u2),
            (zf, -(d['uw_reynolds'] - d['sgs']) / u2),
            (zf, -d['uw_dispersive'] / u2)]


def against_reference(d, ref):
    """rms difference from each reference curve, in % of the curve's maximum."""
    out = []
    for (z, f), name in zip(curves(d), REF):
        zr = np.linspace(0.1, 3.9, 200)
        r = np.interp(zr, ref[name + '_z'], ref[name + '_x'])
        out.append(100 * np.sqrt(np.mean((np.interp(zr, z, f) - r) ** 2)) / abs(r).max())
    return out


def profiles(runs, labels, out, ref=None, ref_label=''):
    fig, ax = plt.subplots(2, 3, figsize=(11, 8), sharey=True, constrained_layout=True)
    ax = ax.ravel()
    if ref is not None:
        for name, i in REF.items():
            ax[i].plot(ref[name + '_x'], ref[name + '_z'], color='k', lw=2.2, label=ref_label)
        if 'U_32_x' in ref.files:   # the same DNS at h/32: how much of a gap is grid alone
            ax[0].plot(ref['U_32_x'], ref['U_32_z'], color='k', lw=1.2, ls='--',
                       label=ref_label.split(',')[0] + r', $h/32$')
    for d, lab, c in zip(runs, labels, COLORS):
        for a, (z, f) in zip(ax, curves(d)):
            a.plot(f, z, color=c, lw=1.6, label=lab)
    for a, x, t in zip(ax, (r'$\langle\overline{u}\rangle/u_\tau$',
                            r"$\langle\overline{u'^2}\rangle/u_\tau^2$",
                            r"$\langle\overline{v'^2}\rangle/u_\tau^2$",
                            r"$\langle\overline{w'^2}\rangle/u_\tau^2$",
                            r"$-\langle\overline{u'w'}\rangle/u_\tau^2$",
                            r"$-\langle\tilde{u}\tilde{w}\rangle/u_\tau^2$"),
                       ('Mean velocity', 'Streamwise', 'Lateral', 'Vertical',
                        'Reynolds stress', 'Dispersive stress')):
        a.set(xlabel=x, title=t, ylim=(0, 4))
        a.axhline(1, color='0.6', lw=0.8)
        a.grid(alpha=0.25, lw=0.5)
    ax[0].set_ylabel(r'$z/h$')
    ax[3].set_ylabel(r'$z/h$')
    ax[0].legend(frameon=False, loc='upper left')
    fig.savefig(out + '_profiles.png', dpi=180)


def mean_flow(d, out):
    """Time-mean streamwise velocity with in-plane vectors: plan view and section."""
    h, ut = d['h_max'], d['u_ref']
    nx, ny, nz = d['solid'].shape
    dx, dy = d['Lx'] / nx, d['Ly'] / ny
    u = 0.5 * (d['U'] + np.roll(d['U'], 1, 0)) / ut
    v = 0.5 * (d['V'] + np.roll(d['V'], 1, 1)) / ut
    w = 0.5 * (d['W'] + np.concatenate([np.zeros((nx, ny, 1)), d['W'][:, :, :-1]], 2)) / ut
    x, y, z = (np.arange(nx) + .5) * dx / h, (np.arange(ny) + .5) * dy / h, d['z_c'] / h
    k = int(np.argmin(abs(z - 0.5)))
    j = int(d['solid'][:, :, 0].sum(0).argmax())
    j = int(round(np.flatnonzero(d['solid'][d['solid'][:, j, 0].argmax(), :, 0]).mean()))
    s = max(nx // 32, 1)
    top = z < 2
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True, width_ratios=[1, 1.5])
    for a, f, p, q, b, yy, t in (
            (ax[0], u[:, :, k], u[:, :, k], v[:, :, k], d['solid'][:, :, k], y, r'$z/h=0.5$'),
            (ax[1], u[:, j][:, top], u[:, j][:, top], w[:, j][:, top], d['solid'][:, j][:, top], z[top],
             rf'$y/h={y[j]:.1f}$')):
        f = np.ma.array(f, mask=b)
        m = abs(f).max()
        im = a.pcolormesh(x, yy, f.T, cmap='RdBu_r', vmin=-m, vmax=m, shading='nearest')
        a.set_facecolor('0.45')
        P, Q = (np.ma.array(g, mask=b)[::s, ::s].T for g in (p, q))
        a.quiver(x[::s], yy[::s], P, Q, width=0.0022, color='k')
        a.set(xlabel=r'$x/h$', title=t, aspect='equal')
        fig.colorbar(im, ax=a, label=r'$\overline{u}/u_\tau$', shrink=0.8)
    ax[0].set_ylabel(r'$y/h$')
    ax[1].set_ylabel(r'$z/h$')
    fig.savefig(out + '_mean.png', dpi=180)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+')
    ap.add_argument('--labels', nargs='+')
    ap.add_argument('--out', default='figures_local/urban')
    ap.add_argument('--reference', help='.npz with digitised curves')
    ap.add_argument('--reference-label', default='Reference')
    a = ap.parse_args()
    labels = a.labels or [os.path.basename(os.path.normpath(f)).replace('_', r'\_') for f in a.folders]
    if len(labels) != len(a.folders):
        ap.error('--labels must match the number of folders')
    runs = [load(f) for f in a.folders]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)

    ref = runs[0]
    print(f"{'run':>12} {'n':>6} {'U_b/ut':>7} {'U(h)/ut':>8} {'U_top/ut':>9} {'form %':>7} {'fric %':>7} "
          f"{'ground %':>9} {'budget':>8} {'dU rms %':>9}")
    for d, lab in zip(runs, labels):
        ut, z, T = d['u_ref'], d['z_c'], d['drag_total']
        lhs, rhs = budget(d)
        prof = d['U_sup'] / ut
        base = np.interp(z, ref['z_c'], ref['U_sup'] / ref['u_ref'])
        diff = np.sqrt(np.mean((prof - base) ** 2) / np.mean(base ** 2))
        print(f"{lab:>12} {int(d['n_samples']):6d} {(d['U_sup'] * d['dz_f']).sum() / d['Lz'] / ut:7.3f} "
              f"{np.interp(d['h_max'], z, prof):8.3f} {prof[-1]:9.3f} {100 * d['drag_form'] / T:7.1f} "
              f"{100 * d['drag_friction'] / T:7.1f} {100 * d['drag_ground'] / T:9.1f} "
              f"{abs(lhs - rhs).max():8.4f} {100 * diff:9.2f}")
    cur = np.load(a.reference) if a.reference else None
    if cur is not None:
        print(f"\nrms difference from {a.reference_label}, % of its maximum")
        print(f"{'run':>12} " + ' '.join(f'{n:>8}' for n in REF))
        for d, lab in zip(runs, labels):
            print(f"{lab:>12} " + ' '.join(f'{e:8.1f}' for e in against_reference(d, cur)))
    profiles(runs, labels, a.out, cur, a.reference_label)
    mean_flow(ref, a.out)
    print(f'saved {a.out}_profiles.png, {a.out}_mean.png')


if __name__ == '__main__':
    main()
