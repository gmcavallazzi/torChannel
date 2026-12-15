"""Compare channel LES runs with published DNS: U+, rms, and the stress balance.

    module load texlive
    python scripts/plot_les_channel.py results_les395_wale results_les395_nomodel \
        --labels WALE "No model" --reference mkm395 --out figures_local/les395.png

The third panel is the check that matters for an LES: resolved + SGS + viscous
shear stress must add up to the straight line 1 - z/delta. u_tau is taken from the
wall gradient of the mean profile, independently of that balance.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.size': 11})
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'torchannel', 'data', 'reference')
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']


def reference(name):
    rows = [l for l in open(os.path.join(DATA, name + '.csv')) if not l.startswith('#')]
    cols = rows[0].strip().split(',')
    a = np.array([[float(x) for x in r.split(',')] for r in rows[1:]])
    return dict(zip(cols, a.T))


def load(folder):
    """Closed channel, folded about the centreline, in wall units."""
    d = np.load(os.path.join(folder, 'turbulence_stats.npz'))
    if str(d['top_wall_bc_type']) != 'dirichlet':
        sys.exit(f'{folder}: closed channels only')
    nu, delta, z = float(d['nu']), float(d['delta']), d['z_c']
    n = len(z) // 2
    even = lambda f: 0.5 * (f[:n] + f[::-1][:n])
    odd = lambda f: 0.5 * (f[:n] - f[::-1][:n])
    U = even(d['U_mean'])
    ut = np.sqrt(nu * U[0] / z[0])
    r = dict(z=z[:n] / delta, zp=z[:n] * ut / nu, U=U / ut, uw=-odd(d['uw_mean']) / ut ** 2,
             u_tau=ut, Re_tau=ut * delta / nu)
    for k in ('uu', 'vv', 'ww'):
        r[k] = np.sqrt(even(d[k + '_mean'])) / ut
    zf = np.concatenate([[0.0], np.cumsum(d['dz_f'])])
    dU = np.diff(np.concatenate([[-d['U_mean'][0]], d['U_mean'], [-d['U_mean'][-1]]]))
    zg = np.concatenate([[-z[0]], z, [2 * zf[-1] - z[-1]]])
    visc = nu * dU / np.diff(zg)
    sgs = np.zeros_like(zf)
    path = os.path.join(folder, 'sgs_stats.npz')
    if os.path.exists(path):
        sgs = np.load(path)['tau_sgs_xz']
    r['visc'] = odd(0.5 * (visc[1:] + visc[:-1])) / ut ** 2
    r['sgs'] = odd(0.5 * (sgs[1:] + sgs[:-1])) / ut ** 2
    if 'uw_face_mean' in d and int(d['n_face_samples']) == int(d['n_samples']):
        # All three terms on the z-faces, where the solver balances them.
        tot = visc + sgs - d['uw_face_mean']
        r['zt'], r['tot'] = zf[:n + 1] / delta, 0.5 * (tot - tot[::-1])[:n + 1] / ut ** 2
    else:
        print(f'{folder}: no face-based <u\'w\'>; expect a near-wall kink in the total stress')
        r['zt'], r['tot'] = r['z'], r['uw'] + r['visc'] + r['sgs']
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+')
    ap.add_argument('--labels', nargs='+')
    ap.add_argument('--reference', default='mkm395')
    ap.add_argument('--out', default='figures_local/les_channel.png')
    a = ap.parse_args()
    labels = a.labels or [os.path.basename(os.path.normpath(f)).replace('_', r'\_') for f in a.folders]
    if len(labels) != len(a.folders):
        ap.error('--labels must match the number of folders')
    ref, runs = reference(a.reference), [load(f) for f in a.folders]
    ref_Re = ref['z_plus'][-1] / ref['z_delta'][-1]

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    ax[0].semilogx(ref['z_plus'][1:], ref['U_plus'][1:], 'k--', lw=1.4, label='DNS')
    for i, k in enumerate(('uu', 'vv', 'ww')):
        ax[1].plot(ref['z_plus'], np.sqrt(ref[k + '_plus']), 'k--', lw=1.4, label='DNS' if i == 0 else None)
    ax[2].plot([0, 1], [1, 0], 'k:', lw=1.2, label=r'$1-z/\delta$')
    ax[2].plot(ref['z_delta'], -ref['uw_plus'], 'k--', lw=1.4, label=r"DNS $-\overline{u'w'}$")
    print(f"{'run':>12} {'Re_tau':>8} {'err %':>7} {'Uc+':>7} {'err %':>7} {'max u_rms':>10} {'err %':>7} {'stress residual':>16}")
    for r, lab, c in zip(runs, labels, COLORS):
        ax[0].semilogx(r['zp'], r['U'], color=c, lw=1.8, label=lab)
        for k in ('uu', 'vv', 'ww'):
            ax[1].plot(r['zp'], r[k], color=c, lw=1.8)
        ax[2].plot(r['zt'], r['tot'], color=c, lw=1.8, label=lab + ' total')
        ax[2].plot(r['z'], r['uw'], color=c, lw=1.0)
        resid = np.abs(r['tot'] - (1 - r['zt'])).max()
        uc, um = ref['U_plus'][-1], np.sqrt(ref['uu_plus']).max()
        print(f"{lab:>12} {r['Re_tau']:8.1f} {100 * (r['Re_tau'] / ref_Re - 1):7.1f} {r['U'][-1]:7.2f} "
              f"{100 * (r['U'][-1] / uc - 1):7.1f} {r['uu'].max():10.3f} {100 * (r['uu'].max() / um - 1):7.1f} {resid:16.4f}")
    ax[0].set(xlabel=r'$z^+$', ylabel=r'$U^+$', title='Mean velocity', xlim=(1, ref_Re))
    ax[1].set(xlabel=r'$z^+$', ylabel=r"$u'^+,\ v'^+,\ w'^+$", title='Fluctuations', xlim=(0, 200), ylim=(0, None))
    ax[2].set(xlabel=r'$z/\delta$', ylabel=r'$\tau^+$', title='Shear stress', xlim=(0, 1), ylim=(0, 1.1))
    ax[0].legend(frameon=False)
    ax[2].legend(frameon=False, fontsize=9)
    for x in ax:
        x.grid(alpha=0.25, lw=0.5)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig.savefig(a.out, dpi=180)
    print('saved', a.out)


if __name__ == '__main__':
    main()
