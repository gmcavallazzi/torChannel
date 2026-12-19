"""Compare a canopy run with Monti et al. (2022), wall-normal canopy.

    python scripts/compare_monti.py results_canopy_paper

Works during the run too, on the last checkpoint. Writes <run>/compare_monti.png.

The case is set by the solidity, the domain, U_b = 1 and nu (Re_b = 6000); the force
and the profiles are what has to match. Re_tau = u_tau H / nu is printed for each
choice of u_tau: at the bed, from the total stress at the tips, from the force at the
virtual origin, and from the whole force, sqrt(f H).
"""
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from plot_statistics import _add_plane_mean_variance   # noqa: E402

plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.size': 13})

FORCE, TIP, VIRTUAL_ORIGIN = 0.0387, 0.25, 0.1316       # H = U_b = 1
NU = 1 / 6000


def main(folder):
    with open(os.path.join(ROOT, 'torchannel/data/reference/monti2022_canopy.csv')) as fh:
        rows = [line for line in fh if not line.startswith('#')]
    ref = np.genfromtxt(rows, delimiter=',', names=True)
    s = np.load(os.path.join(folder, 'turbulence_stats_state.npz'))
    series = np.load(os.path.join(folder, 'timeseries.npz'))
    n, z = int(s['n_samples']), s['z_c']
    if n == 0:
        raise SystemExit('no statistics yet')
    U = s['U_sum'] / n
    uu, vv, ww, uw = _add_plane_mean_variance(s, n, U, *(s[f'{q}_sum'] / n for q in ('uu', 'vv', 'ww', 'uw')))

    # the force over the sampling window: its length in time is what the samples span
    t, f = series['time'], series['forcing']
    late = series['step'] > series['step'][-1] - n * int(sys.argv[2] if len(sys.argv) > 2 else 100)
    force = f[late].mean()
    u_tau = np.sqrt(force * (1 - VIRTUAL_ORIGIN))
    run = {'u_rms': np.sqrt(uu) / u_tau, 'v_rms': np.sqrt(vv) / u_tau, 'w_rms': np.sqrt(ww) / u_tau, 'U': U}

    print(f"{n} samples, t = {t[late][0]:.2f} to {t[-1]:.2f}\n")
    print(f"{'':28s}{'Monti':>9s}{'run':>9s}{'diff':>8s}")
    rows = [('driving force', FORCE, force), ('U at the tips', np.interp(TIP, ref['z'], ref['U']), np.interp(TIP, z, U)),
            ('U mid-canopy', np.interp(TIP / 2, ref['z'], ref['U']), np.interp(TIP / 2, z, U)),
            ('U at the free surface', ref['U'][-1], U[-1])]
    rows += [(f"max {q[0]}' above the tips", ref[q][ref['z'] > TIP].max(), run[q][z > TIP].max())
             for q in ('u_rms', 'v_rms', 'w_rms')]
    for name, a, b in rows:
        print(f"{name:28s}{a:9.4f}{b:9.4f}{b / a - 1:+8.1%}")

    total = np.interp(TIP, z, NU * np.gradient(U, z) - uw)
    print("\nRe_tau of the run, by friction velocity")
    for name, value in (('bed shear', np.sqrt(NU * U[0] / z[0])), ('total stress at the tips', np.sqrt(total)),
                        ('force at the virtual origin', u_tau), ('whole force', np.sqrt(force))):
        print(f"  {name:28s}{value / NU:8.1f}")

    fig, (ax_f, ax_u, ax_r) = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    ax_f.plot(t, f, 'k-', lw=1.2, label='run')
    ax_f.axhline(FORCE, color='C3', lw=1.5, label='Monti et al.')
    ax_f.axvline(t[late][0], color='gray', lw=0.8, ls=':')
    ax_f.set(title='Driving Force', xlabel='$t U_b / H$', ylabel='$f H / U_b^2$')
    ax_f.set_ylim(0, 2.5 * FORCE)
    ax_f.legend(frameon=False)
    ax_u.plot(U, z, 'k-', lw=1.8, label='run')
    ax_u.plot(ref['U'], ref['z'], 'ko', ms=4, mfc='none', label='Monti et al.')
    ax_u.set(title='Mean Velocity', xlabel='$U / U_b$', ylabel='$z / H$')
    ax_u.legend(frameon=False)
    for q, color in (('u_rms', 'k'), ('v_rms', 'C0'), ('w_rms', 'C3')):
        ax_r.plot(run[q], z, color=color, lw=1.8, label=f"${q[0]}'$")
        ax_r.plot(ref[q], ref['z'], 'o', color=color, ms=4, mfc='none')
    ax_r.set(title='Velocity Fluctuations', xlabel=r'rms $/ u_{\tau,out}$', ylabel='$z / H$')
    ax_r.legend(frameon=False)
    for ax in (ax_u, ax_r):
        ax.axhline(TIP, color='gray', lw=0.8, ls='--')
        ax.set_ylim(0, 1)
    path = os.path.join(folder, 'compare_monti.png')
    fig.savefig(path, dpi=150)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
