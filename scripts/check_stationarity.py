"""Has a run settled? Plot its history and judge it, after the fact.

    module load texlive
    python scripts/check_stationarity.py results_urban_les32            # spin-up done?
    python scripts/check_stationarity.py results_urban_les32 --t-stats 50

Writes <folder>/history.png. Without --t-stats the second half of the record is
judged. The numbers come from timeseries.npz; for each signal,

  t0     end of the transient by the MSER rule (White 1997): the truncation that
         minimises the standard error of the mean of what is left. A t0 in the
         second half of the record means "no plateau found".
  tau    integral time scale from the autocorrelation, which sets how many
         INDEPENDENT samples the averaging window holds. Consecutive samples are
         strongly correlated, so a naive standard error is far too small.
  drift  (second-half mean - first-half mean) in units of its own standard error.
         |drift| > 2 means the two halves disagree by more than chance.

A flat history does NOT prove turbulence: a channel stuck in steady streamwise
vortices looks perfectly converged. So the last checkpoint is examined too, for the
share of the u-fluctuation that does not vary in x. It is 1 for such a state and
0.1 - 0.3 in a turbulent channel. (Skipped with obstacles, which force variation.)

Finally, check that the averaged total stress is linear in height: plot scripts.
"""
import argparse
import os

import numpy as np


def mser(x, n_batches=200):
    """Index at which to truncate x, from batch means."""
    m = max(len(x) // n_batches, 1)
    b = x[:len(x) // m * m].reshape(-1, m).mean(axis=1)
    n = len(b)
    keep = n - np.arange(n)
    tail = np.cumsum(b[::-1])[::-1] / keep
    tail2 = np.cumsum(b[::-1] ** 2)[::-1] / keep
    score = (tail2 - tail ** 2) / keep
    return int(np.argmin(score[:max(n - 5, 1)])) * m      # the last few are noise


def integral_time(x, dt):
    """Integral of the autocorrelation up to its first zero crossing."""
    y = x - x.mean()
    n = len(y)
    f = np.fft.rfft(y, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    if r[0] <= 0:
        return dt
    r = r / r[0]
    cross = np.flatnonzero(r <= 0)
    return dt * (0.5 + r[1:cross[0] if len(cross) else n].sum())


def analyse(t, x, t_stats):
    """t is resampled uniformly first: dt is adaptive."""
    tu = np.linspace(t[0], t[-1], len(t))
    x = np.interp(tu, t, x)
    dt = tu[1] - tu[0]
    t0 = tu[mser(x)]
    w = x[tu >= t_stats]
    # Remove a linear trend before estimating the noise level: a drift would
    # otherwise inflate the very error bar it is judged against.
    s = np.arange(len(w))
    res = w - np.polyval(np.polyfit(s, w, 1), s)
    tau = integral_time(res, dt)
    halves = np.array_split(w, 2)
    n_ind = max(len(w) * dt / (2 * tau), 1.0)
    se = res.std() / np.sqrt(n_ind)
    drift = (halves[1].mean() - halves[0].mean()) / (2 * se) if se > 0 else 0.0
    return dict(t0=t0, tau=tau, n_ind=n_ind, mean=w.mean(), se=se, drift=drift,
                plateau=t0 < 0.5 * (tu[0] + tu[-1]))


def x_uniform_share(folder):
    """Largest share, over height, of var(u) carried by the streamwise mean."""
    d = np.load(os.path.join(folder, 'fields.npz'))
    u = d['u'][1:, 1:-1, 1:-1]
    q = u - u.mean(axis=(0, 1))
    nz = q.shape[2]
    return np.median(((q.mean(0) ** 2).mean(0) / (q ** 2).mean((0, 1)))[nz // 8:nz // 2])


def plot(folder, t, d, results, t_stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.size': 11})
    tex = dict(u_bulk='$U_b$', u_tau=r'$u_\tau$', forcing='$f$',
               form_drag='$D_p$', fric_drag=r'$D_\nu$')
    fig, ax = plt.subplots(len(results), 1, figsize=(8, 1.9 * len(results)), sharex=True,
                           constrained_layout=True, squeeze=False)
    for a, (k, r) in zip(ax[:, 0], results.items()):
        a.plot(t, d[k], color='#0072B2', lw=1)
        a.axvspan(t_stats, t[-1], color='0.92', zorder=0)
        a.axvline(r['t0'], color='#D55E00', ls='--', lw=1.2, label='$t_0$')
        a.hlines(r['mean'], t_stats, t[-1], color='k', lw=1)
        late = d[k][t > t[0] + 0.1 * (t[-1] - t[0])]         # hide the start-up spike
        pad = 0.15 * np.ptp(late)
        a.set(ylabel=tex[k], ylim=(late.min() - pad, late.max() + pad))
        a.grid(alpha=0.25, lw=0.5)
    ax[0, 0].legend(frameon=False, loc='upper right')
    ax[-1, 0].set_xlabel('$t$')
    out = os.path.join(folder, 'history.png')
    fig.savefig(out, dpi=160)
    print('saved', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--t-stats', type=float, help='start of averaging (default: half way)')
    a = ap.parse_args()
    d = np.load(os.path.join(a.folder, 'timeseries.npz'))
    t = d['time']
    if a.t_stats is None:
        a.t_stats = 0.5 * (t[0] + t[-1])
    if (t >= a.t_stats).sum() < 20:
        raise SystemExit(f"only {(t >= a.t_stats).sum()} samples after t = {a.t_stats}")
    print(f"{a.folder}: t = {t[0]:.1f} .. {t[-1]:.1f}, averaging from {a.t_stats}")
    print(f"{'signal':>10} {'mean':>11} {'+-':>9} {'t0':>7} {'tau':>7} {'N_indep':>8} {'drift':>6}")
    ok, results = True, {}
    for k in ('u_bulk', 'u_tau', 'forcing', 'form_drag', 'fric_drag'):
        if k not in d or np.ptp(d[k]) < 1e-9 * (abs(d[k]).max() + 1e-300):
            continue                                       # imposed, hence constant
        r = results[k] = analyse(t, d[k], a.t_stats)
        bad = not r['plateau'] or r['t0'] > a.t_stats or abs(r['drift']) > 2
        ok &= not bad
        print(f"{k:>10} {r['mean']:11.5f} {r['se']:9.2g} {r['t0']:7.1f} {r['tau']:7.2f} "
              f"{r['n_ind']:8.0f} {r['drift']:6.2f}{'  <-- NOT SETTLED' if bad else ''}")
    if not os.path.exists(os.path.join(a.folder, 'obstacles.npz')):
        share = x_uniform_share(a.folder)
        print(f"x-uniform share of var(u): {share:.2f}"
              f"{'  <-- NOT TURBULENT' if share > 0.8 else ''}")
        ok &= share <= 0.8
    plot(a.folder, t, d, results, a.t_stats)
    print("settled" if ok else "NOT settled: start averaging later or run longer")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
