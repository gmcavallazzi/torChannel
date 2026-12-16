"""Statistics over a later window of a running/finished obstacle (urban) case.

    python scripts/stats_window.py RUN_DIR BASE_DIR OUT_DIR

The obstacle statistics are running sums (turbulence_stats_state.npz) and the SGS
profiles are means with their sample count (sgs_stats.npz), so the statistics from
the moment BASE_DIR's copies were saved to the moment RUN_DIR's were saved are

    sums_window = sums_run - sums_base,    n_window = n_run - n_base

exactly, as if accumulation had started at the base time. BASE_DIR holds copies of
the two files (either name, or the *_prev names the solver rotates) taken while the
run was going, plus fields*.npz of the same step for its time. OUT_DIR gets the
windowed turbulence_stats_state.npz and sgs_stats.npz, a link to RUN_DIR/fields.npz
and window.json, so it can be read like a results folder.
"""
import json
import os
import sys

import numpy as np


def pick(d, *names):
    for n in names:
        if os.path.exists(os.path.join(d, n)):
            return os.path.join(d, n)
    raise SystemExit(f'none of {names} in {d}')


def main(run, base, out):
    os.makedirs(out, exist_ok=True)
    fr = np.load(pick(run, 'turbulence_stats_state.npz'))
    fb = np.load(pick(base, 'turbulence_stats_state.npz', 'turbulence_stats_state_prev.npz'))
    nr, nb = int(fr['n_samples']), int(fb['n_samples'])
    if set(fr.files) != set(fb.files) or nr <= nb:
        raise SystemExit(f'base ({nb} samples) is not an earlier state of the run ({nr})')
    sums = {k: fr[k] - fb[k] for k in fr.files if k != 'n_samples'}
    np.savez(os.path.join(out, 'turbulence_stats_state.npz'), n_samples=nr - nb, **sums)

    sr = np.load(pick(run, 'sgs_stats.npz'))
    sb = np.load(pick(base, 'sgs_stats.npz', 'sgs_stats_prev.npz'))
    mr, mb = int(sr['n_samples']), int(sb['n_samples'])
    sgs = {k: sr[k] for k in sr.files}
    for k in ('nu_t', 'tau_sgs_xz'):
        sgs[k] = (mr * sr[k] - mb * sb[k]) / (mr - mb)
    sgs['n_samples'] = np.array(mr - mb)
    np.savez(os.path.join(out, 'sgs_stats.npz'), **sgs)

    link = os.path.join(out, 'fields.npz')
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.abspath(os.path.join(run, 'fields.npz')), link)
    t = lambda d: float(np.load(pick(d, 'fields.npz', 'fields_prev.npz'))['time'])
    info = {'t_start': t(base), 't_end': t(run), 'n_samples': nr - nb, 'n_samples_sgs': mr - mb,
            'run': os.path.abspath(run), 'base': os.path.abspath(base)}
    json.dump(info, open(os.path.join(out, 'window.json'), 'w'), indent=1)
    print(f"window t = {info['t_start']:.2f} .. {info['t_end']:.2f}: {nr - nb} samples "
          f"(run {nr}, base {nb}); SGS {mr - mb}")
    return info


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
