"""Short runs of the h/64 cubes and the canopy, to check the GPU path before a long run.

    python scripts/gpu_check.py prepare     # write results_gpu_check/{cubes,canopy}.yaml
    python scripts/gpu_check.py verify      # after running both: finite, and the canopy agrees with the CPU

The CPU reference, results_gpu_check/cpu_reference.npz, is the timeseries.npz of the
first steps of config_paper.yaml on the CPU, printed at every step.
"""
import os
import sys

import numpy as np
import yaml

OUT = 'results_gpu_check'


def prepare():
    for name, source, steps in (('cubes', 'examples/urban_cubes/config_h64_restart.yaml', 200),
                                ('canopy', 'examples/canopy_monti/config_paper.yaml', 200)):
        with open(source) as f:
            cfg = yaml.safe_load(f)
        first = 0
        if cfg['initialization'].get('type') != 'interpolate':
            first = int(np.load(cfg['initialization']['field_file'])['step'])
        cfg['time'].update(n_steps=first + steps, t_max=1e9)     # the start field may be at t_max
        cfg['output'].update(results_folder=f'{OUT}/{name}', n_out=1, n_save=100, n_snapshot=0)
        cfg['statistics'].update(n_stats=20, t_stats=0.0)
        os.makedirs(f'{OUT}/{name}', exist_ok=True)
        if os.path.exists(f'{OUT}/{name}/timeseries.npz'):
            os.remove(f'{OUT}/{name}/timeseries.npz')       # a restart would append to it
        with open(f'{OUT}/{name}.yaml', 'w') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)


def verify():
    ok = True
    for name in ('cubes', 'canopy'):
        s = np.load(f'{OUT}/{name}/timeseries.npz')
        finite = all(np.isfinite(s[k]).all() for k in s.files)
        print(f"{name}: {len(s['step'])} steps, finite: {finite}, last force {s['forcing'][-1]:.4f}")
        ok &= finite and len(s['step']) == 200
    ref = np.load(f'{OUT}/cpu_reference.npz')       # s is the canopy here
    n = len(ref['step'])
    for k in ('time', 'forcing', 'canopy_drag_x', 'u_tau'):
        error = np.abs(s[k][:n] - ref[k]).max() / np.abs(ref[k]).max()
        print(f"canopy, GPU against CPU over {n} steps, {k}: {error:.1e}")
        ok &= bool(error < 1e-4)
    sys.exit(0 if ok else 'GPU check FAILED')


if __name__ == "__main__":
    {'prepare': prepare, 'verify': verify}[sys.argv[1]]()
