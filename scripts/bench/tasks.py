"""Cost of the periodic tasks of the time loop.

    python scripts/bench/tasks.py OUT_DIR [N ...]        (default N: 64 128)

For each case and grid (mixed precision, torch.compile + CUDA graph), the real time loop
(ChannelFlow.run_simulation) runs 1000 steps from the developed turbulent field with
exactly one periodic task switched on, at an interval of 1, 20 or 100 steps:

  dt update     CFL time step recomputed (and the implicit solvers' factors with it)
  diagnostics   bulk velocity, u_tau, divergence etc. computed and printed (n_out)
  statistics    one statistics sample accumulated (n_stats)
  checkpoint    fields and statistics state written to disk (n_save)

plus the loop with no task, at the start and at the end of each case. Every variant is a
freshly built simulation; warm-up (compilation, graph capture, first task calls) is not
timed. Checkpoints every step run 200 steps instead of 1000. One JSON row per variant is
appended to OUT_DIR/tasks.jsonl.
"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

TASKS = {'dt update': 'dt_update_interval', 'diagnostics': 'n_out',
         'statistics': 'n_stats', 'checkpoint': 'n_save'}
EVERY = (1, 20, 100)
STEPS = 1000
OFF = 10 ** 6            # "never": not 10**9, the loop allocates n_save // n_out entries
CFL_FIXED = 0.3          # fixed dt of the variants without dt updates (1000+ steps stay stable)


def run(sim, steps):
    """Wall seconds of the time loop alone (end-of-run saves excluded)."""
    import torch
    sim.n_steps = sim.initial_step + steps
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        torch.cuda.synchronize()
        sim.run_simulation()
    sim.initial_step = sim.n_steps
    return float(re.search(r'Total wall time: ([\d.]+)s', log.getvalue())[1])


def variant(case, n, task, every):
    import torch
    sim, folder = common.build(case, n, 'mixed', stats=True, init='turbulent')
    try:
        sim.t_max, sim.t_stats = 1e30, 0.0
        sim.n_out, sim.n_save, sim.n_stats, sim.dt_update_interval = OFF, OFF, 0, 0
        sim.dt = float(sim.compute_cfl_dt()) * CFL_FIXED / common.CFL
        sim.initial_step = 1                  # steps 2..: no multiple of OFF is reached
        if task:
            setattr(sim, TASKS[task], every)
        run(sim, 20 + 2 * every)              # compile, capture, first calls of the task
        steps = 200 if (task, every) == ('checkpoint', 1) else STEPS
        wall = run(sim, steps)
        return {'case': case, 'n': n, 'task': task or 'none', 'every': every, 'steps': steps,
                'ms_per_step': 1e3 * wall / steps, 'dt_end': float(sim.dt),
                'finite_end': bool(torch.isfinite(sim.u).all())}
    finally:
        del sim
        torch.cuda.empty_cache()
        shutil.rmtree(folder, ignore_errors=True)


def main(out_dir, sizes):
    path = os.path.join(out_dir, 'tasks.jsonl')
    for n in sizes:
        for case in common.CASES:
            plan = [(None, 0)] + [(t, k) for t in TASKS for k in EVERY] + [(None, 0)]
            for task, every in plan:
                t = time.time()
                row = variant(case, n, task, every)
                row['unix_end'] = time.time()
                with open(path, 'a') as f:
                    f.write(json.dumps(row) + '\n')
                print(f"{case} {n}^3 {row['task']:12s} every {every:3d}: "
                      f"{row['ms_per_step']:8.3f} ms/step  finite={row['finite_end']}  "
                      f"({time.time() - t:.0f} s)", flush=True)


if __name__ == '__main__':
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or [64, 128])
