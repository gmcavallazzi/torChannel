"""The parts of a time step, by name, and a way to bracket each of them.

`install(sim, enter, leave)` wraps the solver functions that make up a step so
that enter(label) / leave(label, result) run around each one; nested calls are
attributed to the outermost stage. `timed(sim, steps)` uses it to give the GPU
time of every stage (synchronising around each, so the total is slightly above
the free-running step time); traffic.py uses it to count bytes and flops.
"""
import statistics
import time

import torch
import torchannel.solver as S


def install(sim, enter, leave):
    inside, undo = [None], []

    def wrap(owner, name, label):
        if owner is None or not hasattr(owner, name):
            return
        original = getattr(owner, name)

        def staged(*a, **k):
            if inside[0] is not None:
                return original(*a, **k)
            inside[0] = label
            enter(label)
            try:
                out = original(*a, **k)
            finally:
                inside[0] = None
            leave(label, out)
            return out
        setattr(owner, name, staged)
        undo.append((owner, name, original))

    # reached through the operators module, not solver
    wrap(S.operators, 'compute_momentum_rhs_fused_imex', 'advection, xy diffusion')
    for c in 'uvw':
        wrap(S, f'solve_implicit_diffusion_{c}', 'implicit z diffusion')
    wrap(S, 'compute_divergence', 'divergence')
    wrap(S, 'project_velocity', 'pressure gradient')
    wrap(S, 'compute_bulk_velocity', 'bulk velocity')
    wrap(sim, '_solve_pressure', 'pressure solve')
    wrap(sim, 'apply_bc_uvw', 'boundary conditions')
    wrap(sim.sgs, 'add_rhs', 'LES model')
    wrap(sim.obstacles, 'implicit_diffusion', 'implicit z diffusion')
    wrap(sim.obstacles, 'explicit_diffusion', 'explicit half of z diffusion')
    wrap(sim.obstacles, 'enforce', 'obstacles: zero velocity inside')
    wrap(sim.obstacles, 'add_uniform', 'obstacles: body force')

    def remove():
        for owner, name, original in reversed(undo):
            setattr(owner, name, original)
    return remove


def step(sim, dt):
    sim.step_imex(dt)
    sim.current_step += 1


def timed(sim, dt, steps=30, warm=5):
    """Median GPU milliseconds per stage, plus 'everything else' and 'total'."""
    cur, t0 = {}, [0.0]

    def enter(label):
        torch.cuda.synchronize()
        t0[0] = time.perf_counter()

    def leave(label, out):
        torch.cuda.synchronize()
        cur[label] = cur.get(label, 0.0) + 1e3 * (time.perf_counter() - t0[0])

    remove = install(sim, enter, leave)
    rows = []
    try:
        for i in range(warm + steps):
            cur.clear()
            torch.cuda.synchronize()
            t = time.perf_counter()
            step(sim, dt)
            torch.cuda.synchronize()
            total = 1e3 * (time.perf_counter() - t)
            if i >= warm:
                rows.append(dict(cur, total=total, **{'everything else': total - sum(cur.values())}))
    finally:
        remove()
    keys = set().union(*rows)
    return {k: statistics.median(r.get(k, 0.0) for r in rows) for k in keys}
