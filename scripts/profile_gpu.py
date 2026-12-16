#!/usr/bin/env python
"""Where a time step spends its time, and every GPU-CPU transfer it makes.

    PYTORCH_JIT=0 TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1 \
        python scripts/profile_gpu.py examples/urban_cubes/config.yaml [--field fields.npz]
                                      [--sizes 64 128 256] [--steps 1000] [--out report.txt]

Needs the GPU to itself. Four sections:
  1. loop        cost per step of each periodic task of the real time loop
  2. stages      GPU time of each part of a step
  3. launch      time the CPU needs to launch a step against the time the GPU needs to
                 run it, by grid size: a ratio near 1 means the CPU is the limit
  4. transfers   every copy or wait between GPU and CPU, by source line
torch.profiler is not used: its GPU side (CUPTI) does not work on the GB10.
"""
import argparse
import collections
import contextlib
import io
import os
import re
import statistics
import sys
import tempfile
import time
import traceback

import torch
import yaml
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.set_default_dtype(torch.float64)

import torchannel.solver as S

PACKAGE = os.path.dirname(os.path.abspath(S.__file__))
NEVER = 10 ** 9


def build(config, field, n=None, stats=True, **sections):
    """A solver for `config`, with every periodic task off and output in a temp folder."""
    with open(config) as f:
        c = yaml.safe_load(f)
    if n:
        c['grid'].update({k: n for k in ('nx', 'ny', 'nz')})
    if field:
        c['initialization'] = {'type': 'interpolate', 'field_file': field}
    c['output'] = {'results_folder': tempfile.mkdtemp(prefix='profile_'),
                   'n_out': NEVER, 'n_save': NEVER}
    c.setdefault('statistics', {}).pop('restart_state_file', None)
    c['statistics'].update(n_stats=20 if stats else 0, t_stats=0.0)
    for k, d in sections.items():
        c.setdefault(k, {}).update(d)
    path = os.path.join(c['output']['results_folder'], 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(c, f)
    with contextlib.redirect_stdout(io.StringIO()):
        sim = S.ChannelFlow(path)
    sim.dt_update_interval, sim.n_stats, sim.t_max = 0, 0, 1e30
    # Steps called directly never advance current_step; left at 0 it is a multiple
    # of 100 and the periodic NaN check in the projection would sync EVERY step.
    sim.current_step = 1
    return sim


def advance(sim, steps):
    """Seconds spent by the real time loop on `steps` steps."""
    sim.n_steps = sim.initial_step + steps
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        torch.cuda.synchronize()
        sim.run_simulation()
    sim.initial_step = sim.n_steps
    return float(re.search(r'Total wall time: ([\d.]+)s', log.getvalue())[1])


# -- 4. transfers -------------------------------------------------------------

def source_line():
    for frame in reversed(traceback.extract_stack()):
        if frame.filename.startswith(PACKAGE):
            return f"{os.path.basename(frame.filename)}:{frame.lineno}", (frame.line or '')[:70]
    return '?', ''


class Transfers(TorchDispatchMode):
    """Records operations that move data between GPU and CPU or wait for a value."""

    def __init__(self):
        super().__init__()
        self.found, self.phase = collections.OrderedDict(), ''

    def note(self, kind, size):
        key = (self.phase, kind) + source_line()
        count, _ = self.found.get(key, (0, 0))
        self.found[key] = (count + 1, size)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.name()
        tensors = [a for a in args if torch.is_tensor(a)]
        if 'local_scalar_dense' in name or 'nonzero' in name:
            if tensors and tensors[0].is_cuda:
                self.note('GPU -> CPU, waits', tensors[0].element_size())
        elif name.startswith(('aten::copy_', 'aten::_to_copy', 'aten::to')) and torch.is_tensor(out):
            source = tensors[-1] if tensors else out
            if source.is_cuda != out.is_cuda:
                self.note('GPU -> CPU, waits' if source.is_cuda else 'CPU -> GPU',
                          out.numel() * out.element_size())
        return out


def transfers(sim, say):
    """One of each task under the recorder. Compiled kernels fall back to eager here."""
    rec = Transfers()
    originals = torch.as_tensor, torch.tensor

    def spy(original):            # a Python number sent to the GPU bypasses dispatch
        def call(data, *a, **k):
            out = original(data, *a, **k)
            if out.is_cuda and not torch.is_tensor(data):
                rec.note('CPU -> GPU', out.numel() * out.element_size())
            return out
        return call

    sim._pg_cudagraph = False     # a replayed graph would hide its contents
    tasks = [('every step', {}),
             ('time-step update', {'dt_update_interval': 1}),
             ('statistics', {'n_stats': 1}),
             ('printed diagnostics, and saving at the end of a run', {'n_out': 1})]
    try:
        torch.as_tensor, torch.tensor = spy(originals[0]), spy(originals[1])
        seen = set()
        for phase, on in tasks:
            old = {k: getattr(sim, k) for k in on}
            rec.phase = phase
            for k, v in on.items():
                setattr(sim, k, v)
            sim.current_step = sim.initial_step + 1
            with rec:
                if phase == 'every step':
                    sim.step_imex(sim.dt)
                else:
                    loop_body(sim, phase)
            for k, v in old.items():
                setattr(sim, k, v)
            rows = [(k, v) for k, v in rec.found.items() if k[0] == phase and k[1:3] not in seen]
            say(f"\n  {phase}: {sum(v[0] for _, v in rows)} transfers")
            for (_, kind, where, line), (count, size) in rows:
                seen.add((kind, where))
                say(f"    {count:3d} x {kind:18s} {size:>10,d} B  {where:24s} {line}")
    finally:
        torch.as_tensor, torch.tensor = originals


def loop_body(sim, phase):
    """The GPU work of one periodic task, as run_simulation does it."""
    if phase == 'time-step update':
        sim.compute_cfl_dt()
    elif phase == 'statistics':
        if sim.obstacles is not None:
            sim.turbulence_stats.accumulate_statistics(sim.u, sim.v, sim.w, sim.p, sim.forcing)
        else:
            u_tau = S.compute_u_tau(sim.u, sim.z_c, sim.nu, top_wall_bc_type=sim.top_wall_bc_type)
            sim.turbulence_stats.accumulate_statistics(sim.u, sim.v, sim.w, u_tau)
        if sim.sgs is not None:
            sim.sgs.accumulate()
    else:                         # through the real loop: one step with printing on
        advance(sim, 1)


# -- 1. loop ------------------------------------------------------------------

def loop(sim, steps, say):
    advance(sim, 300)                                      # compile and warm up
    base = min(advance(sim, steps) for _ in range(3)) / steps * 1e3
    say(f"  {'step alone':44s} {base:8.2f} ms/step")
    for label, attr, every in (('time-step update every 10', 'dt_update_interval', 10),
                               ('time-step update every step', 'dt_update_interval', 1),
                               ('statistics every 20', 'n_stats', 20),
                               ('printed diagnostics every 200', 'n_out', 200),
                               ('printed diagnostics every 20', 'n_out', 20)):
        old = getattr(sim, attr)
        setattr(sim, attr, every)
        advance(sim, 2 * every)
        t = min(advance(sim, steps) for _ in range(3)) / steps * 1e3
        setattr(sim, attr, old)
        say(f"  + {label:42s} {t:8.2f} ms/step  ({100 * (t / base - 1):+5.1f}%, "
            f"{(t - base) * every:7.2f} ms each time)")
    sim.n_save = steps // 2                                # checkpoints, two per run
    t = advance(sim, steps)
    sim.n_save = NEVER
    say(f"  one checkpoint takes about {(t - base * steps / 1e3) / 2 * 1e3:.0f} ms")


# -- 2. stages ----------------------------------------------------------------

def stages(sim, say, steps=40):
    cur, inside, undo = collections.Counter(), [False], []

    def wrap(owner, name, label):
        if owner is None or not hasattr(owner, name):
            return
        original = getattr(owner, name)

        def timed(*a, **k):
            if inside[0]:
                return original(*a, **k)
            inside[0] = True
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = original(*a, **k)
            torch.cuda.synchronize()
            cur[label] += 1e3 * (time.perf_counter() - t)
            inside[0] = False
            return out
        setattr(owner, name, timed)
        undo.append((owner, name, original))

    # The momentum kernel is reached through the operators module, not solver.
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
    rows = []
    try:
        for i in range(steps + 10):
            cur.clear()
            torch.cuda.synchronize()
            t = time.perf_counter()
            sim.step_imex(sim.dt)
            torch.cuda.synchronize()
            total = 1e3 * (time.perf_counter() - t)
            if i >= 10:
                rows.append(dict(cur, **{'everything else': total - sum(cur.values()), 'total': total}))
    finally:
        for owner, name, original in undo:
            setattr(owner, name, original)
    med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
    for k in sorted(med, key=med.get, reverse=True):
        say(f"  {k:36s} {med[k]:8.2f} ms  {100 * med[k] / med['total']:5.1f}%")


# -- 3. launch ----------------------------------------------------------------

def launch(config, field, sizes, say):
    say(f"  {'grid':>6s} {'launch':>9s} {'complete':>9s} {'ratio':>6s} {'ns/point':>9s} {'peak GB':>8s}")
    for n in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            sim = build(config, field, n=n, stats=False)
            for _ in range(30):
                sim.step_imex(sim.dt)
            a, b = [], []
            for _ in range(40):
                torch.cuda.synchronize()
                t = time.perf_counter()
                sim.step_imex(sim.dt)
                a.append(time.perf_counter() - t)
                torch.cuda.synchronize()
                b.append(time.perf_counter() - t)
            a, b = 1e3 * statistics.median(a), 1e3 * statistics.median(b)
            say(f"  {n:4d}^3 {a:7.2f}ms {b:7.2f}ms {a / b:6.2f} {1e6 * b / (sim.nx * sim.ny * sim.nz):9.2f} "
                f"{torch.cuda.max_memory_allocated() / 1e9:8.2f}")
            del sim
        except Exception as e:                             # e.g. out of memory: try the rest
            say(f"  {n:4d}^3 failed: {type(e).__name__}: {str(e)[:100]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config')
    p.add_argument('--field', help='start from this saved field (default: the config\'s own start)')
    p.add_argument('--sizes', type=int, nargs='*', default=[64, 128, 256])
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--out', default='profile_gpu.txt')
    a = p.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        def say(line):
            print(line, flush=True)
            f.write(line + '\n')
            f.flush()

        say(f"{a.config}, {torch.cuda.get_device_name()}, {time.strftime('%d %b %Y %H:%M')}, "
            f"compile={os.environ.get('TORCHANNEL_COMPILE', '0')}, "
            f"CUDA graph={os.environ.get('TORCHANNEL_POISSON_CUDAGRAPH', '0')}")
        # A failure in one section must not cost the others: this runs unattended.
        for title, job in (
                ('1. Cost of each task in the time loop',
                 lambda: loop(build(a.config, a.field), a.steps, say)),
                ('2. Stages of a step', lambda: stages(build(a.config, a.field, stats=False), say)),
                ('3. Launch time against GPU time',
                 lambda: launch(a.config, a.field, a.sizes, say)),
                # Last: kernels first called under the recorder stay uncompiled afterwards.
                ('4. GPU-CPU transfers', lambda: transfers(build(a.config, a.field), say))):
            say(f"\n{title}")
            try:
                job()
            except Exception:
                say(traceback.format_exc())
        say("\ndone")


if __name__ == '__main__':
    main()
