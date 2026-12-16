"""Size-scaling benchmark of TorChannel on one GPU.

    python scripts/bench/scaling.py plan                 # print the test matrix
    python scripts/bench/scaling.py run OUT_DIR [--quick] [--sizes ...]
    python scripts/bench/scaling.py one OUT_DIR 'JSON'   # one configuration (internal)

`run` executes every configuration in its own process (the speed layers are
environment variables read at import), in shuffled order so that slow drift of
the machine is not mistaken for a size effect; a fixed sentinel configuration
runs at the start, in the middle and at the end to measure that drift. Results
go to OUT_DIR/results.jsonl, one row per configuration; an interrupted run
resumes where it stopped. A configuration that runs out of memory makes the
larger grids of the same case, precision and layer be skipped.

Per configuration:
  setup        build and initial projection (s); first step, which includes the
               torch.compile compilation (s)
  check        after 20 steps from the interpolated field, at a fixed dt shared by
               every configuration of the same case and size: rms of u, v, w, p and
               max |div u| -- compared across precisions and layers in the report
  launch       20 steps one by one: CPU time to issue a step and time until the
               GPU has finished it (CPU-limited when the two are close)
  throughput   5 blocks of B back-to-back steps (B from 10 to 200, about 1 s a block)
  dt           the CFL time step at the end (CFL 0.4), for time to solution
  memory       peak allocated memory after setup, in the stepping loop
  stages       (some sizes) GPU time of every part of a step
  loop         (some) the cost of the periodic tasks of the real time loop
  traffic      (separate eager runs) bytes and flops of every stage, see traffic.py
"""
import contextlib
import io
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import (CASES, LAYERS, PRODUCTION_LAYER, append_jsonl, read_jsonl)  # noqa: E402

SIZES = (32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768)
MAX_SIZE = {'float64': 640, 'mixed': 768, 'float32': 768}
PRECISIONS = ('float64', 'mixed', 'float32')
ABLATION_SIZES = (64, 128, 256)
STAGE_SIZES = (64, 128, 256)
REFERENCE_SIZES = (64, 128)
SENTINEL = {'case': 'urban-les', 'n': 128, 'precision': 'mixed', 'layer': PRODUCTION_LAYER}
TIMEOUT_S = 3600
LARGE = 384          # above this: run last, in increasing size, with a memory forecast
# The GB10's memory is shared with the CPU: overshooting it can take the node down
# rather than raise a clean out-of-memory error, so large grids are only run when
# the bytes per point measured on smaller ones say they fit.
MEM_LIMIT_GB = float(os.environ.get('BENCH_MEM_LIMIT_GB', '80'))


def cid(c):
    return '{mode}:{case}:{n}:{precision}:{layer}'.format(**c) + (f":{c['tag']}" if c.get('tag') else '')


def plan(sizes=SIZES, quick=False):
    configs = []
    for case in CASES:
        for p in PRECISIONS:
            for n in sizes:
                if n > MAX_SIZE[p]:
                    continue
                configs.append({'mode': 'time', 'case': case, 'n': n, 'precision': p,
                                'layer': PRODUCTION_LAYER,
                                'stages': p == 'mixed' and n in STAGE_SIZES,
                                'loop': p == 'mixed' and n == 128 and case != 'channel-dns'})
        for n in ABLATION_SIZES:
            if n not in sizes:
                continue
            for layer in LAYERS:
                if layer != PRODUCTION_LAYER:
                    configs.append({'mode': 'time', 'case': case, 'n': n, 'precision': 'mixed',
                                    'layer': layer, 'stages': False, 'loop': False})
        for n in REFERENCE_SIZES:          # fp64 eager: the reference of the checks
            if n in sizes:
                configs.append({'mode': 'time', 'case': case, 'n': n, 'precision': 'float64',
                                'layer': 'eager', 'stages': False, 'loop': False})
        for p in ('mixed', 'float64'):
            configs.append({'mode': 'traffic', 'case': case, 'n': 128 if not quick else 32,
                            'precision': p, 'layer': 'eager'})
    return configs


# -- one configuration ------------------------------------------------------------

def _advance(sim, steps):
    """Wall seconds of the real time loop over `steps` steps."""
    import torch
    sim.n_steps = sim.initial_step + steps
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        torch.cuda.synchronize()
        sim.run_simulation()
    sim.initial_step = sim.n_steps
    return float(re.search(r'Total wall time: ([\d.]+)s', log.getvalue())[1])


def _loop_costs(sim):
    """ms/step of the real loop alone and with each periodic task at its usual interval."""
    sim.n_out, sim.n_save, sim.t_max = 10 ** 9, 10 ** 9, 1e30
    sim.dt_update_interval, sim.n_stats = 0, 0
    _advance(sim, 200)
    base = min(_advance(sim, 400) for _ in range(3)) / 400 * 1e3
    out = {'loop_alone_ms': base}
    for key, attr, every in (('dt_update_every_10', 'dt_update_interval', 10),
                             ('statistics_every_20', 'n_stats', 20),
                             ('diagnostics_every_200', 'n_out', 200)):
        old = getattr(sim, attr)
        setattr(sim, attr, every)
        _advance(sim, 2 * every)
        t = min(_advance(sim, 400) for _ in range(3)) / 400 * 1e3
        setattr(sim, attr, old)
        out[key + '_ms'] = t
    return out


def one(out_dir, c):
    import torch
    import common
    import stages
    row = dict(c, id=cid(c), status='ok', unix_start=time.time())
    folder = None
    try:
        t = time.perf_counter()
        sim, folder = common.build(c['case'], c['n'], c['precision'], stats=c.get('loop', False))
        torch.cuda.synchronize()
        row['setup_s'] = time.perf_counter() - t
        row['points'] = sim.nx * sim.ny * sim.nz
        row['peak_setup_gb'] = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        dt0 = sim.compute_cfl_dt()
        dt = float(f'{dt0:.2g}')                         # shared by every precision/layer
        row['dt_check'] = dt

        if c['mode'] == 'traffic':
            import traffic
            row['traffic'] = traffic.count(sim, dt)
            return

        torch.cuda.synchronize()
        t = time.perf_counter()
        stages.step(sim, dt)
        torch.cuda.synchronize()
        row['first_step_s'] = time.perf_counter() - t
        for _ in range(19):
            stages.step(sim, dt)
        nx, ny, nz = sim.nx, sim.ny, sim.nz
        I = (slice(1, nx + 1), slice(1, ny + 1), slice(1, nz + 1))
        rms = lambda f: float(f.double().pow(2).mean().sqrt())
        from torchannel.utils import compute_divergence
        div = compute_divergence(sim.u, sim.v, sim.w, nx, ny, nz, sim.dx, sim.dy, sim.dz_f_c)
        row['check'] = {'u': rms(sim.u[I]), 'v': rms(sim.v[I]), 'w': rms(sim.w[I[0], I[1], 1:nz]),
                        'p': rms(sim.p[I] - sim.p[I].double().mean()),
                        'max_div': float(div.abs().max()), 'finite': bool(torch.isfinite(sim.u).all())}

        # From here on the time step follows the flow: re-evaluated (CFL 0.4) before the
        # launch measurement and before every timed block, outside the timed region. A
        # field interpolated onto a finer grid develops small scales and its CFL step
        # can fall by 2-3x over a few hundred steps; a frozen dt then goes unstable.
        dt = float(sim.compute_cfl_dt())
        launch, complete = [], []
        for _ in range(20):
            torch.cuda.synchronize()
            t = time.perf_counter()
            stages.step(sim, dt)
            launch.append(time.perf_counter() - t)
            torch.cuda.synchronize()
            complete.append(time.perf_counter() - t)
        row['launch_ms'] = 1e3 * statistics.median(launch)
        row['complete_ms'] = 1e3 * statistics.median(complete)

        block = int(min(200, max(10, math.ceil(1.0 / statistics.median(complete)))))
        row['block_steps'] = block
        row['unix_timed_start'] = time.time()
        blocks, dts = [], []
        for _ in range(5):
            dt = float(sim.compute_cfl_dt())
            dts.append(dt)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(block):
                stages.step(sim, dt)
            torch.cuda.synchronize()
            blocks.append(1e3 * (time.perf_counter() - t) / block)
        row['unix_timed_end'] = time.time()
        row['ms_per_step_blocks'] = blocks
        row['ms_per_step'] = statistics.median(blocks)
        row['ns_per_point_step'] = 1e6 * row['ms_per_step'] / row['points']
        row['peak_step_gb'] = torch.cuda.max_memory_allocated() / 1e9
        row['dt_blocks'] = dts
        row['dt_cfl_end'] = float(sim.compute_cfl_dt())
        row['finite_end'] = bool(torch.isfinite(sim.u).all())
        if not row['finite_end']:
            row.update(status='unstable', error='the field is not finite at the end of the timing')
            return

        if c.get('stages'):
            row['stages_ms'] = stages.timed(sim, dt)
        if c.get('loop'):
            row['loop'] = _loop_costs(sim)
    except torch.OutOfMemoryError as e:
        row.update(status='oom', error=str(e).splitlines()[0][:300])
    except Exception as e:
        oom = 'out of memory' in str(e).lower()
        row.update(status='oom' if oom else 'error', error=f'{type(e).__name__}: {e}'[:500],
                   traceback=traceback.format_exc()[-3000:])
    finally:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        row['unix_end'] = time.time()
        append_jsonl(os.path.join(out_dir, 'results.jsonl'), row)


# -- the whole matrix ---------------------------------------------------------------

def run(out_dir, sizes=SIZES, quick=False, seed=2026):
    os.makedirs(os.path.join(out_dir, 'logs'), exist_ok=True)
    configs = plan(sizes, quick)
    small = [c for c in configs if c['n'] <= LARGE]
    large = sorted((c for c in configs if c['n'] > LARGE), key=lambda c: c['n'])
    random.Random(seed).shuffle(small)
    configs = small + large
    s = dict(SENTINEL, mode='time', stages=False, loop=False)
    if quick:
        s['n'] = min(sizes)
    third = len(configs) // 2
    configs = ([dict(s, tag='start')] + configs[:third] + [dict(s, tag='middle')]
               + configs[third:] + [dict(s, tag='end')])
    path = os.path.join(out_dir, 'results.jsonl')
    done = {r['id'] for r in read_jsonl(path) if r['status'] in ('ok', 'oom')}
    print(f'{len(configs)} configurations, {len(done)} already done', flush=True)
    for k, c in enumerate(configs, 1):
        i = cid(c)
        if i in done:
            continue
        # skip grids above one that ran out of memory (same case, precision, layer, mode)
        rows = read_jsonl(path)
        same = [r for r in rows if all(r.get(x) == c[x] for x in ('mode', 'case', 'precision'))]
        if any(r['status'] in ('oom', 'crashed', 'timeout') and r['n'] < c['n'] for r in same):
            append_jsonl(path, dict(c, id=i, status='skipped', error='a smaller grid failed'))
            print(f'[{k}/{len(configs)}] {i}: skipped (a smaller grid failed)', flush=True)
            continue
        # bytes per point of the LARGEST grid that ran (small grids are all fixed overhead)
        okr = [r for r in same if r['status'] == 'ok' and r.get('points')]
        if c['n'] > LARGE:
            big = max(okr, key=lambda r: r['points'], default=None)
            forecast = (max(big.get('peak_setup_gb', 0), big.get('peak_step_gb', 0)) / big['points']
                        * c['n'] ** 3) if big else float('inf')
            if forecast > MEM_LIMIT_GB:
                append_jsonl(path, dict(c, id=i, status='skipped', forecast_gb=forecast,
                                        error=f'forecast {forecast:.0f} GB > {MEM_LIMIT_GB:.0f} GB'))
                print(f'[{k}/{len(configs)}] {i}: skipped (forecast {forecast:.0f} GB)', flush=True)
                continue
        env = dict(os.environ, **LAYERS[c['layer']])
        log = os.path.join(out_dir, 'logs', i.replace(':', '_') + '.log')
        t = time.time()
        with open(log, 'w') as f:
            try:
                p = subprocess.run([sys.executable, os.path.abspath(__file__), 'one', out_dir,
                                    json.dumps(c)], env=env, stdout=f, stderr=subprocess.STDOUT,
                                   timeout=TIMEOUT_S)
                status = p.returncode
            except subprocess.TimeoutExpired:
                status = 'timeout'
        last = read_jsonl(path)
        r = next((r for r in reversed(last) if r.get('id') == i and r.get('unix_start', 0) >= t - 1), None)
        if r is None:            # the process died before writing its row
            append_jsonl(path, dict(c, id=i, status='crashed', error=f'exit {status}, see {log}'))
            msg = f'crashed ({status})'
        elif r['status'] == 'ok' and 'ms_per_step' in r:
            msg = f"{r['ms_per_step']:.2f} ms/step  {r['ns_per_point_step']:.2f} ns/pt  " \
                  f"{r['peak_step_gb']:.1f} GB"
        else:
            msg = r['status'] + (f": {r.get('error', '')[:120]}" if r['status'] != 'ok' else '')
        print(f'[{k}/{len(configs)}] {i}: {msg}  ({time.time() - t:.0f} s)', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'plan':
        cs = plan()
        print(f'{len(cs)} configurations (+3 sentinel runs)')
        for c in cs:
            print(' ', cid(c), '[stages]' if c.get('stages') else '', '[loop]' if c.get('loop') else '')
    elif cmd == 'run':
        args = sys.argv[3:]
        quick = '--quick' in args
        sizes = SIZES
        if '--sizes' in args:
            sizes = tuple(int(x) for x in args[args.index('--sizes') + 1:] if x.isdigit())
        run(sys.argv[2], sizes, quick)
    elif cmd == 'one':
        one(sys.argv[2], json.loads(sys.argv[3]))
    else:
        sys.exit(__doc__)
