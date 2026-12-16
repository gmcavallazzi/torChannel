"""Shared pieces of the GB10 size-scaling benchmark: cases, solver construction,
metadata and result files.

The three cases differ by one component each, so the cost of each component can
be read off:

  A  channel-dns   closed channel, Re_b = 6882 (Re_tau ~ 395), no subgrid model
  B  channel-les   A with the WALE model
  C  urban-les     B with grid-aligned cubes: staggered array, plan density 0.25,
                   free-slip lid, Re_tau = u_tau h / nu = 500 (Coceal et al. 2006)

Every case runs on an N^3 grid. The physics only matters for realism: a
developed turbulent field (interpolated from a saved one) and a time step set by
the CFL number, as in production.
"""
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # the code being measured
sys.path.insert(0, ROOT)

# Turbulent fields the cases start from (fresh start: interpolated, rescaled).
# developed turbulent channel at the benchmark's Reynolds number (WALE LES, 128x128x80):
# the starting field of the 'turbulent' comparison runs
SEED_CHANNEL_TURBULENT = os.environ.get(
    'BENCH_SEED_CHANNEL_TURBULENT',
    '/home/giorgio/torChannel-urban-wt/results_les395_wale_128/fields_final.npz')
SEED_URBAN = os.environ.get('BENCH_SEED_URBAN',
                            '/home/giorgio/torChannel-urban-wt/results_urban_les32/fields_final.npz')

CFL = 0.4
CASES = ('channel-dns', 'channel-les', 'urban-les')
CASE_LABEL = {'channel-dns': 'Channel DNS', 'channel-les': 'Channel LES',
              'urban-les': 'Urban LES'}
# time unit each case reports "wall time per unit" in
TIME_UNIT = {'channel-dns': r'\delta/U_b', 'channel-les': r'\delta/U_b',
             'urban-les': r'h/u_\tau'}

# speed layers: environment of the solver process
LAYERS = {
    'eager':        {'TORCHANNEL_COMPILE': '0', 'TORCHANNEL_POISSON_CUDAGRAPH': '0'},
    'compile':      {'TORCHANNEL_COMPILE': '1', 'TORCHANNEL_POISSON_CUDAGRAPH': '0'},
    'compile+graph': {'TORCHANNEL_COMPILE': '1', 'TORCHANNEL_POISSON_CUDAGRAPH': '1'},
}
PRODUCTION_LAYER = 'compile+graph'


# Starting field. 'zero' (default): every field exactly zero, with the bulk-velocity target
# and the pressure gradient set to zero so that it stays zero. The work of a step does not
# depend on the values -- every solver is direct (no iteration to convergence) and nothing
# branches or allocates according to the data -- so this times exactly the work of a real
# flow, at any grid size, with nothing that can go unstable. Only the power draw differs
# (fewer bits toggle), and it is not reported. 'turbulent': a developed field interpolated
# onto the grid, for the comparison runs that check the timing does not depend on the flow.
ZERO_DT = 1e-3            # any fixed value: nothing evolves


def init_config(case, init):
    if init == 'turbulent':
        seed = SEED_URBAN if case == 'urban-les' else SEED_CHANNEL_TURBULENT
        return {'type': 'interpolate', 'field_file': seed}
    return {'type': 'uniform'}


def case_config(case, n, precision, results_folder, stats=False, init='zero'):
    """Solver configuration (dict) for one case on an n^3 grid."""
    if case not in CASES:
        raise ValueError(case)
    if case == 'urban-les':
        if n % 8:
            raise ValueError("urban-les needs n divisible by 8 (cube faces on grid faces)")
        cfg = {
            'grid': {'nx': n, 'ny': n, 'nz': n},
            'domain': {'Lx': 4.0, 'Ly': 4.0, 'Lz': 4.0, 'stretching_type': 'uniform'},
            'flow': {'Re': 500.0, 'Re_tau': 500.0, 'U_bulk': 6.0, 'pressure_gradient': 0.25},
            'obstacles': {'enabled': True, 'type': 'cubes', 'h': 1.0, 'n_x': 2, 'n_y': 2,
                          'layout': 'staggered', 'n_iter': 1},
            'les': {'enabled': True, 'model': 'wale'},
            'boundary_conditions': {'top_wall': {'type': 'neumann'}},
            'initialization': init_config(case, init),
            'solver': {'type': 'fft', 'poisson': 'diagonal'},
        }
    else:
        cfg = {
            'grid': {'nx': n, 'ny': n, 'nz': n},
            'domain': {'Lx': 6.283185307179586, 'Ly': 3.141592653589793, 'Lz': 2.0,
                       'stretching_type': 'symmetric'},
            'flow': {'Re': 6881.75, 'Re_tau': 392.24, 'U_bulk': 1.0, 'gamma': 2.4},
            'les': {'enabled': case == 'channel-les', 'model': 'wale'},
            'boundary_conditions': {'top_wall': {'type': 'dirichlet'}},
            'initialization': init_config(case, init),
            'solver': {'type': 'fft'},
        }
    if init == 'zero':
        cfg['flow']['U_bulk'] = 0.0
        if 'pressure_gradient' in cfg['flow']:
            cfg['flow']['pressure_gradient'] = 0.0
    cfg['time'] = {'scheme': 'IMEX', 'dt': 1e-4, 'dt_update_interval': 0, 'CFL_target': CFL,
                   'dt_max': 10.0, 'dt_min': 1e-9, 'n_steps': 2_000_000_000, 't_max': 1e30}
    cfg['compute'] = {'device': 'cuda', 'precision': precision}
    cfg['output'] = {'results_folder': results_folder, 'n_out': 10 ** 9, 'n_save': 10 ** 9}
    cfg['statistics'] = {'n_stats': 20 if stats else 0, 't_stats': 0.0}
    return cfg


def build(case, n, precision, stats=False, quiet=True, init='zero'):
    """A ChannelFlow for the case, with output to a temporary folder."""
    import contextlib
    import io
    import yaml
    import torchannel.solver as S
    folder = tempfile.mkdtemp(prefix=f'bench_{case}_{n}_', dir=os.environ.get('BENCH_TMP'))
    path = os.path.join(folder, 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(case_config(case, n, precision, folder, stats, init), f)
    log = io.StringIO()
    with contextlib.redirect_stdout(log) if quiet else contextlib.nullcontext():
        sim = S.ChannelFlow(path)
    sim.dt_update_interval = 0
    sim.current_step = 1          # a multiple of 100 would run the NaN check every step
    return sim, folder


def metadata():
    """Versions and machine, for the report's reproducibility table."""
    import torch
    m = {'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
         'python': platform.python_version(), 'torch': torch.__version__,
         'cuda_runtime': torch.version.cuda, 'platform': platform.platform()}
    try:
        import triton
        m['triton'] = triton.__version__
    except ImportError:
        m['triton'] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        m.update(gpu=p.name, sm_count=p.multi_processor_count,
                 gpu_memory_gb=p.total_memory / 1e9, capability=f'{p.major}.{p.minor}')
    try:
        m['driver'] = subprocess.run(['nvidia-smi', '--query-gpu=driver_version',
                                      '--format=csv,noheader'], capture_output=True,
                                     text=True, timeout=20).stdout.strip()
    except Exception:
        m['driver'] = None
    try:
        m['git_commit'] = subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'],
                                         capture_output=True, text=True).stdout.strip() or None
    except Exception:
        m['git_commit'] = None
    if not m['git_commit'] and os.path.exists(os.path.join(ROOT, 'FROZEN_COMMIT')):
        m['git_commit'] = open(os.path.join(ROOT, 'FROZEN_COMMIT')).read().strip()
    try:            # lscpu names Arm cores; /proc/cpuinfo only has part numbers there
        out = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
        names = [l.split(':', 1)[1].strip() for l in out.splitlines() if l.startswith('Model name')]
        m['cpu'] = f"{os.cpu_count()} cores ({' + '.join(dict.fromkeys(names))})" if names else None
    except Exception:
        m['cpu'] = None
    m['cpu'] = m['cpu'] or platform.processor()
    m['env'] = {k: v for k, v in os.environ.items()
                if k.startswith(('TORCHANNEL_', 'PYTORCH_', 'TORCHINDUCTOR_', 'TRITON_', 'CC', 'CUDA_'))}
    return m


def append_jsonl(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
