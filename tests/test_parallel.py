"""torchannel.parallel: the slabs' three operations, over each transport.

On the CPU the processes are threads of this one, with queues between them: a second
transport next to NCCL, which is what shows that `Slabs` does not depend on how the
data moves. The NCCL test starts one process on each of two GPUs.
"""
import os
import queue
import socket
import subprocess
import sys
import threading

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

torch.set_default_dtype(torch.float64)

import parallel_checks as checks
from torchannel.parallel import Serial, Slabs, split


class Threads:
    """The transport of one of `size` threads that stand for processes."""

    def __init__(self, rank, size, mail, table, gate):
        self.rank, self.size = rank, size
        self._mail, self._table, self._gate = mail, table, gate

    def exchange(self, sends, recvs):
        for to, t in sends:
            assert t.is_contiguous() and not t.is_complex()
            self._mail[self.rank, to].put(t.clone())
        for source, t in recvs:
            assert t.is_contiguous() and not t.is_complex()
            t.copy_(self._mail[source, self.rank].get(timeout=30))

    def reduce(self, x, op='sum'):
        self._table[self.rank] = x.clone()
        self._gate.wait(timeout=30)                 # everybody has written
        stack = torch.stack(self._table)
        result = stack.sum(0) if op == 'sum' else stack.max(0).values
        self._gate.wait(timeout=30)                 # everybody has read
        return x.copy_(result)


def together(size, work):
    """work(transport) in `size` threads at once; the first failure is raised."""
    mail = {(a, b): queue.Queue() for a in range(size) for b in range(size)}
    table, gate, failures = [None] * size, threading.Barrier(size), []

    def run(rank):
        try:
            work(Threads(rank, size, mail, table, gate))
        except BaseException as e:                  # noqa: BLE001 - reported below
            failures.append(e)
            gate.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    real = [e for e in failures if not isinstance(e, threading.BrokenBarrierError)]
    if real or failures:
        raise (real or failures)[0]


def test_split_covers_the_range_in_order():
    for n, parts in ((11, 4), (8, 2), (3, 3), (5, 1)):
        pieces = split(n, parts)
        assert [i for s in pieces for i in range(s.start, s.stop)] == list(range(n))
        sizes = [s.stop - s.start for s in pieces]
        assert max(sizes) - min(sizes) <= 1 and sizes == sorted(sizes, reverse=True)


def test_one_process_fills_its_own_ghosts():
    checks.check_all(Serial(), torch.device("cpu"))


@pytest.mark.parametrize("size", [2, 3, 4])
def test_processes_as_threads(size):
    together(size, lambda transport: checks.check_all(transport, torch.device("cpu")))


def test_a_failing_check_is_seen():
    """The harness must not swallow what one of the threads finds."""
    def work(transport):
        checks.check_reduce(transport, torch.device("cpu"))
        assert transport.rank != 1, "found by rank 1"
    with pytest.raises(AssertionError, match="found by rank 1"):
        together(3, work)


def test_only_x_or_y_can_be_cut():
    with pytest.raises(ValueError, match="never z"):
        Slabs(Serial(), 2)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_two_gpus_over_nccl():
    with socket.socket() as s:                      # a free port to meet at
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parallel_worker.py")
    processes = []
    for rank in range(2):
        env = dict(os.environ, TORCHANNEL_RANK=str(rank), TORCHANNEL_PROCESSES="2",
                   TORCHANNEL_RENDEZVOUS=f"tcp://127.0.0.1:{port}", CUDA_VISIBLE_DEVICES=str(rank))
        processes.append(subprocess.Popen([sys.executable, worker], env=env, text=True,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
    for rank, p in enumerate(processes):
        out, _ = p.communicate(timeout=300)
        assert p.returncode == 0 and f"rank {rank} of 2: ok" in out, out[-2000:]


# ------------------------------------------------------------------ the solver on slabs

BOXES = [[0.5, 1.4, 0.3, 0.9, 0.0, 0.6], [3.7, 4.4, 1.6, 2.2, 0.0, 0.9], [2.0, 2.3, 1.0, 1.2, 0.0, 1.3]]
SOURCES = [{'type': 'rate', 'box': [1.0, 3.0, 0.2, 1.8, 0.0, 0.5], 'rate': 1.0},
           {'type': 'wall', 'box': [1.5, 2.5, 0.5, 1.5], 'value': 1.0},
           {'type': 'relax', 'box': [3.4, 3.9, 0.0, 2.0, 0.0, 2.0], 'value': 0.0}]
# what the low sun reaches, its shadows crossing the cuts; labels across the cuts and the seam, a
# rectangle of ground, an entry that takes faces from another
SURFACES = [{'faces': 'all', 'lit': True, 'type': 'exchange', 'coefficient': 0.1, 'value': 2.0},
            {'faces': 'walls', 'labels': [1, 2], 'type': 'value', 'value': 1.0},
            {'faces': 'roof', 'type': 'exchange', 'coefficient': 0.2, 'value': -1.0},
            {'faces': ['-x', '+y'], 'labels': [2], 'type': 'flux', 'flux': 0.3},
            {'faces': 'ground', 'box': [1.0, 3.0, 0.0, 2.0, 0.0, 0.0], 'type': 'flux', 'flux': 0.1}]
TREES = [[1.7, 2.5, 0.5, 1.5, 0.3, 0.8, 3.0], [3.7, 4.0, 0.1, 0.5, 0.2, 0.7, 2.0], [0.0, 0.3, 0.1, 0.5, 0.2, 0.7, 2.0]]
CASES = {
    'plain RK3': dict(time={'scheme': 'RK3'}),
    'buildings with heated surfaces, limited scalar': dict(
        obstacles={'enabled': True, 'type': 'boxes', 'boxes': BOXES, 'sun': {'elevation': 20.0, 'azimuth': 205.0}},
        scalar={'enabled': True, 'scheme': 'limited', 'buoyancy': 0.5, 'surfaces': SURFACES,
                'initial': 0.1, 'hold_mean': True}),
    # crowns across the cuts and the seam of x, one of them around a building; their shadows; leaves
    # that slow the wind and exchange with the scalar
    'buildings and trees, heated surfaces, limited scalar': dict(
        obstacles={'enabled': True, 'type': 'boxes', 'boxes': BOXES, 'sun': {'elevation': 35.0, 'azimuth': 205.0}},
        vegetation={'enabled': True, 'drag': 0.5, 'boxes': TREES},
        scalar={'enabled': True, 'scheme': 'limited', 'buoyancy': 0.5, 'surfaces': SURFACES, 'initial': 0.1,
                'vegetation': {'exchange': 0.5, 'value': 0.3, 'deposition': 0.2}}),
    'open, diagonal solve': dict(boundary_conditions={'top_wall': {'type': 'neumann'}},
                                 solver={'poisson': 'diagonal'}),
    # one box across the periodic seam of x, sources across the cuts, two sweeps
    'buildings, LES, limited scalar': dict(
        obstacles={'enabled': True, 'type': 'boxes', 'boxes': BOXES, 'n_iter': 2},
        les={'enabled': True, 'model': 'wale'},
        scalar={'enabled': True, 'scheme': 'limited', 'initial': 0.2, 'sources': SOURCES}),
    'buildings, upwind scalar with buoyancy': dict(
        obstacles={'enabled': True, 'type': 'boxes', 'boxes': BOXES},
        scalar={'enabled': True, 'scheme': 'upwind', 'buoyancy': 0.5, 'sources': SOURCES}),
    'LES, central scalar': dict(les={'enabled': True, 'model': 'vreman'},
                                scalar={'enabled': True, 'bottom': {'type': 'dirichlet', 'value': 1.0}}),
}


def _advance(flow, steps=8):
    step = {'AB2': flow.step_imex, 'RK3': flow.step_rk3}[flow.time_scheme]
    for n in range(1, steps + 1):
        flow.current_step = n
        if n % 4 == 0:
            flow.dt = flow.compute_cfl_dt()
        step(flow.dt)
    fields = {k: getattr(flow, k) for k in 'uvwp'}
    if flow.scalar is not None:
        fields['c'] = flow.scalar.c
    if flow.sgs is not None:
        fields['nut'] = flow.sgs.nu_t
    sums = dict(flow.scalar.diagnostics()) if flow.scalar is not None else {}       # over all the slabs
    if flow.vegetation is not None:
        sums.update(flow.vegetation.diagnostics())
    return ({k: f.double().cpu().clone() for k, f in fields.items()}, flow.dt, float(flow.forcing),
            float(flow._u_tau()), sums)


@pytest.mark.parametrize('case', sorted(CASES))
@pytest.mark.parametrize('size, cut', [(2, 'x'), (3, 'y')])
def test_solver_on_slabs_matches_one_process(tmp_path, case, size, cut):
    """The fields of every slab are those of the run on one process, to rounding; the
    time step, the body force and u_tau are the same numbers."""
    from test_run import _config
    from torchannel.solver import ChannelFlow

    sections = {k: dict(v) for k, v in CASES[case].items()}
    sections['grid'] = {'nx': 20, 'ny': 18, 'nz': 16}
    sections['domain'] = {'Lx': 4.0, 'Ly': 2.0, 'Lz': 2.0}
    whole, dt, forcing, u_tau, sums = _advance(ChannelFlow(_config(tmp_path / 'one', **sections)))
    assert ('veg_drag' in sums and sums['veg_drag'] > 0.0 and sums['c_leaves'] != 0.0) == ('trees' in case)
    sections['compute'] = {'device': 'cpu', 'slabs': cut}
    path, parts = _config(tmp_path / 'slabs', **sections), [None] * size

    def work(transport):
        parts[transport.rank] = _advance(ChannelFlow(path, transport=transport))

    together(size, work)
    axis = 'xy'.index(cut)
    inner = lambda f: f.narrow(axis, 1, f.shape[axis] - 2)
    for k, f in whole.items():
        joined = torch.cat([inner(p[0][k]) for p in parts], dim=axis)
        assert (joined - inner(f)).abs().max() < 1e-10 * max(1.0, float(f.abs().max())), k
    for fields, dt_p, forcing_p, u_tau_p, sums_p in parts:
        assert sorted(sums_p) == sorted(sums)
        for k, v in sums.items():
            assert abs(sums_p[k] - v) < 1e-10 * max(1.0, abs(v)), k
        assert dt_p == dt
        assert abs(forcing_p - forcing) < 1e-10 * max(1.0, abs(forcing))
        assert abs(u_tau_p - u_tau) < 1e-12


def test_what_several_processes_cannot_do_yet_is_refused(tmp_path):
    from test_run import _config
    from torchannel.solver import ChannelFlow

    path = _config(tmp_path, statistics={'n_stats': 2})

    def work(transport):
        with pytest.raises(NotImplementedError, match="statistics"):
            ChannelFlow(path, transport=transport)

    together(2, work)


@pytest.mark.gpu
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize('case', ['buildings, LES, limited scalar',
                                  'buildings with heated surfaces, limited scalar',
                                  'buildings and trees, heated surfaces, limited scalar'])
def test_run_on_two_gpus_matches_one(tmp_path, case):
    """Through the launcher, NCCL and the merge tool: buildings, LES and a scalar whose
    kernel takes the cells two away from the other GPU; then heated surfaces, buoyancy
    and the mean held over both."""
    import numpy as np
    from test_run import _config
    from torchannel.merge import merge

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sections = {k: dict(v) for k, v in CASES[case].items()}
    sections.update(grid={'nx': 48, 'ny': 32, 'nz': 24}, domain={'Lx': 4.0, 'Ly': 2.0, 'Lz': 2.0},
                    time={'dt': 2e-3, 'CFL_target': 0.3, 'n_steps': 12, 'dt_update_interval': 4},
                    compute={'device': 'cuda', 'precision': 'float64'})
    if 'les' in sections:
        sections['les']['model_dtype'] = 'float64'      # float32 nu_t rounds differently when compiled
    final = {}
    for name, gpus in (('one', '0'), ('two', '0,1')):
        sections['output'] = {'results_folder': str(tmp_path / name), 'n_out': 6, 'n_save': 100}
        path = _config(tmp_path / name, **sections)
        env = dict(os.environ, PYTHONPATH=root, PYTORCH_JIT='0', CC='gcc')
        if name == 'one':
            env['CUDA_VISIBLE_DEVICES'] = gpus
        run = subprocess.run([sys.executable, '-m', 'torchannel.cli', path, '--gpus', gpus], env=env,
                             capture_output=True, text=True, timeout=600)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
        assert 'Triton kernel unavailable' not in run.stdout      # the kernels ran, on both
        final[name] = run.stdout
    merge(str(tmp_path / 'two'), ['fields_final.npz'])
    with np.load(tmp_path / 'one' / 'fields_final.npz') as a, np.load(tmp_path / 'two' / 'fields_final.npz') as b:
        assert sorted(a.files) == sorted(b.files)
        for k in a.files:
            assert a[k].shape == b[k].shape, k
            assert np.abs(a[k] - b[k]).max() <= 1e-9 * max(1.0, np.abs(a[k]).max()), k
    # the scalar's columns of the time series: sums over both slabs, written by the first
    with np.load(tmp_path / 'one' / 'timeseries.npz') as a, \
            np.load(tmp_path / 'two' / 'slab0of2' / 'timeseries.npz') as b:
        columns = [k for k in a.files if k.startswith(('flux_', 'c_', 'veg_'))]
        assert ('veg_drag' in columns and 'c_leaves' in columns) == ('trees' in case)
        assert columns and ('flux_surface0' in columns) == ('heated' in case)
        for k in columns:
            assert np.abs(a[k] - b[k]).max() <= 1e-9 * max(1.0, np.abs(a[k]).max()), k
    row = lambda out: [line for line in out.splitlines() if line.split()[:1] == ['12']][-1]
    assert row(final['one']).split()[:3] == row(final['two']).split()[:3]      # step, time, dt
