"""Whole short runs on the CPU: what a run writes, restarts, and how it fails."""

import os

import numpy as np
import pytest
import torch
import yaml

from torchannel.cli import run
from torchannel.solver import ChannelFlow


def _config(folder, **sections):
    cfg = {
        'grid': {'nx': 16, 'ny': 16, 'nz': 16},
        'domain': {'Lx': 4.0, 'Ly': 2.0, 'Lz': 2.0, 'gamma': 1.6},
        'flow': {'Re': 3000.0, 'Re_tau': 180.0, 'U_bulk': 1.0},
        'initialization': {'type': 'vortices', 'perturbation_intensity': 0.2,
                           'n_vortices': 4, 'seed': 3},
        'time': {'dt': 5e-3, 'CFL_target': 0.3, 'n_steps': 6},
        'compute': {'device': 'cpu'},
        'output': {'results_folder': str(folder), 'n_out': 2, 'n_save': 4},
    }
    for name, values in sections.items():
        cfg.setdefault(name, {}).update(values)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    return path


def _canopy_config(folder, **sections):
    return _config(
        folder, grid={'nz': 22, 'nz_canopy': 10, 'nz_outer': 12},
        domain={'Ly': 4.0, 'Lz': 1.0, 'stretching_type': 'double', 'z_transition': 0.25},
        boundary_conditions={'top_wall': {'type': 'neumann'}},
        canopy={'enabled': True, 'h': 0.25, 'n_fil_x': 4, 'n_fil_y': 4, 'seed': 1,
                'forcing': {'ramp_steps': 0}}, **sections)


def test_a_run_writes_consistent_output(tmp_path):
    flow = ChannelFlow(_config(tmp_path))
    assert flow.run_simulation() is True
    with np.load(tmp_path / 'timeseries.npz') as ts:
        assert list(ts['step']) == [2, 4, 6]
    # the checkpoint and the final field are the same state, with the real force
    with np.load(tmp_path / 'fields.npz') as a, np.load(tmp_path / 'fields_final.npz') as b:
        assert int(a['step']) == int(b['step']) == 6
        assert np.array_equal(a['u'], b['u'])
        assert float(a['forcing']) == float(b['forcing']) == float(flow.forcing)
    assert abs(float(flow.forcing)) > 1e-4


def test_pressure_is_right_from_the_first_step(tmp_path):
    """The pressure of step 1 was counted twice: self.p was the solver's workspace."""
    flow = ChannelFlow(_config(tmp_path))
    flow.step_imex(5e-3)
    first = flow.p.clone()
    flow.step_imex(5e-3)
    assert (flow.p - first).abs().max() < 0.1 * first.abs().max()


def test_restart_keeps_the_pressure(tmp_path):
    ChannelFlow(_config(tmp_path / 'a')).run_simulation()
    saved = torch.tensor(np.load(tmp_path / 'a' / 'fields.npz')['p'])
    flow = ChannelFlow(_config(tmp_path / 'b', initialization={
        'field_file': str(tmp_path / 'a' / 'fields.npz')}))
    assert flow.current_step == 6
    assert torch.equal(flow.p, saved)


@pytest.mark.parametrize('precision', ['float64', 'mixed', 'float32'])
def test_canopy_runs_in_every_precision(tmp_path, precision):
    """Spreading float64 marker forces onto float32 fields used to raise."""
    flow = ChannelFlow(_canopy_config(tmp_path, compute={'precision': precision}))
    assert flow.run_simulation() is True
    assert flow.u.dtype == flow.dtype
    assert float(flow.canopy_drag[0]) < 0       # the canopy slows the flow down


@pytest.mark.parametrize('incremental', [True, False])
def test_canopy_forcing_converges_and_is_stable(tmp_path, incremental):
    """The forcing leaves at most rtol of the marker slip, and the run stays bounded.

    The relaxation it replaced had a gain whose stability depended on the
    incremental pressure and the pass count; a converged solve has neither.
    """
    flow = ChannelFlow(_canopy_config(tmp_path, solver={'incremental_pressure': incremental}))
    for _ in range(150):
        flow.step_imex(2e-3)
        flow.current_step += 1
    assert float(flow.u.abs().max()) < 5.0
    c = flow.canopy
    u, v, w = flow.u.clone(), flow.v.clone(), flow.w.clone()
    before = [c.interpolate(f, k).norm() for f, k in ((u, 'u'), (v, 'v'), (w, 'w'))]
    c.apply_forcing(u, v, w, torch.tensor(2e-3), torch.tensor(1.0))
    for f, k, b in zip((u, v, w), 'uvw', before):
        assert c.interpolate(f, k).norm() <= c.rtol * b * (1 + 1e-9)


def test_canopy_force_is_the_momentum_added(tmp_path):
    """The returned force times dt is the momentum the forcing put on the grid."""
    flow = ChannelFlow(_canopy_config(tmp_path))
    c, nx, ny, nz = flow.canopy, flow.nx, flow.ny, flow.nz
    u, v, w = torch.ones_like(flow.u), torch.zeros_like(flow.v), torch.zeros_like(flow.w)
    u0 = u.clone()
    force = c.apply_forcing(u, v, w, torch.tensor(1.0), torch.tensor(1.0))
    vol = flow.dx * flow.dy * flow.dz_f.view(1, 1, -1)
    added = ((u - u0)[1:nx + 1, 1:ny + 1, 1:nz + 1] * vol).sum()
    assert float(force[0]) < 0
    assert float(force[0]) == pytest.approx(float(added), rel=1e-10)
    assert (u - u0)[0].abs().max() == 0                      # never the seam ghost


def test_canopy_markers_sit_where_the_grid_says(tmp_path):
    """Interpolating a coordinate to the markers returns the marker positions.

    The node positions are written out here from the definition of the staggered
    grid, so an index half a cell off in any direction shows up.
    """
    flow = ChannelFlow(_canopy_config(tmp_path))
    ibm, dx, dy = flow.canopy, flow.dx, flow.dy
    face = lambda n, d: torch.arange(n + 2) * d                 # 0 .. L + d: a ghost at each end
    centre = lambda n, d: (torch.arange(n + 2) - 0.5) * d       # ghosts at both ends
    nodes = {'u': (face(flow.nx, dx), centre(flow.ny, dy), flow.z_c),
             'v': (centre(flow.nx, dx), face(flow.ny, dy), flow.z_c),
             'w': (centre(flow.nx, dx), centre(flow.ny, dy), flow.z_f)}
    inside = ((ibm.x_lag > 2 * dx) & (ibm.x_lag < flow.Lx - 2 * dx)     # x and y are not
              & (ibm.y_lag > 2 * dy) & (ibm.y_lag < flow.Ly - 2 * dy))  # periodic fields
    assert inside.sum() > 100
    for comp, (x, y, z) in nodes.items():
        X, Y, Z = torch.meshgrid(x, y, z, indexing='ij')
        for field, marker in ((X, ibm.x_lag), (Y, ibm.y_lag), (Z, ibm.z_lag)):
            error = (ibm.interpolate(field.contiguous(), comp) - marker)[inside]
            assert float(error.abs().max()) < 1e-10, comp


def test_blow_up_stops_the_run_and_fails_the_job(tmp_path):
    """A job script that runs cases in sequence relies on the exit status."""
    path = _config(tmp_path, time={'dt': 5.0, 'n_steps': 50},
                   initialization={'perturbation_intensity': 5.0})
    assert run([path]) == 1
    assert (tmp_path / 'fields_error.npz').exists()
    assert not (tmp_path / 'fields_final.npz').exists()


def test_the_reference_config_runs(tmp_path):
    """config550.yaml lists every option: it must stay one the code accepts."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, 'config550.yaml')) as f:
        cfg = yaml.safe_load(f)
    assert not any(cfg[k]['enabled'] for k in ('les', 'obstacles', 'canopy', 'vegetation'))
    assert len(cfg['scalars']) == 2 and not any(s['enabled'] for s in cfg['scalars'])
    cfg['grid'].update(nx=16, ny=16, nz=16)
    cfg['flow'].update(Re=3000.0, Re_tau=180.0)
    cfg['domain']['gamma'] = 1.6
    cfg['time'].update(n_steps=4, dt_min=1e-5)
    cfg['compute']['device'] = 'cpu'
    cfg['output'].update(results_folder=str(tmp_path), n_out=2, n_save=4)
    cfg['statistics'].update(n_stats=2, t_stats=0.0)
    path = tmp_path / 'config.yaml'
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    flow = ChannelFlow(str(path))
    assert flow.run_simulation() is True
    assert flow.sgs is None and flow.obstacles is None and not flow.scalars and flow.vegetation is None
    assert (tmp_path / 'turbulence_stats.npz').exists()


def test_unknown_time_scheme_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='time.scheme'):
        ChannelFlow(_config(tmp_path, time={'scheme': 'RK4'}))


def test_forward_euler_says_it_is_gone(tmp_path):
    """FE was a scheme once: a config that still asks for it is told what to use."""
    with pytest.raises(ValueError, match="FE .* not supported any more.*'AB2' or 'RK3'"):
        ChannelFlow(_config(tmp_path, time={'scheme': 'FE'}))


def test_gamma_belongs_to_the_domain(tmp_path):
    """domain.gamma; flow.gamma is where it used to be and gives the same grid."""
    new = ChannelFlow(_config(tmp_path / 'new'))
    path = _config(tmp_path / 'old')
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg['flow']['gamma'] = cfg['domain'].pop('gamma')
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    assert torch.equal(ChannelFlow(path).z_f, new.z_f)
    cfg['domain']['gamma'] = 2.0                    # in both: one would be ignored
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    with pytest.raises(ValueError, match='gamma'):
        ChannelFlow(path)


@pytest.mark.parametrize('kind', ['vortices', 'parabolic', 'uniform'])
def test_every_noisy_start_varies_along_x(tmp_path, kind):
    """A start that is the same at every x stays so exactly, and never turns turbulent."""
    sim = ChannelFlow(_config(tmp_path, initialization={
        'type': kind, 'perturbation_intensity': 0.1, 'seed': 3}))
    for q in (sim.u, sim.v, sim.w):
        q = q[1:-1, 1:-1, 1:-1]
        assert float((q - q.mean(0, keepdim=True)).abs().max()) > 1e-3
