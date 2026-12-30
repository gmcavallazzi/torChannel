"""Assertion-based tests for the passive scalar (torchannel.scalar)."""

import math
import os

import numpy as np
import pytest
import torch
import yaml

torch.set_default_dtype(torch.float64)

from torchannel.scalar import Scalar
from torchannel.solver import ChannelFlow, apply_bc_all
from torchannel.utils import generate_grid

NX, NY, NZ, LX, LY, LZ = 8, 6, 12, 4.0, 2.0, 1.0


def _scalar(nx=NX, nz=NZ, stretching="bottom", nu=1e-2, **cfg):
    _, z_c, dz_f, dz_c = generate_grid(1.6, nz, LZ, stretching_type=stretching)
    return Scalar(cfg, nx, NY, nz, LX / nx, LY / NY, dz_c, dz_f, nu, "cpu"), z_c


def _velocity(nx=NX, nz=NZ, seed=3):
    torch.manual_seed(seed)
    u = torch.randn(nx + 1, NY + 2, nz + 2)
    v = torch.randn(nx + 2, NY + 1, nz + 2)
    w = torch.randn(nx + 2, NY + 2, nz + 1)
    apply_bc_all(u, v, w, "dirichlet")
    return u, v, w


def test_fluxes_conserve_the_scalar():
    """Flux form: with nothing crossing the walls the volume integral cannot change,
    whatever the velocity."""
    s, _ = _scalar()
    s.c[1:-1, 1:-1, 1:-1] = torch.rand(NX, NY, NZ)
    s.apply_bc()
    rhs = s.rhs(*_velocity())
    assert abs(float((rhs * s._vol).sum())) < 1e-12 * float((rhs.abs() * s._vol).sum())


def test_wall_values_give_the_linear_profile():
    """Fluid at rest between c = 1 and c = 0: the steady state is linear in z, exactly
    so on a stretched grid."""
    s, z_c = _scalar(bottom={"type": "dirichlet", "value": 1.0},
                     top={"type": "dirichlet", "value": 0.0})
    u, v, w = (torch.zeros_like(f) for f in _velocity())
    dt = s.diffusive_dt()
    for _ in range(int(4.0 / (s.alpha * dt))):          # four diffusion times
        s.step(u, v, w, dt)
    exact = (1.0 - z_c[1:-1] / LZ).view(1, 1, -1)
    assert (s.c[1:-1, 1:-1, 1:-1] - exact).abs().max() < 1e-10


def test_wall_gradient_sets_the_flux():
    """A gradient given at the bottom wall feeds the scalar at the rate alpha dc/dz area."""
    s, _ = _scalar(bottom={"type": "neumann", "value": -2.0})
    u, v, w = (torch.zeros_like(f) for f in _velocity())
    dt, before = s.diffusive_dt(), s.total()
    for _ in range(10):
        s.step(u, v, w, dt)
    assert s.total() - before == pytest.approx(s.alpha * 2.0 * LX * LY * 10 * dt, rel=1e-12)


def test_advection_is_second_order():
    """A sine wave carried by a uniform stream, without diffusion, against the exact shift."""
    def error(nx):
        s, _ = _scalar(nx=nx, stretching="uniform")
        s.alpha = 0.0
        u, v, w = (torch.zeros_like(f) for f in _velocity(nx=nx))
        u.fill_(1.0)
        x = (torch.arange(nx + 2) - 0.5) * LX / nx
        s.c[:] = torch.sin(2 * math.pi * x / LX).view(-1, 1, 1)
        steps = 2 * nx                                   # Courant number 0.125
        dt = 0.25 * LX / steps
        for _ in range(steps):
            s.step(u, v, w, dt)
        exact = torch.sin(2 * math.pi * (x - 0.25 * LX) / LX).view(-1, 1, 1)
        return float((s.c - exact)[1:-1].abs().max())

    assert error(32) / error(64) == pytest.approx(4.0, rel=0.1)


# ---- inside the solver

def _config(folder, **sections):
    cfg = {
        'grid': {'nx': 16, 'ny': 16, 'nz': 16},
        'domain': {'Lx': 4.0, 'Ly': 2.0, 'Lz': 2.0},
        'flow': {'Re': 3000.0, 'Re_tau': 180.0, 'U_bulk': 1.0, 'gamma': 1.6},
        'initialization': {'type': 'vortices', 'perturbation_intensity': 0.2,
                           'n_vortices': 4, 'seed': 3},
        'time': {'dt': 5e-3, 'CFL_target': 0.3, 'n_steps': 6},
        'compute': {'device': 'cpu'},
        'output': {'results_folder': str(folder), 'n_out': 2, 'n_save': 4},
        'scalar': {'enabled': True},
    }
    for name, values in sections.items():
        cfg.setdefault(name, {}).update(values)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    return path


def test_a_uniform_scalar_stays_uniform(tmp_path):
    """The flow is divergence-free to round-off, so advection cannot change a constant."""
    flow = ChannelFlow(_config(tmp_path, scalar={'initial': 1.0}))
    assert flow.run_simulation() is True
    assert (flow.scalar.c - 1.0).abs().max() < 1e-11


def test_the_flow_does_not_feel_the_scalar(tmp_path):
    a = ChannelFlow(_config(tmp_path / 'a', scalar={'enabled': False}))
    b = ChannelFlow(_config(tmp_path / 'b', scalar={'bottom': {'type': 'dirichlet', 'value': 1.0}}))
    a.run_simulation(), b.run_simulation()
    assert torch.equal(a.u, b.u) and torch.equal(a.p, b.p)
    assert float(b.scalar.c[1:-1, 1:-1, 1:-1].max()) > 0.0


def test_restart_keeps_the_scalar(tmp_path):
    wall = {'bottom': {'type': 'dirichlet', 'value': 1.0}}
    first = ChannelFlow(_config(tmp_path / 'a', scalar=wall))
    first.run_simulation()
    saved = torch.tensor(np.load(tmp_path / 'a' / 'fields.npz')['c'])
    assert torch.equal(saved, first.scalar.c)
    flow = ChannelFlow(_config(tmp_path / 'b', scalar=wall, initialization={
        'field_file': str(tmp_path / 'a' / 'fields.npz')}))
    assert torch.equal(flow.scalar.c, saved)


@pytest.mark.parametrize('sections', [
    {'time': {'scheme': 'RK3'}},
    {'les': {'enabled': True, 'model': 'wale'}},
])
def test_what_the_scalar_cannot_do_yet_is_refused(tmp_path, sections):
    with pytest.raises(ValueError, match='scalar'):
        ChannelFlow(_config(tmp_path, **sections))
