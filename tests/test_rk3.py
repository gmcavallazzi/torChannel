"""The RK3 time scheme (time.scheme: RK3) and the scheme switch."""

import math

import numpy as np
import pytest
import torch
import yaml

from torchannel.solver import ChannelFlow, apply_bc_all
from torchannel.utils import compute_divergence

torch.set_default_dtype(torch.float64)


def _config(tmp_path, scheme, **sections):
    cfg = {
        'grid': {'nx': 8, 'ny': 8, 'nz': 16},
        'domain': {'Lx': 2 * np.pi, 'Ly': np.pi, 'Lz': 2.0, 'stretching_type': 'symmetric'},
        'flow': {'Re': 2792.8, 'Re_tau': 180.0, 'U_bulk': 1.0, 'gamma': 1.6},
        'boundary_conditions': {'top_wall': {'type': 'dirichlet'}},
        'initialization': {'type': 'vortices', 'seed': 5},
        'solver': {'type': 'fft'},
        'time': {'dt': 2e-3, 'n_steps': 10, 't_max': 1e9, 'CFL_target': 0.2,
                 'dt_update_interval': 0, 'dt_max': 0.02, 'dt_min': 1e-6, 'scheme': scheme},
        'compute': {'device': 'cpu'},
        'output': {'results_folder': str(tmp_path), 'n_out': 100000, 'n_save': 100000},
        'statistics': {'n_stats': 0},
    }
    cfg.update(sections)
    path = tmp_path / f'{scheme}.yaml'
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def _flow(tmp_path, scheme, **sections):
    """A small channel with a genuinely 3-D, divergence-free perturbation."""
    sim = ChannelFlow(_config(tmp_path, scheme, **sections))
    g = torch.Generator().manual_seed(11)
    for q in (sim.u, sim.v, sim.w):
        q += 0.10 * torch.randn(q.shape, generator=g, dtype=q.dtype)
    apply_bc_all(sim.u, sim.v, sim.w, sim.top_wall_bc_type)
    sim._subtract_gradient(sim._solve_pressure(sim._divergence()), 1.0)
    apply_bc_all(sim.u, sim.v, sim.w, sim.top_wall_bc_type)
    sim.p = torch.zeros_like(sim.p)
    return sim


def _run(sim, dt, t_end):
    step = sim.step_rk3 if sim.time_scheme == 'RK3' else sim.step_imex
    for _ in range(round(t_end / dt)):
        step(dt)
        sim.current_step += 1
    return sim.u.clone()


def test_scheme_names(tmp_path):
    assert ChannelFlow(_config(tmp_path, 'IMEX')).time_scheme == 'AB2'   # the old name
    assert ChannelFlow(_config(tmp_path, 'AB2')).time_scheme == 'AB2'
    assert ChannelFlow(_config(tmp_path, 'RK3')).time_scheme == 'RK3'


@pytest.mark.parametrize("model", ['canopy', 'obstacles'])
def test_rk3_refuses_the_forced_models(tmp_path, model):
    """Forcing at the RK substeps is not the AB2 constraint force: AB2 only."""
    with pytest.raises(ValueError, match="AB2"):
        ChannelFlow(_config(tmp_path, 'RK3', **{model: {'enabled': True}}))


def test_rk3_substeps_span_one_step():
    coeffs = ChannelFlow.RK3_COEFFS
    assert math.isclose(sum(g + z for g, z in coeffs), 1.0, abs_tol=1e-15)
    assert coeffs[0][1] == 0.0          # self-starting: no history on the first substep


def test_rk3_projects_and_holds_the_flow_rate(tmp_path):
    sim = _flow(tmp_path, 'RK3')
    for _ in range(5):
        u_bulk, _ = sim.step_rk3(2e-3)
        sim.current_step += 1
        div = compute_divergence(sim.u, sim.v, sim.w, sim.nx, sim.ny, sim.nz,
                                 sim.dx, sim.dy, sim.dz_f)
        assert float(div.abs().max()) < 1e-12
        assert abs(float(u_bulk) - sim.U_bulk) < 1e-13
        assert sim.rhs_prev is None                     # no history crosses a step


def test_both_schemes_are_second_order(tmp_path):
    """Second order overall (Crank-Nicolson in z caps it), and RK3 more accurate than
    AB2 at the same dt. The body force is frozen so that the flow-rate constraint is
    not part of the measurement.

    Guards the Crank-Nicolson splitting: its explicit half must act on u^n alone.
    Applied to u^n + dt N it adds dt^2 nu/2 D2 N per step, and both schemes measured
    first order (AB2 0.96, RK3 1.04) before it was fixed."""
    t_end, dts = 0.024, (4e-3, 2e-3, 1e-3)

    def solve(scheme, dt):
        sim = _flow(tmp_path, scheme)
        sim.freeze_forcing = True
        return _run(sim, dt, t_end)

    err = {}
    for scheme in ('RK3', 'AB2'):
        ref = solve(scheme, 1.25e-4)
        err[scheme] = [float((solve(scheme, dt) - ref).abs().max()) for dt in dts]
        order = [math.log2(a / b) for a, b in zip(err[scheme], err[scheme][1:])]
        assert min(order) > 1.9, f"{scheme} order {order}, errors {err[scheme]}"
    assert all(10 * r < a for r, a in zip(err['RK3'], err['AB2'])), err


def test_rk3_runs_with_les(tmp_path):
    sim = _flow(tmp_path, 'RK3', les={'enabled': True, 'model': 'wale'})
    for _ in range(3):
        u_bulk, _ = sim.step_rk3(2e-3)
        sim.current_step += 1
    assert torch.isfinite(sim.u).all()
    assert abs(float(u_bulk) - sim.U_bulk) < 1e-13


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("scheme", ["AB2", "RK3"])
@pytest.mark.parametrize("flow", [{}, {"pressure_gradient": 0.01}])
@pytest.mark.parametrize("top", ["dirichlet", "neumann"])      # closed and open channel
def test_fused_step_matches_unfused(tmp_path, monkeypatch, scheme, flow, top):
    """The fused kernels (increment in the RHS kernel, divergence into the Poisson
    input, projection + bulk shift + pressure update in one pass) against the
    PyTorch path, step for step. Odd sizes: partial tiles."""
    def run(fused):
        cfg = _config(tmp_path, scheme, grid={'nx': 12, 'ny': 10, 'nz': 40},
                      compute={'device': 'cuda'},
                      boundary_conditions={'top_wall': {'type': top}},
                      flow={'Re': 2792.8, 'Re_tau': 180.0, 'U_bulk': 1.0, 'gamma': 1.6, **flow})
        with monkeypatch.context() as m:
            if not fused:
                m.setattr("torchannel.stencils.available", lambda *t: False)
            sim = ChannelFlow(cfg)
            g = torch.Generator().manual_seed(11)
            for q in (sim.u, sim.v, sim.w):
                q += 0.10 * torch.randn(q.shape, generator=g, dtype=q.dtype).to(q.device)
            apply_bc_all(sim.u, sim.v, sim.w, sim.top_wall_bc_type)
            sim._subtract_gradient(sim._solve_pressure(sim._divergence()), 1.0)
            apply_bc_all(sim.u, sim.v, sim.w, sim.top_wall_bc_type)
            sim.p = torch.zeros_like(sim.p)
            _run(sim, 2e-3, 0.02)
            return [q.clone() for q in (sim.u, sim.v, sim.w, sim.p)], float(sim.forcing)
    (got, f_got), (ref, f_ref) = run(True), run(False)
    # p' = (velocity rounding) / dt: p agrees to ~1e-11 at this dt and worse at smaller
    # ones, while the velocities agree to ~1e-15 whatever the dt
    for a, b, tol in zip(got, ref, (1e-13, 1e-13, 1e-13, 1e-9)):
        assert torch.allclose(a, b, rtol=0, atol=tol * b.abs().max()), float((a - b).abs().max())
    assert f_got == pytest.approx(f_ref, rel=1e-9)
