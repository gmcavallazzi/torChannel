"""Assertion-based tests for grid-aligned solids (torchannel.obstacles)."""

import math
import os
import sys

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.set_default_dtype(torch.float64)

# Velocities as the solver holds them: u with a ghost plane at nx+1 and v at ny+1,
# periodic images of planes 1. The arrays are drawn in their old shape, so that
# the numbers of these tests are what they always were.
_fx = lambda u: torch.cat([u, u[1:2]], dim=0)
_fy = lambda v: torch.cat([v, v[:, 1:2]], dim=1)

from torchannel.obstacles import Obstacles
from torchannel.operators import solve_implicit_diffusion_u, solve_implicit_diffusion_v
from torchannel.solver import ChannelFlow, apply_bc_all
from torchannel.utils import compute_divergence, generate_grid, generate_hybrid_grid


def _config(tmp_path, n=(8, 8, 16), L=(1.0, 1.0, 1.0), nu=1.0, dt=2e-3, top="neumann",
            obstacles=None, stretching="uniform", **over):
    cfg = {
        "grid": dict(zip(("nx", "ny", "nz"), n)),
        "domain": {**dict(zip(("Lx", "Ly", "Lz"), L)), "stretching_type": stretching},
        "flow": {"Re": 1.0 / nu, "Re_tau": 1.0, "U_bulk": 0.1, "gamma": 1.6},
        "boundary_conditions": {"top_wall": {"type": top}},
        "initialization": {"type": "parabolic"},
        "time": {"dt": dt, "n_steps": 10, "t_max": 1e9, "CFL_target": 0.25,
                 "dt_update_interval": 0, "dt_max": 5e-3, "dt_min": 1e-5, "scheme": "IMEX"},
        "compute": {"device": "cpu"},
        "output": {"results_folder": str(tmp_path / "out"), "n_out": 5, "n_save": 5},
        "statistics": {"n_stats": 0},
    }
    if obstacles:
        cfg["obstacles"] = {"enabled": True, **obstacles}
    for k, d in over.items():
        cfg.setdefault(k, {}).update(d)
    if stretching not in ("symmetric", "bottom"):
        del cfg["flow"]["gamma"]                      # not needed, so must not be asked for
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def _march(flow, n):
    for _ in range(n):
        flow.step_imex(flow.dt)
    return flow


def _obstacles(cfg, n=(16, 16, 16), L=(4.0, 4.0, 4.0), stretching="uniform", top="neumann"):
    z_f, z_c, dz_f, dz_c = generate_grid(1.6, n[2], L[2], stretching_type=stretching)
    return Obstacles(cfg, *n, *L, z_f, z_c, dz_c, dz_f, top)


# -- geometry ---------------------------------------------------------------

def test_staggered_cubes_have_the_nominal_density():
    ob = _obstacles({"type": "cubes", "h": 1.0, "n_x": 2, "n_y": 2})
    assert ob.plan_density == pytest.approx(0.25)
    assert ob.frontal_density == pytest.approx(0.25)
    assert ob.h_max == pytest.approx(1.0)
    roofs = ob.solid[:, :, 0]
    assert not torch.equal(roofs[:8], roofs[8:]), "second row should be shifted"
    assert torch.equal(roofs[:8], roofs[8:].roll(4, 1))


def test_box_across_the_periodic_seam_equals_its_translate():
    a = _obstacles({"type": "boxes", "boxes": [[3.5, 4.5, 1.0, 2.0, 0.0, 1.0]]})
    b = _obstacles({"type": "boxes", "boxes": [[0.5, 1.5, 1.0, 2.0, 0.0, 1.0]]})
    assert torch.equal(a.solid, b.solid.roll(-4, 0))


def test_surface_nodes_are_solid():
    ob = _obstacles({"type": "boxes", "boxes": [[1.0, 2.0, 1.0, 2.0, 0.0, 1.0]]})
    # dx = 0.25: cells 4..7 solid, so x-faces at x = 1.0 .. 2.0 are nodes 3..7.
    assert ob.solid_u[:, 5, 0].nonzero().flatten().tolist() == [3, 4, 5, 6, 7]
    # w nodes: faces z = 0.25 .. 1.0, i.e. including the roof itself.
    assert ob.solid_w[5, 5].nonzero().flatten().tolist() == [0, 1, 2, 3]


def test_height_map_file(tmp_path):
    h = np.zeros((16, 16)); h[2:6, 3:7] = 1.0
    np.save(tmp_path / "h.npy", h)
    ob = _obstacles({"type": "file", "file": str(tmp_path / "h.npy")})
    assert int(ob.solid.sum()) == 4 * 4 * 4


def test_misaligned_geometry_warns(capsys):
    _obstacles({"type": "boxes", "boxes": [[1.0, 2.1, 1.0, 2.0, 0.0, 1.0]]})
    assert "snapped" in capsys.readouterr().out


# -- implicit solve ---------------------------------------------------------

@pytest.mark.parametrize("top", ["neumann", "dirichlet"])
def test_masked_solve_matches_the_channel_solve_away_from_solids(top):
    """Columns without solids must get the solver's own Crank-Nicolson."""
    nx, ny, nz = 16, 16, 16
    ob = _obstacles({"type": "boxes", "boxes": [[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]},
                    stretching="bottom", top=top)
    torch.manual_seed(0)
    u, v, w = _fx(torch.randn(nx + 1, ny + 2, nz + 2)), _fy(torch.randn(nx + 2, ny + 1, nz + 2)), \
        torch.randn(nx + 2, ny + 2, nz + 1)
    apply_bc_all(u, v, w, top)
    dt, nu = torch.tensor(0.02), 0.7
    a = (dt, nx, ny, nz, ob.dz_c, ob.dz_f, nu)
    ru = solve_implicit_diffusion_u(u, *a, top_wall_bc_type=top)
    rv = solve_implicit_diffusion_v(v, *a, top_wall_bc_type=top)
    ob.implicit_diffusion(u, v, w, ob.explicit_diffusion(u, v, w), dt, nu)
    I = (slice(8, 14), slice(8, 14), slice(1, nz + 1))
    assert torch.allclose(u[I], ru[I], atol=1e-12)
    assert torch.allclose(v[I], rv[I], atol=1e-12)
    assert float(ob.leak(u, v, w)) == 0.0


# -- exact solutions --------------------------------------------------------

def test_solid_slab_is_a_raised_floor(tmp_path):
    """Filling z < 1/2 must reproduce the channel that starts at z = 1/2.

    Fails by tens of percent if tangential no-slip is imposed at the first solid
    node instead of at the surface half a cell above it.
    """
    f = 1.0
    ob = ChannelFlow(_config(tmp_path, n=(4, 4, 16), obstacles={
        "type": "boxes", "boxes": [[0, 1, 0, 1, 0, 0.5]]}, flow={"pressure_gradient": f}))
    ch = ChannelFlow(_config(tmp_path, n=(4, 4, 8), L=(1.0, 1.0, 0.5),
                             flow={"pressure_gradient": f}))
    _march(ob, 1500), _march(ch, 1500)
    up, ref = ob.u[2, 2, 9:17], ch.u[2, 2, 1:9]
    assert torch.allclose(up, ref, rtol=1e-9)
    z = ch.z_c[1:-1]
    # The reflected-ghost wall offsets a parabola by exactly f dz^2 / 8.
    dz = 1 / 16
    assert torch.allclose(ref, f * (z * (0.5 - z / 2) + dz ** 2 / 8), rtol=1e-8)
    # The whole body force on the fluid ends up as roof friction.
    fric = float(ob.obstacles.friction_drag_profile(ob.u, ob.nu).sum())
    assert fric == pytest.approx(f * ob.obstacles.fluid_volume_u, rel=1e-8)


def _duct_error(tmp_path, n):
    """Flow along a slot between full-height side walls, 1/4 < y < 3/4."""
    dt = 0.2 / (2 * n) ** 2          # explicit xy-diffusion: 4 nu dt / dy^2 < 1
    flow = ChannelFlow(_config(tmp_path, n=(4, 2 * n, n), L=(4.0, 1.0, 0.5), dt=dt, obstacles={
        "type": "boxes", "boxes": [[0, 4, 0, 0.25, 0, 0.5], [0, 4, 0.75, 1.0, 0, 0.5]]},
        flow={"pressure_gradient": 1.0}))
    _march(flow, int(0.4 / dt))
    # Half-depth of a duct |y| < a = 1/4, 0 < z < 2b = 1 (free-slip lid = symmetry).
    a, b = 0.25, 0.5
    y = (torch.arange(2 * n) + 0.5) / (2 * n) - 0.5
    z = flow.z_c[1:-1]
    Y, Z = torch.meshgrid(y, z - b, indexing="ij")
    ex = 0.5 * (a * a - Y ** 2)
    for m in range(1, 60, 2):
        k = m * math.pi / (2 * a)
        ex -= (16 * a * a / (m * math.pi) ** 3 * (-1) ** ((m - 1) // 2)
               * torch.cosh(k * Z) / math.cosh(k * b) * torch.cos(k * Y))
    inside = Y.abs() < a
    got = flow.u[2, 1:-1, 1:-1]
    assert float(got[~inside].abs().max()) < 1e-12
    return float(((got - ex)[inside] ** 2).mean().sqrt() / ex[inside].max())


def test_duct_flow_converges_at_second_order(tmp_path):
    e8, e16 = _duct_error(tmp_path, 8), _duct_error(tmp_path, 16)
    assert e16 < 0.01
    assert math.log2(e8 / e16) > 1.8


# -- cube: force balance, constraints, plumbing -----------------------------

CUBE = {"type": "boxes", "boxes": [[0.25, 0.75, 0.25, 0.75, 0.0, 0.5]]}


def test_steady_drag_balances_the_body_force(tmp_path):
    """Surface integrals of p and du/dn against the force put in: the discrete
    budget must close, not merely converge."""
    flow = _march(ChannelFlow(_config(tmp_path, n=(8, 8, 8), dt=1.5e-3, obstacles=CUBE,
                                      flow={"pressure_gradient": 1.0})), 2000)
    ob = flow.obstacles
    form = float(ob.form_drag_profile(flow.p).sum())
    fric = float(ob.friction_drag_profile(flow.u, flow.nu).sum())
    ground = flow.discrete_wall_stress()[0]
    applied = ob.fluid_volume_u
    assert form > 0 and fric > 0 and ground > 0
    assert (form + fric + ground) / applied == pytest.approx(1.0, abs=1e-5)
    assert ob.friction_velocity(flow.forcing) ** 2 == pytest.approx(applied)


def test_steady_drag_balances_on_a_stretched_grid(tmp_path):
    """Same budget with fine uniform cells up to the roof and stretched ones above,
    and with the pressure solved by eigenvectors."""
    flow = _march(ChannelFlow(_config(
        tmp_path, n=(8, 8, 9), dt=1.5e-3, obstacles=CUBE, stretching="hybrid",
        grid={"nz_uniform": 6, "nz_stretched": 3}, solver={"poisson": "diagonal"},
        domain={"z_transition": 0.6, "gamma_stretched": "auto"},
        flow={"pressure_gradient": 1.0})), 2000)
    ob = flow.obstacles
    assert ob.h_max == pytest.approx(0.5)
    assert float(flow.dz_f[-1]) > 1.2 * float(flow.dz_f[0])
    drag = float(ob.form_drag_profile(flow.p).sum()
                 + ob.friction_drag_profile(flow.u, flow.nu).sum())
    ground = flow.discrete_wall_stress()[0]
    assert (drag + ground) / ob.fluid_volume_u == pytest.approx(1.0, abs=1e-5)


def test_hybrid_grid_continues_the_uniform_spacing():
    z_f, _, dz_f, _ = generate_hybrid_grid(48, 32, 1.5, 4.0, "auto")
    assert float(z_f[32]) == pytest.approx(1.0) and float(z_f[-1]) == pytest.approx(4.0)
    ratio = dz_f[1:] / dz_f[:-1]
    assert float(ratio[47]) == pytest.approx(1.0, abs=1e-6)
    assert 1.0 - 1e-9 < float(ratio.min()) and float(ratio.max()) < 1.08


def test_fast_settings_follow_the_reference(tmp_path):
    """Mixed precision with the single-precision pressure solve against float64."""
    def run(name, **over):
        (tmp_path / name).mkdir()
        flow = ChannelFlow(_config(
            tmp_path / name, n=(16, 16, 16), nu=1e-2, dt=2e-3, obstacles=CUBE,
            les={"enabled": True}, flow={"pressure_gradient": 1.0},
            initialization={"type": "vortices", "perturbation_intensity": 0.1, "seed": 1},
            **over))
        flow._audit_dtypes()
        return _march(flow, 50)

    ref = run("ref")
    fast = run("fast", compute={"precision": "mixed"}, solver={"poisson": "diagonal"})
    assert fast.u.dtype == fast.p.dtype == torch.float32
    assert float((fast.u.double() - ref.u).abs().max()) < 1e-4 * float(ref.u.abs().max())
    div = compute_divergence(fast.u, fast.v, fast.w, 16, 16, 16, fast.dx, fast.dy, fast.dz_f_c)
    assert float(div.abs().max()) < 1e-4


def test_flow_rate_divergence_and_leak(tmp_path):
    def run(n_iter):
        flow = _march(ChannelFlow(_config(tmp_path, n=(16, 16, 16), nu=0.01, dt=5e-3,
                                          obstacles={**CUBE, "n_iter": n_iter})), 40)
        div = compute_divergence(flow.u, flow.v, flow.w, 16, 16, 16, flow.dx, flow.dy, flow.dz_f)
        assert float(div.abs().max()) < 1e-11
        ub = flow.u[1:17, 1:17, 1:17].mean()         # uniform grid
        assert float(ub) == pytest.approx(0.1, rel=1e-10)
        return float(flow.obstacles.leak(flow.u, flow.v, flow.w)) / 0.1

    one, four = run(1), run(4)
    assert one < 0.05
    assert four < 0.5 * one


@pytest.mark.parametrize("les", [False, True])
def test_end_to_end_with_statistics(tmp_path, les):
    cfg = _config(tmp_path, n=(16, 16, 16), nu=1e-3, obstacles=CUBE,
                  les={"enabled": les}, statistics={"n_stats": 1, "t_stats": 0.0},
                  initialization={"type": "vortices", "perturbation_intensity": 0.1, "seed": 1})
    flow = ChannelFlow(cfg)
    flow.run_simulation()
    out = tmp_path / "out"
    with np.load(out / "turbulence_stats.npz") as d:
        # Reynolds + dispersive must be the total flux, and U the plane mean.
        tot = flow.turbulence_stats.sums["uw"].numpy() / 10
        assert np.allclose(d["uw_reynolds"] + d["uw_dispersive"], tot, atol=1e-15)
        assert np.allclose(d["U_sup"], d["U"].mean(axis=(0, 1)))
        assert np.all(d["uu_reynolds"] > -1e-15) and np.all(d["uu_dispersive"] > -1e-15)
        assert np.abs(d["W"].mean(axis=(0, 1))).max() < 1e-14
    with np.load(out / "timeseries.npz") as d:
        assert len(d["form_drag"]) == len(d["step"]) == 2
    n = flow.turbulence_stats.n_samples
    flow.turbulence_stats.load_state(str(out / "turbulence_stats_state.npz"))
    assert flow.turbulence_stats.n_samples == n == 10
    if les:
        assert float(flow.sgs.nu_t[1:-1, 1:-1, 1:-1][flow.obstacles.solid].abs().max()) == 0.0


def test_sgs_exerts_no_stress_on_obstacle_surfaces(tmp_path):
    flow = ChannelFlow(_config(tmp_path, n=(16, 16, 16), obstacles=CUBE, les={"enabled": True}))
    xy, xz, yz = flow.obstacles.open_edges()
    assert xy.shape == (17, 17, 16) and xz.shape == (17, 16, 17) and yz.shape == (16, 17, 17)
    # Vertical edge at the cube corner (x, y) = (1/4, 1/4) -> edge index 4, 4.
    assert not xy[4, 4, 0] and xy[3, 3, 0] and xy[4, 4, 8]


def test_canopy_and_obstacles_are_exclusive(tmp_path):
    with pytest.raises(ValueError, match="canopy"):
        ChannelFlow(_config(tmp_path, obstacles=CUBE, canopy={"enabled": True}))


# -- checkpointing and continuation -----------------------------------------

def _cli(tmp_path, cfg, *args):
    from torchannel.cli import run
    assert run([cfg, *args]) == 0
    return tmp_path / "out"


@pytest.mark.parametrize("obstacles", [None, CUBE])
def test_statistics_accumulate_across_runs(tmp_path, obstacles):
    """spin up without statistics -> sample -> sample more, three processes' worth."""
    cfg = _config(tmp_path, n=(16, 16, 16), nu=1e-3, dt=1e-3, obstacles=obstacles,
                  les={"enabled": True}, statistics={"n_stats": 1, "t_stats": 0.0},
                  output={"n_out": 1, "n_save": 4}, time={"n_steps": 10**6},
                  initialization={"type": "vortices", "seed": 1})
    half = 0.5e-3
    out = _cli(tmp_path, cfg, "--no-stats", "--t-max", str(0.010 - half))
    assert not (out / "turbulence_stats_state.npz").exists()
    _cli(tmp_path, cfg, "--continue", "--t-max", str(0.016 - half))
    with np.load(out / "turbulence_stats_state.npz") as d:
        assert int(d["n_samples"]) == 6, "sampling must start at the restart"
        first = d["U" if obstacles else "U_sum"].copy()
    _cli(tmp_path, cfg, "--continue", "--t-max", str(0.026 - half))
    with np.load(out / "turbulence_stats_state.npz") as d:
        assert int(d["n_samples"]) == 16
        if not obstacles:
            assert int(d["n_face_samples"]) == 16
        total = d["U" if obstacles else "U_sum"]
        assert not np.allclose(total, first)
    with np.load(out / "sgs_stats.npz") as d:
        assert int(d["n_samples"]) == 16
    with np.load(out / "timeseries.npz") as d:
        assert d["step"].tolist() == list(range(1, 27)), "no gap or overlap in the history"
    # One current and one previous checkpoint, the pair consistent.
    with np.load(out / "fields.npz") as a, np.load(out / "fields_prev.npz") as b:
        assert int(a["step"]) == 26 and int(b["step"]) == 24
    with np.load(out / "turbulence_stats_state_prev.npz") as d:
        assert int(d["n_samples"]) == 14
    assert len(list(out.glob("fields*_prev.npz"))) == 1


def test_split_obstacle_run_stays_on_the_same_trajectory(tmp_path):
    """Pressure and forcing survive a restart. Only the AB2 history is lost, which
    costs one Euler step -- so compare against the size of the evolution itself."""
    kw = dict(n=(16, 16, 16), nu=1e-2, dt=1e-3, obstacles=CUBE, time={"n_steps": 10**6})
    cfg = _config(tmp_path, **kw, initialization={"type": "vortices", "seed": 1})
    out = _cli(tmp_path, cfg, "--t-max", "0.0295")
    one = np.load(out / "fields.npz")["u"]
    _cli(tmp_path, cfg, "--t-max", "0.0195")
    start = np.load(out / "fields.npz")["u"]
    _cli(tmp_path, cfg, "--continue", "--t-max", "0.0295")
    two = np.load(out / "fields.npz")["u"]
    assert np.abs(two - one).max() < 1e-2 * np.abs(one - start).max()
