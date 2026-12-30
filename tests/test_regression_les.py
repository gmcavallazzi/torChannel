"""Assertion-based tests for the LES closures (torchannel.les)."""

import math
import os
import sys

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.set_default_dtype(torch.float64)

from torchannel.les import MODELS, SubgridModel, velocity_gradient
from torchannel.operators import diffusion_u, diffusion_v, diffusion_w
from torchannel.solver import ChannelFlow, apply_bc_all
from torchannel.utils import with_far_ghosts
from torchannel.utils import compute_divergence, generate_grid

NX, NY, NZ, LX, LY, LZ = 16, 12, 20, 4.0, 2.0, 1.0
DX, DY = LX / NX, LY / NY


def _grid(stretching="bottom", nz=NZ):
    return generate_grid(1.6, nz, LZ, stretching_type=stretching)


def _random_fields(top="neumann", seed=3):
    torch.manual_seed(seed)
    u = torch.randn(NX + 1, NY + 2, NZ + 2)
    v = torch.randn(NX + 2, NY + 1, NZ + 2)
    u, v = with_far_ghosts(u, v)                 # drawn in the old shapes: the same numbers
    w = torch.randn(NX + 2, NY + 2, NZ + 1)
    apply_bc_all(u, v, w, top)
    return u, v, w


def _sgs(top="neumann", **cfg):
    _, _, dz_f, dz_c = _grid()
    return SubgridModel(cfg, NX, NY, NZ, DX, DY, dz_c, dz_f, 1e-3, top)


def _rhs(sgs, u, v, w):
    r = [torch.zeros_like(f) for f in (u, v, w)]
    sgs.add_rhs(u, v, w, *r)
    return r


def test_gradient_trace_is_the_discrete_divergence():
    u, v, w = _random_fields()
    _, _, dz_f, dz_c = _grid()
    g = velocity_gradient(u, v, w, NX, NY, NZ, DX, DY, dz_c, dz_f)
    div = compute_divergence(u, v, w, NX, NY, NZ, DX, DY, dz_f)
    assert torch.allclose(g[0][0] + g[1][1] + g[2][2], div, atol=1e-12)


def test_gradient_converges_at_second_order():
    """All nine components against an analytic periodic field, uniform grid."""
    def err(n):
        L = 2 * math.pi
        z_f, z_c, dz_f, dz_c = generate_grid(0, n, L, stretching_type="uniform")
        d = L / n
        face, cent = torch.arange(n + 1) * d, (torch.arange(n + 2) - 0.5) * d
        S, C = torch.sin, torch.cos
        f = lambda x, y, z: S(x)[:, None, None] * C(y)[None, :, None] * S(z)[None, None, :]
        u, v, w = f(face, cent, z_c), f(cent, face, z_c), f(cent, cent, z_f)
        g = velocity_gradient(u, v, w, n, n, n, d, d, dz_c, dz_f)
        x = y = cent[1:-1]
        z = z_c[1:-1]
        ex = (C(x)[:, None, None] * C(y)[None, :, None] * S(z),
              -S(x)[:, None, None] * S(y)[None, :, None] * S(z),
              S(x)[:, None, None] * C(y)[None, :, None] * C(z))
        return max(float((g[i][j] - ex[j]).abs().max()) for i in range(3) for j in range(3))

    assert math.log2(err(16) / err(32)) == pytest.approx(2.0, abs=0.15)


def test_smagorinsky_value_in_uniform_shear():
    G, c = 3.0, 0.17
    zero = torch.zeros(1, 1, 1)
    g = [[zero, zero, zero + G], [zero] * 3, [zero] * 3]
    fn, _ = MODELS["smagorinsky"]
    d = (0.1, 0.2, 0.4)
    assert float(fn(g, d, c)) == pytest.approx((c * (0.1 * 0.2 * 0.4) ** (1 / 3)) ** 2 * G)


@pytest.mark.parametrize("model", ["wale", "vreman"])
def test_no_eddy_viscosity_in_laminar_shear(model):
    """The property that makes these usable at a wall without damping."""
    _, z_c, _, _ = _grid()
    u, v, w = (torch.zeros_like(f) for f in _random_fields())
    u[:] = (z_c * (2 - z_c)).view(1, 1, -1)
    apply_bc_all(u, v, w, "neumann")
    s = _sgs(model=model)
    s.update(u, v, w)
    assert float(s.nu_t.abs().max()) < 1e-12


def test_wale_wall_scaling():
    """nu_t ~ z^3 for the generic no-slip expansion u,v ~ z, w ~ z^2."""
    fn, c = MODELS["wale"]

    def nut(z):
        a = 1.3 * z                        # du/dx etc. vanish linearly at a wall
        t = lambda x: torch.full((1, 1, 1), float(x))
        g = [[t(a), t(0.7 * z), t(5.0)], [t(0.4 * z), t(-0.5 * z), t(2.0)],
             [t(0.3 * z * z), t(0.2 * z * z), t(-a + 0.5 * z)]]
        return float(fn(g, (0.1, 0.1, 0.1), c))

    assert math.log2(nut(2e-3) / nut(1e-3)) == pytest.approx(3.0, abs=0.05)


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("top", ["neumann", "dirichlet"])
def test_sgs_conserves_momentum_and_dissipates(model, top):
    u, v, w = _random_fields(top)
    s = _sgs(top, model=model)
    ru, rv, rw = _rhs(s, u, v, w)
    _, _, dz_f, dz_c = _grid()
    I = (slice(1, NX + 1), slice(1, NY + 1), slice(1, NZ + 1))
    J = (slice(1, NX + 1), slice(1, NY + 1), slice(1, NZ))
    scale = float((ru[I].abs() * dz_f).sum())
    assert scale > 0
    # No net force: the stress telescopes and nu_t is zero on the walls.
    assert abs(float((ru[I] * dz_f).sum())) < 1e-12 * scale
    assert abs(float((rv[I] * dz_f).sum())) < 1e-12 * scale
    work = float((u[I] * ru[I] * dz_f).sum() + (v[I] * rv[I] * dz_f).sum()
                 + (w[J] * rw[J] * dz_c[1:NZ]).sum())
    assert work < 0, "an eddy viscosity must drain resolved energy"


def test_constant_nu_t_reduces_to_the_laplacian():
    """div(2 nu S) = nu lap(u) for a solenoidal field: checks every stencil,
    including the transpose terms and the periodic seam, against operators.py."""
    from torchannel.projection import project_velocity
    from torchannel.projection_fft import initialize_fft_solver, solve_poisson_fft
    _, _, dz_f, dz_c = _grid()
    u, v, w = _random_fields()
    fft = initialize_fft_solver(NX, NY, NZ, DX, DY, dz_c, dz_f, "neumann")
    p = solve_poisson_fft(compute_divergence(u, v, w, NX, NY, NZ, DX, DY, dz_f), fft)
    project_velocity(u, v, w, p, NX, NY, NZ, DX, DY, dz_c, dz_f, 1.0)
    apply_bc_all(u, v, w, "neumann")

    from torchannel.les import sgs_rhs
    nu = 0.37
    nut = torch.full((NX + 2, NY + 2, NZ + 2), nu)
    fu, fv, fw, _ = sgs_rhs(u, v, w, nut, 1.0, 1.0, 1.0, NX, NY, NZ, DX, DY, dz_c, dz_f)
    a = (NX, NY, NZ, DX, DY, dz_c, dz_f, nu)
    k = slice(1, NZ - 1)       # away from the walls, where the BC breaks the identity
    I = (slice(1, NX + 1), slice(1, NY + 1))
    for got, full in ((fu, diffusion_u(u, *a)), (fv, diffusion_v(v, *a)), (fw, diffusion_w(w, *a))):
        ref = full[I][:, :, 1:got.shape[2] + 1]
        assert torch.allclose(got[:, :, k], ref[:, :, k], atol=1e-9 * float(ref.abs().max()))


def _config(tmp_path, **over):
    cfg = {
        "grid": {"nx": 16, "ny": 16, "nz": 24},
        "domain": {"Lx": 4.0, "Ly": 2.0, "Lz": 1.0, "stretching_type": "bottom"},
        "flow": {"Re": 2870.0, "Re_tau": 180.0, "U_bulk": 1.0, "gamma": 1.6},
        "boundary_conditions": {"top_wall": {"type": "neumann"}},
        "initialization": {"type": "vortices", "perturbation_intensity": 0.05,
                           "n_vortices": 2, "seed": 7},
        "time": {"dt": 2e-3, "n_steps": 10, "t_max": 1e9, "CFL_target": 0.25,
                 "dt_update_interval": 0, "dt_max": 5e-3, "dt_min": 1e-5, "scheme": "IMEX"},
        "compute": {"device": "cpu"},
        "output": {"results_folder": str(tmp_path / "out"), "n_out": 5, "n_save": 10},
        "statistics": {"n_stats": 1, "t_stats": 0.0, "spectra_z": [0.1]},
    }
    for k, d in over.items():
        cfg.setdefault(k, {}).update(d)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


@pytest.mark.parametrize("precision", ["float64", "mixed"])
def test_les_runs_end_to_end(tmp_path, precision):
    flow = ChannelFlow(_config(tmp_path, les={"enabled": True, "model": "wale"},
                               compute={"precision": precision}))
    flow.run_simulation()
    div = compute_divergence(flow.u, flow.v, flow.w, flow.nx, flow.ny, flow.nz,
                             flow.dx, flow.dy, flow.dz_f_c)
    assert float(div.abs().max()) < (1e-10 if precision == "float64" else 1e-2)
    assert flow.sgs.nu_t.dtype == flow.dtype
    assert float(flow.sgs.nu_t[1:-1, 1:-1, 1:-1].max()) > 0
    with np.load(tmp_path / "out" / "sgs_stats.npz") as d:
        assert int(d["n_samples"]) == 10
        assert d["tau_sgs_xz"].shape == (25,)
        assert d["tau_sgs_xz"][0] == 0.0, "SGS stress must vanish on the wall"


def test_custom_closure_is_called_and_used(tmp_path):
    """The documented hook for learned models: any f(g, d) -> nu_t."""
    flow = ChannelFlow(_config(tmp_path, les={"enabled": True}))
    flow.sgs.model = lambda g, d: torch.full_like(g[0][0], 0.01)
    flow.step_imex(flow.dt)
    # nu_t is evaluated in les.model_dtype (float32 by default)
    assert torch.allclose(flow.sgs.nu_t[1:-1, 1:-1, 1:-1], torch.tensor(0.01, dtype=torch.float64), rtol=1e-7, atol=0)


def test_dt_respects_the_explicit_viscous_limit(tmp_path):
    flow = ChannelFlow(_config(tmp_path, les={"enabled": True}))
    flow.sgs.nu_t[:] = 1.0
    lam = 4 * (1 / flow.dx ** 2 + 1 / flow.dy ** 2 + 1 / float(flow.dz_f.min()) ** 2)
    assert flow.compute_cfl_dt() * lam < 1.0


def test_unknown_model_and_scheme_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="les.model"):
        _sgs(model="dynamic")
    with pytest.raises(ValueError, match="IMEX"):
        ChannelFlow(_config(tmp_path, les={"enabled": True}, time={"scheme": "FE"}))


def test_stationarity_check_tells_settled_from_drifting():
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts",
                        "check_stationarity.py")
    spec = importlib.util.spec_from_file_location("check_stationarity", path)
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)

    rng = np.random.default_rng(0)
    t = np.linspace(0, 400, 4001)
    tau, noise = 2.0, np.zeros(4001)                 # AR(1), known integral time
    a = math.exp(-0.1 / tau)
    for i in range(1, len(t)):
        noise[i] = a * noise[i - 1] + math.sqrt(1 - a * a) * rng.normal()
    settled = 5 + 0.1 * noise - 3 * np.exp(-t / 10)
    r = cs.analyse(t, settled, 80.0)
    assert r["plateau"] and 15 < r["t0"] < 80 and abs(r["drift"]) < 2
    assert r["tau"] == pytest.approx(tau, rel=0.5)
    assert abs(r["mean"] - 5) < 3 * r["se"]
    assert abs(cs.analyse(t, 5 + 0.1 * noise + 0.003 * t, 80.0)["drift"]) > 2
