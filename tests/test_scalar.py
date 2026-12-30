"""Assertion-based tests for the passive scalar (torchannel.scalar)."""

import math
import os

import numpy as np
import pytest
import torch
import yaml

torch.set_default_dtype(torch.float64)

# Velocities as the solver holds them: u with a ghost plane at nx+1 and v at ny+1,
# periodic images of planes 1. The arrays are drawn in their old shape, so that
# the numbers of these tests are what they always were.
_fx = lambda u: torch.cat([u, u[1:2]], dim=0)
_fy = lambda v: torch.cat([v, v[:, 1:2]], dim=1)

from torchannel import tridiag
from torchannel.scalar import Scalar
from torchannel.solver import ChannelFlow, apply_bc_all
from torchannel.utils import generate_grid

NX, NY, NZ, LX, LY, LZ = 8, 6, 12, 4.0, 2.0, 1.0


def _scalar(nx=NX, nz=NZ, stretching="bottom", nu=1e-2, **cfg):
    _, z_c, dz_f, dz_c = generate_grid(1.6, nz, LZ, stretching_type=stretching)
    return Scalar(cfg, nx, NY, nz, LX / nx, LY / NY, z_c, dz_c, dz_f, nu, "cpu"), z_c


def _velocity(nx=NX, nz=NZ, seed=3):
    torch.manual_seed(seed)
    u = _fx(torch.randn(nx + 1, NY + 2, nz + 2))
    v = _fy(torch.randn(nx + 2, NY + 1, nz + 2))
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


# ---- bounded advection

def _carry_a_square_wave(scheme, nx=32, stretching="uniform", along="x"):
    """A top hat between 0 and 1 carried a quarter of the box, Courant number 0.4."""
    s, _ = _scalar(nx=nx, nz=nx, stretching=stretching, scheme=scheme)
    s.alpha = 0.0
    u, v, w = (torch.zeros_like(f) for f in _velocity(nx=nx, nz=nx))
    if along == "x":
        u.fill_(1.0)
        x = (torch.arange(nx + 2) - 0.5) * LX / nx
        s.c[:] = ((x > 0.25 * LX) & (x < 0.5 * LX)).double().view(-1, 1, 1)
        dt = 0.4 * LX / nx
    else:                       # up through a stretched grid and out, the wall blowing
        w.fill_(1.0)
        z = (torch.arange(nx + 2) - 0.5) / nx
        s.c[:] = ((z > 0.25) & (z < 0.5)).double().view(1, 1, -1)
        dt = 0.4 * float(s._vol.min()) / (LX / nx * LY / NY)
    s.apply_bc()
    before = s.total()
    for _ in range(int(0.25 * (LX if along == "x" else 1.0) / dt)):
        s.step(u, v, w, dt)
    return s, before


@pytest.mark.parametrize("scheme, lowest", [("central", -0.1), ("limited", 0.0), ("upwind", 0.0)])
def test_only_the_bounded_schemes_keep_a_top_hat_between_0_and_1(scheme, lowest):
    s, before = _carry_a_square_wave(scheme)
    inner = s.c[1:-1, 1:-1, 1:-1]
    assert s.total() == pytest.approx(before, rel=1e-13)
    if scheme == "central":
        assert float(inner.min()) < lowest and float(inner.max()) > 1.0 - lowest
    else:
        assert float(inner.min()) >= -1e-14 and float(inner.max()) <= 1.0 + 1e-14


@pytest.mark.parametrize("scheme", ["limited", "upwind"])
def test_bounded_on_a_stretched_grid(scheme):
    s, _ = _carry_a_square_wave(scheme, stretching="bottom", along="z")
    inner = s.c[1:-1, 1:-1, 1:-1]
    assert float(inner.min()) >= -1e-14 and float(inner.max()) <= 1.0 + 1e-14


def _sine_error(scheme, nx):
    s, _ = _scalar(nx=nx, stretching="uniform", scheme=scheme)
    s.alpha = 0.0
    u, v, w = (torch.zeros_like(f) for f in _velocity(nx=nx))
    u.fill_(1.0)
    x = (torch.arange(nx + 2) - 0.5) * LX / nx
    s.c[:] = torch.sin(2 * math.pi * x / LX).view(-1, 1, 1)
    steps = 2 * nx
    for _ in range(steps):
        s.step(u, v, w, 0.25 * LX / steps)
    exact = torch.sin(2 * math.pi * (x - 0.25 * LX) / LX).view(-1, 1, 1)
    return float((s.c - exact)[1:-1].abs().mean())


def test_the_limited_scheme_is_second_order_where_smooth_and_upwind_first():
    """Mean error on a sine wave: the limiter gives up an order only at the two extrema."""
    assert _sine_error("limited", 32) / _sine_error("limited", 64) > 3.0
    assert _sine_error("upwind", 32) / _sine_error("upwind", 64) == pytest.approx(2.0, rel=0.1)
    assert _sine_error("limited", 64) < 0.1 * _sine_error("upwind", 64)


# ---- the fused kernel

CUDA = pytest.mark.skipif(not (torch.cuda.is_available() and tridiag._HAVE_TRITON),
                          reason="needs CUDA and Triton")


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 2e-4)])
@pytest.mark.parametrize("n", [(7, 5, 9), (16, 8, 70), (4, 9, 3)])        # partial tiles, seams
@pytest.mark.parametrize("scheme", ["central", "upwind", "limited"])
@pytest.mark.parametrize("les,solids", [(False, False), (True, False), (False, True), (True, True)])
def test_fused_rhs_matches_the_operators(dtype, tol, n, scheme, les, solids):
    nx, ny, nz = n
    g = torch.Generator().manual_seed(11)
    r = lambda *shape: torch.rand(*shape, generator=g).to(dtype=dtype, device="cuda")
    _, z_c, dz_f, dz_c = (t.to("cuda") for t in generate_grid(1.4, nz, 2.0, stretching_type="symmetric"))
    solid = (r(nx, ny, nz) > 0.7) if solids else None
    s = Scalar({"Sc": 0.7, "Sc_t": 0.8, "scheme": scheme,
                "bottom": {"type": "dirichlet", "value": 1.0}, "top": {"type": "neumann", "value": -0.5}},
               nx, ny, nz, 0.3, 0.2, z_c, dz_c, dz_f, 0.01, "cuda", dtype=dtype, solid=solid)
    s.c[1:-1, 1:-1, 1:-1] = r(nx, ny, nz) * (1.0 if solid is None else (~solid).to(dtype))
    s.apply_bc()
    u, v, w = _fx(r(nx + 1, ny + 2, nz + 2)) - 0.5, _fy(r(nx + 2, ny + 1, nz + 2)) - 0.5, r(nx + 2, ny + 2, nz + 1) - 0.5
    nut = 0.05 * r(nx + 2, ny + 2, nz + 2).float() if les else None      # float32, as the model's
    ref = s._rhs_eager(u, v, w, nut)
    out = s._rhs_fused(u, v, w, nut)
    assert out is not None, "the kernel did not run"
    assert (out - ref).abs().max() <= tol * ref.abs().max()
    if solid is not None:
        assert float(out[solid].abs().max()) == 0.0


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 2e-4)])
@pytest.mark.parametrize("cut", [0, 1])
@pytest.mark.parametrize("les,solids", [(False, False), (True, True)])
def test_fused_limited_rhs_on_a_slab_takes_the_neighbours_cells(dtype, tol, cut, les, solids):
    """A slab out of the middle of a field, with the cells two beyond it handed over as
    the neighbours would: the kernel gives the right-hand side of the whole field there."""
    from torchannel import stencils
    nx, ny, nz = 12, 11, 9
    g = torch.Generator().manual_seed(12)
    r = lambda *shape: torch.rand(*shape, generator=g).to(dtype=dtype, device="cuda")
    _, z_c, dz_f, dz_c = (t.to("cuda") for t in generate_grid(1.4, nz, 2.0, stretching_type="symmetric"))
    solid = (r(nx, ny, nz) > 0.7) if solids else None
    s = Scalar({"Sc": 0.7, "Sc_t": 0.8, "scheme": "limited"},
               nx, ny, nz, 0.3, 0.2, z_c, dz_c, dz_f, 0.01, "cuda", dtype=dtype, solid=solid)
    s.c[1:-1, 1:-1, 1:-1] = r(nx, ny, nz) * (1.0 if solid is None else (~solid).to(dtype))
    s.apply_bc()
    u, v, w = _fx(r(nx + 1, ny + 2, nz + 2)) - 0.5, _fy(r(nx + 2, ny + 1, nz + 2)) - 0.5, r(nx + 2, ny + 2, nz + 1) - 0.5
    nut = 0.05 * r(nx + 2, ny + 2, nz + 2).float() if les else None
    ref = s._rhs_eager(u, v, w, nut)

    first, n = 3, 5                                 # the slab: planes first .. first + n + 1 of c
    part = lambda f: f.narrow(cut, first, n + 2).contiguous()
    beyond = lambda f: torch.cat([f.narrow(cut, first - 1, 1), f.narrow(cut, first + n + 2, 1)], cut).contiguous()
    size = [nx, ny, nz]
    size[cut] = n
    out = torch.empty(size, dtype=dtype, device="cuda")
    fluid = s._fluid_ghosted
    assert stencils.scalar_rhs_(
        part(s.c), part(u), part(v), part(w), out, *size, s.dx, s.dy, s._idz_c.view(-1),
        s._idz_f.view(-1), s._rz.view(-1), s.alpha, 1.0 / s._isct, "limited",
        nut=None if nut is None else part(nut), fluid=None if fluid is None else part(fluid),
        cut=cut, far=beyond(s.c), fluid_far=None if fluid is None else beyond(fluid)), "the kernel did not run"
    expected = ref.narrow(cut, first, n)
    assert (out - expected).abs().max() <= tol * ref.abs().max()


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 1e-5)])
@pytest.mark.parametrize("solids", [False, True])
def test_fused_steps_are_the_steps(dtype, tol, solids, monkeypatch):
    """Heun's step written by two kernels, with sources and surfaces, and the buoyancy
    in one: the same field and the same force as the operations one by one."""
    from torchannel import stencils
    nx, ny, nz = 9, 10, 70
    g = torch.Generator().manual_seed(13)
    r = lambda *shape: torch.rand(*shape, generator=g).to(dtype=dtype, device="cuda")
    _, z_c, dz_f, dz_c = (t.to("cuda") for t in generate_grid(1.4, nz, 2.0, stretching_type="symmetric"))
    solid = (r(nx, ny, nz) > 0.7) if solids else None
    cfg = {"Sc": 0.7, "scheme": "limited", "buoyancy": 0.8, "reference": 0.3, "hold_mean": True,
           "bottom": {"type": "dirichlet", "value": 1.0},
           "sources": [{"type": "rate", "box": [0.0, 1.5, 0.0, 1.0, 0.0, 1.0], "rate": 2.0}],
           "surfaces": [{"faces": "ground", "type": "exchange", "coefficient": 0.5, "value": 2.0}]
           + ([{"faces": "buildings", "type": "flux", "flux": 0.3}] if solids else [])}
    u, v, w = _fx(r(nx + 1, ny + 2, nz + 2)) - 0.5, _fy(r(nx + 2, ny + 1, nz + 2)) - 0.5, r(nx + 2, ny + 2, nz + 1) - 0.5
    start = r(nx, ny, nz) * (1.0 if solid is None else (~solid).to(dtype))
    results = []
    for fused in (True, False):
        if not fused:
            monkeypatch.setattr(stencils, "available", lambda *t: False)
        s = Scalar(dict(cfg), nx, ny, nz, 0.3, 0.2, z_c, dz_c, dz_f, 0.01, "cuda", dtype=dtype, solid=solid)
        s.c[1:-1, 1:-1, 1:-1] = start
        s.apply_bc()
        force = torch.zeros_like(w)
        for _ in range(3):
            s.step(u, v, w, 2e-3)
            s.add_buoyancy(force)
        assert (s._stage is not None) == fused, "the fused step did not run" if fused else "it ran"
        assert s._force_is_half == fused
        results.append((s.c.clone(), force))
    for a, b in zip(*results):
        assert (a - b).abs().max() <= tol * b.abs().max()


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("scheme", ["central", "limited"])
def test_the_solver_gives_the_same_scalar_on_the_gpu(tmp_path, scheme):
    """A cube, LES, buoyancy and a source: the kernel in the time loop against the CPU."""
    fields = {}
    for device in ("cpu", "cuda"):
        flow = ChannelFlow(_city(tmp_path / device, sections={
            'compute': {'device': device}, 'les': {'enabled': True, 'model': 'wale'}},
            scheme=scheme, enabled=True, buoyancy=0.5, initial=1.0,
            sources=[{'type': 'rate', 'box': [0.0, 1.0, 0.0, 1.0, 0.0, 0.2], 'rate': 2.0}]))
        for _ in range(12):
            flow.step_imex(flow.dt)
        fields[device] = (flow.scalar.c.cpu(), flow.w.cpu())
    for on_cpu, on_gpu in zip(*fields.values()):
        assert (on_cpu - on_gpu).abs().max() < 1e-9      # nu_t is float32: 1e-11 measured


# ---- sources

def _at_rest(s, steps, dt):
    u, v, w = (torch.zeros_like(f) for f in _velocity())
    for _ in range(steps):
        s.step(u, v, w, dt)


def test_rate_source_adds_at_its_rate():
    """Over a box of 4 x 3 cells and the lower half: the total grows by rate * volume * time."""
    s, _ = _scalar(stretching="uniform", sources=[
        {"type": "rate", "box": [1.0, 3.0, 0.5, 1.5, 0.0, 0.5], "rate": 3.0}])
    _at_rest(s, 10, 1e-3)
    assert s.total() == pytest.approx(3.0 * (2.0 * 1.0 * 0.5) * 10 * 1e-3, rel=1e-12)
    assert float(s.c[1:-1, 1:-1, 1:-1][:2].abs().max()) < 1e-3 * float(s.c.max())    # x < 1: only diffusion


def test_relaxation_follows_the_exponential():
    s, _ = _scalar(nu=1e-12, sources=[
        {"type": "relax", "box": [0.0, 4.0, 0.0, 2.0, 0.0, 1.0], "value": 2.0, "tau": 0.5},
        {"type": "relax", "box": [1.0, 2.0, 0.0, 2.0, 0.0, 1.0], "value": -1.0}])       # held
    _at_rest(s, 100, 1e-2)
    inner = s.c[1:-1, 1:-1, 1:-1]
    assert torch.allclose(inner[4:], torch.tensor(2.0 * (1.0 - math.exp(-1.0 / 0.5))), rtol=1e-12)
    assert torch.equal(inner[2:4], torch.full_like(inner[2:4], -1.0))


def test_wall_patch_over_the_whole_wall_is_the_wall_value():
    torch.manual_seed(4)
    field = torch.rand(NX, NY, NZ)
    patch, _ = _scalar(sources=[{"type": "wall", "box": [0.0, LX, 0.0, LY], "value": 1.5}])
    wall, _ = _scalar(bottom={"type": "dirichlet", "value": 1.5})
    for s in (patch, wall):
        s.c[1:-1, 1:-1, 1:-1] = field
        s.apply_bc()
        for _ in range(5):
            s.step(*_velocity(), 1e-3)
    assert torch.equal(patch.c[1:-1, 1:-1], wall.c[1:-1, 1:-1])      # the ghosts of the periodic sides aside


def test_wall_patch_feeds_only_its_own_cells():
    s, _ = _scalar(sources=[{"type": "wall", "box": [1.0, 2.0, 0.0, 1.0], "value": 1.0}])
    _at_rest(s, 1, 1e-3)
    fed = (s.c[1:-1, 1:-1, 1] > 0).nonzero()
    assert fed[:, 0].unique().tolist() == [2, 3] and fed[:, 1].unique().tolist() == [0, 1, 2]


def test_a_source_box_without_cells_is_refused():
    with pytest.raises(ValueError, match="no cell centre"):
        _scalar(sources=[{"type": "rate", "box": [0.0, 0.1, 0.0, 2.0, 0.0, 1.0], "rate": 1.0}])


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


# ---- buoyancy

def _box(folder, **scalar):
    """Fluid at rest in a box with a free-slip lid, uniform grid."""
    return _config(folder, grid={'nx': 32, 'ny': 4, 'nz': 32},
                   domain={'Lx': 1.0, 'Ly': 0.125, 'Lz': 1.0, 'stretching_type': 'uniform'},
                   flow={'Re': 1e4, 'U_bulk': 0.0}, initialization={'type': 'uniform'},
                   boundary_conditions={'top_wall': {'type': 'neumann'}},
                   time={'dt': 0.01}, scalar=scalar)


def _stratify(flow, perturbation=0.0):
    """c = z, plus a standing internal-wave mode."""
    x = (torch.arange(flow.nx + 2) - 0.5) * flow.dx
    z = flow.z_c
    mode = torch.cos(2 * math.pi * x).view(-1, 1, 1) * torch.sin(math.pi * z).view(1, 1, -1)
    flow.scalar.c[:] = z.view(1, 1, -1) + perturbation * mode
    flow.scalar.apply_bc()
    return mode[1:-1, :, 1:-1]


def test_a_stratified_fluid_at_rest_stays_at_rest(tmp_path):
    """Hydrostatic balance: the pressure takes the whole buoyancy of c(z), to round-off."""
    flow = ChannelFlow(_box(tmp_path, buoyancy=50.0, reference=0.3,
                            bottom={'type': 'dirichlet', 'value': 0.0},
                            top={'type': 'dirichlet', 'value': 1.0}))
    _stratify(flow)
    for _ in range(20):
        flow.step_imex(0.01)
    assert max(float(f.abs().max()) for f in (flow.u, flow.v, flow.w)) < 1e-11
    assert (flow.scalar.c - flow.z_c.view(1, 1, -1))[1:-1, 1:-1, 1:-1].abs().max() < 1e-11


def test_internal_wave_has_the_right_period(tmp_path):
    """A standing wave in a linear stratification, N = 1: omega = N kx / |k|, here with
    kx = 2 pi and kz = pi. It couples the two ways, the scalar carried by w and w
    driven by the scalar."""
    flow = ChannelFlow(_box(tmp_path, buoyancy=1.0, Sc=1.0,
                            bottom={'type': 'neumann', 'value': 1.0},
                            top={'type': 'neumann', 'value': 1.0}))
    mode = _stratify(flow, perturbation=1e-3)
    base = flow.z_c.view(1, 1, -1)[:, :, 1:-1]
    dt, crossings, last = 0.01, [], None
    for n in range(1, 701):
        flow.step_imex(dt)
        a = float(((flow.scalar.c[1:-1, 1:-1, 1:-1] - base) * mode).sum())
        if last is not None and a * last < 0:
            crossings.append((n - 1 + last / (last - a)) * dt)      # linear in between
        last = a
    period = 2 * (crossings[1] - crossings[0])
    assert period == pytest.approx(2 * math.pi * math.sqrt(5) / 2, rel=0.02)


# ---- obstacles

CUBE = {'enabled': True, 'type': 'boxes', 'boxes': [[0.25, 0.75, 0.25, 0.75, 0.0, 0.5]]}


def _city(folder, sections=None, **scalar):
    """One cube on the floor of a unit box with a free-slip lid."""
    cfg = dict(grid={'nx': 16, 'ny': 16, 'nz': 16},
               domain={'Lx': 1.0, 'Ly': 1.0, 'Lz': 1.0, 'stretching_type': 'uniform'},
               flow={'Re': 100.0, 'U_bulk': 0.5}, initialization={'type': 'parabolic'},
               boundary_conditions={'top_wall': {'type': 'neumann'}},
               time={'dt': 2e-3}, obstacles=dict(CUBE), scalar=scalar)
    for name, values in (sections or {}).items():
        cfg.setdefault(name, {}).update(values)
    return _config(folder, **cfg)


def test_obstacles_keep_the_scalar_out_and_conserve_it(tmp_path):
    flow = ChannelFlow(_city(tmp_path))
    s, solid = flow.scalar, flow.obstacles.solid
    torch.manual_seed(1)
    s.c[1:-1, 1:-1, 1:-1] = torch.rand(16, 16, 16).masked_fill(solid, 0.0)
    s.apply_bc()
    before = s.total()
    for _ in range(30):
        flow.step_imex(2e-3)
    inner = s.c[1:-1, 1:-1, 1:-1]
    assert float(inner[solid].abs().max()) == 0.0
    assert s.total() == pytest.approx(before, rel=1e-13)
    assert float(inner[~solid].std()) < 0.28                # and it did mix (0.289 at the start)


def test_sources_leave_the_solids_empty(tmp_path):
    everywhere = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    flow = ChannelFlow(_city(tmp_path, sources=[
        {'type': 'rate', 'box': everywhere, 'rate': 1.0},
        {'type': 'relax', 'box': everywhere, 'value': 3.0, 'tau': 0.1}]))
    for _ in range(5):
        flow.step_imex(2e-3)
    inner, solid = flow.scalar.c[1:-1, 1:-1, 1:-1], flow.obstacles.solid
    assert float(inner[solid].abs().max()) == 0.0 and float(inner[~solid].min()) > 0.0


def test_a_uniform_scalar_around_obstacles_moves_only_by_the_leak(tmp_path):
    """The velocity left on solid nodes by the projection is the only thing that can
    change a constant: the fluxes through solid faces are cut, not that velocity."""
    flow = ChannelFlow(_city(tmp_path, initial=1.0))
    for _ in range(30):
        flow.step_imex(2e-3)
    fluid = ~flow.obstacles.solid
    assert (flow.scalar.c[1:-1, 1:-1, 1:-1][fluid] - 1.0).abs().max() < 1e-3


def test_stratification_around_an_obstacle_comes_to_rest(tmp_path):
    """With a building the first projection, from p = 0, cannot balance c(z) on the
    fluid nodes alone and leaves a kick of 5e-4; the accumulated pressure then takes
    it over. No diffusion: an insulating roof in a conducting stratified fluid drives
    a real flow, which is not what is tested here."""
    flow = ChannelFlow(_city(tmp_path, buoyancy=1.0, reference=0.5, Sc=1e12,
                             bottom={'type': 'dirichlet', 'value': 0.0},
                             top={'type': 'dirichlet', 'value': 1.0}))
    flow.U_bulk = 0.0
    for f in (flow.u, flow.v, flow.w):
        f.zero_()
    fluid = ~flow.obstacles.solid
    flow.scalar.c[1:-1, 1:-1, 1:-1] = flow.z_c[1:-1].view(1, 1, -1) * fluid
    flow.scalar.apply_bc()
    for _ in range(100):
        flow.step_imex(2e-3)
    assert max(float(f.abs().max()) for f in (flow.u, flow.v, flow.w)) < 5e-6


@pytest.mark.parametrize("scheme", ["limited", "upwind"])
def test_bounded_schemes_in_the_solver_keep_the_range(tmp_path, scheme):
    """A random field between 0 and 1 in a three-dimensional flow, without and with a cube."""
    for name, config in (("channel", _config), ("city", _city)):
        flow = ChannelFlow(config(tmp_path / name, scalar={'scheme': scheme, 'enabled': True}))
        torch.manual_seed(5)
        inner = flow.scalar.c[1:-1, 1:-1, 1:-1]
        inner.copy_(torch.rand_like(inner))
        if flow.obstacles is not None:
            inner.masked_fill_(flow.obstacles.solid, 0.0)
        flow.scalar.apply_bc()
        before = flow.scalar.total()
        for _ in range(20):
            flow.step_imex(flow.dt)
        slack = 1e-12 if flow.obstacles is None else 1e-3       # the leak, with obstacles
        assert float(inner.min()) >= -slack and float(inner.max()) <= 1.0 + slack
        assert flow.scalar.total() == pytest.approx(before, rel=1e-13)


# ---- LES

def test_eddy_viscosity_adds_its_diffusivity():
    """A uniform nu_t is the same thing as a larger molecular diffusivity."""
    torch.manual_seed(2)
    field = torch.rand(NX, NY, NZ)
    walls = dict(bottom={"type": "dirichlet", "value": 1.0}, top={"type": "dirichlet", "value": 0.0})
    with_nut, _ = _scalar(nu=1e-2, Sc=2.0, Sc_t=0.5, **walls)
    plain, _ = _scalar(nu=1e-2, Sc=1.0 / (0.5 + 3.0 / 0.5), **walls)        # alpha = 0.005 + 0.03 / 0.5
    for s in (with_nut, plain):
        s.c[1:-1, 1:-1, 1:-1] = field
        s.apply_bc()
    u, v, w = _velocity()
    nut = torch.full((NX + 2, NY + 2, NZ + 2), 0.03)
    assert torch.allclose(with_nut.rhs(u, v, w, nut), plain.rhs(u, v, w), rtol=1e-12, atol=1e-12)
    assert with_nut.diffusive_dt(nut) == pytest.approx(plain.diffusive_dt(), rel=1e-12)


def test_les_computes_nu_t_once_per_step_and_the_flow_is_unchanged(tmp_path, monkeypatch):
    les = {'enabled': True, 'model': 'wale'}
    a = ChannelFlow(_config(tmp_path / 'a', les=les, scalar={'enabled': False}))
    b = ChannelFlow(_config(tmp_path / 'b', les=les, scalar={'bottom': {'type': 'dirichlet', 'value': 1.0}}))
    calls, update = [], b.sgs.update
    monkeypatch.setattr(b.sgs, 'update', lambda *f: (calls.append(1), update(*f))[1])
    for _ in range(5):
        a.step_imex(5e-3), b.step_imex(5e-3)
    assert len(calls) == 5
    assert torch.equal(a.u, b.u) and torch.equal(a.w, b.w)
    assert float(b.sgs.nu_t.max()) > 0.0 and float(b.scalar.c[1:-1, 1:-1, 1:-1].max()) > 0.0


# ---- statistics

STATS = {'n_stats': 1, 't_stats': 0.0}


def test_statistics_of_a_uniform_scalar(tmp_path):
    """c = 1: the mean is 1, the flux along x is the velocity and none crosses a plane."""
    flow = ChannelFlow(_config(tmp_path, scalar={'initial': 1.0}, statistics=STATS))
    flow.run_simulation()
    with np.load(tmp_path / 'scalar_stats.npz') as d:
        assert int(d['n_samples']) == 6 and d['C'].shape == (16,)
        assert np.allclose(d['C'], 1.0, atol=1e-11) and np.allclose(d['CC'], 1.0, atol=1e-11)
        assert float((d['uc'] * flow.dz_f.numpy()).sum() / flow.Lz) == pytest.approx(flow.U_bulk, rel=1e-10)
        assert np.abs(d['wc']).max() < 1e-12


def test_statistics_with_obstacles_restart(tmp_path):
    wall = {'bottom': {'type': 'dirichlet', 'value': 1.0}}
    first = ChannelFlow(_city(tmp_path / 'a', {'statistics': STATS}, **wall))
    first.run_simulation()
    with np.load(tmp_path / 'a' / 'scalar_stats.npz') as d:
        assert d['C'].shape == (16, 16, 16) and d['wc'].shape == (16, 16, 17)     # nothing averaged in space
        assert d['C'][first.obstacles.solid.numpy()].max() == 0.0 and d['C'].max() > 0.0
    again = ChannelFlow(_city(tmp_path / 'b', {
        'statistics': {**STATS, 'restart_state_file': str(tmp_path / 'a' / 'turbulence_stats_state.npz')},
        'initialization': {'field_file': str(tmp_path / 'a' / 'fields.npz')}}, **wall))
    assert again.scalar.n_samples == 6
    assert torch.allclose(again.scalar.sums['C'], first.scalar.sums['C'], rtol=1e-14, atol=0)


@pytest.mark.parametrize('sections', [
    {'time': {'scheme': 'RK3'}},
    {'domain': {'Ly': 4.0, 'Lz': 1.0, 'stretching_type': 'double', 'z_transition': 0.25},
     'grid': {'nz': 22, 'nz_canopy': 10, 'nz_outer': 12},
     'boundary_conditions': {'top_wall': {'type': 'neumann'}},
     'canopy': {'enabled': True, 'h': 0.25, 'n_fil_x': 4, 'n_fil_y': 4, 'seed': 1}},
])
def test_what_the_scalar_cannot_do_yet_is_refused(tmp_path, sections):
    with pytest.raises(ValueError, match='scalar'):
        ChannelFlow(_config(tmp_path, **sections))


# ---- several scalars

def _two(folder, first, second, sections=None):
    """The cube of `_city` with two scalars, `first` and `second`."""
    path = _city(folder, sections, enabled=False)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg['scalars'] = [dict(first, name='first'), dict(second, name='second')]
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f)
    return path


WARM = {'scheme': 'upwind', 'buoyancy': 0.5, 'initial': 0.2, 'sources': [
    {'type': 'rate', 'box': [0.0, 1.0, 0.0, 1.0, 0.0, 0.2], 'rate': 2.0}]}


def test_two_equal_scalars_stay_equal(tmp_path):
    flow = ChannelFlow(_two(tmp_path, WARM, WARM, {'les': {'enabled': True, 'model': 'wale'}}))
    for _ in range(10):
        flow.step_imex(2e-3)
    first, second = flow.scalars
    assert flow.scalar is first and float(first.c.std()) > 0.0
    assert torch.equal(first.c, second.c)


def test_a_passive_scalar_does_not_change_the_flow(tmp_path):
    """A buoyant scalar alone, and with a passive one beside it: the same flow, bit for bit."""
    alone = ChannelFlow(_city(tmp_path / 'one', **WARM))
    both = ChannelFlow(_two(tmp_path / 'two', WARM, {'scheme': 'limited', 'initial': 1.0, 'Sc': 0.5}))
    for flow in (alone, both):
        for _ in range(10):
            flow.step_imex(2e-3)
    for name in 'uvwp':
        assert torch.equal(getattr(alone, name), getattr(both, name)), name
    assert torch.equal(alone.scalar.c, both.scalars[0].c)
    assert float(both.scalars[1].c.max()) <= 1.0 + 1e-3     # the limited one keeps its range


def test_the_buoyancy_of_two_scalars_adds_up(tmp_path):
    half = dict(WARM, buoyancy=0.25)
    one, two = ChannelFlow(_city(tmp_path / 'one', **WARM)), ChannelFlow(_two(tmp_path / 'two', half, half))
    for flow in (one, two):
        for _ in range(10):
            flow.step_imex(2e-3)
    assert (one.w - two.w).abs().max() < 1e-13


def test_each_scalar_has_its_field_and_its_statistics(tmp_path):
    """`c` and scalar_stats.npz for the first, the name on the others; a restart takes
    both, and a file with one scalar starts the other from its initial value."""
    extra = {'time': {'n_steps': 6}, 'statistics': {'n_stats': 2, 't_stats': 0.0}}
    first = ChannelFlow(_two(tmp_path / 'a', WARM, dict(WARM, initial=1.0, buoyancy=0.0), extra))
    first.run_simulation()
    with np.load(tmp_path / 'a' / 'fields.npz') as saved:
        assert torch.equal(torch.tensor(saved['c']), first.scalars[0].c)
        assert torch.equal(torch.tensor(saved['c_second']), first.scalars[1].c)
    for name in ('scalar_stats.npz', 'scalar_stats_second.npz'):
        assert int(np.load(tmp_path / 'a' / name)['n_samples']) == 3
    again = ChannelFlow(_two(tmp_path / 'b', WARM, WARM, {
        'initialization': {'field_file': str(tmp_path / 'a' / 'fields.npz')}}))
    assert all(torch.equal(s.c, t.c) for s, t in zip(again.scalars, first.scalars))
    one = ChannelFlow(_city(tmp_path / 'c', **WARM))
    one.run_simulation()
    later = ChannelFlow(_two(tmp_path / 'd', WARM, dict(WARM, initial=0.7), {
        'initialization': {'field_file': str(tmp_path / 'c' / 'fields.npz')}}))
    assert torch.equal(later.scalars[0].c, one.scalar.c)
    assert float(later.scalars[1].c[1:-1, 1:-1, 1:-1].max()) == 0.7


def test_scalars_need_names_of_their_own(tmp_path):
    path = _two(tmp_path, WARM, WARM)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for change, message in ((lambda c: c['scalars'][1].update(name='first'), "must differ"),
                            (lambda c: c['scalars'][1].pop('name'), "needs a name"),
                            (lambda c: c['scalar'].update(enabled=True), "not both")):
        broken = yaml.safe_load(yaml.safe_dump(cfg))
        change(broken)
        with open(path, 'w') as f:
            yaml.safe_dump(broken, f)
        with pytest.raises(ValueError, match=message):
            ChannelFlow(path)
