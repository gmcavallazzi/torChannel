"""Assertion-based regression tests, runnable by pytest and in CI.

The ~60 other scripts in this directory are standalone diagnostics that print
their results for a human to read. This file is the machine-checkable subset:
every check has an explicit tolerance and fails loudly.

Run:
    pytest tests/test_regression.py -v          # everything
    pytest tests/test_regression.py -m "not gpu"  # CI subset (no CUDA needed)
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.set_default_dtype(torch.float64)

# Velocities as the solver holds them: u with a ghost plane at nx+1 and v at ny+1,
# periodic images of planes 1. The arrays are drawn in their old shape, so that
# the numbers of these tests are what they always were.
_fx = lambda u: torch.cat([u, u[1:2]], dim=0)
_fy = lambda v: torch.cat([v, v[:, 1:2]], dim=1)

from torchannel.projection_fft import initialize_fft_solver, solve_poisson_fft
from torchannel.tridiag import pcr_solve
from torchannel.turbstats import TurbulenceStats
from torchannel.utils import compute_divergence, generate_grid


# --------------------------------------------------------------------------
# Grid generation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("stretching", ["symmetric", "bottom"])
@pytest.mark.parametrize("nz,Lz,gamma", [(32, 2.0, 2.6), (64, 1.0, 1.6)])
def test_grid_is_consistent(stretching, nz, Lz, gamma):
    z_f, z_c, dz_f, dz_c = generate_grid(gamma, nz, Lz, stretching_type=stretching)

    assert z_f.shape == (nz + 1,)
    assert z_c.shape == (nz + 2,), "z_c must carry one ghost cell at each end"
    assert dz_f.shape == (nz,)
    assert dz_c.shape == (nz + 1,)

    assert torch.all(dz_f > 0), "faces must be monotonically increasing"
    # dz_f sums to Lz exactly -- plot_statistics relies on this to recover Lz
    # on non-symmetric grids, where z_c[0] + z_c[-1] != Lz.
    assert torch.allclose(dz_f.sum(), torch.tensor(float(Lz)))
    assert abs(float(z_f[0])) < 1e-14
    assert abs(float(z_f[-1]) - Lz) < 1e-12

    # Interior centres bisect their faces; ghosts mirror across each boundary.
    assert torch.allclose(z_c[1:-1], 0.5 * (z_f[:-1] + z_f[1:]))
    assert abs(float(z_c[0] + z_c[1])) < 1e-12, "bottom ghost is not mirrored"


def test_symmetric_grid_is_symmetric():
    _, _, dz_f, _ = generate_grid(2.6, 64, 2.0, stretching_type="symmetric")
    assert torch.allclose(dz_f, dz_f.flip(0), atol=1e-14)


def test_bottom_grid_clusters_at_the_bottom_only():
    _, _, dz_f, _ = generate_grid(1.6, 64, 1.0, stretching_type="bottom")
    assert dz_f[0] < dz_f[-1], "expected fine spacing at the wall"
    # Monotone coarsening away from the single wall.
    assert torch.all(dz_f[1:] - dz_f[:-1] > -1e-15)


# --------------------------------------------------------------------------
# Tridiagonal solver
# --------------------------------------------------------------------------

def test_pcr_matches_dense_solve():
    torch.manual_seed(0)
    n = 64
    # Diagonally dominant, as the implicit-diffusion systems are.
    a = torch.rand(n) * 0.4 - 0.2
    c = torch.rand(n) * 0.4 - 0.2
    b = 2.0 + torch.rand(n)
    a[0] = 0.0
    c[-1] = 0.0

    d = torch.rand(3, 5, n)
    x = pcr_solve(a, b, c, d)

    A = torch.diag(b) + torch.diag(c[:-1], 1) + torch.diag(a[1:], -1)
    expected = torch.linalg.solve(A, d.reshape(-1, n).T).T.reshape(d.shape)
    assert torch.allclose(x, expected, atol=1e-10), \
        f"max abs diff {float((x - expected).abs().max()):.3e}"


# --------------------------------------------------------------------------
# Poisson solver / projection
# --------------------------------------------------------------------------

def _random_solenoidal_setup(nx, ny, nz, Lz, top_bc):
    dx, dy = 2 * np.pi / nx, np.pi / ny
    _, _, dz_f, dz_c = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    fft = initialize_fft_solver(nx, ny, nz, dx, dy, dz_c, dz_f,
                                top_wall_bc_type=top_bc)
    return dx, dy, dz_f, fft


@pytest.mark.parametrize("method", ["thomas", "diagonal"])
@pytest.mark.parametrize("top_bc", ["dirichlet", "neumann"])
def test_projection_makes_velocity_divergence_free(top_bc, method):
    """The contract the solver actually depends on, for both pressure BCs.

    Tested end-to-end (solve_poisson_fft -> project_velocity ->
    compute_divergence) rather than by reconstructing the discrete Laplacian
    here, so it validates the solver's own stencil instead of a copy of it.
    In float64 the residual should land near machine precision.
    """
    from torchannel.projection import project_velocity

    nx = ny = 16
    nz, Lz = 24, 1.0
    dt = 1e-3
    dx, dy = 2 * np.pi / nx, np.pi / ny
    _, _, dz_f, dz_c = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    fft = initialize_fft_solver(nx, ny, nz, dx, dy, dz_c, dz_f,
                                top_wall_bc_type=top_bc, method=method)

    # An arbitrary, emphatically non-solenoidal field. Ghost cells are set by the
    # solver's own fused BC kernel rather than by hand: each component has a
    # different staggering (u is nx+1 in x, v is ny+1 in y, w is nz+1 in z), so
    # hand-rolled periodic ghosts get the seam wrong and leave a residual the
    # Poisson solver cannot represent.
    from torchannel.solver import apply_bc_all

    torch.manual_seed(1)
    u = _fx(torch.randn(nx + 1, ny + 2, nz + 2))
    v = _fy(torch.randn(nx + 2, ny + 1, nz + 2))
    w = torch.randn(nx + 2, ny + 2, nz + 1)
    apply_bc_all(u, v, w, top_bc)

    div0 = compute_divergence(u, v, w, nx, ny, nz, dx, dy, dz_f)
    assert float(div0.abs().max()) > 1.0, "test field should not start solenoidal"

    p = solve_poisson_fft(div0 / dt, fft)
    assert p.shape == (nx + 2, ny + 2, nz + 2)
    assert torch.isfinite(p).all(), "Poisson solve produced non-finite pressure"

    project_velocity(u, v, w, p, nx, ny, nz, dx, dy, dz_c, dz_f, dt)
    apply_bc_all(u, v, w, top_bc)   # refresh ghosts, as step_imex does
    div1 = compute_divergence(u, v, w, nx, ny, nz, dx, dy, dz_f)

    rel = float(div1.abs().max() / div0.abs().max())
    assert rel < 1e-12, f"divergence not removed: relative residual {rel:.3e}"


@pytest.mark.parametrize("nx,ny", [(16, 12), (15, 9)])
def test_poisson_methods_agree(nx, ny):
    """Stored factors, eigenvectors and the plain tridiagonal solve: one answer."""
    from torchannel.projection_fft import solve_tridiagonal

    nz = 24
    _, _, dz_f, dz_c = generate_grid(1.8, nz, 1.0, stretching_type="bottom")
    torch.manual_seed(3)
    div = torch.randn(nx, ny, nz)
    div -= (div * dz_f).mean() / dz_f.mean()          # solvable with Neumann walls

    def solve(**kw):
        data = initialize_fft_solver(nx, ny, nz, 2.0 / nx, 1.0 / ny, dz_c, dz_f, **kw)
        p = solve_poisson_fft(div.to(kw.get("dtype", torch.float64)), data)
        assert p.dtype == kw.get("dtype", torch.float64)
        p = p[1:-1, 1:-1, 1:-1].double()
        return data, p - p.mean()

    data, p = solve()
    rows = [data[k].reshape(-1, nz) for k in ("tri_a", "tri_b", "tri_c")]
    div_hat = torch.fft.rfft2(div, dim=(0, 1))
    ref = solve_tridiagonal(*rows, div_hat.reshape(-1, nz)).reshape(div_hat.shape)
    ref = torch.fft.irfft2(ref, s=(nx, ny), dim=(0, 1))
    ref -= ref.mean()
    scale = float(ref.abs().max())
    assert float((p - ref).abs().max()) < 1e-12 * scale
    assert float((solve(method="diagonal")[1] - ref).abs().max()) < 1e-11 * scale
    single = solve(method="diagonal", dtype=torch.float32)[1]
    assert float((single - ref).abs().max()) < 2e-6 * scale


def test_unknown_poisson_method_is_rejected():
    _, _, dz_f, dz_c = generate_grid(1.6, 8, 1.0)
    with pytest.raises(ValueError, match="Poisson method"):
        initialize_fft_solver(8, 8, 8, 0.1, 0.1, dz_c, dz_f, method="multigrid")


def test_poisson_pins_the_singular_mode():
    """The (0,0) mode is pinned, so a constant source must not produce NaN."""
    nx = ny = 8
    _, _, _, fft = _random_solenoidal_setup(nx, ny, 16, 1.0, "neumann")
    p = solve_poisson_fft(torch.ones(nx, ny, 16), fft)
    assert torch.isfinite(p).all(), "constant source produced non-finite pressure"


def test_solver_plots_never_touch_the_display(tmp_path, monkeypatch):
    """pyplot opens $DISPLAY, and a dead SSH-forwarded one hangs the run for ever."""
    from torchannel import utils

    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)     # import now fails
    z_f, z_c, _, _ = generate_grid(1.6, 8, 1.0)
    utils.plot_grid(z_f, z_c, str(tmp_path))
    utils.plot_profile(z_c, z_c, "U", "z", "profile", "p.png", str(tmp_path))
    u, v, w = torch.rand(10, 11, 10), torch.rand(11, 10, 10), torch.rand(11, 11, 9)
    utils.save_flow_slices(u, v, w, z_c, 1.0, 1.0, str(tmp_path), "t")
    assert (tmp_path / "grid.png").stat().st_size > 0
    assert (tmp_path / "p.png").stat().st_size > 0


def test_divergence_of_uniform_flow_is_zero():
    nx, ny, nz, Lz = 8, 8, 16, 1.0
    dx, dy = 1.0 / nx, 1.0 / ny
    _, _, dz_f, _ = generate_grid(1.6, nz, Lz, stretching_type="bottom")

    u = _fx(torch.ones(nx + 1, ny + 2, nz + 2))
    v = _fy(torch.zeros(nx + 2, ny + 1, nz + 2))
    w = torch.zeros(nx + 2, ny + 2, nz + 1)

    div = compute_divergence(u, v, w, nx, ny, nz, dx, dy, dz_f)
    assert float(div.abs().max()) < 1e-13


# --------------------------------------------------------------------------
# Advection: conservation and face coverage
# --------------------------------------------------------------------------

def _turbulent_like_field(nx, ny, nz, top_bc="dirichlet", seed=3):
    """Random ghosted field with the solver's own BCs applied."""
    from torchannel.solver import apply_bc_all

    torch.manual_seed(seed)
    u = _fx(torch.randn(nx + 1, ny + 2, nz + 2))
    v = _fy(torch.randn(nx + 2, ny + 1, nz + 2))
    w = torch.randn(nx + 2, ny + 2, nz + 1)
    apply_bc_all(u, v, w, top_bc)
    return u, v, w


def test_advection_conserves_momentum_globally():
    """The divergence form must telescope to the boundary fluxes and no further.

    With periodic x/y and w = 0 at both walls, every flux in adv_u and adv_v
    cancels against its neighbour, so the volume-weighted sum is exactly zero in
    exact arithmetic. This is not a decorative property: any face left out of
    the loop turns the operator into a net momentum source, and at nx = 192 a
    single skipped x-plane injected 0.57% of the applied streamwise force --
    enough to bias u_tau and the whole Reynolds-stress budget. Regression guard
    for that bug.
    """
    from torchannel.operators import advection_u, advection_v

    nx, ny, nz, Lz = 12, 10, 20, 1.0
    dx, dy = 2 * np.pi / nx, np.pi / ny
    _, _, dz_f, _ = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    u, v, w = _turbulent_like_field(nx, ny, nz)

    vol = (dx * dy * dz_f).view(1, 1, -1)
    scale = float(vol.sum()) * nx * ny        # domain volume, for a relative bound
    for name, adv in (("u", advection_u(u, v, w, nx, ny, nz, dx, dy, dz_f)),
                      ("v", advection_v(u, v, w, nx, ny, nz, dx, dy, dz_f))):
        total = float((adv[1:nx + 1, 1:ny + 1, 1:nz + 1] * vol).sum())
        assert abs(total) / scale < 1e-14, \
            f"adv_{name} is not conservative: net momentum source {total:.3e}"


@pytest.mark.parametrize("top_bc", ["dirichlet", "neumann"])
def test_every_physical_face_gets_a_right_hand_side(top_bc):
    """No velocity face may be left un-advanced.

    u is stored with shape nx+1 and apply_bc_all does ``u[0] = u[-1]``, so index
    nx is the master copy of a physical face and index 0 its ghost -- likewise
    v[:, ny] vs v[:, 0]. Slicing the RHS as [1:nx] instead of [1:nx+1] silently
    freezes one whole plane out of the advection and xy-diffusion. Only w's
    k = 0 and k = nz may be zero: those are the walls.
    """
    from torchannel.operators import compute_momentum_rhs_fused_imex

    nx, ny, nz, Lz = 12, 10, 20, 1.0
    dx, dy = 2 * np.pi / nx, np.pi / ny
    _, _, dz_f, dz_c = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    u, v, w = _turbulent_like_field(nx, ny, nz, top_bc)

    rhs_u, rhs_v, rhs_w = compute_momentum_rhs_fused_imex(
        u, v, w, nx, ny, nz, dx, dy, dz_c, dz_f, nu=1e-3)

    per_plane_u = rhs_u[:, 1:-1, 1:-1].abs().amax(dim=(1, 2))
    per_plane_v = rhs_v[1:-1, :, 1:-1].abs().amax(dim=(0, 2))
    per_plane_w = rhs_w[1:-1, 1:-1, :].abs().amax(dim=(0, 1))

    assert (per_plane_u[1:nx + 1] > 0).all(), \
        f"u-faces with no RHS: {torch.nonzero(per_plane_u[1:nx + 1] == 0).flatten() + 1}"
    assert (per_plane_v[1:ny + 1] > 0).all(), \
        f"v-faces with no RHS: {torch.nonzero(per_plane_v[1:ny + 1] == 0).flatten() + 1}"
    assert (per_plane_w[1:nz] > 0).all(), "interior w-faces with no RHS"
    assert per_plane_w[0] == 0 and per_plane_w[nz] == 0, "walls must not be advanced"


def test_fused_imex_kernel_matches_separate_operators():
    """The fused kernel is an optimisation, not a different discretisation."""
    from torchannel.operators import (advection_u, advection_v, advection_w,
                                      compute_momentum_rhs_fused_imex,
                                      diffusion_xy_u, diffusion_xy_v, diffusion_xy_w)

    nx, ny, nz, Lz, nu = 12, 10, 20, 1.0, 1e-3
    dx, dy = 2 * np.pi / nx, np.pi / ny
    _, _, dz_f, dz_c = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    u, v, w = _turbulent_like_field(nx, ny, nz)

    fused = compute_momentum_rhs_fused_imex(u, v, w, nx, ny, nz, dx, dy, dz_c, dz_f, nu)
    separate = (
        diffusion_xy_u(u, nx, ny, nz, dx, dy, nu) - advection_u(u, v, w, nx, ny, nz, dx, dy, dz_f),
        diffusion_xy_v(v, nx, ny, nz, dx, dy, nu) - advection_v(u, v, w, nx, ny, nz, dx, dy, dz_f),
        diffusion_xy_w(w, nx, ny, nz, dx, dy, nu) - advection_w(u, v, w, nx, ny, nz, dx, dy, dz_c),
    )
    for name, a, b in zip("uvw", fused, separate):
        err = float((a - b).abs().max())
        assert err < 1e-12, f"fused and separate {name}-RHS disagree by {err:.3e}"


def _tiny_solver(tmp_path, **solver_overrides):
    """A small IMEX channel, built through the real config path."""
    import yaml
    from torchannel.solver import ChannelFlow

    cfg = {
        'grid': {'nx': 8, 'ny': 8, 'nz': 16},
        'domain': {'Lx': 2 * np.pi, 'Ly': np.pi, 'Lz': 2.0,
                   'stretching_type': 'symmetric'},
        'flow': {'Re': 2792.8, 'Re_tau': 180.0, 'U_bulk': 1.0, 'gamma': 1.6},
        'boundary_conditions': {'top_wall': {'type': 'dirichlet'}},
        'initialization': {'type': 'vortices', 'seed': 5},
        'solver': dict({'type': 'fft'}, **solver_overrides),
        'time': {'dt': 2e-3, 'n_steps': 10, 't_max': 1e9, 'CFL_target': 0.2,
                 'dt_update_interval': 100000, 'dt_max': 0.02, 'dt_min': 1e-6,
                 'scheme': 'IMEX'},
        'compute': {'device': 'cpu'},
        'output': {'results_folder': str(tmp_path), 'n_out': 100000, 'n_save': 100000},
        'statistics': {'n_stats': 0},
    }
    path = tmp_path / 'c.yaml'
    path.write_text(yaml.safe_dump(cfg))
    sim = ChannelFlow(str(path))

    # The 'vortices' initial condition is 1-D laminar (v = w = 0, u = u(z)), so
    # its divergence is identically zero and STAYS zero: the projection never
    # engages and every pressure scheme looks the same. Superimpose a genuinely
    # 3-D perturbation and project it once, so the run actually exercises the
    # pressure path.
    from torchannel.solver import apply_bc_all
    from torchannel.projection import project_velocity as _proj

    g = torch.Generator().manual_seed(11)
    sim.u += 0.10 * torch.randn(sim.u.shape, generator=g, dtype=sim.u.dtype)
    sim.v += 0.10 * torch.randn(sim.v.shape, generator=g, dtype=sim.v.dtype)
    sim.w += 0.10 * torch.randn(sim.w.shape, generator=g, dtype=sim.w.dtype)
    apply_bc_all(sim.u, sim.v, sim.w, sim.top_wall_bc_type)
    div = compute_divergence(sim.u, sim.v, sim.w, sim.nx, sim.ny, sim.nz,
                             sim.dx, sim.dy, sim.dz_f)
    pp = sim._solve_pressure(div / 1.0)
    _proj(sim.u, sim.v, sim.w, pp, sim.nx, sim.ny, sim.nz,
          sim.dx, sim.dy, sim.dz_c, sim.dz_f, 1.0)
    apply_bc_all(sim.u, sim.v, sim.w, sim.top_wall_bc_type)
    sim.p = torch.zeros_like(sim.p)
    return sim


@pytest.mark.parametrize("incremental", [True, False])
def test_projection_leaves_the_field_divergence_free(tmp_path, incremental):
    """Whatever the pressure treatment, the projection contract is unchanged.

    The incremental scheme carries grad(p^n) into the momentum step; that must
    not degrade the divergence, which is the property everything else relies on.
    """
    sim = _tiny_solver(tmp_path, incremental_pressure=incremental)
    for _ in range(5):
        sim.step_imex(2e-3)
        sim.current_step += 1
    div = compute_divergence(sim.u, sim.v, sim.w, sim.nx, sim.ny, sim.nz,
                             sim.dx, sim.dy, sim.dz_f)
    assert float(div.abs().max()) < 1e-12, \
        f"projection broken with incremental_pressure={incremental}"


def test_incremental_and_non_incremental_pressure_agree(tmp_path):
    """The two pressure formulations give the same VELOCITY, by construction.

    This is not the textbook situation. Chorin's non-incremental projection is
    famously first order while the incremental form is second, but that analysis
    is continuous. Here the Poisson operator is built so that L = D.G EXACTLY,
    and then the algebra collapses:

        non-incremental:  L p  = div(u*)/dt
        incremental:      L p' = div(u* - dt.G p^n)/dt = div(u*)/dt - L p^n
                          =>  p' + p^n = p   =>  identical u^{n+1}

    So switching to the incremental form cannot change the statistics, and the
    dt-halving experiment that showed no change in the u' deficit was consistent
    with that all along. What it DOES change is the meaning of self.p: it becomes
    the accumulated physical pressure rather than a one-step projection
    potential, which is what CaNS carries and what any pressure-based diagnostic
    needs.

    The residual difference is the non-commutation of the implicit z-diffusion
    with the projection -- O(nu*dt) -- so the two must agree closely but not
    exactly. Both bounds matter: too large means the algebra above is broken,
    exactly zero means the switch is not wired up.
    """
    us = {}
    for incremental in (True, False):
        sim = _tiny_solver(tmp_path, incremental_pressure=incremental)
        sim.freeze_forcing = True
        for _ in range(8):
            sim.step_imex(2e-3)
            sim.current_step += 1
        us[incremental] = sim.u.clone()
        if incremental:
            assert float(sim.p.abs().max()) > 0, "incremental run accumulated no pressure"

    scale = float(us[True].abs().max())
    diff = float((us[True] - us[False]).abs().max()) / scale
    assert diff < 1e-4, \
        f"the two pressure formulations should agree to O(nu*dt); got {diff:.2e}"
    assert diff > 0.0, \
        "bit-identical: incremental_pressure is not actually switching anything"


def test_normal_stresses_are_not_filtered_by_interpolation():
    """u'u' and v'v' must be formed at their own nodes, not at the cell centre.

    Moving a staggered velocity to the cell centre costs a 2-point average, which
    is a low-pass filter with transfer function cos(k*d/2). It therefore removes
    variance in proportion to the grid spacing in that component's OWN staggered
    direction -- dx for u, dy for v, dz for w. On a wall-resolved channel dz is
    tiny and dx is not, so it damps u' while leaving w' untouched: exactly the
    signature of wall-parallel under-resolution, which is what it gets mistaken
    for.

    Driven here at the x-Nyquist mode, where the filter is a total annihilator:
    alternating +/-A on successive x-faces averages to zero at every cell centre.
    The correct variance is A^2; the cell-centred estimate is 0.
    """
    from torchannel.turbstats import TurbulenceStats

    nx = ny = 8
    nz, Lz, A = 12, 1.0, 0.5
    z_f, z_c, dz_f, dz_c = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    stats = TurbulenceStats(nx, ny, nz, 1.0, 1.0, Lz, z_c, z_f, dz_c, dz_f,
                            1.0, 1.0, 1e-3, Re_tau_target=180.0, device="cpu",
                            top_wall_bc_type="dirichlet")

    u = _fx(torch.zeros(nx + 1, ny + 2, nz + 2))
    v = _fy(torch.zeros(nx + 2, ny + 1, nz + 2))
    w = torch.zeros(nx + 2, ny + 2, nz + 1)
    sign = torch.tensor([(-1.0) ** i for i in range(nx + 2)]).view(-1, 1, 1)
    u += A * sign                       # x-Nyquist; periodic since nx is even
    stats.accumulate_statistics(u, v, w, u_tau_current=1.0)

    uu = stats.finalize_statistics()["uu_mean"]
    assert np.allclose(uu, A ** 2, rtol=1e-10), (
        f"u'u' at the x-Nyquist mode is {uu[nz // 2]:.6e}, expected {A ** 2:.6e}. "
        "Zero means the cell-centre average is still being applied.")


def test_reynolds_stress_includes_plane_mean_unsteadiness():
    """u'u' must be taken about the TIME mean, not the instantaneous plane mean.

    The accumulator forms fluctuations about U(z,t), so the variance of U(z,t)
    itself has to be added back:

        <(u - <U>)^2> = <(u - U(t))^2> + var_t(U(z))

    Omitting it biases u'u' low, and does so invisibly: continuity plus
    periodicity pin the plane mean of w to zero, so w'w' and <u'w'> are exactly
    unaffected and the error masquerades as numerical dissipation acting on the
    streamwise component alone.

    Constructed here with a KNOWN answer: a field whose plane mean oscillates by
    a prescribed amount on top of a fixed fluctuation pattern.
    """
    from torchannel.turbstats import TurbulenceStats

    nx = ny = 8
    nz, Lz, nu = 16, 1.0, 1e-3
    z_f, z_c, dz_f, dz_c = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    stats = TurbulenceStats(nx, ny, nz, 1.0, 1.0, Lz, z_c, z_f, dz_c, dz_f,
                            1.0, 1.0, nu, Re_tau_target=180.0, device="cpu",
                            top_wall_bc_type="dirichlet")

    # x-uniform, so the face->centre interpolation in x is the identity and the
    # expected value stays independent of the code's own stencils.
    torch.manual_seed(7)
    pattern = torch.randn(ny, nz)
    pattern -= pattern.mean(dim=0, keepdim=True)           # zero plane mean
    offsets = [0.3, -0.3, 0.3, -0.3]                       # var_t(U) = 0.09 exactly

    for off in offsets:
        u = _fx(torch.zeros(nx + 1, ny + 2, nz + 2))
        v = _fy(torch.zeros(nx + 2, ny + 1, nz + 2))
        w = torch.zeros(nx + 2, ny + 2, nz + 1)
        u[:, 1:ny + 1, 1:nz + 1] = pattern + off
        stats.accumulate_statistics(u, v, w, u_tau_current=1.0)

    out = stats.finalize_statistics()
    uu = out["uu_mean"]
    expected = pattern.var(dim=0, unbiased=False).numpy() + 0.09

    assert np.allclose(uu, expected, rtol=1e-10), (
        "u'u' is missing the plane-mean variance: "
        f"got {uu[nz // 2]:.6f}, expected {expected[nz // 2]:.6f}")
    # And the raw accumulator alone must NOT match -- otherwise the test proves
    # nothing about the correction actually being applied.
    raw = (stats.uu_sum / stats.n_samples).numpy()
    assert not np.allclose(raw, expected, rtol=1e-3)


# --------------------------------------------------------------------------
# Statistics: open- vs closed-channel u_tau
# --------------------------------------------------------------------------

def _stats(top_bc, nz=48, Lz=1.0, nu=3.4843e-4):
    z_f, z_c, dz_f, dz_c = generate_grid(1.6, nz, Lz, stretching_type="bottom")
    return TurbulenceStats(
        8, 8, nz, 1.0, 1.0, Lz, z_c, z_f, dz_c, dz_f, 0.1, 0.1, nu,
        Re_tau_target=180.0, device="cpu", top_wall_bc_type=top_bc,
    ), z_c


def test_open_channel_delta_is_full_height():
    stats, _ = _stats("neumann")
    assert stats.delta == pytest.approx(1.0), \
        "open channel: delta must be Lz, not Lz/2"
    closed, _ = _stats("dirichlet")
    assert closed.delta == pytest.approx(0.5)


@pytest.mark.parametrize("top_bc,expected_delta", [("neumann", 1.0), ("dirichlet", 0.5)])
def test_statistics_record_their_own_geometry(top_bc, expected_delta):
    """Lz, delta and the wall BC must travel WITH the statistics.

    Post-processing used to reconstruct these -- Lz from z_c[0] + z_c[-1] (only
    valid on a symmetric grid) and delta as a hard-coded Lz/2 -- which is how
    the open-channel u_tau bug survived. Recording them removes the inference.
    """
    stats, _ = _stats(top_bc)
    stats.n_samples = 1
    nz = stats.nz
    for name in ("U_sum", "uu_sum", "vv_sum", "ww_sum", "uw_sum",
                 "uuu_sum", "www_sum", "fx_profile_sum"):
        setattr(stats, name, torch.zeros(nz, dtype=torch.float64))
    stats.U_sum = torch.linspace(0.01, 1.0, nz, dtype=torch.float64)

    out = stats.finalize_statistics()
    for key in ("Lz", "delta", "top_wall_bc_type"):
        assert key in out, f"{key} is not recorded in the statistics"
    assert out["Lz"] == pytest.approx(1.0)
    assert out["delta"] == pytest.approx(expected_delta)
    assert out["top_wall_bc_type"] == top_bc


def test_open_channel_u_tau_ignores_the_free_surface():
    """Regression: u_tau must not average in the free-surface velocity.

    Averaging U_mean[-1] as if it were a second wall inflated u_tau by ~7x on
    the Re_tau=180 open-channel case (0.4479 instead of 0.0629).
    """
    nu = 3.4843e-4
    stats, z_c = _stats("neumann", nu=nu)
    zi = z_c[1:-1]

    # A profile with a genuine wall gradient at the bottom and a large,
    # free-surface velocity at the top -- the configuration that broke.
    u_tau_true = 0.0629
    U = (u_tau_true**2 / nu) * zi.clamp(max=0.02) + 1.0 * (zi / zi.max()) ** 0.14
    U = U - U[0] + (u_tau_true**2 / nu) * zi[0]

    stats.U_sum = U.clone()
    stats.n_samples = 1
    for name in ("uu_sum", "vv_sum", "ww_sum", "uw_sum", "uuu_sum",
                 "www_sum", "fx_profile_sum"):
        setattr(stats, name, torch.zeros_like(U))

    out = stats.finalize_statistics()
    u_tau = float(out["u_tau"])

    # The bottom-wall value, computed independently.
    expected = float(np.sqrt(nu * float(U[0]) / float(z_c[1])))
    assert u_tau == pytest.approx(expected, rel=1e-10)
    assert float(U[-1]) > 0.5, "test profile should have a large free-surface U"
    # And nowhere near the value the old two-wall average produced.
    bad = float(np.sqrt(nu * 0.5 * (float(U[0]) + float(U[-1])) / float(z_c[1])))
    assert u_tau < 0.5 * bad


# --------------------------------------------------------------------------
# Bundled reference data
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["mkm180", "mkm395", "mkm590", "lm550",
                                  "vreman180_s2", "vreman180_fd2"])
def test_reference_profiles_are_physical(name):
    """Guards the y-wall-normal -> z-wall-normal remap in fetch_reference_data.

    Near the wall u' ~ z, v' ~ z and w' ~ z^2, so the wall-normal component
    (torChannel's ww) must be the smallest of the three. If the remap were
    reversed, the spanwise component would be the vanishing one instead.
    """
    import plot_statistics

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "torchannel", "data", "reference", f"{name}.csv")
    if not os.path.exists(path):
        pytest.skip(f"{name}.csv not present; run scripts/fetch_reference_data.py")

    ref = plot_statistics.load_reference(name)
    for key in ("z_plus", "U_plus", "uu_plus", "vv_plus", "ww_plus", "uw_plus"):
        assert key in ref, f"missing column {key}"

    z = ref["z_plus"]
    # Collocation databases start exactly at the wall; a finite-volume one
    # (Vreman's FD2) starts at its first cell centre, z+ ~ 0.24. Both are fine;
    # what matters is that the profile begins inside the viscous sublayer.
    assert 0.0 <= z[0] < 1.0, f"profile does not start at the wall (z+ = {z[0]})"
    assert np.all(np.diff(z) > 0), "z+ must be increasing"

    near = (z > 0.5) & (z < 5.0)
    assert near.any()
    assert np.all(ref["ww_plus"][near] < ref["vv_plus"][near]), \
        "wall-normal stress is not the smallest near the wall: axes look swapped"
    assert np.all(ref["vv_plus"][near] < ref["uu_plus"][near])

    # U+ = z+ holds in the viscous sublayer.
    sub = (z > 0.3) & (z < 3.0)
    assert np.allclose(ref["U_plus"][sub], z[sub], rtol=0.03)


# --------------------------------------------------------------------------
# Packaging: the core install must actually work
# --------------------------------------------------------------------------

def test_solver_imports_without_optional_dependencies():
    """`pip install -e .` (torch, numpy, pyyaml) must be enough to run a case.

    Regression: utils.py imported matplotlib at module scope, and utils is on
    the core import path (solver -> utils). A minimal install therefore could
    not even import the solver, contradicting pyproject, where matplotlib lives
    in the optional [plot] extra. Caught by CI, which installs only [test].
    """
    import subprocess
    import textwrap

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = textwrap.dedent("""
        import builtins
        _real = builtins.__import__
        BLOCKED = ("matplotlib", "scipy", "skimage")

        def guard(name, *a, **k):
            if name.split(".")[0] in BLOCKED:
                raise ImportError("No module named %r (simulated core install)" % name)
            return _real(name, *a, **k)

        builtins.__import__ = guard
        from torchannel import solver, operators, utils, turbstats, canopy
        from torchannel import initflow, projection, projection_fft, tridiag
        from torchannel.solver import ChannelFlow
        print("OK")
    """)
    env = dict(os.environ, PYTORCH_JIT="0")
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, (
        "the solver cannot be imported with only the core dependencies:\n"
        + r.stderr[-1500:])


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_poisson_cpu_gpu_agree():
    nx = ny = 16
    nz = 24
    dx, dy = 2 * np.pi / nx, np.pi / ny
    _, _, dz_f, dz_c = generate_grid(1.6, nz, 1.0, stretching_type="bottom")

    torch.manual_seed(2)
    div = torch.randn(nx, ny, nz)
    div -= div.mean()

    p_cpu = solve_poisson_fft(div, initialize_fft_solver(
        nx, ny, nz, dx, dy, dz_c, dz_f, top_wall_bc_type="neumann"))
    p_gpu = solve_poisson_fft(div.cuda(), initialize_fft_solver(
        nx, ny, nz, dx, dy, dz_c.cuda(), dz_f.cuda(), top_wall_bc_type="neumann"))

    assert torch.allclose(p_cpu, p_gpu.cpu(), atol=1e-10)


# ---------------------------------------------------------------------------
# Implicit z-diffusion: both Crank-Nicolson halves at the same node
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("component", ["u", "v", "w"])
def test_crank_nicolson_halves_use_the_same_laplacian(component):
    """(q_new - q)/dt must equal nu/2 * (L q_new + L q), L built independently.

    The explicit half for w was once evaluated one face too low. Nothing blew up,
    and the error cancelled between the two walls of a folded closed channel.
    """
    from torchannel import operators
    from torchannel.utils import generate_grid

    nx, ny, nz, nu, dt = 4, 3, 16, 0.05, 0.02
    z_f, z_c, dz_f, dz_c = generate_grid(2.0, nz, 1.0, stretching_type="bottom")
    at_faces = component == "w"
    gen = torch.Generator().manual_seed(0)
    shape = (nx + 2, ny + 2, nz + 1 if at_faces else nz + 2)
    q = torch.rand(shape, generator=gen, dtype=torch.float64)

    if at_faces:                                   # wall values are kept (blowing/suction)
        node, inner = z_f, slice(1, nz)
    else:                                          # odd ghosts: no-slip at both walls
        q[:, :, 0], q[:, :, -1] = -q[:, :, 1], -q[:, :, -2]
        node, inner = z_c, slice(1, nz + 1)

    def lap(f):
        g = (f[..., 1:] - f[..., :-1]) / (node[1:] - node[:-1])
        width = dz_c[1:nz] if at_faces else dz_f
        return (g[..., 1:] - g[..., :-1]) / width

    solve = getattr(operators, f"solve_implicit_diffusion_{component}")
    new = solve(q.clone(), dt, nx, ny, nz, dz_c, dz_f, nu)
    if not at_faces:
        new[:, :, 0], new[:, :, -1] = -new[:, :, 1], -new[:, :, -2]

    x = slice(1, nx + 1) if component != "v" else slice(1, nx + 1)
    y = slice(1, ny + 1)
    lhs = ((new - q) / dt)[x, y, inner]
    rhs = 0.5 * nu * (lap(new) + lap(q))[x, y]
    assert torch.allclose(lhs, rhs, rtol=0, atol=1e-10 * float(rhs.abs().max()))


def test_face_uw_is_the_flux_the_solver_transports():
    """dz * <d(uw)/dz> from the solver must be the face-to-face difference of it.

    The cell-centred <u'w'> is not that flux, and bends the total-stress line near
    the wall of a coarse grid.
    """
    from torchannel.operators import advection_u
    from torchannel.solver import apply_bc_all

    nx, ny, nz = 8, 6, 12
    z_f, z_c, dz_f, dz_c = generate_grid(2.0, nz, 2.0, stretching_type="symmetric")
    gen = torch.Generator().manual_seed(1)
    u = _fx(torch.rand(nx + 1, ny + 2, nz + 2, generator=gen))
    v = _fy(torch.rand(nx + 2, ny + 1, nz + 2, generator=gen))
    w = torch.rand(nx + 2, ny + 2, nz + 1, generator=gen)
    w -= w[1:-1, 1:-1].mean(dim=(0, 1))           # what continuity guarantees
    apply_bc_all(u, v, w)
    st = TurbulenceStats(nx, ny, nz, 2.0, 2.0, 2.0, z_c, z_f, dz_c, dz_f,
                         2.0 / nx, 2.0 / ny, 1e-2, 100.0, device="cpu", spectra_z=[0.5])
    st.accumulate_statistics(u, v, w, 1.0)

    adv = advection_u(u, v, w, nx, ny, nz, 2.0 / nx, 2.0 / ny, dz_f)
    total = adv[1:nx + 1, 1:ny + 1, 1:nz + 1].mean(dim=(0, 1)) * dz_f
    flux = st.uw_face_sum
    assert flux[0].abs() < 1e-14 and flux[-1].abs() < 1e-14
    assert torch.allclose(flux[1:] - flux[:-1], total, rtol=0, atol=1e-13)
