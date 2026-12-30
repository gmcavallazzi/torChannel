"""Batched tridiagonal solvers (torchannel.tridiag): Thomas against PCR and dense LU."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.set_default_dtype(torch.float64)

# Velocities as the solver holds them: u with a ghost plane at nx+1 and v at ny+1,
# periodic images of planes 1. The arrays are drawn in their old shape, so that
# the numbers of these tests are what they always were.
_fx = lambda u: torch.cat([u, u[1:2]], dim=0)
_fy = lambda v: torch.cat([v, v[:, 1:2]], dim=1)

from torchannel import tridiag
from torchannel.obstacles import Obstacles, masked_implicit_solve
from torchannel.utils import generate_grid

CUDA = pytest.mark.skipif(not (torch.cuda.is_available() and tridiag._HAVE_TRITON),
                          reason="needs CUDA and Triton")


@pytest.fixture(autouse=True)
def _triton_must_not_fall_back():
    """A kernel that fails to build falls back to PCR with a warning, which would
    let the GPU tests pass on the fallback: insist the kernels really ran."""
    yield
    assert not tridiag._triton_failed, "Triton kernel fell back (on the GB10: CC=gcc)"


def _system(rows, n, shared, dtype=torch.float64, device="cpu", seed=0, solid=0.0):
    """Diagonally dominant systems like the implicit diffusion, optionally with
    identity rows (solid nodes) scattered through the columns."""
    g = torch.Generator().manual_seed(seed)
    shape = (n,) if shared else (rows, n)
    a = -torch.rand(shape, generator=g)
    c = -torch.rand(shape, generator=g)
    b = 1.0 - a - c + torch.rand(shape, generator=g)
    if solid and not shared:
        s = torch.rand(shape, generator=g) < solid
        a, c = a.masked_fill(s, 0.0), c.masked_fill(s, 0.0)
        b = b.masked_fill(s, 1.0)
    d = torch.randn(rows, n, generator=g)
    return [t.to(device=device, dtype=dtype) for t in (a, b, c, d)]


def _dense(a, b, c, d):
    rows, n = d.shape
    a, b, c = (t.expand(rows, n) for t in (a, b, c))
    M = torch.diag_embed(b) + torch.diag_embed(a[:, 1:], -1) + torch.diag_embed(c[:, :-1], 1)
    return torch.linalg.solve(M, d.unsqueeze(-1)).squeeze(-1)


@pytest.mark.parametrize("shared", [True, False])
def test_reference_thomas_and_pcr_match_dense_lu(shared):
    a, b, c, d = _system(37, 24, shared, solid=0.2)
    x = _dense(a.cpu(), b.cpu(), c.cpu(), d)
    assert torch.allclose(tridiag.thomas_solve(tridiag.thomas_factor(a, b, c), d), x, atol=1e-12)
    assert torch.allclose(tridiag.pcr_solve(a, b, c, d), x, atol=1e-12)


def test_reference_thomas_writes_into_a_strided_view_and_in_place():
    nx, ny, n = 5, 7, 12
    a, b, c, d = _system(nx * ny, n, False)
    x = _dense(a, b, c, d).reshape(nx, ny, n)
    f = tridiag.thomas_factor(a, b, c)
    big = torch.zeros(nx + 1, ny + 2, n + 2)                 # a field with ghosts
    view = big[1:, 1:ny + 1, 1:n + 1]
    tridiag.thomas_solve(f, d.reshape(nx, ny, n), out=view)
    assert torch.allclose(view, x, atol=1e-12)
    assert big[0].abs().max() == 0 and big[:, :, 0].abs().max() == 0, "wrote outside the view"
    dd = d.reshape(nx, ny, n).clone()
    tridiag.thomas_solve(f, dd, out=dd)
    assert torch.allclose(dd, x, atol=1e-12)


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 2e-5)])
@pytest.mark.parametrize("shared", [True, False])
def test_triton_thomas_matches_dense_lu(dtype, tol, shared):
    rows, n = 1000, 33                     # rows not a multiple of the block size
    a, b, c, d = _system(rows, n, shared, dtype=dtype, device="cuda", solid=0.1)
    assert tridiag.use_thomas(d)
    x = _dense(*(t.double().cpu() for t in (a, b, c, d)))
    got = tridiag.thomas_solve(tridiag.thomas_factor(a, b, c), d)
    assert got.dtype == dtype
    assert torch.allclose(got.double().cpu(), x, atol=tol, rtol=tol)
    assert torch.allclose(tridiag.tridiagonal_solve(a, b, c, d).double().cpu(), x,
                          atol=tol, rtol=tol)


@pytest.mark.gpu
@CUDA
def test_triton_thomas_strided_output_and_in_place():
    nx, ny, n = 9, 11, 20
    a, b, c, d = _system(nx * ny, n, False, device="cuda")
    x = _dense(*(t.cpu() for t in (a, b, c, d))).reshape(nx, ny, n)
    f = tridiag.thomas_factor(a, b, c)
    big = torch.zeros(nx + 1, ny + 2, n + 2, device="cuda")
    view = big[1:, 1:ny + 1, 1:n + 1]
    tridiag.thomas_solve(f, d.reshape(nx, ny, n), out=view)
    assert torch.allclose(view.cpu(), x, atol=1e-12)
    assert big[0].abs().max() == 0 and big[:, :, 0].abs().max() == 0, "wrote outside the view"
    # a strided right-hand side, solved in place
    dd = torch.zeros(nx, ny + 3, n + 4, device="cuda")[:, 1:ny + 1, 2:n + 2]
    dd.copy_(d.reshape(nx, ny, n))
    tridiag.thomas_solve(f, dd, out=dd)
    assert torch.allclose(dd.cpu(), x, atol=1e-12)


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("top", ["neumann", "dirichlet"])
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-11), (torch.float32, 2e-4)])
@pytest.mark.parametrize("n", [(16, 16, 24), (12, 20, 37), (4, 8, 70)])   # partial tiles and warps
def test_obstacle_implicit_diffusion_thomas_matches_pcr(top, dtype, tol, n):
    """The cached-factor GPU path agrees with the masked PCR solve, factors reused;
    it leaves zero on the solid nodes and does not touch the ghosts."""
    z_f, z_c, dz_f, dz_c = (t.cuda() for t in generate_grid(1.6, n[2], 4.0, stretching_type="bottom"))
    ob = Obstacles({"type": "cubes", "h": 1.0, "n_x": 2, "n_y": 2},
                   *n, 4.0, 4.0, 4.0, z_f, z_c, dz_c, dz_f, top, dtype=dtype)
    torch.manual_seed(1)
    nx, ny, nz = n
    u, v, w = (_fx(torch.randn(nx + 1, ny + 2, nz + 2, device="cuda", dtype=dtype)),
               _fy(torch.randn(nx + 2, ny + 1, nz + 2, device="cuda", dtype=dtype)),
               torch.randn(nx + 2, ny + 2, nz + 1, device="cuda", dtype=dtype))
    for dt in (0.02, 0.02, 0.05):                       # reuse, then refactor
        lap = ob.explicit_diffusion(u, v, w)
        a = 0.5 * torch.tensor(dt, device="cuda", dtype=dtype) * 0.7
        ref = [masked_implicit_solve(f + a * l, *ob._cn[k], a)
               for f, l, k in zip(ob._interior(u, v, w), lap, "uvw")]
        before = [f.clone() for f in (u, v, w)]
        ob.implicit_diffusion(u, v, w, lap, torch.tensor(dt, device="cuda", dtype=dtype), 0.7,
                              dt_value=dt)
        solids = (ob.solid_u, ob.solid_v, ob.solid_w)
        for f, r, solid in zip(ob._interior(u, v, w), ref, solids):
            assert torch.allclose(f, r, atol=tol), float((f - r).abs().max())
            assert float(f[solid].abs().max()) == 0.0
        for f, b, new, old in zip((u, v, w), before, ob._interior(u, v, w), ob._interior(*before)):
            old.copy_(new)                              # then all but the interior must agree
            assert torch.equal(f, b)
        assert ob._factor_key == (dt, 0.7)


def _diag_dominant(shape, n, dtype, device):
    g = torch.Generator().manual_seed(3)
    a = -torch.rand(shape + (n,), generator=g, dtype=dtype).to(device)
    c = -torch.rand(shape + (n,), generator=g, dtype=dtype).to(device)
    b = 2.5 + torch.rand(shape + (n,), generator=g, dtype=dtype).to(device)
    return a, b, c


@pytest.mark.parametrize("n", [1, 2, 5, 33])
def test_sweep_reference_matches_dense_lu(n):
    """CPU reference of sweep_: with a stencil, and per-column complex systems."""
    a, b, c = _diag_dominant((), n, torch.float64, "cpu")
    a[0] = 0
    c[-1] = 0
    ip, up = tridiag.sweep_factors(a, b, c)
    cm, c0, cp = _diag_dominant((), n, torch.float64, "cpu")
    x = torch.randn(4, 3, n + 2)
    d = cm * x[..., :n] + c0 * x[..., 1:n + 1] + cp * x[..., 2:]
    ref = _dense(a.expand(12, n), b.expand(12, n), c.expand(12, n), d.reshape(12, n))
    y = x.clone()
    tridiag.sweep_(y, a, ip, up, (cm, c0, cp))
    assert torch.allclose(y[..., 1:n + 1].reshape(12, n), ref, atol=1e-12)
    assert torch.equal(y[..., 0], x[..., 0]) and torch.equal(y[..., -1], x[..., -1])


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 1e-5)])
@pytest.mark.parametrize("n", [1, 2, 5, 33, 230])     # partial last tiles
def test_triton_sweep_matches_reference(dtype, tol, n):
    """The Triton sweep against its torch reference: a stencil on a strided view of a
    ghosted field (rows 0 and n+1 read, not written), and complex per-column systems."""
    a, b, c = _diag_dominant((), n, dtype, "cuda")
    ip, up = tridiag.sweep_factors(a, b, c)
    st = _diag_dominant((), n, dtype, "cuda")
    field = torch.randn(13, 11, n + 2, dtype=dtype, device="cuda")
    got = field.clone()
    tridiag.sweep_(got[1:12, 1:10, :], a, ip, up, st)
    ref = field.clone()
    tridiag._triton_failed = True                 # the reference path
    try:
        tridiag.sweep_(ref[1:12, 1:10, :], a, ip, up, st)
    finally:
        tridiag._triton_failed = False
    assert torch.allclose(got, ref, atol=tol * ref.abs().max(), rtol=0)
    assert torch.equal(got[0], field[0]) and torch.equal(got[:, :, -1], field[:, :, -1])

    # with an explicit increment added after the stencil (the Crank-Nicolson step)
    inc = torch.randn_like(field)
    got = field.clone()
    tridiag.sweep_(got[1:12, 1:10, :], a, ip, up, st, add=inc[1:12, 1:10, :])
    ref = field.clone()
    tridiag._triton_failed = True
    try:
        tridiag.sweep_(ref[1:12, 1:10, :], a, ip, up, st, add=inc[1:12, 1:10, :])
    finally:
        tridiag._triton_failed = False
    assert torch.allclose(got, ref, atol=tol * ref.abs().max(), rtol=0)

    a2, b2, c2 = _diag_dominant((7, 5), n, dtype, "cuda")
    ip2, up2 = tridiag.sweep_factors(a.expand(7, 5, n), b2, c2)
    z = torch.randn(7, 5, n, dtype=torch.complex128 if dtype == torch.float64 else torch.complex64,
                    device="cuda")
    zr = torch.view_as_real(z.clone())
    tridiag.sweep_(z, a, ip2, up2)
    tridiag._triton_failed = True
    try:
        tridiag.sweep_(torch.view_as_complex(zr), a, ip2, up2)
    finally:
        tridiag._triton_failed = False
    zg = torch.view_as_real(z)            # complex abs() needs NVRTC, absent on the GB10
    assert torch.allclose(zg, zr, atol=tol * zr.abs().max(), rtol=0)


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype,tol", [(torch.complex128, 1e-13), (torch.complex64, 1e-5)])
def test_triton_sweep_on_the_layout_of_the_modes(dtype, tol):
    """Modes with y contiguous (as the FFTs leave them), factors in that layout or not."""
    real = torch.float64 if dtype == torch.complex128 else torch.float32
    a, b, c = _diag_dominant((37, 5), 33, real, "cuda")
    a = a[0, 0].clone()
    ip, up = tridiag.sweep_factors(a.expand(37, 5, 33), b, c)
    turn = lambda t: t.permute(2, 0, 1).contiguous().permute(1, 2, 0)
    z = torch.randn(37, 5, 33, dtype=dtype, device="cuda")
    want = z.cpu()
    tridiag.sweep_(want, a.cpu(), ip.cpu(), up.cpu())
    for f in ((ip, up), (turn(ip), turn(up))):
        got = turn(z)
        tridiag.sweep_(got, a, *f)
        assert torch.allclose(got.cpu(), want, atol=tol * want.abs().max(), rtol=0)
