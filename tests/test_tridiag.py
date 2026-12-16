"""Batched tridiagonal solvers (torchannel.tridiag): Thomas against PCR and dense LU."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch.set_default_dtype(torch.float64)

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
def test_obstacle_implicit_diffusion_thomas_matches_pcr(top):
    """The cached-factor GPU path agrees with the masked PCR solve, factors reused."""
    n = (16, 16, 24)
    z_f, z_c, dz_f, dz_c = (t.cuda() for t in generate_grid(1.6, n[2], 4.0, stretching_type="bottom"))
    ob = Obstacles({"type": "cubes", "h": 1.0, "n_x": 2, "n_y": 2},
                   *n, 4.0, 4.0, 4.0, z_f, z_c, dz_c, dz_f, top)
    torch.manual_seed(1)
    nx, ny, nz = n
    u, v, w = (torch.randn(nx + 1, ny + 2, nz + 2, device="cuda"),
               torch.randn(nx + 2, ny + 1, nz + 2, device="cuda"),
               torch.randn(nx + 2, ny + 2, nz + 1, device="cuda"))
    for dt in (0.02, 0.02, 0.05):                       # reuse, then refactor
        lap = ob.explicit_diffusion(u, v, w)
        a = 0.5 * torch.tensor(dt, device="cuda") * 0.7
        ref = [masked_implicit_solve(f + a * l, *ob._cn[k], a)
               for f, l, k in zip(ob._interior(u, v, w), lap, "uvw")]
        ob.implicit_diffusion(u, v, w, lap, torch.tensor(dt, device="cuda"), 0.7, dt_value=dt)
        for f, r in zip(ob._interior(u, v, w), ref):
            assert torch.allclose(f, r, atol=1e-11), float((f - r).abs().max())
        assert ob._factor_key == (dt, 0.7)
