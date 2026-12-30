"""Fused Triton stencils (torchannel.stencils) against the PyTorch operators."""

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

from torchannel import stencils, tridiag
from torchannel.operators import _momentum_rhs_imex
from torchannel.projection import project_velocity
from torchannel.utils import generate_grid

CUDA = pytest.mark.skipif(not (torch.cuda.is_available() and tridiag._HAVE_TRITON),
                          reason="needs CUDA and Triton")


def _fields(nx, ny, nz, dtype):
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g).to(dtype=dtype, device="cuda")
    return 1 + _fx(r(nx + 1, ny + 2, nz + 2)), _fy(r(nx + 2, ny + 1, nz + 2)), r(nx + 2, ny + 2, nz + 1)


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 2e-5)])
@pytest.mark.parametrize("n", [(7, 5, 9), (16, 8, 70), (3, 9, 2)])   # partial tiles, seams
def test_fused_rhs_matches_operators(dtype, tol, n):
    nx, ny, nz = n
    _, _, dz_f, dz_c = (t.to(dtype=dtype, device="cuda")
                        for t in generate_grid(1.4, nz, 2.0, stretching_type="symmetric"))
    dx, dy, nu = 0.3, 0.2, 0.01
    u, v, w = _fields(nx, ny, nz, dtype)
    ref = _momentum_rhs_imex(u, v, w, nx, ny, nz, dx, dy, 1.0 / dz_c, 1.0 / dz_f, nu)
    out = tuple(torch.full_like(q, 7.0) for q in (u, v, w))      # ghosts must stay untouched
    assert stencils.momentum_rhs_imex_(u, v, w, out, nx, ny, nz, dx, dy, 1.0 / dz_c, 1.0 / dz_f, nu)
    inner = (slice(1, nx + 1), slice(1, ny + 1))
    for got, want, top in zip(out, ref, (nz + 1, nz + 1, nz)):
        sl = (*inner, slice(1, top))
        assert torch.allclose(got[sl], want[sl], atol=tol * want[sl].abs().max(), rtol=0)
        ghost = torch.ones_like(got, dtype=torch.bool)
        ghost[sl] = False
        assert torch.all(got[ghost] == 7.0), "wrote outside the interior"


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("n", [(7, 5, 9), (16, 8, 70)])
def test_fused_projection_matches_project_velocity(n):
    nx, ny, nz = n
    _, _, dz_f, dz_c = (t.cuda() for t in generate_grid(1.4, nz, 2.0, stretching_type="symmetric"))
    u, v, w = _fields(nx, ny, nz, torch.float64)
    p = torch.randn(nx + 2, ny + 2, nz + 2, device="cuda")
    dt = torch.tensor(0.01, device="cuda")
    ref = project_velocity(u.clone(), v.clone(), w.clone(), p, nx, ny, nz, 0.3, 0.2, dz_c, dz_f, dt)
    got = [u.clone(), v.clone(), w.clone()]
    assert stencils.project_(*got, p, dt, nx, ny, nz, 0.3, 0.2, 1.0 / dz_c)
    for g, r in zip(got, ref):
        assert torch.allclose(g, r, atol=1e-14, rtol=0)


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_copy_between_layouts(dtype):
    """x contiguous -> interior of a ghosted z-contiguous field; ghosts untouched."""
    src = torch.randn(5, 70, 19, dtype=dtype, device="cuda").permute(2, 0, 1)
    dst = torch.full((21, 7, 72), 7.0, dtype=dtype, device="cuda")
    want = dst.clone()
    want[1:-1, 1:-1, 1:-1] = src
    stencils.copy_(src, dst[1:-1, 1:-1, 1:-1])
    assert not tridiag._triton_failed and torch.equal(dst, want)
