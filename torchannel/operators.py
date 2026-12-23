import torch

from torchannel import _jit

from torchannel.tridiag import sweep_, sweep_factors, tridiagonal_solve

"""
Staggered grid operators for incompressible Navier-Stokes equations.

Grid stencil example for adv_u[1,1,1]:
    u-points needed: [0,1,1], [1,1,1], [2,1,1], [1,0,1], [1,2,1], [1,1,0], [1,1,2]
    v-points needed: [1,1,1], [2,1,1], [1,0,1], [2,0,1]
    w-points needed: [1,1,1], [2,1,1], [1,1,0], [2,1,0]

Velocities are staggered:
    - u lives at x-faces, interpolated in y and z when needed
    - v lives at y-faces, interpolated in x and z when needed
    - w lives at z-faces, interpolated in x and y when needed
"""

@_jit.script
def diffusion_u(u: torch.Tensor, nx: int, ny: int, nz: int,
                dx: float, dy: float, dz_c: torch.Tensor, dz_f: torch.Tensor,
                nu: float) -> torch.Tensor:
    """Compute diffusion term for u-component: nu * laplacian(u). JIT-compiled."""
    diff_u = torch.zeros_like(u)

    # Second derivative in x (uniform spacing, periodic)
    # u is staggered in x, indices 0..nx. u[0]=u[nx].
    # Construct extended u in x: [u[0]...u[nx], u[1]]
    u_ext_x = torch.cat([u, u[1:2, :, :]], dim=0)
    
    d2u_dx2 = (u_ext_x[2:nx+2, 1:ny+1, 1:nz+1] -
               2*u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] +
               u_ext_x[0:nx, 1:ny+1, 1:nz+1]) / dx**2

    # Second derivative in y (uniform spacing)
    # u is NOT staggered in y. Indices 0..ny+1. Ghosts at 0, ny+1.
    # Update 1..ny.
    d2u_dy2 = (u[1:nx+1, 2:ny+2, 1:nz+1] -
               2*u[1:nx+1, 1:ny+1, 1:nz+1] +
               u[1:nx+1, 0:ny, 1:nz+1]) / dy**2

    # Second derivative in z (stretched grid, non-uniform spacing)
    # u is at cell centers. Inner diffs are across faces (dz_c). Outer diff is across cell (dz_f).
    dz_left = dz_c[0:nz].view(1, 1, -1)
    dz_right = dz_c[1:nz+1].view(1, 1, -1)
    # dz_avg = 0.5 * (dz_left + dz_right) # Incorrect
    dz_cell = dz_f.view(1, 1, -1) # Correct: cell height
    
    d2u_dz2 = ((u[1:nx+1, 1:ny+1, 2:nz+2] -
                u[1:nx+1, 1:ny+1, 1:nz+1])/dz_right -
               (u[1:nx+1, 1:ny+1, 1:nz+1] -
                u[1:nx+1, 1:ny+1, 0:nz])/dz_left) / dz_cell

    diff_u[1:nx+1, 1:ny+1, 1:nz+1] = nu * (d2u_dx2 + d2u_dy2 + d2u_dz2)

    return diff_u

@_jit.script
def diffusion_v(v: torch.Tensor, nx: int, ny: int, nz: int,
                dx: float, dy: float, dz_c: torch.Tensor, dz_f: torch.Tensor,
                nu: float) -> torch.Tensor:
    """Compute diffusion term for v-component: nu * laplacian(v). JIT-compiled."""
    diff_v = torch.zeros_like(v)

    # Second derivative in x (uniform spacing)
    # v is NOT staggered in x. Indices 0..nx+1. Ghosts at 0, nx+1.
    # Update 1..nx.
    d2v_dx2 = (v[2:nx+2, 1:ny+1, 1:nz+1] -
               2*v[1:nx+1, 1:ny+1, 1:nz+1] +
               v[0:nx, 1:ny+1, 1:nz+1]) / dx**2

    # Second derivative in y (uniform spacing, periodic)
    # v is staggered in y, indices 0..ny. v[0]=v[ny].
    # Construct extended v in y: [v[0]...v[ny], v[1]]
    v_ext_y = torch.cat([v, v[:, 1:2, :]], dim=1)

    d2v_dy2 = (v_ext_y[1:nx+1, 2:ny+2, 1:nz+1] -
               2*v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] +
               v_ext_y[1:nx+1, 0:ny, 1:nz+1]) / dy**2

    # Second derivative in z (stretched grid, non-uniform spacing)
    # v is at cell centers. Same as u.
    dz_left = dz_c[0:nz].view(1, 1, -1)
    dz_right = dz_c[1:nz+1].view(1, 1, -1)
    # dz_avg = 0.5 * (dz_left + dz_right)
    dz_cell = dz_f.view(1, 1, -1) # Correct: cell height (dz_f is length nz)
    
    d2v_dz2 = ((v[1:nx+1, 1:ny+1, 2:nz+2] -
                v[1:nx+1, 1:ny+1, 1:nz+1])/dz_right -
               (v[1:nx+1, 1:ny+1, 1:nz+1] -
                v[1:nx+1, 1:ny+1, 0:nz])/dz_left) / dz_cell

    diff_v[1:nx+1, 1:ny+1, 1:nz+1] = nu * (d2v_dx2 + d2v_dy2 + d2v_dz2)

    return diff_v

@_jit.script
def diffusion_w(w: torch.Tensor, nx: int, ny: int, nz: int, 
                dx: float, dy: float, dz_c: torch.Tensor, dz_f: torch.Tensor, 
                nu: float) -> torch.Tensor:
    """
    Compute diffusion term for w-component: nu * laplacian(w)
    JIT-compiled for GPU performance
    """
    diff_w = torch.zeros_like(w)
    
    # d2w/dx2
    d2w_dx2 = (w[2:nx+2, 1:ny+1, 1:nz] - 
               2*w[1:nx+1, 1:ny+1, 1:nz] + 
               w[0:nx, 1:ny+1, 1:nz]) / (dx**2)
    
    # d2w/dy2
    d2w_dy2 = (w[1:nx+1, 2:ny+2, 1:nz] - 
               2*w[1:nx+1, 1:ny+1, 1:nz] + 
               w[1:nx+1, 0:ny, 1:nz]) / (dy**2)
    
    # d2w/dz2 (non-uniform grid)
    d2w_dz2 = ((w[1:nx+1, 1:ny+1, 2:nz+1] - 
                w[1:nx+1, 1:ny+1, 1:nz]) / dz_f[1:nz].view(1, 1, -1) -
               (w[1:nx+1, 1:ny+1, 1:nz] - 
                w[1:nx+1, 1:ny+1, 0:nz-1]) / dz_f[0:nz-1].view(1, 1, -1)) / dz_c[1:nz].view(1, 1, -1)
    
    diff_w[1:nx+1, 1:ny+1, 1:nz] = nu * (d2w_dx2 + d2w_dy2 + d2w_dz2)

    return diff_w

@_jit.script
def advection_u(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor,
                nx: int, ny: int, nz: int,
                dx: float, dy: float, dz_f: torch.Tensor) -> torch.Tensor:
    """
    Compute advection term for u-component using conservative flux form
    JIT-compiled for GPU performance

    Evaluated on x-faces i = 1..nx, which is EVERY distinct face. u is stored
    with shape nx+1 and u[0] is the periodic ghost of u[nx] (apply_bc_all does
    ``u[0] = u[-1]``), so i = nx is a physical face, not a halo. Computing only
    1..nx-1 leaves that plane without advection: the operator then fails to
    telescope and injects a spurious 1/nx of the streamwise momentum budget.
    Face nx needs a right neighbour, hence the one-column periodic extension
    ``ue[nx+1] == u[1]``; v and w already carry that ghost at index nx+1.
    """
    adv_u = torch.zeros_like(u)
    ue = torch.cat([u, u[1:2, :, :]], dim=0)

    # d(uu)/dx: u already at x-faces, interpolate to get u at face centers
    u_interp = 0.5 * (ue[1:nx+1, 1:ny+1, 1:nz+1] + ue[2:nx+2, 1:ny+1, 1:nz+1])
    uu_right = u_interp * u_interp # Fixed: symmetric flux
    u_interp = 0.5 * (ue[0:nx, 1:ny+1, 1:nz+1] + ue[1:nx+1, 1:ny+1, 1:nz+1])
    uu_left = u_interp * u_interp # Fixed: symmetric flux
    duudx = (uu_right - uu_left) / dx

    # d(vu)/dy: v at y-faces, interpolate in x only to get v at u-location
    v_interp = 0.5 * (v[1:nx+1, 1:ny+1, 1:nz+1] + v[2:nx+2, 1:ny+1, 1:nz+1])
    u_interp_y = 0.5 * (ue[1:nx+1, 1:ny+1, 1:nz+1] + ue[1:nx+1, 2:ny+2, 1:nz+1])
    vu_top = v_interp * u_interp_y
    v_interp = 0.5 * (v[1:nx+1, 0:ny, 1:nz+1] + v[2:nx+2, 0:ny, 1:nz+1])
    u_interp_y = 0.5 * (ue[1:nx+1, 0:ny, 1:nz+1] + ue[1:nx+1, 1:ny+1, 1:nz+1])
    vu_bottom = v_interp * u_interp_y
    dvudy = (vu_top - vu_bottom) / dy

    # d(wu)/dz: w at z-faces, interpolate in x only to get w at u-location
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz+1] + w[2:nx+2, 1:ny+1, 1:nz+1])
    u_interp_z = 0.5 * (ue[1:nx+1, 1:ny+1, 1:nz+1] + ue[1:nx+1, 1:ny+1, 2:nz+2])
    wu_top = w_interp * u_interp_z
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz] + w[2:nx+2, 1:ny+1, 0:nz])
    u_interp_z = 0.5 * (ue[1:nx+1, 1:ny+1, 0:nz] + ue[1:nx+1, 1:ny+1, 1:nz+1])
    wu_bottom = w_interp * u_interp_z

    dz_avg = dz_f[0:nz].view(1, 1, -1)
    dwudz = (wu_top - wu_bottom) / dz_avg

    adv_u[1:nx+1, 1:ny+1, 1:nz+1] = duudx + dvudy + dwudz

    return adv_u

@_jit.script
def advection_v(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, 
                nx: int, ny: int, nz: int, 
                dx: float, dy: float, dz_f: torch.Tensor) -> torch.Tensor:
    """
    Compute advection term for v-component using conservative flux form
    JIT-compiled for GPU performance

    Evaluated on y-faces j = 1..ny -- the same argument as advection_u, one axis
    over. v has shape ny+1 in y and v[:, 0] is the periodic ghost of v[:, ny],
    so j = ny is a physical face and must be advected. ``ve[:, ny+1] == v[:, 1]``
    supplies its upper neighbour.
    """
    adv_v = torch.zeros_like(v)
    ve = torch.cat([v, v[:, 1:2, :]], dim=1)

    # d(uv)/dx: u at x-faces, interpolate in y only to get u at v-location
    u_interp = 0.5 * (u[1:nx+1, 1:ny+1, 1:nz+1] + u[1:nx+1, 2:ny+2, 1:nz+1])
    v_interp_x = 0.5 * (ve[1:nx+1, 1:ny+1, 1:nz+1] + ve[2:nx+2, 1:ny+1, 1:nz+1])
    uv_right = u_interp * v_interp_x
    u_interp = 0.5 * (u[0:nx, 1:ny+1, 1:nz+1] + u[0:nx, 2:ny+2, 1:nz+1])
    v_interp_x = 0.5 * (ve[0:nx, 1:ny+1, 1:nz+1] + ve[1:nx+1, 1:ny+1, 1:nz+1])
    uv_left = u_interp * v_interp_x
    duvdx = (uv_right - uv_left) / dx

    # d(vv)/dy: v already at y-faces, interpolate to get v at face centers
    v_interp = 0.5 * (ve[1:nx+1, 1:ny+1, 1:nz+1] + ve[1:nx+1, 2:ny+2, 1:nz+1])
    vv_top = v_interp * v_interp # Fixed: symmetric flux
    v_interp = 0.5 * (ve[1:nx+1, 0:ny, 1:nz+1] + ve[1:nx+1, 1:ny+1, 1:nz+1])
    vv_bottom = v_interp * v_interp # Fixed: symmetric flux
    dvvdy = (vv_top - vv_bottom) / dy

    # d(wv)/dz: w at z-faces, interpolate in y only to get w at v-location
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz+1] + w[1:nx+1, 2:ny+2, 1:nz+1])
    v_interp_z = 0.5 * (ve[1:nx+1, 1:ny+1, 1:nz+1] + ve[1:nx+1, 1:ny+1, 2:nz+2])
    wv_top = w_interp * v_interp_z
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz] + w[1:nx+1, 2:ny+2, 0:nz])
    v_interp_z = 0.5 * (ve[1:nx+1, 1:ny+1, 0:nz] + ve[1:nx+1, 1:ny+1, 1:nz+1])
    wv_bottom = w_interp * v_interp_z

    dz_avg = dz_f[0:nz].view(1, 1, -1)
    dwvdz = (wv_top - wv_bottom) / dz_avg

    adv_v[1:nx+1, 1:ny+1, 1:nz+1] = duvdx + dvvdy + dwvdz

    return adv_v

@_jit.script
def advection_w(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, 
                nx: int, ny: int, nz: int, 
                dx: float, dy: float, dz_c: torch.Tensor) -> torch.Tensor:
    """
    Compute advection term for w-component using conservative flux form
    JIT-compiled for GPU performance
    """
    adv_w = torch.zeros_like(w)

    # d(uw)/dx: u at x-faces, interpolate in z only to get u at w-location
    u_interp = 0.5 * (u[1:nx+1, 1:ny+1, 1:nz] + u[1:nx+1, 1:ny+1, 2:nz+1])
    w_interp_x = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[2:nx+2, 1:ny+1, 1:nz])
    uw_right = u_interp * w_interp_x
    u_interp = 0.5 * (u[0:nx, 1:ny+1, 1:nz] + u[0:nx, 1:ny+1, 2:nz+1])
    w_interp_x = 0.5 * (w[0:nx, 1:ny+1, 1:nz] + w[1:nx+1, 1:ny+1, 1:nz])
    uw_left = u_interp * w_interp_x
    duwdx = (uw_right - uw_left) / dx

    # d(vw)/dy: v at y-faces, interpolate in z only to get v at w-location
    v_interp = 0.5 * (v[1:nx+1, 1:ny+1, 1:nz] + v[1:nx+1, 1:ny+1, 2:nz+1])
    w_interp_y = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[1:nx+1, 2:ny+2, 1:nz])
    vw_top = v_interp * w_interp_y
    v_interp = 0.5 * (v[1:nx+1, 0:ny, 1:nz] + v[1:nx+1, 0:ny, 2:nz+1])
    w_interp_y = 0.5 * (w[1:nx+1, 0:ny, 1:nz] + w[1:nx+1, 1:ny+1, 1:nz])
    vw_bottom = v_interp * w_interp_y
    dvwdy = (vw_top - vw_bottom) / dy

    # d(ww)/dz: w already at z-faces, interpolate to get w at face centers
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[1:nx+1, 1:ny+1, 2:nz+1])
    ww_top = w_interp * w_interp # Fixed: symmetric flux
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz-1] + w[1:nx+1, 1:ny+1, 1:nz])
    ww_bottom = w_interp * w_interp # Fixed: symmetric flux

    dz_avg = dz_c[1:nz].view(1, 1, -1)
    dwwdz = (ww_top - ww_bottom) / dz_avg

    adv_w[1:nx+1, 1:ny+1, 1:nz] = duwdx + dvwdy + dwwdz

    return adv_w


# ==============================================================================
# IMEX SCHEME OPERATORS
# ==============================================================================

@_jit.script
def diffusion_xy_u(u: torch.Tensor, nx: int, ny: int, nz: int,
                   dx: float, dy: float, nu: float) -> torch.Tensor:
    """
    Compute explicit diffusion terms for u-component in x and y directions only.
    Used in IMEX scheme where z-diffusion is treated implicitly.
    JIT-compiled for GPU performance.
    """
    diff_u = torch.zeros_like(u)

    # Second derivative in x (uniform spacing, periodic)
    u_ext_x = torch.cat([u, u[1:2, :, :]], dim=0)
    d2u_dx2 = (u_ext_x[2:nx+2, 1:ny+1, 1:nz+1] -
               2*u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] +
               u_ext_x[0:nx, 1:ny+1, 1:nz+1]) / dx**2

    # Second derivative in y (uniform spacing)
    d2u_dy2 = (u[1:nx+1, 2:ny+2, 1:nz+1] -
               2*u[1:nx+1, 1:ny+1, 1:nz+1] +
               u[1:nx+1, 0:ny, 1:nz+1]) / dy**2

    diff_u[1:nx+1, 1:ny+1, 1:nz+1] = nu * (d2u_dx2 + d2u_dy2)

    return diff_u


@_jit.script
def diffusion_xy_v(v: torch.Tensor, nx: int, ny: int, nz: int,
                   dx: float, dy: float, nu: float) -> torch.Tensor:
    """
    Compute explicit diffusion terms for v-component in x and y directions only.
    Used in IMEX scheme where z-diffusion is treated implicitly.
    JIT-compiled for GPU performance.
    """
    diff_v = torch.zeros_like(v)

    # Second derivative in x (uniform spacing)
    d2v_dx2 = (v[2:nx+2, 1:ny+1, 1:nz+1] -
               2*v[1:nx+1, 1:ny+1, 1:nz+1] +
               v[0:nx, 1:ny+1, 1:nz+1]) / dx**2

    # Second derivative in y (uniform spacing, periodic)
    v_ext_y = torch.cat([v, v[:, 1:2, :]], dim=1)
    d2v_dy2 = (v_ext_y[1:nx+1, 2:ny+2, 1:nz+1] -
               2*v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] +
               v_ext_y[1:nx+1, 0:ny, 1:nz+1]) / dy**2

    diff_v[1:nx+1, 1:ny+1, 1:nz+1] = nu * (d2v_dx2 + d2v_dy2)

    return diff_v


@_jit.script
def diffusion_xy_w(w: torch.Tensor, nx: int, ny: int, nz: int,
                   dx: float, dy: float, nu: float) -> torch.Tensor:
    """
    Compute explicit diffusion terms for w-component in x and y directions only.
    Used in IMEX scheme where z-diffusion is treated implicitly.
    JIT-compiled for GPU performance.
    """
    diff_w = torch.zeros_like(w)

    # d2w/dx2
    d2w_dx2 = (w[2:nx+2, 1:ny+1, 1:nz] -
               2*w[1:nx+1, 1:ny+1, 1:nz] +
               w[0:nx, 1:ny+1, 1:nz]) / (dx**2)

    # d2w/dy2
    d2w_dy2 = (w[1:nx+1, 2:ny+2, 1:nz] -
               2*w[1:nx+1, 1:ny+1, 1:nz] +
               w[1:nx+1, 0:ny, 1:nz]) / (dy**2)

    diff_w[1:nx+1, 1:ny+1, 1:nz] = nu * (d2w_dx2 + d2w_dy2)

    return diff_w


@_jit.ignore
@torch.compiler.disable
def solve_tridiagonal_batch(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
                             d: torch.Tensor) -> torch.Tensor:
    """
    Solve batched tridiagonal systems (see tridiag.tridiagonal_solve): one Triton
    Thomas sweep per column on a GPU, parallel cyclic reduction elsewhere. a, b, c
    are 1-D (n,), shared across the batch; d is (batch, n). a[0] and c[n-1] are
    ignored. Left out of TorchScript and torch.compile: it launches its own kernels.
    """
    return tridiagonal_solve(a, b, c, d)


def _z_laplacian(kind: str, nz: int, dz_c: torch.Tensor, dz_f: torch.Tensor,
                 top_wall_bc_type: str):
    """The three diagonals (lm, l0, lp) of d2/dz2 on the unknowns of one component.

    u, v (cell centres, unknowns k = 0..nz-1): the ghosts are eliminated, -x at a
    no-slip wall, +x at a free-slip one, so lm[0] = lp[-1] = 0.
    w (faces, unknowns 1..nz-1): the walls are known values and stay in lm[0] and
    lp[-1]; the caller moves them to the right-hand side.
    """
    if kind == 'w':
        dz_l, dz_r, dz_n = dz_f[0:nz-1], dz_f[1:nz], dz_c[1:nz]
    else:
        dz_l, dz_r, dz_n = dz_c[0:nz], dz_c[1:nz+1], dz_f[0:nz]
    lm = 1.0 / (dz_l * dz_n)
    lp = 1.0 / (dz_r * dz_n)
    l0 = -(lm + lp)
    if kind != 'w':
        # in-place tensor ops, never `x[0] = 0.0`: a Python number written into a
        # CUDA tensor is a blocking copy (docs/PROFILING_GB10.md)
        l0[0:1] -= lm[0:1]
        lm[0:1].zero_()
        if top_wall_bc_type == 'neumann':
            l0[-1:] += lp[-1:]
        else:
            l0[-1:] -= lp[-1:]
        lp[-1:].zero_()
    return lm, l0, lp


def diffuse_z_(field: torch.Tensor, kind: str, dt, nu: float, nx: int, ny: int, nz: int,
               dz_c: torch.Tensor, dz_f: torch.Tensor, top_wall_bc_type: str = 'dirichlet',
               theta: float = 0.5, add=None) -> torch.Tensor:
    """Implicit z-diffusion of one velocity component, in place (theta method).

        (I - theta dt nu D2) x^{n+1} = (I + (1-theta) dt nu D2) x^n

    theta = 0.5 is Crank-Nicolson. kind 'u' or 'v' (cell centres in z) or 'w'
    (faces; the wall values are kept). dt may be a 0-D tensor. The right-hand side
    is formed inside the sweep from each column and its boundary rows (tridiag.sweep_),
    so the field is read once and written once per sweep. Ghosts and walls are not
    written.

    add: the explicit increment of the step (same shape as field), added to the
    right-hand side AFTER the explicit half of the operator, which must act on x^n
    alone:  (I - theta dt nu D2) x^{n+1} = (I + (1-theta) dt nu D2) x^n + add.
    Without it, field must already hold x^n + add and the explicit half also acts on
    add -- an O(nu dt^2) error per step, i.e. first order overall.
    """
    lm, l0, lp = _z_laplacian(kind, nz, dz_c, dz_f, top_wall_bc_type)
    alpha = theta * dt * nu
    beta = (1.0 - theta) * dt * nu
    a, b, c = -alpha * lm, 1.0 - alpha * l0, -alpha * lp
    cm, c0, cp = beta * lm, 1.0 + beta * l0, beta * lp
    if kind == 'w':
        # the wall values w[0], w[nz] are known: their implicit coupling joins the
        # explicit one on the right-hand side
        cm[0:1] -= a[0:1]
        cp[-1:] -= c[-1:]
        a[0:1].zero_()
        c[-1:].zero_()
    a, b, c, cm, c0, cp = (t.to(field.dtype).contiguous() for t in (a, b, c, cm, c0, cp))
    ip, up = sweep_factors(a, b, c)
    sweep_(field[1:nx+1, 1:ny+1, :], a, ip, up, (cm, c0, cp),
           add=None if add is None else add[1:nx+1, 1:ny+1, :])
    return field


def solve_implicit_diffusion_u(u: torch.Tensor, dt: float, nx: int, ny: int, nz: int,
                               dz_c: torch.Tensor, dz_f: torch.Tensor, nu: float,
                               theta: float = 0.5, top_wall_bc_type: str = 'dirichlet') -> torch.Tensor:
    """Implicit z-diffusion of u (theta method), returning a new field. See diffuse_z_."""
    return diffuse_z_(u.clone(), 'u', dt, nu, nx, ny, nz, dz_c, dz_f, top_wall_bc_type, theta)


def solve_implicit_diffusion_v(v: torch.Tensor, dt: float, nx: int, ny: int, nz: int,
                               dz_c: torch.Tensor, dz_f: torch.Tensor, nu: float,
                               theta: float = 0.5, top_wall_bc_type: str = 'dirichlet') -> torch.Tensor:
    """Implicit z-diffusion of v (theta method), returning a new field. See diffuse_z_."""
    return diffuse_z_(v.clone(), 'v', dt, nu, nx, ny, nz, dz_c, dz_f, top_wall_bc_type, theta)


def solve_implicit_diffusion_w(w: torch.Tensor, dt: float, nx: int, ny: int, nz: int,
                               dz_c: torch.Tensor, dz_f: torch.Tensor, nu: float,
                               theta: float = 0.5) -> torch.Tensor:
    """Implicit z-diffusion of w (theta method), returning a new field; the wall
    values w[:, :, 0] and w[:, :, nz] are kept. See diffuse_z_."""
    return diffuse_z_(w.clone(), 'w', dt, nu, nx, ny, nz, dz_c, dz_f, 'dirichlet', theta)


# ==============================================================================
# ENHANCED FUSED KERNELS (GPU Optimization - Phase 4)
# ==============================================================================

@_jit.script
def compute_momentum_rhs_fused_v2(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor,
    nx: int, ny: int, nz: int,
    dx: float, dy: float,
    dz_c: torch.Tensor, dz_f: torch.Tensor,
    nu: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Enhanced fused kernel for AB2 scheme: advection + full 3D diffusion.

    Optimizations over v1:
    - Explicit value reuse to minimize memory loads
    - Reduced intermediate tensor allocations
    - Better memory access patterns for GPU coalescing
    - Strategic computation ordering to keep values in registers

    Returns: (rhs_u, rhs_v, rhs_w) = diffusion - advection for each component

    Performance target: 20-35% improvement over v1 fused kernel
    """
    # Allocate output tensors
    rhs_u = torch.zeros_like(u)
    rhs_v = torch.zeros_like(v)
    rhs_w = torch.zeros_like(w)

    # Precompute reciprocals (avoid repeated divisions)
    dx_inv = 1.0 / dx
    dy_inv = 1.0 / dy
    dx2_inv = 1.0 / (dx * dx)
    dy2_inv = 1.0 / (dy * dy)
    nu_dx2 = nu * dx2_inv
    nu_dy2 = nu * dy2_inv

    # Precompute z-grid reciprocals (view for broadcasting)
    dz_f_inv = 1.0 / dz_f.view(1, 1, -1)
    dz_c_inv = 1.0 / dz_c.view(1, 1, -1)

    # ==================================================================
    # U-COMPONENT: Fused advection + diffusion
    # ==================================================================

    # --- ADVECTION: d(uu)/dx + d(vu)/dy + d(wu)/dz ---
    # Computed on ALL x-faces [1:nx+1, 1:ny+1, 1:nz+1]. u[0] is the periodic
    # ghost of u[nx], so face nx is physical and skipping it breaks the
    # telescoping of the flux form (see advection_u).
    u_ext_x = torch.cat([u, u[1:2, :, :]], dim=0)

    # d(uu)/dx
    u_interp = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] + u_ext_x[2:nx+2, 1:ny+1, 1:nz+1])
    uu_right = u_interp * u_interp
    u_interp = 0.5 * (u_ext_x[0:nx, 1:ny+1, 1:nz+1] + u_ext_x[1:nx+1, 1:ny+1, 1:nz+1])
    uu_left = u_interp * u_interp
    duudx = (uu_right - uu_left) * dx_inv

    # d(vu)/dy
    v_interp = 0.5 * (v[1:nx+1, 1:ny+1, 1:nz+1] + v[2:nx+2, 1:ny+1, 1:nz+1])
    u_interp_y = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] + u_ext_x[1:nx+1, 2:ny+2, 1:nz+1])
    vu_top = v_interp * u_interp_y
    v_interp = 0.5 * (v[1:nx+1, 0:ny, 1:nz+1] + v[2:nx+2, 0:ny, 1:nz+1])
    u_interp_y = 0.5 * (u_ext_x[1:nx+1, 0:ny, 1:nz+1] + u_ext_x[1:nx+1, 1:ny+1, 1:nz+1])
    vu_bottom = v_interp * u_interp_y
    dvudy = (vu_top - vu_bottom) * dy_inv

    # d(wu)/dz
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz+1] + w[2:nx+2, 1:ny+1, 1:nz+1])
    u_interp_z = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] + u_ext_x[1:nx+1, 1:ny+1, 2:nz+2])
    wu_top = w_interp * u_interp_z
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz] + w[2:nx+2, 1:ny+1, 0:nz])
    u_interp_z = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 0:nz] + u_ext_x[1:nx+1, 1:ny+1, 1:nz+1])
    wu_bottom = w_interp * u_interp_z
    dz_avg = dz_f_inv[0, 0, 0:nz]
    dwudz = (wu_top - wu_bottom) * dz_avg

    advection_u = duudx + dvudy + dwudz

    # --- DIFFUSION: nu * laplacian(u) ---
    # Computed on [1:nx+1, 1:ny+1, 1:nz+1], the same faces as the advection

    # d2u/dx2 - periodic
    d2u_dx2 = (u_ext_x[2:nx+2, 1:ny+1, 1:nz+1] -
               2.0 * u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] +
               u_ext_x[0:nx, 1:ny+1, 1:nz+1]) * nu_dx2

    # d2u/dy2
    d2u_dy2 = (u[1:nx+1, 2:ny+2, 1:nz+1] -
               2.0 * u[1:nx+1, 1:ny+1, 1:nz+1] +
               u[1:nx+1, 0:ny, 1:nz+1]) * nu_dy2

    # d2u/dz2 - non-uniform grid
    dz_left = dz_c_inv[0, 0, 0:nz]
    dz_right = dz_c_inv[0, 0, 1:nz+1]
    dz_cell = dz_f_inv[0, 0, :]
    d2u_dz2 = nu * ((u[1:nx+1, 1:ny+1, 2:nz+2] - u[1:nx+1, 1:ny+1, 1:nz+1]) * dz_right -
                    (u[1:nx+1, 1:ny+1, 1:nz+1] - u[1:nx+1, 1:ny+1, 0:nz]) * dz_left) * dz_cell

    diffusion_u = d2u_dx2 + d2u_dy2 + d2u_dz2

    # Combine: RHS = diffusion - advection (all x-faces [1:nx+1, 1:ny+1, 1:nz+1])
    rhs_u[1:nx+1, 1:ny+1, 1:nz+1] = diffusion_u - advection_u

    # ==================================================================
    # V-COMPONENT: Fused advection + diffusion
    # ==================================================================

    # --- ADVECTION: d(uv)/dx + d(vv)/dy + d(wv)/dz ---
    # Computed on ALL y-faces [1:nx+1, 1:ny+1, 1:nz+1] (see advection_v)
    v_ext_y = torch.cat([v, v[:, 1:2, :]], dim=1)

    # d(uv)/dx
    u_interp = 0.5 * (u[1:nx+1, 1:ny+1, 1:nz+1] + u[1:nx+1, 2:ny+2, 1:nz+1])
    v_interp_x = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] + v_ext_y[2:nx+2, 1:ny+1, 1:nz+1])
    uv_right = u_interp * v_interp_x
    u_interp = 0.5 * (u[0:nx, 1:ny+1, 1:nz+1] + u[0:nx, 2:ny+2, 1:nz+1])
    v_interp_x = 0.5 * (v_ext_y[0:nx, 1:ny+1, 1:nz+1] + v_ext_y[1:nx+1, 1:ny+1, 1:nz+1])
    uv_left = u_interp * v_interp_x
    duvdx = (uv_right - uv_left) * dx_inv

    # d(vv)/dy
    v_interp = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] + v_ext_y[1:nx+1, 2:ny+2, 1:nz+1])
    vv_top = v_interp * v_interp
    v_interp = 0.5 * (v_ext_y[1:nx+1, 0:ny, 1:nz+1] + v_ext_y[1:nx+1, 1:ny+1, 1:nz+1])
    vv_bottom = v_interp * v_interp
    dvvdy = (vv_top - vv_bottom) * dy_inv

    # d(wv)/dz
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz+1] + w[1:nx+1, 2:ny+2, 1:nz+1])
    v_interp_z = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] + v_ext_y[1:nx+1, 1:ny+1, 2:nz+2])
    wv_top = w_interp * v_interp_z
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz] + w[1:nx+1, 2:ny+2, 0:nz])
    v_interp_z = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 0:nz] + v_ext_y[1:nx+1, 1:ny+1, 1:nz+1])
    wv_bottom = w_interp * v_interp_z
    dz_avg = dz_f_inv[0, 0, 0:nz]
    dwvdz = (wv_top - wv_bottom) * dz_avg

    advection_v = duvdx + dvvdy + dwvdz

    # --- DIFFUSION: nu * laplacian(v) ---
    # Computed on [1:nx+1, 1:ny+1, 1:nz+1], the same faces as the advection

    # d2v/dx2
    d2v_dx2 = (v[2:nx+2, 1:ny+1, 1:nz+1] -
               2.0 * v[1:nx+1, 1:ny+1, 1:nz+1] +
               v[0:nx, 1:ny+1, 1:nz+1]) * nu_dx2

    # d2v/dy2 - periodic
    d2v_dy2 = (v_ext_y[1:nx+1, 2:ny+2, 1:nz+1] -
               2.0 * v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] +
               v_ext_y[1:nx+1, 0:ny, 1:nz+1]) * nu_dy2

    # d2v/dz2 - non-uniform grid (same indexing as u)
    d2v_dz2 = nu * ((v[1:nx+1, 1:ny+1, 2:nz+2] - v[1:nx+1, 1:ny+1, 1:nz+1]) * dz_right -
                    (v[1:nx+1, 1:ny+1, 1:nz+1] - v[1:nx+1, 1:ny+1, 0:nz]) * dz_left) * dz_cell

    diffusion_v = d2v_dx2 + d2v_dy2 + d2v_dz2

    # Combine
    rhs_v[1:nx+1, 1:ny+1, 1:nz+1] = diffusion_v - advection_v

    # ==================================================================
    # W-COMPONENT: Fused advection + diffusion
    # ==================================================================

    # --- ADVECTION: d(uw)/dx + d(vw)/dy + d(ww)/dz ---
    # Computed on interior points [1:nx+1, 1:ny+1, 1:nz]

    # d(uw)/dx
    u_interp = 0.5 * (u[1:nx+1, 1:ny+1, 1:nz] + u[1:nx+1, 1:ny+1, 2:nz+1])
    w_interp_x = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[2:nx+2, 1:ny+1, 1:nz])
    uw_right = u_interp * w_interp_x
    u_interp = 0.5 * (u[0:nx, 1:ny+1, 1:nz] + u[0:nx, 1:ny+1, 2:nz+1])
    w_interp_x = 0.5 * (w[0:nx, 1:ny+1, 1:nz] + w[1:nx+1, 1:ny+1, 1:nz])
    uw_left = u_interp * w_interp_x
    duwdx = (uw_right - uw_left) * dx_inv

    # d(vw)/dy
    v_interp = 0.5 * (v[1:nx+1, 1:ny+1, 1:nz] + v[1:nx+1, 1:ny+1, 2:nz+1])
    w_interp_y = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[1:nx+1, 2:ny+2, 1:nz])
    vw_top = v_interp * w_interp_y
    v_interp = 0.5 * (v[1:nx+1, 0:ny, 1:nz] + v[1:nx+1, 0:ny, 2:nz+1])
    w_interp_y = 0.5 * (w[1:nx+1, 0:ny, 1:nz] + w[1:nx+1, 1:ny+1, 1:nz])
    vw_bottom = v_interp * w_interp_y
    dvwdy = (vw_top - vw_bottom) * dy_inv

    # d(ww)/dz
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[1:nx+1, 1:ny+1, 2:nz+1])
    ww_top = w_interp * w_interp
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz-1] + w[1:nx+1, 1:ny+1, 1:nz])
    ww_bottom = w_interp * w_interp
    dz_avg = dz_c[1:nz].view(1, 1, -1)
    dwwdz = (ww_top - ww_bottom) / dz_avg

    advection_w = duwdx + dvwdy + dwwdz

    # --- DIFFUSION: nu * laplacian(w) ---

    # d2w/dx2
    d2w_dx2 = (w[2:nx+2, 1:ny+1, 1:nz] -
               2.0 * w[1:nx+1, 1:ny+1, 1:nz] +
               w[0:nx, 1:ny+1, 1:nz]) * nu_dx2

    # d2w/dy2
    d2w_dy2 = (w[1:nx+1, 2:ny+2, 1:nz] -
               2.0 * w[1:nx+1, 1:ny+1, 1:nz] +
               w[1:nx+1, 0:ny, 1:nz]) * nu_dy2

    # d2w/dz2 - non-uniform grid (different stencil for w)
    dz_left_w = dz_f[0:nz-1].view(1, 1, -1)
    dz_right_w = dz_f[1:nz].view(1, 1, -1)
    dz_cv_w = dz_c[1:nz].view(1, 1, -1)
    d2w_dz2 = nu * ((w[1:nx+1, 1:ny+1, 2:nz+1] - w[1:nx+1, 1:ny+1, 1:nz]) / dz_right_w -
                    (w[1:nx+1, 1:ny+1, 1:nz] - w[1:nx+1, 1:ny+1, 0:nz-1]) / dz_left_w) / dz_cv_w

    diffusion_w = d2w_dx2 + d2w_dy2 + d2w_dz2

    # Combine
    rhs_w[1:nx+1, 1:ny+1, 1:nz] = diffusion_w - advection_w

    return rhs_u, rhs_v, rhs_w


@_jit.script
def _momentum_rhs_imex(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor,
    nx: int, ny: int, nz: int,
    dx: float, dy: float,
    idz_c: torch.Tensor, idz_f: torch.Tensor,
    nu: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Fused kernel for IMEX scheme: advection + XY-diffusion only.
    Z-diffusion is handled implicitly in a separate step.

    This kernel combines 6 separate operations (3 advection + 3 xy-diffusion)
    into a single GPU kernel launch, reducing memory bandwidth by ~40%.

    Returns: (rhs_u, rhs_v, rhs_w) = diffusion_xy - advection for each component

    Performance target: 30-50% speedup over separate kernel calls in IMEX
    """
    # Allocate output tensors
    rhs_u = torch.zeros_like(u)
    rhs_v = torch.zeros_like(v)
    rhs_w = torch.zeros_like(w)

    # Precompute reciprocals
    dx_inv = 1.0 / dx
    dy_inv = 1.0 / dy
    dx2_inv = 1.0 / (dx * dx)
    dy2_inv = 1.0 / (dy * dy)
    nu_dx2 = nu * dx2_inv
    nu_dy2 = nu * dy2_inv

    # Precompute z-grid reciprocals for advection
    dz_f_inv = idz_f.view(1, 1, -1)

    # ==================================================================
    # U-COMPONENT: Fused advection + XY-diffusion (no Z-diffusion)
    # ==================================================================

    # --- ADVECTION (same as v2 kernel) ---
    # On ALL x-faces [1:nx+1]: u[0] is the periodic ghost of u[nx], so face nx
    # is physical. Omitting it costs the flux form its telescoping property and
    # leaks ~1/nx of the streamwise momentum budget (see advection_u).
    u_ext_x = torch.cat([u, u[1:2, :, :]], dim=0)

    # d(uu)/dx
    u_interp = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] + u_ext_x[2:nx+2, 1:ny+1, 1:nz+1])
    uu_right = u_interp * u_interp
    u_interp = 0.5 * (u_ext_x[0:nx, 1:ny+1, 1:nz+1] + u_ext_x[1:nx+1, 1:ny+1, 1:nz+1])
    uu_left = u_interp * u_interp
    duudx = (uu_right - uu_left) * dx_inv

    # d(vu)/dy
    v_interp = 0.5 * (v[1:nx+1, 1:ny+1, 1:nz+1] + v[2:nx+2, 1:ny+1, 1:nz+1])
    u_interp_y = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] + u_ext_x[1:nx+1, 2:ny+2, 1:nz+1])
    vu_top = v_interp * u_interp_y
    v_interp = 0.5 * (v[1:nx+1, 0:ny, 1:nz+1] + v[2:nx+2, 0:ny, 1:nz+1])
    u_interp_y = 0.5 * (u_ext_x[1:nx+1, 0:ny, 1:nz+1] + u_ext_x[1:nx+1, 1:ny+1, 1:nz+1])
    vu_bottom = v_interp * u_interp_y
    dvudy = (vu_top - vu_bottom) * dy_inv

    # d(wu)/dz
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz+1] + w[2:nx+2, 1:ny+1, 1:nz+1])
    u_interp_z = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] + u_ext_x[1:nx+1, 1:ny+1, 2:nz+2])
    wu_top = w_interp * u_interp_z
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz] + w[2:nx+2, 1:ny+1, 0:nz])
    u_interp_z = 0.5 * (u_ext_x[1:nx+1, 1:ny+1, 0:nz] + u_ext_x[1:nx+1, 1:ny+1, 1:nz+1])
    wu_bottom = w_interp * u_interp_z
    dz_avg = dz_f_inv[0, 0, 0:nz]
    dwudz = (wu_top - wu_bottom) * dz_avg

    advection_u = duudx + dvudy + dwudz

    # --- XY-DIFFUSION ONLY (no Z-diffusion) ---

    # d2u/dx2 - periodic
    d2u_dx2 = (u_ext_x[2:nx+2, 1:ny+1, 1:nz+1] -
               2.0 * u_ext_x[1:nx+1, 1:ny+1, 1:nz+1] +
               u_ext_x[0:nx, 1:ny+1, 1:nz+1]) * nu_dx2

    # d2u/dy2
    d2u_dy2 = (u[1:nx+1, 2:ny+2, 1:nz+1] -
               2.0 * u[1:nx+1, 1:ny+1, 1:nz+1] +
               u[1:nx+1, 0:ny, 1:nz+1]) * nu_dy2

    diffusion_xy_u = d2u_dx2 + d2u_dy2  # Note: NO d2u_dz2

    # Combine: RHS = diffusion_xy - advection
    rhs_u[1:nx+1, 1:ny+1, 1:nz+1] = diffusion_xy_u - advection_u

    # ==================================================================
    # V-COMPONENT: Fused advection + XY-diffusion
    # ==================================================================

    # --- ADVECTION ---
    # On ALL y-faces [1:ny+1] -- same reasoning as the u block, one axis over.
    v_ext_y = torch.cat([v, v[:, 1:2, :]], dim=1)

    # d(uv)/dx
    u_interp = 0.5 * (u[1:nx+1, 1:ny+1, 1:nz+1] + u[1:nx+1, 2:ny+2, 1:nz+1])
    v_interp_x = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] + v_ext_y[2:nx+2, 1:ny+1, 1:nz+1])
    uv_right = u_interp * v_interp_x
    u_interp = 0.5 * (u[0:nx, 1:ny+1, 1:nz+1] + u[0:nx, 2:ny+2, 1:nz+1])
    v_interp_x = 0.5 * (v_ext_y[0:nx, 1:ny+1, 1:nz+1] + v_ext_y[1:nx+1, 1:ny+1, 1:nz+1])
    uv_left = u_interp * v_interp_x
    duvdx = (uv_right - uv_left) * dx_inv

    # d(vv)/dy
    v_interp = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] + v_ext_y[1:nx+1, 2:ny+2, 1:nz+1])
    vv_top = v_interp * v_interp
    v_interp = 0.5 * (v_ext_y[1:nx+1, 0:ny, 1:nz+1] + v_ext_y[1:nx+1, 1:ny+1, 1:nz+1])
    vv_bottom = v_interp * v_interp
    dvvdy = (vv_top - vv_bottom) * dy_inv

    # d(wv)/dz
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz+1] + w[1:nx+1, 2:ny+2, 1:nz+1])
    v_interp_z = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] + v_ext_y[1:nx+1, 1:ny+1, 2:nz+2])
    wv_top = w_interp * v_interp_z
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz] + w[1:nx+1, 2:ny+2, 0:nz])
    v_interp_z = 0.5 * (v_ext_y[1:nx+1, 1:ny+1, 0:nz] + v_ext_y[1:nx+1, 1:ny+1, 1:nz+1])
    wv_bottom = w_interp * v_interp_z
    dz_avg = dz_f_inv[0, 0, 0:nz]
    dwvdz = (wv_top - wv_bottom) * dz_avg

    advection_v = duvdx + dvvdy + dwvdz

    # --- XY-DIFFUSION ONLY ---

    # d2v/dx2
    d2v_dx2 = (v[2:nx+2, 1:ny+1, 1:nz+1] -
               2.0 * v[1:nx+1, 1:ny+1, 1:nz+1] +
               v[0:nx, 1:ny+1, 1:nz+1]) * nu_dx2

    # d2v/dy2 - periodic
    d2v_dy2 = (v_ext_y[1:nx+1, 2:ny+2, 1:nz+1] -
               2.0 * v_ext_y[1:nx+1, 1:ny+1, 1:nz+1] +
               v_ext_y[1:nx+1, 0:ny, 1:nz+1]) * nu_dy2

    diffusion_xy_v = d2v_dx2 + d2v_dy2  # Note: NO d2v_dz2

    # Combine
    rhs_v[1:nx+1, 1:ny+1, 1:nz+1] = diffusion_xy_v - advection_v

    # ==================================================================
    # W-COMPONENT: Fused advection + XY-diffusion
    # ==================================================================

    # --- ADVECTION ---
    # d(uw)/dx
    u_interp = 0.5 * (u[1:nx+1, 1:ny+1, 1:nz] + u[1:nx+1, 1:ny+1, 2:nz+1])
    w_interp_x = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[2:nx+2, 1:ny+1, 1:nz])
    uw_right = u_interp * w_interp_x
    u_interp = 0.5 * (u[0:nx, 1:ny+1, 1:nz] + u[0:nx, 1:ny+1, 2:nz+1])
    w_interp_x = 0.5 * (w[0:nx, 1:ny+1, 1:nz] + w[1:nx+1, 1:ny+1, 1:nz])
    uw_left = u_interp * w_interp_x
    duwdx = (uw_right - uw_left) * dx_inv

    # d(vw)/dy
    v_interp = 0.5 * (v[1:nx+1, 1:ny+1, 1:nz] + v[1:nx+1, 1:ny+1, 2:nz+1])
    w_interp_y = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[1:nx+1, 2:ny+2, 1:nz])
    vw_top = v_interp * w_interp_y
    v_interp = 0.5 * (v[1:nx+1, 0:ny, 1:nz] + v[1:nx+1, 0:ny, 2:nz+1])
    w_interp_y = 0.5 * (w[1:nx+1, 0:ny, 1:nz] + w[1:nx+1, 1:ny+1, 1:nz])
    vw_bottom = v_interp * w_interp_y
    dvwdy = (vw_top - vw_bottom) * dy_inv

    # d(ww)/dz
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 1:nz] + w[1:nx+1, 1:ny+1, 2:nz+1])
    ww_top = w_interp * w_interp
    w_interp = 0.5 * (w[1:nx+1, 1:ny+1, 0:nz-1] + w[1:nx+1, 1:ny+1, 1:nz])
    ww_bottom = w_interp * w_interp
    dwwdz = (ww_top - ww_bottom) * idz_c[1:nz].view(1, 1, -1)

    advection_w = duwdx + dvwdy + dwwdz

    # --- XY-DIFFUSION ONLY ---

    # d2w/dx2
    d2w_dx2 = (w[2:nx+2, 1:ny+1, 1:nz] -
               2.0 * w[1:nx+1, 1:ny+1, 1:nz] +
               w[0:nx, 1:ny+1, 1:nz]) * nu_dx2

    # d2w/dy2
    d2w_dy2 = (w[1:nx+1, 2:ny+2, 1:nz] -
               2.0 * w[1:nx+1, 1:ny+1, 1:nz] +
               w[1:nx+1, 0:ny, 1:nz]) * nu_dy2

    diffusion_xy_w = d2w_dx2 + d2w_dy2  # Note: NO d2w_dz2

    # Combine
    rhs_w[1:nx+1, 1:ny+1, 1:nz] = diffusion_xy_w - advection_w

    return rhs_u, rhs_v, rhs_w


def compute_momentum_rhs_fused_imex(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor,
                                    nx: int, ny: int, nz: int, dx: float, dy: float,
                                    dz_c: torch.Tensor, dz_f: torch.Tensor, nu: float):
    """Advection + xy-diffusion of the IMEX scheme, see _momentum_rhs_imex.

    The reciprocal spacings are formed here, outside the compiled kernel: inside,
    Inductor fuses 1/dz into every element, and an fp64 division is a long
    instruction sequence at 1/64 rate on the GB10.
    """
    return _momentum_rhs_imex(u, v, w, nx, ny, nz, dx, dy, 1.0 / dz_c, 1.0 / dz_f, nu)


# ==============================================================================
# CFL COMPUTATION (GPU Optimization)
# ==============================================================================

@_jit.script
def compute_cfl_fused(
    u: torch.Tensor, v: torch.Tensor, w: torch.Tensor,
    nx: int, ny: int, nz: int,
    dx: float, dy: float,
    dz_f: torch.Tensor, dz_c: torch.Tensor
) -> float:
    """
    Fused CUDA kernel for CFL computation combining all velocity interpolations
    and max reduction into a single GPU kernel launch.

    Computes CFL number for staggered grid velocities:
    - X-direction: ux + vx + wx (velocities interpolated in x)
    - Y-direction: uy + vy + wy (velocities interpolated in y)
    - Z-direction: uz + vz + wz (velocities interpolated in z)

    Returns: Maximum CFL inverse (1/dti) across all cells and directions

    Performance: Reduces ~15 kernel launches to 1, saving memory bandwidth
    """
    # Precompute reciprocals
    dxi = 1.0 / dx
    dyi = 1.0 / dy
    dzfi = 1.0 / dz_f  # Shape: (nz,)
    dzci = 1.0 / dz_c  # Shape: (nz+1,)

    # ==================================================================
    # X-direction CFL: ux + vx + wx
    # ==================================================================
    # ux: u is at x-faces, directly use
    ux = torch.abs(u[1:nx+1, 1:ny+1, 1:nz+1])

    # vx: interpolate v in x (4-point average)
    vx = 0.25 * torch.abs(
        v[1:nx+1, 1:ny+1, 1:nz+1] + v[1:nx+1, 0:ny, 1:nz+1] +
        v[2:nx+2, 1:ny+1, 1:nz+1] + v[2:nx+2, 0:ny, 1:nz+1]
    )

    # wx: interpolate w in x and z (4-point average)
    wx = 0.25 * torch.abs(
        w[1:nx+1, 1:ny+1, 1:nz+1] + w[1:nx+1, 1:ny+1, 0:nz] +
        w[2:nx+2, 1:ny+1, 1:nz+1] + w[2:nx+2, 1:ny+1, 0:nz]
    )

    # CFL contribution in x-direction (element-wise)
    dtix = ux * dxi + vx * dyi + wx * dzfi[0:nz].view(1, 1, -1)

    # ==================================================================
    # Y-direction CFL: uy + vy + wy
    # ==================================================================
    # uy: interpolate u in y (4-point average)
    uy = 0.25 * torch.abs(
        u[1:nx+1, 1:ny+1, 1:nz+1] + u[1:nx+1, 2:ny+2, 1:nz+1] +
        u[0:nx, 2:ny+2, 1:nz+1] + u[0:nx, 1:ny+1, 1:nz+1]
    )

    # vy: v is at y-faces, directly use
    vy = torch.abs(v[1:nx+1, 1:ny+1, 1:nz+1])

    # wy: interpolate w in y and z (4-point average)
    wy = 0.25 * torch.abs(
        w[1:nx+1, 1:ny+1, 1:nz+1] + w[1:nx+1, 2:ny+2, 1:nz+1] +
        w[1:nx+1, 2:ny+2, 0:nz] + w[1:nx+1, 1:ny+1, 0:nz]
    )

    # CFL contribution in y-direction (element-wise)
    dtiy = uy * dxi + vy * dyi + wy * dzfi[0:nz].view(1, 1, -1)

    # ==================================================================
    # Z-direction CFL: uz + vz + wz
    # ==================================================================
    # uz: interpolate u in z (4-point average) - only nz-1 points
    uz = 0.25 * torch.abs(
        u[1:nx+1, 1:ny+1, 1:nz] + u[0:nx, 1:ny+1, 1:nz] +
        u[0:nx, 1:ny+1, 2:nz+1] + u[1:nx+1, 1:ny+1, 2:nz+1]
    )

    # vz: interpolate v in z (4-point average) - only nz-1 points
    vz = 0.25 * torch.abs(
        v[1:nx+1, 1:ny+1, 1:nz] + v[1:nx+1, 0:ny, 1:nz] +
        v[1:nx+1, 0:ny, 2:nz+1] + v[1:nx+1, 1:ny+1, 2:nz+1]
    )

    # wz: w is at z-faces, directly use - only nz-1 points
    wz = torch.abs(w[1:nx+1, 1:ny+1, 1:nz])

    # CFL contribution in z-direction (element-wise)
    dtiz = uz * dxi + vz * dyi + wz * dzci[1:nz].view(1, 1, -1)

    # ==================================================================
    # Final max reduction across all directions and cells
    # ==================================================================
    # Find maximum CFL across all three directions
    # Note: dtiz has one fewer z-point (nz-1 vs nz), so we need separate max
    max_dtix = torch.max(dtix)
    max_dtiy = torch.max(dtiy)
    max_dtiz = torch.max(dtiz)

    # Overall maximum
    dti = torch.max(torch.stack([max_dtix, max_dtiy, max_dtiz]))

    return dti.item()


# ==============================================================================
# OPTIONAL torch.compile (Inductor/Triton) — Layer 2 GPU speedup
# ==============================================================================
# On GB10 (sm_121) the legacy TorchScript fuser cannot NVRTC-compile, so this
# code runs with PYTORCH_JIT=0 (the @torch.jit.script decorators become
# passthroughs). Inductor/Triton DOES support sm_121 (via ptxas + driver), so we
# torch.compile the launch-bound hot functions — the vectorized CN + PCR diffusion
# solves and the fused momentum RHS — fusing many eager kernels into a few.
# Opt-in via TORCHANNEL_COMPILE=1 (needs CC=gcc so Inductor's host compiler isn't
# nvc, which rejects -Wno-psabi).
import os as _os

if _os.environ.get("TORCHANNEL_COMPILE", "0") == "1":
    _momentum_rhs_imex = torch.compile(_momentum_rhs_imex)
