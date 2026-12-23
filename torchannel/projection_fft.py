import torch

from torchannel import _jit

from torchannel.stencils import copy_
from torchannel.tridiag import sweep_, sweep_factors


def initialize_fft_solver(nx, ny, nz, dx, dy, dz_c, dz_f, top_wall_bc_type='dirichlet',
                          method='thomas', dtype=torch.float64):
    """
    Precompute wavenumbers and tridiagonal matrices for FFT-based Poisson solver.
    Returns a dictionary with precomputed data.

    Fully vectorized implementation - no Python loops.

    Args:
        nx, ny, nz: Grid dimensions
        dx, dy: Grid spacings in x, y
        dz_c, dz_f: Grid spacings in z (center and face)
        top_wall_bc_type: Boundary condition type at top wall
            - 'dirichlet': no-slip velocity BC (u=v=w=0) → Neumann pressure BC (∂p/∂z=0)
            - 'neumann': free-slip velocity BC (∂u/∂z=∂v/∂z=0, w=0) → Dirichlet pressure BC (p=0)
        method: how the wall-normal systems are solved, see solve_poisson_fft
            - 'thomas': tridiagonal sweep with the factors stored here
            - 'diagonal': product with the eigenvectors of the wall-normal operator
        dtype: precision of the 'diagonal' solve ('thomas' follows its right-hand side)
    
    Note on velocity-pressure BC coupling:
        The pressure BC is determined by the incompressibility constraint:
        - No-slip (u=v=w=0): Taking ∂/∂z of ∇·u=0 at wall gives ∂²w/∂z²=0, and since w=∂w/∂z=0,
          we get ∂p/∂z=0 (Neumann pressure BC)
        - Free-slip (∂u/∂z=∂v/∂z=0, w=0): Momentum equation at wall gives p=0 (Dirichlet pressure BC)
    """
    device = dz_c.device

    kx = torch.fft.fftfreq(nx, d=dx/(2*torch.pi), device=device)
    ky = torch.fft.rfftfreq(ny, d=dy/(2*torch.pi), device=device)

    # Use MODIFIED wavenumbers to match central finite difference scheme
    kx_mod = (2.0 / dx) * torch.sin(kx * dx / 2.0)
    ky_mod = (2.0 / dy) * torch.sin(ky * dy / 2.0)

    nkx = len(kx)
    nky = len(ky)  # This is ny//2 + 1

    # Vectorized: Create meshgrid of wavenumbers
    # Shape: (nkx, nky)
    kx_grid, ky_grid = torch.meshgrid(kx_mod, ky_mod, indexing='ij')
    k_horiz_sq = kx_grid**2 + ky_grid**2  # Shape: (nkx, nky)

    data = {'kx': kx, 'ky': ky, 'nx': nx, 'ny': ny, 'nz': nz, 'method': method,
            'top_wall_bc_type': top_wall_bc_type}
    if method == 'diagonal':
        data.update(_diagonal_tables(k_horiz_sq, dz_c, dz_f, dtype))
        data['workspace_p'] = torch.zeros(nx+2, ny+2, nz+2, device=device, dtype=dtype)
        return data
    if method != 'thomas':
        raise ValueError(f"Unknown Poisson method: {method!r} ('thomas' or 'diagonal')")

    # Vectorized tridiagonal matrix construction
    # Build coefficients for all z-levels at once
    # Shape: (nz,)
    dz_left = dz_c[:-1]   # dz_c[k] for k=0..nz-1
    dz_right = dz_c[1:]   # dz_c[k+1] for k=0..nz-1
    dz_avg = dz_f         # dz_f[k] for k=0..nz-1

    coeff_left = 1.0 / (dz_left * dz_avg)   # Shape: (nz,)
    coeff_right = 1.0 / (dz_right * dz_avg)  # Shape: (nz,)

    # Expand k_horiz_sq to include z dimension: (nkx, nky, nz)
    k_horiz_sq_3d = k_horiz_sq.unsqueeze(-1).expand(nkx, nky, nz)

    # Build tridiagonal diagonals
    # Lower diagonal: a[k] = coeff_left[k] for k > 0, else 0
    tri_a = torch.zeros(nkx, nky, nz, device=device)
    tri_a[:, :, 1:] = coeff_left[1:].view(1, 1, -1)

    # Upper diagonal: c[k] = coeff_right[k] for k < nz-1, else 0
    tri_c = torch.zeros(nkx, nky, nz, device=device)
    tri_c[:, :, :-1] = coeff_right[:-1].view(1, 1, -1)

    # Main diagonal: b[k] = -(coeff_left[k] + coeff_right[k] + k_horiz_sq)
    coeff_sum = coeff_left + coeff_right  # Shape: (nz,)
    tri_b = -(coeff_sum.view(1, 1, -1) + k_horiz_sq_3d)  # Shape: (nkx, nky, nz)

    # Apply boundary conditions at walls
    # Bottom wall: always Neumann pressure BC (no-slip velocity → ∂p/∂z = 0)
    # Costa's approach: modify stencil for ghost cell BC
    tri_b[:, :, 0] += coeff_left[0]

    # Top wall:
    # Always use Neumann pressure BC (∂p/∂z = 0) for rigid walls (w=0).
    # This applies to both 'dirichlet' (no-slip) and 'neumann' (free-slip) velocity BCs.
    #
    # Physical reasoning:
    # For a rigid wall (w=0), the wall-normal momentum equation reduces to ∂p/∂z ≈ 0 
    # (assuming viscous terms are small/zero at the wall).
    # The previous assumption of Dirichlet pressure (p=0) for free-slip is typically for 
    # free surfaces, not rigid lids. Using p=0 with w=0 leads to uncorrectable divergence 
    # at the boundary cell because the boundary velocity is fixed.
    tri_b[:, :, -1] += coeff_right[-1]

    # The (kx=0, ky=0) mode is singular with Neumann pressure BCs at both
    # walls (pressure is defined only up to a constant): its last Thomas
    # pivot is pure roundoff and on some grids lands on exactly zero, giving
    # Inf/NaN that the inverse FFT spreads over the whole field. Pin the
    # mode by replacing its first row with the identity (tri_a[0,0,0] is
    # already 0). The remaining rows form a nonsingular chain, and RHS
    # compatibility (zero-mean divergence) makes the dropped equation
    # redundant up to rounding.
    tri_b[0, 0, 0] = 1.0
    tri_c[0, 0, 0] = 0.0

    # Pre-allocate workspace for pressure field (GPU optimization)
    # Reusing this workspace avoids repeated allocations every timestep
    workspace_p = torch.zeros(nx+2, ny+2, nz+2, device=device)

    data.update(tri_a=tri_a, tri_b=tri_b, tri_c=tri_c, workspace_p=workspace_p)
    # Factors along z: the solve runs in place on the transformed field, without
    # transposing it (tridiag.sweep_).
    # The lower diagonal is the same for every mode.
    #
    # The modes are laid out (nx//2+1, ny, nz): real-to-complex along x, then complex
    # along y, as two 1-D transforms (see solve_poisson_fft); the factors follow.
    kxr = (2.0 / dx) * torch.sin(torch.fft.rfftfreq(nx, d=dx/(2*torch.pi), device=device) * dx / 2.0)
    kyc = (2.0 / dy) * torch.sin(torch.fft.fftfreq(ny, d=dy/(2*torch.pi), device=device) * dy / 2.0)
    kh2 = (kxr.view(-1, 1)**2 + kyc.view(1, -1)**2).unsqueeze(-1)       # (nx//2+1, ny, 1)
    b_z = -coeff_sum.clone()                              # the z part, Neumann rows as above
    b_z[0] += coeff_left[0]
    b_z[-1] += coeff_right[-1]
    b_xy = b_z.view(1, 1, -1) - kh2
    c_xy = tri_c[1, 0].expand_as(b_xy).clone()            # any unpinned mode's row
    b_xy[0, 0, 0] = 1.0                                   # pin the (0, 0) mode, as above
    c_xy[0, 0, 0] = 0.0
    ip, up = sweep_factors(tri_a[0, 0].expand_as(b_xy), b_xy, c_xy)
    # In memory like the modes: the last transform leaves y contiguous, then x, then z.
    like_modes = lambda t: t.permute(2, 0, 1).contiguous().permute(1, 2, 0)
    data.update(lower=tri_a[0, 0].contiguous(), ip=like_modes(ip), up=like_modes(up))
    return data


def _diagonal_tables(k_horiz_sq, dz_c, dz_f, dtype):
    """Eigen-decomposition of the wall-normal operator with Neumann walls.

    On any grid d2/dz2 = M^-1 K, with M = diag(dz_f) and K symmetric, so
    M^-1/2 K M^-1/2 = Q diag(lam) Q^T and the Poisson equation becomes one division
    per mode. Everything is built in float64 on the CPU and only then cast.
    """
    dev = dz_f.device
    dzf, g = dz_f.double().cpu(), 1.0 / dz_c.double().cpu()[1:-1]
    K = torch.diag(g, 1) + torch.diag(g, -1)
    K -= torch.diag(K.sum(dim=1))
    m = dzf.sqrt()
    lam, Q = torch.linalg.eigh(K / m / m[:, None])
    null = int(lam.abs().argmin())                  # the constant: pressure is
    den = lam - k_horiz_sq.double().cpu()[..., None]   # defined up to one
    den[0, 0, null] = 1.0
    inverse = 1.0 / den
    inverse[0, 0, null] = 0.0
    inverse = inverse.permute(2, 0, 1)              # z first
    to = lambda t: t.contiguous().to(device=dev, dtype=dtype)
    return {'to_modes': to((Q * m[:, None]).T), 'from_modes': to((Q / m[:, None]).T),
            'inverse': to(inverse)}


def solve_poisson_fft(div, fft_data):
    """
    Solve Poisson equation using precomputed FFT data.
    Periodic BC in x,y. Pressure BC in z depends on velocity BC type.

    The wall-normal systems are solved by 'thomas' or 'diagonal', as chosen in
    initialize_fft_solver. The two differ by a constant, which has no effect.

    Returns p with ghost cells.
    """
    nx = fft_data['nx']
    ny = fft_data['ny']
    nz = fft_data['nz']

    if fft_data['method'] == 'diagonal':
        # Two products with a dense nz x nz matrix around the FFTs. No sequential
        # sweep, and each mode is one division, so it stays accurate in float32
        # where the tridiagonal operator is ill-conditioned (low wavenumbers).
        modes = fft_data['to_modes'] @ div.reshape(-1, nz).T      # z first from here
        modes = torch.fft.rfft2(modes.reshape(nz, nx, ny)) * fft_data['inverse']
        modes = torch.fft.irfft2(modes, s=(nx, ny))
        p_interior = (modes.reshape(nz, -1).T @ fft_data['from_modes']).reshape(nx, ny, nz)
    else:
        # Transforms in x, y on the field as it is (nx, ny, nz), complex modes
        # (nx//2+1, ny, nz); the z systems are solved in place. Each transform leaves
        # its own direction contiguous in memory: y in the modes, x in the result.
        # Two 1-D transforms, real-to-complex along x first: 55 ms in fp64 at
        # 576 x 432 x 230 on the GB10, against 75 for rfft2 in either order.
        p_hat = torch.fft.fft(torch.fft.rfft(div, dim=0), dim=1)
        sweep_(p_hat, fft_data['lower'], fft_data['ip'], fft_data['up'])
        p_interior = torch.fft.irfft(torch.fft.ifft(p_hat, dim=1), n=nx, dim=0)

    # Use preallocated workspace (GPU optimization - avoids allocation every timestep)
    # Every entry is rewritten below, the ghosts from the interior: no zero_() needed.
    p = fft_data['workspace_p']

    # Fill interior: from x contiguous to z contiguous, so a transpose
    copy_(p_interior, p[1:nx+1, 1:ny+1, 1:nz+1])

    # Periodic BC in x (plain slices, not list-fancy-indexing: the latter builds
    # host index tensors, which break CUDA-graph capture of this solve).
    p[0] = p[nx]
    p[nx+1] = p[1]

    # Periodic BC in y
    p[:, 0] = p[:, ny]
    p[:, ny+1] = p[:, 1]

    # Pressure BC in z-direction: depends on velocity BC type
    # Bottom wall: always Neumann (∂p/∂z = 0)
    p[:, :, 0] = p[:, :, 1]
    
    # Top wall ghost cell
    # Always Neumann pressure BC (∂p/∂z = 0) → p[nz+1] = p[nz]
    p[:, :, nz+1] = p[:, :, nz]

    return p


@_jit.script
def solve_tridiagonal(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
                     d: torch.Tensor) -> torch.Tensor:
    """
    Solve batched tridiagonal systems using Thomas algorithm (vectorized).
    JIT-compiled for GPU performance.

    Args:
        a: Lower diagonal (batch, n)
        b: Main diagonal (batch, n)
        c: Upper diagonal (batch, n)
        d: RHS (batch, n)

    Returns:
        x: Solution (batch, n)
    """
    # Dimensions
    batch_size, n = d.shape

    # Get device/dtype
    device = d.device
    dtype = d.dtype

    # Allocate temporaries
    c_prime = torch.zeros((batch_size, n), dtype=dtype, device=device)
    d_prime = torch.zeros((batch_size, n), dtype=dtype, device=device)
    x = torch.zeros((batch_size, n), dtype=dtype, device=device)

    # Forward sweep
    # i = 0
    c_prime[:, 0] = c[:, 0] / b[:, 0]
    d_prime[:, 0] = d[:, 0] / b[:, 0]

    for i in range(1, n):
        denom = b[:, i] - a[:, i] * c_prime[:, i-1]
        # Avoid division by zero if any denom is 0 (unlikely for Poisson)
        # For now assume well-posed

        if i < n - 1:
            c_prime[:, i] = c[:, i] / denom

        d_prime[:, i] = (d[:, i] - a[:, i] * d_prime[:, i-1]) / denom

    # Back substitution
    x[:, n-1] = d_prime[:, n-1]
    for i in range(n-2, -1, -1):
        x[:, i] = d_prime[:, i] - c_prime[:, i] * x[:, i+1]

    return x
