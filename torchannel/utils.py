import math
import os
import numpy as np

import torch

from torchannel import _jit

# matplotlib is imported lazily inside the plotting helpers below, NOT at module
# scope. utils is on the core import path (solver -> utils), so a top-level
# import here made matplotlib a hard requirement for running a simulation --
# contradicting pyproject, where it lives in the optional [plot] extra. A
# minimal `pip install -e .` could not even import the solver.

def grid_gamma(config, default=None):
    """The clustering of the symmetric and bottom grids: `domain.gamma`. `flow.gamma` is
    where it used to be and is still read; given in both places it is an error, because
    one of the two would be ignored."""
    domain, flow = config.get('domain') or {}, config.get('flow') or {}
    if 'gamma' in domain and 'gamma' in flow:
        raise ValueError("gamma is given in both domain and flow: keep domain.gamma")
    if 'gamma' in domain:
        return domain['gamma']
    if 'gamma' in flow:
        return flow['gamma']
    if default is None:
        raise KeyError("domain.gamma is required for this stretching type")
    return default


def generate_grid(gamma, nz, Lz, device='cpu', stretching_type='symmetric'):
    """
    Generate stretched grid in z-direction using hyperbolic tangent stretching.

    Args:
        gamma: Stretching parameter (higher = more clustering)
        nz: Number of cells in z-direction
        Lz: Domain height
        device: Device for tensor allocation
        stretching_type: 'symmetric' (cluster at both walls) 'bottom' (cluster at bottom only) or 'uniform'

    Returns:
        z_f: Face coordinates (nz+1 points)
        z_c: Cell center coordinates (nz+2 points, includes ghost cells)
        dz_f: Face spacing (nz points)
        dz_c: Center spacing (nz+1 points)
    """
    k = torch.linspace(0, nz, nz+1, device=device)

    if stretching_type == 'bottom':
        # One-sided stretching: cluster near bottom wall only
        # Maps k ∈ [0, nz] → xi ∈ [0, 1] → z_f ∈ [0, Lz]
        # Fine spacing at z=0, coarse spacing at z=Lz
        xi = k / nz
        gamma_tensor = torch.tensor(gamma, device=device)
        z_f = Lz * (1.0 - torch.tanh(gamma * (1.0 - xi)) / torch.tanh(gamma_tensor))
    elif stretching_type == 'uniform':
        z_f = Lz * k / nz
    else:  # 'symmetric' (default)
        # Two-sided stretching: cluster near both walls
        # Maps k ∈ [0, nz] → xi ∈ [-1, 1] → z_f ∈ [0, Lz]
        xi = (2 * k / nz) - 1
        z_f = 0.5 * Lz * (1 + torch.tanh(gamma*xi)/torch.tanh(torch.tensor(gamma, device=device)))

    z_c_inn = 0.5 * (z_f[:-1] + z_f[1:])
    z_c = torch.cat([torch.tensor([-z_c_inn[0]], device=device), z_c_inn,
                     torch.tensor([2*z_f[-1] -z_c_inn[-1]], device=device)])

    # Original definitions (names are confusing but match operators.py expectations!)
    dz_f = z_f[1:] - z_f[:-1]  # Length nz
    dz_c = z_c[1:] - z_c[:-1]  # Length nz+1

    return z_f, z_c, dz_f, dz_c

def _match_first_spacing(H, n, target):
    """gamma for which a one-sided tanh grid of n cells over H starts with `target`.

    The first spacing decreases monotonically with gamma, so bisection is safe.
    """
    def first_spacing(g):
        return H * (1.0 - math.tanh(g * (1.0 - 1.0/n)) / math.tanh(g))

    g_lo, g_hi = 1e-3, 20.0
    if first_spacing(g_lo) < target:
        raise ValueError(
            f"Cannot match dz={target:.3e} at the transition: even gamma->0 gives "
            f"{first_spacing(g_lo):.3e}. The stretched region has more cells than a "
            f"uniform grid would need.")
    for _ in range(100):
        g_mid = 0.5 * (g_lo + g_hi)
        if first_spacing(g_mid) > target:
            g_lo = g_mid
        else:
            g_hi = g_mid
    return 0.5 * (g_lo + g_hi)


def _two_sided_tanh(L, n, d0, d1):
    """Faces of a full tanh grid of n cells over [0, L], first cell d0, last d1.

    Vinokur's two-sided form: u = (1 + tanh(delta (xi - 1/2)) / tanh(delta / 2)) / 2
    clusters at both ends alike, and s = u / (A + (1 - A) u) tilts it, so the end
    spacings can differ (their ratio is close to A^2). A and delta are solved for
    so both end spacings are exact. float64 numpy; returns n + 1 faces.
    """
    xi = np.arange(n + 1) / n

    def faces(A, delta):
        u = 0.5 * (1.0 + np.tanh(delta * (xi - 0.5)) / np.tanh(0.5 * delta))
        return L * u / (A + (1.0 - A) * u)

    def bisect(f, lo, hi):              # f(lo) < 0 < f(hi), in log space
        lo, hi = math.log(lo), math.log(hi)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if f(math.exp(mid)) < 0:
                lo = mid
            else:
                hi = mid
        return math.exp(0.5 * (lo + hi))

    def A_for(delta):                   # last/first spacing grows with A
        def g(A):
            z = faces(A, delta)
            return math.log((z[-1] - z[-2]) / (z[1] - z[0])) - math.log(d1 / d0)
        return bisect(g, 1e-4, 1e4)

    def first(delta):
        z = faces(A_for(delta), delta)
        return math.log((z[1] - z[0]) / d0)    # falls as delta clusters harder

    if first(1e-3) < 0:
        raise ValueError(f"dz_bed={d0:.3e}, dz_tip={d1:.3e} need fewer than {n} cells "
                         f"over {L}: even a nearly uniform grid is finer at both ends.")
    delta = bisect(lambda d: -first(d), 1e-3, 50.0)
    return faces(A_for(delta), delta)


def max_neighbour_ratio(dz_f):
    """Largest ratio between the heights of two neighbouring cells (>= 1)."""
    r = dz_f[1:] / dz_f[:-1]
    return torch.maximum(r, 1.0 / r).max().item()


def generate_hybrid_grid(nz_uniform, nz_stretched, z_transition, Lz, gamma, device='cpu'):
    """
    Generate hybrid grid: uniform [0, z_transition] + stretched [z_transition, Lz].
    Designed for canopy simulations with uniform grid in canopy region and
    stretched grid above for efficient boundary layer resolution.

    Args:
        nz_uniform: Number of cells in uniform region [0, z_transition]
        nz_stretched: Number of cells in stretched region [z_transition, Lz]
        z_transition: Height of transition (typically canopy height)
        Lz: Total domain height
        gamma: Stretching parameter for upper region (higher = more clustering at bottom),
            or 'auto' to continue the uniform spacing smoothly (recommended)
        device: Device for tensor allocation

    Returns:
        z_f: Face coordinates (nz_uniform + nz_stretched + 1 points)
        z_c: Cell center coordinates (nz_uniform + nz_stretched + 2 points, includes ghost cells)
        dz_f: Face spacing (nz_uniform + nz_stretched points)
        dz_c: Center spacing (nz_uniform + nz_stretched + 1 points)
    """
    # Region 1: Uniform grid [0, z_transition]
    dz_uniform = z_transition / nz_uniform
    z_f_uniform = torch.linspace(0, z_transition, nz_uniform + 1, device=device)

    # Region 2: Stretched grid [z_transition, Lz] with one-sided stretching
    # Use one-sided stretching: fine at z=z_transition, coarse at z=Lz
    H_stretched = Lz - z_transition
    if gamma == 'auto':
        gamma = _match_first_spacing(H_stretched, nz_stretched, dz_uniform)
    k = torch.linspace(0, nz_stretched, nz_stretched + 1, device=device)
    xi = k / nz_stretched  # ξ ∈ [0, 1]

    # One-sided tanh stretching: fine at ξ=0 (bottom), coarse at ξ=1 (top)
    gamma_tensor = torch.tensor(gamma, device=device)
    z_stretched_local = H_stretched * (1.0 - torch.tanh(gamma * (1.0 - xi)) / torch.tanh(gamma_tensor))

    # Concatenate grids (skip first point of stretched to avoid duplicate at transition)
    z_f = torch.cat([z_f_uniform, z_transition + z_stretched_local[1:]])

    # Compute cell centers and spacings (same procedure as generate_grid)
    z_c_inn = 0.5 * (z_f[:-1] + z_f[1:])
    z_c = torch.cat([torch.tensor([-z_c_inn[0]], device=device), z_c_inn,
                     torch.tensor([2*z_f[-1] - z_c_inn[-1]], device=device)])

    dz_f = z_f[1:] - z_f[:-1]  # Length: nz_uniform + nz_stretched
    dz_c = z_c[1:] - z_c[:-1]  # Length: nz_uniform + nz_stretched + 1

    # Validate C1 continuity at transition
    idx_transition = nz_uniform
    dz_before = dz_f[idx_transition - 1].item()
    dz_after = dz_f[idx_transition].item()
    discontinuity = abs(dz_after - dz_before) / dz_before

    if discontinuity > 0.01:  # > 1% discontinuity
        print(f"WARNING: C1 discontinuity at z={z_transition:.4f}: ", flush=True)
        print(f"  dz before = {dz_before:.6e}", flush=True)
        print(f"  dz after  = {dz_after:.6e}", flush=True)
        print(f"  Relative jump = {discontinuity*100:.2f}%", flush=True)
        print(f"  Consider adjusting gamma (current: {gamma:.3f})", flush=True)
    else:
        print(f"Hybrid grid C1 continuity check: {discontinuity*100:.3f}% (OK), "
              f"gamma = {gamma:.4f}, largest spacing {dz_f.max().item():.4g}", flush=True)

    # Validate monotonicity
    if torch.any(dz_f <= 0):
        raise ValueError("Non-positive cell spacing detected in hybrid grid!")
    if torch.any(z_f[1:] <= z_f[:-1]):
        raise ValueError("Non-monotonic grid detected!")

    return z_f, z_c, dz_f, dz_c

def generate_double_stretched_grid(nz_canopy, nz_outer, z_transition, Lz,
                                   gamma_canopy, gamma_outer, device='cpu',
                                   dz_bed=None, dz_tip=None):
    """
    Generate double-stretched grid for canopy flows: tanh clustering at BOTH
    the canopy bed (z=0) and the filament tips (z=z_transition), where the
    highest shear is expected, plus one-sided stretching above the canopy
    (fine at the tips, coarse at the top boundary).

    Follows Monti et al. (2022): "two tangent-hyperbolic functions that
    concentrate the nodes ... at the edge of the canopy layer and close to
    the solid wall".

    Args:
        nz_canopy: Number of cells in canopy region [0, z_transition]
        nz_outer: Number of cells in outer region [z_transition, Lz]
        z_transition: Canopy height h
        Lz: Total domain height
        gamma_canopy: Stretching parameter inside the canopy (symmetric tanh,
                      higher = stronger clustering at bed and tips). Ignored
                      when dz_bed and dz_tip are given.
        gamma_outer: Stretching parameter above the canopy (one-sided tanh,
                     higher = stronger clustering at the tips), or 'auto' to
                     solve for C1 continuity at the transition (recommended)
        device: Device for tensor allocation
        dz_bed, dz_tip: Heights of the first cell at the bed and of the last
                     cell below the tips. Given together, the canopy is a
                     two-sided tanh with these exact end spacings: the bed and
                     the tips have very different u_tau, so one gamma for both
                     ends over-resolves the bed (Monti: u_tau,bed ~ u_tau,tip/4).

    Returns:
        z_f: Face coordinates (nz_canopy + nz_outer + 1 points)
        z_c: Cell center coordinates (nz_canopy + nz_outer + 2 points, includes ghost cells)
        dz_f: Face spacing (nz_canopy + nz_outer points)
        dz_c: Center spacing (nz_canopy + nz_outer + 1 points)
    """
    # Region 1: canopy [0, z_transition], full tanh (cluster at both ends)
    if (dz_bed is None) != (dz_tip is None):
        raise ValueError("Give dz_bed and dz_tip together, or neither (then gamma_canopy).")
    if dz_bed is not None:
        z_f_canopy = torch.tensor(_two_sided_tanh(z_transition, nz_canopy, dz_bed, dz_tip),
                                  dtype=torch.float64, device=device)
        gamma_canopy = f"two-sided (dz_bed={dz_bed:.3e}, dz_tip={dz_tip:.3e})"
    else:
        k_c = torch.linspace(0, nz_canopy, nz_canopy + 1, device=device)
        xi_c = (2 * k_c / nz_canopy) - 1  # xi ∈ [-1, 1]
        gamma_c = torch.tensor(gamma_canopy, device=device)
        z_f_canopy = 0.5 * z_transition * (1 + torch.tanh(gamma_c * xi_c) / torch.tanh(gamma_c))

    # Region 2: outer [z_transition, Lz], one-sided tanh (fine at tips, coarse at top)
    H_outer = Lz - z_transition
    k_o = torch.linspace(0, nz_outer, nz_outer + 1, device=device)
    xi_o = k_o / nz_outer  # xi ∈ [0, 1]

    if gamma_outer == 'auto':
        # C1 continuity: first outer spacing = last canopy spacing
        gamma_outer = _match_first_spacing(
            H_outer, nz_outer, (z_f_canopy[-1] - z_f_canopy[-2]).item())
        print(f"  gamma_outer='auto' resolved to {gamma_outer:.6f}", flush=True)

    gamma_o = torch.tensor(gamma_outer, device=device)
    z_f_outer = H_outer * (1.0 - torch.tanh(gamma_o * (1.0 - xi_o)) / torch.tanh(gamma_o))

    # Concatenate (skip duplicate face at the transition)
    z_f = torch.cat([z_f_canopy, z_transition + z_f_outer[1:]])

    # Cell centers and spacings (same procedure as generate_grid)
    z_c_inn = 0.5 * (z_f[:-1] + z_f[1:])
    z_c = torch.cat([torch.tensor([-z_c_inn[0]], device=device), z_c_inn,
                     torch.tensor([2*z_f[-1] - z_c_inn[-1]], device=device)])

    dz_f = z_f[1:] - z_f[:-1]  # Length nz_canopy + nz_outer
    dz_c = z_c[1:] - z_c[:-1]  # Length nz_canopy + nz_outer + 1

    # Diagnostics: spacings at the shear-critical locations
    dz_bed = dz_f[0].item()
    dz_tip_below = dz_f[nz_canopy - 1].item()
    dz_tip_above = dz_f[nz_canopy].item()
    dz_max_canopy = dz_f[:nz_canopy].max().item()
    dz_max_outer = dz_f[nz_canopy:].max().item()
    print("Double-stretched grid:", flush=True)
    print(f"  Canopy [0, {z_transition}]: nz={nz_canopy}, gamma={gamma_canopy}, "
          f"dz_bed={dz_bed:.3e}, dz_tip={dz_tip_below:.3e}, dz_max={dz_max_canopy:.3e}", flush=True)
    print(f"  Outer  [{z_transition}, {Lz}]: nz={nz_outer}, gamma={gamma_outer}, "
          f"dz_tip={dz_tip_above:.3e}, dz_max={dz_max_outer:.3e}", flush=True)

    # C1 continuity check at the transition (same criterion as hybrid grid)
    discontinuity = abs(dz_tip_above - dz_tip_below) / dz_tip_below
    if discontinuity > 0.01:
        print(f"WARNING: C1 discontinuity at z={z_transition:.4f}:", flush=True)
        print(f"  dz below = {dz_tip_below:.6e}", flush=True)
        print(f"  dz above = {dz_tip_above:.6e}", flush=True)
        print(f"  Relative jump = {discontinuity*100:.2f}%", flush=True)
        print("  Consider adjusting gamma_canopy/gamma_outer", flush=True)
    else:
        print(f"  C1 continuity at z={z_transition}: {discontinuity*100:.3f}% (OK)", flush=True)

    if torch.any(dz_f <= 0):
        raise ValueError("Non-positive cell spacing detected in double-stretched grid!")
    if torch.any(z_f[1:] <= z_f[:-1]):
        raise ValueError("Non-monotonic grid detected!")

    return z_f, z_c, dz_f, dz_c

def save_grid_csv(z_f, z_c, dz_f, dz_c, nz, results_folder):
    import csv


    max_len = max(len(z_f), len(z_c), len(dz_f), len(dz_c))

    # Pad tensors to same length with NaN, ensuring all on same device
    device = z_f.device
    z_f_padded = torch.cat([z_f, torch.full((max_len - len(z_f),), float('nan'), device=device)])
    z_c_padded = torch.cat([z_c, torch.full((max_len - len(z_c),), float('nan'), device=device)])
    dz_f_padded = torch.cat([dz_f, torch.full((max_len - len(dz_f),), float('nan'), device=device)])
    dz_c_padded = torch.cat([dz_c, torch.full((max_len - len(dz_c),), float('nan'), device=device)])

    # Convert to CPU numpy arrays
    z_f_np = z_f_padded.cpu().numpy()
    z_c_np = z_c_padded.cpu().numpy()
    dz_f_np = dz_f_padded.cpu().numpy()
    dz_c_np = dz_c_padded.cpu().numpy()

    filepath = os.path.join(results_folder, 'grid.csv')
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['z_f', 'z_c', 'dz_f', 'dz_c'])
        for i in range(max_len):
            writer.writerow([z_f_np[i], z_c_np[i], dz_f_np[i], dz_c_np[i]])

def _save_line_plot(filepath, curves, xlabel, ylabel, title):
    """Write a simple line plot to a file.

    Uses Figure directly, not pyplot: pyplot connects to the display when $DISPLAY is
    set, and a stale SSH-forwarded one hangs the run at startup without a message.
    """
    from matplotlib.figure import Figure
    fig = Figure()
    ax = fig.subplots()
    for x, y, style, label in curves:
        ax.plot(x, y, style, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(curves) > 1:
        ax.legend()
    ax.grid()
    fig.savefig(filepath)

def plot_grid(z_f, z_c, results_folder):
    _save_line_plot(os.path.join(results_folder, 'grid.png'),
                    [(range(len(z_f)), z_f.cpu().numpy(), 'o-', 'z_f (faces)'),
                     (range(len(z_c)), z_c.cpu().numpy(), 'x-', 'z_c (centers)')],
                    'Index', 'z', 'Grid points in z')

def plot_profile(data, coord, data_label, coord_label, title, filename, results_folder):
    _save_line_plot(os.path.join(results_folder, filename),
                    [(data.cpu().numpy(), coord.cpu().numpy(), '-', None)],
                    data_label, coord_label, title)

def compute_u_tau(u, z_c, nu, top_wall_bc_type='dirichlet'):
    """
    Compute friction velocity u_tau from wall shear stress.
    Uses one-sided difference to approximate du/dz at the wall.
    
    Args:
        u: Velocity field (u component)
        z_c: Cell center coordinates
        nu: Kinematic viscosity
        top_wall_bc_type: 'dirichlet' (no-slip) or 'neumann' (free-slip)
    """
    # float64 accumulator: the field may be float32 under compute.precision,
    # and u_tau feeds diagnostics and the statistics normalisation. On a float64
    # field this is the same computation, so float64 runs are unaffected.
    u_mean_bot = torch.mean(u[:-1, :, 1], dtype=torch.float64)    # as ever: without the plane nx+1
    dist = z_c[1]

    # Wall shear stress: tau_wall = nu * du/dz at wall
    # Approximate: du/dz ≈ u[1] / dist (since u[0]=0 at wall by no-slip BC)
    tau_bot = nu * u_mean_bot / dist
    u_tau_bot = torch.sqrt(torch.abs(tau_bot))

    if top_wall_bc_type == 'neumann':
        # Free-slip top wall: shear stress is zero at top.
        # Use only bottom wall for u_tau
        return u_tau_bot
    else:
        # No-slip top wall: average of bottom and top.
        # The top wall needs its OWN distance to the first interior centre.
        # z_c is ghosted with z_c[-1] = 2*Lz - z_c[-2], so Lz - z_c[-2] is
        # (z_c[-1] - z_c[-2])/2. Using the bottom spacing here is exact only on
        # a symmetric grid; on 'bottom'/'double' stretching the two differ by
        # orders of magnitude.
        u_mean_top = torch.mean(u[:-1, :, -2], dtype=torch.float64)
        dist_top = 0.5 * (z_c[-1] - z_c[-2])
        tau_top = nu * u_mean_top / dist_top
        u_tau_top = torch.sqrt(torch.abs(tau_top))
        return 0.5*(u_tau_bot + u_tau_top)


@_jit.script
def compute_bulk_velocity(u: torch.Tensor, cell_vol: torch.Tensor,
                         total_volume: float) -> torch.Tensor:
    """
    Compute bulk (volume-averaged) velocity for staggered grid.

    Uses u-values at cell right faces (u[1:nx+1]) which is consistent
    with how forcing is applied to u[1:nx+1, 1:ny+1, 1:nz+1].

    For periodic BC in x, this gives the correct volume average since
    the u-faces correspond to the cell volumes in cell_vol.
    JIT-compiled for GPU performance.
    """
    nx, ny, nz = cell_vol.shape
    u_int = u[1:nx+1, 1:ny+1, 1:nz+1]

    if u_int.dtype == cell_vol.dtype:
        # Unchanged path (all-float64 runs stay bit-for-bit identical).
        u_bulk = torch.sum(u_int * cell_vol) / total_volume
    else:
        # Reduced-precision fields with float64 metrics. Multiplying directly
        # would promote to float64 and materialise a full-size temporary --
        # ~850 MB at production resolution -- purely to throw it away in a sum.
        #
        # Reduce over x and y FIRST, in the field's own dtype, then widen the
        # resulting (nz,) column and weight it by the per-cell volume.
        # cell_vol is uniform in x and y by construction.
        #
        # Note: passing dtype=torch.float64 to the reduction does NOT avoid the
        # temporary -- measured, PyTorch upcasts the operand before reducing
        # (12 MiB peak for a 4 MiB field). The x-y reduction is a tree reduction
        # over ~1e4-1e5 elements, accurate to ~1e-7 relative in float32, which is
        # far below the sampling noise this value is compared against; the
        # subsequent volume weighting and sum are exact in float64.
        col = torch.sum(u_int, dim=[0, 1])
        vol = cell_vol[0, 0, :].to(torch.float64)
        u_bulk = torch.sum(col.to(torch.float64) * vol) / total_volume
    return u_bulk


def _divergence(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, nx: int, ny: int, nz: int,
                idx: float, idy: float, idz_f: torch.Tensor) -> torch.Tensor:
    return ((u[1:nx+1, 1:ny+1, 1:nz+1] - u[0:nx, 1:ny+1, 1:nz+1]) * idx
            + (v[1:nx+1, 1:ny+1, 1:nz+1] - v[1:nx+1, 0:ny, 1:nz+1]) * idy
            + (w[1:nx+1, 1:ny+1, 1:nz+1] - w[1:nx+1, 1:ny+1, 0:nz]) * idz_f[0:nz].view(1, 1, -1))


def compute_divergence(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor,
                       nx: int, ny: int, nz: int,
                       dx: float, dy: float, dz_f: torch.Tensor) -> torch.Tensor:
    """Divergence of the velocity on the staggered grid, at the cell centres.

    The reciprocal spacings are formed here, outside the compiled kernel (fp64
    division is slow on the GB10, see operators.compute_momentum_rhs_fused_imex).
    """
    return _divergence(u, v, w, nx, ny, nz, 1.0 / dx, 1.0 / dy, 1.0 / dz_f)


if os.environ.get("TORCHANNEL_COMPILE", "0") == "1":
    _divergence = torch.compile(_divergence)

def save_flow_slices(u, v, w, z_c, Lx, Ly, results_folder, step_name):
    """
    Save xy, xz, and yz slices of the velocity field with physical coordinates.
    Silent - no print output.
    """
    from matplotlib.figure import Figure  # not pyplot, see _save_line_plot
    nx, ny, nz = u.shape[0]-2, u.shape[1]-2, w.shape[2]
    
    # Mid-plane indices
    ix = nx // 2
    iy = ny // 2
    iz = nz // 2
    
    # XY slice at z_mid
    u_xy = u[0:nx+1, 1:ny+1, iz+1].cpu().numpy().T
    v_xy = v[1:nx+1, 1:ny+1, iz+1].cpu().numpy().T
    w_xy = w[1:nx+1, 1:ny+1, iz].cpu().numpy().T
    z_mid = z_c[iz+1].item()
    
    # XZ slice at y_mid
    u_xz = u[0:nx+1, iy+1, 1:nz+1].cpu().numpy().T
    v_xz = v[1:nx+1, iy, 1:nz+1].cpu().numpy().T
    w_xz = w[1:nx+1, iy+1, 1:nz].cpu().numpy().T
    y_mid = iy * Ly / ny
    
    # YZ slice at x_mid  
    u_yz = u[ix+1, 1:ny+1, 1:nz+1].cpu().numpy().T
    v_yz = v[ix+1, 1:ny+1, 1:nz+1].cpu().numpy().T
    w_yz = w[ix+1, 1:ny+1, 1:nz].cpu().numpy().T
    x_mid = ix * Lx / nx
    
    # Get z coordinates for plotting
    z_plot_u = z_c[1:nz+1].cpu().numpy()  # For u,v (nz points)
    z_plot_w = z_c[1:nz].cpu().numpy()     # For w (nz-1 points)
    
    # Create x and y coordinates
    x_plot_u = torch.linspace(0, Lx, nx+1).cpu().numpy()
    x_plot_v = torch.linspace(0, Lx, nx).cpu().numpy()
    y_plot = torch.linspace(0, Ly, ny).cpu().numpy()
    
    # Create figure with 3x3 subplots
    fig = Figure(figsize=(15, 12))
    axes = fig.subplots(3, 3)
    
    # XY slices (row 0)
    cf = axes[0, 0].contourf(x_plot_u, y_plot, u_xy, levels=20, cmap='RdBu_r')
    axes[0, 0].set_title(f'u (XY, z={z_mid:.3f})')
    fig.colorbar(cf, ax=axes[0, 0])
    
    cf = axes[0, 1].contourf(x_plot_v, y_plot, v_xy, levels=20, cmap='RdBu_r')
    axes[0, 1].set_title(f'v (XY, z={z_mid:.3f})')
    fig.colorbar(cf, ax=axes[0, 1])
    
    cf = axes[0, 2].contourf(x_plot_v, y_plot, w_xy, levels=20, cmap='RdBu_r')
    axes[0, 2].set_title(f'w (XY, z={z_mid:.3f})')
    fig.colorbar(cf, ax=axes[0, 2])
    
    # XZ slices (row 1)
    cf = axes[1, 0].contourf(x_plot_u, z_plot_u, u_xz, levels=20, cmap='RdBu_r')
    axes[1, 0].set_title(f'u (XZ, y={y_mid:.3f})')
    fig.colorbar(cf, ax=axes[1, 0])
    
    cf = axes[1, 1].contourf(x_plot_v, z_plot_u, v_xz, levels=20, cmap='RdBu_r')
    axes[1, 1].set_title(f'v (XZ, y={y_mid:.3f})')
    fig.colorbar(cf, ax=axes[1, 1])
    
    cf = axes[1, 2].contourf(x_plot_v, z_plot_w, w_xz, levels=20, cmap='RdBu_r')
    axes[1, 2].set_title(f'w (XZ, y={y_mid:.3f})')
    fig.colorbar(cf, ax=axes[1, 2])
    
    # YZ slices (row 2)
    cf = axes[2, 0].contourf(y_plot, z_plot_u, u_yz, levels=20, cmap='RdBu_r')
    axes[2, 0].set_title(f'u (YZ, x={x_mid:.3f})')
    fig.colorbar(cf, ax=axes[2, 0])
    
    cf = axes[2, 1].contourf(y_plot, z_plot_u, v_yz, levels=20, cmap='RdBu_r')
    axes[2, 1].set_title(f'v (YZ, x={x_mid:.3f})')
    fig.colorbar(cf, ax=axes[2, 1])
    
    cf = axes[2, 2].contourf(y_plot, z_plot_w, w_yz, levels=20, cmap='RdBu_r')
    axes[2, 2].set_title(f'w (YZ, x={x_mid:.3f})')
    fig.colorbar(cf, ax=axes[2, 2])
    
    fig.tight_layout()
    filepath = os.path.join(results_folder, f'flow_slices_{step_name}.png')
    fig.savefig(filepath, dpi=100)

def save_flow_fields(u, v, w, p, z_c, z_f, Lx, Ly, step, time, u_tau, forcing, results_folder, filename='fields.npz', extra=None):
    """
    Save flow fields to npz file (silent, no screen output).
    Intended to be overwritten during simulation for quick inspection.
    `extra`: more fields to store, by name (the scalar).
    """
    import torch
    filepath = os.path.join(results_folder, filename)

    # Convert tensors to numpy (handle both GPU and CPU tensors). The file holds u
    # without its plane nx+1 and v without its plane ny+1, which are periodic images.
    nx, ny = p.shape[0] - 2, p.shape[1] - 2
    u_np = (u.cpu().numpy() if torch.is_tensor(u) else u)[:nx + 1]
    v_np = (v.cpu().numpy() if torch.is_tensor(v) else v)[:, :ny + 1]
    w_np = w.cpu().numpy() if torch.is_tensor(w) else w
    p_np = p.cpu().numpy() if torch.is_tensor(p) else p
    z_c_np = z_c.cpu().numpy() if torch.is_tensor(z_c) else z_c
    z_f_np = z_f.cpu().numpy() if torch.is_tensor(z_f) else z_f
    u_tau_val = u_tau.item() if torch.is_tensor(u_tau) else u_tau
    forcing_val = forcing.item() if torch.is_tensor(forcing) else forcing

    np.savez(filepath,
             u=u_np,
             v=v_np,
             w=w_np,
             p=p_np,
             z_c=z_c_np,
             z_f=z_f_np,
             Lx=Lx,
             Ly=Ly,
             step=step,
             time=time,
             u_tau=u_tau_val,
             forcing=forcing_val,
             **{name: f.cpu().numpy() for name, f in (extra or {}).items()})

def load_flow_fields(filepath, device='cpu'):
    """
    Load flow fields from npz file.

    Args:
        filepath: Path to the .npz file to load
        device: Device to load tensors to ('cpu' or 'cuda')

    Returns:
        Dictionary containing:
            - u, v, w, p: velocity and pressure fields as torch tensors
            - z_c, z_f: grid coordinates as torch tensors
            - Lx, Ly: domain sizes (floats)
            - step: timestep number (int)
            - time: simulation time (float)
            - u_tau, forcing: flow statistics (floats)
    """

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Field file not found: {filepath}")

    # Load npz file
    data = np.load(filepath)

    # Convert numpy arrays to torch tensors on the specified device
    # Use torch.tensor() with explicit dtype=torch.float32 for consistency
    fields = {
        'u': torch.tensor(data['u'], device=device),
        'v': torch.tensor(data['v'], device=device),
        'w': torch.tensor(data['w'], device=device),
        'p': torch.tensor(data['p'], device=device),
        'z_c': torch.tensor(data['z_c'], device=device),
        'z_f': torch.tensor(data['z_f'], device=device),
        'Lx': float(data['Lx']),
        'Ly': float(data['Ly']),
        'step': int(data['step']),
        'time': float(data['time']),
        'u_tau': float(data['u_tau']),
        'forcing': float(data['forcing'])
    }

    fields['u'], fields['v'] = with_far_ghosts(fields['u'], fields['v'])
    return fields


def with_far_ghosts(u, v):
    """u with its plane nx+1 and v with its plane ny+1, the periodic images of planes
    1: the layout in memory. Field files, and the routines that build a start field,
    have u as (nx+1, ny+2, nz+2) and v as (nx+2, ny+1, nz+2)."""
    return torch.cat([u, u[1:2]], dim=0), torch.cat([v, v[:, 1:2]], dim=1)
