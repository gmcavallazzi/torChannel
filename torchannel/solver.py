import math
import os

import numpy as np
import torch
import yaml

from torchannel import operators
from torchannel.initflow import initialize_flow, initialize_flow_from_file
from torchannel.operators import (
    advection_u,
    advection_v,
    advection_w,
    diffusion_u,
    diffusion_v,
    diffusion_w,
    diffusion_xy_u,
    diffusion_xy_v,
    diffusion_xy_w,
    solve_implicit_diffusion_u,
    solve_implicit_diffusion_v,
    solve_implicit_diffusion_w,
)
from torchannel.projection import build_poisson_matrix, project_velocity, solve_poisson
from torchannel.projection_fft import initialize_fft_solver, solve_poisson_fft
from torchannel.turbstats import TurbulenceStats
from torchannel.utils import (
    compute_bulk_velocity,
    compute_divergence,
    compute_u_tau,
    generate_grid,
    plot_grid,
    plot_profile,
    save_flow_fields,
    save_grid_csv,
)

# Layer-2 torch.compile (see operators.py): also fuse the remaining per-step
# helpers — divergence, bulk velocity, and the projection correction. Opt-in via
# TORCHANNEL_COMPILE=1 (needs CC=gcc; run under PYTORCH_JIT=0). project_velocity
# is given dt as a 0-D tensor at the call site so a varying dt does not recompile.
if os.environ.get("TORCHANNEL_COMPILE", "0") == "1":
    compute_divergence = torch.compile(compute_divergence)
    compute_bulk_velocity = torch.compile(compute_bulk_velocity)
    project_velocity = torch.compile(project_velocity)


@torch.jit.script
def apply_bc_all(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, top_wall_bc_type: str = 'dirichlet') -> None:
    """
    Apply boundary conditions to all velocity components in a single fused kernel.
    This reduces 3 separate kernel launches to 1, improving GPU performance.

    Boundary conditions:
    - Periodic in x and y (with staggered grid adjustments)
    - Bottom wall (z=0): Always no-slip (Dirichlet)
      * u = v = w = 0
    - Top wall (z=Lz): Depends on top_wall_bc_type
      * 'dirichlet' (no-slip): u = v = w = 0
      * 'neumann' (free-slip): ∂u/∂z = ∂v/∂z = 0, w = 0

    Args:
        u: Streamwise velocity (staggered in x)
        v: Spanwise velocity (staggered in y)
        w: Wall-normal velocity (staggered in z)
        top_wall_bc_type: 'dirichlet' (no-slip) or 'neumann' (free-slip)
    """
    # U-velocity boundary conditions
    # Periodic BC in x (u is staggered in x, shape nx+1)
    u[0, :, :] = u[-1, :, :]
    # Periodic BC in y (u is NOT staggered in y)
    u[:, 0, :] = u[:, -2, :]
    u[:, -1, :] = u[:, 1, :]
    # BC in z: bottom wall always Dirichlet, top wall depends on type
    u[:, :, 0] = -u[:, :, 1]  # Bottom: Dirichlet (no-slip, u=0)
    if top_wall_bc_type == 'neumann':
        u[:, :, -1] = u[:, :, -2]  # Top: Neumann (free-slip, ∂u/∂z=0)
    else:
        u[:, :, -1] = -u[:, :, -2]  # Top: Dirichlet (no-slip, u=0)

    # V-velocity boundary conditions
    # Periodic BC in x (v is NOT staggered in x)
    v[0, :, :] = v[-2, :, :]
    v[-1, :, :] = v[1, :, :]
    # Periodic BC in y (v is staggered in y, shape ny+1)
    v[:, 0, :] = v[:, -1, :]
    # BC in z: bottom wall always Dirichlet, top wall depends on type
    v[:, :, 0] = -v[:, :, 1]  # Bottom: Dirichlet (no-slip, v=0)
    if top_wall_bc_type == 'neumann':
        v[:, :, -1] = v[:, :, -2]  # Top: Neumann (free-slip, ∂v/∂z=0)
    else:
        v[:, :, -1] = -v[:, :, -2]  # Top: Dirichlet (no-slip, v=0)

    # W-velocity boundary conditions
    # Periodic BC in x (w is NOT staggered in x)
    w[0, :, :] = w[-2, :, :]
    w[-1, :, :] = w[1, :, :]
    # Periodic BC in y (w is NOT staggered in y)
    w[:, 0, :] = w[:, -2, :]
    w[:, -1, :] = w[:, 1, :]
    # BC in z: w=0 at both walls (no penetration, always Dirichlet)
    # This is true for BOTH 'dirichlet' and 'neumann' top_wall_bc_type
    w[:, :, 0] = 0.0   # Bottom wall: w = 0
    w[:, :, -1] = 0.0  # Top wall: w = 0 (even for 'neumann' type)

class ChannelFlow:

    def __init__(self, config_file='config.yaml'):
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        # Device setup (GPU support)
        device_config = config.get('compute', {}).get('device', 'auto')
        if device_config == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        elif device_config == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but not available")
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        print(f"\n{'='*80}", flush=True)
        print(f"Device: {self.device}", flush=True)
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
            
            # Enable GPU performance optimizations
            torch.backends.cudnn.benchmark = True  # Auto-tune cuDNN kernels for this GPU
            # TF32 is DISABLED deliberately. It carries 10 mantissa bits, and
            # there is no matmul or convolution in the hot path for it to speed
            # up -- the solver is elementwise stencils, FFTs and tridiagonal
            # sweeps. The one matmul that does exist is torch.linalg.solve on the
            # RKPM moment matrix in canopy.py, where reduced precision is pure
            # downside. Leaving TF32 on was all cost and no benefit.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            print("GPU optimizations enabled: cuDNN benchmark (TF32 off: "
                  "no matmul in the hot path)", flush=True)
        print(f"{'='*80}\n", flush=True)

        # ---- Precision ---------------------------------------------------
        # NOTE: main.py's torch.set_default_dtype(torch.float64) is left alone
        # on purpose. Almost every tensor that MUST stay fp64 is created by an
        # un-annotated factory call (the running sums in turbstats, the grid
        # metrics, the canopy geometry, the FFT coefficient tables), so keeping
        # the global default at fp64 makes all of those correct for free. Only
        # the large 3-D fields are threaded explicitly.
        self.precision = str(config.get('compute', {}).get('precision', 'float64')).lower()
        _valid = ('float64', 'mixed', 'float32')
        if self.precision not in _valid:
            if self.precision in ('float16', 'half', 'bfloat16', 'bf16'):
                raise ValueError(
                    f"compute.precision: {self.precision!r} is not usable here. "
                    f"Half precision overflows on this discretisation: "
                    f"1/dz_min^2 reaches ~6e6 on a Re_tau=550 grid, against an "
                    f"fp16 maximum of 65504. Use one of {_valid}.")
            raise ValueError(
                f"Invalid compute.precision: {self.precision!r}. Must be one of {_valid}")

        # dtype       : u, v, w, p, RHS buffers and the operators acting on them
        # dtype_poisson: FFT + wall-normal Thomas sweep
        # dtype_acc   : reductions, statistics, the forcing controller -- always
        #               fp64; these are cheap and are where error accumulates.
        if self.precision == 'float64':
            self.dtype, self.dtype_poisson = torch.float64, torch.float64
        elif self.precision == 'mixed':
            # The Poisson z-operator is ill-conditioned at the lowest horizontal
            # wavenumbers (kappa ~ 6e7), which shows up as ~1e-5 relative error
            # in the largest-scale pressure if solved in fp32. The implicit
            # z-diffusion, by contrast, is diagonally dominant (kappa ~ 1.7) and
            # is entirely safe in fp32.
            self.dtype, self.dtype_poisson = torch.float32, torch.float64
        else:
            self.dtype, self.dtype_poisson = torch.float32, torch.float32
        self.dtype_acc = torch.float64

        if self.precision != 'float64':
            print(f"Precision: {self.precision}  (fields={self.dtype}, "
                  f"poisson={self.dtype_poisson}, accumulators={self.dtype_acc})",
                  flush=True)
            print(f"{'='*80}\n", flush=True)

        self.nx = config['grid']['nx']
        self.ny = config['grid']['ny']
        self.nz = config['grid']['nz']

        self.Lx = config['domain']['Lx']
        self.Ly = config['domain']['Ly']
        self.Lz = config['domain']['Lz']
        self.stretching_type = config['domain'].get('stretching_type', 'symmetric')

        # Validate stretching type
        if self.stretching_type not in ['symmetric', 'bottom', 'uniform', 'hybrid', 'double']:
            raise ValueError(f"Invalid stretching type: {self.stretching_type}. Must be 'symmetric', 'bottom', 'uniform', 'hybrid', or 'double'")

        self.nu = 1.0 / config['flow']['Re']
        self.Re_tau = config['flow']['Re_tau']
        self.U_bulk = config['flow']['U_bulk']
        # flow.gamma shapes the symmetric and bottom grids only
        self.gamma = config['flow']['gamma'] if self.stretching_type in ('symmetric', 'bottom') \
            else config['flow'].get('gamma', 0.0)
        # Constant body force (per unit mass) instead of constant flow rate.
        # Fixes u_tau a priori; U_bulk is then only the initial bulk velocity.
        self.pressure_gradient = config['flow'].get('pressure_gradient', None)
        if self.pressure_gradient is not None:
            self.pressure_gradient = float(self.pressure_gradient)
            print(f"Forcing: constant pressure gradient {self.pressure_gradient:.6g} "
                  f"(U_bulk only sets the initial field)", flush=True)

        # Read boundary condition configuration
        bc_config = config.get('boundary_conditions', {})
        top_wall_config = bc_config.get('top_wall', {})
        self.top_wall_bc_type = top_wall_config.get('type', 'dirichlet')

        # Validate BC type
        if self.top_wall_bc_type not in ['dirichlet', 'neumann']:
            raise ValueError(f"Invalid top wall BC type: {self.top_wall_bc_type}. Must be 'dirichlet' or 'neumann'")

        # LES, obstacles and pressure-gradient forcing live in step_imex only.
        for key, on in (('les', config.get('les', {}).get('enabled', False)),
                        ('obstacles', config.get('obstacles', {}).get('enabled', False)),
                        ('flow.pressure_gradient', self.pressure_gradient is not None)):
            if on and config['time'].get('scheme', 'IMEX') != 'IMEX':
                raise ValueError(f"{key} requires time.scheme: IMEX")

        print(f"Top wall BC type: {self.top_wall_bc_type}", flush=True)

        self.dt = config['time']['dt']
        self.n_steps = config['time']['n_steps']
        self.t_max = config['time'].get('t_max', 1000.0)
        self.cfl_target = config['time']['CFL_target']
        self.dt_update_interval = config['time'].get('dt_update_interval', 0)
        self.dt_max = config['time'].get('dt_max', 0.01)
        self.dt_min = config['time'].get('dt_min', 0.0001)
        self.time_scheme = config['time'].get('scheme', 'IMEX')  # Time stepping scheme: "IMEX", "FE", or "RK3"

        # Output settings
        output_config = config.get('output', {})
        self.results_folder = output_config.get('results_folder', 'results')
        
        # Use new n_out/n_save if available, fallback to old parameters
        self.n_out = output_config.get('n_out', output_config.get('print_interval', 10))
        self.n_save = output_config.get('n_save', output_config.get('slice_interval', 100))
        # Archived snapshots: every n_snapshot steps save fields_t<time>.npz
        # (in addition to the rolling fields.npz checkpoint). 0 = disabled.
        self.n_snapshot = output_config.get('n_snapshot', 0)
        
        os.makedirs(self.results_folder, exist_ok=True)

        # Check if we're restarting from a file
        field_file = config['initialization'].get('field_file', None)
        # 'interpolate' loads a field from a DIFFERENT grid as a fresh start,
        # not a restart (time resets, results folder treated as fresh)
        init_type_cfg = config['initialization'].get('type', 'parabolic')
        is_restart = field_file is not None and init_type_cfg != 'interpolate'

        # Check if we're restarting statistics from a file
        stats_config = config.get('statistics', {})
        stats_restart_file = stats_config.get('restart_state_file', None)

        # Only clean results folder on fresh start (not on restart) AND if explicitly enabled
        clean_results = output_config.get('clean_results_on_fresh_start', False)
        
        if not is_restart and clean_results:
            print(f"Fresh start: Cleaning results folder: {self.results_folder}", flush=True)
            for filename in os.listdir(self.results_folder):
                file_path = os.path.join(self.results_folder, filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        import shutil
                        shutil.rmtree(file_path)
                except Exception as e:
                    print(f"Failed to delete {file_path}. Reason: {e}", flush=True)
        elif not is_restart and not clean_results:
             print(f"Fresh start: Preserving existing files in {self.results_folder} (clean_results_on_fresh_start=False)", flush=True)
        else:
            print(f"Restart detected: Preserving existing files in {self.results_folder}", flush=True)
            print("  Timeseries data will be appended if it exists", flush=True)

        # Set double precision explicitly
        torch.set_default_dtype(torch.float64)

        # Generate grid (now created on correct device)
        if self.stretching_type == 'hybrid':
            # Import hybrid grid generator
            from torchannel.utils import generate_hybrid_grid

            # Read hybrid grid parameters from config
            nz_uniform = config['grid'].get('nz_uniform', 75)
            nz_stretched = config['grid'].get('nz_stretched', 75)
            z_transition = config['domain'].get('z_transition', 0.25)
            gamma_stretched = config['domain'].get('gamma_stretched', 1.8)

            print("Generating hybrid grid:", flush=True)
            print(f"  Uniform region: nz={nz_uniform}, z ∈ [0, {z_transition}]", flush=True)
            print(f"  Stretched region: nz={nz_stretched}, z ∈ [{z_transition}, {self.Lz}], gamma={gamma_stretched}", flush=True)

            self.z_f, self.z_c, self.dz_f, self.dz_c = generate_hybrid_grid(
                nz_uniform, nz_stretched, z_transition, self.Lz,
                gamma_stretched, device=self.device
            )

            # Update nz to match actual grid size
            self.nz = len(self.dz_f)
            print(f"  Total grid cells: {self.nz}", flush=True)
        elif self.stretching_type == 'double':
            # Double-stretched canopy grid: clustering at the bed AND at the
            # canopy tips (z_transition), one-sided stretching above
            from torchannel.utils import generate_double_stretched_grid

            nz_canopy = config['grid'].get('nz_canopy', 100)
            nz_outer = config['grid'].get('nz_outer', 200)
            z_transition = config['domain'].get('z_transition', 0.25)
            gamma_canopy = config['domain'].get('gamma_canopy', 2.0)
            gamma_outer = config['domain'].get('gamma_outer', 'auto')

            self.z_f, self.z_c, self.dz_f, self.dz_c = generate_double_stretched_grid(
                nz_canopy, nz_outer, z_transition, self.Lz,
                gamma_canopy, gamma_outer, device=self.device
            )

            # Update nz to match actual grid size
            self.nz = len(self.dz_f)
            print(f"  Total grid cells: {self.nz}", flush=True)
        else:
            self.z_f, self.z_c, self.dz_f, self.dz_c = generate_grid(
                self.gamma, self.nz, self.Lz,
                device=self.device,
                stretching_type=self.stretching_type
            )

        print(f"Grid stretching type: {self.stretching_type}", flush=True)

        # Compute-dtype copies of the wall-normal metrics.
        #
        # These are NOT optional. PyTorch promotes on mixed-dtype ops, so
        # diffusion_u(u_fp32, ..., dz_c_fp64) runs the arithmetic in fp64 and is
        # then silently downcast by the zeros_like + slice-assign pattern in the
        # operators: the answer stays correct, the kernel is 2-5x slower, and
        # nothing anywhere reports it. The fp64 originals are kept for
        # save_grid_csv, plot_grid, TurbulenceStats and the canopy, all of which
        # want full precision on a quantity computed once.
        #
        # dz_f is a difference of nearby coordinates, so it loses ~6.5 bits to
        # cancellation in fp32 near the top of the domain. That is tolerable for
        # the momentum stencils but not for building the Poisson coefficients,
        # which must satisfy L = D.G exactly -- see initialize_fft_solver below,
        # which is fed the ROUND-TRIPPED values rather than the pristine ones.
        self.dz_f_c = self.dz_f.to(self.dtype)
        self.dz_c_c = self.dz_c.to(self.dtype)

        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny
        
        # Calculate cell volumes for bulk velocity
        # Vectorized cell volume computation using broadcasting
        # dz_c has (nz+1) elements matching original grid structure
        # self.cell_vol = (self.dx * self.dy * self.dz_f.view(1, 1, -1)).expand(self.nx, self.ny, self.nz)
        # Use dz_c for volume integration as requested
        self.cell_vol = (self.dx * self.dy * self.dz_f.view(1, 1, -1)).expand(self.nx, self.ny, self.nz)
            
        self.cell_vol_ratio = self.cell_vol # Renamed for clarity, but keeping variable name to match usage
        self.total_volume = self.Lx * self.Ly * self.Lz

        # Grid-aligned solid obstacles, and the LES closure that needs to know
        # about them. Both None by default, leaving the DNS path untouched.
        self.obstacles = None
        if config.get('obstacles', {}).get('enabled', False):
            if config.get('canopy', {}).get('enabled', False):
                raise ValueError("obstacles and canopy cannot both be enabled")
            from torchannel.obstacles import Obstacles
            self.obstacles = Obstacles(config['obstacles'], self.nx, self.ny, self.nz,
                                       self.Lx, self.Ly, self.Lz, self.z_f, self.z_c,
                                       self.dz_c, self.dz_f, self.top_wall_bc_type,
                                       dtype=self.dtype)
            self.obstacles.save_geometry(self.results_folder)
        self.sgs = None
        if config.get('les', {}).get('enabled', False):
            from torchannel.les import SubgridModel
            self.sgs = SubgridModel(config['les'], self.nx, self.ny, self.nz,
                                    self.dx, self.dy, self.dz_c_c, self.dz_f_c, self.nu,
                                    self.top_wall_bc_type, self.obstacles)

        save_grid_csv(self.z_f, self.z_c, self.dz_f, self.dz_c, self.nz, self.results_folder)
        plot_grid(self.z_f, self.z_c, self.results_folder)

        # Initialize flow
        print("Initializing flow...", flush=True)

        # Check if we should load from a saved field file
        field_file = config['initialization'].get('field_file', None)
        reset_time = config['initialization'].get('reset_time', False)

        if is_restart:
            self.u, self.v, self.w, self.p, self.initial_step, self.time = initialize_flow_from_file(field_file, device=self.device, reset_time=reset_time)
            self.initial_time = self.time
            self.forcing = 0.0
        elif config['initialization']['type'] == 'interpolate':
            if field_file is None:
                raise ValueError("initialization.type 'interpolate' requires initialization.field_file")
            self.forcing = 0.0
            from torchannel.initflow import initialize_flow_interpolated
            self.u, self.v, self.w, self.p = initialize_flow_interpolated(
                field_file, self.nx, self.ny, self.nz, self.Lx, self.Ly, self.Lz,
                self.z_c, self.z_f, device=self.device,
                source_half=config['initialization'].get('source_half', 'lower'))
            # enforce the target BCs (e.g. w=0 at the new top) before the
            # initial projection
            apply_bc_all(self.u, self.v, self.w, self.top_wall_bc_type)
            self.initial_step = 0
            self.time = 0.0
            self.initial_time = 0.0
        else:
            # Bulk forcing state (pressure gradient)
            self.forcing = 0.0
            self.u, self.v, self.w, self.p = initialize_flow(self.nx, self.ny, self.nz, self.z_c, self.Ly, self.Lz, 
                                                             U_bulk=self.U_bulk, 
                                                             init_type=config['initialization']['type'],
                                                             perturbation_intensity=config['initialization'].get('perturbation_intensity', 0.0),
                                                             n_vortices=config['initialization'].get('n_vortices', 4),
                                                             device=self.device,
                                                             top_wall_bc_type=self.top_wall_bc_type,
                                                             seed=config['initialization'].get('seed', None))
            self.initial_step = 0
            self.time = 0.0
            self.initial_time = 0.0
            
        print(f"DEBUG: u.dtype = {self.u.dtype}", flush=True)
        if torch.isnan(self.u).any() or torch.isnan(self.v).any() or torch.isnan(self.w).any():
             print("DEBUG: NaNs detected immediately after initialize_flow!", flush=True)

        if self.obstacles is not None:
            self.obstacles.enforce(self.u, self.v, self.w)
            apply_bc_all(self.u, self.v, self.w, self.top_wall_bc_type)

        # Rescale u to match U_bulk exactly (discrete integration)
        # This prevents a large initial forcing kick that distorts the profile
        # Only rescale if NOT restarting from a file (interpolated fresh starts
        # DO get rescaled: the source field's flow rate differs in general)
        if field_file is None or config['initialization']['type'] == 'interpolate':
            u_bulk_init = compute_bulk_velocity(self.u, self.cell_vol_ratio, self.total_volume)
            if abs(u_bulk_init) > 1e-9:
                self.u *= (self.U_bulk / u_bulk_init)
            else:
                print(f"WARNING: Initial bulk velocity is zero (init_type='{config['initialization']['type']}'). Skipping rescaling.", flush=True)
        else:
            print("Restarting from file: Skipping velocity rescaling to preserve divergence-free condition.", flush=True)


        self.solver_type = config.get('solver', {}).get('type', 'fft')
        # How the FFT solver treats z. 'thomas' is the reference. 'diagonal' runs in
        # the precision of the fields, also under 'mixed': it has no ill-conditioned
        # sweep to protect, and float32 is what makes it fast.
        self.poisson_method = config.get('solver', {}).get('poisson', 'thomas')
        if self.solver_type == 'fft' and self.poisson_method == 'diagonal':
            self.dtype_poisson = self.dtype
            print(f"Pressure solve: diagonal, {self.dtype_poisson}", flush=True)

        # Incremental pressure correction (default) vs Chorin's non-incremental
        # projection. Incremental carries grad(p^n) in the momentum step and
        # solves for the correction p', giving second-order time accuracy and
        # confining the artificial homogeneous-Neumann wall condition to the
        # increment rather than imposing it on the whole pressure. This matches
        # CaNS. Set solver.incremental_pressure: false to recover the old
        # first-order behaviour, which is only useful for reproducing pre-existing
        # results. IMEX only -- the FE path is a first-order testing scheme where
        # the distinction buys nothing.
        self.incremental_pressure = bool(
            config.get('solver', {}).get('incremental_pressure', True))

        # Hold the bulk-velocity body force fixed (constant pressure gradient).
        # Not a config option -- it exists so the temporal-order test can remove
        # the PI controller, whose 0.1/dt gain makes its own response
        # dt-dependent and would otherwise swamp the scheme's convergence rate.
        self.freeze_forcing = False

        if self.solver_type == 'direct':
            self.poisson_matrix = build_poisson_matrix(self.nx, self.ny, self.nz,
                                                         self.dx, self.dy, self.dz_c, self.dz_f,
                                                         top_wall_bc_type=self.top_wall_bc_type)
            # print_poisson_matrix(self.poisson_matrix, self.nx, self.ny, self.nz, self.results_folder)
        elif self.solver_type == 'fft':
            # Initialize FFT-based Poisson solver.
            #
            # Built from the ROUND-TRIPPED metrics (dz -> compute dtype -> fp64),
            # not the pristine fp64 ones. The divergence operator D and gradient
            # operator G act on fields using dz_*_c; if the Laplacian L were
            # assembled from slightly different numbers, L would no longer equal
            # D.G and the "projection" would stop being a projection -- leaving a
            # residual divergence that no amount of solver accuracy can remove.
            # Under precision: float64 this is an exact no-op.
            self.fft_data = initialize_fft_solver(self.nx, self.ny, self.nz,
                                                    self.dx, self.dy,
                                                    self.dz_c_c.to(torch.float64),
                                                    self.dz_f_c.to(torch.float64),
                                                    top_wall_bc_type=self.top_wall_bc_type,
                                                    method=self.poisson_method,
                                                    dtype=self.dtype_poisson)
        else:
            raise ValueError(f"Unknown solver type: {self.solver_type}")

        # Optional CUDA-graph capture of the FFT-Poisson solve. The solve is a
        # cuFFT pair plus a serial (256-launch) Thomas sweep that can't be portably
        # compiled (the loop unrolls); a CUDA graph instead captures those launches
        # once and replays them with ~one launch. Opt-in via TORCHANNEL_POISSON_CUDAGRAPH=1.
        # Wall actuation (blowing/suction) for the control API. None = plain
        # no-slip, which is the default and reproduces the uncontrolled flow
        # exactly. See set_wall_velocity() and torchannel/control.py.
        self._wall_velocity = None
        # Momentum-balance instrumentation (see step_imex).
        self._f_prev_used = None
        self._f_applied = None

        # 0-D device scalars the step reuses, refreshed with fill_(). Building them
        # with torch.as_tensor(x, device=cuda) every step is a blocking host->device
        # copy: the CPU waits for the GPU queue to drain and cannot run ahead.
        self._dt_t = torch.zeros((), device=self.device, dtype=torch.float64)
        self._gain_t = torch.zeros((), device=self.device, dtype=torch.float64)

        self._pgraph = None
        self._pg_cudagraph = (os.environ.get("TORCHANNEL_POISSON_CUDAGRAPH", "0") == "1"
                              and self.device.type == 'cuda'
                              and self.solver_type == 'fft')

        # Initialize statistics collector if enabled (n_stats > 0)
        stats_config = config.get('statistics', {})
        self.n_stats = stats_config.get('n_stats', 0)
        self.t_stats = stats_config.get('t_stats', 10.0)

        if self.n_stats > 0:
            z_plus_target = stats_config.get('z_plus_target', 15.0)
            stats_output_file = stats_config.get('output_file', 'turbulence_stats.npz')
            self.stats_output_path = os.path.join(self.results_folder, stats_output_file)

            # Statistics state file for checkpointing
            stats_state_file = stats_config.get('state_file', 'turbulence_stats_state.npz')
            self.stats_state_path = os.path.join(self.results_folder, stats_state_file)

            # Check if we should load from a saved statistics state
            stats_restart_file = stats_config.get('restart_state_file', None)

            print("\nStatistics collection enabled:", flush=True)
            print(f"  Collection starts at t = {self.t_stats:.2f}", flush=True)
            print(f"  Collection interval: every {self.n_stats} steps", flush=True)
            print(f"  Output file: {self.stats_output_path}", flush=True)
            print(f"  State checkpoint file: {self.stats_state_path}", flush=True)

            # Outer length scale, same convention as the run_simulation header:
            #   canopy       -> delta = Lz - h   (Monti et al. 2022)
            #   open channel -> delta = Lz       (neumann top: one wall)
            #   closed       -> delta = Lz/2
            # The canopy block is configured below, so read h from the config here.
            _canopy_cfg = config.get('canopy', {})
            if _canopy_cfg.get('enabled', False):
                stats_delta = self.Lz - float(_canopy_cfg.get('h', 0.25))
            elif self.top_wall_bc_type == 'neumann':
                stats_delta = self.Lz
            else:
                stats_delta = self.Lz / 2.0

            if self.obstacles is not None:
                # Plane averages are not Reynolds averages between buildings.
                from torchannel.obstacle_stats import ObstacleStats
                self.turbulence_stats = ObstacleStats(self.obstacles, self.nu)
            else:
                self.turbulence_stats = TurbulenceStats(
                    self.nx, self.ny, self.nz,
                    self.Lx, self.Ly, self.Lz,
                    self.z_c, self.z_f, self.dz_c, self.dz_f,
                    self.dx, self.dy, self.nu,
                    self.Re_tau, z_plus_target=z_plus_target,
                    device=self.device,
                    spectra_z=stats_config.get('spectra_z', None),
                    top_wall_bc_type=self.top_wall_bc_type,
                    delta=stats_delta
                )

            # Load statistics state if restarting
            if stats_restart_file is not None:
                print(f"  Loading statistics state from: {stats_restart_file}", flush=True)
                self.turbulence_stats.load_state(stats_restart_file)
                if self.sgs is not None:
                    self.sgs.load(os.path.join(os.path.dirname(stats_restart_file),
                                               'sgs_stats.npz'))
        else:
            self.turbulence_stats = None
            print("\nStatistics collection disabled (n_stats = 0)", flush=True)

        # Initialize rigid canopy IBM (RKPM direct forcing)
        canopy_cfg = config.get('canopy', {})
        self.canopy = None
        self.canopy_drag = None
        if canopy_cfg.get('enabled', False):
            from torchannel.canopy import RigidCanopyIBM
            print("\nInitializing rigid canopy IBM (RKPM)...", flush=True)
            if self.time_scheme != 'IMEX':
                raise ValueError("The canopy IBM is only wired into the IMEX scheme "
                                 f"(time.scheme is '{self.time_scheme}')")
            self.canopy_h = float(canopy_cfg.get('h', 0.25))
            z_transition = config['domain'].get('z_transition', None)
            if z_transition is not None and abs(self.canopy_h - z_transition) > 1e-12:
                print(f"WARNING: canopy.h ({self.canopy_h}) != domain.z_transition "
                      f"({z_transition}) — grid clustering will not track the canopy tips", flush=True)
            self.canopy = RigidCanopyIBM(canopy_cfg, self.nx, self.ny, self.nz,
                                         self.dx, self.dy, self.Lx, self.Ly,
                                         self.z_c, self.z_f, self.dz_f, self.dz_c,
                                         self.device)
            forcing_cfg = canopy_cfg.get('forcing', {})
            alpha_cfg = forcing_cfg.get('alpha', 'auto')
            self.canopy_alpha = (self.canopy.recommended_alpha if alpha_cfg == 'auto'
                                 else float(alpha_cfg))
            self.canopy_ramp = int(forcing_cfg.get('ramp_steps', 200))
            print(f"  forcing gain alpha = {self.canopy_alpha:.3f}"
                  f"{' (auto)' if alpha_cfg == 'auto' else ''}, "
                  f"ramp_steps = {self.canopy_ramp}, n_iter = {self.canopy.n_iter}", flush=True)
            self.canopy.save_geometry(self.results_folder)
            self.canopy_drag = torch.zeros(3, dtype=torch.float64, device=self.device)

        # Cast the fields to the compute dtype. Done once here, after every
        # initialization path (fresh / restart / interpolate) has produced fp64
        # fields, so the choice of precision cannot change the initial condition
        # itself -- only how it is subsequently stored and advanced.
        if self.dtype != torch.float64:
            self.u = self.u.to(self.dtype)
            self.v = self.v.to(self.dtype)
            self.w = self.w.to(self.dtype)
            self.p = self.p.to(self.dtype)

        p_restart = self.p.clone() if (is_restart and self.obstacles is not None) else None

        # Save initial fields
        u_tau_init = compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
        save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                        self.Lx, self.Ly, 0, 0.0, u_tau_init, 0.0,
                        self.results_folder, 'fields_init.npz')

        # Project initial field to be divergence-free
        # Project initial field to be divergence-free
        # Step 1: Compute divergence
        div = compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                  self.dx, self.dy, self.dz_f_c)
        print(f"DEBUG: Initial max(div) before projection: {torch.max(torch.abs(div)):.6e}", flush=True)
        
        # Step 2: Solve Poisson (using a dummy dt=1.0 for projection, or just solve ∇²p = div)
        # We want u_new = u - ∇p such that ∇.u_new = 0
        # ∇.u = ∇²p
        # So we solve ∇²p = div
        
        if self.solver_type == 'direct':
            self.p = self._solve_pressure(div)
        elif self.solver_type == 'fft':
            self.p = self._solve_pressure(div)
            
        print(f"DEBUG: Max pressure after Poisson solve: {torch.max(torch.abs(self.p)):.6e}", flush=True)
        # Step 3: Correct velocity
        # Note: project_velocity uses dt to scale pressure gradient: u = u - dt*dp/dx
        # Here we solved ∇²p = div, so we want u = u - ∇p.
        # So we pass dt=1.0 to project_velocity
        self.u, self.v, self.w = project_velocity(self.u, self.v, self.w, self.p,
                                                    self.nx, self.ny, self.nz,
                                                    self.dx, self.dy, self.dz_c_c, self.dz_f_c, 1.0)
                                                    
        # Reapply BCs
        self.apply_bc_uvw()  # Fused boundary conditions

        if self.obstacles is not None and is_restart:
            # Already consistent: carry on from the saved pressure and force, so
            # that a run split over several jobs is the same run.
            self.p = p_restart
            with np.load(field_file) as d:
                self.forcing = float(d['forcing'])
        elif self.obstacles is not None:
            # A channel profile is far from a flow around buildings: alternate
            # the two constraints until both roughly hold. The potential used
            # here is not a pressure, so it must not seed the incremental scheme.
            for _ in range(10):
                self.obstacles.enforce(self.u, self.v, self.w)
                self.apply_bc_uvw()
                div = compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                         self.dx, self.dy, self.dz_f_c)
                project_velocity(self.u, self.v, self.w, self._solve_pressure(div),
                                 self.nx, self.ny, self.nz,
                                 self.dx, self.dy, self.dz_c_c, self.dz_f_c, 1.0)
                self.apply_bc_uvw()
            self.p = torch.zeros_like(self.p)

        # Check divergence after projection
        div_final = compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                        self.dx, self.dy, self.dz_f_c)
        max_div_final = torch.max(torch.abs(div_final))
        print(f"Initial divergence after projection: max(|div|) = {max_div_final:.6e}", flush=True)

        # Initialize storage for Adams-Bashforth 2 (dual buffer for swap pattern)
        self.rhs_u_prev = None
        self.rhs_v_prev = None
        self.rhs_w_prev = None
        self.rhs_u_curr = None
        self.rhs_v_curr = None
        self.rhs_w_curr = None

        # Initialize time tracking (use initial_time from loaded file if applicable)
        self.time = self.initial_time
        self.current_step = self.initial_step  # Track current step for diagnostics


    def _solve_pressure(self, rhs):
        """Solve the pressure Poisson equation across the precision boundary.

        rhs arrives in the compute dtype; the solve runs in dtype_poisson (fp64
        under 'mixed', because the Poisson z-operator is ill-conditioned at the
        lowest horizontal wavenumbers); the pressure comes back in the compute
        dtype so the projection stays a single-dtype operation. Under
        precision: float64 every conversion here is a no-op and the tensors are
        returned unchanged.
        """
        if self.solver_type == 'direct':
            p = solve_poisson(self.poisson_matrix, rhs.to(self.dtype_poisson),
                              self.nx, self.ny, self.nz, self.top_wall_bc_type)
        elif self._pg_cudagraph:
            # The graph's static input buffer is allocated at dtype_poisson and
            # copy_ casts on the way in, outside the replay -- so the boundary
            # costs nothing here. It also means a dtype mistake would be
            # absorbed silently, which is what _audit_dtypes is for.
            p = self._poisson_fft_graphed(rhs)
        else:
            p = solve_poisson_fft(rhs.to(self.dtype_poisson), self.fft_data)
        return p if p.dtype == self.dtype else p.to(self.dtype)

    def _poisson_fft_graphed(self, rhs):
        """Replay (or first capture) the FFT-Poisson solve as a CUDA graph.
        Returns the pressure (the solver's persistent workspace_p)."""
        if self._pgraph is None:
            self._pg_in = rhs.to(self.dtype_poisson).clone()   # static capture input
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(3):                          # build cuFFT plans etc.
                    solve_poisson_fft(self._pg_in, self.fft_data)
            torch.cuda.current_stream().wait_stream(warm)
            self._pgraph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._pgraph):
                self._pg_out = solve_poisson_fft(self._pg_in, self.fft_data)
        self._pg_in.copy_(rhs)
        self._pgraph.replay()
        return self._pg_out

    def apply_bc_u(self):
        """Apply boundary conditions to u-velocity (legacy, use apply_bc_uvw for better performance)"""
        # Periodic BC in x (u is staggered in x, shape nx+1)
        # u[0] is left face, u[nx] is right face. Periodic: u[0] = u[nx].
        # u indices: 0..nx. u[-1] is u[nx].
        self.u[0, :, :] = self.u[-1, :, :]
        # Periodic BC in y (u is NOT staggered in y)
        self.u[:, 0, :] = self.u[:, -2, :]
        self.u[:, -1, :] = self.u[:, 1, :]

        # BC in z: bottom wall always Dirichlet, top wall depends on type
        self.u[:, :, 0] = -self.u[:, :, 1]  # Bottom: Dirichlet (no-slip)
        if self.top_wall_bc_type == 'neumann':
            self.u[:, :, -1] = self.u[:, :, -2]  # Top: Neumann (free-slip, du/dz=0)
        else:
            self.u[:, :, -1] = -self.u[:, :, -2]  # Top: Dirichlet (no-slip, u=0)

    def apply_bc_v(self):
        """Apply boundary conditions to v-velocity (legacy, use apply_bc_uvw for better performance)"""
        # Periodic BC in x (v is NOT staggered in x)
        self.v[0, :, :] = self.v[-2, :, :]
        self.v[-1, :, :] = self.v[1, :, :]
        # Periodic BC in y (v is staggered in y, shape ny+1)
        # v[0] is bottom face, v[ny] is top face. Periodic: v[0] = v[ny].
        # v indices: 0..ny. v[-1] is v[ny].
        self.v[:, 0, :] = self.v[:, -1, :]
        # BC in z: bottom wall always Dirichlet, top wall depends on type
        self.v[:, :, 0] = -self.v[:, :, 1]  # Bottom: Dirichlet (no-slip)
        if self.top_wall_bc_type == 'neumann':
            self.v[:, :, -1] = self.v[:, :, -2]  # Top: Neumann (free-slip, dv/dz=0)
        else:
            self.v[:, :, -1] = -self.v[:, :, -2]  # Top: Dirichlet (no-slip, v=0)

    def apply_bc_w(self):
        """Apply boundary conditions to w-velocity (legacy, use apply_bc_uvw for better performance)"""
        # Periodic BC in x (w is NOT staggered in x)
        self.w[0, :, :] = self.w[-2, :, :]
        self.w[-1, :, :] = self.w[1, :, :]
        # Periodic BC in y (w is NOT staggered in y)
        self.w[:, 0, :] = self.w[:, -2, :]
        self.w[:, -1, :] = self.w[:, 1, :]
        # Dirichlet BC in z (w is staggered in z, w=0 at walls)
        self.w[:, :, 0] = 0.0
        self.w[:, :, -1] = 0.0

    def apply_bc_uvw(self):
        """Apply boundary conditions to all velocity components (optimized fused kernel)"""
        apply_bc_all(self.u, self.v, self.w, self.top_wall_bc_type)
        if self._wall_velocity is not None:
            self._apply_wall_velocity()

    def set_wall_velocity(self, w_wall):
        """Impose a wall-normal velocity at the bottom wall (blowing/suction).

        This is the actuation hook for flow control: opposition control,
        reinforcement learning, adjoint-based control. Pass None to restore
        plain no-slip.

        Args:
            w_wall: (nx, ny) tensor of wall-normal velocity at the bottom wall,
                or None. w is staggered in z, so w[:, :, 0] IS the wall face --
                this is a direct assignment, not a ghost-cell reflection.

        The field is mean-subtracted before use. With periodic x/y and no flux
        through the top, a non-zero net wall flux would violate global mass
        conservation, and the all-Neumann pressure Poisson problem would have no
        solution (its compatibility condition is exactly zero net flux). Silently
        enforcing it is safer than letting the projection diverge.
        """
        if w_wall is None:
            self._wall_velocity = None
            return
        w_wall = torch.as_tensor(w_wall, dtype=self.dtype, device=self.device)
        if w_wall.shape != (self.nx, self.ny):
            raise ValueError(
                f"wall velocity must have shape {(self.nx, self.ny)}, got {tuple(w_wall.shape)}")
        self._wall_velocity = w_wall - w_wall.mean()

    def _apply_wall_velocity(self):
        """Write the actuation into w's bottom face and refresh its x/y ghosts."""
        w = self.w
        w[1:self.nx + 1, 1:self.ny + 1, 0] = self._wall_velocity
        # apply_bc_all set the periodic ghosts before this write, so redo them
        # for the z=0 plane only.
        w[0, :, 0] = w[-2, :, 0]
        w[-1, :, 0] = w[1, :, 0]
        w[:, 0, 0] = w[:, -2, 0]
        w[:, -1, 0] = w[:, 1, 0]

    def discrete_wall_stress(self):
        """Wall stress exactly as the solver's own viscous operator forms it.

        The z-diffusion stencil uses (u[k]-u[k-1])/dz_c[k-1] across faces, so the
        flux through the wall face is nu*(u[1]-u[0])/dz_c[0] with the reflected
        ghost u[0] = -u[1]. Reconstructing it here rather than differentiating
        the mean profile keeps the check on the SAME discrete quantity the
        momentum equation actually balances.

        Returns (tau_bottom, tau_top) per unit density; tau_top is None for a
        free-slip top.
        """
        u = self.u
        tau_bot = float(self.nu * (u[1:self.nx + 1, 1:self.ny + 1, 1]
                                   - u[1:self.nx + 1, 1:self.ny + 1, 0]).mean()
                        / self.dz_c[0])
        if self.top_wall_bc_type == 'neumann':
            return tau_bot, None
        tau_top = float(self.nu * (u[1:self.nx + 1, 1:self.ny + 1, -2]
                                   - u[1:self.nx + 1, 1:self.ny + 1, -1]).mean()
                        / self.dz_c[-1])
        return tau_bot, tau_top

    def momentum_balance(self):
        """Compare the force actually applied against the discrete wall drag.

        In a statistically steady channel with the bulk velocity held fixed,
        dU_b/dt = 0, so the applied body force must balance the wall drag
        EXACTLY and instantaneously, not merely on average:

            f_applied * delta  ==  mean wall stress

        Returns a dict; 'ratio' is 1 when the discrete balance closes.
        """
        if self._f_applied is None or self.obstacles is not None:
            return None     # obstacles: drag is not wall stress, see ObstacleStats
        if self.canopy is not None:
            delta = self.Lz - self.canopy_h
        elif self.top_wall_bc_type == 'neumann':
            delta = self.Lz
        else:
            delta = self.Lz / 2.0
        tb, tt = self.discrete_wall_stress()
        tau = tb if tt is None else 0.5 * (tb + tt)
        f_app = float(self._f_applied)
        f_rep = float(self.forcing)
        return dict(f_applied=f_app, f_reported=f_rep, tau_wall=tau,
                    ratio=f_app * delta / tau if tau != 0 else float('nan'),
                    ratio_reported=f_rep * delta / tau if tau != 0 else float('nan'))

    def _audit_dtypes(self):
        """Assert the tensors that matter carry the dtypes they are meant to.

        This is not defensive decoration. PyTorch promotes silently on mixed
        dtypes, so a single missed cast (an fp64 metric reaching an fp32 field)
        runs the arithmetic in fp64 and downcasts the result: numerically fine,
        2-5x slower, and completely invisible in the output. An assertion at
        step 1 is the only thing that catches it.
        """
        expected = {
            'u': self.dtype, 'v': self.dtype, 'w': self.dtype, 'p': self.dtype,
            'dz_f_c': self.dtype, 'dz_c_c': self.dtype,
            # Metrics, statistics and the canopy stay fp64 whatever the fields do.
            'dz_f': torch.float64, 'dz_c': torch.float64,
            'z_c': torch.float64, 'z_f': torch.float64,
        }
        if self.sgs is not None:
            expected['sgs.nu_t'] = self.dtype
        bad = []
        for name, want in expected.items():
            t = self.sgs.nu_t if name == 'sgs.nu_t' else getattr(self, name, None)
            if t is not None and torch.is_tensor(t) and t.dtype != want:
                bad.append(f"{name}: {t.dtype} (expected {want})")
        if bad:
            raise AssertionError(
                "Precision plumbing is inconsistent -- this would run the hot "
                "kernels at the wrong dtype without any other symptom:\n  "
                + "\n  ".join(bad))
        print(f"  dtype audit OK: fields={self.dtype}, "
              f"poisson={self.dtype_poisson}, metrics=float64", flush=True)

    def compute_cfl_dt(self):
        """
        Compute timestep based on CFL condition using staggered grid velocities.
        Uses fused CUDA kernel for optimal GPU performance.

        For each cell, computes CFL contribution in each direction by:
        - Interpolating velocities to appropriate locations
        - Computing sum: u/dx + v/dy + w/dz for that direction
        - Taking maximum across all cells and directions
        """
        # Use fused CFL kernel (GPU-optimized, single kernel launch)
        dti = operators.compute_cfl_fused(
            self.u, self.v, self.w,
            self.nx, self.ny, self.nz,
            self.dx, self.dy,
            self.dz_f_c, self.dz_c_c
        )

        # Avoid division by zero
        if dti < 1e-10:
            dti = 1.0

        # Compute dtmax: 1.0 / dti (for AB2 time integration)
        dtmax = 1.0 / dti

        # Apply CFL target scaling
        dt_new = self.cfl_target * dtmax

        # Clamp to min/max
        dt_new = min(max(dt_new, self.dt_min), self.dt_max)

        # The SGS term is explicit, so it adds a viscous limit. Applied after the
        # clamp: dt_min is a preference, stability is not.
        if self.sgs is not None:
            dt_new = min(dt_new, self.sgs.diffusive_dt())

        return dt_new

    def compute_momentum_rhs_explicit(self):
        """
        Compute RHS for momentum equations: advection + diffusion

        Uses GPU-optimized fused kernel when available, falls back to separate
        kernels on CPU or for debugging.
        """
        # Try to use enhanced fused kernel v2 on GPU (Phase 4 optimization)
        if self.device.type == 'cuda' and hasattr(operators, 'compute_momentum_rhs_fused_v2'):
            # Enhanced fused kernel v2: 20-35% faster with better memory access patterns
            rhs_u, rhs_v, rhs_w = operators.compute_momentum_rhs_fused_v2(
                self.u, self.v, self.w,
                self.nx, self.ny, self.nz,
                self.dx, self.dy, self.dz_c_c, self.dz_f_c,
                self.nu
            )
        else:
            # Original separate kernels (CPU fallback or if fused not available)
            adv_u = advection_u(self.u, self.v, self.w, self.nx, self.ny, self.nz, 
                               self.dx, self.dy, self.dz_f_c)
            adv_v = advection_v(self.u, self.v, self.w, self.nx, self.ny, self.nz, 
                               self.dx, self.dy, self.dz_f_c)
            adv_w = advection_w(self.u, self.v, self.w, self.nx, self.ny, self.nz, 
                               self.dx, self.dy, self.dz_c_c)
            
            diff_u = diffusion_u(self.u, self.nx, self.ny, self.nz, 
                                self.dx, self.dy, self.dz_c_c, self.dz_f_c, self.nu)
            diff_v = diffusion_v(self.v, self.nx, self.ny, self.nz, 
                                self.dx, self.dy, self.dz_c_c, self.dz_f_c, self.nu)
            diff_w = diffusion_w(self.w, self.nx, self.ny, self.nz, 
                                self.dx, self.dy, self.dz_c_c, self.dz_f_c, self.nu) # Corrected dz_f, dz_c order
            
            rhs_u = diff_u - adv_u
            rhs_v = diff_v - adv_v
            rhs_w = diff_w - adv_w
        
        return rhs_u, rhs_v, rhs_w


    def step_forward_euler(self, dt):
        self.apply_bc_uvw()  # Fused boundary conditions

        # Compute RHS (diffusion - advection)
        rhs_u, rhs_v, rhs_w = self.compute_momentum_rhs_explicit()

        # Forward Euler time stepping: u = u + dt * RHS
        self.u += dt * rhs_u
        self.v += dt * rhs_v
        self.w += dt * rhs_w

        # Apply forcing to maintain constant flowrate
        u_bulk_current = compute_bulk_velocity(self.u, self.cell_vol_ratio, self.total_volume)
        forcing = (self.U_bulk - u_bulk_current) / dt

        self.u[1:self.nx+1, 1:self.ny+1, 1:self.nz+1] += dt * forcing

        # Update ghost cells for intermediate velocity before divergence computation
        self.apply_bc_uvw()  # Fused boundary conditions

        # === PROJECTION STEP ===
        # Step 1: Compute divergence of intermediate velocity
        div = compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                  self.dx, self.dy, self.dz_f_c)
        
        # Step 2: Solve Poisson equation for pressure: ∇²p = div/dt
        if self.solver_type == 'direct':
            self.p = self._solve_pressure(div / dt)
        elif self.solver_type == 'fft':
            self.p = self._solve_pressure(div / dt)

        # Step 3: Project velocity to divergence-free field: u = u* - dt*∇p
        self.u, self.v, self.w = project_velocity(self.u, self.v, self.w, self.p,
                                                    self.nx, self.ny, self.nz,
                                                    self.dx, self.dy, self.dz_c_c, self.dz_f_c, dt)

        # Reapply boundary conditions after projection
        self.apply_bc_uvw()  # Fused boundary conditions

        return u_bulk_current, forcing

    def step_imex(self, dt):
        """
        IMEX (Implicit-Explicit) time stepping scheme.
        - Explicit treatment: advection + diffusion in x,y (using AB2)
        - Implicit treatment: diffusion in z (using backward Euler/CN)

        This allows larger timesteps by treating the stiff z-diffusion implicitly.
        """
        self.apply_bc_uvw()  # Fused boundary conditions (3x faster than separate calls)

        # The explicit half of Crank-Nicolson, taken at time level n.
        if self.obstacles is not None:
            lap_n = self.obstacles.explicit_diffusion(self.u, self.v, self.w)

        # ========== EXPLICIT PART: Advection + xy-diffusion ==========

        # Try to use fused IMEX kernel on GPU (Phase 4 optimization)
        if self.device.type == 'cuda' and hasattr(operators, 'compute_momentum_rhs_fused_imex'):
            # Fused IMEX kernel: 30-50% faster by combining 6 operations into 1
            rhs_u_explicit, rhs_v_explicit, rhs_w_explicit = operators.compute_momentum_rhs_fused_imex(
                self.u, self.v, self.w,
                self.nx, self.ny, self.nz,
                self.dx, self.dy, self.dz_c_c, self.dz_f_c,
                self.nu
            )
        else:
            # Original separate kernels (CPU fallback or debugging)
            # Compute advection terms
            adv_u = advection_u(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                               self.dx, self.dy, self.dz_f_c)
            adv_v = advection_v(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                               self.dx, self.dy, self.dz_f_c)
            adv_w = advection_w(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                               self.dx, self.dy, self.dz_c_c)

            # Compute explicit diffusion in x and y only
            diff_xy_u = diffusion_xy_u(self.u, self.nx, self.ny, self.nz,
                                       self.dx, self.dy, self.nu)
            diff_xy_v = diffusion_xy_v(self.v, self.nx, self.ny, self.nz,
                                       self.dx, self.dy, self.nu)
            diff_xy_w = diffusion_xy_w(self.w, self.nx, self.ny, self.nz,
                                       self.dx, self.dy, self.nu)

            # Explicit RHS: diffusion_xy - advection
            rhs_u_explicit = diff_xy_u - adv_u
            rhs_v_explicit = diff_xy_v - adv_v
            rhs_w_explicit = diff_xy_w - adv_w

        if self.sgs is not None:
            self.sgs.add_rhs(self.u, self.v, self.w,
                             rhs_u_explicit, rhs_v_explicit, rhs_w_explicit)

        # NOTE: the bulk forcing is NOT added here. It is applied as an exact
        # uniform shift just before the projection (see below), the way CaNS
        # does. Adding it to this RHS would put it through the AB2 combination,
        # i.e. apply 1.5*f_n - 0.5*f_{n-1} -- extrapolating a quantity whose
        # entire purpose is to make the CURRENT step land on the target bulk
        # velocity.

        # Store in current buffer (reuse allocation) - MOVED OUTSIDE if-else
        if self.rhs_u_curr is None:
            self.rhs_u_curr = rhs_u_explicit
            self.rhs_v_curr = rhs_v_explicit
            self.rhs_w_curr = rhs_w_explicit
        else:
            self.rhs_u_curr[:] = rhs_u_explicit
            self.rhs_v_curr[:] = rhs_v_explicit
            self.rhs_w_curr[:] = rhs_w_explicit

        # Standard AB2
        if self.rhs_u_prev is None:
            self.u += dt * self.rhs_u_curr
            self.v += dt * self.rhs_v_curr
            self.w += dt * self.rhs_w_curr
        else:
            self.u += dt * (1.5 * self.rhs_u_curr - 0.5 * self.rhs_u_prev)
            self.v += dt * (1.5 * self.rhs_v_curr - 0.5 * self.rhs_v_prev)
            self.w += dt * (1.5 * self.rhs_w_curr - 0.5 * self.rhs_w_prev)

        # Swap buffers: prev <- curr (pointer swap, no memory allocation)
        self.rhs_u_prev, self.rhs_u_curr = self.rhs_u_curr, self.rhs_u_prev
        self.rhs_v_prev, self.rhs_v_curr = self.rhs_v_curr, self.rhs_v_prev
        self.rhs_w_prev, self.rhs_w_curr = self.rhs_w_curr, self.rhs_w_prev

        # Pass dt as a 0-D tensor: torch.compile guards on Python-float values and
        # would recompile every time the adaptive dt changes; tensor values are
        # not guarded, so a varying dt reuses the compiled kernels. Defined here
        # rather than below because the pressure-gradient step also needs it.
        dt_t = self._dt_t.fill_(dt)

        # ---- INCREMENTAL PRESSURE CORRECTION: carry grad(p^n) here ----------
        # Without this the scheme is Chorin's NON-incremental projection, which
        # is only FIRST order in time and imposes homogeneous Neumann on the
        # FULL pressure at the walls, where the true condition is
        # dp/dz = nu d2w/dz2 != 0. Adding grad(p^n) to the momentum step and
        # solving the Poisson equation for the CORRECTION instead of the whole
        # pressure makes it second order and confines that boundary error to the
        # increment. This is what CaNS does (rk.f90:184-186 adds
        # -grad p to the velocity, updatep.f90 accumulates p = p + pp).
        #
        # Applied with the full dt and OUTSIDE the AB2 combination -- CaNS uses
        # factor12 (the whole substep) for the same reason. Extrapolating a
        # pressure gradient that is about to be corrected is meaningless.
        # It goes in BEFORE the implicit z-solve so it appears on the RHS of
        # (I - theta*dt*nu*d2/dz2)u* = ..., which is the consistent placement.
        if self.incremental_pressure:
            project_velocity(self.u, self.v, self.w, self.p,
                             self.nx, self.ny, self.nz,
                             self.dx, self.dy, self.dz_c_c, self.dz_f_c, dt_t)

        # Same idea for the body force, on the paths added later. Applying all of
        # it after the viscous solve leaves an O(nu dt/dz) excess of wall stress
        # at steady state. With obstacles the known force goes in here and only
        # its change afterwards; in the plain channel with a fixed pressure
        # gradient, half goes in on each side of the solve, which cancels the
        # splitting error exactly. (The default constant-flow-rate channel keeps
        # the CaNS ordering so that existing results are unchanged.)
        f_lag = 0.0
        if self.pressure_gradient is not None:
            f_lag = self.pressure_gradient
        elif self.obstacles is not None and not self.freeze_forcing:
            f_lag = self.forcing
        if self.obstacles is not None:
            self.obstacles.add_uniform(self.u, f_lag * dt)
        elif self.pressure_gradient is not None:
            self.u[1:self.nx + 1, 1:self.ny + 1, 1:self.nz + 1] += 0.5 * f_lag * dt

        # Solve (I - dt*nu*d²/dz²)u^(n+1) = u^*
        # where u^* is the velocity after explicit update
        self.apply_bc_uvw()  # Fused boundary conditions

        if self.obstacles is not None:
            self.obstacles.implicit_diffusion(self.u, self.v, self.w, lap_n, dt_t, self.nu,
                                              dt_value=dt)
        else:
            self.u = solve_implicit_diffusion_u(self.u, dt_t, self.nx, self.ny, self.nz,
                                                self.dz_c_c, self.dz_f_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
            self.v = solve_implicit_diffusion_v(self.v, dt_t, self.nx, self.ny, self.nz,
                                                self.dz_c_c, self.dz_f_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
            self.w = solve_implicit_diffusion_w(self.w, dt_t, self.nx, self.ny, self.nz,
                                                self.dz_c_c, self.dz_f_c, self.nu)

        # ========== CANOPY IBM FORCING (RKPM direct forcing) ==========
        # Applied to the fully advanced intermediate velocity, right before the
        # projection. The increment goes straight into u/v/w — never into the
        # AB2 history buffers (a stiff constraint force must not be extrapolated).
        # Only interior nodes are read/written; ghosts are refreshed just below.
        if self.canopy is not None:
            if self.canopy_ramp > 0:
                ramp = min(1.0, (self.current_step - self.initial_step) / self.canopy_ramp)
            else:
                ramp = 1.0
            gain_t = self._gain_t.fill_(self.canopy_alpha * ramp)
            self.canopy_drag = self.canopy.apply_forcing(self.u, self.v, self.w, dt_t, gain_t)

        # ---- CONSTANT MASS FLUX, ENFORCED EXACTLY (CaNS convention) --------
        # A uniform shift of u puts the bulk velocity exactly on target in one
        # step. Being spatially constant its divergence is zero, so it commutes
        # with the projection -- the volume average of dp/dx over a periodic
        # direction telescopes to zero, so the projection cannot move u_bulk.
        # Applying it here therefore leaves the FINAL field exactly on target,
        # and it is where CaNS applies it (main.f90:465, between rk and fillps).
        #
        # This replaces an integral controller of gain 0.1/dt. With no
        # proportional term that controller was an undamped oscillator,
        # d2(du_b)/dt2 = -(0.1/dt^2) du_b, period ~20 steps; it held the bulk
        # velocity only to ~1.5% rms in the forcing, and because its gain went as
        # 1/dt its closed-loop response was itself dt-dependent, which denies the
        # scheme any clean temporal order of accuracy. The force is now DIAGNOSED
        # from the exact correction rather than controlled towards it.
        if self.obstacles is not None:
            p_corr = self._force_and_project_obstacles(dt, dt_t, f_lag)
        elif self.pressure_gradient is not None:
            self.forcing = self.pressure_gradient
            self.u[1:self.nx + 1, 1:self.ny + 1, 1:self.nz + 1] += 0.5 * self.forcing * dt
        elif not self.freeze_forcing:
            u_bulk_star = compute_bulk_velocity(self.u, self.cell_vol_ratio,
                                                self.total_volume)
            correction = self.U_bulk - u_bulk_star
            self.u[1:self.nx + 1, 1:self.ny + 1, 1:self.nz + 1] += correction
            self.forcing = correction / dt
        # Applied and reported forces are now the same object: no AB2
        # extrapolation stands between them.
        self._f_applied = self.forcing
        self._f_prev_used = self.forcing

        if self.obstacles is None:
            # Update ghost cells for intermediate velocity before divergence computation
            self.apply_bc_uvw()  # Fused boundary conditions

            # ========== PROJECTION STEP ==========
            # Step 1: Compute divergence of intermediate velocity
            div = compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                     self.dx, self.dy, self.dz_f_c)

            # Step 2: Solve the Poisson equation. Incremental: the unknown is the
            # pressure CORRECTION p', not the whole pressure. Non-incremental
            # (legacy): it is the whole pressure and p^n never entered the momentum
            # step, so nothing is accumulated.
            p_corr = self._solve_pressure(div / dt)

            # Diagnostic: check pressure solution (only every 100 steps to minimize GPU-CPU sync overhead)
            if self.current_step % 100 == 0:
                if torch.any(torch.isnan(p_corr)) or torch.any(torch.isinf(p_corr)):
                    print(f"WARNING: Pressure has NaN or Inf values at step {self.current_step}!", flush=True)

            # Step 3: Project velocity to divergence-free field: u = u* - dt*∇p'
            # (dt_t is a 0-D tensor — see the implicit-diffusion call above — so the
            # compiled projection does not recompile when the adaptive dt changes.)
            self.u, self.v, self.w = project_velocity(self.u, self.v, self.w, p_corr,
                                                       self.nx, self.ny, self.nz,
                                                       self.dx, self.dy, self.dz_c_c, self.dz_f_c, dt_t)

        # Step 4: accumulate the pressure, p^{n+1} = p^n + p'. The correction
        # carries valid ghosts from the Poisson solve (periodic x/y, Neumann z)
        # and the boundary condition is linear, so the sum has valid ghosts too.
        # p' has zero mean because the singular (0,0) mode is pinned, so the
        # accumulated pressure cannot drift.
        if self.incremental_pressure:
            self.p = self.p + p_corr
        else:
            self.p = p_corr

        # Reapply boundary conditions after projection
        self.apply_bc_uvw()  # Fused boundary conditions

        # Report the achieved bulk velocity: it should equal U_bulk to round-off,
        # since the shift above set it exactly and the projection cannot move it.
        u_bulk_current = compute_bulk_velocity(self.u, self.cell_vol_ratio, self.total_volume)

        return u_bulk_current, self.forcing

    def _force_and_project_obstacles(self, dt, dt_t, f_lag):
        """Flow-rate correction + no-slip on the solids + projection, n_iter times.

        f_lag is the body force already applied in the momentum step. The shift acts on fluid nodes only. It is then no longer divergence-free
        (it stops at the building walls), but the projection still cannot move
        the volume mean of u -- grad p averages to zero over a periodic box -- so
        imposing the flow rate just before it remains exact. U_bulk is the
        SUPERFICIAL velocity (volume flux / total area, solids included).

        Returns the accumulated pressure correction.
        """
        ob = self.obstacles
        p_total, shift = None, 0.0
        for _ in range(ob.n_iter):
            ob.enforce(self.u, self.v, self.w)
            if self.pressure_gradient is None and not self.freeze_forcing:
                du = (self.U_bulk - compute_bulk_velocity(
                    self.u, self.cell_vol_ratio, self.total_volume)
                      ) * self.total_volume / ob.fluid_volume_u
                ob.add_uniform(self.u, du)
                shift = shift + du
            self.apply_bc_uvw()
            div = compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                     self.dx, self.dy, self.dz_f_c)
            p_corr = self._solve_pressure(div / dt)
            project_velocity(self.u, self.v, self.w, p_corr, self.nx, self.ny, self.nz,
                             self.dx, self.dy, self.dz_c_c, self.dz_f_c, dt_t)
            # clone: the FFT solver returns its reusable workspace
            p_total = p_corr.clone() if p_total is None else p_total + p_corr
        self.forcing = f_lag + shift / dt
        return p_total

    def step_rk3(self, dt):
        """
        Low-storage RK3 time stepping scheme (FUTURE IMPLEMENTATION).

        This is a placeholder for a low-storage Runge-Kutta 3 scheme
        to be implemented with user-provided coefficients.

        Low-storage RK3 schemes require only 2 storage locations for the solution
        and intermediate stages, making them memory-efficient for large simulations.

        Typical schemes:
        - Williamson (1980) RK3
        - Wray RK3
        - Other low-storage variants

        Args:
            dt: Time step size

        Returns:
            u_bulk_current: Current bulk velocity
            forcing: Applied forcing term

        TODO: Implement with user-provided RK3 coefficients (alpha, beta, gamma)
        """
        raise NotImplementedError("RK3 scheme not yet implemented. Use 'AB2', 'IMEX', or 'FE' time stepping.")

    def _append_timeseries(self, timeseries_data):
        """Append the buffered diagnostics to timeseries.npz and empty the buffer."""
        # Save accumulated time series data to binary file
        if timeseries_data['index'] > 0:
            npz_file = os.path.join(self.results_folder, 'timeseries.npz')

            # Extract filled portion of arrays
            n_filled = timeseries_data['index']
            chunk_step = timeseries_data['step'][:n_filled]
            chunk_time = timeseries_data['time'][:n_filled]
            chunk_u_bulk = timeseries_data['u_bulk'][:n_filled]
            chunk_u_tau = timeseries_data['u_tau'][:n_filled]
            chunk_forcing = timeseries_data['forcing'][:n_filled]
            chunk_drag = timeseries_data['canopy_drag_x'][:n_filled]
            chunk_u_tau_tip = timeseries_data['u_tau_tip'][:n_filled]

            # Append to existing file or create new one
            if os.path.exists(npz_file):
                # Load existing data
                existing = np.load(npz_file)
                # Concatenate with new chunk
                all_step = np.concatenate([existing['step'], chunk_step])
                all_time = np.concatenate([existing['time'], chunk_time])
                all_u_bulk = np.concatenate([existing['u_bulk'], chunk_u_bulk])
                all_u_tau = np.concatenate([existing['u_tau'], chunk_u_tau])
                all_forcing = np.concatenate([existing['forcing'], chunk_forcing])
                # Backward compatibility: older files lack the canopy keys
                n_prev = len(existing['step'])
                prev_drag = existing['canopy_drag_x'] if 'canopy_drag_x' in existing \
                    else np.zeros(n_prev)
                prev_tip = existing['u_tau_tip'] if 'u_tau_tip' in existing \
                    else np.zeros(n_prev)
                all_drag = np.concatenate([prev_drag, chunk_drag])
                all_u_tau_tip = np.concatenate([prev_tip, chunk_u_tau_tip])
                extra = {k: np.concatenate([existing[k] if k in existing else np.zeros(n_prev),
                                            timeseries_data[k][:n_filled]])
                         for k in ('form_drag', 'fric_drag')}
            else:
                # First save - use chunk data directly
                all_step = chunk_step
                all_time = chunk_time
                all_u_bulk = chunk_u_bulk
                all_u_tau = chunk_u_tau
                all_forcing = chunk_forcing
                all_drag = chunk_drag
                all_u_tau_tip = chunk_u_tau_tip
                extra = {k: timeseries_data[k][:n_filled] for k in ('form_drag', 'fric_drag')}
            if self.obstacles is None:
                extra = {}

            # Save to binary file (compressed for efficiency)
            np.savez_compressed(npz_file,
                               step=all_step,
                               time=all_time,
                               u_bulk=all_u_bulk,
                               u_tau=all_u_tau,
                               forcing=all_forcing,
                               canopy_drag_x=all_drag,
                               u_tau_tip=all_u_tau_tip, **extra)

            # Reset index for next chunk
            timeseries_data['index'] = 0

    def _rotate_checkpoint(self):
        """Keep the previous checkpoint, and only that one, as *_prev.npz.

        Field and statistics are rotated together so each pair is consistent, and
        a job killed while writing still leaves a complete checkpoint behind.
        """
        names = ['fields.npz', 'sgs_stats.npz']
        if self.turbulence_stats is not None:
            names.append(os.path.basename(self.stats_state_path))
        for name in names:
            path = os.path.join(self.results_folder, name)
            prev = path[:-len('.npz')] + '_prev.npz'
            if os.path.exists(path):
                os.replace(path, prev)
            elif os.path.exists(prev):
                os.remove(prev)         # would belong to an older field

    def _save_sgs_stats(self):
        if self.sgs is not None:
            self.sgs.save(os.path.join(self.results_folder, 'sgs_stats.npz'), self.z_c, self.z_f)

    def run_simulation(self):
        import time

        # Select time stepping method based on configuration
        if self.time_scheme == 'IMEX':
            step_function = self.step_imex
            scheme_name = "IMEX (AB2 + Implicit z-diffusion)"
        elif self.time_scheme == 'FE':
            step_function = self.step_forward_euler
            scheme_name = "Forward Euler (Explicit)"
        elif self.time_scheme == 'RK3':
            step_function = self.step_rk3
            scheme_name = "Low-Storage RK3 (Future Implementation)"
        else:
            raise ValueError(f"Unknown time stepping scheme: {self.time_scheme}. Use 'IMEX', 'FE', or 'RK3' (future).")

        # Compute friction velocity from Re_tau for grid display.
        # Canopy convention: Re_tau uses H = outer region height = Lz - h.
        # Open channel without canopy: full height; closed channel: half height.
        # Obstacles: Re_tau = u_tau h / nu, the urban-canopy convention.
        if self.canopy is not None:
            delta = self.Lz - self.canopy_h
        elif self.obstacles is not None:
            delta = self.obstacles.h_max
        elif self.top_wall_bc_type == 'neumann':
            delta = self.Lz
        else:
            delta = self.Lz / 2.0
        u_tau_target = self.Re_tau * self.nu / delta

        # Compute grid spacings in friction units
        dz_min = torch.min(self.dz_f).item()
        dz_max = torch.max(self.dz_f).item()
        dx_plus = self.dx * u_tau_target / self.nu
        dy_plus = self.dy * u_tau_target / self.nu
        dz_min_plus = dz_min * u_tau_target / self.nu
        dz_max_plus = dz_max * u_tau_target / self.nu

        # Print initial header
        print("="*90, flush=True)
        print(f"Time stepping scheme: {scheme_name}", flush=True)
        print(f"Grid: {self.nx}×{self.ny}×{self.nz}  |  Domain: {self.Lx:.2f}×{self.Ly:.2f}×{self.Lz:.2f}  |  " +
              f"dx={self.dx:.3f}, dy={self.dy:.3f}, dz_min={dz_min:.3f}, dz_max={dz_max:.3f}  |  " +
              f"dx⁺={dx_plus:.1f}, dy⁺={dy_plus:.1f}, dz⁺_min={dz_min_plus:.1f}, dz⁺_max={dz_max_plus:.1f}", flush=True)
        print("="*90, flush=True)
        self._audit_dtypes()
        print("="*90, flush=True)
        header = (f"{'Step':>6} {'Time':>10} {'dt':>10} {'max(div)':>12} "
                  f"{'u_bulk':>10} {'u_tau':>10} {'forcing':>12}")
        if self.canopy is not None:
            header += f" {'canopy_Fx':>12} {'u_tau_tip':>10}"
        if self.obstacles is not None:
            header += f" {'form_drag':>10} {'fric_drag':>10} {'u_tau_tot':>10} {'leak':>9}"
        if self.sgs is not None:
            header += f" {'nut/nu':>8}"
        print(header, flush=True)
        print("="*90, flush=True)
        
        # Wall-time tracking
        start_time = time.time()
        last_walltime_print = start_time

        # Time series data collection (pre-allocated for efficiency)
        # Allocate arrays for data between saves (chunk size: n_save // n_out + 1)
        chunk_size = self.n_save // self.n_out + 1
        timeseries_data = {
            'step': np.zeros(chunk_size, dtype=np.int32),
            'time': np.zeros(chunk_size, dtype=np.float64),
            'u_bulk': np.zeros(chunk_size, dtype=np.float64),
            'u_tau': np.zeros(chunk_size, dtype=np.float64),
            'forcing': np.zeros(chunk_size, dtype=np.float64),
            'canopy_drag_x': np.zeros(chunk_size, dtype=np.float64),
            'u_tau_tip': np.zeros(chunk_size, dtype=np.float64),
            'form_drag': np.zeros(chunk_size, dtype=np.float64),
            'fric_drag': np.zeros(chunk_size, dtype=np.float64),
            'index': 0  # Current fill index
        }
        
        failed = False
        step = self.initial_step
        while step < self.n_steps and self.time < self.t_max:
            step += 1
            self.current_step = step  # Update instance variable for diagnostics
            # Print header every 10*n_out steps (but not at step 0, already printed)
            if step > 0 and step % (10 * self.n_out) == 0:
                print(header, flush=True)

                # Print wall-time every 10*n_out steps
                current_time = time.time()
                elapsed = current_time - last_walltime_print
                total_elapsed = current_time - start_time
                print(f"  Wall-time: {elapsed:.2f}s (last {10*self.n_out} steps), {total_elapsed:.2f}s (total)", flush=True)
                last_walltime_print = current_time

            # Adaptive timestep: update dt based on CFL condition
            if self.dt_update_interval > 0 and step % self.dt_update_interval == 0 and step > 0:
                dt_new = self.compute_cfl_dt()
                # Only update if change is significant (>5%)
                if abs(dt_new - self.dt) / self.dt > 0.05:
                    self.dt = dt_new
            
            # Run timestep and get diagnostics
            u_bulk, forcing = step_function(self.dt)

            # Update total simulated time
            self.time += self.dt

            # Compute diagnostics only when needed (every n_out steps)
            # This avoids GPU-CPU synchronization on every iteration
            if step % self.n_out == 0:
                # Compute diagnostics (triggers GPU-CPU sync)
                div_final = compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                                self.dx, self.dy, self.dz_f)
                max_div = torch.max(torch.abs(div_final)).item()
                u_tau = compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)

                # Convert to scalars for storage
                u_bulk_scalar = u_bulk.item() if torch.is_tensor(u_bulk) else u_bulk
                u_tau_scalar = u_tau.item() if torch.is_tensor(u_tau) else u_tau
                forcing_scalar = forcing.item() if torch.is_tensor(forcing) else forcing

                # Discrete momentum-balance check (should be 1.0 exactly).
                _mb = self.momentum_balance()
                if _mb is not None:
                    print(f"  momentum balance: f_applied*delta/tau_wall = {_mb['ratio']:.6f}"
                          f"   (using the REPORTED forcing: {_mb['ratio_reported']:.6f})",
                          flush=True)

                # Canopy diagnostics: streamwise drag on the fluid and the
                # equilibrium estimate of the friction velocity at the canopy
                # tip, u_tau,tip = sqrt(forcing * (Lz - h)) (momentum balance
                # above the tip; rigorous Re_tau,out comes from the total
                # stress profile in post-processing)
                if self.canopy is not None:
                    canopy_drag_x_scalar = self.canopy_drag[0].item()
                    u_tau_tip_scalar = math.sqrt(max(forcing_scalar * (self.Lz - self.canopy_h), 0.0))
                else:
                    canopy_drag_x_scalar = 0.0
                    u_tau_tip_scalar = 0.0

                # Collect time series data (pre-allocated array indexing)
                idx = timeseries_data['index']
                timeseries_data['step'][idx] = step
                timeseries_data['time'][idx] = self.time
                timeseries_data['u_bulk'][idx] = u_bulk_scalar
                timeseries_data['u_tau'][idx] = u_tau_scalar
                timeseries_data['forcing'][idx] = forcing_scalar
                timeseries_data['canopy_drag_x'][idx] = canopy_drag_x_scalar
                timeseries_data['u_tau_tip'][idx] = u_tau_tip_scalar
                if self.obstacles is not None:
                    ob = self.obstacles      # per unit plan area, comparable to u_tau^2
                    form_drag = ob.form_drag_profile(self.p).sum().item() / (self.Lx * self.Ly)
                    fric_drag = ob.friction_drag_profile(self.u, self.nu).sum().item() / (self.Lx * self.Ly)
                    obstacle_leak = ob.leak(self.u, self.v, self.w).item()
                    timeseries_data['form_drag'][idx] = form_drag
                    timeseries_data['fric_drag'][idx] = fric_drag
                timeseries_data['index'] += 1

            # Collect turbulence statistics if enabled and conditions met
            if self.n_stats > 0 and self.time >= self.t_stats and step % self.n_stats == 0:
                # Use u_tau from diagnostics if just computed, otherwise compute it
                # Keep u_tau as tensor on device to avoid GPU-CPU transfer
                if step % self.n_out == 0:
                    # u_tau already computed in diagnostics block above, still a tensor
                    u_tau_for_stats = u_tau
                else:
                    # Compute u_tau (stays on device as tensor)
                    u_tau_for_stats = compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)

                # Print message only when starting collection
                if self.turbulence_stats.n_samples == 0:
                    print(f"  [Stats] Starting statistics collection at t = {self.time:.3f}", flush=True)

                # Canopy drag profile from this step's IBM forcing (ring i <-> interior cell i)
                fx_prof = None
                if self.canopy is not None:
                    fx_prof = torch.zeros(self.nz, dtype=torch.float64, device=self.device)
                    fx_prof[:self.canopy.n_rings] = self.canopy.last_fx_rings

                # Accumulate statistics (all operations stay on device)
                if self.obstacles is not None:
                    self.turbulence_stats.accumulate_statistics(
                        self.u, self.v, self.w, self.p, self.forcing)
                else:
                    self.turbulence_stats.accumulate_statistics(self.u, self.v, self.w, u_tau_for_stats,
                                                                fx_profile=fx_prof)
                if self.sgs is not None:
                    self.sgs.accumulate()

            # Save time series data and flow fields every n_save steps
            if step % self.n_save == 0:
                # Check for NaN/Inf in solution (only at save points to minimize overhead)
                if (torch.any(torch.isnan(self.u)) or torch.any(torch.isinf(self.u)) or
                    torch.any(torch.isnan(self.v)) or torch.any(torch.isinf(self.v)) or
                    torch.any(torch.isnan(self.w)) or torch.any(torch.isinf(self.w)) or
                    torch.any(torch.isnan(self.p)) or torch.any(torch.isinf(self.p))):
                    print(f"\n{'='*90}", flush=True)
                    print(f"ERROR: NaN or Inf detected in solution at step {step}, time = {self.time:.6f}", flush=True)
                    print(f"{'='*90}\n", flush=True)
                    # Save current state before breaking
                    u_tau_error = compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
                    u_bulk_error = compute_bulk_velocity(self.u, self.cell_vol_ratio, self.total_volume)
                    forcing_error = (self.U_bulk - u_bulk_error) / self.dt
                    save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                                    self.Lx, self.Ly, step, self.time,
                                    u_tau_error.item() if torch.is_tensor(u_tau_error) else u_tau_error,
                                    forcing_error.item() if torch.is_tensor(forcing_error) else forcing_error,
                                    self.results_folder, 'fields_error.npz')
                    print("Error state saved to fields_error.npz", flush=True)
                    failed = True
                    break  # Exit simulation loop

                # Compute diagnostics for saving if not already computed this step
                if step % self.n_out != 0:
                    u_tau = compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
                    u_tau_scalar = u_tau.item() if torch.is_tensor(u_tau) else u_tau
                    forcing_scalar = forcing.item() if torch.is_tensor(forcing) else forcing

                # Discrete momentum-balance check (should be 1.0 exactly).
                _mb = self.momentum_balance()
                if _mb is not None:
                    print(f"  momentum balance: f_applied*delta/tau_wall = {_mb['ratio']:.6f}"
                          f"   (using the REPORTED forcing: {_mb['ratio_reported']:.6f})",
                          flush=True)

                self._append_timeseries(timeseries_data)

                # Save flow fields (use scalar versions)
                self._rotate_checkpoint()
                save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                                self.Lx, self.Ly, step, self.time, u_tau_scalar, forcing_scalar,
                                self.results_folder, 'fields.npz')

                # Save statistics state checkpoint if statistics are being collected
                if self.turbulence_stats is not None and self.turbulence_stats.n_samples > 0:
                    self.turbulence_stats.save_state(self.stats_state_path)
                    self._save_sgs_stats()

            # Archived snapshot (kept, not overwritten; independent of n_save)
            if self.n_snapshot > 0 and step % self.n_snapshot == 0:
                u_tau_snap = compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
                forcing_snap = forcing.item() if torch.is_tensor(forcing) else forcing
                snap_name = f'fields_t{self.time:09.3f}.npz'
                save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                                self.Lx, self.Ly, step, self.time,
                                u_tau_snap.item() if torch.is_tensor(u_tau_snap) else u_tau_snap,
                                forcing_snap, self.results_folder, snap_name)
                print(f"  [Snapshot] Saved {snap_name}", flush=True)

            # Print stats only every n_out steps
            if step % self.n_out == 0:
                row = (f"{step:6d} {self.time:10.6f} {self.dt:10.6f} {max_div:12.3e} "
                       f"{u_bulk_scalar:10.6f} {u_tau_scalar:10.6f} {forcing_scalar:12.3e}")
                if self.canopy is not None:
                    row += f" {canopy_drag_x_scalar:12.4e} {u_tau_tip_scalar:10.6f}"
                if self.obstacles is not None:
                    row += (f" {form_drag:10.6f} {fric_drag:10.6f} "
                            f"{self.obstacles.friction_velocity(forcing_scalar):10.6f} {obstacle_leak:9.2e}")
                if self.sgs is not None:
                    row += f" {(self.sgs.nu_t[1:-1, 1:-1, 1:-1].mean() / self.nu).item():8.4f}"
                print(row, flush=True)
        
        # Print header
        total_wall_time = time.time() - start_time
        print(f"{'='*90}", flush=True)
        print(f"Simulation complete: {step} steps, total time = {self.time:.6f}, final dt = {self.dt:.6f}", flush=True)
        print(f"Total wall time: {total_wall_time:.2f}s", flush=True)
        print("="*90 + "\n", flush=True)

        # Bring the rolling checkpoint up to the last step, so that the field and
        # the statistics state saved below always belong together and --continue
        # neither repeats nor skips samples.
        if not failed and step > self.initial_step and step % self.n_save != 0:
            self._append_timeseries(timeseries_data)
            self._rotate_checkpoint()
            save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                             self.Lx, self.Ly, step, self.time,
                             compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type),
                             self.forcing, self.results_folder, 'fields.npz')

        # Finalize and save turbulence statistics if enabled. Not after a blow-up:
        # that would replace the last good statistics state with a poisoned one.
        if not failed and self.turbulence_stats is not None and self.turbulence_stats.n_samples > 0:
            n_samples = self.turbulence_stats.n_samples
            print(f"\nFinalizing turbulence statistics ({n_samples} samples collected)...", flush=True)
            # Save final state checkpoint before finalizing
            self.turbulence_stats.save_state(self.stats_state_path)
            # Save finalized statistics
            self.turbulence_stats.save_statistics(self.stats_output_path)
            self._save_sgs_stats()

        u_profile = self.u[0, 0, :]
        plot_profile(u_profile, self.z_c, 'u', 'z', 'Final velocity profile',
                     'u_profile_final.png', self.results_folder)

        # Final save at end of simulation
        u_tau_final = compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
        u_bulk_final = compute_bulk_velocity(self.u, self.cell_vol_ratio, self.total_volume)
        forcing_final = (self.U_bulk - u_bulk_final) / self.dt
        if self.obstacles is not None or self.pressure_gradient is not None:
            forcing_final = self.forcing
        save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                        self.Lx, self.Ly, step, self.time, u_tau_final, forcing_final,
                        self.results_folder, 'fields_final.npz')