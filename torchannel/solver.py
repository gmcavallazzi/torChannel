import math
import os
import shutil
import time

import numpy as np
import torch
import yaml

from torchannel import _jit, operators, stencils
from torchannel.initflow import (
    initialize_flow,
    initialize_flow_from_file,
    initialize_flow_interpolated,
)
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
    diffuse_z_,
)
from torchannel.projection import build_poisson_matrix, project_velocity, solve_poisson
from torchannel.parallel import Slabs, fill_periodic, from_environment
from torchannel.projection_fft import (
    initialize_fft_solver, initialize_slab_solver, solve_poisson_fft, solve_poisson_slabs)
from torchannel.timeseries import TimeSeries
from torchannel.turbstats import TurbulenceStats
from torchannel.utils import (
    compute_bulk_velocity,
    compute_divergence,
    compute_u_tau,
    generate_double_stretched_grid,
    generate_grid,
    generate_hybrid_grid,
    max_neighbour_ratio,
    plot_grid,
    plot_profile,
    save_flow_fields,
    save_grid_csv,
)

# Neighbouring cells may differ in height by at most this factor (warning only).
MAX_NEIGHBOUR_RATIO = 1.08

# Layer-2 torch.compile (see operators.py): also fuse the remaining per-step
# helpers — divergence, bulk velocity, and the projection correction. Opt-in via
# TORCHANNEL_COMPILE=1 (needs CC=gcc; run under PYTORCH_JIT=0). project_velocity
# is given dt as a 0-D tensor at the call site so a varying dt does not recompile.
if os.environ.get("TORCHANNEL_COMPILE", "0") == "1":
    compute_divergence = torch.compile(compute_divergence)
    compute_bulk_velocity = torch.compile(compute_bulk_velocity)
    project_velocity = torch.compile(project_velocity)


@_jit.script
def apply_bc_all(u: torch.Tensor, v: torch.Tensor, w: torch.Tensor, top_wall_bc_type: str = 'dirichlet',
                 slabs=None) -> None:
    """
    Boundary conditions on the three velocity components, into their ghost layers.

    - Periodic in x and y: every field has a ghost plane at both ends (u at 0 and
      nx+1, v at 0 and ny+1 too). With `slabs` on several processes the planes of the
      cut axis come from the neighbours instead, in one message per side.
    - Bottom wall (z=0): always no-slip, u = v = w = 0
    - Top wall (z=Lz): 'dirichlet' (no-slip) u = v = w = 0, or 'neumann' (free-slip)
      du/dz = dv/dz = 0, w = 0
    """
    fill_periodic(slabs, u, v, w)
    # z: the bottom wall is always Dirichlet, the top one depends on the type
    for f in (u, v):
        f[:, :, 0] = -f[:, :, 1]                  # no-slip
        if top_wall_bc_type == 'neumann':
            f[:, :, -1] = f[:, :, -2]             # free-slip
        else:
            f[:, :, -1] = -f[:, :, -2]
    # w = 0 at both walls, also with a free-slip top
    w[:, :, 0] = 0.0
    w[:, :, -1] = 0.0


class ChannelFlow:
    """Incompressible flow between z = 0 and z = Lz, periodic in x and y.

    Built from a YAML file (docs/CONFIG_GUIDE.md). run_simulation() runs it to the
    end; step_imex(dt) advances one step, for callers with a loop of their own.
    """

    # ------------------------------------------------------------------ setup

    def __init__(self, config_file='config.yaml', transport=None):
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        torch.set_default_dtype(torch.float64)

        self._setup_device(config)
        self._setup_precision(config)
        self._read_flow(config)
        self._setup_slabs(config, transport)
        self._wall_velocity = None  # blowing/suction, see set_wall_velocity()
        self._read_time(config)
        restart = self._setup_output(config)
        self._build_grid(config)
        self._build_models(config)
        self._load_initial_field(config, restart)
        self._setup_pressure(config)
        self._setup_statistics(config)
        self._start_from_divergence_free(config, restart)

        self.rhs_prev = None        # explicit right-hand sides of the last step, for AB2
        self._rhs_buffers = None    # the two alternating sets for stencils.momentum_rhs_imex_
        # Hold the body force fixed. Not a config option: the temporal-order test
        # uses it to take the flow-rate constraint out of the scheme.
        self.freeze_forcing = False
        # 0-D device scalars the step reuses, refreshed with fill_(). Building them
        # with torch.as_tensor(x, device=cuda) every step is a blocking host->device
        # copy: the CPU waits for the GPU queue to drain and cannot run ahead.
        self._dt_t = torch.zeros((), device=self.device, dtype=torch.float64)
        self._dt_rk = [torch.zeros((), device=self.device, dtype=torch.float64) for _ in range(3)]
        self._coefs = {}            # per call site: the increment's weights, on the device
        self._ramp_t = torch.zeros((), device=self.device, dtype=torch.float64)

    def _setup_device(self, config):
        name = config.get('compute', {}).get('device', 'auto')
        if name == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        if name == 'auto':
            name = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device('cuda' if name == 'cuda' else 'cpu')
        # One fused kernel for the explicit terms on the GPU, separate ones on the CPU.
        self._use_fused = self.device.type == 'cuda'

        print(f"\n{'='*80}", flush=True)
        print(f"Device: {self.device}", flush=True)
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
            # TF32 stays off: the hot path has no matmul for it to speed up, and it
            # would degrade the one there is, the RKPM moment solve in canopy.py.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        print(f"{'='*80}\n", flush=True)

    def _setup_precision(self, config):
        """Choose the dtypes.

        dtype          u, v, w, p, the right-hand sides and the operators on them
        dtype_poisson  FFT + wall-normal sweep
        dtype_acc      reductions, statistics, flow-rate constraint: always float64

        The global default stays float64 on purpose: nearly everything that must be
        float64 (grid metrics, running sums, canopy geometry, FFT tables) comes from
        an un-annotated factory call. Only the 3-D fields are typed explicitly.
        """
        valid = ('float64', 'mixed', 'float32')
        self.precision = str(config.get('compute', {}).get('precision', 'float64')).lower()
        if self.precision in ('float16', 'half', 'bfloat16', 'bf16'):
            raise ValueError(
                f"compute.precision: {self.precision!r} is not usable here. "
                f"Half precision overflows on this discretisation: "
                f"1/dz_min^2 reaches ~6e6 on a Re_tau=550 grid, against an "
                f"fp16 maximum of 65504. Use one of {valid}.")
        if self.precision not in valid:
            raise ValueError(
                f"Invalid compute.precision: {self.precision!r}. Must be one of {valid}")

        # 'mixed' keeps the pressure solve in float64: its z-operator is
        # ill-conditioned at the lowest horizontal wavenumbers (kappa ~ 6e7), worth
        # ~1e-5 relative error in the largest scales in float32. The implicit
        # z-diffusion is diagonally dominant (kappa ~ 1.7) and safe in float32.
        self.dtype = torch.float64 if self.precision == 'float64' else torch.float32
        self.dtype_poisson = torch.float32 if self.precision == 'float32' else torch.float64
        self.dtype_acc = torch.float64
        if self.precision != 'float64':
            print(f"Precision: {self.precision}  (fields={self.dtype}, "
                  f"poisson={self.dtype_poisson}, accumulators={self.dtype_acc})",
                  flush=True)
            print(f"{'='*80}\n", flush=True)

    def _read_flow(self, config):
        """Domain, viscosity, forcing and the top wall."""
        grid = config['grid']
        self.nx, self.ny = grid['nx'], grid['ny']
        self.nz = grid.get('nz')        # hybrid/double grids: the sum of their regions
        self.Lx, self.Ly, self.Lz = (config['domain'][k] for k in ('Lx', 'Ly', 'Lz'))
        self.dx = self.Lx / self.nx
        self.dy = self.Ly / self.ny

        self.stretching_type = config['domain'].get('stretching_type', 'symmetric')
        if self.stretching_type not in ('symmetric', 'bottom', 'uniform', 'hybrid', 'double'):
            raise ValueError(f"Invalid stretching type: {self.stretching_type}. Must be 'symmetric', 'bottom', 'uniform', 'hybrid', or 'double'")

        flow = config['flow']
        self.nu = 1.0 / flow['Re']
        self.Re_tau = flow['Re_tau']
        self.U_bulk = flow['U_bulk']
        # flow.gamma shapes the symmetric and bottom grids only
        self.gamma = flow['gamma'] if self.stretching_type in ('symmetric', 'bottom') \
            else flow.get('gamma', 0.0)
        # Constant body force (per unit mass) instead of constant flow rate.
        # Fixes u_tau a priori; U_bulk is then only the initial bulk velocity.
        self.pressure_gradient = flow.get('pressure_gradient', None)
        if self.pressure_gradient is not None:
            self.pressure_gradient = float(self.pressure_gradient)
            print(f"Forcing: constant pressure gradient {self.pressure_gradient:.6g} "
                  f"(U_bulk only sets the initial field)", flush=True)
        self.forcing = 0.0          # body force of the last step

        self.top_wall_bc_type = config.get('boundary_conditions', {}).get(
            'top_wall', {}).get('type', 'dirichlet')
        if self.top_wall_bc_type not in ('dirichlet', 'neumann'):
            raise ValueError(f"Invalid top wall BC type: {self.top_wall_bc_type}. Must be 'dirichlet' or 'neumann'")
        print(f"Top wall BC type: {self.top_wall_bc_type}", flush=True)

    def _setup_slabs(self, config, transport):
        """The slab of this process. One process holds the whole domain; a launcher
        that starts several (torchannel.parallel.from_environment) gives each a slab
        of z-pencils on its own GPU, cut along `compute.slabs`: x, y, or by default
        the horizontal axis with more points. From here on nx, ny are those of the
        slab and nx_all, ny_all those of the domain; dx, dy, Lx, Ly are the domain's."""
        transport = from_environment() if transport is None else transport
        cut = str(config.get('compute', {}).get('slabs', 'auto')).lower()
        if cut not in ('auto', 'x', 'y'):
            raise ValueError(f"compute.slabs: {cut!r} is not 'x', 'y' or 'auto'")
        axis = {'x': 0, 'y': 1}.get(cut, 0 if self.nx >= self.ny else 1)
        self.slabs = Slabs(transport, axis)
        self.nx_all, self.ny_all = self.nx, self.ny
        if self.slabs.size == 1:
            return
        mine = self.slabs.part((self.nx, self.ny)[axis])
        if mine.stop - mine.start < 2:
            raise ValueError(f"{self.slabs.size} processes are too many for {(self.nx, self.ny)[axis]} "
                             f"points along {'xy'[axis]}")
        if axis == 0:
            self.nx = mine.stop - mine.start
        else:
            self.ny = mine.stop - mine.start
        print(f"Process {self.slabs.rank} of {self.slabs.size}: {'xy'[axis]} from {mine.start} to "
              f"{mine.stop} of the {self.nx_all} x {self.ny_all} x nz domain", flush=True)

    def _read_time(self, config):
        """Time stepping."""
        time_cfg = config['time']
        self.dt = time_cfg['dt']
        self.n_steps = time_cfg['n_steps']
        self.t_max = time_cfg.get('t_max', 1000.0)
        self.cfl_target = time_cfg['CFL_target']
        self.dt_update_interval = time_cfg.get('dt_update_interval', 0)
        self.dt_max = time_cfg.get('dt_max', 0.01)
        self.dt_min = time_cfg.get('dt_min', 0.0001)

        # AB2: AB2 + Crank-Nicolson in z ('IMEX' is the old name, kept as an alias).
        # RK3: low-storage RK3 (Spalart, Moser & Rogers 1991, as CaNS), Crank-Nicolson in
        # z in every substep. FE: forward Euler, for tests and small cases.
        scheme = time_cfg.get('scheme', 'AB2')
        scheme = 'AB2' if scheme == 'IMEX' else scheme
        if scheme not in ('AB2', 'RK3', 'FE'):
            raise ValueError(f"Unknown time.scheme: {scheme!r}. Must be 'AB2' (or 'IMEX'), 'RK3' or 'FE'")
        self.time_scheme = scheme
        on = [k for k in ('les', 'obstacles', 'canopy') if config.get(k, {}).get('enabled', False)]
        if scheme == 'FE':
            needs = on + (['flow.pressure_gradient'] if self.pressure_gradient is not None else [])
            if needs:
                raise ValueError(f"{', '.join(needs)} requires time.scheme: AB2 (IMEX)")
        if scheme == 'RK3':
            # A forcing defined at the RK substeps is not the AB2 constraint force, and the
            # obstacles' masked Crank-Nicolson solve has no substep coefficients yet.
            needs = [k for k in on if k in ('obstacles', 'canopy')]
            if needs:
                raise ValueError(f"{', '.join(needs)} requires time.scheme: AB2 (IMEX); "
                                 f"RK3 supports the plain channel and LES")

    def _setup_output(self, config):
        """Output intervals and results folder. Returns True if this is a restart."""
        out = config.get('output', {})
        self.results_folder = out.get('results_folder', 'results')
        if self.slabs.size > 1:     # one folder per slab; torchannel.merge puts them together
            self.results_folder = os.path.join(
                self.results_folder, f'slab{self.slabs.rank}of{self.slabs.size}')
        # print_interval and slice_interval are the old names
        self.n_out = out.get('n_out', out.get('print_interval', 10))
        self.n_save = out.get('n_save', out.get('slice_interval', 100))
        # every n_snapshot steps, keep a fields_t<time>.npz besides the rolling
        # fields.npz checkpoint; 0 = never
        self.n_snapshot = out.get('n_snapshot', 0)
        # every t_movie of time, the scalars alone up to movie_zmax: movie_t<time>.npz,
        # small enough to write often (films), not something to restart from
        self.t_movie = float(out.get('t_movie', 0.0))
        self.movie_zmax = out.get('movie_zmax')
        self._next_movie = None
        os.makedirs(self.results_folder, exist_ok=True)
        if self.slabs.size > 1:     # what torchannel.merge needs to know
            mine = self.slabs.part((self.nx_all, self.ny_all)[self.slabs.axis])
            np.savez(os.path.join(self.results_folder, 'slab.npz'), axis=self.slabs.axis,
                     start=mine.start, stop=mine.stop, rank=self.slabs.rank, size=self.slabs.size)

        # 'interpolate' reads a field from ANOTHER grid: a fresh start, not a restart.
        init = config['initialization']
        restart = (init.get('field_file', None) is not None
                   and init.get('type', 'parabolic') != 'interpolate')
        if restart:
            print(f"Restart detected: Preserving existing files in {self.results_folder}", flush=True)
            print("  Timeseries data will be appended if it exists", flush=True)
        elif out.get('clean_results_on_fresh_start', False):
            print(f"Fresh start: Cleaning results folder: {self.results_folder}", flush=True)
            for entry in os.scandir(self.results_folder):
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path)
                else:
                    os.unlink(entry.path)
        else:
            print(f"Fresh start: Preserving existing files in {self.results_folder} (clean_results_on_fresh_start=False)", flush=True)
        return restart

    def _build_grid(self, config):
        """Wall-normal grid, its metrics and the cell volumes."""
        grid, domain = config['grid'], config['domain']
        if self.stretching_type == 'hybrid':        # uniform, then stretched
            nz_uniform = grid.get('nz_uniform', 75)
            nz_stretched = grid.get('nz_stretched', 75)
            z_transition = domain.get('z_transition', 0.25)
            gamma_stretched = domain.get('gamma_stretched', 1.8)
            print("Generating hybrid grid:", flush=True)
            print(f"  Uniform region: nz={nz_uniform}, z ∈ [0, {z_transition}]", flush=True)
            print(f"  Stretched region: nz={nz_stretched}, z ∈ [{z_transition}, {self.Lz}], gamma={gamma_stretched}", flush=True)
            metrics = generate_hybrid_grid(nz_uniform, nz_stretched, z_transition, self.Lz,
                                           gamma_stretched, device=self.device)
        elif self.stretching_type == 'double':      # clustered at the bed and the canopy tips
            metrics = generate_double_stretched_grid(
                grid.get('nz_canopy', 100), grid.get('nz_outer', 200),
                domain.get('z_transition', 0.25), self.Lz,
                domain.get('gamma_canopy', 2.0), domain.get('gamma_outer', 'auto'),
                device=self.device,
                dz_bed=domain.get('dz_bed'), dz_tip=domain.get('dz_tip'))
        else:
            if self.nz is None:
                raise KeyError("grid.nz is required for this stretching type")
            metrics = generate_grid(self.gamma, self.nz, self.Lz, device=self.device,
                                    stretching_type=self.stretching_type)
        self.z_f, self.z_c, self.dz_f, self.dz_c = metrics
        if self.stretching_type in ('hybrid', 'double'):
            if self.nz is not None and self.nz != len(self.dz_f):
                raise ValueError(f"grid.nz = {self.nz}, but the two regions add up to "
                                 f"{len(self.dz_f)}: drop grid.nz or correct it")
            self.nz = len(self.dz_f)                # the two regions set nz
        ratio = max_neighbour_ratio(self.dz_f)
        print(f"Grid stretching type: {self.stretching_type}  |  nz = {self.nz}, "
              f"dz in [{self.dz_f.min().item():.3e}, {self.dz_f.max().item():.3e}], "
              f"largest neighbour ratio {ratio:.4f}", flush=True)
        if ratio > MAX_NEIGHBOUR_RATIO:
            print(f"WARNING: neighbouring cells differ by more than {MAX_NEIGHBOUR_RATIO} "
                  f"({ratio:.4f}): more cells or gentler stretching", flush=True)

        # Compute-dtype copies of the metrics, for every operator on the fields.
        # NOT optional: PyTorch promotes mixed dtypes silently, so a float64 metric
        # reaching a float32 field gives the right answer 2-5x slower, with no other
        # symptom (_audit_dtypes checks). The float64 originals are for output,
        # statistics and the canopy.
        self.dz_f_c = self.dz_f.to(self.dtype)
        self.dz_c_c = self.dz_c.to(self.dtype)
        # reciprocals, for the kernels that only multiply (fp64 division is slow)
        self._idz_f_c = (1.0 / self.dz_f).to(self.dtype)
        self._idz_c_c = (1.0 / self.dz_c).to(self.dtype)

        self.cell_vol = (self.dx * self.dy * self.dz_f.view(1, 1, -1)).expand(self.nx, self.ny, self.nz)
        self.total_volume = self.Lx * self.Ly * self.Lz
        save_grid_csv(self.z_f, self.z_c, self.dz_f, self.dz_c, self.nz, self.results_folder)
        plot_grid(self.z_f, self.z_c, self.results_folder)

    def _build_models(self, config):
        """The optional parts: obstacles, LES closure, canopy, scalar. None when disabled."""
        self.obstacles = self.sgs = self.canopy = self.canopy_drag = self.scalar = None
        self.scalars = []               # all of them; self.scalar is the first, or None
        self._scalar_masks = {}         # the fields they make from the solid, once for all
        self._nut_is_current = False    # nu_t already that of this step's velocity
        on = {k: config.get(k, {}).get('enabled', False) for k in ('obstacles', 'les', 'canopy')}
        if on['obstacles'] and on['canopy']:
            raise ValueError("obstacles and canopy cannot both be enabled")
        if self.slabs.size > 1:
            if on['canopy'] or self.time_scheme == 'FE':
                raise NotImplementedError("several processes cannot run the canopy or time.scheme: FE")

        self.vegetation = None
        if config.get('vegetation', {}).get('enabled', False):      # before the obstacles: its crowns cast shadows
            if on['canopy'] or self.time_scheme != 'AB2':
                raise ValueError("vegetation needs time.scheme: AB2 and cannot be combined with the canopy")
            from torchannel.vegetation import Vegetation
            self.vegetation = Vegetation(config['vegetation'], self.nx_all, self.ny_all, self.nz, self.Lx,
                                         self.Ly, self.z_c, self.dz_f, self.device, self.dtype, slabs=self.slabs)
        if on['obstacles']:
            from torchannel.obstacles import Obstacles
            self.obstacles = Obstacles(config['obstacles'], self.nx_all, self.ny_all, self.nz,
                                       self.Lx, self.Ly, self.Lz, self.z_f, self.z_c,
                                       self.dz_c, self.dz_f, self.top_wall_bc_type,
                                       dtype=self.dtype, slabs=self.slabs,
                                       shade=None if self.vegetation is None else self.vegetation.opaque)
            self.obstacles.save_geometry(self.results_folder)
        if self.vegetation is not None:
            self.vegetation.attach(self.nx, self.ny, self.nz,
                                   None if self.obstacles is None else self.obstacles.solid_ghosted)
            print(self.vegetation.describe(), flush=True)
        if on['les']:                               # needs to know about the obstacles
            from torchannel.les import SubgridModel
            self.sgs = SubgridModel(config['les'], self.nx, self.ny, self.nz,
                                    self.dx, self.dy, self.dz_c_c, self.dz_f_c, self.nu,
                                    self.top_wall_bc_type, self.obstacles, slabs=self.slabs)
        if on['canopy']:
            self._build_canopy(config['canopy'], config['domain'].get('z_transition', None))
        for cfg in self._scalar_entries(config):
            self._build_scalar(cfg, on['canopy'])
        self.scalar = self.scalars[0] if self.scalars else None

        # Outer length scale: Re_tau = u_tau delta / nu.
        if self.canopy is not None:
            self.delta = self.Lz - self.canopy_h    # Monti et al. 2022
        elif self.obstacles is not None:
            self.delta = self.obstacles.h_max       # the urban-canopy convention
        elif self.top_wall_bc_type == 'neumann':
            self.delta = self.Lz                    # open channel: one wall
        else:
            self.delta = self.Lz / 2.0

    @staticmethod
    def _scalar_entries(config):
        """The scalars asked for: `scalar`, one section, or `scalars`, a list of them
        with a name each."""
        one, many = config.get('scalar') or {}, config.get('scalars') or []
        if not many:
            return [one] if one.get('enabled', False) else []
        if one.get('enabled', False):
            raise ValueError("give either scalar or scalars, not both")
        many = [e for e in many if e.get('enabled', True)]
        names = [e.get('name') for e in many]
        if not all(isinstance(n, str) and n.isidentifier() for n in names):
            raise ValueError(f"scalars: each needs a name made of letters, digits and _, not {names}")
        if len(set(names)) != len(names):
            raise ValueError(f"scalars: the names must differ, {names}")
        return many

    def _build_scalar(self, cfg, canopy):
        """A scalar: so far with AB2 only, with or without obstacles and LES. The first
        is `c` in the field files and keeps scalar_stats.npz, the others carry their name."""
        if canopy or self.time_scheme != 'AB2':
            raise ValueError("scalar needs time.scheme: AB2 and cannot yet be combined with "
                             "the canopy")
        from torchannel.scalar import Scalar
        ob = self.obstacles
        solid, ghosted, labels, far, sun = (None, None, None, None, None) if ob is None else (
            ob.solid, ob.solid_ghosted, ob.labels, ob.solid_far, ob.sun)
        scalar = Scalar(cfg, self.nx, self.ny, self.nz, self.dx, self.dy, self.z_c,
                        self.dz_c, self.dz_f, self.nu, self.device, dtype=self.dtype,
                        solid=solid, solid_ghosted=ghosted, slabs=self.slabs,
                        whole=(self.nx_all, self.ny_all), labels=labels, solid_far=far,
                        masks=self._scalar_masks, sun=sun, leaves=self.vegetation)
        if self.scalars:
            scalar.key, scalar.stats_file = f'c_{scalar.name}', f'scalar_stats_{scalar.name}.npz'
        self.scalars.append(scalar)
        limit = scalar.diffusive_dt()
        print(f"Scalar{'' if scalar.name is None else ' ' + scalar.name}: "
              f"Sc = {self.nu / scalar.alpha:g}, {scalar.scheme} advection, "
              f"explicit diffusion, dt <= {limit:.3e}"
              + (f", buoyancy {scalar.buoyancy:g}" if scalar.force_w is not None else ""),
              flush=True)
        if scalar.surfaces is not None:
            print(f"  surfaces (area): {scalar.surfaces.describe()}", flush=True)
        if self.dt > limit:
            raise ValueError(f"time.dt = {self.dt:g} exceeds the limit of the scalar's explicit "
                             f"diffusion, {limit:.3e}")
        bound = {'limited': 0.5, 'upwind': 1.0}.get(scalar.scheme)
        if bound is not None and self.cfl_target > bound:
            print(f"WARNING: scalar.scheme '{scalar.scheme}' keeps the scalar within its "
                  f"bounds for time.CFL_target <= {bound}, not {self.cfl_target}", flush=True)

    def _build_canopy(self, cfg, z_transition):
        """Rigid canopy, RKPM direct-forcing IBM."""
        from torchannel.canopy import RigidCanopyIBM
        print("\nInitializing rigid canopy IBM (RKPM)...", flush=True)
        self.canopy_h = float(cfg.get('h', 0.25))
        if z_transition is not None and abs(self.canopy_h - z_transition) > 1e-12:
            print(f"WARNING: canopy.h ({self.canopy_h}) != domain.z_transition "
                  f"({z_transition}) — grid clustering will not track the canopy tips", flush=True)
        self.canopy = RigidCanopyIBM(cfg, self.nx, self.ny, self.nz,
                                     self.dx, self.dy, self.Lx, self.Ly,
                                     self.z_c, self.z_f, self.dz_f, self.dz_c,
                                     self.device)
        forcing = cfg.get('forcing', {})
        self.canopy_ramp = int(forcing.get('ramp_steps', 200))
        print(f"  forcing: converged (CG to rtol {self.canopy.rtol:g}, at most "
              f"{self.canopy.max_iter} iterations), ramp_steps = {self.canopy_ramp}", flush=True)
        self.canopy.save_geometry(self.results_folder)
        self.canopy_drag = torch.zeros(3, dtype=torch.float64, device=self.device)

    def _load_initial_field(self, config, restart):
        """u, v, w, p at the first step, in float64 whatever the compute precision."""
        print("Initializing flow...", flush=True)
        init = config['initialization']
        field_file = init.get('field_file', None)
        self.initial_step, self.time = 0, 0.0
        # Several processes: each builds the field of the whole domain in host memory
        # and keeps its slab, so that the start does not depend on their number.
        device = self.device if self.slabs.size == 1 else torch.device('cpu')
        nx, ny, z_c, z_f = self.nx_all, self.ny_all, self.z_c.to(device), self.z_f.to(device)
        if restart:
            self.u, self.v, self.w, self.p, self.initial_step, self.time = initialize_flow_from_file(
                field_file, device=device, reset_time=init.get('reset_time', False))
            for scalar in self.scalars:
                if not scalar.load(field_file):
                    print(f"  no {scalar.key} in the field file: starting it from its initial value",
                          flush=True)
        elif init['type'] == 'interpolate':
            if field_file is None:
                raise ValueError("initialization.type 'interpolate' requires initialization.field_file")
            self.u, self.v, self.w, self.p = initialize_flow_interpolated(
                field_file, nx, ny, self.nz, self.Lx, self.Ly, self.Lz,
                z_c, z_f, device=device,
                source_half=init.get('source_half', 'lower'))
            # e.g. w = 0 at the new top, before the initial projection
            apply_bc_all(self.u, self.v, self.w, self.top_wall_bc_type)
        else:
            self.u, self.v, self.w, self.p = initialize_flow(
                nx, ny, self.nz, z_c, self.Ly, self.Lz,
                U_bulk=self.U_bulk, init_type=init['type'],
                perturbation_intensity=init.get('perturbation_intensity', 0.0),
                n_vortices=init.get('n_vortices', 4), device=device,
                top_wall_bc_type=self.top_wall_bc_type, seed=init.get('seed', None))
        if self.slabs.size > 1:
            n = (nx, ny)[self.slabs.axis]
            self.u, self.v, self.w, self.p = (self.slabs.of_field(f, n).to(self.device)
                                              for f in (self.u, self.v, self.w, self.p))
        self.current_step = self.initial_step
        if not all(torch.isfinite(f).all() for f in (self.u, self.v, self.w)):
            raise ValueError("the initial velocity field contains NaN or Inf")

        if self.obstacles is not None:
            self.obstacles.enforce(self.u, self.v, self.w)
            self.apply_bc_uvw()

        # Put a fresh field exactly on the flow rate, or the first step would do it
        # with a large kick. Not a restart: that field is already consistent.
        if restart:
            print("Restarting from file: Skipping velocity rescaling to preserve divergence-free condition.", flush=True)
            return
        u_bulk = self._bulk_velocity()
        if abs(u_bulk) > 1e-9:
            self.u *= self.U_bulk / u_bulk
        else:
            print(f"WARNING: Initial bulk velocity is zero (init_type='{init['type']}'). Skipping rescaling.", flush=True)

    def _setup_pressure(self, config):
        """Pressure solver."""
        cfg = config.get('solver', {})
        self.solver_type = cfg.get('type', 'fft')
        # How the FFT solver treats z. 'thomas' is the reference. 'diagonal' runs in
        # the precision of the fields, also under 'mixed': it has no ill-conditioned
        # sweep to protect, and float32 is what makes it fast.
        self.poisson_method = cfg.get('poisson', 'thomas')
        if self.solver_type == 'fft' and self.poisson_method == 'diagonal':
            self.dtype_poisson = self.dtype
            print(f"Pressure solve: diagonal, {self.dtype_poisson}", flush=True)

        # Incremental pressure correction (default), as in CaNS: grad(p^n) goes in the
        # momentum step and the Poisson solve gives the correction, so that self.p is
        # the physical pressure. The velocity is the same either way up to the
        # implicit-diffusion splitting, because L = D.G exactly. IMEX only.
        self.incremental_pressure = bool(cfg.get('incremental_pressure', True))

        if self.slabs.size > 1:
            if self.solver_type != 'fft':
                raise NotImplementedError("several processes need solver.type: fft")
            self.fft_data = initialize_slab_solver(
                self.slabs, self.nx_all, self.ny_all, self.nz, self.dx, self.dy,
                self.dz_c_c.to(torch.float64), self.dz_f_c.to(torch.float64),
                method=self.poisson_method, dtype=self.dtype_poisson)
        elif self.solver_type == 'direct':
            self.poisson_matrix = build_poisson_matrix(
                self.nx, self.ny, self.nz, self.dx, self.dy, self.dz_c, self.dz_f,
                top_wall_bc_type=self.top_wall_bc_type)
        elif self.solver_type == 'fft':
            # Built from the ROUND-TRIPPED metrics (compute dtype -> float64). The
            # divergence D and gradient G use those, and unless L = D.G exactly the
            # projection leaves a divergence that no solver accuracy can remove.
            self.fft_data = initialize_fft_solver(
                self.nx, self.ny, self.nz, self.dx, self.dy,
                self.dz_c_c.to(torch.float64), self.dz_f_c.to(torch.float64),
                top_wall_bc_type=self.top_wall_bc_type,
                method=self.poisson_method, dtype=self.dtype_poisson)
        else:
            raise ValueError(f"Unknown solver type: {self.solver_type}")

        # Opt-in capture of the FFT solve as a CUDA graph: the Thomas sweep is
        # hundreds of kernel launches that torch.compile cannot merge; a graph
        # replays them with about one.
        self._pgraph = None
        self._pg_in = None          # the Poisson solve's input buffer (graph-static when graphed)
        self._pg_cudagraph = (os.environ.get("TORCHANNEL_POISSON_CUDAGRAPH", "0") == "1"
                              and self.device.type == 'cuda'
                              and self.solver_type == 'fft'
                              and self.slabs.size == 1)     # a graph cannot hold the exchanges

    def _setup_statistics(self, config):
        """Statistics are on when statistics.n_stats > 0."""
        cfg = config.get('statistics', {})
        self.n_stats = cfg.get('n_stats', 0)
        self.t_stats = cfg.get('t_stats', 10.0)
        self.turbulence_stats = None
        if self.n_stats <= 0:
            print("\nStatistics collection disabled (n_stats = 0)", flush=True)
            return
        if self.slabs.size > 1:
            raise NotImplementedError("statistics need one process for now: statistics.n_stats: 0")

        self.stats_output_path = os.path.join(
            self.results_folder, cfg.get('output_file', 'turbulence_stats.npz'))
        self.stats_state_path = os.path.join(
            self.results_folder, cfg.get('state_file', 'turbulence_stats_state.npz'))
        print("\nStatistics collection enabled:", flush=True)
        print(f"  Collection starts at t = {self.t_stats:.2f}", flush=True)
        print(f"  Collection interval: every {self.n_stats} steps", flush=True)
        print(f"  Output file: {self.stats_output_path}", flush=True)
        print(f"  State checkpoint file: {self.stats_state_path}", flush=True)

        if self.obstacles is not None:
            # Plane averages are not Reynolds averages between buildings.
            from torchannel.obstacle_stats import ObstacleStats
            self.turbulence_stats = ObstacleStats(self.obstacles, self.nu)
        else:
            self.turbulence_stats = TurbulenceStats(
                self.nx, self.ny, self.nz, self.Lx, self.Ly, self.Lz,
                self.z_c, self.z_f, self.dz_c, self.dz_f, self.dx, self.dy, self.nu,
                self.Re_tau, z_plus_target=cfg.get('z_plus_target', 15.0),
                device=self.device, spectra_z=cfg.get('spectra_z', None),
                top_wall_bc_type=self.top_wall_bc_type, delta=self.delta)

        state = cfg.get('restart_state_file', None)
        if state is not None:
            print(f"  Loading statistics state from: {state}", flush=True)
            self.turbulence_stats.load_state(state)
            if self.sgs is not None:
                self.sgs.load(os.path.join(os.path.dirname(state), 'sgs_stats.npz'))
            for scalar in self.scalars:
                scalar.load_stats(os.path.join(os.path.dirname(state), scalar.stats_file))

    def _start_from_divergence_free(self, config, restart):
        """Cast the fields to the compute dtype and project them."""
        # Cast here and not earlier, so that the precision cannot change the initial
        # condition itself, only how it is stored and advanced.
        self.u, self.v, self.w, self.p = (
            f.to(self.dtype) for f in (self.u, self.v, self.w, self.p))
        p_saved = self.p
        save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                         self.Lx, self.Ly, 0, 0.0, self._u_tau(), 0.0,
                         self.results_folder, 'fields_init.npz')

        # u <- u - grad(phi) with lap(phi) = div(u): a projection with dt = 1
        self._subtract_gradient(self._solve_pressure(self._divergence()), 1.0)
        self.apply_bc_uvw()

        # phi is not a pressure, and it lives in the solver's workspace: neither kind
        # of start may keep it as self.p.
        self.p = p_saved if restart else torch.zeros_like(p_saved)
        if restart:
            with np.load(config['initialization']['field_file']) as d:
                self.forcing = float(d['forcing'])
        elif self.obstacles is not None:
            # A channel profile is far from a flow around buildings: alternate
            # the two constraints until both roughly hold.
            for _ in range(10):
                self.obstacles.enforce(self.u, self.v, self.w)
                self.apply_bc_uvw()
                self._subtract_gradient(self._solve_pressure(self._divergence()), 1.0)
                self.apply_bc_uvw()
        print(f"Initial divergence after projection: max(|div|) = "
              f"{float(self.slabs.over_all(self._divergence().abs().max(), 'max')):.6e}", flush=True)

    # ---------------------------------------------- operators on the current field

    def _divergence(self):
        return compute_divergence(self.u, self.v, self.w, self.nx, self.ny, self.nz,
                                  self.dx, self.dy, self.dz_f_c)

    def _subtract_gradient(self, p, dt):
        """u <- u - dt grad(p). Pass dt as a 0-D tensor in the time loop: torch.compile
        guards on Python floats and would recompile whenever the adaptive dt changes."""
        if stencils.project_(self.u, self.v, self.w, p, dt, self.nx, self.ny, self.nz,
                             self.dx, self.dy, self._idz_c_c):
            return
        self.u, self.v, self.w = project_velocity(
            self.u, self.v, self.w, p, self.nx, self.ny, self.nz,
            self.dx, self.dy, self.dz_c_c, self.dz_f_c, dt)

    def _bulk_velocity(self):
        # the slab's share: cell_vol is the slab's, total_volume the domain's
        return self.slabs.over_all(compute_bulk_velocity(self.u, self.cell_vol, self.total_volume))

    def _u_tau(self):
        if self.slabs.size == 1:
            return compute_u_tau(self.u, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)
        # The plane means over all slabs, of the same points as compute_u_tau takes on
        # one process: planes 0..nx of x and all of y, periodic images included.
        s, u, kw = self.slabs, self.u, dict(dtype=torch.float64)
        last, first = s.rank == s.size - 1, s.rank == 0
        if s.axis == 0:
            planes = u[1:-1].sum(dim=(0, 1), **kw) + (u[-2].sum(dim=0, **kw) if last else 0.0)
        else:
            planes = (u[:-1, 1:-1].sum(dim=(0, 1), **kw) + (u[:-1, -2].sum(dim=0, **kw) if last else 0.0)
                      + (u[:-1, 1].sum(dim=0, **kw) if first else 0.0))
        planes = planes / ((self.nx_all + 1) * (self.ny_all + 2))
        planes = torch.stack([self.slabs.over_all(planes[k]) for k in (1, -2)])
        mean = torch.zeros(2, 1, self.nz + 2, dtype=torch.float64, device=self.device)
        mean[:, 0, 1], mean[:, 0, -2] = planes[0], planes[1]
        return compute_u_tau(mean, self.z_c, self.nu, top_wall_bc_type=self.top_wall_bc_type)

    def _shift_u(self, du):
        """Add a uniform velocity to the interior of u."""
        self.u[1:self.nx + 1, 1:self.ny + 1, 1:self.nz + 1] += du

    def _solve_pressure(self, rhs):
        """Solve the pressure Poisson equation across the precision boundary.

        rhs arrives in the compute dtype; the solve runs in dtype_poisson (fp64
        under 'mixed', because the Poisson z-operator is ill-conditioned at the
        lowest horizontal wavenumbers); the pressure comes back in the compute
        dtype so the projection stays a single-dtype operation. Under
        precision: float64 every conversion here is a no-op and the tensors are
        returned unchanged.
        """
        if self.slabs.size > 1:
            p = solve_poisson_slabs(rhs.to(self.dtype_poisson), self.fft_data)
        elif self.solver_type == 'direct':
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
            if self._pg_in is None:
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
        if rhs is not self._pg_in:
            self._pg_in.copy_(rhs)
        self._pgraph.replay()
        return self._pg_out

    # ------------------------------------------------------- boundary conditions

    def apply_bc_uvw(self):
        """Boundary conditions on all velocity components (one fused kernel)."""
        apply_bc_all(self.u, self.v, self.w, self.top_wall_bc_type, self.slabs)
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
        if self.slabs.size > 1:
            raise NotImplementedError("a wall velocity needs one process for now")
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

    # --------------------------------------------------------------- diagnostics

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
        if self.slabs.size == 1:
            mean = lambda f: f.mean()
        else:                           # of the whole plane, from the slabs' sums
            mean = lambda f: self.slabs.over_all(f.sum(dtype=torch.float64)) / (self.nx_all * self.ny_all)
        tau_bot = float(self.nu * mean(u[1:self.nx + 1, 1:self.ny + 1, 1]
                                       - u[1:self.nx + 1, 1:self.ny + 1, 0])
                        / self.dz_c[0])
        if self.top_wall_bc_type == 'neumann':
            return tau_bot, None
        tau_top = float(self.nu * mean(u[1:self.nx + 1, 1:self.ny + 1, -2]
                                       - u[1:self.nx + 1, 1:self.ny + 1, -1])
                        / self.dz_c[-1])
        return tau_bot, tau_top

    def momentum_balance(self):
        """Body force over wall drag, f * delta / tau_wall. None with obstacles.

        With the bulk velocity fixed, dU_b/dt = 0 and the applied force balances the
        discrete wall drag: 1 in a statistically steady channel.
        """
        if self.obstacles is not None:
            return None     # obstacles: drag is not wall stress, see ObstacleStats
        bottom, top = self.discrete_wall_stress()
        tau = bottom if top is None else 0.5 * (bottom + top)
        return float(self.forcing) * self.delta / tau if tau != 0 else float('nan')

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
            t = self
            for part in name.split('.'):
                t = getattr(t, part, None)
            if t is not None and torch.is_tensor(t) and t.dtype != want:
                bad.append(f"{name}: {t.dtype} (expected {want})")
        for scalar in self.scalars:
            for name in ('c', '_idz_c', '_idz_f', 'force_w'):
                t = getattr(scalar, name, None)
                if t is not None and t.dtype != self.dtype:
                    bad.append(f"scalar {scalar.key}.{name}: {t.dtype} (expected {self.dtype})")
        if bad:
            raise AssertionError(
                "Precision plumbing is inconsistent -- this would run the hot "
                "kernels at the wrong dtype without any other symptom:\n  "
                + "\n  ".join(bad))
        print(f"  dtype audit OK: fields={self.dtype}, "
              f"poisson={self.dtype_poisson}, metrics=float64", flush=True)

    # ------------------------------------------------------------- time stepping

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

        dti = self.slabs.over_all(dti, 'max')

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
        smallest = lambda dt: -self.slabs.over_all(-dt, 'max')     # over the processes
        if self.sgs is not None:
            dt_new = min(dt_new, smallest(self.sgs.diffusive_dt()))
        for scalar in self.scalars:
            dt_new = min(dt_new, smallest(scalar.diffusive_dt(
                None if self.sgs is None else self.sgs.nu_t)), smallest(scalar.buoyancy_dt()))

        return dt_new

    def _explicit_rhs(self, z_diffusion):
        """Diffusion minus advection. IMEX leaves out the z-diffusion, which is implicit."""
        n = (self.nx, self.ny, self.nz)
        d = (self.dx, self.dy)
        if not z_diffusion and stencils.available(self.u, self.v, self.w):
            # One Triton kernel, into persistent buffers whose ghosts stay zero.
            # Two sets alternate: the previous step's right-hand side is the AB2 history.
            if self._rhs_buffers is None:
                self._rhs_buffers = [tuple(torch.zeros_like(q) for q in (self.u, self.v, self.w))
                                     for _ in range(2)]
            out = self._rhs_buffers[0] if self.rhs_prev is not self._rhs_buffers[0] else self._rhs_buffers[1]
            if stencils.momentum_rhs_imex_(self.u, self.v, self.w, out, *n, *d,
                                           self._idz_c_c, self._idz_f_c, self.nu):
                return out
        if self._use_fused:
            kernel = (operators.compute_momentum_rhs_fused_v2 if z_diffusion
                      else operators.compute_momentum_rhs_fused_imex)
            return kernel(self.u, self.v, self.w, *n, *d, self.dz_c_c, self.dz_f_c, self.nu)

        uvw = (self.u, self.v, self.w)
        adv = (advection_u(*uvw, *n, *d, self.dz_f_c),
               advection_v(*uvw, *n, *d, self.dz_f_c),
               advection_w(*uvw, *n, *d, self.dz_c_c))
        if z_diffusion:
            diff = [f(q, *n, *d, self.dz_c_c, self.dz_f_c, self.nu)
                    for f, q in zip((diffusion_u, diffusion_v, diffusion_w), uvw)]
        else:
            diff = [f(q, *n, *d, self.nu)
                    for f, q in zip((diffusion_xy_u, diffusion_xy_v, diffusion_xy_w), uvw)]
        return tuple(a - b for a, b in zip(diff, adv))

    def step_forward_euler(self, dt):
        """Fully explicit first-order step, for tests and small cases."""
        self.apply_bc_uvw()
        rhs_u, rhs_v, rhs_w = self._explicit_rhs(z_diffusion=True)
        self.u += dt * rhs_u
        self.v += dt * rhs_v
        self.w += dt * rhs_w

        u_bulk = self._bulk_velocity()
        self.forcing = (self.U_bulk - u_bulk) / dt
        self._shift_u(dt * self.forcing)

        self.apply_bc_uvw()
        self.p = self._solve_pressure(self._divergence() / dt)
        self._subtract_gradient(self.p, dt)
        self.apply_bc_uvw()
        return u_bulk, self.forcing

    def step_imex(self, dt):
        """One AB2 step; returns (bulk velocity, body force).

        Advection and xy-diffusion explicit (AB2), z-diffusion implicit
        (Crank-Nicolson), then the body force, the projection and the pressure:

            A       = dt (3/2 H^n - 1/2 H^{n-1}) - dt grad p^n
            u**     - dt nu/2 d2/dz2 u** = u^n + dt nu/2 d2/dz2 u^n + A
            lap p'  = div(u** + dt f) / dt
            u^{n+1} = u** + dt f - dt grad p',   p^{n+1} = p^n + p'

        The explicit half of Crank-Nicolson acts on u^n ALONE: applied to u^n + A it
        adds dt nu/2 d2/dz2 A, O(nu dt^2) per step, and the scheme drops to first order.
        """
        dt_t = self._dt_t.fill_(dt)
        if self.obstacles is not None:
            return self._step_imex_obstacles(dt, dt_t)
        self._step_scalar(dt)
        first = self.rhs_prev is None
        self._crank_nicolson_update(dt, dt_t, dt if first else 1.5 * dt, 0.0 if first else -0.5 * dt,
                                    slot='ab2_first' if first else 'ab2')
        if self.canopy is not None:
            self._force_canopy(dt_t)
        self._leaf_drag(dt)
        self._force_and_project(dt, dt_t)
        self.apply_bc_uvw()
        return self._bulk_velocity(), self.forcing

    def _leaf_drag(self, dt):
        """The drag of the leaves, between the implicit diffusion and the projection: it
        reads the neighbours of each node, so the ghosts are filled before, and after
        for the divergence."""
        if self.vegetation is not None:
            self.apply_bc_uvw()
            self.vegetation.drag_(self.u, self.v, self.w, dt)
            self.apply_bc_uvw()

    def _force_and_project(self, dt, dt_t):
        """Bulk forcing, projection, pressure update: the end of a step or substep.

        Fused (CUDA + Triton, FFT solver, incremental pressure): the divergence goes
        straight into the Poisson solve's input, unscaled, so the solve returns
        phi = dt p'; then one kernel does u <- u - grad phi + c and p <- p + phi/dt,
        with c the bulk-velocity shift. A uniform shift of the interior commutes
        with the projection (its divergence is zero once the ghosts follow, and the
        divergence here is taken before it), so it can wait for that kernel.
        """
        fused = (self.incremental_pressure and self.solver_type != 'direct'
                 and stencils.available(self.u, self.v, self.w, self.p))
        shift = None
        if self.pressure_gradient is not None:
            self.forcing = self.pressure_gradient       # applied in the momentum step
        elif not self.freeze_forcing:
            shift = self.U_bulk - self._bulk_velocity()
            self.forcing = shift / dt
            if not fused:
                self._shift_u(shift)
        self.apply_bc_uvw()
        if fused:
            if self._pg_in is None:
                self._pg_in = torch.empty((self.nx, self.ny, self.nz), dtype=self.dtype_poisson,
                                          device=self.device)
            if stencils.divergence_(self.u, self.v, self.w, self._pg_in, self.nx, self.ny, self.nz,
                                    self.dx, self.dy, self._idz_f_c):
                phi = self._solve_pressure(self._pg_in)
                if self.p.data_ptr() == phi.data_ptr():     # never accumulate into the workspace
                    self.p = self.p.clone()
                if stencils.project_update_(self.u, self.v, self.w, phi, self.p, dt_t,
                                            self.nx, self.ny, self.nz, self.dx, self.dy,
                                            self._idz_c_c, shift=shift):
                    return
                raise RuntimeError("fused projection failed after the Poisson solve")
            if shift is not None:                      # the kernel could not run
                self._shift_u(shift)
                self.apply_bc_uvw()
        p_corr = self._solve_pressure(self._divergence() / dt)
        self._subtract_gradient(p_corr, dt_t)
        # p' has valid ghosts (the boundary conditions are linear) and zero mean (the
        # singular mode is pinned), so the sum has both and cannot drift.
        self.p = self.p + p_corr if self.incremental_pressure else p_corr

    def _crank_nicolson_update(self, dt, dt_t, a_now, a_prev, slot, store_n=True):
        """u <- (I - dt nu/2 D2)^-1 [(I + dt nu/2 D2) u + A], the momentum step of
        both schemes, with A = a_now N + a_prev N_prev - dt grad p (+ dt f for a
        fixed pressure gradient) and N = advection + xy-diffusion (+ SGS) at u.

        A goes into N_prev's storage, dead once read, so it costs no memory, and
        into the Thomas sweep as an increment the stencil does not see: u is read
        once and written once. Without LES, on CUDA, A is formed by the RHS kernel
        itself. slot names the call site (its weights stay on the device);
        store_n=False when N will not be needed again (the last RK3 substep).
        """
        self.apply_bc_uvw()
        if self._fused_increment(dt, dt_t, a_now, a_prev, slot, store_n):
            return
        rhs = self._explicit_rhs(z_diffusion=False)
        if self.sgs is not None:
            self.sgs.add_rhs(self.u, self.v, self.w, *rhs, update=not self._nut_is_current)
            self._nut_is_current = False
        incr = self._increment(rhs, a_now, a_prev)
        self.rhs_prev = rhs
        if self.incremental_pressure:
            # the full dt and outside the extrapolation, like CaNS (rk.f90)
            incr = self._subtract_gradient_from(incr, self.p, dt_t)
        if self.pressure_gradient is not None:
            # A fixed force goes in whole, as part of the increment: at steady state
            # (I - dt nu/2 D2) u = (I + dt nu/2 D2) u + dt f  <=>  -nu D2 u = f exactly
            incr[0][1:self.nx + 1, 1:self.ny + 1, 1:self.nz + 1] += self.pressure_gradient * dt
        self._add_buoyancy(incr[2])
        for q, kind, a in zip((self.u, self.v, self.w), 'uvw', incr):
            diffuse_z_(q, kind, dt_t, self.nu, self.nx, self.ny, self.nz,
                       self.dz_c_c, self.dz_f_c, self.top_wall_bc_type, add=a)

    def _fused_increment(self, dt, dt_t, a_now, a_prev, slot, store_n):
        """The momentum step with N and A from one kernel; False if it cannot run."""
        if self.sgs is not None or not stencils.available(self.u, self.v, self.w, self.p):
            return False
        if self._rhs_buffers is None:
            self._rhs_buffers = [tuple(torch.zeros_like(q) for q in (self.u, self.v, self.w))
                                 for _ in range(2)]
        b0, b1 = self._rhs_buffers
        has_prev = self.rhs_prev is not None
        if has_prev and self.rhs_prev is not b0 and self.rhs_prev is not b1:
            return False                                 # history from another path
        out, inc = (b1, b0) if self.rhs_prev is b0 else (b0, b1)
        force = self.pressure_gradient is not None
        coef = self._coef(slot, (a_now, a_prev, dt, self.pressure_gradient * dt if force else 0.0))
        p = self.p if self.incremental_pressure else None
        if not stencils.momentum_rhs_imex_(self.u, self.v, self.w, out, self.nx, self.ny, self.nz,
                                           self.dx, self.dy, self._idz_c_c, self._idz_f_c, self.nu,
                                           incr=inc, coef=coef, p=p, has_prev=has_prev,
                                           store_n=store_n, add_f=force):
            return False
        self.rhs_prev = out if store_n else None
        self._add_buoyancy(inc[2])
        for q, kind, a in zip((self.u, self.v, self.w), 'uvw', inc):
            diffuse_z_(q, kind, dt_t, self.nu, self.nx, self.ny, self.nz,
                       self.dz_c_c, self.dz_f_c, self.top_wall_bc_type, add=a)
        return True

    def _step_scalar(self, dt):
        """Advance the scalars with u^n, before the velocity is, and with the nu_t of
        u^n: the momentum step that follows then takes that nu_t as it is."""
        if not self.scalars:
            return
        nut = None
        if self.sgs is not None:
            self.sgs.update(self.u, self.v, self.w)
            self._nut_is_current = True
            nut = self.sgs.nu_t
        for scalar in self.scalars:
            scalar.step(self.u, self.v, self.w, dt, nut)

    def _add_buoyancy(self, incr_w):
        """The scalars' mid-step buoyancy into the increment of w, like a fixed force."""
        for scalar in self.scalars:
            scalar.add_buoyancy(incr_w)

    def _coef(self, slot, values):
        """The weights as a device tensor of the compute dtype, one per call site,
        rewritten with fill_ only when they change (no host->device copy)."""
        t, old = self._coefs.get(slot, (None, None))
        if t is None:
            t = torch.zeros(4, dtype=self.dtype, device=self.device)
        if old != values:
            for n, x in enumerate(values):
                t[n].fill_(x)
            self._coefs[slot] = (t, values)
        return t

    def _increment(self, rhs, a_now, a_prev):
        """a_now N + a_prev N_prev, in storage nothing else will read."""
        if self.rhs_prev is not None:
            for q, h in zip(self.rhs_prev, rhs):
                q.mul_(a_prev).add_(h, alpha=a_now)
            return self.rhs_prev
        if self._rhs_buffers is not None and rhs is not None and any(rhs is b for b in self._rhs_buffers):
            spare = self._rhs_buffers[1] if rhs is self._rhs_buffers[0] else self._rhs_buffers[0]
            for q, h in zip(spare, rhs):
                torch.mul(h, a_now, out=q)
            return spare
        return tuple(h * a_now for h in rhs)

    def _subtract_gradient_from(self, fields, p, dt):
        """(fu, fv, fw) - dt grad(p), in place where the fast kernel runs."""
        fu, fv, fw = fields
        if stencils.project_(fu, fv, fw, p, dt, self.nx, self.ny, self.nz,
                             self.dx, self.dy, self._idz_c_c):
            return fields
        return project_velocity(fu, fv, fw, p, self.nx, self.ny, self.nz,
                                self.dx, self.dy, self.dz_c_c, self.dz_f_c, dt)

    def _step_imex_obstacles(self, dt, dt_t):
        """The AB2 step with obstacles. Their masked Crank-Nicolson solve takes the
        explicit half at level n itself (lap_n), so the explicit update goes into u."""
        self.apply_bc_uvw()
        self._step_scalar(dt)
        lap_n = self.obstacles.explicit_diffusion(self.u, self.v, self.w)
        self._advance_explicit(dt)
        self._add_buoyancy(self.w)
        if self.incremental_pressure:
            self._subtract_gradient(self.p, dt_t)
        f_lag = self._apply_lagged_force(dt)
        self.apply_bc_uvw()
        self._diffuse_z(dt, dt_t, lap_n)
        self._leaf_drag(dt)
        p_corr = self._force_and_project_obstacles(dt, dt_t, f_lag)
        self.p = self.p + p_corr if self.incremental_pressure else p_corr
        self.apply_bc_uvw()
        return self._bulk_velocity(), self.forcing

    # (gamma_k, zeta_k): u += dt (gamma_k N^k + zeta_k N^{k-1}); substep k spans
    # (gamma_k + zeta_k) dt = 8/15, 2/15, 1/3 of the step. CaNS rkcoeff, param.f90.
    RK3_COEFFS = ((32.0 / 60.0, 0.0), (25.0 / 60.0, -17.0 / 60.0), (45.0 / 60.0, -25.0 / 60.0))

    def step_rk3(self, dt):
        """One low-storage RK3 step; returns (bulk velocity, body force).

        Each substep k, of length dt_k = (gamma_k + zeta_k) dt, is the AB2 step with
        the explicit weights (gamma_k dt, zeta_k dt) and dt_k for everything else:

            A       = dt (gamma_k N^k + zeta_k N^{k-1}) - dt_k grad p
            u**     - dt_k nu/2 d2/dz2 u** = u^k + dt_k nu/2 d2/dz2 u^k + A
            lap p'  = div(u** + dt_k f) / dt_k
            u^{k+1} = u** + dt_k f - dt_k grad p',   p <- p + p'

        N = advection + xy-diffusion (+ the SGS stress, re-evaluated every substep).
        Self-starting: no history crosses a step. The body force is the sum over the
        substeps, per unit time.
        """
        self.rhs_prev = None
        impulse = 0.0
        for k, (gamma, zeta) in enumerate(self.RK3_COEFFS):
            dt_k = (gamma + zeta) * dt
            dt_t = self._dt_rk[k].fill_(dt_k)
            self._crank_nicolson_update(dt_k, dt_t, gamma * dt, zeta * dt, slot=f'rk{k}',
                                        store_n=k < 2)
            self._force_and_project(dt_k, dt_t)
            impulse = impulse + self.forcing * dt_k
        self.apply_bc_uvw()
        self.rhs_prev = None
        self.forcing = impulse / dt
        return self._bulk_velocity(), self.forcing

    def _advance_explicit(self, dt):
        """u <- u + dt (3/2 H^n - 1/2 H^{n-1}); Euler on the first step.

        The body force is NOT in H: AB2 would apply 1.5 f_n - 0.5 f_{n-1},
        extrapolating a quantity whose purpose is to make THIS step land on target.
        """
        rhs = self._explicit_rhs(z_diffusion=False)
        if self.sgs is not None:
            self.sgs.add_rhs(self.u, self.v, self.w, *rhs, update=not self._nut_is_current)
            self._nut_is_current = False
        if self.rhs_prev is None:
            for q, h in zip((self.u, self.v, self.w), rhs):
                q.add_(h, alpha=dt)
        else:
            # two in-place passes (6 field reads/writes) instead of five eager kernels
            for q, h, h_prev in zip((self.u, self.v, self.w), rhs, self.rhs_prev):
                q.add_(h, alpha=1.5 * dt).add_(h_prev, alpha=-0.5 * dt)
        self.rhs_prev = rhs

    def _apply_lagged_force(self, dt):
        """Obstacles: the part of the body force known before the viscous solve, into u;
        returns it. Applying all of it afterwards leaves an O(nu dt/dz) excess of wall
        stress at steady state; the change of the force goes in afterwards
        (_force_and_project_obstacles). The plain channel puts its fixed force into
        the increment of the Crank-Nicolson update instead.
        """
        f_lag = 0.0
        if self.pressure_gradient is not None:
            f_lag = self.pressure_gradient
        elif not self.freeze_forcing:
            f_lag = self.forcing
        self.obstacles.add_uniform(self.u, f_lag * dt)
        return f_lag

    def _diffuse_z(self, dt, dt_t, lap_n):
        """Implicit z-diffusion."""
        if self.obstacles is not None:
            self.obstacles.implicit_diffusion(self.u, self.v, self.w, lap_n, dt_t, self.nu,
                                              dt_value=dt)
            return
        for q, kind in ((self.u, 'u'), (self.v, 'v'), (self.w, 'w')):
            diffuse_z_(q, kind, dt_t, self.nu, self.nx, self.ny, self.nz,
                       self.dz_c_c, self.dz_f_c, self.top_wall_bc_type)

    def _force_canopy(self, dt_t):
        """Canopy forcing on the fully advanced velocity, right before the projection.

        Straight into u, v, w and never into the AB2 history: a stiff constraint
        force must not be extrapolated. Touches interior nodes only.
        """
        ramp = 1.0
        if self.canopy_ramp > 0:
            ramp = min(1.0, (self.current_step - self.initial_step) / self.canopy_ramp)
        ramp_t = self._ramp_t.fill_(ramp)
        self.canopy_drag = self.canopy.apply_forcing(self.u, self.v, self.w, dt_t, ramp_t)

    def _force_and_project_obstacles(self, dt, dt_t, f_lag):
        """Flow-rate correction + no-slip on the solids + projection, n_iter times.

        f_lag is the body force already applied in the momentum step. The shift acts
        on fluid nodes only. It is then no longer divergence-free (it stops at the
        building walls), but the projection still cannot move the volume mean of u --
        grad p averages to zero over a periodic box -- so imposing the flow rate just
        before it remains exact. U_bulk is the SUPERFICIAL velocity (volume flux /
        total area, solids included).

        Returns the accumulated pressure correction.
        """
        ob = self.obstacles
        p_total, shift = None, 0.0
        for _ in range(ob.n_iter):
            ob.enforce(self.u, self.v, self.w)
            if self.pressure_gradient is None and not self.freeze_forcing:
                du = (self.U_bulk - self._bulk_velocity()) * self.total_volume / ob.fluid_volume_u
                ob.add_uniform(self.u, du)
                shift = shift + du
            self.apply_bc_uvw()
            p_corr = self._solve_pressure(self._divergence() / dt)
            self._subtract_gradient(p_corr, dt_t)
            # clone: the FFT solver returns its reusable workspace
            p_total = p_corr.clone() if p_total is None else p_total + p_corr
        self.forcing = f_lag + shift / dt
        return p_total

    # ------------------------------------------------------------------ the run

    def run_simulation(self):
        """Advance to n_steps or t_max. Returns False if the solution blew up."""
        advance = {'AB2': self.step_imex, 'RK3': self.step_rk3,
                   'FE': self.step_forward_euler}[self.time_scheme]
        header = self._print_header()
        extra = () if self.obstacles is None else ('form_drag', 'fric_drag')
        if self.vegetation is not None:
            extra += ('veg_drag',)
        for scalar in self.scalars:
            extra += scalar.columns()
        series = TimeSeries(os.path.join(self.results_folder, 'timeseries.npz'), extra=extra)
        start = last = time.time()
        step = self.initial_step
        while step < self.n_steps and self.time < self.t_max:
            step += 1
            self.current_step = step
            printing, saving = step % self.n_out == 0, step % self.n_save == 0
            if step % (10 * self.n_out) == 0:
                now = time.time()
                print(header, flush=True)
                print(f"  Wall-time: {now - last:.2f}s (last {10*self.n_out} steps), {now - start:.2f}s (total)", flush=True)
                last = now
            if self.dt_update_interval > 0 and step % self.dt_update_interval == 0:
                dt = self.compute_cfl_dt()
                if abs(dt - self.dt) / self.dt > 0.05:      # ignore small changes
                    self.dt = dt

            u_bulk, _ = advance(self.dt)
            self.time += self.dt

            # Everything that makes the CPU wait for the GPU is behind an interval.
            if printing:
                diag = self._diagnose(u_bulk)
                series.append(step=step, time=self.time, **diag)
            if (printing and not math.isfinite(diag['max_div'])) or (saving and not self._is_finite()):
                self._save_fields('fields_error.npz')
                print(f"\n{'='*90}", flush=True)
                print(f"ERROR: NaN or Inf detected in solution at step {step}, time = {self.time:.6f}", flush=True)
                print("Error state saved to fields_error.npz", flush=True)
                print(f"{'='*90}\n", flush=True)
                return False
            if self.n_stats > 0 and self.time >= self.t_stats and step % self.n_stats == 0:
                self._sample_statistics()
            if saving:
                self._save_checkpoint(series)
            if self.n_snapshot > 0 and step % self.n_snapshot == 0:
                name = f'fields_t{self.time:09.3f}.npz'
                self._save_fields(name)
                print(f"  [Snapshot] Saved {name}", flush=True)
            if self.t_movie > 0 and self.scalars and self.time >= self._movie_due():
                self._save_movie()
            if printing:
                self._print_row(diag)

        print(f"{'='*90}", flush=True)
        print(f"Simulation complete: {step} steps, total time = {self.time:.6f}, final dt = {self.dt:.6f}", flush=True)
        print(f"Total wall time: {time.time() - start:.2f}s", flush=True)
        print("="*90 + "\n", flush=True)
        self._save_final(series)
        return True

    def _print_header(self):
        """Grid summary and column titles; returns the titles."""
        scheme = {'AB2': "AB2 + Crank-Nicolson z-diffusion",
                  'RK3': "low-storage RK3 + Crank-Nicolson z-diffusion per substep",
                  'FE': "Forward Euler (Explicit)"}
        plus = self.Re_tau / self.delta             # 1 / wall unit, at the target Re_tau
        dz_min, dz_max = self.dz_f.min().item(), self.dz_f.max().item()
        print("="*90, flush=True)
        print(f"Time stepping scheme: {scheme[self.time_scheme]}", flush=True)
        print(f"Grid: {self.nx}×{self.ny}×{self.nz}  |  Domain: {self.Lx:.2f}×{self.Ly:.2f}×{self.Lz:.2f}  |  "
              f"dx={self.dx:.3f}, dy={self.dy:.3f}, dz_min={dz_min:.3f}, dz_max={dz_max:.3f}  |  "
              f"dx⁺={self.dx * plus:.1f}, dy⁺={self.dy * plus:.1f}, "
              f"dz⁺_min={dz_min * plus:.1f}, dz⁺_max={dz_max * plus:.1f}", flush=True)
        print("="*90, flush=True)
        self._audit_dtypes()
        print("="*90, flush=True)
        header = (f"{'Step':>6} {'Time':>10} {'dt':>10} {'max(div)':>12} "
                  f"{'u_bulk':>10} {'u_tau':>10} {'forcing':>12}")
        if self.canopy is not None:
            header += f" {'canopy_Fx':>12} {'u_tau_tip':>10} {'ibm_it':>6}"
        if self.obstacles is not None:
            header += f" {'form_drag':>10} {'fric_drag':>10} {'u_tau_tot':>10} {'leak':>9}"
        if self.sgs is not None:
            header += f" {'nut/nu':>8}"
        print(header, flush=True)
        print("="*90, flush=True)
        return header

    def _diagnose(self, u_bulk):
        """Scalars of the current step, for the printed row and timeseries.npz."""
        diag = {'max_div': float(self.slabs.over_all(self._divergence().abs().max(), 'max')),
                'u_bulk': float(u_bulk),
                'u_tau': float(self._u_tau()), 'forcing': float(self.forcing)}
        if self.canopy is not None:
            # u_tau_tip: equilibrium estimate from the momentum balance above the
            # tips. The rigorous one comes from the total stress, in post-processing.
            diag['canopy_drag_x'] = self.canopy_drag[0].item()
            diag['u_tau_tip'] = math.sqrt(max(diag['forcing'] * self.delta, 0.0))
        if self.obstacles is not None:              # per unit plan area, like u_tau^2
            ob, area = self.obstacles, self.Lx * self.Ly
            every = self.slabs.over_all
            diag['form_drag'] = float(every(ob.form_drag_profile(self.p).sum())) / area
            diag['fric_drag'] = float(every(ob.friction_drag_profile(self.u, self.nu).sum())) / area
            diag['leak'] = float(every(ob.leak(self.u, self.v, self.w), 'max'))
        balance = self.momentum_balance()
        if balance is not None:
            print(f"  momentum balance: f*delta/tau_wall = {balance:.6f}", flush=True)
        for scalar in self.scalars:                 # in timeseries.npz, not in the printed row
            diag.update(scalar.diagnostics())
        if self.vegetation is not None:
            diag.update(self.vegetation.diagnostics())
        return diag

    def _print_row(self, diag):
        row = (f"{self.current_step:6d} {self.time:10.6f} {self.dt:10.6f} {diag['max_div']:12.3e} "
               f"{diag['u_bulk']:10.6f} {diag['u_tau']:10.6f} {diag['forcing']:12.3e}")
        if self.canopy is not None:
            row += (f" {diag['canopy_drag_x']:12.4e} {diag['u_tau_tip']:10.6f}"
                    f" {sum(self.canopy.last_iters.values()):6d}")
        if self.obstacles is not None:
            row += (f" {diag['form_drag']:10.6f} {diag['fric_drag']:10.6f} "
                    f"{self.obstacles.friction_velocity(diag['forcing']):10.6f} {diag['leak']:9.2e}")
        if self.sgs is not None:
            nut = self.sgs.nu_t[1:-1, 1:-1, 1:-1]
            mean = nut.mean() if self.slabs.size == 1 else (
                self.slabs.over_all(nut.sum(dtype=torch.float64)) / (self.nx_all * self.ny_all * self.nz))
            row += f" {(mean / self.nu).item():8.4f}"
        print(row, flush=True)

    def _is_finite(self):
        here = all(torch.isfinite(f).all() for f in (self.u, self.v, self.w, self.p))
        return self.slabs.over_all(0.0 if here else 1.0, 'max') == 0.0      # every slab

    def _sample_statistics(self):
        """Add the current field to the running sums. Everything stays on the device."""
        if self.turbulence_stats.n_samples == 0:
            print(f"  [Stats] Starting statistics collection at t = {self.time:.3f}", flush=True)
        if self.obstacles is not None:
            self.turbulence_stats.accumulate_statistics(
                self.u, self.v, self.w, self.p, self.forcing)
        else:
            fx_profile = None
            if self.canopy is not None:             # ring i <-> interior cell i
                fx_profile = torch.zeros(self.nz, dtype=torch.float64, device=self.device)
                fx_profile[:self.canopy.n_rings] = self.canopy.last_fx_rings
            self.turbulence_stats.accumulate_statistics(
                self.u, self.v, self.w, self._u_tau(), fx_profile=fx_profile)
        if self.sgs is not None:
            self.sgs.accumulate()
        for scalar in self.scalars:
            scalar.accumulate(self.u, self.v, self.w)

    # ------------------------------------------------------------------- output

    def _movie_due(self):
        if self._next_movie is None:                # the first one at once
            self._next_movie = self.time
        return self._next_movie

    def _save_movie(self):
        """The scalars as they are in the field files (with their ghosts), the levels up
        to movie_zmax and one more. Written under another name first: whoever watches
        the folder never sees half a file."""
        top = self.nz if self.movie_zmax is None else min(
            self.nz, int((self.z_c[1:-1] <= float(self.movie_zmax)).sum()) + 1)
        path = os.path.join(self.results_folder, f'movie_t{self.time:09.3f}.npz')
        np.savez(path + '.part.npz', time=self.time, step=self.current_step, Lx=self.Lx, Ly=self.Ly,
                 z_c=self.z_c[:top + 2].cpu().numpy(), z_f=self.z_f[:top + 1].cpu().numpy(),
                 **{scalar.key: scalar.c[:, :, :top + 2].cpu().numpy() for scalar in self.scalars})
        os.replace(path + '.part.npz', path)
        self._next_movie = (math.floor(self.time / self.t_movie + 1e-9) + 1) * self.t_movie

    def _save_fields(self, name):
        save_flow_fields(self.u, self.v, self.w, self.p, self.z_c, self.z_f,
                         self.Lx, self.Ly, self.current_step, self.time,
                         float(self._u_tau()), float(self.forcing), self.results_folder, name,
                         extra={scalar.key: scalar.c for scalar in self.scalars})

    def _save_checkpoint(self, series):
        """Time series, rolling field checkpoint and the matching statistics state."""
        series.flush()
        self._rotate_checkpoint()
        self._save_fields('fields.npz')
        if self.turbulence_stats is not None and self.turbulence_stats.n_samples > 0:
            self.turbulence_stats.save_state(self.stats_state_path)
            self._save_sgs_stats()

    def _rotate_checkpoint(self):
        """Keep the previous checkpoint, and only that one, as *_prev.npz.

        Field and statistics are rotated together so each pair is consistent, and
        a job killed while writing still leaves a complete checkpoint behind.
        """
        names = ['fields.npz', 'sgs_stats.npz'] + [scalar.stats_file for scalar in self.scalars]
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
        """The statistics that the subgrid model and the scalar keep themselves."""
        if self.sgs is not None:
            self.sgs.save(os.path.join(self.results_folder, 'sgs_stats.npz'), self.z_c, self.z_f)
        for scalar in self.scalars:
            scalar.save_stats(os.path.join(self.results_folder, scalar.stats_file),
                              self.z_c, self.z_f)

    def _save_final(self, series):
        """Checkpoint at the last step, final statistics and final field."""
        # Bring the checkpoint up to the last step, so that the field and the
        # statistics always belong together and --continue neither repeats nor skips
        # samples.
        if self.current_step > self.initial_step and self.current_step % self.n_save != 0:
            self._save_checkpoint(series)
        if self.turbulence_stats is not None and self.turbulence_stats.n_samples > 0:
            print(f"\nFinalizing turbulence statistics ({self.turbulence_stats.n_samples} samples collected)...", flush=True)
            self.turbulence_stats.save_statistics(self.stats_output_path)
        plot_profile(self.u[0, 0, :], self.z_c, 'u', 'z', 'Final velocity profile',
                     'u_profile_final.png', self.results_folder)
        self._save_fields('fields_final.npz')
