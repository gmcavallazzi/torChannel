# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TorChannel is a GPU-accelerated Direct Numerical Simulation (DNS) solver for incompressible turbulent channel flow, built with Python/PyTorch. `torch.float64` is the default and the reference path; `compute.precision` also offers `mixed` and `float32` (see Precision below).

## Commands

```bash
# Install (editable). The modules now live in the `torchannel` package.
pip install -e ".[plot,test]"

# Run a simulation (local, GB10 GPU: PYTORCH_JIT=0 is REQUIRED — see GPU notes)
PYTORCH_JIT=0 TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1 \
    torchannel-run examples/re180_open/config.yaml
# `python main.py <config>` does the same from a clone

# Submit on the local SLURM (single node, partition "compute"). Scripts read slurm/local.env
# (PYTHON and data paths). The whole slurm/ folder is local to this machine and gitignored
sbatch slurm/canopy_monti_gb10.sh        # writes slurm-canopy-<jobid>.out

# Assertion-based tests (pytest). tests/diagnostics/ holds ~55 standalone
# print-based scripts that are NOT collected -- see pyproject norecursedirs.
PYTORCH_JIT=0 pytest -m "not gpu"        # CPU subset, what CI runs
PYTORCH_JIT=0 pytest                     # + the GPU agreement test
PYTORCH_JIT=0 python tests/diagnostics/test_derivative.py   # a legacy standalone diagnostic

# Post-process
python post_process.py results/fields.npz --config config550.yaml
python plot_statistics.py results/turbulence_stats.npz --config config550.yaml
python plot_statistics.py results/turbulence_stats_state.npz --checkpoint --config config550.yaml
# --reference {mkm180,mkm590,lm550} overlays published DNS; --open-channel is
# auto-detected from --config. `module load texlive` first (figures use usetex).
python scripts/plot_timeseries.py slurm-canopy-291.out       # parse solver stdout diagnostics
python scripts/plot_snapshot.py results_canopy_monti/fields.npz   # 4-cut snapshot figure
```

## GPU notes (GB10 / sm_121)

The local GPU (NVIDIA GB10) cannot NVRTC-compile the legacy TorchScript fuser, so all runs need `PYTORCH_JIT=0` (the `@torch.jit.script` decorators become passthroughs). Two opt-in speed layers replace it:
- `TORCHANNEL_COMPILE=1` — torch.compile (Inductor/Triton) on the hot kernels (needs `CC=gcc`)
- `TORCHANNEL_POISSON_CUDAGRAPH=1` — CUDA-graph capture of the FFT-Poisson solve

**fp64 is the wall on this GPU**: measured 0.18 TFLOP/s fp64 against 7.2 fp32 (a factor 40), with 273 GB/s of memory. Most fp64 stencils are therefore ARITHMETIC-bound, not memory-bound (the fused RHS kernel: 120 ms in fp64, 9.5 ms in fp32, whatever the tile): cut operations per point (shared fluxes, no divisions) before tuning memory access.

`CC=gcc` is needed even without `TORCHANNEL_COMPILE`: the Triton Thomas kernels (`tridiag.py`) build a launcher stub with `$CC`, and the HPC SDK's `nvc` rejects its flags. Never write a Python number into a CUDA tensor in the time loop (`x[0] = 0.0`, `torch.as_tensor(dt, device=cuda)`): it is a blocking copy that stalls the CPU until the GPU drains — use `fill_()`/`zero_()` on a persistent tensor.

## Architecture

**Layout**: the solver lives in the `torchannel/` package; import it as `from torchannel.solver import ChannelFlow`. There are no top-level module shims any more. `main.py`, `plot_statistics.py` and `post_process.py` are the only top-level scripts.

**Entry point**: `torchannel-run` (or `main.py`) → creates `ChannelFlow` (from `torchannel/solver.py`) and calls `run_simulation()`.

**Core modules**:
- `solver.py` — `ChannelFlow`: time-stepping loop, restart logic, adaptive dt (CFL), exact bulk-velocity forcing, fused BC kernel. Setup is one method per part (`_build_grid`, `_build_models`, `_setup_pressure`, ...), and `step_imex` reads as the algorithm. `run_simulation` returns False on NaN. Valid `time.scheme` values: `"AB2"` (default; `"IMEX"` is an alias; AB2 advection + xy-diffusion, Crank–Nicolson implicit z-diffusion), `"RK3"` (low-storage RK3 as in CaNS, CN + projection per substep; plain channel and LES only), `"FE"` (fully explicit Forward Euler with instantaneous bulk-velocity correction — testing/small cases only). The explicit half of CN must act on `u^n` ALONE (the explicit increment goes in through `add=` of `diffuse_z_`): applied to `u^n + A` both schemes drop to first order. Guarded by `test_both_schemes_are_second_order`.
- `timeseries.py` — `TimeSeries`: buffered rows of `timeseries.npz`
- `operators.py` — staggered-grid advection/diffusion, implicit z-diffusion tridiagonal solves, fused kernels (`compute_momentum_rhs_fused_imex` is the one used by IMEX), fused CFL
- `stencils.py` — fused Triton kernels for the explicit IMEX stencils: `momentum_rhs_imex_` (advection + xy-diffusion of u, v, w in ONE kernel, each edge cross-flux formed once for both equations that share it; into two alternating persistent RHS buffers, ghosts stay zero) `project_` (u -= dt grad p, all three components), `divergence_` (into the Poisson input) and `project_update_` (projection + bulk shift + pressure update in one pass). `momentum_rhs_imex_` can also form the whole explicit increment in place. The solver uses them on CUDA with Triton and z-contiguous fields, else the PyTorch operators. Scalars go in as a cached device tensor: Triton passes a Python float as fp32.
- `tridiag.py` — batched tridiagonal solvers. `sweep_`: in-place Thomas (Triton, one thread per column), with a kernel per memory layout. z contiguous (velocity, `operators.diffuse_z_`): tiles of 32 (fp32) or 16 (fp64) levels per load, and the kernel forms the Crank–Nicolson right-hand side. z strided (the FFT modes): one level per load. **The modes are NOT z-contiguous**: each `torch.fft` transform leaves its own direction contiguous (y in the modes, x in the pressure it returns), so the Poisson factors are stored y-contiguous too and the pressure goes back through a tiled transpose (`stencils.copy_`). Benchmark on those layouts. `thomas_factor`/`thomas_solve`: two Triton kernels used by the obstacles' masked solve (they keep the factors while dt is unchanged). PCR as the CPU / no-Triton fallback and test reference. `TORCHANNEL_TRIDIAG=pcr` forces PCR. A Triton build failure falls back to PCR with ONE warning — on the GB10 that means `CC` was not `gcc`
- `projection_fft.py` — FFT (x,y) + Thomas (z) Poisson solver on the field's own layout: `rfft` along x then `fft` along y (two 1-D transforms: faster than `rfft2` in fp64 on the GB10), z solved in place by `tridiag.sweep_`, no transposes; modified wavenumbers; Neumann pressure BCs at both walls; singular (0,0) mode pinned
- `projection.py` — dense direct Poisson solver (small grids/testing only) + `project_velocity`
- `initflow.py` — init: `parabolic`, `uniform`, `vortices` (+ random perturbations), restart from file, and `interpolate` (staggered-aware trilinear regrid of a saved field from a DIFFERENT grid/domain — treated as a FRESH start: time resets, field rescaled to `U_bulk`)
- `utils.py` — grid generation (`symmetric`/`bottom` tanh, `hybrid`, `double` canopy grid), divergence, u_tau, bulk velocity, field I/O
- `turbstats.py` — `TurbulenceStats`: mean profile, Reynolds stresses, skewness, canopy drag profile, 2D spectra (legacy two-wall z⁺ plane or multi-plane via `statistics.spectra_z`); running sums + `n_samples` for restartable accumulation
- `canopy.py` — `RigidCanopyIBM`: RKPM direct-forcing IBM for rigid filamentous canopies (Monti et al. 2022); see `docs/CANOPY.md`. Only wired into the IMEX scheme; forcing applied after the implicit z-solve, before projection, never into the AB2 history.
- `scalar.py` — `Scalar`: passive scalar at the cell centres, central flux-form advection, explicit diffusion, AB2 with its own history; advanced at the top of `step_imex` with `u^n`. The flow must run AB2, with or without obstacles and LES (refused with canopy, RK3). `scalar.scheme`: `central` (AB2 with its own history), `upwind` (one Euler step) or `limited` (MUSCL with the division-free monotonized-central limiter, Heun = mean of two Euler steps, both with u^n). The bounded two need the sum of the Courant numbers, which is `CFL_target`, below 1 and 1/2. With LES `_step_scalar` updates nu_t first and the momentum step reuses it (`add_rhs(update=False)`, flag `_nut_is_current`): one nu_t evaluation per step, and the face diffusivity is alpha + mean(nu_t) / Sc_t. With obstacles the fluxes through the faces of solid cells are multiplied by zero (`_open`), so c stays zero in the solids and the total is conserved to round-off; a uniform c then moves by the projection's leak only. Stored as `c` in the field files. Its statistics (`accumulate`, `save_stats`, `load_stats`; `scalar_stats.npz`) live next to the subgrid model's and are rotated and restarted with them. Sources (`scalar.sources`) are index ranges of cells, not masks: `rate` goes into the RHS, `relax` is applied after the AB2 update with the exact factor 1 - exp(-dt/tau), `wall` rewrites the bottom ghost over its rectangle in `apply_bc`. With `scalar.buoyancy` it builds `force_w` = dt * buoyancy * (c - reference) at the interior w nodes from c^n and c^{n+1} (the scalar is advanced first, so the force is mid-step with no history), which `_add_buoyancy` adds to the increment of w.
  Its right-hand side is one Triton kernel on CUDA (`stencils.scalar_rhs_`: the three schemes, nu_t and the solids as compile-time variants, written into two alternating buffers that are the AB2 history), `Scalar._rhs_eager` elsewhere and as the kernel's reference (`test_fused_rhs_matches_the_operators`).
- `parallel.py` — several GPUs, one process each (not yet used by the solver): `Slabs` cuts the domain along x or y, never z, and does `halo`, `redistribute` (slabs cut along the other axis, for the FFT) and `total`/`largest` on top of a transport with two methods, `exchange` and `reduce`. `NCCL` (torch.distributed) and `Serial` are the transports; `tests/test_parallel.py` runs the same checks over a third one made of threads, on the CPU. Keep everything that depends on how data moves inside the transports. `projection_fft.solve_poisson_slabs` is the pressure solve on slabs (transform along the uncut axis, redistribute, transform along the cut one, the wall-normal solve of this process's modes, and back); `tests/parallel_checks.check_poisson` holds it to `solve_poisson_fft`.
- `les.py` — `SubgridModel`: WALE / Vreman / Smagorinsky / custom `f(g, d) -> nu_t`, explicit in the RHS, AB2 or RK3. Wall-resolved, no wall model. See `docs/LES_AND_OBSTACLES.md`
- `obstacles.py` + `obstacle_stats.py` — grid-aligned solids (urban cubes) with their own Crank–Nicolson solve, and 3-D time means split into Reynolds and dispersive stress. `ObstacleStats` REPLACES `TurbulenceStats` when `obstacles.enabled`. `U_bulk` is superficial; Re_tau = u_tau h / nu with u_tau from the total drag
- `control.py` — `ChannelFlowEnv`: steppable control environment (observation = wall shear stress, action = wall blowing/suction, reward = drag reduction), plus `OppositionControl` and an optional `to_gym()` adapter. IMEX only. See `examples/opposition_control/`.
- `cli.py` — `torchannel-run` / `torchannel-stats` console entry points.
- `data/reference/` — digitised MKM (1999) and Lee & Moser (2015) profiles, REMAPPED to torChannel axes (the references use y as wall-normal: their `R_vv`→`ww`, `R_ww`→`vv`, `R_uv`→`uw`). Regenerate with `scripts/fetch_reference_data.py`.

**Utility scripts**: (in `scripts/`) `generate_grid.py` (grid + memory estimate from `config.yaml`, `--Re` override), `compute_gamma_from_grid.py <grid.csv>` (back-out gamma of a symmetric grid), `find_optimal_gamma.py` (edit constants in file; C1-continuity gamma sweep for hybrid grids — the `double` grid's `gamma_outer: auto` does this automatically), `visualize_structures.py` (Q-criterion isosurfaces), `scripts/plot_snapshot.py`, `scripts/plot_timeseries.py`.

**Staggered grid**: u at x-faces, v at y-faces, w at z-faces, p cell-centered; one ghost layer all around. Periodic in x,y; walls in z. Bottom wall always no-slip; top wall `boundary_conditions.top_wall.type`: `dirichlet` (no-slip, closed channel) or `neumann` (free-slip, open channel — used with the canopy). Grid arrays: `z_f` (nz+1 faces), `z_c` (nz+2 centers incl. ghosts), `dz_f` (nz cell heights = face spacing), `dz_c` (nz+1 center-to-center spacings).

**Every field has a ghost plane at both ends of x and y, and index 0 is a ghost.** `u` and `v` are `(nx+2, ny+2, nz+2)` like `p`: the physical x-faces of `u` are `1..nx`, `u[0]` is the periodic image of `u[nx]` and `u[nx+1]` that of `u[1]` (`apply_bc_all`) — likewise `v` in y. So **`u[nx]` is the master copy of a physical face and `u[0]` is its ghost**. Any operator writing the u-RHS must cover `[1:nx+1]`, not `[1:nx]` (v: `[1:ny+1]`). Only `w` is different: `w[:, :, 0]` and `w[:, :, nz]` are the walls and must stay zero. Getting this wrong is silent — the plane still gets forcing, implicit z-diffusion and the pressure gradient, so nothing blows up; it just stops being advected, the flux form loses its telescoping property, and the operator injects `1/nx` of the applied force as spurious momentum (fixed in `47fe834`; it was worth +0.57% of `f·V` and a 0.9% error in the wall-stress balance). Guarded by `test_advection_conserves_momentum_globally` and `test_every_physical_face_gets_a_right_hand_side`. The planes `nx+1` of `u` and `ny+1` of `v` are there so that no operator or kernel wraps an index: on several GPUs they hold the neighbour's values. They are not in the field files, which keep `u` as `(nx+1, ny+2, nz+2)` and `v` as `(nx+2, ny+1, nz+2)`: `save_flow_fields` drops them, `load_flow_fields` restores them (`utils.with_far_ghosts`), so files, seeds and the scripts that read them are unaffected. **Negative indices and whole-array reductions on `u` along x (`v` along y) now see one more plane** — `u[-1]` is the ghost `nx+1`, not face `nx`.

**Configuration**: YAML. `config550.yaml` = closed channel Re_τ=550; `examples/canopy_monti/config*.yaml` = Monti canopy chain (fresh interpolate → run → stats). Key sections: `grid`, `domain`, `flow`, `boundary_conditions`, `initialization`, `time`, `solver`, `canopy`, `statistics`, `output`, `compute`.

## Key Conventions & Gotchas

- **Precision**: `compute.precision: float64` (default, bit-exact reference) | `mixed` (fp32 fields, fp64 Poisson) | `float32`. Statistics accumulators, grid metrics and the bulk-velocity controller stay fp64 in every mode. `main.py`'s `torch.set_default_dtype(torch.float64)` is left alone ON PURPOSE — it keeps every un-annotated factory call correct for free; only the large 3-D fields are threaded explicitly via `self.dtype`, with `dz_f_c`/`dz_c_c` compute-dtype metric copies. `_audit_dtypes()` asserts the layout at step 1, because a missed cast runs fp64 arithmetic and silently downcasts (correct, 2-5x slower, invisible). fp16/bf16 are rejected: `1/dz_min^2` ~6e6 overflows fp16's 65504.
- **No fp64 division in compiled 3-D kernels: pass reciprocal spacings in.** fp64 is 1/64 rate on the GB10 and a division is a long instruction sequence, and Inductor fuses a `1.0 / dz` computed INSIDE a compiled function into every element of the 3-D kernel (dividing by a Python float is a per-element division too). Form `1/dx, 1/dz_c, ...` in a thin eager wrapper and multiply inside (`compute_momentum_rhs_fused_imex`, `project_velocity`, `compute_divergence`, `les.sgs_rhs`): SGS divergence 135 -> 92 ms, pressure gradient 59 -> 30, divergence 40 -> 8 at 576x432x230. Agreement is to rounding.
- Reductions widen AFTER reducing over x,y. Passing `dtype=torch.float64` to a reduction upcasts the whole 3-D operand first (~500 MB of transient fp64 at production size).
- Performance kernels use `@torch.jit.script` (bypassed under `PYTORCH_JIT=0`) and optionally `torch.compile`. TF32 is deliberately OFF: no matmul in the hot path to accelerate, and it would degrade the RKPM moment solve.
- Boundary conditions via ghost cells (index 0 and -1); linear-reflection ghosts for Dirichlet (`u[0] = -u[1]`)
- **Statistics enable switch is `statistics.n_stats > 0`** — the `enabled:` key in some configs is IGNORED by the code
- **Open channel (`top_wall: neumann`): use `statistics.spectra_z` (physical heights), NOT `z_plus_target`.** The legacy path assumes two walls and δ=Lz/2, so it picks planes at 2x the intended z+ and pairs a near-wall plane with one at the free surface.
- Restart: set `initialization.field_file` (+ `reset_time: false`) → time/step continue, results folder preserved, `timeseries.npz` appended; restart statistics separately via `statistics.restart_state_file` (grid dims and spectra shapes are validated). `initialization.type: interpolate` + `field_file` is NOT a restart (fresh start, t=0, velocity rescaled).
- `fields.npz` is a rolling checkpoint overwritten every `n_save` steps; `output.n_snapshot > 0` archives `fields_t<time>.npz` snapshots; NaN detection saves `fields_error.npz` and aborts
- Re_τ delta convention: canopy → δ = Lz − h; open channel (neumann top) → δ = Lz; closed channel → δ = Lz/2. This is now threaded consistently: the solver passes `delta` and `top_wall_bc_type` into `TurbulenceStats`, and `plot_statistics.py` detects the open channel from `--config` (override with `--open-channel`). FIXED (was: u_tau averaged the bottom wall with the FREE SURFACE on open channels, inflating it ~7x; and δ was hard-coded Lz/2 in both files)
- Canopy runs: `canopy.h` should equal `domain.z_transition` (warning otherwise); post-process with `plot_statistics.py --canopy-height h` to get Re_τ,in/out per Monti conventions
- `rebuttal/` and `results/duct_*`, `results/herringbone*` etc. are artifacts of a separate fractal-mixing side project (LaTeX rebuttal document) — not part of the channel/canopy code path; all untracked
- `.gitignore` anchors `config.yaml` to the repo root (`/config.yaml`). Unanchored it matched at any depth and silently excluded `examples/*/config.yaml`
- Seeds: `python scripts/fetch_seeds.py re180|re395|re912|canopy|cubes` downloads developed fields from Zenodo (10.5281/zenodo.22099568) into the gitignored `seeds/`, where the example configs look for them. Published files are pinned by SHA-256; a new field needs a new Zenodo version.
- Statistics accumulate as running sums divided by sample count, enabling restart without data loss
- **Reynolds stresses: three conventions that all bias `u'` low and `w'` not at all**, so getting any of them wrong looks exactly like numerical dissipation acting on the streamwise component, or like wall-parallel under-resolution. All three cost ~0 to do right:
  1. **About the TIME mean, not the instantaneous plane mean.** `<(u-<U>)^2> = <(u-U(t))^2> + var_t(U(z))`; the second term must be accumulated (`Usq_sum` etc.) or `u'u'` is low by it. Invisible in `w'w'` and `<u'w'>`: continuity + periodicity pin the plane mean of `w` to zero identically (verified `|W| < 4e-16`) — unless a wall velocity is imposed, which is why the `W`/`UW` terms are kept.
  2. **At each component's OWN node, not the cell centre.** The 2-point average to the cell centre is a low-pass filter, `cos(k*d/2)`, removing variance in proportion to the spacing in *that component's* staggered direction — `dx` for u, `dy` for v, `dz` for w. `u` and `v` already sit at z-centres, so no interpolation is needed at all. `w'w'` is formed at z-faces and the *profile* interpolated (statistic, not field). Matters most for the **spectra**: the filter multiplies `E_uu(kx)` by `cos^2(kx*dx/2)`, exactly zero at the cutoff — a manufactured high-k roll-off in the very diagnostic used to judge resolution.
  3. **Fold a closed channel about the centreline** in post-processing (`<u'w'>` odd, the rest even; before `compute_dUdz`). Free 2x samples.
  `<u'w'>` needs co-location whatever you do, and is insensitive to the choice (two natural co-locations agree to 0.00%). CaNS agrees on 1 and 2 (`out1d_chan`, `output.f90`); it defers 1 to post-processing by writing `um` and `u2` per snapshot, so naively time-averaging its `u2` column reproduces the bias.
- **Bulk forcing is an exact one-step constraint, not a controller.** `_force_and_project` shifts `u` uniformly so `u_bulk` lands on target (divergence-free, so it commutes with the projection) and *diagnoses* the force. It is NOT added to the momentum RHS — doing so puts it through AB2 as `1.5f_n - 0.5f_{n-1}`, extrapolating a control signal. The `0.1/dt` integral controller it replaced was an undamped oscillator (period ~20 steps) whose gain, and therefore closed-loop response, scaled with dt — which denies the scheme any clean temporal order and silently contaminates dt sweeps.
- **`solver.incremental_pressure` (default true) does not change the velocity.** Because the Poisson operator is built with `L = D·G` exactly, `p' + p^n = p`, so incremental and non-incremental projection give identical `u^{n+1}` up to the implicit-diffusion splitting (~1e-3 relative). It changes what `self.p` *means* — the accumulated physical pressure rather than a one-step potential. Do not expect it to move statistics.
