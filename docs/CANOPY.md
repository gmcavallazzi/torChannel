# Rigid canopy flows (RKPM immersed boundary)

Simulates turbulent open-channel flow over a submerged rigid filamentous
canopy, following Monti, Nicholas, Omidyeganeh, Pinelli & Rosti (2022),
*"On the solidity parameter in canopy flows"* (JFM / arXiv:2205.08050).
Reference config: `examples/canopy_monti/config_paper.yaml` (θ=0°, λ=0.35, Re_b=6000).

**Heights**: in the paper H is the whole depth, canopy included, so `Lz = 1` and
`h = 0.25`, with Re_b = U_b·H/ν. The Re_τ printed by the solver and by
`plot_statistics.py` use the depth above the tips, `Lz − h`; `compare_monti.py` uses H.

## Method

Direct-forcing immersed boundary with RKPM transfer (Pinelli et al., JCP 2010):

- Each filament = a stack of cross-section **rings of 4 surface markers**
  (one ring per wall-normal grid cell crossed; `markers_per_ring: 1` gives a
  centerline-only debug mode). Effective diameter `canopy.diameter` ≈ 2.2 Δx.
- **Filaments are placed randomly within their ΔS² lattice tile** (seeded).
  This is physically required: regular spacing locks the canopy/outer-layer
  exchange (channeling, meandering of ejections/sweeps).
- Interpolation weights: Roma (1999) kernel windows corrected by linear
  reproducing conditions on the non-uniform staggered grid → exact linear
  interpolation, machine-precision partition of unity, one-sided supports at
  the wall. Spreading = transpose ÷ node volume, so a marker coefficient y adds
  exactly y of momentum.
- **Converged direct forcing.** Every step, for each component, the marker
  coefficients solve S y = −interp(u), S = interp∘spread (symmetric positive
  definite): Jacobi-preconditioned CG, matrix-free, warm-started from the
  previous step, to `forcing.rtol` (default 1e-3) of the slip before forcing,
  `forcing.max_iter` at most. The velocity at the markers is then zero to rtol.
  The solver prints the CG iterations of the step (u+v+w) as `ibm_it`.
- **Assembled once, sparse.** Interpolation Wi (N_L × touched nodes), spreading
  Ws = Wiᵀ/V and S = Wi Ws are CSR matrices with 32-bit indices (S: 28 nonzeros
  per row). Interpolation = gather of the touched nodes (4.95 M of 58 M) + SpMV;
  spreading = SpMV + scatter onto unique nodes (deterministic, no atomics). One
  S product is 1.2 ms against 20 ms matrix-free. Monti canopy, 553k markers: the
  forcing costs 61 ms per step (≈ 4/3/4 CG iterations at steady state), less than
  the 102 ms of the two relaxation passes it replaced.
- Why not a fixed number of relaxation passes (the scheme this replaced, with a
  gain `alpha`, `n_iter` and an ε scaling of the spreading): it leaves a residual
  slip, fluid leaking through the filaments. In the Monti canopy two passes left
  28× the converged rms slip and 0.7% → 0.2% less canopy drag over the first
  50 → 150 steps from the same field. The converged answer does not depend on
  how the spreading is scaled (ε, Pinelli et al. 2010 eq. 47, only preconditions
  it), and it has no gain, hence no stability limit. The old keys `alpha`,
  `n_iter`, `rkpm.normalize`, `rkpm.epsilon` are ignored with a warning.
- S is well conditioned with 4 markers per ring (cond ≈ 30 for u, v; ≈ 230 for
  w, one filament); 8 per ring puts markers closer than the mesh, the failure
  mode of Pinelli et al. (2010, table 1). Filaments within ~3.7 Δx of a
  neighbour do the same locally, which costs CG iterations, not correctness.
- The force is applied to u,v,w directly after the implicit z-diffusion and
  before the projection — it never enters the AB2 history, and it is fully
  compatible with `TORCHANNEL_COMPILE=1` and `TORCHANNEL_POISSON_CUDAGRAPH=1`
  (static gather/`index_add_` only; spreading uses atomics, so results differ
  in the last bits between runs).

## Grid

`stretching_type: double` (utils.generate_double_stretched_grid): tanh
clustering at **both** the canopy bed (z=0) and the filament tips
(z = `z_transition` = `canopy.h`), one-sided stretching above.
`gamma_outer: auto` solves for exact C1 continuity at the tips.

Give `domain.dz_bed` and `domain.dz_tip` to make the canopy tanh two-sided
(Vinokur form) with these exact end spacings; `gamma_canopy` is then ignored.
Size each from its own friction velocity: in the Monti case u_tau,bed ~ 0.045 and
u_tau,tip ~ 0.170, so a single symmetric gamma over-resolves the bed ~4x. The
solver prints nz and the largest neighbour ratio, and warns above 1.08.

dt is set by |w|/dz at the tips (|w| ~ 0.85 on the finest cells), not by the
horizontal CFL, which would allow ~10x more: the tip spacing is the cost driver.

## Workflow

1. **Initialize from an existing turbulent field** (any grid — full-channel
   fields use their lower half): `initialization.type: interpolate` +
   `field_file`. The field is trilinearly interpolated, rescaled to `U_bulk`,
   re-projected; time restarts at 0.
2. Run with **constant flow rate** (the default; do not switch to a fixed
   pressure gradient for canopy flows).
3. **Wait for the canopy transient to die out before statistics**: watch
   `canopy_drag_x`, `forcing` and `u_tau_tip` in `timeseries.npz` for a
   plateau (several flow-through times), then set `statistics.t_stats` past it.
4. Post-process with the paper's Reynolds-number conventions:
   `python plot_statistics.py results_canopy_monti/turbulence_stats.npz
   --config examples/canopy_monti/config.yaml --canopy-height 0.25`
   → reports **Re_τ,in** (bed shear) and **Re_τ,out** (total stress at z=h,
   target ≈ 1157 for λ=0.35), normalizes profiles by u_τ,out, marks z=h.

Runtime diagnostics: `canopy_Fx` (total streamwise force on the fluid) and
`u_tau_tip` = sqrt(forcing·(Lz−h)) (equilibrium momentum-balance estimate)
are printed every `n_out` steps and stored in `timeseries.npz`. Filament
positions/markers are saved to `canopy_geometry.npz` in the results folder.

## Comparison with Monti et al. (2022)

In the paper H is the whole depth, canopy included: L_y/H = 1 and h/H = 0.25, and
their mean velocity profile integrates to U_b over that depth. So the case to compare
is `config_paper.yaml`, with `Lz = 1`. The other three configs have `Lz = 1.25`
(H = 1 above the tips), which is a deeper flow with h/depth = 0.2, and are not
comparable with the paper.

```
sbatch slurm/canopy_monti_gb10.sh examples/canopy_monti/config_paper.yaml
python scripts/check_stationarity.py results_canopy_paper_nz230 --t-stats 25
python scripts/compare_monti.py results_canopy_paper_nz230
```

`torchannel/data/reference/monti2022_canopy.csv` holds their θ = 0 profiles of U and of the three
rms velocities, read from the vector figures. The driving force to match is
f H / U_b² = 0.0387 (their fig. 9a).

## Tests

```
python tests/diagnostics/test_double_grid.py
python tests/diagnostics/test_canopy_geometry.py
python tests/diagnostics/test_rkpm_reproduction.py
python tests/diagnostics/test_rkpm_convergence.py
python tests/diagnostics/test_ibm_forcing.py
python tests/diagnostics/test_ibm_single_filament.py
python tests/diagnostics/test_ibm_canopy_array.py
python tests/diagnostics/test_field_interpolation.py
python tests/diagnostics/bench_canopy_overhead.py   # production-size, needs the GPU
```
