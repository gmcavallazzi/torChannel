# LES and solid obstacles

Two additions that work separately or together. LES runs with `time.scheme: AB2` or
`RK3`; obstacles need `AB2`.
With neither enabled the DNS path is unchanged by them (checked bit for bit).

## LES

```yaml
les:
  enabled: true
  model: wale          # wale | vreman | smagorinsky
  coefficient: 0.325   # optional; defaults 0.325 / 0.07 / 0.1
  model_dtype: float32 # optional; nu_t (gradient + model) in fp32, the stress divergence in the field dtype
```

Eddy-viscosity closures, `tau_ij = 2 nu_t S_ij`, with the full strain (the transpose
part matters because `nu_t` varies). WALE and Vreman vanish in laminar shear and need
no wall damping. Smagorinsky is undamped and wrong at walls; it is there as a baseline.

- **nu_t in fp32.** On the GB10 fp64 is 1/64 of fp32 and the model algebra is
  flop-bound: WALE took 376 ms per step at 576x432x230 in fp64, 12 ms in fp32,
  with nu_t within 1e-6. `model_dtype: float64` computes it in fp64.
- **Wall-resolved only.** There is no wall model: keep `dz+ ~ 1` at the wall.
  `nu_t` is exactly zero on every wall, so wall stress stays purely molecular.
- **Time step.** The term is explicit and adds a viscous limit, applied when
  `dt_update_interval > 0`. With a fixed `dt` it is your responsibility.
- **Output.** `sgs_stats.npz` holds the mean `nu_t(z)` and SGS shear stress. Add the
  latter to the resolved `-<u'w'>` before judging a stress balance.
- **Learned closures.** `flow.sgs.model` is any callable `f(g, d) -> nu_t`, with
  `g[i][j] = du_i/dx_j` (nine `(nx, ny, nz)` tensors) and `d` the three filter widths:

  ```python
  flow = ChannelFlow("examples/les_re395/config.yaml")
  flow.sgs.model = lambda g, d: my_net(features(g, d))    # returns (nx, ny, nz)
  flow.run_simulation()
  ```

## Obstacles

```yaml
obstacles:
  enabled: true
  type: cubes                 # cubes | boxes | file
  h: 1.0
  n_x: 2
  n_y: 2
  layout: staggered           # staggered | aligned
  n_iter: 1
```

`type: boxes` takes `boxes: [[x0, x1, y0, y1, z0, z1], ...]`; `type: file` takes a
`.npy` of building heights `(nx, ny)` or a cell mask `(nx, ny, nz)`.

**Labels** say which building each column of the plan is, for what treats buildings one
by one: the scalar's `surfaces` give each its own heat exchange
([CONFIG_GUIDE.md](CONFIG_GUIDE.md#surfaces)). Boxes and cubes are numbered from 1 in
their order (of two that overlap the later has the column) and 0 is open ground.
`labels: buildings.npy` gives them instead, as integers of shape `(nx, ny)`, and is the
only way with `type: file`: any integers will do, the identifiers of a map for one, and
columns of open ground may carry labels too (a park, a road).

**Geometry is grid-aligned.** Faces that miss a grid face are snapped, with a warning.
Use `stretching_type: uniform`, or `hybrid` with `z_transition` at or above the roofs
and `gamma_stretched: auto`, which continues the uniform spacing smoothly. See
`examples/urban_cubes/config_fast.yaml`.

**Method.** Velocity nodes on and inside solids are held at zero. The tangential
no-slip plane is put at the surface, not at the first solid node half a cell deeper,
by correcting the wall flux inside the implicit solve. Pressure is still solved by FFT
over the whole box, so the flow is divergence-free to round-off but a small residual
velocity ("leak", printed every `n_out`) remains on solid nodes. It shrinks with `dt`
and with `n_iter`, at one extra Poisson solve per iteration.

**`U_bulk` is the superficial velocity**: volume flux over the whole cross-section.
To fix `u_tau` instead, set `flow.pressure_gradient`. This also works in a plain channel.

**`u_tau`** in the `u_tau_tot` column is that of the total drag, from the body force on
the fluid volume. The plain `u_tau` column is ground friction only.

**Statistics** differ from the channel ones, because plane averages are not Reynolds
averages between buildings. The time mean is kept in 3-D and the momentum flux is split
into Reynolds and dispersive parts; see `torchannel/obstacle_stats.py`.

## Has it settled? Decide after seeing the history

Guessing `t_stats` in advance is a gamble. Spin up without statistics, look, then
sample; every `--continue` adds to the statistics already on disk.

```bash
torchannel-run case.yaml --no-stats --t-max 200        # spin up
python scripts/check_stationarity.py results_case      # plot and judge
torchannel-run case.yaml --continue --t-max 400        # sample
torchannel-run case.yaml --continue --t-max 600        # sample more, same averages
torchannel-run case.yaml --continue --reset-stats ...  # or: drop what was sampled
```

`check_stationarity.py` writes `history.png` (u_tau, forcing, U_bulk, drag), looks for
the end of the transient, and tests for drift with autocorrelation-aware error bars.
In a plain channel it also checks that the flow is turbulent at all: steady streamwise
vortices give a perfectly flat history. Then check the averaged stress balance, which
the plot scripts report.

What to expect:

- Constant flow rate: `u_tau` and `forcing` settle in ~10 `delta/u_tau`.
- Constant pressure gradient: `U_bulk` relaxes over `~ U_bulk / (2 f)`.
- Cubes: Coceal et al. (2006) spin up for 200 `h/u_tau` and average over 400. Averaging
  over 50 leaves a spurious dispersive stress above the roofs.

**Starting field.** Interpolate a turbulent channel (`type: interpolate`). A field in
other length units is fitted with `source_half: stretch`, which maps its full height
onto the new one. The vortices of `type: vortices` have no streamwise variation; with only weak noise on
top, the flow can stay non-turbulent indefinitely.

**Checkpoints.** `fields.npz` and the statistics states are written every `n_save`
steps and at the end of the run. The previous set is kept as `*_prev.npz`, and only that
one. To go back to it, rename the files together.

## Verification

In `tests/test_regression_les.py` and `tests/test_regression_obstacles.py`:

| check | result |
|---|---|
| solid slab vs. a channel with a raised floor | equal to 1e-9 |
| slot between full-height walls vs. the analytic duct flow | second order |
| cube: form drag + friction + ground stress vs. applied force | closes to 1e-5 (2e-8 measured) |
| SGS term: net force on the flow | zero to round-off |
| SGS term with constant `nu_t` vs. the molecular Laplacian | equal away from walls |

<!-- VALIDATION -->
