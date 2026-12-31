# TorChannel Configuration Guide

This document provides a comprehensive reference for all configuration parameters. Working examples live in `examples/` (there is no top-level `config.yaml`).

---

## Table of Contents

1. [Configuration File Structure](#configuration-file-structure)
2. [Grid Parameters](#grid-parameters)
3. [Domain Size](#domain-size)
4. [Flow Parameters](#flow-parameters)
5. [Initialization](#initialization)
6. [Poisson Solver](#poisson-solver)
7. [Time Integration](#time-integration)
8. [Compute Device](#compute-device)
9. [Output Control](#output-control)
10. [Turbulence Statistics](#turbulence-statistics)
11. [Example Configurations](#example-configurations)
12. [Best Practices](#best-practices)

---

## Configuration File Structure

TorChannel uses YAML format for configuration. `config550.yaml` at the top of the repository is a
complete file to start from: a channel DNS as written, with every other option in it switched off and
its alternatives on the same line. The file is organized into logical sections:

```yaml
grid:          # Grid resolution
domain:        # Physical domain size
flow:          # Flow parameters
initialization: # Initial conditions
solver:        # Poisson solver selection
time:          # Time integration settings
compute:       # CPU/GPU selection
output:        # Output control
statistics:    # Turbulence statistics
```

---

## Grid Parameters

Defines the computational grid resolution.

```yaml
grid:
  nx: 192    # Number of grid points in streamwise (x) direction
  ny: 192    # Number of grid points in spanwise (y) direction
  nz: 128    # Number of grid points in wall-normal (z) direction
```

### Parameters

- **nx** (integer): Streamwise grid points
  - Periodic direction
  - Must be even for FFT solver

- **ny** (integer): Spanwise grid points
  - Periodic direction
  - Must be even for FFT solver

- **nz** (integer): Wall-normal grid points
  - Non-uniform stretched grid
  - Points cluster near walls (z=0, z=Lz)

### Guidelines

- Grid spacing in wall units should satisfy:
  - $\Delta x^+ < 11$ (streamwise)
  - $\Delta y^+ < 6$ (spanwise)
  - $\Delta z^+ < 0.5$ near wall (wall-normal)

---

## Domain Size

Defines the physical domain dimensions.

```yaml
domain:
  Lx: 12.567  # Streamwise domain length (e.g., 4π)
  Ly: 4.189   # Spanwise domain length (e.g., 4π/3)
  Lz: 2.0     # Wall-normal domain height (channel full height, 2δ)
  gamma: 2.6  # Clustering of the wall-normal grid at the walls
```

### Parameters

- **Lx** (float): Streamwise length
  - Periodic boundary conditions
  - Typical values: $2\pi\delta$ to $8\pi\delta$ (where $\delta = L_z/2$)
  - Larger domains capture longer wavelength structures

- **Ly** (float): Spanwise length
  - Periodic boundary conditions
  - Typical values: $\pi\delta$ to $4\pi\delta$
  - Must be large enough for spanwise correlations to decay

- **Lz** (float): Channel full height ($2\delta$)
  - Half-height $\delta = L_z/2$ is the characteristic length scale
  - No-slip walls at $z=0$ and $z=L_z$
  - Typical value: $L_z = 2.0$ (normalized by $\delta=1.0$)

- **gamma** (float): Grid stretching parameter of the `symmetric` and `bottom` grids
  (`stretching_type`); the other grids have their own parameters and do not read it
  - Controls near-wall grid clustering
  - Uses hyperbolic tangent stretching: $z(\xi) = \frac{L_z}{2} \left[1 + \frac{\tanh(\gamma\xi)}{\tanh(\gamma)}\right]$
  - Larger $\gamma$ → more clustering near walls
  - Typical range: 1.5-3.5
  - It used to be `flow.gamma`, which is still read. Given in both places it is an error

---

## Flow Parameters

Defines the Reynolds number and flow characteristics.

```yaml
flow:
  Re: 2870.0      # Bulk Reynolds number (Re = U_bulk * Lz / ν)
  Re_tau: 180.0   # Target friction Reynolds number (Re_τ = u_τ * δ / ν)
  U_bulk: 1.0     # Target bulk velocity
```

### Parameters

- **Re** (float): Bulk Reynolds number
  - Defined as: $Re = U_{\text{bulk}} \times \delta / \nu$
  - Determines kinematic viscosity: $\nu = U_{\text{bulk}} \times \delta / Re$
  - Example: $Re = 2870$ for $Re_\tau = 180$ at $L_z = 2.0$

- **Re_tau** (float): Target friction Reynolds number
  - Defined as: $Re_\tau = u_\tau \times \delta / \nu$ (where $\delta = L_z/2$)
  - Characterizes turbulence intensity
  - Common values: 180, 395, 550, 1000
  - Used for computing wall units ($z^+$) and initializing statistics

- **U_bulk** (float): Target bulk (mean) velocity
  - Maintained constant by adjusting pressure gradient forcing
  - Typically normalized to 1.0
  - Actual value: $U_{\text{bulk}} = \frac{1}{V} \iiint u \, dx \, dy \, dz$, where $V = L_x \times L_y \times L_z$

### Relationship Between Re and Re_τ

For turbulent channel flow:
- $Re_\tau \approx 0.09 \times Re^{0.88}$ (empirical correlation)
- Example: $Re_\tau = 180 \rightarrow Re \approx 2870$

---

## Initialization

Controls how the flow field is initialized.

```yaml
initialization:
  # Initial flow field type (used when field_file is not specified)
  type: "vortices"  # Options: "vortices", "parabolic", "uniform", "interpolate"

  # Parameters for vortex initialization
  perturbation_intensity: 0.08  # Amplitude of velocity perturbations
  n_vortices: 4                 # Number of vortices across the span (even)

  # RESTART FROM CHECKPOINT (uncomment to enable)
  field_file: "results/fields.npz"  # Path to saved flow field
  reset_time: false                  # false: continue time, true: reset to t=0
```

### Initialization Types

#### 1. Vortices
```yaml
type: "vortices"
perturbation_intensity: 0.08
n_vortices: 4
```
- Base parabolic profile + counter-rotating streamwise vortices + random noise
- The vortices are the same at every x; the noise makes the flow three-dimensional
- **perturbation_intensity**: amplitude of the vortices and of the noise, relative to
  U_bulk (0.05-0.15). With 0 the flow stays laminar
- **n_vortices**: number of vortices across the span, half of each sign, so an even number

#### 2. Parabolic
```yaml
type: "parabolic"
perturbation_intensity: 0.1
```
- Laminar profile with U_max = 1.5 × U_bulk; half a parabola with a free-slip top
- **perturbation_intensity**: amplitude of the random noise (default 0: none)

#### 3. Uniform
```yaml
type: "uniform"
```
- u = U_bulk, with the same optional noise

#### 4. Interpolate
```yaml
type: "interpolate"
field_file: "results/fields.npz"
```
- A saved field from another grid or box, regridded; time starts at 0
- The most reliable start: transition from the others takes O(100) time units and may fail

### Reproducibility

- **seed** (int, optional): seeds the random perturbation added by the
  `vortices`, `parabolic` and `uniform` initializers. Without it the draw comes from PyTorch's
  global generator and a fresh start is **not** repeatable run to run. Ignored
  when restarting or interpolating, since those take the field from a file.

```yaml
initialization:
  type: "vortices"
  perturbation_intensity: 0.05
  seed: 20260803
```

Note the canopy has its own independent `canopy.seed` for filament placement.

### Restart from Checkpoint

To restart from a saved flow field:

```yaml
field_file: "results/fields.npz"
reset_time: false
```

- **field_file** (string): Path to checkpoint file
  - Can be: `fields.npz`, `fields_final.npz`, or any saved field
  - Loads: u, v, w, p, step, time

- **reset_time** (boolean):
  - `false`: Continue from saved time and step number
  - `true`: Reset time to 0 and step to 0 (keeps flow field)

**Important**: On restart, the results folder is preserved (no cleaning occurs). Timeseries data is automatically appended.

---

## Poisson Solver

Selects the Poisson solver for pressure projection.

```yaml
solver:
  type: "fft"        # Options: "fft" (recommended), "direct"
  poisson: "thomas"  # Options: "thomas" (default), "diagonal"
```

### Parameters

- **type** (string): Solver algorithm
  - **"fft"** (recommended): FFT-based solver
    - Fast: O(N log N) complexity
    - Uses modified wavenumbers for 2nd-order accuracy
    - Requires nx, ny to be even
    - Scales well on GPU

  - **"direct"**: Direct sparse matrix solver
    - Fallback for testing/validation
    - Slower: O(N²) to O(N^1.5) depending on method
    - Works for any grid size
    - Not recommended for production runs

- **poisson** (string): how the FFT solver treats the wall-normal direction
  - **"thomas"** (default): tridiagonal sweep in the precision of the pressure solve
    (float64 unless `precision: float32`)
  - **"diagonal"**: product with the eigenvectors of the wall-normal operator, in the
    precision of the fields. Use it with `precision: mixed` or `float32`

  One solve on an NVIDIA GB10. The error is the largest difference from `thomas`,
  relative to the largest pressure:

  | | 128 × 128 × 128 | 256 × 256 × 128 | error |
  |---|---|---|---|
  | `thomas`, float64 | 9.0 ms | 24.6 ms | reference |
  | `diagonal`, float32 | 1.5 ms | 6.5 ms | 4e-7 to 5e-7 |
  | `diagonal`, float64 | 11.9 ms | 48.1 ms | 1e-12 |

  `diagonal` multiplies by a dense nz × nz matrix, so its cost grows with nz²:
  compare the two before using it with several hundred levels.

### Recommendation

Always use `type: "fft"` unless:
- You need to validate against direct solver
- You're running very small test cases
- You need non-standard boundary conditions

---

## Time Integration

Controls timestepping and integration scheme.

```yaml
time:
  dt: 0.005               # Initial timestep
  n_steps: 2000000000     # Maximum number of steps
  t_max: 1000.0           # Maximum physical time

  # Adaptive timestepping
  CFL_target: 0.25        # Target CFL number
  dt_update_interval: 10  # Update dt every N steps (0 = disable)
  dt_max: 0.011           # Maximum allowed timestep
  dt_min: 0.002           # Minimum allowed timestep

  # Time integration scheme
  scheme: "AB2"  # Options: "AB2", "RK3"
```

### Basic Parameters

- **dt** (float): Initial timestep
  - Will be adjusted if adaptive timestepping is enabled
  - Smaller Re_τ → larger dt possible

- **n_steps** (integer): Maximum number of timesteps
  - Simulation stops when step > n_steps OR time ≥ t_max (whichever comes first)
  - Set large value (e.g., 2000000000) if using t_max as primary stopping criterion

- **t_max** (float): Maximum physical time
  - Simulation stops when time ≥ t_max OR step > n_steps (whichever comes first)
  - For statistics: need ~500-1000 δ/U_bulk time units after settling
  - Set large value if using n_steps as primary stopping criterion

### Adaptive Timestepping

- **CFL_target** (float): Target CFL number
  - $\text{CFL} = \Delta t \times \left(\frac{|u|}{\Delta x} + \frac{|v|}{\Delta y} + \frac{|w|}{\Delta z}\right)$
  - Typical range: 0.2-0.4 with AB2. The stability limit of RK3 is $\sqrt{3}$
  - Smaller CFL → more stable but slower
  - Automatically adjusts $\Delta t$ to maintain target CFL

- **dt_update_interval** (integer): Update frequency
  - Check and update dt every N steps
  - Typical value: 10
  - Set to 0 to disable adaptive timestepping (use fixed dt)

- **dt_max** (float): Maximum timestep
  - Safety limit for adaptive timestepping
  - Prevents dt from growing too large

- **dt_min** (float): Minimum timestep
  - Safety limit for adaptive timestepping
  - If CFL requires dt < dt_min, simulation will warn or stop

### Time Integration Schemes

Both schemes treat wall-normal (z) diffusion implicitly (Crank-Nicolson), so
the fine near-wall spacing does not limit $\Delta t$, and both are second order in time.
The forward Euler scheme (`scheme: "FE"`) of earlier versions is gone: a config that
still asks for it stops with a message that names these two.

#### AB2 (default)
```yaml
scheme: "AB2"      # "IMEX" is accepted as an alias
```
- Adams-Bashforth 2 for advection and xy-diffusion; one pressure solve per step
- Works with every model: LES, obstacles, canopy, control
- $\text{CFL} < 0.5$ typically safe

#### RK3
```yaml
scheme: "RK3"
```
- Low-storage three-stage Runge-Kutta (Spalart, Moser & Rogers 1991), with
  Crank-Nicolson and a pressure solve in every substep
- A step costs about three AB2 steps, is more accurate at the same $\Delta t$, and
  allows a larger one: the advective limit is $\text{CFL} = \sqrt{3}$
- Self-starting: no history crosses a step
- Plain channel and LES only; with obstacles or the canopy the solver stops with an error

### Recommendations

- **For production runs**: Use `scheme: "AB2"` or `"RK3"` with adaptive timestepping
  ```yaml
  scheme: "AB2"
  dt: 0.005
  CFL_target: 0.25
  dt_update_interval: 10
  ```

- **For maximum stability**: Lower CFL_target to 0.2


---

## LES and Obstacles

The `les:` and `obstacles:` sections, and `flow.pressure_gradient`, are described in
[LES_AND_OBSTACLES.md](LES_AND_OBSTACLES.md).

---

## Scalar

A scalar at the cell centres, carried by the flow and diffused with `nu / Sc`. It is passive
unless `buoyancy` is set: the vertical momentum then gets the acceleration
`buoyancy * (c - reference)`, which is `g * beta * (T - T_ref)` for a temperature.

```yaml
scalar:
  enabled: true
  Sc: 1.0                                   # nu / diffusivity (Schmidt or Prandtl number)
  Sc_t: 0.9                                 # nu_t / eddy diffusivity, with LES
  scheme: central                           # advection: central | limited | upwind
  initial: 0.0                              # uniform starting value
  bottom: {type: dirichlet, value: 1.0}     # dirichlet: the value at the wall
  top:    {type: neumann, value: 0.0}       # neumann: dc/dz at the wall (the default, 0)
  buoyancy: 0.0                             # acceleration along z per unit of c (0: passive)
  reference: 0.0                            # the c that feels no buoyancy
  hold_mean: false                          # true, or a number: keep the mean of the fluid (below)
  sources:                                  # on the cells whose centres are in the box
    - {type: rate,  box: [x0, x1, y0, y1, z0, z1], rate: 2.0}                # added to dc/dt
    - {type: relax, box: [x0, x1, y0, y1, z0, z1], value: 0.0, tau: 0.05}    # c -> value over tau
    - {type: wall,  box: [x0, x1, y0, y1], value: 1.0}                       # bottom wall held at value
  surfaces:                                 # what building faces and the ground give the fluid (below)
    - {name: sunlit, faces: [-x, roof], labels: [3, 7], type: flux, flux: 0.02}
    - {faces: ground, box: [x0, x1, y0, y1, 0, 0], type: exchange, coefficient: 0.01, value: 0.5}
```

Advection schemes:

| `scheme` | Order | Stays within the bounds of the data | Scalar evaluations per step |
|---|---|---|---|
| `central` | 2 | no: grid-scale oscillations where gradients are not resolved, e.g. next to a source | 1 |
| `limited` | 2 where smooth, 1 at extrema | yes, for `time.CFL_target` up to 0.5 | 2 |
| `upwind` | 1: adds a diffusivity `|u| d / 2` along each direction | yes, for `time.CFL_target` up to 1 | 1 |

On the GPU the scalar's step is one fused kernel per evaluation. On the 256^3 urban cubes
LES case (RTX 3080) a scalar step takes 1.6 ms (`central`), 1.2 ms (`upwind`) and 3.6 ms
(`limited`) of a 75 ms step in mixed precision, and 5.6, 4.4 and 23.5 ms of a 145 ms step in
float64. The `limited` scheme has since lost its separate updates: its two kernels write
the intermediate field and the result themselves, and the buoyancy is one more kernel. On a
city of 384 x 384 x 160 cells (LES, mixed precision, one RTX 3080, 36 ms a step for the flow)
a `limited` scalar adds 4.6 ms, its buoyancy 0.9 ms, surfaces on every face 0.2 ms and
`hold_mean` 0.8 ms; a scalar takes 0.5 GB there and the next one 0.25 GB, the fields made
from the buildings being shared. On several GPUs the same kernels run: the `limited` scheme
takes the cells two away from the neighbouring slab (768 x 384 x 160 on two RTX 3080: 62 ms a
step with a scalar against 58 without).

On a top hat carried a quarter of a box at a Courant number of 0.4 the central scheme
overshoots by 0.31 on both sides, the limited one stays in [0, 1] and loses 0.001 of the
peak, upwind stays in [0, 1] and loses 0.07. On a sine wave the limited scheme has 1.2
times the error of the central one and upwind 27 times (64 cells per wavelength). With
obstacles the bounds hold up to the velocity that the projection leaves on solid nodes.

When the flow statistics are sampled (`statistics.n_stats`), so are the scalar's, into
`scalar_stats.npz`: the mean `C`, the mean square `CC` and the means of the advective fluxes,
formed at the faces as the transport forms them: `uc` at the x-face on the high side of each
cell, `vc` likewise in y, `wc` at the z-faces, the walls included. Without obstacles they are
profiles (plane means); with obstacles 3-D fields, so that what the mean flow carries between
the buildings can be told from what the turbulence carries. The fluxes are totals: subtract
the product of the means, with `C` at the face as the mean of its two cells, for the
turbulent part. A statistics restart takes the file from the folder of the state file (one
written before the fluxes were 3-D is refused for its shapes).

A `relax` source with `tau: 0` (the default) holds the value. With a value of 0 over a slab
across the flow it removes the scalar before it re-enters through the periodic side. A
`wall` source overrides `bottom` over its rectangle: a ground-level area source.

So far it runs with `time.scheme: AB2`, with or without obstacles and LES, not with the
canopy. With LES the diffusivity gains `nu_t / Sc_t`. Nothing crosses the surface of an
obstacle unless `surfaces` says so (zero gradient there) and the
scalar is zero inside. All the diffusion is explicit, so the scalar adds a limit
to the time step (printed at start-up; an adaptive time step respects it). With buoyancy
an adaptive time step also stays below `0.25 / N`, with `N^2 = |buoyancy|` times the largest
`|dc/dz|` in the fluid: the frequency of the internal waves where the stratification is
stable, the growth rate of convection where it is not. A fixed time step is not checked.
The field is stored as `c` in the field files and a restart takes it from there.

### Surfaces

Each entry of `surfaces` selects cell faces of the buildings (`obstacles`) and of the ground
and says what crosses them, per unit area and time, positive into the fluid:

| `type` | Gives the fluid | Needs |
|---|---|---|
| `value` | `alpha (value - c) / (d / 2)`: the surface is held at `value`, half a cell from the cell centre | `value` |
| `flux` | `flux`, whatever the fluid does | `flux` |
| `exchange` | `coefficient (value - c)`: a transfer velocity towards `value` | `coefficient`, `value` |

`c` is the scalar in the fluid cell on the face and `d` the size of that cell across it.
`value` resolves the conduction to the surface and is only as good as the grid there: the
heated cavity of `examples/heated_cavity` is within 1% of its benchmark with it. Where the
grid does not resolve that layer, a city at a metre per cell, a held value gives a flux that
depends on the grid: give the flux, or a coefficient. For a temperature in units of `dT`
with velocities in units of `U`, `flux` is `H / (rho c_p U dT)` and `coefficient` is
`h_c / (rho c_p U)`.

Which faces, all three conditions together:

- `faces`: one or a list of `+x`, `-x`, `+y`, `-y` (the four sides of a building, named by
  where they look: `-x` is the upstream side), `roof`, `under` (the underside of an
  overhang), `ground` (the bottom wall where no building stands), or `walls` (the four
  sides), `buildings` (walls, roof and under: the default) and `all`.
- `box: [x0, x1, y0, y1, z0, z1]`: the faces whose centres are in it, ends included and
  periodic in x and y. The box of a building whose faces are on grid faces selects that
  building; `z0 = z1 = 0` is a rectangle of ground.
- `labels: [3, 7]`: the buildings of those labels (`obstacles.labels`, see
  [LES_AND_OBSTACLES.md](LES_AND_OBSTACLES.md)): boxes and cubes are numbered from 1 in their
  order, a city from a file brings a file of labels. For `ground` the label is that of the
  column itself, so open ground can be labelled too.
- `lit: true` or `lit: false`: the faces in the sun, or out of it. The sun is in
  `obstacles.sun`: `{elevation: 50, azimuth: 120}`, degrees above the horizon and degrees
  from +x towards +y of where the sun is seen (or `direction: [x, y, z]`). A face is in the
  sun when it looks towards it and no building stands between the cell in front of the face
  and the sun; shadows are found once, on the whole domain, to within a cell, and leave
  through the sides of the domain unless `periodic: true` is given with the sun. Two entries
  that differ only in `lit` have every face between them:

  ```yaml
  obstacles: {enabled: true, type: file, file: city.npy, sun: {elevation: 40, azimuth: 250}}
  scalar:
    surfaces:
      - {name: shade, faces: all, lit: false, type: exchange, coefficient: 0.0043, value: 0.2}
      - {name: sun, faces: all, lit: true, type: exchange, coefficient: 0.0043, value: 1.0}
  ```

Where two entries select the same face the later one has it, so a general entry can be
followed by the exceptions. An entry that selects no face is an error. Without an entry a
building face is insulating and the ground follows `bottom`. The areas found are printed at
start-up. `timeseries.npz` gets one column per entry, `flux_<name>` (the name defaults to
`surface<n>`): the mean flux into the fluid per unit area, at the steps that are printed;
and `c_mean`, the mean of the fluid.

For a picture of which entry has which face, or of what each face gives, build the same
table outside the solver: `Surfaces(entries, alpha, nx, ny, nz, dx, dy, dz_f, 'cpu',
torch.float64, solid_ghosted=...)` has `faces` (kind, cell and entry of every face, -1
where no entry has it) and `flux_density(c)` (per face and unit area, from a saved `c`).

An `exchange` adds a limit to the time step, `coefficient / d`, which an adaptive time step
respects.

### A steady state in a periodic box

Sources and surfaces that give more than they take raise the scalar for ever. Three ways out:

- `hold_mean: true` (or the mean to keep): after each step the whole fluid is shifted so that
  its volume mean is that of the starting field. The net input goes out evenly, as a uniform
  sink would take it; `c_hold` in `timeseries.npz` is that rate. It is an exact constraint,
  like the one on the bulk velocity, and the pressure takes the buoyancy of the shift. For
  arrays that are homogeneous in x and y.
- a wall that takes it: `top: {type: dirichlet, value: 0.0}`.
- a `relax` source across the flow, which returns the scalar to the ambient value before the
  periodic side, for a domain with an upstream and a downstream end.

### Several scalars

`scalars` is a list of such sections, each with a `name` of its own (letters, digits, `_`)
and everything above: its diffusivity, scheme, walls, sources, surfaces, buoyancy.

```yaml
scalars:
  - {name: temperature, Sc: 0.71, scheme: limited, buoyancy: 3.6, hold_mean: true, surfaces: [...]}
  - {name: tracer, Sc: 0.7, scheme: limited, sources: [...]}
```

Their buoyancies add up, the eddy viscosity is evaluated once for all, and the time step
respects each. The first is `c` in the field files and keeps `scalar_stats.npz`; the others
are `c_<name>` and `scalar_stats_<name>.npz`, so a file with one scalar restarts the first
and the others start from `initial`. The columns of `timeseries.npz` carry the name:
`<name>_mean`, `<name>_hold`, `flux_<name>_<entry>`. Each scalar costs its field, two
right-hand sides and one kernel call per evaluation: see the timings above.
`examples/urban_cubes/config_heated.yaml` has a temperature and a tracer.

### Vegetation (prototype)

Trees are not solid: the air goes through a crown and is slowed by its leaves, which also
take up or exchange what the air carries. `vegetation` gives the leaf area density `a`
(one-sided leaf area per volume of air, 1 / length) and the drag coefficient of the leaves:

```yaml
vegetation:
  enabled: true
  drag: 0.2                 # du/dt = - drag a |u| u
  shade: true               # with obstacles.sun: a cell with leaves stops the sun (default)
  file: trees.npz           # `lad` (nx, ny, nz); or `height` (nx, ny), with `base` and `lad`
  boxes:                    # and / or crowns as boxes: x0, x1, y0, y1, z0, z1, a
    - [1.0, 1.2, 0.4, 0.6, 0.05, 0.12, 50.0]
scalars:
  - {name: tracer, vegetation: {deposition: 0.003}}             # dc/dt = - deposition a c
  - {name: temperature, vegetation: {exchange: 0.01, value: 0.0}}   # dc/dt = exchange a (value - c)
```

A file with `height` holds the top of the crown per column of the whole domain (0: no
tree), `base` where the crown starts and `lad` its leaf area density (numbers or arrays).
`deposition` and `exchange` are velocities per unit leaf area. Both the drag and the
exchange are applied cell by cell after the step they belong to, implicitly
(`u / (1 + dt drag a |u|)`, and the exact decay of `c` towards its target), so they never
limit the time step; they are first order in time. Leaves inside a building are dropped.
With `obstacles.sun` the crowns cast shadows on the ground and the walls behind them
(`lit` of `surfaces`). Grass is not this: it is ground with its own entry of `surfaces`,
selected by `labels` (see Surfaces).

`timeseries.npz` gets `veg_drag`, the streamwise momentum the leaves take per unit time
and plan area of the domain (a stress, like `form_drag` and `fric_drag`), and
`<scalar>_leaves`, the total of what they take from each scalar per unit time. AB2 only; with or without obstacles, LES and several GPUs. No
statistics of its own yet, no heat balance of the leaf (its temperature is given), no
turbulence produced or broken up by the leaves in the subgrid model.

---

## Compute Device

Selects CPU or GPU, and the working precision.

```yaml
compute:
  device: "auto"        # Options: "cuda", "cpu", "auto"
  precision: "float64"  # Options: "float64", "mixed", "float32"
```

### Parameters

- **device** (string): Compute device
  - **"auto"** (recommended): Automatically use GPU if available, otherwise CPU
  - **"cuda"**: Force GPU (will error if CUDA not available)
  - **"cpu"**: Force CPU (useful for debugging)

- **precision** (string, default `"float64"`): working precision for the
  velocity and pressure fields and the operators acting on them.

  | value | fields | Poisson solve | typical use |
  |---|---|---|---|
  | `float64` | float64 | float64 | **default**; the reference path, bit-exact |
  | `mixed` | float32 | float64, or float32 with `solver.poisson: diagonal` | production on memory- or time-limited hardware |
  | `float32` | float32 | float32 | maximum speed, validate before trusting |

  Statistics accumulators, grid metrics (`z_c`, `z_f`, `dz_c`, `dz_f`), the
  bulk-velocity integral and the forcing controller stay **float64 in every
  mode** — they are cheap and are where error would accumulate.

  `mixed` keeps the pressure solve in float64 because the Poisson wall-normal
  operator is ill-conditioned at the lowest horizontal wavenumbers, where
  float32 costs ~1e-5 relative error in the largest-scale pressure. Measured on
  the Re_τ=180 case, the divergence floor is ~7e-6 under `mixed` against ~2.4e-5
  under `float32` (and ~4e-14 in float64).

  **Expect ~2× faster, not 64×.** These kernels are memory-bandwidth bound, so
  halving the bytes is what you collect; the fp64:fp32 arithmetic ratio barely
  enters. Memory does halve, so ~1.26× the linear resolution fits on the same
  card — often the more useful half. Regenerate the numbers with
  `python tests/diagnostics/bench_precision.py`.

  **float16/bfloat16 are rejected**, with an explanation: `1/dz_min²` reaches
  ~6e6 on a Re_τ=550 grid, against an fp16 maximum of 65504.

  A note on trusting reduced precision: at Re_τ=180 the flow's own Lyapunov
  time means *any* two runs diverge pointwise within a few eddy turnovers, so
  pointwise agreement is not the test. Compare statistics (u_τ, U⁺, the stress
  profiles, the total-stress balance) over a converged window instead.

### Several GPUs

One process per GPU, each with a slab of the domain; the slabs are cut along x or y,
never z. The purpose is memory: a grid that does not fit on one GPU. The steps are
not much faster, because the pressure solve moves the whole right-hand side between
the GPUs twice.

```bash
torchannel-run case.yaml --gpus 0,1          # one machine: starts a process per GPU
srun -n 4 torchannel-run case.yaml           # Slurm (or mpirun): one task per GPU
python -m torchannel.merge results_case      # afterwards: the slabs' files as one
```

```yaml
compute:
  slabs: auto           # the axis that is cut: "x", "y" or "auto" (the one with more points)
```

Each process writes into `<results_folder>/slab<rank>of<size>/`; `torchannel.merge`
writes the field files of the whole domain into `<results_folder>`, the same as a run
on one process, to plot or to start another run from (on any number of processes).
A run on several processes gives the fields of the run on one to rounding.

What works on several processes: AB2 and RK3, both pressure methods, obstacles, LES
and the scalar. What does not yet: statistics (`n_stats` must be 0), the canopy, a
wall velocity. The start field and the obstacle mask are built for the whole
domain in host memory by every process.

### GPU Requirements

- NVIDIA GPU with CUDA support
- PyTorch installed with CUDA
- Sufficient GPU memory:

### Performance

- GPU is essential for production grids (the CPU path is for debugging only)
- Speedup increases with grid size
- Small grids (<64³) may not benefit so much from GPU

---

## Output Control

Controls diagnostic output and file saving.

```yaml
output:
  results_folder: results  # Output directory
  n_out: 200              # Print diagnostics every n_out steps
  n_save: 4000            # Save flow fields every n_save steps
```

### Parameters

- **results_folder** (string): Output directory path
  - Created automatically if doesn't exist
  - Can be absolute or relative path
  - On fresh start: folder is cleaned
  - On restart: folder is preserved

- **n_out** (integer): Diagnostic print interval
  - Print timestep, time, CFL, u_bulk, u_τ, forcing every n_out steps
  - Typical values: 100-500
  - Also triggers timeseries data collection

- **n_save** (integer): Field save interval
  - Save `fields.npz` checkpoint every n_save steps
  - Also saves `timeseries.npz` and `turbulence_stats_state.npz`
  - Typical values: 1000-10000
  - Smaller → more frequent checkpoints but larger storage

- **n_snapshot** (integer, default 0): keep a `fields_t<time>.npz` every that many steps,
  besides the rolling checkpoint. A whole field file each time: for a few pictures.

- **t_movie** (float, default 0) and **movie_zmax**: every `t_movie` of TIME, at the start
  too, write `movie_t<time>.npz` with the scalars alone (`c`, `c_<name>`, with their ghosts
  as in the field files), the levels up to `movie_zmax` and one more, `z_c`, `z_f` and the
  time. For films: on a city of 47 million cells a frame is 0.25 GB instead of 1.2 GB, and
  costs a tenth of a second. A file appears under its name only when it is complete, so
  a program can draw and delete them while the run goes. Not something to restart from;
  on several processes each writes its slab, and `python -m torchannel.merge <folder>
  movie_t<time>.npz` joins one.

### Output Files

Created in `results_folder/`:

- **fields_init.npz**: Initial flow field
- **fields.npz**: Latest checkpoint (overwritten every n_save steps)
- **fields_prev.npz**: The checkpoint before that (only one is kept; same for the statistics states)
- **fields_final.npz**: Final flow field (at end of simulation)
- **timeseries.npz**: Time history (appended every n_save steps)
- **turbulence_stats_state.npz**: Statistics checkpoint (if enabled)
- **turbulence_stats.npz**: Final averaged statistics (if enabled, at end)
- **grid_plot.png**: Visualization of stretched grid
- **grid_info.csv**: Grid coordinates and spacings

---

## Turbulence Statistics

Controls collection of turbulence statistics.

```yaml
statistics:
  enabled: true  # Enable/disable statistics collection

  # Collection parameters
  n_stats: 200     # Collect statistics every n_stats steps
  t_stats: 50.0    # Start collecting after this time

  # Output files
  output_file: "turbulence_stats.npz"         # Final averaged statistics
  state_file: "turbulence_stats_state.npz"    # Checkpoint file

  # Spectral parameters
  z_plus_target: 15.0  # Wall distance in wall units for 2D spectra

  # RESTART (optional)
  restart_state_file: "results/turbulence_stats_state.npz"
```

### Basic Parameters

> **There is no `enabled` key.** Some older configs carry one; the code ignores
> it completely. Statistics are enabled by **`n_stats > 0`** and disabled by
> `n_stats: 0`. A config that sets `enabled: true` but omits `n_stats` collects
> nothing, silently.

- **n_stats** (integer): Collection interval — **this is the on/off switch**
  - `0` disables statistics entirely
  - Collect statistics every n_stats steps
  - Should be divisible by n_out for efficiency

- **t_stats** (float): Start time
  - Begin collecting statistics after time > t_stats
  - Typical: t_stats ≈ 50-100 if the flow is initialized with `vortices`

### Output Files

- **output_file** (string): Final statistics filename
  - Saved at end of simulation in results_folder
  - Contains time-averaged quantities divided by n_samples
  - Default: `"turbulence_stats.npz"`

- **state_file** (string): Checkpoint filename
  - Saved every n_save steps in results_folder
  - Contains running sums (NOT yet averaged)
  - Allows restart without losing accumulated statistics
  - Default: `"turbulence_stats_state.npz"`

### Spectral Parameters

Two modes. Prefer `spectra_z`.

- **spectra_z** (list of floats, recommended): PHYSICAL heights at which to
  accumulate 2D premultiplied energy spectra. Each height gets its own
  spectrum; no wall-mirroring, no assumption about the number of walls.

  ```yaml
  statistics:
    spectra_z: [0.0833, 0.25, 0.5]   # z+ = 15 at Re_tau=180 with delta=1
  ```

- **z_plus_target** (float, legacy): height in wall units for the 2D spectra.

  > **Do not use this on an open channel or a canopy run.** This path assumes a
  > closed channel with two no-slip walls: it hard-codes δ = L_z/2 and averages a
  > "bottom wall" plane with a "top wall" plane. With δ = L_z (free-slip top) it
  > therefore selects a plane at **half** the requested z⁺ and pairs it with one
  > at the free surface. On the Re_τ=180 open-channel case, `z_plus_target: 15.0`
  > actually lands on z⁺ = 7.4.

  It remains correct for a closed channel with `top_wall.type: dirichlet` and a
  symmetric grid.


## Example Configurations

### Re_τ = 180 (Wall-Resolved)

```yaml
grid:
  nx: 192
  ny: 192
  nz: 128

domain:
  Lx: 12.567  # 4π
  Ly: 4.189   # 1.5π
  Lz: 2.0
  gamma: 2.6

flow:
  Re: 2870.0
  Re_tau: 180.0
  U_bulk: 1.0

time:
  dt: 0.005
  CFL_target: 0.25
  dt_update_interval: 10
  scheme: "AB2"

statistics:
  enabled: true
  n_stats: 200
  t_stats: 50.0
```

---

## Best Practices

### Grid Resolution

1. **Check grid spacing in wall units:**
   ```bash
   python scripts/generate_grid.py --Re [your_Re]
   ```
   Verify: $\Delta x^+ < 11$, $\Delta y^+ < 6$, $\Delta z^+_{\text{min}} < 0.5$

2. **Use stretched grid** (gamma > 1) to efficiently resolve near-wall region


### Time Integration

1. **Enable adaptive timestepping** to maintain target CFL

2. **Set conservative CFL** (0.2-0.3) for safety

4. **Allow settling time** before collecting statistics (t_stats ≈ 50-100)

### Statistics Collection

1. **Start collecting after turbulence is established:**
   - Monitor u_τ: should oscillate around target value
   - Check that mean flow profile matches log-law

2. **Collect enough samples:**
   - Need ~500-1000 samples for good statistics
   - Run for 500-1000 eddy turnover times after t_stats

3. **Use restart capability** for long runs:
   - Save checkpoint every ~50-100 time units
   - Allows resuming after interruptions

### Output and Storage

1. **Balance checkpoint frequency:**
   - More frequent → safer but more storage
   - Typical: n_save = 1000-5000 steps

2. **Monitor disk space:**
   - Each checkpoint: ~(nx × ny × nz × 32 bytes) × 4 fields
   - Example: 192³ grid ≈ 230 MB per checkpoint

3. **Archive old checkpoints** if running multiple restarts

### Performance

1. **Use GPU**; see the measured throughput in docs/IMPLEMENTATION.md

2. **Increase grid size** to improve GPU utilization

3. **Profile your runs:**
   - Note time per step for different configurations
   - GPU speedup increases with grid size

4. **Optimize n_out vs n_save:**
   - Frequent diagnostics (n_out) have minimal cost
   - File I/O (n_save) can be bottleneck → increase if needed

---

## Troubleshooting

### Simulation Diverges

**Symptoms**: CFL explodes, NaN values, negative dt warning

**Solutions**:
1. Reduce dt or CFL_target
2. Use `scheme: "RK3"`, which is stable to a larger CFL than AB2
3. Check initial conditions (reduce perturbation_intensity)
4. Increase grid resolution near walls (larger gamma)

### u_τ Not Reaching Target

**Symptoms**: $u_\tau$ converges to different value than $Re_\tau \times \nu / \delta$

**Solutions**:
1. Check Re calculation: should be consistent with Re_tau
2. Increase domain size (longer wavelengths need larger Lx)
3. Verify grid resolution is adequate
4. Allow more time for flow to settle

### Statistics Look Wrong

**Symptoms**: Noisy profiles, negative variances, incorrect scaling

**Solutions**:
1. Collect more samples (increase run time)
2. Start collecting later (increase t_stats)
3. Verify flow is fully turbulent before collecting
4. Check that domain is large enough

### Slow Performance

**Symptoms**: Simulation is slower than expected

**Solutions**:
1. Ensure GPU is being used (`device: "cuda"`)
2. Check CUDA installation and PyTorch compatibility
3. Increase grid size if GPU utilization is low
4. Reduce checkpoint frequency (increase n_save)

---

For more details on the numerical methods and implementation, see:
- [Numerical Methods Documentation](NUMERICAL_METHODS.md)
- [Implementation Details](IMPLEMENTATION.md)
