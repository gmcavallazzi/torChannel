# torChannel

**GPU-accelerated DNS and LES of turbulent channel flow, written in PyTorch.**

torChannel solves the incompressible Navier–Stokes equations on a staggered grid
with second-order central finite differences in conservative form, AB2 or RK3 time
stepping with implicit wall-normal diffusion, and an FFT-based pressure projection. It
runs on one GPU, or on several for grids too large for one, and is written entirely in Python: every field is a `torch.Tensor`,
and the operators are PyTorch code with Triton kernels for the most expensive ones on the
GPU. The solver can be read, modified, and driven from a Python loop rather than only run
as a batch job.

Beyond the plane channel it has wall-resolved LES, grid-aligned obstacles such as
urban cubes, and an RKPM immersed-boundary method for rigid filamentous canopies
following Monti et al. (2022).

**Because the solver is a PyTorch program, it can be driven as a control
environment** — stepped from a Python loop, with sensors read and actuation
written in-process, no co-simulation layer:

```python
from torchannel.control import ChannelFlowEnv, OppositionControl

env = ChannelFlowEnv("examples/re180_open/config.yaml", action_interval=0.05)
obs = env.reset()                       # obs = wall shear stress field
policy = OppositionControl(env, detection_z_plus=15.0)

for _ in range(400):
    obs, reward, done, info = env.step(policy(obs))   # action = wall blowing/suction
    print(info["drag_reduction"])
```

See [`examples/opposition_control/`](examples/opposition_control/), the opposition control
of Choi, Moin & Kim (1994). It needs a turbulent start field (see [Run](#run)).
`env.to_gym()` adapts it to `gymnasium` for RL libraries.

---

## Install

```bash
git clone https://github.com/gmcavallazzi/torChannel.git
cd torChannel
pip install -e ".[plot]"        # add ,test for pytest
```

Requires Python ≥ 3.9; the optional speed layers need PyTorch 2. The core solver needs only `torch`,
`numpy` and `pyyaml`; `[plot]` adds `matplotlib`, `scipy` and `scikit-image` for
post-processing.

## Run

```bash
torchannel-run examples/quickstart/config.yaml | tee run.log
```

or equivalently `python main.py examples/quickstart/config.yaml`. It is a small closed
channel that needs no input file and also runs on a CPU, to check the installation. It is
too coarse and too short to give turbulence statistics.

The other examples are real cases, and they start from a developed turbulent field.
Download the one you need into `seeds/`, where the configurations look for it:

```bash
python scripts/fetch_seeds.py re180
torchannel-run examples/re180_open/config.yaml
```

| seed | flow | grid | size | used by |
|---|---|---|---:|---|
| `re180` | closed channel, Re_τ = 180 | 256 × 256 × 256 | 0.5 GB | [`re180_closed`](examples/re180_closed/), [`re180_open`](examples/re180_open/), [`les_re395`](examples/les_re395/) |
| `re395` | closed channel, Re_τ = 395 | 384 × 256 × 200 | 0.6 GB | |
| `re912` | closed channel, Re_τ = 912 | 768 × 640 × 320 | 5.1 GB | |
| `canopy` | rigid canopy, Monti et al. (2022) | 576 × 432 × 300 | 2.4 GB | [`canopy_monti/config_paper.yaml`](examples/canopy_monti/config_paper.yaml) |
| `cubes` | staggered cubes, Coceal et al. (2006) | 256 × 256 × 256 | 0.3 GB | [`urban_cubes`](examples/urban_cubes/) |

They are on Zenodo, [10.5281/zenodo.22099568](https://doi.org/10.5281/zenodo.22099568),
under CC-BY-4.0. `initialization.type: interpolate` starts from any of them, or from any
field saved by torChannel, on a different grid or box too.
[slChannel](https://github.com/gmcavallazzi/SLchannel) reads the same files, and
[cuchannel](https://github.com/gmcavallazzi/cuchannel) the closed channels.

Post-process:

```bash
# Statistics, overlaid on published DNS
python plot_statistics.py results_quickstart/turbulence_stats.npz \
    --config examples/quickstart/config.yaml --reference mkm180

# From a mid-run checkpoint instead of the final file
python plot_statistics.py results_quickstart/turbulence_stats_state.npz \
    --checkpoint --config examples/quickstart/config.yaml

# Fields, timeseries, snapshots. --config gives nu and delta, hence Re_tau
python post_process.py results_quickstart/fields.npz --config examples/quickstart/config.yaml
python scripts/plot_timeseries.py run.log          # the solver's saved stdout
python scripts/plot_snapshot.py results_quickstart/fields.npz --h 0 --z-cuts 0.08 0.9
```

Has the run settled, and when? `python scripts/check_stationarity.py <results folder>`
finds the end of the transient and the number of independent samples after it.

Figures use `text.usetex`; on a cluster you may need `module load texlive` first.

---

## What it does and does not do

Being explicit, so you can tell in one minute whether it fits your problem.

**Supported**

| | |
|---|---|
| Equations | Incompressible Navier–Stokes, constant density, constant viscosity |
| Space discretisation | Second-order central finite differences on a staggered grid, conservative form |
| Geometry | Plane channel, optionally with grid-aligned solid obstacles (cubes, boxes, height maps). Periodic in x and y; walls in z |
| Turbulence | DNS by default; wall-resolved LES with WALE, Vreman, Smagorinsky (undamped, a baseline) or a user-supplied (e.g. neural) eddy viscosity — see [`docs/LES_AND_OBSTACLES.md`](docs/LES_AND_OBSTACLES.md) |
| Boundary conditions | Bottom wall always no-slip. Top wall `dirichlet` (closed channel) or `neumann` (free-slip/symmetry — open channel) |
| Time integration | `AB2` (default) or low-storage `RK3` for advection + xy-diffusion, both with Crank–Nicolson z-diffusion and second order in time. Obstacles, canopy, scalars, vegetation and control need `AB2` |
| Pressure | FFT in x,y + Thomas in z, with modified wavenumbers; a dense direct solver for small cases. The pressure is accumulated (incremental projection) |
| Grids | Uniform in x,y. In z: `uniform`, `symmetric`, `bottom`, `hybrid`, or `double` (tanh clustering at a bed and at canopy tips) |
| Forcing | Constant flow rate (imposed exactly each step), or constant pressure gradient via `flow.pressure_gradient` |
| Initialisation | `parabolic`, `uniform` or `vortices`, each with seeded random noise; restart from a checkpoint, or `interpolate` from a field on a *different* grid |
| Immersed boundary | Rigid filamentous canopies (RKPM direct forcing) — see [`docs/CANOPY.md`](docs/CANOPY.md) |
| Control | Steppable environment with wall blowing/suction; optional `gymnasium` adapter — see [`torchannel/control.py`](torchannel/control.py) |
| Precision | `compute.precision: float64` (default, the reference path), `mixed`, or `float32` |
| Statistics | Mean profile, Reynolds stresses ⟨u'u'⟩ ⟨v'v'⟩ ⟨w'w'⟩ ⟨u'w'⟩, third moments of u and w, canopy drag profile, 2D spectra at chosen heights; with obstacles, 3-D time means split into Reynolds and dispersive stresses. Accumulated as running sums, so restarts lose nothing |

**Not supported.** Backpropagation *through* the solver (in-place ops, CUDA-graph
capture and preallocated buffers all fight autograd — the control environment is
for gradient-free methods). Scalar transport is young: one or several scalars with or
without buoyancy, in the plain channel or around obstacles, DNS or LES, with a value, a
flux or an exchange coefficient on each surface of each building
([`docs/CONFIG_GUIDE.md`](docs/CONFIG_GUIDE.md#scalar)); no radiation or heat storage in
the walls, and no wall model for the heat either. No
wall model — LES is wall-resolved, so the near-wall resolution burden is yours. No inflow/outflow or
streamwise development.
No flexible or moving immersed bodies. Several GPUs are for memory, not for speed: one
process per GPU with a slab of the domain each (`torchannel-run case.yaml --gpus 0,1`, see
the [configuration guide](docs/CONFIG_GUIDE.md#several-gpus)), so far without statistics.

---

## Validation

Closed channel at the bulk Reynolds number of Moser, Kim & Mansour (1999), 4π × 2π × 2,
256 points in z, `RK3`:

| | 192 × 192 | 384 × 384 | MKM |
|---|---:|---:|---:|
| Δx⁺, Δy⁺ | 11.8, 5.9 | 5.8, 2.9 | |
| Re_τ | 180.0 | 177.0 | 178.1 |
| U_c⁺ | 18.10 | 18.48 | 18.30 |
| u′⁺ peak | 2.563 | 2.642 | 2.660 |
| v′⁺ peak | 1.070 | 1.082 | 1.087 |
| w′⁺ peak | 0.833 | 0.829 | 0.836 |
| −⟨u′w′⟩⁺ peak | 0.724 | 0.720 | 0.723 |

Averaged over 200 h/U_b (384 × 384) and 75 h/U_b (192 × 192), h being the half height, and
over both walls. `AB2` gives the same profiles at 192 × 192 (u′⁺ peak 2.570): the low u′ there comes from the
x-y resolution, not the time scheme. The configurations are in
[`examples/re180_closed/`](examples/re180_closed/).

`plot_statistics.py --reference` overlays published DNS directly:

| dataset | flag | Re_τ |
|---|---|---|
| Moser, Kim & Mansour (1999) | `--reference mkm180` | 178.1 |
| Moser, Kim & Mansour (1999) | `--reference mkm395` | 392 |
| Moser, Kim & Mansour (1999) | `--reference mkm590` | 587.2 |
| Lee & Moser (2015) | `--reference lm550` | 543.5 |
| Vreman & Kuerten (2014), spectral | `--reference vreman180_s2` | 180 |
| Vreman & Kuerten (2014), finite differences | `--reference vreman180_fd2` | 180 |

These ship as small CSVs under `torchannel/data/reference/`, regenerable with
`python scripts/fetch_reference_data.py`. That script exists rather than a raw
download because the published data use **y** as the wall-normal direction while
torChannel uses **z**, so the Reynolds stresses must be remapped
(`R_vv → ww`, `R_ww → vv`, `R_uv → uw`), not merely renamed.

One caveat belongs on any figure you produce: the reference data are **closed**-channel
profiles. Overlaid on an open channel they agree near the wall; the difference toward the
centreline is physical, not an error — a free-slip top suppresses motions that cross a
closed channel's centreline.

**Not validated yet.** Treat these parts as tested but not validated: opposition control
against Choi, Moin & Kim (1994), whose drag reduction is about 20–25 %; the canopy against Monti et al. (2022), with
[`examples/canopy_monti/config_paper.yaml`](examples/canopy_monti/config_paper.yaml)
and `scripts/compare_monti.py`, and the urban cubes at 64 cells per cube edge against
Coceal et al., with [`examples/urban_cubes/`](examples/urban_cubes/).

### Tests

```bash
PYTORCH_JIT=0 pytest -m "not gpu"     # what CI runs on every push, about a minute
PYTORCH_JIT=0 pytest                  # adds the GPU tests
```

They cover the grids, the tridiagonal solvers, the order of the time schemes, momentum conservation, divergence-free
projection, LES, obstacles, restarts, the canopy in every precision, and the reference
data. `tests/diagnostics/` holds standalone scripts that pytest does not collect.

---

## Performance notes

Milliseconds per `RK3` step on one NVIDIA GeForce RTX 3080 (10 GB), next to
[CaNS](https://github.com/CaNS-World/CaNS), a Fortran and OpenACC solver with the same
discretisation. Closed channel, same grid, time step and scheme, without output or
statistics:

| Re_τ | grid | points | torChannel `float64` | CaNS `float64` | torChannel `float32` | CaNS `float32` | torChannel `mixed` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 180 | 192 × 192 × 256 | 9.4 M | **46.7** | 70.2 | **19.5** | 21.1 | 28.7 |
| 395 | 384 × 256 × 200 | 19.7 M | **101.5** | 138.6 | **44.5** | 47.6 | 67.8 |
| 180 | 384 × 384 × 256 | 37.7 M | **192.1** | 276.3 | **84.7** | 92.9 | 125.4 |
| 180 | 512 × 512 × 256 | 67.1 M | – | – | **153.1** | 170.6 | 214.4 |

torChannel is 1.36 to 1.50 times faster in `float64` and 1.07 to 1.11 times in `float32`.
At Re_τ = 180, after 100 steps from the same field, the velocities of the two codes differ
by less than 7 × 10⁻⁶ rms. The largest grid does not fit in 10 GB in `float64`; CaNS has no `mixed`
precision. This is one GPU model, on which `float64` arithmetic is slow: the ratios may
differ on others. Conditions, raw data and scripts are in
[`benchmarks/cans_rtx3080/`](benchmarks/cans_rtx3080/).

Both time schemes of torChannel on the first grid, in milliseconds per step:

| scheme | `float64` | `mixed` | `float32` |
|---|---:|---:|---:|
| `AB2` | 15.8 | 9.9 | 6.8 |
| `RK3` | 46.7 | 28.7 | 19.5 |

To measure your GPU:

```bash
python scripts/speedtest.py                        # shows what fits in its memory, and asks
python scripts/speedtest.py re180 --scheme AB2 RK3 --precision float64 mixed float32   # the table above
```

It downloads the start fields, times steps of four real cases (9 to 157 million points)
and adds the results to `speedtest.jsonl`. `--stages` adds the time of each part of a step.

An `RK3` step has three substeps, each with its own pressure solve, and allows a larger
time step than `AB2`. [`scripts/bench/`](scripts/bench/) measures the cost against grid
size and precision for channel DNS, channel LES and urban LES.

`compute.precision` selects the working precision. `float64` is the default and
the reference path; `mixed` keeps the pressure solve in float64 (its z-operator
is ill-conditioned at the largest scales; `solver.poisson: diagonal` is safe in float32) while running the fields and momentum
kernels in float32; `float32` runs everything reduced. Statistics accumulators,
grid metrics and the bulk-velocity controller stay float64 in every mode.

### GPU notes (GB10 / sm_121)

The GB10 cannot compile TorchScript's fused kernels, so runs there need
`PYTORCH_JIT=0` (the `@torch.jit.script` decorators become passthroughs, as they also
do from PyTorch 2.16, which removed TorchScript compilation). Two
opt-in speed layers replace it:

```bash
CC=gcc PYTORCH_JIT=0 TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1 \
    torchannel-run examples/re180_open/config.yaml
```

- `TORCHANNEL_COMPILE=1` — torch.compile (Inductor/Triton) on the hot kernels
- `TORCHANNEL_POISSON_CUDAGRAPH=1` — CUDA-graph capture of the FFT-Poisson solve
- `CC=gcc` — the Triton kernels need a C compiler, and `nvc` does not work. If their build
  fails, the solver warns and uses slower PyTorch code

A CUDA-capability warning at startup on this card is expected and harmless.

---

## Configuration

YAML. See [`docs/CONFIG_GUIDE.md`](docs/CONFIG_GUIDE.md) for the full reference and
`examples/` for working files. Three things that reliably catch people out:

- **Statistics are enabled by `statistics.n_stats > 0`.** An `enabled:` key there is
  ignored.
- **On an open channel, use `statistics.spectra_z`** (a list of physical heights),
  not `z_plus_target`. The latter assumes two walls and
  δ = L_z/2, and pairs a near-wall plane with one at the opposite wall.
- **`initialization.type: interpolate` is not a restart.** It regrids a field from
  a different grid or domain, resets time to zero, and rescales to `U_bulk`. A
  restart is `field_file` with `reset_time: false`.

### Restarting

```bash
torchannel-run case.yaml --no-stats --t-max 50      # spin up, then look at it
torchannel-run case.yaml --continue --t-max 150     # sample
torchannel-run case.yaml --continue --t-max 300     # add samples to the same averages
```

`--continue` picks up the last checkpoint of the results folder, and
`--continue --reset-stats` starts the averages again. The same in the config file:

```yaml
initialization:
  field_file: "results_re180_open/fields.npz"
  reset_time: false
statistics:
  restart_state_file: "results_re180_open/turbulence_stats_state.npz"
```

The results folder is preserved, `timeseries.npz` is appended, and statistics
continue from the accumulated running sums. A run that blows up exits with status 1, so
a job script can stop there.

---

## Repository layout

```
torchannel/          the package
  solver.py            ChannelFlow: time loop, restart, adaptive dt, forcing
  timeseries.py        scalar history of a run
  operators.py         advection, diffusion, implicit z-diffusion, fused kernels
  stencils.py          fused Triton kernels: momentum, divergence, projection
  tridiag.py           batched tridiagonal solvers (Triton on CUDA)
  projection_fft.py    FFT + Thomas Poisson solver
  turbstats.py         running-sum turbulence statistics
  canopy.py            RKPM rigid-canopy IBM
  les.py               subgrid models (WALE, Vreman, Smagorinsky, custom)
  obstacles.py         grid-aligned solids, obstacle_stats.py their 3-D statistics
  scalar.py            scalars carried by the flow, with or without buoyancy
  surfaces.py          what a scalar exchanges with building faces and the ground
  control.py           steppable control environment
  utils.py             grids, divergence, field I/O
  data/reference/      digitised reference DNS profiles
examples/            runnable cases
tests/               pytest suite; diagnostics/ holds standalone scripts
scripts/             converters, grid tools, plotting, benchmarks
docs/                configuration, numerical methods, canopy, LES and obstacles
```

Import from the package: `from torchannel.solver import ChannelFlow`.

---

## Citing

See [`CITATION.cff`](CITATION.cff). If you use the canopy IBM, please also cite
Monti, Nicholas, Omidyeganeh, Pinelli & Rosti (2022), *On the solidity parameter
in canopy flows*, JFM.

## License

MIT — see [`LICENSE`](LICENSE).
