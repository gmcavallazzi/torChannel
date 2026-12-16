# GPU profile on the GB10 — 15 Dec 2026

Where a TorChannel time step spends its time on the local NVIDIA GB10, and every copy between GPU and CPU it makes. The profile ran as SLURM job 737 with the GPU to itself, immediately after the urban-cubes statistics run (job 735) finished.

| | |
|---|---|
| Hardware | NVIDIA GB10 (sm_121), driver 580.126.09, single GPU |
| Code | branch `feature/les-urban` at `be34b0f` (with the untracked `scripts/profile_gpu.py`) |
| Settings | `PYTORCH_JIT=0 TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1` |
| Script | `scripts/profile_gpu.py`, launched by `slurm/report_and_profile_gb10.sh` |
| Raw output | `figures_local/report/profile_cubes.txt`, `profile_channel.txt`, `slurm-report-737.out` |
| Figure | `figures_local/report/profile.png` (made by `figures_local/tools/profile_fig.py`) |

Two cases were profiled:

- **Cubes**: `examples/urban_cubes/config.yaml`. 128³ grid (h/32), WALE LES, grid-aligned obstacles, `precision: mixed`. The script started it by interpolating the final field of `results_urban_les32`.
- **Channel**: `examples/les_re395/config.yaml`. 64×64×80 grid, WALE LES, closed channel. The config sets no precision, so this case runs in **float64**.

torch.profiler is not used because its GPU side (CUPTI) does not work on the GB10. Stage times come from `torch.cuda.synchronize()` brackets. Transfers come from a `TorchDispatchMode` that records every device-crossing `copy_`/`.item()`. Kernels compiled with `torch.compile` fall back to eager while transfers are recorded, so that the recorder sees every operation.

## Summary

1. **Cubes, 128³: 17.3 ms per step, about 8.2 ns per grid point.** At the production size the GPU is the limit: the CPU needs half as long to launch a step as the GPU needs to run it.
2. **Implicit z-diffusion is the largest stage in both cases:** 37% of a step for the cubes, 43% for the channel. The LES model comes next at 17–20%. These two stages are where to optimise first.
3. **Every step made the CPU wait for the GPU, 1 to 8 times.** Writing a Python number into a CUDA tensor (`a[0] = 0.0`, `torch.as_tensor(dt, device=cuda)`) is a blocking copy that drains the GPU queue. The writes were: `dt` (all runs), six tridiagonal end-coefficients in the implicit z-diffusion (runs without obstacles), and the canopy forcing gain. **These are now fixed** (see *Fixes applied*), with bit-identical results. The CPU's launch time per step fell 2.3–2.7×. The step time is almost unchanged, because at these sizes the GPU is the limit.
   *Correction:* the first version of this report said the channel was CPU-bound at every size (launch/GPU ratio ≈ 1). That came from the measurement, not the solver. Calling `step_imex()` directly leaves `current_step` at 0, and the NaN check at `solver.py:1217`, meant to run every 100 steps, then synchronised on every step. `scripts/profile_gpu.py` now sets `current_step = 1`.
4. **The channel costs about 4–6× more per point than the cubes,** mostly because it runs in float64. On the GB10, fp64 runs at 1/64 the speed of fp32.
5. **Periodic tasks cost little.** Statistics every 20 steps add 0.2%, printed diagnostics under 0.5%, and the time-step update every 10 steps adds 2.5%.

## 1. Cost of each periodic task (actual time loop)

| task | cubes 128³ | channel 64²×80 |
|---|---|---|
| step alone | **17.29 ms** | **16.37 ms** |
| + time-step update every 10 | +2.5% (4.30 ms each) | +0.9% (1.40 ms each) |
| + time-step update every step | +24.8% | +8.6% |
| + statistics every 20 | +0.2% (0.80 ms each) | +1.0% (3.20 ms each) |
| + printed diagnostics every 200 | noise | +0.1% |
| one checkpoint | ≈190 ms | ≈40 ms |

Each time-step update makes two GPU→CPU reads that wait for the GPU (`operators.py:1142`, the CFL max, and `les.py:236`, the LES stability limit). For the cubes, each update costs about 4.3 ms, a quarter of a step. Keep `dt_update_interval: 10`. Setting it to 1 costs +25%.

## 2. Stages of a step (GPU time, ms)

| stage | cubes | % | channel | % |
|---|---|---|---|---|
| implicit z diffusion | 6.78 | 37.4 | 7.75 | 42.9 |
| LES model | 3.10 | 17.1 | 3.66 | 20.3 |
| pressure solve | 1.45 | 8.0 | 2.79 | 15.4 |
| advection, xy diffusion | 1.45 | 8.0 | 1.03 | 5.7 |
| pressure gradient | 1.11 | 6.1 | 0.62 | 3.4 |
| boundary conditions | 0.95 | 5.3 | 1.02 | 5.6 |
| explicit half of z diffusion | 0.57 | 3.1 | — | — |
| obstacles: zero velocity inside | 0.35 | 2.0 | — | — |
| obstacles: body force | 0.20 | 1.1 | — | — |
| divergence | 0.19 | 1.0 | 0.14 | 0.8 |
| bulk velocity | 0.12 | 0.7 | 0.15 | 0.8 |
| everything else | 1.88 | 10.4 | 0.92 | 5.1 |
| **total** | **18.14** | | **18.09** | |

Timing each stage separately adds synchronisations, so the totals here are about 5% above the step times in section 1. For the channel the bracketing also hides the stalls described in section 4, because the stalls only cost time when the GPU queue has work in it.

## 3. CPU launch time against GPU time, by grid size

"launch" is the CPU time to issue one step. "complete" is the time until the GPU has finished it. A ratio near 1 means the CPU is the limit.

| grid | cubes launch | cubes complete | ratio | ns/point | peak GB |
|---|---|---|---|---|---|
| 64³ | 3.57 ms | 3.60 ms | 0.99 | 13.72 | 0.35 |
| 96³ | 5.34 ms | 7.89 ms | 0.68 | 8.92 | 0.20 |
| 128³ | 8.66 ms | 17.60 ms | 0.49 | 8.39 | 0.43 |
| 192³ | 26.88 ms | 67.05 ms | 0.40 | 9.47 | 1.29 |
| 256³ | 60.18 ms | 160.81 ms | 0.37 | 9.58 | 2.95 |

| grid | channel launch | channel complete | ratio | ns/point | peak GB |
|---|---|---|---|---|---|
| 64³ | 12.77 ms | 12.79 ms | 1.00 | 48.81 | 0.41 |
| 128³ | 77.17 ms | 78.63 ms | 0.98 | 37.49 | 0.52 |
| 256³ | 578.17 ms | 589.87 ms | 0.98 | 35.16 | 4.08 |

- **Cubes:** above 96³ the cost per point is flat at 8.4–9.6 ns, so the step scales linearly with the number of points. At 64³ the CPU is the limit (ratio 0.99). That would also matter for any small-grid parameter sweep.
- **Channel:** these numbers are **not valid**. A NaN check that should run every 100 steps synchronised on every step (see Summary, item 3), so "launch" measured the GPU time. Remeasured correctly at 64²×80 with the old code: launch 7.6 ms, GPU 17.0 ms, ratio 0.45. The GPU is the limit, as for the cubes.

## 4. GPU↔CPU transfers

**Every step, cubes: 1 transfer.** It is `solver.py:1097`, `dt_t = torch.as_tensor(dt, device=self.device, ...)`.

**Every step, channel: 7 transfers.** The same `dt_t`, plus 6 scalar writes in the tridiagonal setup of the implicit z-diffusion:

```
operators.py:415   a[0] = 0.0          solve_implicit_diffusion_u
operators.py:432   c[nz-1] = 0.0       solve_implicit_diffusion_u
operators.py:503   a[0] = 0.0          solve_implicit_diffusion_v
operators.py:515   c[nz-1] = 0.0       solve_implicit_diffusion_v
operators.py:588   a[0] = 0.0          solve_implicit_diffusion_w
operators.py:589   c[n_interior-1] = 0.0
```

**Each of these makes the CPU wait for the GPU.** A test run separately confirmed this: 3 s of fp64 matmuls were queued on the GPU, then one operation was timed.

| operation on a CUDA tensor | CPU time |
|---|---|
| (nothing) | 0.00 ms |
| `a[0] = 0.0` | 2993 ms (waits for the whole queue) |
| `torch.as_tensor(0.001, device='cuda')` | 2995 ms (waits for the whole queue) |
| `a[0].fill_(0.0)` | 0.04–0.18 ms |

Assigning a Python number into a CUDA tensor goes through a blocking host→device copy (`non_blocking=False`), and PyTorch synchronises the stream after it. In the channel, these 6 writes sit in the middle of a step, after advection has been queued, so the CPU stops until the GPU catches up. While the GPU is the limit, this costs little: the CPU still finishes launching before the GPU finishes running. It would matter on small grids, or if the CPU had other work to overlap. The cubes case never calls `solve_implicit_diffusion_*` (`solver.py:1140`: with obstacles, `Obstacles.implicit_diffusion` runs instead). The canopy has one more such write: `gain_t = torch.as_tensor(...)` before `apply_forcing` (not profiled here, found by reading the code).

The `dt_t` copy also waits, but it happens at the start of the step, when the queue holds at most the end of the previous step. It costs about one step's worth of CPU–GPU overlap: small at 128³, where the GPU is the limit, but not zero at small grids.

Everything else that crosses the GPU–CPU boundary only happens in periodic tasks: printed diagnostics, saving at the end of a run, and checkpoints. None of it happens per step. The statistics accumulation makes no transfers.

## Fixes applied (15 Dec 2026)

- `torchannel/operators.py`: `a[0] = 0.0` and similar became `a[0].zero_()` (6 lines, `solve_implicit_diffusion_{u,v,w}`).
- `torchannel/solver.py`: `dt_t` and the canopy `gain_t` are persistent 0-D GPU tensors, created once and refreshed each step with `fill_()`.

Test: the old commit `be34b0f` and the fixed tree, each run for 30 warm-up steps and 80 more at fixed dt, real settings (compile + CUDA graph). The 40 timed steps are synchronised one by one; the last 40 run back-to-back.

| case | code | CPU launch | GPU time | ratio | back-to-back | fields vs old |
|---|---|---|---|---|---|---|
| cubes 128³, mixed | old | 8.54 ms | 17.42 ms | 0.49 | 17.29 ms | |
| | fixed | 3.22 ms | 17.43 ms | 0.18 | 17.31 ms | identical (max diff 0) |
| channel 64²×80, fp64 | old | 7.62 ms | 16.98 ms | 0.45 | 16.83 ms | |
| | fixed | 3.25 ms | 17.07 ms | 0.19 | 16.48 ms (−2%) | identical (max diff 0) |

The CPU tests pass (`pytest -m "not gpu"`: 102 passed), and the patched solvers still compile under TorchScript. `torch.cuda.set_sync_debug_mode('warn')` over three channel steps now reports no synchronisation except the periodic NaN check.

## Recommended next steps, in order of payoff

The step is GPU-bound at the sizes we run, so from here on only less GPU work makes it faster.

1. **Implicit z-diffusion (37–43%)** is the largest single cost in both paths. Check how many separate batched-PCR solves each step runs (`tridiag.py`) and whether u, v and w can share one batched call. The tridiagonal coefficients of the smooth-wall path are rebuilt every step, although they only change with dt.
2. **LES model (17–20%)**: a candidate for one fused `torch.compile` region.
3. **Precision**: `examples/les_re395/config.yaml` has no `compute.precision`, so it runs in fp64. Setting `precision: mixed` should bring it close to the cubes' 8–9 ns/point. Only do this after checking statistics agreement, as for the cubes.
4. Minor: the NaN check every 100 steps (`solver.py:1217`) and the two reads in the time-step update (every 10 steps) still synchronise. Together they cost about 3% for the cubes.

## Reproduce

```bash
sbatch --dependency=afterany:<cubes jobid> slurm/report_and_profile_gb10.sh
# or directly, with the GPU idle:
PYTORCH_JIT=0 CC=gcc TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1 \
    python scripts/profile_gpu.py examples/urban_cubes/config.yaml \
    --field results_urban_les32/fields.npz --sizes 64 96 128 192 256 --out profile_cubes.txt
python figures_local/tools/profile_fig.py        # figure, after `module load texlive`
```

The `pow_by_natural` warnings in the log come from torch.compile recompiling for each new grid size and are harmless.
