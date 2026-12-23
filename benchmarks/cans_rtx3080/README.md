# torChannel and CaNS on one RTX 3080

Time per RK3 step of torChannel (`f40ae5c`) and [CaNS](https://github.com/CaNS-World/CaNS)
(`494a241`), closed channel, 23 December 2026. All numbers are in [`results.json`](results.json).

## Result

Milliseconds per step, and how many times faster torChannel is:

| Re_τ | grid | torChannel `float64` | CaNS `float64` | ratio | torChannel `float32` | CaNS `float32` | ratio | torChannel `mixed` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 180 | 192 × 192 × 256 | 46.7 | 70.2 | 1.50 | 19.5 | 21.1 | 1.08 | 28.7 |
| 395 | 384 × 256 × 200 | 101.5 | 138.6 | 1.36 | 44.5 | 47.6 | 1.07 | 67.8 |
| 180 | 384 × 384 × 256 | 192.1 | 276.3 | 1.44 | 84.7 | 92.9 | 1.10 | 125.4 |
| 180 | 512 × 512 × 256 | – | – | – | 153.1 | 170.6 | 1.11 | 214.4 |

`mixed` solves the pressure in `float64` and the rest in `float32`; CaNS has no equivalent.
512 × 512 × 256 does not fit in 10 GB in `float64`.

torChannel's `AB2` scheme has one pressure solve per step instead of three. On 192 × 192 × 256,
in milliseconds per step:

| scheme | `float64` | `float32` | `mixed` |
|---|---:|---:|---:|
| `AB2` | 15.8 | 6.8 | 9.9 |
| `RK3` | 46.7 | 19.5 | 28.7 |

## Conditions

| | torChannel | CaNS |
|---|---|---|
| Scheme | RK3, implicit z diffusion, 3 pressure solves per step | same |
| Grid in z | `gamma` | `gtype = 1`, `gr = 2 gamma`: faces agree to 2.2 × 10⁻¹⁶ (1.5 × 10⁻⁷ with 200 points, where CaNS rounds to single precision) |
| Flow rate | constant, bulk velocity 1 | same |
| Time step | fixed | same value |
| Start field | interpolated onto the grid | the same field; in the first case, resampled in x and y by itself |
| Divergence and CFL checks, statistics, output | none while timing | same |
| Time per step | median of 5 blocks, after a warm-up | median of 279 steps (first case) or 49 |
| Software | PyTorch 2.16.0, CUDA 13.4 | nvhpc 26.11, `-O3 -fast`, `is_impdiff_1d = T` |

NVIDIA GeForce RTX 3080 (10 GB, 690 GB/s measured), driver 580.196.07. The source code of
CaNS was not changed.

Changing the set-up of CaNS moves its first `float64` time, 70.2 ms, very little:

| change | ms |
|---|---:|
| repeated | 70.2 |
| no GPU synchronisation after every step | 69.6 |
| divergence check every 50 steps | 69.9 |
| y pencils | 70.5 |
| z pencils | 72.7 |
| default flags, later run | 69.6 |
| `LOOP_UNSWITCHING=1`, `FFLAGS_OPT_MAX=1`, `-gpu=cc86`, `-gpu=fastmath`, same run | 69.4 |

## Same solution

Rms difference of the velocities after 100 steps from the same field, Re_τ = 180, 256³:

| | u | v | w |
|---|---:|---:|---:|
| CaNS – torChannel, `float64` | 3.8 × 10⁻⁶ | 4.1 × 10⁻⁶ | 6.7 × 10⁻⁶ |
| CaNS – torChannel, `float32` | 6.3 × 10⁻⁶ | 4.1 × 10⁻⁶ | 6.7 × 10⁻⁶ |
| torChannel, `float64` – `float32` | 3.7 × 10⁻⁶ | 3.6 × 10⁻⁷ | 2.7 × 10⁻⁷ |
| CaNS, `float64` – `float32` | 2.8 × 10⁻⁶ | 2.8 × 10⁻⁷ | 2.1 × 10⁻⁷ |

The flow itself changes by 0.05 to 0.10 over these steps. At Re_τ = 395, after 70 steps, the two
codes differ by 1.4 × 10⁻⁵ to 3 × 10⁻⁵. These are short checks, not a comparison of statistics.

## Limits

One GPU model, up to 67 million points. `float64` arithmetic is slow on this card, so the ratios
may differ on a data-centre GPU.

## Repeat

```bash
pip install -e .
python benchmarks/cans_rtx3080/compare.py --all --cans64 ~/CaNS --cans32 ~/CaNS_single
```

`--cans64` and `--cans32` are two copies of CaNS, both built with `GPU=1` in `build.conf` and the
second also with `SINGLE_PRECISION=1` (its libraries included). Without them the script times
torChannel only. Load the NVIDIA HPC SDK module first, so that `mpirun` and the libraries of CaNS
are found.

| file | |
|---|---|
| [`cases.json`](cases.json) | grid, box, Reynolds number, stretching, time step and start field of each case |
| [`compare.py`](compare.py) | runs both codes, one at a time, and compares times and velocities |
| [`torchannel_case.py`](torchannel_case.py) | the torChannel part: start field, steps, timing |
| [`results.json`](results.json) | the measurements above |

The script downloads the start fields from [Zenodo](https://doi.org/10.5281/zenodo.22099568),
writes torChannel's as CaNS restart files, and fills in CaNS's own `src/input.nml`. It works with
versions of CaNS that keep one restart file per field (`fld_u.bin`, ...). It is a tidied version
of the scripts used for these measurements, and gives both codes the same start field in every case.

The `AB2` times:

```bash
python scripts/speedtest.py re180 --scheme AB2 --precision float64 float32 mixed
```
