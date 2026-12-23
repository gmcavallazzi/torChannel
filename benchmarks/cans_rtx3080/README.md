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

## Conditions

| | torChannel | CaNS |
|---|---|---|
| Scheme | RK3, implicit z diffusion, 3 pressure solves per step | same |
| Grid in z | `gamma` | `gtype = 1`, `gr = 2 gamma`: faces agree to 2.2 × 10⁻¹⁶ (1.5 × 10⁻⁷ with 200 points, where CaNS rounds to single precision) |
| Flow rate | constant, bulk velocity 1 | same |
| Time step | fixed | same value |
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

| Re_τ | grid | box | 1/ν | `gamma` | `gr` | time step | start field |
|---:|---|---|---:|---:|---:|---:|---|
| 180 | 192 × 192 × 256 | 4π × 2π × 2 | 2792.8 | 1.6 | 3.2 | 0.005947767726429623 | `re180` |
| 395 | 384 × 256 × 200 | 7.7772 × 3.2405 × 2 | 6881.75 | 2.6 | 5.2 | 0.0029135914457900976 | `re395` |
| 180 | 384 × 384 × 256 | 4π × 2π × 2 | 2792.8 | 1.6 | 3.2 | 0.004659491199998862 | `re180` |
| 180 | 512 × 512 × 256 | 4π × 2π × 2 | 2792.8 | 1.6 | 3.2 | 0.003972140588053909 | `re180` |

torChannel, first row (it downloads the start field and finds the same time step):

```bash
python scripts/speedtest.py re180 --scheme RK3 --precision float64 float32 mixed
```

CaNS: build it with `GPU=1`, and `SINGLE_PRECISION=1` for `float32`. Turn a torChannel field on the
same grid into its restart files with `scripts/npz_to_cans.py` (they are in double precision), set the
values above in `input.nml` with `dt_f` for the time step and `is_timing = T`, and take the
median of the step times that it prints.
[`scripts/bench/cans/make_case.py`](../../scripts/bench/cans/make_case.py) has a complete `input.nml`.
