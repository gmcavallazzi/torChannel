# Re_τ = 180 open channel — validation case

Open channel (no-slip bottom, free-slip/symmetry top), δ = L_z = 1, driven at
constant flow rate U_b = 1. This is the reference case for torChannel's
validation figures and the base flow for the control examples.

| | |
|---|---|
| box | 4π × 2π × 1 (spanwise wider than MKM's 4π/3 — immaterial here, see below) |
| grid | 192 × 192 × 128, tanh clustering at the bottom wall (`gamma: 1.6`) |
| resolution | Δx⁺ = 11.8, Δy⁺ = 5.9, Δz⁺_min = 0.37, Δz⁺_max = 2.44 |
| ν | 3.5807e-4 (`flow.Re: 2792.8` — Re_b matched to MKM chan180) |
| averaging | 200 t.u. after a 50 t.u. transient ≈ 13 eddy turnovers (δ/u_τ = 15.7) |
| cost | ~1.1 h on one GB10 |

## Start field

A developed closed channel at the same Re_b, in the same 4π × 2π box:

```bash
python scripts/fetch_seeds.py re180      # 548 MB, into seeds/
```

`initialization.type: interpolate` takes its lower half and regrids it, and the run starts
at t = 0. Any developed channel field works. `scripts/cans_to_npz.py` converts a CaNS
checkpoint.

## Caveats worth stating in any figure

- **The seed is a closed channel.** The flow near the free surface has to adjust, so the
  first 100 t.u. are discarded (`t_stats`).
- **MKM is a closed channel.** Expect agreement in the near-wall region and a
  genuine, explainable difference toward the centreline. Label it rather than
  hide it.
- **The spanwise box is wider than MKM's** (2π vs 4π/3). Immaterial below
  Re_τ ≈ 1000 — see "Box and resolution" below; resolution is what matters.
- **Do not use `statistics.z_plus_target` here.** That legacy path hard-codes
  δ = L_z/2 and averages a "bottom wall" plane with a "top wall" plane — both
  wrong for an open channel, where δ = L_z and there is no top wall. With
  `z_plus_target: 15.0` it actually selects z⁺ = 7.4 and pairs it with a plane at
  the free surface. This config uses the multi-plane `spectra_z` mode, which
  takes physical heights, instead.

## Running

```bash
PYTORCH_JIT=0 TORCHANNEL_COMPILE=1 TORCHANNEL_POISSON_CUDAGRAPH=1 \
    python main.py examples/re180_open/config.yaml
```

## Box and resolution

| | streamwise | spanwise |
|---|---|---|
| MKM chan180 | 4π = 12.566 | 4π/3 = 4.189 |
| this case | 4π = 12.566 | 2π = 6.283 |

(Both verified from MKM's own spectra, where the wavenumber spacing gives the
domain directly: `Δk_x = 0.5 → 4π`, `Δk_z = 1.5 → 4π/3`.)

**The spanwise extents differ, and at this Reynolds number that is not a
problem.** Below Re_τ ≈ 1000 there is no scale separation — no structures scale
with the channel height — so the box dimensions are immaterial provided the
domain exceeds the minimal flow unit needed to sustain turbulence. Ours is
comfortably larger, and wider than MKM's.

What must match is the **resolution**, and it does, evaluated at the *achieved*
Re_τ = 179.7 rather than the nominal 180:

| criterion | target | achieved |
|---|---|---|
| Δz⁺ at the wall | < 0.4 | **0.37** |
| Δx⁺ | < 12 | **11.76** |
| Δy⁺ | < 6 | **5.88** |

The same test applies to `re587_open`, whose box happens to match MKM chan590
exactly (2π × π) — but that is a convenience, not the reason the comparison is
valid.
