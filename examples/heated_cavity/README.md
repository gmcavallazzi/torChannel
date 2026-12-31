# Heated cavity: buoyancy and surfaces against a benchmark

Air (Pr = 0.71) in a square cavity whose left wall is warm and whose right wall is cold,
floor and ceiling insulated, no slip all round: the benchmark of de Vahl Davis (1983,
*Int. J. Numer. Meth. Fluids* 3, 249–264). Nothing moves unless the buoyancy and the
surface conditions both work, which is why it is here: the two side walls are the two
faces of one solid slab (`obstacles`) across the periodic boundary of x, each held at its
temperature by an entry of `scalar.surfaces` with `type: value`.

```bash
python examples/heated_cavity/run.py --Ra 1e5            # 64 x 64 cells
python examples/heated_cavity/run.py --Ra 1e6 --n 128
```

The script writes its configuration into the results folder, runs to a quarter of the
diffusion time and compares the Nusselt number (the flux of the hot wall, the column
`flux_hot` of `timeseries.npz`, over the diffusivity) and the two velocity maxima on the
mid-planes with the benchmark. The heat through the two walls is printed as well: the
flow is steady when they agree.

| Ra | cells | Nu | de Vahl Davis | u_max | de Vahl Davis | w_max | de Vahl Davis |
|---|---|---|---|---|---|---|---|
| 1e5 | 64 | 4.5615 | 4.519 (+0.9%) | 34.79 | 34.73 (+0.2%) | 68.50 | 68.59 (−0.1%) |
| 1e6 | 128 | 8.8869 | 8.800 (+1.0%) | 64.99 | 64.63 (+0.6%) | 220.56 | 219.36 (+0.6%) |

Velocities in units of the diffusivity over the side; the maxima are taken over the grid
points, without interpolation. The benchmark's own values are extrapolations from grids of
up to 81 points and its author puts their error at about 1% at Ra = 1e6; the spectral
solution of Le Quéré (1991, *Computers & Fluids* 20, 29–41) has Nu = 8.825 there.

Units: the side L, the temperature difference and the velocity sqrt(g β ΔT L), so
`buoyancy` is 1, ν = sqrt(Pr / Ra) and α = 1 / sqrt(Ra Pr).
