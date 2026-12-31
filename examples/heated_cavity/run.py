#!/usr/bin/env python
"""Natural convection in a square cavity with a hot and a cold side.

The benchmark of de Vahl Davis (1983, Int. J. Numer. Meth. Fluids 3, 249-264): air
(Pr = 0.71) in a square of side L, the left wall at +1/2, the right one at -1/2,
floor and ceiling insulated, no slip all round. It checks the buoyancy and the
surfaces of obstacles together: the two side walls are the two faces of one solid
slab that sits across the periodic boundary of x, each held at its temperature
(`scalar.surfaces`, type `value`), and the flow exists only because of them.

Units: L, the temperature difference and the velocity sqrt(g beta dT L), so that
`buoyancy` is 1, nu = sqrt(Pr / Ra) and alpha = 1 / sqrt(Ra Pr). The Nusselt number
is the flux of the hot wall, from timeseries.npz, over alpha.

    python examples/heated_cavity/run.py --Ra 1e5           # 64 cells, a minute or two
    python examples/heated_cavity/run.py --Ra 1e6 --n 128

The run is long enough when the two walls exchange the same heat: the script prints
both. Two cells across the span, which stays two-dimensional.
"""

import argparse
import math
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch

torch.set_default_dtype(torch.float64)

from torchannel.solver import ChannelFlow

PR = 0.71
# Nusselt number, largest u on the vertical mid-plane and largest w on the horizontal
# one, the velocities in units of alpha / L (de Vahl Davis 1983, table III)
REFERENCE = {1e3: (1.118, 3.649, 3.697), 1e4: (2.243, 16.178, 19.617),
             1e5: (4.519, 34.73, 68.59), 1e6: (8.800, 64.63, 219.36)}


def config(Ra, n, folder, t_max, device, precision):
    nu, alpha, d = math.sqrt(PR / Ra), 1.0 / math.sqrt(Ra * PR), 1.0 / n
    wall = 4                                        # cells of solid between the two sides
    Lx, Ly = (n + wall) * d, 2 * d
    limit = d * d / (24.0 * alpha)                  # of the scalar's explicit diffusion
    return {
        'grid': {'nx': n + wall, 'ny': 2, 'nz': n},
        'domain': {'Lx': Lx, 'Ly': Ly, 'Lz': 1.0, 'stretching_type': 'uniform'},
        'flow': {'Re': 1.0 / nu, 'Re_tau': 1.0, 'U_bulk': 0.0, 'pressure_gradient': 0.0},
        'boundary_conditions': {'top_wall': {'type': 'dirichlet'}},
        'obstacles': {'enabled': True, 'type': 'boxes', 'n_iter': 2,
                      'boxes': [[1.0, Lx, 0.0, Ly, 0.0, 1.0]]},
        'scalar': {'enabled': True, 'Sc': PR, 'scheme': 'central', 'buoyancy': 1.0,
                   'surfaces': [{'name': 'hot', 'faces': '+x', 'type': 'value', 'value': 0.5},
                                {'name': 'cold', 'faces': '-x', 'type': 'value', 'value': -0.5}]},
        'initialization': {'type': 'uniform', 'perturbation_intensity': 0.0},
        'solver': {'type': 'fft'},
        'time': {'scheme': 'AB2', 'dt': 0.5 * limit, 'dt_update_interval': 10, 'CFL_target': 0.4,
                 'dt_max': limit, 'dt_min': 1e-6, 'n_steps': 2000000000, 't_max': t_max},
        'compute': {'device': device, 'precision': precision},
        'output': {'results_folder': folder, 'n_out': 500, 'n_save': 1000000},
        'statistics': {'n_stats': 0},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--Ra', type=float, default=1e5, help='Rayleigh number (1e3 to 1e6 have a reference)')
    parser.add_argument('--n', type=int, default=64, help='cells across the cavity')
    parser.add_argument('--t-max', type=float, default=None,
                        help='in L / sqrt(g beta dT L); default a quarter of the diffusion time L^2 / alpha')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--precision', default='float64')
    parser.add_argument('--out', default=None, help='results folder')
    args = parser.parse_args()

    n, alpha = args.n, 1.0 / math.sqrt(args.Ra * PR)
    t_max = args.t_max if args.t_max is not None else 0.25 / alpha
    folder = args.out or f'results_heated_cavity_Ra{args.Ra:.0e}_n{n}'
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(config(args.Ra, n, folder, t_max, args.device, args.precision), f)

    flow = ChannelFlow(path)
    if not flow.run_simulation():
        sys.exit("the run blew up")

    with np.load(os.path.join(folder, 'timeseries.npz')) as series:
        hot, cold, time = series['flux_hot'] / alpha, -series['flux_cold'] / alpha, series['time']
    # u at the x-faces: the face n/2 is the vertical mid-plane; w at the z-faces likewise
    u_mid = float(flow.u[n // 2, 1, 1:-1].abs().max()) / alpha
    w_mid = float(flow.w[1:n + 1, 1, n // 2].abs().max()) / alpha
    late = time > 0.9 * time[-1]
    print(f"\nRa = {args.Ra:g}, Pr = {PR}, {n} x {n} cells, t = {time[-1]:.1f}")
    print(f"  heat through the hot wall {hot[-1]:.4f}, through the cold one {cold[-1]:.4f} "
          f"(equal when steady); change over the last tenth {abs(hot[-1] - hot[late][0]):.1e}")
    reference = REFERENCE.get(args.Ra)
    if reference is None:
        print(f"  Nu = {hot[-1]:.4f}, u_max = {u_mid:.3f}, w_max = {w_mid:.3f} (no reference at this Ra)")
        return
    print(f"  {'':8}{'here':>10}{'reference':>11}{'difference':>12}")
    for name, here, ref in zip(('Nu', 'u_max', 'w_max'), (hot[-1], u_mid, w_mid), reference):
        print(f"  {name:8}{here:10.4f}{ref:11.4f}{100 * (here / ref - 1):11.2f}%")


if __name__ == '__main__':
    main()
