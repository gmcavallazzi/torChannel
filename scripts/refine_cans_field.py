"""Refine a CaNS checkpoint in the two periodic directions by Fourier
interpolation, leaving the wall-normal grid untouched.

The point of a resolution study is to change ONE thing. Here that is the
wall-parallel spacing: nx and ny go up, nz and the stretched z grid stay
exactly as they were, so anything that moves is attributable to dx+ and dy+
and not to a different near-wall grid.

WHY SPECTRAL AND NOT TRILINEAR. x and y are periodic and uniformly spaced, so
Fourier interpolation is EXACT for the sampled field -- it reproduces every
resolved mode and adds zeros above the old cutoff. Trilinear interpolation
would instead multiply the spectrum by a sinc-like transfer function, damping
precisely the small scales the refinement is meant to resolve, and the run
would then have to regenerate them. Starting from an exactly-preserved
spectrum makes the transient a physical one (the fine grid filling in its new
high-k range) rather than a recovery from interpolation damage.

THE STAGGERED OFFSETS ARE NOT THE SAME BEFORE AND AFTER. On the MAC grid a
sample of u sits at a cell FACE in x but at a cell CENTRE in y, and a centre
offset is half a cell -- which is a different physical distance once the cell
size changes. Writing the samples as

    g_i = f((i + a) * D),   a = 1 for a face, a = 1/2 for a centre

(CaNS stores the face on the HIGH side of cell i, hence a = 1, not 0), the
coefficients pick up a pure phase,

    G_m = N * F_m * exp(2*pi*i * m * a / N)

so resampling from N_c to N_f is a zero-pad plus the phase correction

    G'_m = (N_f/N_c) * G_m * exp(2*pi*i * m * a * (1/N_f - 1/N_c)).

Omitting that phase shifts v and p by half the CHANGE in cell size relative to
u -- a fraction of a cell, which looks like a plausible field and quietly
destroys the divergence-free condition. `--check` verifies the whole transform
by measuring the discrete divergence on the fine grid.

Divergence is not preserved exactly even when everything is right: the
second-order MAC divergence operator has a different modified wavenumber on the
fine grid, so a field that is discretely solenoidal on the coarse grid carries
an O(k^2 h^2) residual on the fine one. It is small and the first pressure
projection removes it; --check reports it so that "small" is a measurement.

The coarse Nyquist mode is dropped rather than split: on a real-valued rfft it
has no separate +/-N/2 partner to carry the phase factor, and in a resolved DNS
it holds a negligible and maximally aliased fraction of the energy.

Usage:
    python scripts/refine_cans_field.py <src_data_dir> <out_fld.bin> \\
        --nx 256 --ny 256 [--time 0] [--istep 0] [--check]
"""

import argparse
import os
import sys

import numpy as np


def read_cans_field(path, ng):
    """u, v, w, p, time, istep from a CaNS fld.bin."""
    n = int(np.prod(ng))
    raw = np.fromfile(path, dtype=np.float64)
    if raw.size != 4 * n + 2:
        sys.exit(f"{path}: {raw.size} reals, expected {4 * n + 2} for ng={tuple(ng)}")
    f = [raw[i * n:(i + 1) * n].reshape(ng, order="F") for i in range(4)]
    return (*f, float(raw[-2]), float(raw[-1]))


def read_cans_z(data_dir):
    """z_f (nz+1, wall to wall) and dz_f (nz) from CaNS grid.out."""
    tokens = np.array(open(os.path.join(data_dir, "grid.out")).read().split(),
                      dtype=np.float64)
    g = tokens.reshape(-1, 5)                 # rows k = 0..nz+1
    nz = g.shape[0] - 2
    z_f = g[:nz + 1, 1].copy()
    return z_f, np.diff(z_f)


def resample_axis(arr, axis, n_fine, a):
    """Fourier-interpolate `arr` along `axis` from n_coarse to n_fine samples.

    `a` is the sample offset in cells: 1 for a face-centred direction, 0.5 for
    a cell-centred one. See the module docstring for the phase factor.
    """
    n_coarse = arr.shape[axis]
    if n_fine == n_coarse:
        return arr.copy()
    if n_fine < n_coarse:
        sys.exit("this script only refines; coarsening needs a filter, not a truncation")

    G = np.fft.rfft(arr, axis=axis)
    m = np.arange(G.shape[axis])
    phase = np.exp(2j * np.pi * m * a * (1.0 / n_fine - 1.0 / n_coarse))
    shape = [1] * arr.ndim
    shape[axis] = m.size
    G = G * phase.reshape(shape)

    # Drop the coarse Nyquist mode (last rfft bin when n_coarse is even).
    if n_coarse % 2 == 0:
        idx = [slice(None)] * arr.ndim
        idx[axis] = -1
        G[tuple(idx)] = 0.0

    pad = list(G.shape)
    pad[axis] = n_fine // 2 + 1 - G.shape[axis]
    G = np.concatenate([G, np.zeros(pad, dtype=complex)], axis=axis)
    return np.fft.irfft(G, n=n_fine, axis=axis) * (n_fine / n_coarse)


def refine(field, nx, ny, ax, ay):
    return resample_axis(resample_axis(field, 0, nx, ax), 1, ny, ay)


def divergence(u, v, w, dx, dy, dz_f):
    """Discrete MAC divergence, CaNS indexing (index i holds the high-side face)."""
    du = (u - np.roll(u, 1, axis=0)) / dx
    dv = (v - np.roll(v, 1, axis=1)) / dy
    w_lo = np.concatenate([np.zeros_like(w[:, :, :1]), w[:, :, :-1]], axis=2)
    dw = (w - w_lo) / dz_f[None, None, :]
    return du + dv + dw


def _max_dwdz(w, dz_f):
    w_lo = np.concatenate([np.zeros_like(w[:, :, :1]), w[:, :, :-1]], axis=2)
    return float(np.abs((w - w_lo) / dz_f[None, None, :]).max())


def bulk(u, dz_f, Lz):
    """Volume-averaged streamwise velocity."""
    return float((u.mean(axis=(0, 1)) * dz_f).sum() / Lz)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", help="source CaNS data/ directory (holds grid.out)")
    ap.add_argument("out", help="destination fld.bin")
    ap.add_argument("--fld", default="fld.bin", help="source field, relative to data_dir")
    ap.add_argument("--nx", type=int, required=True)
    ap.add_argument("--ny", type=int, required=True)
    ap.add_argument("--Lx", type=float, default=12.566370614359172)
    ap.add_argument("--Ly", type=float, default=6.283185307179586)
    ap.add_argument("--time", type=float, default=0.0)
    ap.add_argument("--istep", type=float, default=0.0)
    ap.add_argument("--check", action="store_true",
                    help="report bulk velocity, mean profiles and divergence "
                         "before and after")
    args = ap.parse_args(argv)

    z_f, dz_f = read_cans_z(args.data_dir)
    nz, Lz = dz_f.size, float(z_f[-1])

    geom = os.path.join(args.data_dir, "geometry.out")
    ng = tuple(int(t) for t in open(geom).read().split()[:3])
    if ng[2] != nz:
        sys.exit(f"geometry.out nz={ng[2]} but grid.out has {nz}")

    u, v, w, p, t_src, step_src = read_cans_field(
        os.path.join(args.data_dir, args.fld), ng)
    print(f"source {ng[0]}x{ng[1]}x{ng[2]}  t = {t_src:.3f}  istep = {int(step_src)}")

    # a = 1 in the direction the component is face-centred, 0.5 elsewhere.
    U = refine(u, args.nx, args.ny, 1.0, 0.5)
    V = refine(v, args.nx, args.ny, 0.5, 1.0)
    W = refine(w, args.nx, args.ny, 0.5, 0.5)
    P = refine(p, args.nx, args.ny, 0.5, 0.5)

    # w on the top wall must survive the transform as an exact zero: it is a
    # plane of zeros, so every mode of it is zero, and a non-zero result here
    # would mean the z index was mangled.
    for name, plane in (("top", W[:, :, -1]),):
        m = float(np.abs(plane).max())
        if m > 1e-30:
            sys.exit(f"w on the {name} wall is not zero after refinement: {m:.3e}")

    with open(args.out, "wb") as fh:
        for f in (U, V, W, P):
            # tofile() ALWAYS writes C order, whatever the array's memory
            # layout, so asfortranarray() here would silently transpose the
            # field. Flatten explicitly, as npz_to_cans.py does.
            f.flatten(order="F").astype(np.float64).tofile(fh)
        np.array([args.time, args.istep], dtype=np.float64).tofile(fh)
    print(f"wrote {args.out}  ({args.nx}x{args.ny}x{nz}, t = {args.time}, "
          f"istep = {int(args.istep)})")

    if args.check:
        # Deliberately re-READ the file rather than checking the arrays still
        # in memory: the Fortran/C ordering of the write is exactly the kind of
        # mistake that leaves plausible-looking numbers, and only a round trip
        # through the file catches it. It shows up in max|dw/dz|, which
        # explodes when the x and z indices are swapped.
        U, V, W, P, _, _ = read_cans_field(args.out, (args.nx, args.ny, nz))
        dxc, dyc = args.Lx / ng[0], args.Ly / ng[1]
        dxf, dyf = args.Lx / args.nx, args.Ly / args.ny
        d0 = divergence(u, v, w, dxc, dyc, dz_f)
        d1 = divergence(U, V, W, dxf, dyf, dz_f)
        print(f"  bulk u        : {bulk(u, dz_f, Lz):.12f} -> {bulk(U, dz_f, Lz):.12f}")
        print(f"  max |u|       : {np.abs(u).max():.6f} -> {np.abs(U).max():.6f}")
        print(f"  max |w|       : {np.abs(w).max():.6f} -> {np.abs(W).max():.6f}")
        print(f"  max |dw/dz|   : {_max_dwdz(w, dz_f):.2f} -> {_max_dwdz(W, dz_f):.2f}")
        print(f"  max |div|     : {np.abs(d0).max():.3e} -> {np.abs(d1).max():.3e}"
              f"   (rms {d1.std():.3e})")
        # The mean profiles are the m = 0 modes and must be reproduced exactly.
        for name, c, f in (("U", u, U), ("W", w, W)):
            e = np.abs(c.mean(axis=(0, 1)) - f.mean(axis=(0, 1))).max()
            print(f"  max |d<{name}>(z)| : {e:.3e}")
        # Wall-parallel variance at each height: preserved up to the dropped
        # Nyquist mode, so a large change means the phase factor is wrong.
        for name, c, f in (("u", u, U), ("v", v, V), ("w", w, W)):
            rc = c.std(axis=(0, 1)); rf = f.std(axis=(0, 1))
            rel = np.abs(rf - rc).max() / max(rc.max(), 1e-30)
            print(f"  max d rms({name})  : {rel * 100:.4f}% of peak")


if __name__ == "__main__":
    main()
