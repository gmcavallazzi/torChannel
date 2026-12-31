#!/usr/bin/env python
"""
Plot turbulence statistics from computed statistics file.

Usage:
    python plot_statistics.py <stats_file> [options]

Arguments:
    stats_file: Path to .npz statistics file (required)

Examples:
    python plot_statistics.py test_stats.npz
    python plot_statistics.py results/my_stats.npz --format both
    python plot_statistics.py test_stats.npz --Re 2000 --Re_tau 180 --output my_plots
    python plot_statistics.py turbulence_stats_state.npz --checkpoint --config config.yaml

Note:
    By default, plots are saved in the same directory as the stats file with the name
    <stats_filename>_plots_<type>.pdf (e.g., test_stats_plots_profiles.pdf)
"""

import argparse
import os
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use('Agg')  # files only, never a display
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml

from torchannel.utils import (generate_double_stretched_grid, generate_grid, generate_hybrid_grid,
                              grid_gamma)

# LaTeX formatting
plt.rcParams.update({
    'text.usetex': True,
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman'],
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 12,
    'lines.linewidth': 2.2,
    'text.latex.preamble': r'\usepackage{amsmath}'
})


def compute_wall_coordinates(z_c, u_tau, nu):
    """Compute z+ = z * u_tau / nu for wall coordinates."""
    # z_c should already be interior points only (no ghost cells)
    # For channel with Lz = 2, delta = 1, z+ spans from 0 to 2*Re_tau
    z_plus = z_c * u_tau / nu
    return z_plus


def compute_dUdz(U_mean, z_c, Lz, open_channel=False):
    """
    Compute dU/dz from mean velocity profile using correct grid spacing.

    Augments the grid with a point at z=0 where U=0 (no-slip) to improve
    accuracy at the wall, and -- for a CLOSED channel only -- a second one at
    z=Lz.

    Args:
        U_mean: Mean velocity profile at cell centers (nz,)
        z_c: Cell center positions (nz,)
        Lz: Domain height
        open_channel: True for a free-slip/symmetry top (delta = Lz). Then U(Lz)
            is the free-surface velocity, NOT zero, so the top is extrapolated
            from the profile instead of being pinned to zero. Pinning it to zero
            manufactures a huge spurious "wall" gradient at the free surface.

    Returns:
        dUdz: Velocity gradient at cell centers (nz,)
        dUdz_wall_bot: Velocity gradient at bottom wall (z=0)
        dUdz_wall_top: Velocity gradient at z=Lz (meaningless if open_channel)
    """

    # Augment arrays with wall points
    # z_aug = [0, z_c..., Lz]
    # U_aug = [0, U_mean..., U(Lz)]
    if open_channel:
        # Linear extrapolation of U to the free surface from the last two cells.
        if len(z_c) >= 2 and z_c[-1] != z_c[-2]:
            slope = (U_mean[-1] - U_mean[-2]) / (z_c[-1] - z_c[-2])
            U_top = U_mean[-1] + slope * (Lz - z_c[-1])
        else:
            U_top = U_mean[-1]
    else:
        U_top = 0.0

    z_aug = np.concatenate(([0.0], z_c, [Lz]))
    U_aug = np.concatenate(([0.0], U_mean, [U_top]))
    
    n_aug = len(U_aug)
    dUdz_aug = np.zeros(n_aug)

    # 2nd order accurate derivative on non-uniform grid (augmented)
    
    # Interior points of augmented array (indices 1 to n_aug-2)
    # These correspond to the original cell centers z_c
    
    h_minus = z_aug[1:-1] - z_aug[0:-2]
    h_plus = z_aug[2:] - z_aug[1:-1]
    
    c_minus = -h_plus / (h_minus * (h_minus + h_plus))
    c_center = (h_plus - h_minus) / (h_minus * h_plus)
    c_plus = h_minus / (h_plus * (h_minus + h_plus))
    
    dUdz_aug[1:-1] = (c_minus * U_aug[0:-2] + 
                      c_center * U_aug[1:-1] + 
                      c_plus * U_aug[2:])

    # Bottom wall (index 0)
    h0 = z_aug[1] - z_aug[0]
    h1 = z_aug[2] - z_aug[1]
    c0 = -(2*h0 + h1) / (h0 * (h0 + h1))
    c1 = (h0 + h1) / (h0 * h1)
    c2 = -h0 / (h1 * (h0 + h1))
    dUdz_aug[0] = c0 * U_aug[0] + c1 * U_aug[1] + c2 * U_aug[2]

    # Top wall (index -1)
    h_last = z_aug[-1] - z_aug[-2]
    h_prev = z_aug[-2] - z_aug[-3]
    c_last = (2*h_last + h_prev) / (h_last * (h_last + h_prev))
    c_prev = -(h_last + h_prev) / (h_last * h_prev)
    c_prev2 = h_last / (h_prev * (h_last + h_prev))
    dUdz_aug[-1] = c_last * U_aug[-1] + c_prev * U_aug[-2] + c_prev2 * U_aug[-3]

    # Extract results
    dUdz = dUdz_aug[1:-1]  # At cell centers
    dUdz_wall_bot = dUdz_aug[0]
    dUdz_wall_top = dUdz_aug[-1]

    return dUdz, dUdz_wall_bot, dUdz_wall_top


def reconstruct_grid(config, nx, ny, nz):
    """z_c (interior cell centres), kx and ky of a run, from its config."""
    grid, domain = config['grid'], config['domain']
    kind, Lz = domain.get('stretching_type', 'symmetric'), domain['Lz']
    if kind == 'double':
        z_c = generate_double_stretched_grid(
            grid['nz_canopy'], grid['nz_outer'], domain['z_transition'], Lz,
            domain.get('gamma_canopy', 2.0), domain.get('gamma_outer', 'auto'),
            dz_bed=domain.get('dz_bed'), dz_tip=domain.get('dz_tip'))[1]
    elif kind == 'hybrid':
        z_c = generate_hybrid_grid(grid['nz_uniform'], grid['nz_stretched'],
                                   domain['z_transition'], Lz, domain.get('gamma_stretched', 1.8))[1]
    else:
        z_c = generate_grid(grid_gamma(config, default=0.0), nz, Lz, stretching_type=kind)[1]
    kx = 2 * np.pi * np.fft.rfftfreq(nx, d=domain['Lx'] / nx)[1:]       # without the mean
    ky = 2 * np.pi * np.fft.rfftfreq(ny, d=domain['Ly'] / ny)[1:]
    return z_c[1:-1].cpu().numpy(), kx, ky


def _add_plane_mean_variance(data, n_samples, U_mean, uu, vv, ww, uw):
    """Convert stresses about the instantaneous plane mean into Reynolds stresses.

        <(u - <U>)^2> = <(u - U(t))^2> + var_t(U(z))

    The cross term vanishes because the plane average of u - U(t) is zero by
    construction. Returns the four stresses corrected in place of the inputs.

    State files written before this correction existed lack the accumulators; the
    profiles are then returned unchanged, with a warning, because the missing
    variance genuinely cannot be reconstructed after the fact.
    """
    if 'Usq_sum' not in data.files:
        print("  WARNING: state file predates the plane-mean-unsteadiness correction;\n"
              "           u'u' and v'v' are biased LOW by var_t(U(z)) and cannot be\n"
              "           corrected retroactively. Re-run to get Reynolds stresses.")
        return uu, vv, ww, uw

    V_mean = data['V_sum'] / n_samples
    W_mean = data['W_sum'] / n_samples
    uu = uu + np.maximum(data['Usq_sum'] / n_samples - U_mean ** 2, 0.0)
    vv = vv + np.maximum(data['Vsq_sum'] / n_samples - V_mean ** 2, 0.0)
    ww = ww + np.maximum(data['Wsq_sum'] / n_samples - W_mean ** 2, 0.0)
    uw = uw + (data['UW_sum'] / n_samples - U_mean * W_mean)
    return uu, vv, ww, uw


#: Reference datasets bundled with the package (see scripts/fetch_reference_data.py).
REFERENCE_DATASETS = {
    'mkm180': 'Moser et al. (1999), $Re_\\tau=178$',
    'mkm395': 'Moser et al. (1999), $Re_\\tau=392$',
    'mkm590': 'Moser et al. (1999), $Re_\\tau=587$',
    'lm550': 'Lee \\& Moser (2015), $Re_\\tau=543$',
    'vreman180_s2': 'Vreman \\& Kuerten (2014), spectral',
    # NOT a second-order code: 4th order in x and z, 2nd only in the wall-normal
    # direction (their Table I). The "2" is a case index, not an order.
    'vreman180_fd2': 'Vreman \\& Kuerten (2014), 4th-order FD',
}


def load_reference(name):
    """Load a bundled reference DNS profile, or a user-supplied CSV path.

    Returns a dict of numpy arrays keyed z_delta, z_plus, U_plus, uu_plus,
    vv_plus, ww_plus, uw_plus -- already remapped to torChannel's axes (z is
    wall-normal, w is the wall-normal velocity), plus a 'label' for the legend.

    These are CLOSED-channel profiles. Overlaid on an open channel they should
    agree in the near-wall region; a difference toward the centreline is
    physical, not an error -- a symmetry/free-slip top suppresses the
    large-scale motions that cross a closed channel's centreline.
    """
    if name in REFERENCE_DATASETS:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'torchannel', 'data', 'reference', f'{name}.csv')
        label = REFERENCE_DATASETS[name]
        if not os.path.exists(path):
            # Installed rather than in a clone: fall back to package data.
            try:
                import torchannel
                path = os.path.join(os.path.dirname(torchannel.__file__),
                                    'data', 'reference', f'{name}.csv')
            except ImportError:
                pass
    else:
        path = name
        label = os.path.splitext(os.path.basename(path))[0]

    if not os.path.exists(path):
        raise SystemExit(
            f"Reference data not found: {path}\n"
            f"Available bundled datasets: {', '.join(sorted(REFERENCE_DATASETS))}\n"
            f"Regenerate them with: python scripts/fetch_reference_data.py")

    # Parsed explicitly rather than with genfromtxt(names=True): the '#' header
    # block contains commas, which makes genfromtxt mis-detect the column names.
    header, rows = None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if header is None:
                header = [c.strip() for c in line.split(',')]
                continue
            rows.append([float(v) for v in line.split(',')])
    if header is None or not rows:
        raise SystemExit(f"Reference file has no data: {path}")

    data = np.asarray(rows, dtype=float)
    ref = {name: data[:, i] for i, name in enumerate(header)}
    ref['label'] = label
    return ref


def _xmax(z_plus, ref=None):
    """Upper x limit covering every series on the axis.

    A reference dataset can extend past the simulation's last cell centre (or
    the other way round); taking only the data's own max silently crops
    whichever is longer.
    """
    hi = float(np.max(z_plus))
    if ref is not None:
        hi = max(hi, float(np.max(ref['z_plus'])))
    return hi


def plot_mean_velocity(z_c, U_mean, u_tau, nu, ax_outer, ax_inner, ref=None):
    """Plot mean velocity profile in outer and inner coordinates."""
    # Outer coordinates: U vs z
    ax_outer.plot(U_mean, z_c, 'k-', linewidth=2.2)
    ax_outer.set_xlabel(r'$U$')
    ax_outer.set_ylabel(r'$z$')
    ax_outer.grid(True, alpha=0.3)

    # Inner coordinates: U+ vs z+
    z_plus = compute_wall_coordinates(z_c, u_tau, nu)
    U_plus = U_mean / u_tau

    # Asymptotes: viscous sublayer U+ = z+ and the log law with the standard
    # kappa = 0.41, B = 5.2. Drawn first so the data sits on top.
    zp_line = np.logspace(np.log10(0.5), np.log10(max(z_plus.max(), 1.0)), 100)
    ax_inner.semilogx(zp_line, zp_line, ':', color='0.55', linewidth=1.2,
                      label=r'$U^+=z^+$')
    ax_inner.semilogx(zp_line, np.log(zp_line) / 0.41 + 5.2, '--', color='0.55',
                      linewidth=1.2, label=r'$\frac{1}{0.41}\ln z^+ + 5.2$')

    if ref is not None:
        ax_inner.semilogx(ref['z_plus'], ref['U_plus'], 'o', color='tab:red',
                          markersize=5, markerfacecolor='none', markeredgewidth=1.1, markevery=2,
                          linewidth=0, label=ref['label'])

    ax_inner.semilogx(z_plus, U_plus, 'k-', linewidth=2.2, label='torChannel')
    ax_inner.set_xlabel(r'$z^+$')
    ax_inner.set_ylabel(r'$U^+$')
    ax_inner.set_xlim([0.5, _xmax(z_plus, ref)])
    ax_inner.set_ylim([0, max(U_plus.max(), 1.0) * 1.15])
    ax_inner.grid(True, alpha=0.3, which='both')
    ax_inner.legend(fontsize=7, loc='upper left')


def plot_reynolds_stresses_normal(z_c, uu, vv, ww, u_tau, nu, ax, ref=None):
    """Plot the normalised RMS velocity fluctuations vs z+.

    u'_rms/u_tau = sqrt(<u'u'>)/u_tau, not <u'u'>/u_tau^2. The RMS is the more
    readable form: it is a velocity, directly comparable to U+, and it does not
    compress the small components against the streamwise one the way the squared
    quantity does.

    The accumulated variances can go marginally negative at the wall through
    round-off, so they are clipped at zero before the square root.
    """
    z_plus = compute_wall_coordinates(z_c, u_tau, nu)

    rms = lambda q: np.sqrt(np.maximum(q, 0.0)) / u_tau
    ax.plot(z_plus, rms(uu), 'r-', linewidth=2.2, label=r"$u'_{\mathrm{rms}}/u_\tau$")
    ax.plot(z_plus, rms(vv), 'g-', linewidth=2.2, label=r"$v'_{\mathrm{rms}}/u_\tau$")
    ax.plot(z_plus, rms(ww), 'b-', linewidth=2.2, label=r"$w'_{\mathrm{rms}}/u_\tau$")

    if ref is not None:
        # The reference ships variances (<q'q'>/u_tau^2), so take the root here
        # too rather than plotting two different quantities on one axis.
        for key, colour in (('uu_plus', 'r'), ('vv_plus', 'g'), ('ww_plus', 'b')):
            ax.plot(ref['z_plus'], np.sqrt(np.maximum(ref[key], 0.0)), 'o',
                    color=colour, markersize=5, markerfacecolor='none',
                    markeredgewidth=1.1, markevery=2, linewidth=0)
        # One legend entry for all three reference series.
        ax.plot([], [], 'o', color='0.35', markersize=5, markerfacecolor='none',
                linewidth=0, label=ref['label'])

    ax.set_xlabel(r'$z^+$')
    ax.set_ylabel(r"$q'_{\mathrm{rms}}/u_\tau$")
    ax.set_xlim([0, _xmax(z_plus, ref)])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)


def plot_shear_vorticity(z_c, uw, dUdz, u_tau, nu, ax_uw, ax_omega, ref=None,
                         delta=None):
    """Plot shear stress and mean vorticity (dU/dz) in square subplots.

    The topmost point is dropped from dU/dz ONLY: its one-sided difference there
    depends on the top boundary condition (e.g. free-slip) and is not
    meaningful. It is NOT dropped from -<u'w'>, which is a perfectly good
    statistic at the last cell centre -- dropping it there truncated the shear
    curve short of the free surface, where it should approach zero.
    """
    z_plus = compute_wall_coordinates(z_c, u_tau, nu)
    z_plus_g = z_plus[:-1]          # for the BC-dependent gradient only
    dUdz = dUdz[:-1]

    # Shear stress: -<u'w'> / u_tau^2
    if ref is not None:
        ax_uw.plot(ref['z_plus'], -ref['uw_plus'], 'o', color='tab:red',
                   markersize=5, markerfacecolor='none', markeredgewidth=1.1, markevery=2,
                   linewidth=0, label=ref['label'])
    ax_uw.plot(z_plus, -uw / u_tau**2, 'k-', linewidth=2.2, label='torChannel')
    ax_uw.set_xlabel(r'$z^+$')
    ax_uw.set_ylabel(r"$-\langle u'w' \rangle^+$")
    hi = max(_xmax(z_plus, ref), (delta * u_tau / nu) if delta else 0.0)
    ax_uw.set_xlim([0, hi])
    ax_uw.grid(True, alpha=0.3)
    if ref is not None:
        ax_uw.legend(fontsize=7)

    # Mean vorticity: omega_y ≈ dU/dz (since dW/dx = 0 statistically)
    # Inner scaling: omega_y * nu / u_tau^2
    omega_y_plus = dUdz * nu / u_tau**2
    ax_omega.plot(z_plus_g, omega_y_plus, 'k-', linewidth=2.2)
    ax_omega.set_xlabel(r'$z^+$')
    ax_omega.set_ylabel(r'$\mathrm{d}U/\mathrm{d}z^+$')
    # Same range as the shear panel it shares a figure with.
    ax_omega.set_xlim([0, hi])
    ax_omega.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    ax_omega.grid(True, alpha=0.3)


def plot_total_stress_decomposition(z_c, uw, dUdz, u_tau, nu, ax, delta=None,
                                    open_channel=False):
    """
    Plot total stress with decomposition into Reynolds stress and viscous stress components.

    The total stress in channel flow follows a linear profile: tau_total = 1 - z/delta
    This can be decomposed into:
    - Reynolds stress: -<u'w'>^+ (orange line)
    - Viscous stress: nu * dU/dz / u_tau^2 (teal line)
    - Total stress: sum of the above (thick black line)

    Note: omega_y_mean ≈ dU/dz since dW/dx = 0 statistically in homogeneous flow
    The last (topmost) point is dropped: the one-sided dU/dz there depends on
    the top boundary condition and is not meaningful.
    """
    z_c, uw, dUdz = z_c[:-1], uw[:-1], dUdz[:-1]
    z_plus = compute_wall_coordinates(z_c, u_tau, nu)

    # Reynolds stress component: -<u'w'> / u_tau^2
    reynolds_stress_plus = -uw / u_tau**2

    # Viscous stress component: nu * dU/dz / u_tau^2
    viscous_stress_plus = dUdz * nu / u_tau**2

    # Total stress: sum of Reynolds and viscous components
    total_stress_plus = reynolds_stress_plus + viscous_stress_plus

    # Plot components with smaller linewidth
    ax.plot(z_plus, reynolds_stress_plus, color='orange', linewidth=1.8,
            label=r"$-\langle u'w' \rangle^+$ (Reynolds)")
    ax.plot(z_plus, viscous_stress_plus, color='teal', linewidth=1.8,
            label=r'$\nu \, \mathrm{d}U/\mathrm{d}z^+$ (Viscous)')

    # Exact total stress: 1 - z/delta, a straight line from (0, 1) to
    # (delta+, 0). Not a fit -- an exact consequence of the mean momentum
    # equation, so departure from it measures how far the statistics are from
    # converged, independently of any reference dataset.
    #
    # The line must reach zero at z = delta, NOT at the last plotted point: the
    # topmost cell is dropped above (its one-sided dU/dz is BC-dependent), so
    # z_plus.max() falls short of delta+ by a few percent and anchoring there
    # would tilt the reference and overstate the deviation.
    delta_plus = (delta * u_tau / nu) if delta is not None else z_plus.max()
    exact = 1.0 - z_plus / delta_plus
    # The line must span the WHOLE domain. In a closed channel that is 0..2delta,
    # where the total stress is antisymmetric: +1 at the bottom wall, 0 at the
    # centreline, -1 at the top. Drawing it only to (delta+, 0) truncates it at
    # the centreline and makes a correct profile look wrong.
    # Cover the plotted data, and at least out to delta+ so the line reaches its
    # zero crossing. A closed channel shown as its lower half stops at delta+; a
    # full-depth plot (--full-channel) has z_plus.max() = 2 delta+ and covers
    # itself.
    zp_hi = max(float(z_plus.max()), delta_plus)
    ax.plot([0.0, zp_hi], [1.0, 1.0 - zp_hi / delta_plus], '--', color='0.45',
            linewidth=1.8, label=r'$1 - z/\delta$ (exact)')

    # Plot total stress with thicker line
    ax.plot(z_plus, total_stress_plus, 'k-', linewidth=3.0,
            label=r'Total stress')

    # Quantify the departure, away from the top boundary where the one-sided
    # dU/dz is BC-dependent.
    # Which range the deviation is measured over. In an OPEN channel the top is a
    # free surface where the one-sided dU/dz is BC-dependent, so it is excluded.
    # In a CLOSED channel both ends are genuine no-slip walls and the whole
    # profile is meaningful -- excluding z+ > 0.9 delta+ there would silently
    # measure only the lower half.
    interior = (z_plus < 0.9 * delta_plus) if open_channel else np.ones_like(z_plus, bool)
    if interior.any():
        err = np.abs(total_stress_plus[interior] - exact[interior])
        ax.text(0.97, 0.97,
                rf'max dev. $= {err.max():.3f}$',
                transform=ax.transAxes, ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.7', alpha=0.85))

    ax.set_xlabel(r'$z^+$')
    ax.set_ylabel(r'Stress$^+$')
    # Must reach delta+, not just the last plotted cell: the exact line is drawn
    # out to delta+ and was previously clipped ~4 wall units short of zero.
    ax.set_xlim([0, zp_hi])
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', framealpha=0.9)


def plot_2d_spectra_wavelength(kx, ky, premult_uu, premult_vv, premult_ww, premult_uw,
                                ax_uu, ax_vv, ax_ww, ax_uw, u_tau, nu):
    """Plot 2D premultiplied spectra using wavelengths in wall units (lambda+ = lambda * u_tau / nu)."""
    # Convert wavenumbers to wavelengths in physical units
    lambda_x = 2 * np.pi / kx
    lambda_y = 2 * np.pi / ky

    # Convert to wall units: lambda+ = lambda * (u_tau / nu)
    lambda_x_plus = lambda_x * u_tau / nu
    lambda_y_plus = lambda_y * u_tau / nu

    # Create meshgrid for contour plots
    LAMBDA_X_PLUS, LAMBDA_Y_PLUS = np.meshgrid(lambda_x_plus, lambda_y_plus, indexing='ij')

    # Common contour levels (log-spaced from max down to the energy threshold)
    def get_levels(data, n_levels=10, energy_fraction=0.80):
        """
        Create logarithmically-spaced contour levels from maximum down to a level
        that retains the specified fraction of total energy.

        Args:
            data: 2D spectral data
            n_levels: Number of contour levels
            energy_fraction: Fraction of energy to retain
        """
        vmax = data.max()

        # Sort data in descending order to compute cumulative energy
        data_sorted = np.sort(data.flatten())[::-1]
        cumulative_energy = np.cumsum(data_sorted)
        total_energy = cumulative_energy[-1]

        # Find threshold value that captures energy_fraction of total energy
        idx_threshold = np.searchsorted(cumulative_energy, energy_fraction * total_energy)
        vmin_energy = data_sorted[min(idx_threshold, len(data_sorted)-1)]

        # Ensure vmin is positive and not too close to vmax
        vmin = np.maximum(vmin_energy, vmax * 1e-3)
        vmin = np.maximum(vmin, 1e-10)  # Absolute minimum for numerical stability

        return np.logspace(np.log10(vmin), np.log10(vmax), n_levels)

    # Helper to plot peak marker
    def plot_peak(ax, data, x_mesh, y_mesh, find_min=False):
        if find_min:
            # Find global minimum (most negative peak for uw)
            idx = np.unravel_index(np.argmin(data), data.shape)
            marker = 'v'  # Triangle down for minimum
        else:
            # Find global maximum
            idx = np.unravel_index(np.argmax(data), data.shape)
            marker = '^'  # Triangle up for maximum
            
        x_peak = x_mesh[idx]
        y_peak = y_mesh[idx]
        
        # Plot tiny triangle with black edge for visibility
        ax.plot(x_peak, y_peak, marker, color='white', markeredgecolor='black', 
                markeredgewidth=0.5, markersize=8, zorder=10)

    for ax, E, q in ((ax_uu, premult_uu, 'uu'), (ax_vv, premult_vv, 'vv'), (ax_ww, premult_ww, 'ww')):
        ax.contourf(LAMBDA_X_PLUS, LAMBDA_Y_PLUS, E, levels=get_levels(E),
                    norm=mpl.colors.LogNorm(), cmap='hot')
        plot_peak(ax, E, LAMBDA_X_PLUS, LAMBDA_Y_PLUS)
        ax.set_title(f'$k_x k_y E_{{{q}}}$', fontsize=9)

    # Plot u'w' premultiplied spectrum (can be negative, use symmetric scale)
    vmax_uw = np.abs(premult_uw).max()
    levels_uw = np.linspace(-vmax_uw, vmax_uw, 20)
    ax_uw.contourf(LAMBDA_X_PLUS, LAMBDA_Y_PLUS, premult_uw, levels=levels_uw, cmap='RdBu_r')
    plot_peak(ax_uw, premult_uw, LAMBDA_X_PLUS, LAMBDA_Y_PLUS, find_min=True)
    ax_uw.set_title('$k_x k_y E_{uw}$', fontsize=9)

    for ax in (ax_uu, ax_vv, ax_ww, ax_uw):
        ax.set_xlabel(r'$\lambda_x^+$')
        ax.set_ylabel(r'$\lambda_y^+$')
        ax.set_xscale('log')
        ax.set_yscale('log')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot turbulence statistics',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    add = parser.add_argument
    add('stats_file', help='Path to .npz statistics file')
    add('--Re', type=float, help='Reynolds number (overrides the stats file)')
    add('--nu', type=float, help='Kinematic viscosity (overrides the stats file)')
    add('--Re_tau', type=float,
        help='Friction Reynolds number, to scale with instead of the computed u_tau')
    add('--output', help='Output file prefix (default: next to the stats file)')
    add('--format', default='pdf', choices=['pdf', 'png', 'both'], help='Output format (default: pdf)')
    add('--dpi', type=int, default=300, help='DPI for PNG output (default: 300)')
    add('--checkpoint', action='store_true',
        help='The input is a checkpoint/state file with running sums (needs --config)')
    add('--config', help='Config file of the run (required with --checkpoint)')
    add('--canopy-height', type=float, dest='canopy_height',
        help='Canopy height h: normalize by u_tau,out from the TOTAL stress at z=h (Monti '
             'et al. 2022), report Re_tau,in / Re_tau,out and mark z=h')
    add('--reference', metavar='NAME|PATH',
        help='Overlay published DNS profiles. Bundled datasets: '
             + ', '.join(sorted(REFERENCE_DATASETS))
             + '. Or a path to a CSV in the same format (see scripts/fetch_reference_data.py). '
               'These are CLOSED-channel data: on an open channel expect agreement near the '
               'wall and a physical difference toward the centreline.')
    add('--full-channel', action='store_true', dest='full_channel',
        help='Closed channel: plot the whole depth, not folded to the lower half, which is '
             'what the bundled half-channel references compare with')
    add('--open-channel', action='store_true', dest='open_channel',
        help='Free-slip top wall (delta = Lz, ONE wall). Otherwise taken from the stats file '
             'or from --config')
    args = parser.parse_args()
    if args.checkpoint and args.config is None:
        parser.error("--config is required when using --checkpoint")
    return args


def load_statistics(args, config):
    """Means from a statistics file or from the running sums of a checkpoint.

    Returns a namespace: z, U, uu, vv, ww, uw; kx, ky and E (the four spectra, or None);
    n_samples; nu and u_tau if recorded; the open file as `data`.
    """
    data = np.load(args.stats_file)
    s = SimpleNamespace(data=data, n_samples=int(data['n_samples']), kx=None, ky=None, E=None)
    stresses, spectra = ('uu', 'vv', 'ww', 'uw'), ('uu', 'vv', 'ww', 'uw')
    if args.checkpoint:
        print("  Processing checkpoint file (running sums)...")
        if s.n_samples == 0:
            raise SystemExit("Error: n_samples is 0 in checkpoint file.")
        s.U = data['U_sum'] / s.n_samples
        # must match TurbulenceStats.finalize_statistics(), or checkpoint figures and
        # final figures would disagree
        s.uu, s.vv, s.ww, s.uw = _add_plane_mean_variance(
            data, s.n_samples, s.U, *(data[f'{q}_sum'] / s.n_samples for q in stresses))
        s.E = [data[f'E_{q}_2d_sum'] / s.n_samples for q in spectra]
        s.z, s.kx, s.ky = reconstruct_grid(config, *(int(data[n]) for n in ('nx', 'ny', 'nz')))
        if 'z_c' in data.files:
            s.z = data['z_c']               # newer files carry the grid: prefer it
    else:
        s.z, s.U = data['z_c'], data['U_mean']
        s.uu, s.vv, s.ww, s.uw = (data[f'{q}_mean'] for q in stresses)
        # Spectra are optional: a file converted from another solver's output
        # (scripts/cans_stats_to_npz.py) carries the profiles only.
        if 'kx' in data.files:
            s.kx, s.ky = data['kx'], data['ky']
            s.E = [data[f'E_{q}_2d'] for q in spectra]
        else:
            print("  (no 2D spectra in this file -- profile plots only)")
    s.nu = float(data['nu']) if 'nu' in data.files and not args.checkpoint else None
    s.u_tau = float(data['u_tau']) if 'u_tau' in data.files else None
    return s


def set_geometry(s, args, config):
    """Adds Lz, delta and open (free-slip top). What the solver recorded wins."""
    files = s.data.files
    s.open = args.open_channel
    if 'top_wall_bc_type' in files:
        s.open = str(s.data['top_wall_bc_type']) == 'neumann'
        if s.open:
            print("  Open channel: recorded in the statistics file (top_wall_bc_type = neumann)")
    elif not s.open and config:
        top = (config.get('boundary_conditions') or {}).get('top_wall') or {}
        s.open = top.get('type') == 'neumann'
        if s.open:
            print("  Detected open channel from config (boundary_conditions.top_wall.type: neumann)")
    # A no-slip top has a small velocity in the last cell.
    if not s.open and abs(s.U[-1]) > 0.25 * np.max(np.abs(s.U)):
        print(f"\n  WARNING: U at the top of the domain is {s.U[-1]:.4f}, "
              f"{s.U[-1] / np.max(np.abs(s.U)):.0%} of the maximum: a free surface, not a wall.\n"
              f"           Taking it as a wall inflates u_tau several-fold. Pass --open-channel\n"
              f"           (or --config with top_wall.type: neumann) if this is an open channel.\n")

    if 'Lz' in files:
        s.Lz, how = float(s.data['Lz']), 'recorded by the solver'
    elif 'dz_f' in files:
        s.Lz, how = float(np.sum(s.data['dz_f'])), 'exact, from dz_f'
    else:
        s.Lz, how = s.z[0] + s.z[-1], 'ESTIMATED from z_c -- assumes a symmetric grid'
    print(f"  Domain height Lz = {s.Lz:.6f} ({how})")
    if 'delta' in files:
        s.delta, how = float(s.data['delta']), 'recorded by the solver'
    else:
        s.delta, how = (s.Lz, 'open channel') if s.open else (s.Lz / 2, 'closed channel')
    print(f"  delta = {s.delta:.6f} ({how})")


def fold_about_centreline(s):
    """Average the two halves of a closed channel: twice the samples for free.

    <u'w'> is ODD about the centreline, U and the normal stresses are even. Before
    compute_dUdz, or the total-stress balance would mix folded and unfolded terms.
    """
    mirror = lambda a: np.interp((2.0 * s.delta - s.z)[::-1], s.z, a)[::-1]
    for q, sign in (('U', 1), ('uu', 1), ('vv', 1), ('ww', 1), ('uw', -1)):
        a = getattr(s, q)
        setattr(s, q, 0.5 * (a + sign * mirror(a)))
    print("  Closed channel: folded about the centreline "
          "(2x the samples; <u'w'> as odd, the rest as even)")


def keep_lower_half(s):
    """The references are half-channel profiles, z/delta = 0..1. After compute_dUdz, so
    that the derivative at the centreline is still two-sided."""
    s.shown = s.z <= s.delta * (1.0 + 1e-12)
    print(f"  Closed channel: plotting the lower half only ({int(s.shown.sum())} of {len(s.z)} "
          f"points). Use --full-channel to override.")
    for q in ('z', 'U', 'uu', 'vv', 'ww', 'uw', 'dUdz'):
        setattr(s, q, getattr(s, q)[s.shown])


def choose_viscosity(s, args, config):
    """Command line, then statistics file, then config."""
    if args.Re is not None:
        s.nu, how = 1.0 / args.Re, '--Re'
    elif args.nu is not None:
        s.nu, how = args.nu, '--nu'
    elif s.nu is not None:
        how = 'stats file'
    elif config and 'Re' in config.get('flow', {}):
        s.nu, how = 1.0 / config['flow']['Re'], 'config file'
    else:
        raise SystemExit("Error: nu not found: give --Re, --nu or --config.")
    print(f"  Using nu from {how}: {s.nu:.6e}")


def choose_friction_velocity(s, args):
    """u_tau from the mean velocity gradient at the wall, unless --Re_tau is given."""
    recorded = s.u_tau
    u_tau = np.sqrt(s.nu * s.dUdz_bottom)
    if not s.open:
        # (open channel: the "top wall" value would be the free surface)
        u_tau = 0.5 * (u_tau + np.sqrt(s.nu * abs(s.dUdz_top)))
    Re_tau = u_tau * s.delta / s.nu
    print(f"\n  From dU/dz at the wall:  u_tau = {u_tau:.6e}, Re_tau = {Re_tau:.2f}")
    if recorded is not None:
        print(f"  In the stats file:       u_tau = {recorded:.6e}, Re_tau = {recorded * s.delta / s.nu:.2f}")
    s.u_tau = u_tau
    if args.Re_tau is not None:
        s.u_tau = args.Re_tau * s.nu / s.delta
        print(f"  Scaling with --Re_tau {args.Re_tau:.2f}: u_tau = {s.u_tau:.6e} "
              f"(computed value is {abs(Re_tau - args.Re_tau) / args.Re_tau:.2%} off)")
    print(f"  Number of samples: {s.n_samples}")

    if s.h is not None:
        # Monti et al. (2022): H = Lz - h, u_tau,in from the bed shear and u_tau,out from
        # the TOTAL stress at the canopy tips.
        H = s.Lz - s.h
        u_in = np.sqrt(max(s.nu * s.dUdz_bottom, 0.0))
        u_out = np.sqrt(max(float(np.interp(s.h, s.z, s.nu * s.dUdz - s.uw)), 0.0))
        print(f"\n  Canopy conventions (h = {s.h}, H = {H:.4f}):")
        print(f"    u_tau,in  (bed shear)          = {u_in:.6e}  ->  Re_tau,in  = {u_in * H / s.nu:.1f}")
        print(f"    u_tau,out (total stress at h)  = {u_out:.6e}  ->  Re_tau,out = {u_out * H / s.nu:.1f}")
        if args.Re_tau is None:
            s.u_tau = u_out
            print("    Normalizing profiles with u_tau,out (pass --Re_tau to override)")


def _axes(figsize, title, rows=1, cols=1, **spacing):
    """A figure with a title and rows x cols axes, as a flat list."""
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(rows, cols, **spacing)
    fig.suptitle(title, fontsize=12)
    return fig, [fig.add_subplot(gs[r, c]) for r in range(rows) for c in range(cols)]


def _mark_tips(s, *axes, vertical=None):
    """Dashed line at the canopy height: across z+ axes, or along a physical z axis."""
    if s.h is None:
        return
    style = dict(color='gray', linestyle='--', linewidth=1, alpha=0.8)
    for ax in axes:
        ax.axvline(s.h * s.u_tau / s.nu, **style)
    if vertical is not None:
        vertical.axhline(s.h, **style)


def make_profile_figures(s, ref):
    """Yields (figure, file tag)."""
    fig, (outer, inner) = _axes((12, 5), 'Mean Velocity Profile', 1, 2, hspace=0.3, wspace=0.3)
    plot_mean_velocity(s.z, s.U, s.u_tau, s.nu, outer, inner, ref=ref)
    _mark_tips(s, inner, vertical=outer)
    yield fig, 'velocity'

    fig, (ax,) = _axes((8, 6), 'RMS Velocity Fluctuations')
    plot_reynolds_stresses_normal(s.z, s.uu, s.vv, s.ww, s.u_tau, s.nu, ax, ref=ref)
    _mark_tips(s, ax)
    yield fig, 'normal_stresses'

    fig, (shear, grad) = _axes((10, 5), 'Shear Stress and Mean Velocity Gradient', 1, 2,
                               hspace=0.3, wspace=0.4)
    plot_shear_vorticity(s.z, s.uw, s.dUdz, s.u_tau, s.nu, shear, grad, ref=ref, delta=s.delta)
    _mark_tips(s, shear, grad)
    yield fig, 'shear_vorticity'

    fig, (ax,) = _axes((6, 6), 'Total Stress Decomposition')
    plot_total_stress_decomposition(s.z, s.uw, s.dUdz, s.u_tau, s.nu, ax,
                                    delta=s.delta, open_channel=s.open)
    _mark_tips(s, ax)
    yield fig, 'total_stress'


def make_spectra_figures(s):
    """One figure per stored plane. Yields nothing for a file without spectra."""
    if s.kx is None:
        return
    KX, KY = np.meshgrid(s.kx, s.ky, indexing='ij')
    premultiplied = [KX * KY * E for E in s.E]
    if 'spectra_z' in s.data.files:
        planes = [([E[i] for E in premultiplied], f'$z = {z:.3f}$', f'spectra_2d_z{z:.3f}')
                  for i, z in enumerate(s.data['spectra_z'])]
    else:                               # the two near-wall planes of a closed channel
        where = '$z^+ \\approx 15$'
        if 'z_plus_target' in s.data.files:     # the key holds the INDEX of the plane
            z = s.data['z_c'][int(s.data['z_plus_target']) - 1]
            where = f'$z^+ = {z * s.u_tau / s.nu:.1f}$'
        planes = [(premultiplied, where, 'spectra_2d')]
    for E, where, tag in planes:
        if min(q.max() for q in E[:3]) <= 0:
            print(f"  (no fluctuations at {where}: spectra skipped)")
            continue
        fig, axes = _axes((12, 10), f'2D Premultiplied Spectra at {where}', 2, 2,
                          hspace=0.35, wspace=0.35)
        plot_2d_spectra_wavelength(s.kx, s.ky, *E, *axes, s.u_tau, s.nu)
        yield fig, tag


def make_extra_figures(s):
    """Skewness and canopy drag, for the final statistics files that have them."""
    data = s.data
    if 'uuu_mean' in data.files:
        fig, (ax,) = _axes((6, 6), 'Velocity Skewness')
        for q, var, style, label in (('uuu', s.uu, 'k-', '$S_u$'), ('www', s.ww, 'C3-', '$S_w$')):
            with np.errstate(divide='ignore', invalid='ignore'):
                skewness = data[f'{q}_mean'][s.shown] / np.maximum(var, 1e-300) ** 1.5
            ax.plot(skewness, s.z, style, lw=2.2, label=label)
        ax.axvline(0, color='gray', lw=0.8)
        _mark_tips(s, vertical=ax)
        ax.set_xlabel('skewness')
        ax.set_ylabel('$z$')
        ax.legend()
        ax.grid(alpha=0.3)
        yield fig, 'skewness'
    if 'fx_profile_mean' in data.files and np.abs(data['fx_profile_mean']).max() > 0:
        area = float(data['Lx']) * float(data['Ly'])
        fig, (ax,) = _axes((6, 6), 'Canopy Drag Profile')
        ax.plot((-data['fx_profile_mean'] / (area * data['dz_f']))[s.shown], s.z, 'k-', lw=2.2)
        _mark_tips(s, vertical=ax)
        if s.h is not None:
            ax.set_ylim(0, 1.6 * s.h)
        ax.set_xlabel(r'$-\langle f_x \rangle$ (drag density)')
        ax.set_ylabel('$z$')
        ax.grid(alpha=0.3)
        yield fig, 'canopy_drag_profile'


def main():
    args = parse_args()
    config = None
    if args.config is not None:
        with open(args.config) as f:
            config = yaml.safe_load(f) or {}
    ref = load_reference(args.reference) if args.reference else None

    print(f"Loading statistics from: {args.stats_file}")
    s = load_statistics(args, config)
    s.h = args.canopy_height
    set_geometry(s, args, config)
    s.shown = np.ones(len(s.z), dtype=bool)
    half = not s.open and not args.full_channel
    if half:
        fold_about_centreline(s)
    s.dUdz, s.dUdz_bottom, s.dUdz_top = compute_dUdz(s.U, s.z, s.Lz, open_channel=s.open)
    if half:
        keep_lower_half(s)
    choose_viscosity(s, args, config)
    choose_friction_velocity(s, args)

    figures = [*make_profile_figures(s, ref), *make_spectra_figures(s)]
    if not args.checkpoint:
        figures += make_extra_figures(s)
    prefix = args.output or os.path.splitext(args.stats_file)[0] + '_plots'
    print()
    for fmt in ('pdf', 'png') if args.format == 'both' else (args.format,):
        for fig, tag in figures:
            path = f"{prefix}_{tag}.{fmt}"
            fig.savefig(path, dpi=args.dpi if fmt == 'png' else None, bbox_inches='tight')
            print(f"  Saved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
