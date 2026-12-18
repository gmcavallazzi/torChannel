import os

import numpy as np
import torch


def _numpy(t):
    return t.detach().cpu().numpy()


class TurbulenceStats:
    """
    Class for computing and accumulating turbulence statistics on-the-fly.

    Computes:
    - U(z): mean velocity profile
    - u'u'(z), v'v'(z), w'w'(z), u'w'(z): Reynolds stresses
    - 2D energy spectra at z+ = z_plus_target: E(kx,ky) for uu, vv, ww, uw
      (premultiplication by kx*ky is done during plotting)

    Note: dU/dz is computed in post-processing from U(z) for better accuracy.

    Uses hybrid accumulation: accumulates sums, divides by n_samples at end.
    """

    # Stresses about the INSTANTANEOUS plane mean U(z,t), third moments for the
    # skewness, and the canopy drag profile.
    STRESSES = ('uu_sum', 'vv_sum', 'ww_sum', 'uw_sum')
    MOMENTS = ('uuu_sum', 'www_sum', 'fx_profile_sum')
    # A Reynolds stress is about the TIME mean <U>(z), and the two differ by the
    # variance of the plane mean (the cross term vanishes on averaging over x,y):
    #
    #   <(u - <U>)^2> = <(u - U(t))^2> + <(U(t) - <U>)^2>
    #
    # Dropping the second term biases u'u' LOW. It is invisible in w'w' and <u'w'>,
    # because continuity and periodicity pin the plane mean of w to zero, so the
    # error looks like numerical dissipation. W and UW are kept for the case where W
    # is NOT zero: wall blowing or suction (control.py).
    PLANE_MEANS = ('V_sum', 'W_sum', 'Usq_sum', 'Vsq_sum', 'Wsq_sum', 'UW_sum')
    PROFILES = ('U_sum',) + STRESSES + MOMENTS + PLANE_MEANS
    SPECTRA = ('E_uu_2d_sum', 'E_vv_2d_sum', 'E_ww_2d_sum', 'E_uw_2d_sum')

    def _zero(self, names, *shape):
        for name in names:
            setattr(self, name, torch.zeros(*shape, device=self.device, dtype=torch.float64))

    def __init__(self, nx, ny, nz, Lx, Ly, Lz, z_c, z_f, dz_c, dz_f,
                 dx, dy, nu, Re_tau_target, z_plus_target=15.0, device='cpu',
                 spectra_z=None, top_wall_bc_type='dirichlet', delta=None):
        """
        Initialize statistics accumulator.

        Args:
            nx, ny, nz: Grid dimensions
            Lx, Ly, Lz: Domain sizes
            z_c, z_f: Cell centers and faces in z-direction
            dz_c, dz_f: Grid spacings in z
            dx, dy: Grid spacings in x, y
            nu: Kinematic viscosity
            Re_tau_target: Target friction Reynolds number (for z+ calculation)
            z_plus_target: Target height in wall units for 2D spectra
                (legacy two-wall mode; ignored when spectra_z is given)
            device: 'cpu' or 'cuda'
            spectra_z: optional list of PHYSICAL heights for the 2D-spectra
                planes (e.g. [0.125, 0.25, 0.75] for a canopy run); each plane
                gets its own spectra, no wall-mirroring
            top_wall_bc_type: 'dirichlet' (closed channel, two no-slip walls) or
                'neumann' (open channel: free-slip/symmetry top, ONE wall).
                Controls whether u_tau averages both walls -- on an open channel
                the "top wall" value is the free-surface velocity, and averaging
                it in inflates u_tau by a large factor.
            delta: outer length scale for Re_tau and z+. Defaults to Lz/2 for a
                closed channel and Lz for an open one. Canopy runs should pass
                Lz - h explicitly (Monti et al. 2022 convention).
        """
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        self.z_c = z_c
        self.z_f = z_f
        self.dz_c = dz_c
        self.dz_f = dz_f
        self.dx = dx
        self.dy = dy
        self.nu = nu
        self.device = device

        # Compute target u_tau and find z+ grid indices.
        # delta is BC-dependent: Lz/2 for a closed channel (two walls), Lz for an
        # open channel (one wall + free-slip top). Previously hard-coded to Lz/2,
        # which put every z+ on an open channel out by a factor of two.
        self.top_wall_bc_type = top_wall_bc_type
        if delta is None:
            delta = Lz if top_wall_bc_type == 'neumann' else Lz / 2.0
        self.delta = delta
        self.u_tau_target = Re_tau_target * nu / delta

        # Find grid indices closest to z_plus_target from each wall
        # Bottom wall: z = 0, find z_c closest to z_plus_target * nu / u_tau_target
        # Top wall: z = Lz, find z_c closest to Lz - z_plus_target * nu / u_tau_target
        z_target_phys = z_plus_target * nu / self.u_tau_target

        # Interior z_c points (excluding ghost cells)
        z_c_interior = z_c[1:nz+1]

        # Find index for bottom wall (closest to z_target_phys)
        idx_bot = torch.argmin(torch.abs(z_c_interior - z_target_phys)).item()
        self.k_bot = idx_bot + 1  # Offset by 1 for ghost cell

        # Find index for top wall (closest to Lz - z_target_phys)
        idx_top = torch.argmin(torch.abs(z_c_interior - (Lz - z_target_phys))).item()
        self.k_top = idx_top + 1  # Offset by 1 for ghost cell

        print("\nStatistics initialization:", flush=True)
        print(f"  Target z+ = {z_plus_target:.1f}", flush=True)
        print(f"  Bottom wall: z_c[{self.k_bot}] = {z_c[self.k_bot]:.6f}, z+ = {z_c[self.k_bot] * self.u_tau_target / nu:.1f}", flush=True)
        print(f"  Top wall: z_c[{self.k_top}] = {z_c[self.k_top]:.6f}, z+ = {(Lz - z_c[self.k_top]) * self.u_tau_target / nu:.1f}", flush=True)

        # Running sums, divided by the number of samples at the end.
        self.n_samples = 0
        self._zero(self.PROFILES, nz)

        # <u'w'> exactly as the solver transports it: at the x-face/z-FACE node of
        # the discrete d(wu)/dz. Only this one closes the total-stress balance on a
        # coarse grid; uw_sum, co-located at the cell centre, differs by O(dz^2) near
        # the wall (0.9% of tau_w at dz+ = 1.1, 0.04% on a DNS grid). It has its own
        # sample count so that states written before it existed can be resumed.
        self._zero(('uw_face_sum',), nz + 1)
        self.n_face_samples = 0

        # 2D spectra: one per requested height, or one for the two z+ wall planes.
        self.spectra_z = list(spectra_z) if spectra_z is not None else None
        planes = ()
        if self.spectra_z is not None:
            self.spectra_k = [int(torch.argmin(torch.abs(z_c_interior - zq)).item())
                              for zq in self.spectra_z]
            self.spectra_z_actual = [float(z_c_interior[k]) for k in self.spectra_k]
            planes = (len(self.spectra_k),)
            print("  2D spectra planes at z = " +
                  ", ".join(f"{z:.4f}" for z in self.spectra_z_actual), flush=True)
        self._zero(self.SPECTRA, *planes, nx//2, ny//2)

        # Wavenumber arrays for 2D spectra (for plotting/saving)
        # dx, dy are already grid spacings (Lx/nx, Ly/ny)
        self.kx = 2 * np.pi * np.fft.rfftfreq(nx, d=dx)[1:]  # Skip DC component
        self.ky = 2 * np.pi * np.fft.rfftfreq(ny, d=dy)[1:]

    def _plane_spectra(self, u_pl, v_pl, w_pl):
        """2D spectra E_uu, E_vv, E_ww, E_uw of one (nx, ny) plane, unfolded.

        In real and imaginary parts: pointwise operations on complex tensors are
        runtime-compiled (NVRTC) kernels, which fail on GPUs that NVRTC does not
        know (GB10, sm_121).
        """
        (ur, ui), (vr, vi), (wr, wi) = (
            (f.real, f.imag) for f in map(torch.fft.rfft2, (u_pl, v_pl, w_pl)))
        norm = (self.nx * self.ny) ** 2
        return ((ur * ur + ui * ui) / norm, (vr * vr + vi * vi) / norm,
                (wr * wr + wi * wi) / norm, (ur * wr + ui * wi) / norm)

    def _fold(self, E):
        """E(kx) + E(-kx) for kx > 0, without the mean; (nx/2, ny/2)."""
        nkx, nky = self.nx // 2, self.ny // 2
        negative = torch.flip(E[self.nx-nkx:self.nx, 1:nky+1], dims=[0])
        return (E[1:nkx+1, 1:nky+1] + negative)[:nkx, :nky]

    def _accumulate_spectra(self, u, v, w):
        """Add the spectra of the chosen planes of the fluctuations u, v, w."""
        if self.spectra_z is not None:
            for i, k in enumerate(self.spectra_k):
                for name, E in zip(self.SPECTRA, self._plane_spectra(u[:, :, k], v[:, :, k], w[:, :, k])):
                    getattr(self, name)[i] += self._fold(E)
            return
        # Closed channel: the two planes at the target z+, averaged. At the top wall z
        # points into the wall, so w changes sign there (it matters for E_uw).
        b, t = self.k_bot - 1, self.k_top - 1
        bottom = self._plane_spectra(u[:, :, b], v[:, :, b], w[:, :, b])
        top = self._plane_spectra(u[:, :, t], v[:, :, t], -w[:, :, t])
        for name, E_b, E_t in zip(self.SPECTRA, bottom, top):
            getattr(self, name).add_(self._fold(0.5 * (E_b + E_t)))

    def accumulate_statistics(self, u, v, w, u_tau_current, fx_profile=None):
        """
        Accumulate statistics from one snapshot.

        Args:
            u, v, w: Velocity fields (staggered grid, including ghost cells)
            u_tau_current: Current friction velocity (for diagnostics)
            fx_profile: optional (nz,) tensor with the instantaneous canopy
                streamwise force per wall-normal level (from the IBM)
        """
        A = torch.float64
        nx, ny, nz = self.nx, self.ny, self.nz
        mean = lambda f: torch.mean(f, dim=(0, 1))
        fluct = lambda f: f - f.mean(dim=(0, 1), keepdim=True)

        # Reduce over x,y in the dtype of the field, THEN widen the (nz,) result.
        # Passing dtype=float64 to the reduction would upcast the whole 3-D operand
        # first (~500 MB at production size), and so would subtracting a float64 mean.
        # The tree reduction is accurate to ~1e-7 in float32, far below the sampling
        # noise, and the sums over the samples are float64.

        u_int = u[0:nx+1, 1:ny+1, 1:nz+1]       # x-faces, u_int[0] == u_int[nx]
        v_int = v[1:nx+1, 0:ny+1, 1:nz+1]       # y-faces
        w_int = w[1:nx+1, 1:ny+1, 0:nz+1]       # z-faces, walls included

        # Plane means, and their second moments for the unsteadiness correction.
        u_c = 0.5 * (u_int[:-1] + u_int[1:])
        w_c = 0.5 * (w_int[:, :, :-1] + w_int[:, :, 1:])
        U, V, W = mean(u_c), mean(0.5 * (v_int[:, :-1] + v_int[:, 1:])), mean(w_c)
        U64, V64, W64 = U.to(A), V.to(A), W.to(A)
        self.U_sum += U64
        self.V_sum += V64
        self.W_sum += W64
        self.Usq_sum += U64 * U64
        self.Vsq_sum += V64 * V64
        self.Wsq_sum += W64 * W64
        self.UW_sum += U64 * W64

        # Variances AT THE NODE OF EACH COMPONENT, not at the cell centre. The 2-point
        # average to the centre is a low-pass filter, cos(k*d/2), that removes variance
        # in proportion to the spacing in that component's staggered direction: at
        # Re_tau = 180, u' -0.93%, v' -0.85%, w' -0.11%, which looks just like poor
        # wall-parallel resolution. u and v are already at the cell centre in z, the
        # only direction a profile cares about. w'w' is formed at the z-faces and the
        # smooth PROFILE is interpolated: O(dz^2), and no variance is lost.
        u_f = fluct(u_int[1:])
        v_f = fluct(v_int[:, 1:])
        w_f = fluct(w_int)
        to_centre = lambda q: 0.5 * (q[:-1] + q[1:])
        self.uu_sum += mean(u_f ** 2).to(A)
        self.vv_sum += mean(v_f ** 2).to(A)
        self.ww_sum += to_centre(mean(w_f * w_f).to(A))
        self.uuu_sum += mean(u_f ** 3).to(A)
        self.www_sum += to_centre(mean(w_f ** 3).to(A))

        # <u'w'> needs the two components co-located whatever we do, and does not
        # depend on where: cell centres and edges agree to 0.00% on a DNS field.
        w_c = w_c - W.view(1, 1, -1)
        self.uw_sum += mean((u_c - U.view(1, 1, -1)) * w_c).to(A)
        # At the edge where the solver forms d(wu)/dz. The plane mean of w is zero
        # (blowing and suction have no net flux), so no correction is needed.
        u_e = u[1:nx+1, 1:ny+1]                 # x-faces, with z ghosts
        u_e = 0.5 * (u_e[:, :, :-1] + u_e[:, :, 1:])
        w_e = 0.5 * (w_int + w_int.roll(-1, 0))
        self.uw_face_sum += mean(u_e * fluct(w_e)).to(A)
        self.n_face_samples += 1

        if fx_profile is not None:
            self.fx_profile_sum += fx_profile

        # Also from the unfiltered nodes: the average would multiply E_uu(kx) by
        # cos^2(kx*dx/2), zero at the cutoff, i.e. fake a high-wavenumber roll-off.
        # w stays at the cell centre (the filter is inert at dz+ < 1), level with u.
        self._accumulate_spectra(u_f, v_f, w_c)
        self.n_samples += 1

    def finalize_statistics(self):
        """
        Finalize statistics by dividing accumulated sums by n_samples.

        Returns:
            Dictionary of computed statistics (all on CPU as numpy arrays)
        """
        if self.n_samples == 0:
            raise RuntimeError("No samples accumulated - cannot finalize statistics")

        print(f"\nFinalizing statistics from {self.n_samples} samples...", flush=True)

        n = self.n_samples
        mean = {name[:-len('_sum')]: getattr(self, name) / n
                for name in self.PROFILES + self.SPECTRA}

        # Restore the plane-mean unsteadiness (see PLANE_MEANS). Clamped at zero: with
        # few samples, round-off can make these variances marginally negative.
        stress = {
            'uu': mean['uu'] + torch.clamp(mean['Usq'] - mean['U'] ** 2, min=0.0),
            'vv': mean['vv'] + torch.clamp(mean['Vsq'] - mean['V'] ** 2, min=0.0),
            'ww': mean['ww'] + torch.clamp(mean['Wsq'] - mean['W'] ** 2, min=0.0),
            'uw': mean['uw'] + (mean['UW'] - mean['U'] * mean['W']),
        }

        # Report the size of the correction: worth knowing whether it is 0.1% or 5%.
        k = int(torch.argmax(mean['uu']))
        peak = float(mean['uu'][k])
        if peak > 0:
            rel = 100.0 * (float(stress['uu'][k]) / peak - 1.0)
            print(f"  plane-mean unsteadiness adds {rel:+.2f}% to peak u'u' "
                  f"({rel / 2:+.2f}% on u'_rms)", flush=True)

        # Compute u_tau from velocity gradient at wall
        # At the wall: tau_wall = nu * dU/dz|_wall = u_tau^2
        # Simple approach: use first interior point distance from wall

        # Distance from each wall to its first interior cell center. These are
        # only equal on a symmetric grid -- with 'bottom' or 'double' stretching
        # they differ by orders of magnitude, so each wall uses its own spacing.
        # (z_c[0] is the ghost cell, so z_c[1] is the first interior centre.)
        dz_bot = float(self.z_c[1])
        dUdz_bot = float(mean['U'][0]) / dz_bot

        if self.top_wall_bc_type == 'neumann':
            # Open channel: there is no top wall. U_mean[-1] is the free-surface
            # velocity, and averaging it in as if it were a near-wall value
            # inflates u_tau enormously (a factor ~7 on the Re_tau=180 case).
            dUdz_wall = dUdz_bot
        else:
            # Closed channel: average the two no-slip walls.
            dz_top = float(self.Lz - self.z_c[-2])
            dUdz_top = float(mean['U'][-1]) / dz_top
            dUdz_wall = 0.5 * (dUdz_bot + dUdz_top)

        # Compute u_tau from wall shear stress: tau_wall = nu * dU/dz|_wall = u_tau^2
        u_tau_computed = float(np.sqrt(self.nu * dUdz_wall))

        stats = {
            'n_samples': n,
            **self._geometry(),
            'Lx': self.Lx,
            'Ly': self.Ly,
            'U_mean': _numpy(mean['U']),
            **{f'{q}_mean': _numpy(f) for q, f in stress.items()},
            **{f'{q}_mean': _numpy(mean[q]) for q in ('uuu', 'www', 'fx_profile')},
            'kx': self.kx[:self.nx//2],
            'ky': self.ky[:self.ny//2],
            **{q: _numpy(mean[q]) for q in ('E_uu_2d', 'E_vv_2d', 'E_ww_2d', 'E_uw_2d')},
            'Re_tau_target': self.u_tau_target * self.delta / self.nu,
            'Re': 1.0 / self.nu,
            'u_tau': u_tau_computed     # from the mean velocity gradient at the wall
        }
        if self.n_face_samples > 0:
            stats['uw_face_mean'] = _numpy(self.uw_face_sum / self.n_face_samples)
            stats['n_face_samples'] = self.n_face_samples
        if self.spectra_z is not None:
            stats['spectra_z'] = np.asarray(self.spectra_z_actual)
        else:
            stats['z_plus_target'] = self.k_bot  # legacy reference

        return stats

    def save_statistics(self, filepath):
        """
        Save finalized statistics to NPZ file.

        Args:
            filepath: Path to save NPZ file
        """
        stats = self.finalize_statistics()
        np.savez_compressed(filepath, **stats)
        print(f"\nStatistics saved to: {filepath}", flush=True)

    def _geometry(self):
        """Grid, outer scale and viscosity travel WITH the statistics: they cannot be
        recovered from the profiles (Lz on a stretched grid, delta without the top
        boundary condition)."""
        return {'z_c': _numpy(self.z_c[1:self.nz+1]), 'dz_f': _numpy(self.dz_f),
                'Lz': self.Lz, 'delta': self.delta,
                'top_wall_bc_type': self.top_wall_bc_type, 'nu': self.nu}

    def save_state(self, filepath):
        """
        Save the current accumulator state (running sums + n_samples) to NPZ file.
        This allows restarting statistics accumulation from a checkpoint.

        Args:
            filepath: Path to save state file (e.g., 'stats_state.npz')
        """
        state = {
            'n_samples': self.n_samples,
            'n_face_samples': self.n_face_samples,
            'nx': self.nx, 'ny': self.ny, 'nz': self.nz,    # checked on load
            **self._geometry(),
            **{name: _numpy(getattr(self, name))
               for name in self.PROFILES + self.SPECTRA + ('uw_face_sum',)},
        }
        if self.spectra_z is not None:
            state['spectra_z'] = np.asarray(self.spectra_z_actual)

        np.savez_compressed(filepath, **state)
        print(f"\nStatistics state saved: {self.n_samples} samples accumulated -> {filepath}", flush=True)

    def load_state(self, filepath):
        """
        Load accumulator state from a previously saved checkpoint.
        Restores all running sums and n_samples to continue accumulation.

        Args:
            filepath: Path to state file (e.g., 'stats_state.npz')
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Statistics state file not found: {filepath}")

        print(f"\nLoading statistics state from: {filepath}", flush=True)
        data = np.load(filepath)

        # Validate grid dimensions match
        if data['nx'] != self.nx or data['ny'] != self.ny or data['nz'] != self.nz:
            raise ValueError(
                f"Grid dimension mismatch! State file has (nx={data['nx']}, ny={data['ny']}, nz={data['nz']}) "
                f"but current simulation has (nx={self.nx}, ny={self.ny}, nz={self.nz})"
            )

        # Restore n_samples
        self.n_samples = int(data['n_samples'])

        if data['E_uu_2d_sum'].shape != tuple(self.E_uu_2d_sum.shape):
            raise ValueError(
                f"Spectra accumulator shape mismatch (state {data['E_uu_2d_sum'].shape} vs "
                f"current {tuple(self.E_uu_2d_sum.shape)}): the spectra_z configuration "
                f"changed between runs — start fresh statistics or restore the old config")
        for name in self.PROFILES + self.SPECTRA:
            if name in data.files:
                setattr(self, name, torch.tensor(data[name], device=self.device))
            elif name in self.MOMENTS + self.PLANE_MEANS:       # added later
                print(f"  (old state file: {name} missing, restarting that sum from zero)", flush=True)
            else:
                raise KeyError(f"{filepath} has no {name}: not a statistics state file")

        if 'uw_face_sum' in data.files:
            self.uw_face_sum = torch.tensor(data['uw_face_sum'], device=self.device)
            self.n_face_samples = int(data['n_face_samples'])
        elif self.n_samples > 0:
            print("  (old state file: face-based <u'w'> starts now, with its own sample count)",
                  flush=True)

        # A state file written before the plane-mean correction existed carries
        # stresses about the instantaneous mean. Resuming from it would blend two
        # different definitions -- the restored samples missing the correction,
        # the new ones carrying it -- and the result would be neither. Say so.
        if 'Usq_sum' not in data.files and self.n_samples > 0:
            print("  WARNING: this state predates the plane-mean-unsteadiness correction.\n"
                  "           u'u' and v'v' in the restored samples are biased low and the\n"
                  "           correction cannot be reconstructed from them. Continuing will\n"
                  "           mix two definitions -- start fresh statistics instead.",
                  flush=True)

        print(f"  Restored state with {self.n_samples} accumulated samples", flush=True)
