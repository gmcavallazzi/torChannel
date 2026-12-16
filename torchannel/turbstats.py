import os
import torch
import numpy as np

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

        print(f"\nStatistics initialization:", flush=True)
        print(f"  Target z+ = {z_plus_target:.1f}", flush=True)
        print(f"  Bottom wall: z_c[{self.k_bot}] = {z_c[self.k_bot]:.6f}, z+ = {z_c[self.k_bot] * self.u_tau_target / nu:.1f}", flush=True)
        print(f"  Top wall: z_c[{self.k_top}] = {z_c[self.k_top]:.6f}, z+ = {(Lz - z_c[self.k_top]) * self.u_tau_target / nu:.1f}", flush=True)

        # Sample counter
        self.n_samples = 0

        # Initialize accumulators for 1D profiles (over z)
        # All profiles are on interior points (nz points)
        self.U_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.uu_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.vv_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.ww_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.uw_sum = torch.zeros(nz, device=device, dtype=torch.float64)

        # PLANE-MEAN UNSTEADINESS. The stresses above are accumulated about the
        # INSTANTANEOUS plane mean U(z,t), but a Reynolds stress is defined about
        # the TIME mean <U>(z). The two differ by exactly the variance of the
        # plane mean, because the cross term vanishes on averaging over x,y:
        #
        #   <(u - <U>)^2> = <(u - U(t))^2> + <(U(t) - <U>)^2>
        #
        # Dropping the second term biases u'u' LOW. It is invisible in w'w' and
        # <u'w'>, because continuity plus periodicity pin the plane mean of w to
        # zero identically (verified: |W(z)| < 4e-16) -- which is precisely why
        # the error showed up as a u'_rms deficit with the shear stress intact,
        # and looked like numerical dissipation.
        #
        # These are (nz,) each, so capturing them costs nothing. W and the UW
        # covariance are kept for the cases where W is NOT zero: wall blowing or
        # suction (control.py) breaks that guarantee.
        self.Usq_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.Vsq_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.Wsq_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.UW_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.V_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.W_sum = torch.zeros(nz, device=device, dtype=torch.float64)


        # <u'w'> exactly as the solver transports it: at the x-face/z-FACE node of
        # the discrete d(wu)/dz. Only this one closes the total-stress balance on a
        # coarse grid; uw_sum, co-located at the cell centre, differs by O(dz^2) near
        # the wall (0.9% of tau_w at dz+ = 1.1, 0.04% on a DNS grid). It has its own
        # sample count so that states written before it existed can be resumed.
        self.uw_face_sum = torch.zeros(nz + 1, device=device, dtype=torch.float64)
        self.n_face_samples = 0

        # Third central moments (skewness) and canopy drag profile accumulators
        self.uuu_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.www_sum = torch.zeros(nz, device=device, dtype=torch.float64)
        self.fx_profile_sum = torch.zeros(nz, device=device, dtype=torch.float64)

        # Initialize accumulators for 2D energy spectra
        # Multi-plane mode (canopy): one spectrum per requested physical height.
        # Legacy mode: single spectrum averaged between the two z+ wall planes.
        self.spectra_z = list(spectra_z) if spectra_z is not None else None
        if self.spectra_z is not None:
            z_c_interior = z_c[1:nz+1]
            self.spectra_k = [int(torch.argmin(torch.abs(z_c_interior - zq)).item())
                              for zq in self.spectra_z]
            self.spectra_z_actual = [float(z_c_interior[k]) for k in self.spectra_k]
            n_pl = len(self.spectra_k)
            print(f"  2D spectra planes at z = " +
                  ", ".join(f"{z:.4f}" for z in self.spectra_z_actual), flush=True)
            self.E_uu_2d_sum = torch.zeros(n_pl, nx//2, ny//2, device=device, dtype=torch.float64)
            self.E_vv_2d_sum = torch.zeros(n_pl, nx//2, ny//2, device=device, dtype=torch.float64)
            self.E_ww_2d_sum = torch.zeros(n_pl, nx//2, ny//2, device=device, dtype=torch.float64)
            self.E_uw_2d_sum = torch.zeros(n_pl, nx//2, ny//2, device=device, dtype=torch.float64)
        else:
            self.E_uu_2d_sum = torch.zeros(nx//2, ny//2, device=device, dtype=torch.float64)
            self.E_vv_2d_sum = torch.zeros(nx//2, ny//2, device=device, dtype=torch.float64)
            self.E_ww_2d_sum = torch.zeros(nx//2, ny//2, device=device, dtype=torch.float64)
            self.E_uw_2d_sum = torch.zeros(nx//2, ny//2, device=device, dtype=torch.float64)

        # Wavenumber arrays for 2D spectra (for plotting/saving)
        # dx, dy are already grid spacings (Lx/nx, Ly/ny)
        self.kx = 2 * np.pi * np.fft.rfftfreq(nx, d=dx)[1:]  # Skip DC component
        self.ky = 2 * np.pi * np.fft.rfftfreq(ny, d=dy)[1:]

    def _plane_spectra(self, u_pl, v_pl, w_pl):
        """Folded 2D spectra (E_uu, E_vv, E_ww, E_uw) of one (nx, ny) plane."""
        u_fft = torch.fft.rfft2(u_pl)
        v_fft = torch.fft.rfft2(v_pl)
        w_fft = torch.fft.rfft2(w_pl)
        norm = (self.nx * self.ny) ** 2
        # real/imag arithmetic (complex pointwise ops trigger nvrtc jiterator
        # kernels that fail on the GB10 architecture)
        ur, ui = u_fft.real, u_fft.imag
        vr, vi = v_fft.real, v_fft.imag
        wr, wi = w_fft.real, w_fft.imag
        E_uu = (ur * ur + ui * ui) / norm
        E_vv = (vr * vr + vi * vi) / norm
        E_ww = (wr * wr + wi * wi) / norm
        E_uw = (ur * wr + ui * wi) / norm

        nkx, nky = self.nx // 2, self.ny // 2

        def fold(E):
            E_pos = E[1:nkx+1, 1:nky+1]
            E_neg = torch.flip(E[self.nx-nkx:self.nx, 1:nky+1], dims=[0])
            return (E_pos + E_neg)[:nkx, :nky]

        return fold(E_uu), fold(E_vv), fold(E_ww), fold(E_uw)

    def accumulate_statistics(self, u, v, w, u_tau_current, fx_profile=None):
        """
        Accumulate statistics from one snapshot.

        Args:
            u, v, w: Velocity fields (staggered grid, including ghost cells)
            u_tau_current: Current friction velocity (for diagnostics)
            fx_profile: optional (nz,) tensor with the instantaneous canopy
                streamwise force per wall-normal level (from the IBM)
        """
        # Extract interior points
        # u: shape (nx+1, ny+2, nz+2) -> interior: (nx+1, ny, nz) at [0:nx+1, 1:ny+1, 1:nz+1]
        # v: shape (nx+2, ny+1, nz+2) -> interior: (nx, ny+1, nz) at [1:nx+1, 0:ny+1, 1:nz+1]
        # w: shape (nx+2, ny+2, nz+1) -> interior: (nx, ny, nz+1) at [1:nx+1, 1:ny+1, 0:nz+1]

        u_int = u[0:self.nx+1, 1:self.ny+1, 1:self.nz+1]  # (nx+1, ny, nz)
        v_int = v[1:self.nx+1, 0:self.ny+1, 1:self.nz+1]  # (nx, ny+1, nz)
        w_int = w[1:self.nx+1, 1:self.ny+1, 0:self.nz+1]  # (nx, ny, nz+1)

        # Compute mean velocity profile U(z) by averaging over x,y
        # Average u at cell centers by interpolating in x
        # The plane mean is reduced with a float64 accumulator (exact, and only
        # (nz,) wide), but is cast BACK to the field dtype before forming the
        # fluctuations. Subtracting a float64 mean from a float32 field would
        # promote u_fluct to float64 and materialise a full-size temporary --
        # the very allocation reduced precision is meant to avoid. On a float64
        # field both steps are no-ops.
        u_cell_center = 0.5 * (u_int[:-1, :, :] + u_int[1:, :, :])  # (nx, ny, nz)
        U = torch.mean(u_cell_center, dim=(0, 1))  # (nz,), field dtype
        self.U_sum += U.to(torch.float64)

        # Compute fluctuations u'(x,y,z) = u(x,y,z) - U(z)
        # Broadcast U(z) to (nx, ny, nz)
        u_fluct = u_cell_center - U.view(1, 1, -1)  # (nx, ny, nz)

        # For v and w, compute fluctuations similarly
        # v is already at cell centers in x,z, interpolate in y
        v_cell_center = 0.5 * (v_int[:, :-1, :] + v_int[:, 1:, :])  # (nx, ny, nz)
        V = torch.mean(v_cell_center, dim=(0, 1))
        v_fluct = v_cell_center - V.view(1, 1, -1)

        # w is at cell faces in z, interpolate to cell centers
        w_cell_center = 0.5 * (w_int[:, :, :-1] + w_int[:, :, 1:])  # (nx, ny, nz)
        W = torch.mean(w_cell_center, dim=(0, 1))
        w_fluct = w_cell_center - W.view(1, 1, -1)

        # Compute Reynolds stresses by averaging over x,y
        # Reduce over x,y in the field's dtype, then widen the (nz,) result for
        # accumulation. Passing dtype=torch.float64 to the reduction instead
        # would upcast the full 3-D operand first (measured), costing ~500 MB of
        # transient float64 at production resolution -- enough to OOM a run that
        # otherwise fits. The x-y tree reduction is accurate to ~1e-7 relative in
        # float32, far below the sampling noise on these statistics, and the
        # accumulation across thousands of samples is then exact in float64.
        A = torch.float64

        # NORMAL STRESSES ARE TAKEN AT EACH COMPONENT'S OWN NODE, NOT AT THE
        # CELL CENTRE. The 2-point average that moves a staggered velocity to the
        # cell centre is a low-pass filter with transfer function cos(k*d/2), so
        # it removes variance in proportion to the spacing in THAT component's
        # staggered direction. On this grid that is dx+ = 11.8 for u, dy+ = 5.9
        # for v and dz+ = 0.37 for w -- so it silently damps u' and v' while
        # leaving w' alone, which is indistinguishable from wall-parallel
        # under-resolution. Measured on a Re_tau=180 field, band 20 < z+ < 150:
        # u' -0.93%, v' -0.85%, w' -0.11%.
        #
        # No interpolation is needed for u'u' or v'v': u sits at (x-face,
        # y-centre, z-CENTRE) and v at (x-centre, y-face, z-CENTRE), so both are
        # ALREADY at the cell centre in z, which is the only direction a profile
        # cares about. Averaging in x or y moved them sideways within a
        # homogeneous plane and bought nothing but the filter.
        u_node = u_int[1:, :, :]            # nx distinct x-faces (u_int[0] == u_int[nx])
        v_node = v_int[:, 1:, :]            # ny distinct y-faces
        uu = torch.mean((u_node - u_node.mean(dim=(0, 1), keepdim=True)) ** 2,
                        dim=(0, 1)).to(A)
        vv = torch.mean((v_node - v_node.mean(dim=(0, 1), keepdim=True)) ** 2,
                        dim=(0, 1)).to(A)

        # w'w' is formed at the z-FACES where w lives, then the resulting smooth
        # PROFILE is interpolated to cell centres. Interpolating the statistic is
        # O(dz^2) accurate and removes no variance; interpolating the field first
        # would filter it. z_c[k] is the midpoint of z_f[k-1], z_f[k] by
        # construction, so the profile interpolation is a plain 2-point average.
        w_face_fluct = w_int - w_int.mean(dim=(0, 1), keepdim=True)
        ww_face = torch.mean(w_face_fluct * w_face_fluct, dim=(0, 1)).to(A)  # (nz+1,)
        ww = 0.5 * (ww_face[:-1] + ww_face[1:])                              # (nz,)

        # <u'w'> genuinely needs the two components co-located, so one of them
        # must be interpolated whatever we do. Verified insensitive to which:
        # co-locating at (x-centre, z-centre) and at (x-face, z-face) agree to
        # 0.00% on a production field, so the cheaper existing pair is kept.
        uw = torch.mean(u_fluct * w_fluct, dim=(0, 1)).to(A)  # (nz,)

        self.uu_sum += uu
        self.vv_sum += vv
        self.ww_sum += ww
        self.uw_sum += uw

        # About the plane mean of w, which is zero by continuity (blowing/suction
        # has zero net flux), so no unsteadiness correction is needed here.
        uz = u[1:self.nx+1, 1:self.ny+1]                            # x-faces, with z ghosts
        uz = 0.5 * (uz[:, :, :-1] + uz[:, :, 1:])                   # (nx, ny, nz+1)
        wx = 0.5 * (w_int + w_int.roll(-1, 0))                      # periodic in x
        wx = wx - wx.mean(dim=(0, 1), keepdim=True)
        self.uw_face_sum += torch.mean(uz * wx, dim=(0, 1)).to(A)
        self.n_face_samples += 1

        # Plane means and their second moments, for the correction above.
        U64, V64, W64 = U.to(A), V.to(A), W.to(A)
        self.V_sum += V64
        self.W_sum += W64
        self.Usq_sum += U64 * U64
        self.Vsq_sum += V64 * V64
        self.Wsq_sum += W64 * W64
        self.UW_sum += U64 * W64

        # Third central moments (skewness numerators)
        # Skewness from the same unfiltered nodes as the variances, so S = <u'^3>
        # / <u'^2>^(3/2) is formed from a single consistent estimate of u'.
        u_node_f = u_node - u_node.mean(dim=(0, 1), keepdim=True)
        self.uuu_sum += torch.mean(u_node_f ** 3, dim=(0, 1)).to(A)
        www_face = torch.mean(w_face_fluct ** 3, dim=(0, 1)).to(A)
        self.www_sum += 0.5 * (www_face[:-1] + www_face[1:])

        # Canopy drag profile (instantaneous IBM force per z-level)
        if fx_profile is not None:
            self.fx_profile_sum += fx_profile

        # ---- 2D spectra ----
        # Also from the unfiltered nodes: cell-centre averaging would multiply
        # E_uu(kx) by cos^2(kx*dx/2), which is exactly zero at the grid cutoff --
        # i.e. it would manufacture a high-wavenumber roll-off that is a property
        # of the post-processing, not of the flow. w keeps its cell-centred form
        # (dz+ = 0.37, so the filter is inert there) to stay co-located with u.
        v_node_f = v_node - v_node.mean(dim=(0, 1), keepdim=True)
        if self.spectra_z is not None:
            # Multi-plane mode: one spectrum per requested height
            for i, k in enumerate(self.spectra_k):
                E4 = self._plane_spectra(u_node_f[:, :, k], v_node_f[:, :, k],
                                         w_fluct[:, :, k])
                self.E_uu_2d_sum[i] += E4[0]
                self.E_vv_2d_sum[i] += E4[1]
                self.E_ww_2d_sum[i] += E4[2]
                self.E_uw_2d_sum[i] += E4[3]
            self.n_samples += 1
            return

        # Legacy mode: planes at z+ from each wall, averaged
        # Bottom wall plane
        u_bot = u_node_f[:, :, self.k_bot - 1]  # (nx, ny), unfiltered (see above)
        v_bot = v_node_f[:, :, self.k_bot - 1]
        w_bot = w_fluct[:, :, self.k_bot - 1]

        # Top wall plane
        u_top = u_node_f[:, :, self.k_top - 1]
        v_top = v_node_f[:, :, self.k_top - 1]
        w_top = w_fluct[:, :, self.k_top - 1]

        # Compute 2D FFTs for both walls separately
        u_fft_bot = torch.fft.rfft2(u_bot)
        v_fft_bot = torch.fft.rfft2(v_bot)
        w_fft_bot = torch.fft.rfft2(w_bot)

        # For top wall, negate w to account for coordinate system (z points into wall)
        # This is crucial for uw correlation
        u_fft_top = torch.fft.rfft2(u_top)
        v_fft_top = torch.fft.rfft2(v_top)
        w_fft_top = torch.fft.rfft2(-w_top)

        # |a|^2 and Re(a conj(b)) from real and imaginary parts: torch.abs of a complex64
        # tensor is a runtime-compiled (NVRTC) kernel, which fails on GPUs that NVRTC
        # does not know (GB10, sm_121) -- every mixed/fp32 run with these spectra crashed.
        abs2 = lambda a: a.real * a.real + a.imag * a.imag
        cross = lambda a, b: a.real * b.real + a.imag * b.imag
        norm = (self.nx * self.ny) ** 2

        # Compute energy spectra for bottom wall
        E_uu_bot = abs2(u_fft_bot) / norm
        E_vv_bot = abs2(v_fft_bot) / norm
        E_ww_bot = abs2(w_fft_bot) / norm
        E_uw_bot = cross(u_fft_bot, w_fft_bot) / norm

        # Compute energy spectra for top wall
        E_uu_top = abs2(u_fft_top) / norm
        E_vv_top = abs2(v_fft_top) / norm
        E_ww_top = abs2(w_fft_top) / norm
        E_uw_top = cross(u_fft_top, w_fft_top) / norm

        # Average the spectra (no flips needed for auto-spectra)
        E_uu_2d = 0.5 * (E_uu_bot + E_uu_top)
        E_vv_2d = 0.5 * (E_vv_bot + E_vv_top)
        E_ww_2d = 0.5 * (E_ww_bot + E_ww_top)
        E_uw_2d = 0.5 * (E_uw_bot + E_uw_top)

        # Keep only positive wavenumbers (skip DC) and fold negative wavenumbers
        # Use symmetric spectrum for negative kx: E(kx) + E(-kx) for kx > 0
        # rfft2 output has shape (nx, nky+1)
        # kx indices: 0, 1, ..., nx/2, -nx/2+1, ..., -1
        nkx = self.nx // 2
        nky = self.ny // 2

        # Helper to fold a spectrum
        def fold_spectrum(E):
            # E shape: (nx, nky+1)
            # Positive kx part (indices 1 to nkx)
            E_pos = E[1:nkx+1, 1:nky+1]

            # Negative kx part (indices nx-nkx to nx)
            # We need to flip this to match the order of E_pos (1 to nkx)
            # indices in E: nx-1 (k=-1), nx-2 (k=-2), ..., nx-nkx (k=-nkx)
            # We want to add E[nx-1] to E[1], E[nx-2] to E[2], etc.
            # So we take E[nx-nkx : nx] and flip it.
            E_neg = E[self.nx-nkx:self.nx, 1:nky+1]
            E_neg_flipped = torch.flip(E_neg, dims=[0])

            return E_pos + E_neg_flipped

        E_uu_2d_sym = fold_spectrum(E_uu_2d)
        E_vv_2d_sym = fold_spectrum(E_vv_2d)
        E_ww_2d_sym = fold_spectrum(E_ww_2d)
        E_uw_2d_sym = fold_spectrum(E_uw_2d)

        # Accumulate raw spectra (premultiplication done during plotting)
        self.E_uu_2d_sum += E_uu_2d_sym[:nkx, :nky]
        self.E_vv_2d_sum += E_vv_2d_sym[:nkx, :nky]
        self.E_ww_2d_sum += E_ww_2d_sym[:nkx, :nky]
        self.E_uw_2d_sum += E_uw_2d_sym[:nkx, :nky]

        # Increment sample counter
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

        # Compute averages on GPU first (keep as tensors)
        n = self.n_samples
        U_mean_gpu = self.U_sum / n
        V_mean_gpu = self.V_sum / n
        W_mean_gpu = self.W_sum / n

        # Restore the plane-mean unsteadiness dropped by accumulating about the
        # instantaneous plane mean (see the accumulator definitions). Clamped at
        # zero: these are variances, and with few samples round-off can make the
        # difference of two nearly equal numbers marginally negative.
        var_U = torch.clamp(self.Usq_sum / n - U_mean_gpu ** 2, min=0.0)
        var_V = torch.clamp(self.Vsq_sum / n - V_mean_gpu ** 2, min=0.0)
        var_W = torch.clamp(self.Wsq_sum / n - W_mean_gpu ** 2, min=0.0)
        cov_UW = self.UW_sum / n - U_mean_gpu * W_mean_gpu

        uu_mean_gpu = self.uu_sum / n + var_U
        vv_mean_gpu = self.vv_sum / n + var_V
        ww_mean_gpu = self.ww_sum / n + var_W
        uw_mean_gpu = self.uw_sum / n + cov_UW

        # Report the size of the correction: it is the difference between a
        # Reynolds stress and a stress about the instantaneous mean, and it is
        # worth knowing whether it is 0.1% or 5%.
        _raw = self.uu_sum / n
        _peak = float(_raw.max())
        if _peak > 0:
            _k = int(torch.argmax(_raw))
            _rel = 100.0 * (float(uu_mean_gpu[_k]) / _peak - 1.0)
            print(f"  plane-mean unsteadiness adds {_rel:+.2f}% to peak u'u' "
                  f"({_rel / 2:+.2f}% on u'_rms)", flush=True)

        E_uu_2d_gpu = self.E_uu_2d_sum / self.n_samples
        E_vv_2d_gpu = self.E_vv_2d_sum / self.n_samples
        E_ww_2d_gpu = self.E_ww_2d_sum / self.n_samples
        E_uw_2d_gpu = self.E_uw_2d_sum / self.n_samples

        # Compute u_tau from velocity gradient at wall
        # At the wall: tau_wall = nu * dU/dz|_wall = u_tau^2
        # Simple approach: use first interior point distance from wall

        # Distance from each wall to its first interior cell center. These are
        # only equal on a symmetric grid -- with 'bottom' or 'double' stretching
        # they differ by orders of magnitude, so each wall uses its own spacing.
        # (z_c[0] is the ghost cell, so z_c[1] is the first interior centre.)
        dz_bot = float(self.z_c[1])
        dUdz_bot = float(U_mean_gpu[0]) / dz_bot

        if self.top_wall_bc_type == 'neumann':
            # Open channel: there is no top wall. U_mean[-1] is the free-surface
            # velocity, and averaging it in as if it were a near-wall value
            # inflates u_tau enormously (a factor ~7 on the Re_tau=180 case).
            dUdz_wall = dUdz_bot
        else:
            # Closed channel: average the two no-slip walls.
            dz_top = float(self.Lz - self.z_c[-2])
            dUdz_top = float(U_mean_gpu[-1]) / dz_top
            dUdz_wall = 0.5 * (dUdz_bot + dUdz_top)

        # Compute u_tau from wall shear stress: tau_wall = nu * dU/dz|_wall = u_tau^2
        u_tau_computed = float(np.sqrt(self.nu * dUdz_wall))

        # Convert to numpy only at the end for saving
        U_mean = np.asarray(U_mean_gpu.detach().cpu().numpy())
        uu_mean = np.asarray(uu_mean_gpu.detach().cpu().numpy())
        vv_mean = np.asarray(vv_mean_gpu.detach().cpu().numpy())
        ww_mean = np.asarray(ww_mean_gpu.detach().cpu().numpy())
        uw_mean = np.asarray(uw_mean_gpu.detach().cpu().numpy())

        E_uu_2d = np.asarray(E_uu_2d_gpu.detach().cpu().numpy())
        E_vv_2d = np.asarray(E_vv_2d_gpu.detach().cpu().numpy())
        E_ww_2d = np.asarray(E_ww_2d_gpu.detach().cpu().numpy())
        E_uw_2d = np.asarray(E_uw_2d_gpu.detach().cpu().numpy())

        # Package into dictionary
        stats = {
            'n_samples': self.n_samples,
            'z_c': np.asarray(self.z_c[1:self.nz+1].detach().cpu().numpy()),  # Interior points
            'dz_f': np.asarray(self.dz_f.detach().cpu().numpy()),
            'Lx': self.Lx,
            'Ly': self.Ly,
            # Geometry travels WITH the statistics. Post-processing previously
            # had to reconstruct these: Lz from z_c[0] + z_c[-1] (valid only on
            # a symmetric grid) and delta as a hard-coded Lz/2 (wrong for open
            # channels and canopies). Recording them removes the guesswork.
            'Lz': self.Lz,
            'delta': self.delta,
            'top_wall_bc_type': self.top_wall_bc_type,
            'U_mean': U_mean,
            'uu_mean': uu_mean,
            'vv_mean': vv_mean,
            'ww_mean': ww_mean,
            'uw_mean': uw_mean,
            'uuu_mean': np.asarray((self.uuu_sum / self.n_samples).detach().cpu().numpy()),
            'www_mean': np.asarray((self.www_sum / self.n_samples).detach().cpu().numpy()),
            'fx_profile_mean': np.asarray((self.fx_profile_sum / self.n_samples).detach().cpu().numpy()),
            'kx': self.kx[:self.nx//2],
            'ky': self.ky[:self.ny//2],
            'E_uu_2d': E_uu_2d,
            'E_vv_2d': E_vv_2d,
            'E_ww_2d': E_ww_2d,
            'E_uw_2d': E_uw_2d,
            # delta, not a hard-coded Lz/2 (wrong for open-channel and canopy runs)
            'Re_tau_target': self.u_tau_target * self.delta / self.nu,
            'nu': self.nu,  # Kinematic viscosity
            'Re': 1.0 / self.nu,  # Reynolds number
            'u_tau': u_tau_computed  # Friction velocity from Reynolds stress
        }
        if self.n_face_samples > 0:
            stats['uw_face_mean'] = np.asarray((self.uw_face_sum / self.n_face_samples).cpu().numpy())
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

    @staticmethod
    def load_statistics(filepath):
        """
        Load statistics from NPZ file.

        Args:
            filepath: Path to NPZ file

        Returns:
            Dictionary of statistics
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Statistics file not found: {filepath}")

        data = np.load(filepath)
        stats = {key: data[key] for key in data.files}
        return stats

    def save_state(self, filepath):
        """
        Save the current accumulator state (running sums + n_samples) to NPZ file.
        This allows restarting statistics accumulation from a checkpoint.

        Args:
            filepath: Path to save state file (e.g., 'stats_state.npz')
        """
        # Convert all GPU tensors to CPU numpy arrays for saving
        state = {
            'n_samples': self.n_samples,
            # Running sums
            'U_sum': np.asarray(self.U_sum.detach().cpu().numpy()),
            'uu_sum': np.asarray(self.uu_sum.detach().cpu().numpy()),
            'vv_sum': np.asarray(self.vv_sum.detach().cpu().numpy()),
            'ww_sum': np.asarray(self.ww_sum.detach().cpu().numpy()),
            'uw_sum': np.asarray(self.uw_sum.detach().cpu().numpy()),
            # Plane-mean unsteadiness (see the accumulator definitions)
            'V_sum': np.asarray(self.V_sum.detach().cpu().numpy()),
            'W_sum': np.asarray(self.W_sum.detach().cpu().numpy()),
            'Usq_sum': np.asarray(self.Usq_sum.detach().cpu().numpy()),
            'Vsq_sum': np.asarray(self.Vsq_sum.detach().cpu().numpy()),
            'Wsq_sum': np.asarray(self.Wsq_sum.detach().cpu().numpy()),
            'UW_sum': np.asarray(self.UW_sum.detach().cpu().numpy()),
            'uw_face_sum': np.asarray(self.uw_face_sum.detach().cpu().numpy()),
            'n_face_samples': self.n_face_samples,
            'uuu_sum': np.asarray(self.uuu_sum.detach().cpu().numpy()),
            'www_sum': np.asarray(self.www_sum.detach().cpu().numpy()),
            'fx_profile_sum': np.asarray(self.fx_profile_sum.detach().cpu().numpy()),
            'E_uu_2d_sum': np.asarray(self.E_uu_2d_sum.detach().cpu().numpy()),
            'E_vv_2d_sum': np.asarray(self.E_vv_2d_sum.detach().cpu().numpy()),
            'E_ww_2d_sum': np.asarray(self.E_ww_2d_sum.detach().cpu().numpy()),
            'E_uw_2d_sum': np.asarray(self.E_uw_2d_sum.detach().cpu().numpy()),
            # Grid parameters for validation on load
            'nx': self.nx,
            'ny': self.ny,
            'nz': self.nz,
            # Grid truth travels with the state (plotting needs no reconstruction)
            'z_c': np.asarray(self.z_c[1:self.nz+1].detach().cpu().numpy()),
            'dz_f': np.asarray(self.dz_f.detach().cpu().numpy()),
            'Lz': self.Lz,
            'delta': self.delta,
            'top_wall_bc_type': self.top_wall_bc_type,
            'nu': self.nu,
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

        # Restore running sums (convert back to GPU tensors)
        self.U_sum = torch.tensor(data['U_sum'], device=self.device)
        self.uu_sum = torch.tensor(data['uu_sum'], device=self.device)
        self.vv_sum = torch.tensor(data['vv_sum'], device=self.device)
        self.ww_sum = torch.tensor(data['ww_sum'], device=self.device)
        self.uw_sum = torch.tensor(data['uw_sum'], device=self.device)
        if data['E_uu_2d_sum'].shape != tuple(self.E_uu_2d_sum.shape):
            raise ValueError(
                f"Spectra accumulator shape mismatch (state {data['E_uu_2d_sum'].shape} vs "
                f"current {tuple(self.E_uu_2d_sum.shape)}): the spectra_z configuration "
                f"changed between runs — start fresh statistics or restore the old config")
        self.E_uu_2d_sum = torch.tensor(data['E_uu_2d_sum'], device=self.device)
        self.E_vv_2d_sum = torch.tensor(data['E_vv_2d_sum'], device=self.device)
        self.E_ww_2d_sum = torch.tensor(data['E_ww_2d_sum'], device=self.device)
        self.E_uw_2d_sum = torch.tensor(data['E_uw_2d_sum'], device=self.device)

        # Newer accumulators: tolerate their absence in old state files
        for key in ('uuu_sum', 'www_sum', 'fx_profile_sum',
                    'V_sum', 'W_sum', 'Usq_sum', 'Vsq_sum', 'Wsq_sum', 'UW_sum'):
            if key in data.files:
                setattr(self, key, torch.tensor(data[key], device=self.device))
            else:
                print(f"  (old state file: {key} missing, restarting that sum from zero)", flush=True)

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

        # Backward compatibility: ignore dUdz_sum and omega_y_sum if they exist in old files
        # (they are no longer computed or needed)

        print(f"  Restored state with {self.n_samples} accumulated samples", flush=True)


def compute_statistics_from_snapshot(field_file, config_file, output_file, overrides=None):
    """
    Compute turbulence statistics from a single snapshot (for testing).

    Args:
        field_file: Path to field snapshot (.npz file)
        config_file: Path to configuration file (.yaml)
        output_file: Path to save computed statistics (.npz)
        overrides: Optional dictionary of parameter overrides (e.g., {'Re': 5000, 'Re_tau': 180})

    Returns:
        Dictionary of computed statistics
    """
    import yaml
    from torchannel.utils import load_flow_fields, compute_u_tau

    print("="*80)
    print("Computing statistics from single snapshot")
    print("="*80)

    # Load configuration
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    # Apply overrides if provided
    if overrides is not None:
        if 'Re' in overrides:
            config['flow']['Re'] = overrides['Re']
            print(f"  Override: Re = {overrides['Re']:.1f} (nu = {1.0/overrides['Re']:.6e})")
        if 'Re_tau' in overrides:
            config['flow']['Re_tau'] = overrides['Re_tau']
            print(f"  Override: Re_tau = {overrides['Re_tau']:.1f}")

    # Extract flow parameters
    nu = 1.0 / config['flow']['Re']
    Re_tau_target = config['flow']['Re_tau']

    # Device setup
    device_config = config.get('compute', {}).get('device', 'auto')
    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif device_config == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    print(f"\nDevice: {device}")

    # Load flow fields (includes grid information)
    print(f"\nLoading flow fields from: {field_file}")
    fields = load_flow_fields(field_file, device=device)

    u = fields['u']
    v = fields['v']
    w = fields['w']

    # Extract grid from field file (contains the actual stretched grid used)
    z_c = fields['z_c']
    z_f = fields['z_f']
    Lx = fields['Lx']
    Ly = fields['Ly']

    # Infer grid dimensions from field shapes
    # u: (nx+1, ny+2, nz+2), v: (nx+2, ny+1, nz+2), w: (nx+2, ny+2, nz+1)
    nx = u.shape[0] - 1
    ny = u.shape[1] - 2
    nz = w.shape[2] - 1

    print(f"  Inferred grid dimensions from field shapes:")
    print(f"    u.shape = {u.shape} -> nx = {nx}")
    print(f"    v.shape = {v.shape} -> ny = {ny}")
    print(f"    w.shape = {w.shape} -> nz = {nz}")

    # Compute grid spacings (dz_c, dz_f)
    # z_c includes ghost cells, so interior is z_c[1:nz+1]
    # z_f has nz+1 face locations
    dz_f = z_f[1:] - z_f[:-1]  # Length nz
    dz_c = z_c[1:] - z_c[:-1]  # Length nz+1

    # Compute dx, dy
    dx = Lx / nx
    dy = Ly / ny

    # Update Lz from grid
    Lz = z_f[-1].item()

    print(f"  Loaded from step {fields['step']}, time = {fields['time']:.6f}")
    print(f"  Grid: nx={nx}, ny={ny}, nz={nz}")
    print(f"  Domain: Lx={Lx:.4f}, Ly={Ly:.4f}, Lz={Lz:.4f}")
    print(f"  z-grid: stretched, z_min={z_f[0]:.6f}, z_max={z_f[-1]:.6f}")
    print(f"  Grid spacings: dx={dx:.6f}, dy={dy:.6f}, dz_min={dz_f.min():.6f}, dz_max={dz_f.max():.6f}")

    # Compute u_tau
    u_tau = compute_u_tau(u, z_c, nu)
    print(f"  u_tau = {u_tau:.6e}")

    # Initialize statistics accumulator
    z_plus_target = config.get('statistics', {}).get('z_plus_target', 15.0)

    stats_computer = TurbulenceStats(
        nx, ny, nz, Lx, Ly, Lz, z_c, z_f, dz_c, dz_f, dx, dy, nu,
        Re_tau_target, z_plus_target=z_plus_target, device=device
    )

    # Accumulate statistics from this single snapshot
    print("\nComputing statistics...")
    stats_computer.accumulate_statistics(u, v, w, u_tau)

    # Finalize and save
    stats = stats_computer.finalize_statistics()

    np.savez_compressed(output_file, **stats)
    print(f"\nStatistics saved to: {output_file}")

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Mean velocity profile U(z):")
    print(f"  min = {stats['U_mean'].min():.6e}, max = {stats['U_mean'].max():.6e}")
    print(f"\nReynolds stresses:")
    print(f"  u'u': min = {stats['uu_mean'].min():.6e}, max = {stats['uu_mean'].max():.6e}")
    print(f"  v'v': min = {stats['vv_mean'].min():.6e}, max = {stats['vv_mean'].max():.6e}")
    print(f"  w'w': min = {stats['ww_mean'].min():.6e}, max = {stats['ww_mean'].max():.6e}")
    print(f"  u'w': min = {stats['uw_mean'].min():.6e}, max = {stats['uw_mean'].max():.6e}")
    print(f"\n2D Energy spectra at z+ ≈ {z_plus_target}:")
    print(f"  E_uu: min = {stats['E_uu_2d'].min():.6e}, max = {stats['E_uu_2d'].max():.6e}")
    print(f"  E_vv: min = {stats['E_vv_2d'].min():.6e}, max = {stats['E_vv_2d'].max():.6e}")
    print(f"  E_ww: min = {stats['E_ww_2d'].min():.6e}, max = {stats['E_ww_2d'].max():.6e}")
    print(f"  E_uw: min = {stats['E_uw_2d'].min():.6e}, max = {stats['E_uw_2d'].max():.6e}")
    print("="*80)

    return stats
