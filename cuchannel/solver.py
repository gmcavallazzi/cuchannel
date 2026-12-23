"""
Solver core — Python/GPU port of Luchini & Quadrio's scddns.cpl.

Formulation (v-η / Orr-Sommerfeld-Squire), wall-normal compact FD:
    unknowns  w  (wall-normal velocity)  and  ζ (wall-normal vorticity)
    OS:   ∂(∇²w)/∂t = h_v + ν∇⁴w           (4th-order, BCs w=∂w/∂z=0)
    SQ:   ∂ζ/∂t     = h_ζ + ν∇²ζ           (2nd-order, BCs ζ=0)
u, v are recovered algebraically from (w, ζ) + continuity each substep.

Nonlinear terms are in divergence form, computed pseudo-spectrally on the
3/2-dealiased grid.  Time advance is the 3-substep low-storage IMEX RK
("rai") of the reference: implicit viscous, explicit nonlinear.

Layout: spectral arrays (Nkx, Nky, Nz) with Nkx=Nx//2+1 (rfft x),
Nky=Ny (fft y), Nz=nz+3 wall-normal nodes (iz=-1..nz+1, walls at 0 & nz).
All heavy arrays live on `xp` (cupy or numpy); batched over Fourier modes.
"""
from __future__ import annotations
import numpy as np

from cuchannel import compact, kernels, transform as T

# Branch-free elementwise kernels for the hot path. Each is one fused GPU kernel
# (cupy.fuse) instead of a chain of elementwise ops + temporaries; on numpy the
# same plain function runs unfused. The Solver picks the right variant per call.
try:
    import cupy as _cp
except Exception:
    _cp = None


def _band5(b0, b1, b2, b3, b4, f0, f1, f2, f3, f4):
    return b0 * f0 + b1 * f1 + b2 * f2 + b3 * f3 + b4 * f4


def _asm_div(ia, ib, A, B, C):                          # divergence-form residual
    return -ia * A - ib * B - C


def _asm_hw(ia, ib, k2, A, Buv, C, D, E, rhsw):         # OS forcing h_v
    return ia * (ia * A + ib * Buv + C) + ib * (ia * Buv + ib * D + E) - k2 * rhsw


def _asm_rhsw(lam, nu, k2, a, b, D0w, D2w, D4w, Hw, old_w):     # OS RHS
    return (lam * (D2w - k2 * D0w)
            + nu * (D4w - 2.0 * k2 * D2w + k2 * k2 * D0w) + a * Hw - b * old_w)


def _asm_rhsz(lam, nu, k2, a, b, D0z, D2z, Hz, old_z):         # Squire RHS
    return lam * D0z + nu * (D2z - k2 * D0z) + a * Hz - b * old_z


def _asm_hz(ia, ib, rhsu, rhsv):                        # Squire forcing h_ζ
    return ib * rhsu - ia * rhsv


def _prod6(up, vp, wp):                                 # 6 dealiased stress products
    return up * up, up * vp, vp * vp, up * wp, vp * wp, wp * wp


_PLAIN = dict(band5=_band5, div=_asm_div, hw=_asm_hw, rhsw=_asm_rhsw,
              rhsz=_asm_rhsz, hz=_asm_hz, prod6=_prod6)
_FUSED = {k: _cp.fuse()(f) for k, f in _PLAIN.items()} if _cp is not None else None

# Batched no-pivot banded (kl=ku=4) forward/back substitution. One thread per
# system; real and imag parts are solved as 2·Nmodes independent systems sharing
# the same factors. Replaces a dense (Nz×Nz) inverse @ rhs (memory-bound on a
# ~3 GB inverse) with a banded sweep over ~146 MB of factors — ~12× faster.
# Factors `Bf` are stored mode-fastest (9, Nz, Nmodes) so the reads coalesce.
_BANDED_SRC = r'''
extern "C" __global__
void banded_solve(const double* __restrict__ Bf,   // (9, N, M)  mode-fastest
                  const double* __restrict__ s,    // (N, M)     row equilibration
                  const double* __restrict__ b,    // (N, nsys)  rhs (real|imag)
                  double* __restrict__ out,        // (N, nsys)  solution
                  const int N, const int M, const int nsys){
  int t = blockIdx.x*blockDim.x + threadIdx.x;
  if (t >= nsys) return;
  int m = t % M;                                   // factors shared by real/imag
  for (int i=0;i<N;i++){                            // forward: L y = b·s
    double acc = b[i*nsys+t]*s[i*M+m];
    #pragma unroll
    for (int r=1;r<=4;r++) if (i-r>=0) acc -= Bf[(4-r)*N*M + i*M + m]*out[(i-r)*nsys+t];
    out[i*nsys+t] = acc;
  }
  for (int i=N-1;i>=0;i--){                         // back: U x = y
    double acc = out[i*nsys+t];
    #pragma unroll
    for (int c=1;c<=4;c++) if (i+c<N) acc -= Bf[(4+c)*N*M + i*M + m]*out[(i+c)*nsys+t];
    out[i*nsys+t] = acc / Bf[4*N*M + i*M + m];
  }
}'''
_BANDED_KERNEL = _cp.RawKernel(_BANDED_SRC, "banded_solve") if _cp is not None else None
_KL = _KU = 4                                        # OS/Squire LHS half-bandwidth


# RK "rai" 3-substep coefficients (from scddns.cpl)
#   substep s: rhs = (C_s/dt)·M·unknown + L_visc·unknown + a_s·expl + b_s·old
#   C = [120/32, 120/8, 120/20];  advance dt_s = 2/C_s · dt  (sum = dt)
_RK_C = (120.0 / 32.0, 120.0 / 8.0, 120.0 / 20.0)
_RK_A = (2.0,          50.0 / 8.0,  90.0 / 20.0)     # coeff of current explicit
_RK_B = (0.0,          34.0 / 8.0,  50.0 / 20.0)     # coeff of stored old explicit


class Solver:
    def __init__(self, cfg, xp):
        self.xp = xp
        self.cfg = cfg
        self._fuse = (_FUSED is not None and getattr(xp, "__name__", "") == "cupy")
        self._k = _FUSED if self._fuse else _PLAIN     # elementwise kernel set
        nx, ny, nz = cfg.grid.nx, cfg.grid.ny, cfg.grid.nz   # nx,ny = physical Fourier sizes
        self.Nx, self.Ny, self.nz = nx, ny, nz
        self.Nz = nz + 3                                     # nodes iz=-1..nz+1
        self.nu = 1.0 / cfg.physics.re
        self.dt = cfg.time.dt
        self.dt_quantum = cfg.time.dt_quantum
        self.Lx, self.Ly = cfg.domain.lx, cfg.domain.ly
        self._meanpx = cfg.forcing.meanpx     # CPG: host float; CFR: 0-d device array (solved per substep)
        self.meanpy = cfg.forcing.meanpy
        self.meanflowx = cfg.forcing.meanflowx
        self.meanflowy = cfg.forcing.meanflowy
        # CFR (constant flow rate): nonzero meanflowx fixes the streamwise bulk
        # velocity and the streamwise pressure gradient meanpx becomes a
        # solved-for unknown. The spanwise mean evolves freely (no forcing).
        self.cfr = (self.meanflowx != 0.0)

        # --- wall-normal mesh + compact stencils ---
        self.z = compact.make_mesh(nz, cfg.grid.htcoeff)     # (Nz,) z[-1..nz+1]
        self.C = compact.compact_coeffs(self.z, nz)

        # explicit compact-stencil matrices (Nz×Nz), pentadiagonal in z
        d0m = self._stencil_matrix(self.C['d0'])
        d1m = self._stencil_matrix(self.C['d1'])
        d2m = self._stencil_matrix(self.C['d2'])
        d4m = self._stencil_matrix(self.C['d4'])
        # dense copies used to assemble the OS/Squire LHS operators
        self._d0m = xp.asarray(d0m); self._d2m = xp.asarray(d2m); self._d4m = xp.asarray(d4m)
        # banded (5-diagonal) form for fast application in z:
        #   out[z] = Σ_{s=-2..2} diag_s[z] · f[z+s]   (avoids the dense Nz×Nz GEMM)
        self.D0_b = self._band_diags(d0m); self.D1_b = self._band_diags(d1m)
        self.D2_b = self._band_diags(d2m); self.D4_b = self._band_diags(d4m)
        # 1st-derivative operator for u,v recovery (DENSE: D0full⁻¹ D1full).  A
        # banded D0/D1 solve was tried here and measured ~17% SLOWER: Dz is a small
        # (Nz,Nz) matrix and w@Dzᵀ is a cuBLAS GEMM that already beats a serial
        # per-thread banded sweep at these Nz — the O(Nz) win needs much larger Nz.
        self.Dz = xp.asarray(compact.deriv_matrix(self.C, nz))
        self.Dz_T = self.Dz.T.copy()

        # --- wavenumbers ---
        alpha0 = 2.0 * np.pi / self.Lx
        beta0 = 2.0 * np.pi / self.Ly
        kx = alpha0 * np.arange(nx // 2 + 1)                 # rfft x: 0..nx/2
        ky = beta0 * np.fft.fftfreq(ny, d=1.0 / ny)          # full y
        self.Nkx, self.Nky = kx.size, ky.size
        KX, KY = np.meshgrid(kx, ky, indexing='ij')          # (Nkx,Nky)
        self.k2 = xp.asarray((KX**2 + KY**2))                # (Nkx,Nky)
        self.ialpha = xp.asarray(1j * KX)
        self.ibeta = xp.asarray(1j * KY)
        self._k2_cpu = (KX**2 + KY**2)

        # dealiased grid
        self.Nxd, self.Nyd = T.grid_sizes(nx, ny)

        # adaptive-CFL helpers: spectral Nyquist wavenumbers + local wall-normal
        # inverse spacing (1/Δz_j) for the convective dt estimate.
        self.kx_max = np.pi * nx / self.Lx
        self.ky_max = np.pi * ny / self.Ly
        zc = self.z
        dzc = np.abs(np.diff(zc))
        inv_dz = np.zeros(self.Nz)
        inv_dz[1:-1] = 1.0 / np.minimum(dzc[:-1], dzc[1:])
        inv_dz[0] = 1.0 / dzc[0]; inv_dz[-1] = 1.0 / dzc[-1]
        self.inv_dz = xp.asarray(inv_dz)

        # precompute OS/Squire LHS matrices per unique k² (depend on λ → rebuilt each substep)
        self._k2flat = xp.asarray(self._k2_cpu.ravel())      # (Nmodes,)
        self.Nmodes = self.Nkx * self.Nky

        # boundary-row templates (built once, k²-independent rows)
        self._os_bc = self._os_bc_rows()
        self._sq_bc = self._sq_bc_rows()

        # --- execution mode (numerics identical; only buffer management differs) ---
        #   performance: persistent pad buffers + 6 stress products held at once,
        #                pool left to grow (spend memory for speed).
        #   memory     : fresh pads, stress products formed one at a time, the
        #                cupy pool trimmed each step (give memory back).
        self.perf = (cfg.mode == "performance")
        if self.perf and self._fuse and cfg.kernels == "reference":
            Nkxd = self.Nxd // 2 + 1
            # reused across the 3 inverse dealiased transforms (u,v,w); zeroed once,
            # only low-mode slices overwritten — identical result, no re-zeroing.
            self._pad_bufs = (xp.zeros((Nkxd, self.Nky, self.Nz), dtype=xp.complex128),
                              xp.zeros((Nkxd, self.Nyd, self.Nz), dtype=xp.complex128))
        else:
            self._pad_bufs = None
        self._mempool = xp.get_default_memory_pool() if self._fuse else None

        # --- fused column kernels (GPU): same discretisation, see kernels.py ---
        self._kx, self._ky = xp.asarray(kx), xp.asarray(ky)
        self.fused = self._fuse and cfg.kernels == "fused"
        if cfg.precision == "mixed" and not self.fused:
            raise ValueError("precision: mixed needs a GPU and kernels: fused")
        if self.fused:
            mixed = cfg.precision == "mixed"
            self._run = kernels.compile_gpu(xp, "float" if mixed else "double")
            self._stresses = kernels.Stresses(xp, self._run, kernels.StridedFFT(), nx, ny, self.Nz,
                                              self.Nxd, self.Nyd, hold_all=self.perf,
                                              ctype=np.complex64 if mixed else np.complex128)
            self._stencils = xp.asarray(kernels.stencil_table(
                *(self._band_diags(m, np) for m in (d0m, d1m, d2m, d4m))))
            self._deriv = xp.asarray(kernels.derivative_table(self.C, nz))

        # --- CFR machinery (k²-independent, built once) ---
        # bulk-average functional b·f = (1/2)∫f dz over wall nodes 0..nz
        zc = self.z[1:nz + 2]                                 # node coords 0..nz
        dzc = np.diff(zc)
        tw = np.zeros(nz + 1)
        tw[0] = dzc[0] / 2; tw[-1] = dzc[-1] / 2
        tw[1:-1] = (dzc[:-1] + dzc[1:]) / 2                   # trapezoid weights
        bw = np.zeros(self.Nz)
        bw[1:nz + 2] = tw / 2.0                               # /2 = gap, ghosts→0
        self._bulk_w = xp.asarray(bw)
        # unit forcing vector over z with Squire BC rows zeroed (matches rhs_z)
        ones = np.ones(self.Nz)
        for r in self._sq_bc:
            ones[r] = 0.0
        self._cfr_e = xp.asarray(ones)

        # precomputed banded LU factors of the OS/Squire LHS per RK substep
        # (keyed on dt): equilibration scales + (9,Nz,Nmodes) band factors.
        self._bf_os = [None, None, None]; self._sc_os = [None, None, None]
        self._bf_sq = [None, None, None]; self._sc_sq = [None, None, None]
        self._zeta_p = [None, None, None]                     # unit-dP/dx mean response
        self._cfr_denom = [0.0, 0.0, 0.0]                     # b·zeta_p per substep
        self._factor_dt = None
        self._build_factors()

    # ------------------------------------------------------------------
    @property
    def meanpx(self):
        """Streamwise mean pressure gradient (dP/dx).  In CFR it is solved on the
        device each RK substep and *kept there* — reading this property is the only
        host transfer, done lazily at the caller's logging cadence (run_stats /
        run_awc / run_cfr), never inside the hot step loop.  In CPG it is a plain
        host float from the config."""
        m = self._meanpx
        return float(m) if hasattr(m, 'ndim') else m

    @meanpx.setter
    def meanpx(self, value):
        self._meanpx = value

    # ------------------------------------------------------------------
    def convective_inv_dt(self, state):
        """Max convective inverse-timestep over the grid (all 3 directions):
            max( |u|·kx_max + |v|·ky_max + |w|·(1/Δz) ).
        A stable step is dt = CFL_target / this.  (u streamwise, v spanwise,
        w wall-normal — note Luchini's w is the wall-normal component.)"""
        xp = self.xp
        u = T.spec_to_phys(state['u'], self.Nx, self.Ny, xp)
        v = T.spec_to_phys(state['v'], self.Nx, self.Ny, xp)
        w = T.spec_to_phys(state['w'], self.Nx, self.Ny, xp)
        inv = (xp.abs(u) * self.kx_max + xp.abs(v) * self.ky_max
               + xp.abs(w) * self.inv_dz[None, None, :])
        return float(xp.max(inv))

    def adapt_dt(self, inv_dt, cfl, dt_cap):
        """Set self.dt from the convective CFL, quantised to a geometric grid
        dt_cap·q^k and rounded *down*.  dt — and therefore the precomputed
        inverses — then change only when the CFL-limited dt crosses a level,
        not every check.  Rounding down keeps CFL ≤ target.  q=1 ⇒ continuous."""
        dt_raw = dt_cap if inv_dt <= 0 else min(dt_cap, cfl / inv_dt)
        q = self.dt_quantum
        if 0.0 < q < 1.0 and dt_raw < dt_cap:
            k = int(np.ceil(np.log(dt_raw / dt_cap) / np.log(q)))
            dt_raw = dt_cap * q ** k
        self.dt = dt_raw
        return dt_raw

    # ------------------------------------------------------------------
    def _stencil_matrix(self, sten):
        """(Nz×Nz) matrix applying an interior (nz-1,5) offset stencil; boundary
        rows are zero (handled separately)."""
        nz = self.nz
        N = self.Nz
        A = np.zeros((N, N))
        for iz in range(1, nz):
            r = iz + 1
            for s in range(-2, 3):
                A[r, (iz + s) + 1] = sten[iz - 1, s + 2]
        return A

    def _os_bc_rows(self):
        """The 4 boundary rows of the OS system (k²-independent): w=0 at walls,
        dw/dz=0 at walls (ghost rows). Returns (rows_idx, dense (4,Nz))."""
        nz, N = self.nz, self.Nz
        rows = {}
        # w(0)=0 → row node0
        r0 = np.zeros(N); r0[0 + 1] = 1.0; rows[0 + 1] = r0
        # w(nz)=0
        rn = np.zeros(N); rn[nz + 1] = 1.0; rows[nz + 1] = rn
        # dw/dz(0)=0 → ghost row -1 uses d140 on nodes -1..3
        rg0 = np.zeros(N)
        for j in range(5):
            rg0[(-1 + j) + 1] = self.C['d140'][j]
        rows[-1 + 1] = rg0
        # dw/dz(nz)=0 → ghost row nz+1 uses d14n on nodes nz-3..nz+1
        rgn = np.zeros(N)
        for j in range(5):
            rgn[(nz - 3 + j) + 1] = self.C['d14n'][j]
        rows[nz + 1 + 1] = rgn
        return rows

    def _sq_bc_rows(self):
        """Boundary rows of the Squire system: ζ=0 at walls, 4th-deriv smoothness
        at ghosts."""
        nz, N = self.nz, self.Nz
        rows = {}
        r0 = np.zeros(N); r0[0 + 1] = 1.0; rows[0 + 1] = r0
        rn = np.zeros(N); rn[nz + 1] = 1.0; rows[nz + 1] = rn
        rg0 = np.zeros(N)
        for j in range(5):
            rg0[(-1 + j) + 1] = self.C['d4'][0][j]
        rows[-1 + 1] = rg0
        rgn = np.zeros(N)
        for j in range(5):
            rgn[(nz - 3 + j) + 1] = self.C['d4'][nz - 2][j]
        rows[nz + 1 + 1] = rgn
        return rows

    # ------------------------------------------------------------------
    def _band_diags(self, M, xp=None):
        """Extract the 5 diagonals (offsets -2..2) of a pentadiagonal operator
        as a (5,Nz) array aligned to the output index z: B[k,z] = M[z, z+s]."""
        Nz = self.Nz
        B = np.zeros((5, Nz))
        for k, s in enumerate((-2, -1, 0, 1, 2)):
            diag = np.diagonal(M, s)
            if s >= 0:
                B[k, :Nz - s] = diag
            else:
                B[k, -s:] = diag
        return (xp or self.xp).asarray(B)

    def _apply_band(self, B, f):
        """Apply a pentadiagonal z-operator to f (Nkx,Nky,Nz) along the last axis:
        out[z] = Σ_{s=-2..2} B[s][z]·f[z+s].  Banded => ~20× fewer flops than a
        dense (Nz,Nz) matmul.  On GPU the 5 multiply-adds are fused into a single
        kernel (pad f by 2 each side so the 5 neighbours are plain slices)."""
        Nz = f.shape[-1]
        if self._fuse:
            fp = self.xp.pad(f, ((0, 0), (0, 0), (2, 2)))
            return self._k['band5'](B[0], B[1], B[2], B[3], B[4],
                                    fp[..., 0:Nz], fp[..., 1:Nz + 1], fp[..., 2:Nz + 2],
                                    fp[..., 3:Nz + 3], fp[..., 4:Nz + 4])
        out = B[2] * f                                     # offset 0
        out[..., :Nz - 1] += B[3][:Nz - 1] * f[..., 1:]    # offset +1
        out[..., :Nz - 2] += B[4][:Nz - 2] * f[..., 2:]    # offset +2
        out[..., 1:] += B[1][1:] * f[..., :Nz - 1]         # offset -1
        out[..., 2:] += B[0][2:] * f[..., :Nz - 2]         # offset -2
        return out

    def _apply_z(self, M_T, f):
        """Dense z-operator application (out = f @ M.T); the 1st-derivative Dz in
        _recover_uv and the stats vorticity."""
        return f @ M_T

    # ------------------------------------------------------------------
    def stresses(self, u, v, w):
        """The products (uu, uv, vv, uw, vw, ww), dealiased, spectral (Nkx,Nky,Nz).
        The fused kernels take five: (uu - ww, uv, vv - ww, uw, vw)."""
        if self.fused:
            return self._stresses(u, v, w)
        xp = self.xp
        Nx, Ny, Nxd, Nyd = self.Nx, self.Ny, self.Nxd, self.Nyd

        # to dealiased physical space (performance: reuse persistent pad buffers)
        pb = self._pad_bufs
        up = T.spec_to_phys_dealiased(u, Nx, Ny, Nxd, Nyd, xp, pad_bufs=pb)
        vp = T.spec_to_phys_dealiased(v, Nx, Ny, Nxd, Nyd, xp, pad_bufs=pb)
        wp = T.spec_to_phys_dealiased(w, Nx, Ny, Nxd, Nyd, xp, pad_bufs=pb)

        # momentum fluxes: the 6 symmetric stress products, each transformed back
        # to spectral.  performance: form all 6 at once (fused kernel, 6 dealiased
        # arrays coexist).  memory: form one product → transform → free, so only
        # one dealiased product is live at a time (~190 MB less peak at 128³).
        # Both produce identical spectral products.
        def to_s(p): return T.phys_to_spec_dealiased(p, Nx, Ny, xp)
        if self.perf:
            p_uu, p_uv, p_vv, p_uw, p_vw, p_ww = self._k['prod6'](up, vp, wp)
            uu = to_s(p_uu); uv = to_s(p_uv); vv = to_s(p_vv)
            uw = to_s(p_uw); vw = to_s(p_vw); ww = to_s(p_ww)
        else:
            uu = to_s(up * up); uv = to_s(up * vp); vv = to_s(vp * vp)
            uw = to_s(up * wp); vw = to_s(vp * wp); ww = to_s(wp * wp)
        return uu, uv, vv, uw, vw, ww

    def nonlinear(self, u, v, w):
        """Compute the divergence-form nonlinear forcing for the OS (w) and
        Squire (ζ) equations.  Returns (Hw, Hz) spectral (Nkx,Nky,Nz)."""
        if self.fused:
            S = self._stresses(u, v, w)
            S = S + (self.xp.zeros_like(u),)                  # ww = 0: Hw and Hz do not see the trace
        else:
            S = self.stresses(u, v, w)
        return self._forcing(*S)

    def _forcing(self, uu, uv, vv, uw, vw, ww):
        """(Hw, Hz, rhsu, rhsv) from the stresses, one stencil at a time."""
        ia, ib = self.ialpha[..., None], self.ibeta[..., None]
        k2 = self.k2[..., None]
        D0b, D1b, D2b = self.D0_b, self.D1_b, self.D2_b
        band = self._apply_band
        K = self._k

        # operator·field products reused below (compute once)
        D0_uv = band(D0b, uv)
        D1_uv = band(D1b, uv)

        # divergence-form momentum residuals (compact) — fused assembly
        rhsu = K['div'](ia, ib, band(D0b, uu), D0_uv, band(D1b, uw))
        rhsv = K['div'](ia, ib, D0_uv, band(D0b, vv), band(D1b, vw))
        rhsw = K['div'](ia, ib, band(D0b, uw), band(D0b, vw), band(D1b, ww))

        # OS forcing h_v and Squire forcing h_ζ (fused)
        Hw = K['hw'](ia, ib, k2, band(D1b, uu), D1_uv, band(D2b, uw),
                     band(D1b, vv), band(D2b, vw), rhsw)
        Hz = K['hz'](ia, ib, rhsu, rhsv)
        return Hw, Hz, rhsu, rhsv

    # ------------------------------------------------------------------
    def _build_lhs(self, kind, lam, msl=None):
        """Build dense batched LHS matrices: (M, Nz, Nz).  Now used only for the
        single CFR (kx=ky=0) mode; the bulk uses _assemble_bands (no dense)."""
        xp = self.xp
        k2v = self._k2flat if msl is None else self._k2flat[msl]
        M = int(k2v.shape[0])
        k2 = k2v[:, None, None]                               # (M,1,1)
        if kind == 'os':
            base = (lam * (self._d2m - k2 * self._d0m)
                    - self.nu * (self._d4m - 2.0 * k2 * self._d2m + k2 * k2 * self._d0m))
            bc = self._os_bc
        else:  # squire
            base = lam * self._d0m - self.nu * (self._d2m - k2 * self._d0m)
            bc = self._sq_bc
        A = base + xp.zeros((M, 1, 1))                        # broadcast → (M,Nz,Nz)
        A = A.copy()
        for r, row in bc.items():
            A[:, r, :] = xp.asarray(row)
        return A

    def _assemble_bands(self, kind, lam, msl=None):
        """Assemble the banded LHS directly as B[m, 4+off, i] = A[m, i, i+off]
        (kl=ku=4), WITHOUT ever forming the dense (M,Nz,Nz) operator.  This is the
        memory win: the build footprint is O(Nz·Nmodes) (the factor size, ∝ n³)
        instead of O(Nz²·Nmodes) (the dense operator, ∝ n⁴).

        Interior rows (matrix rows 2..nz ↔ nodes 1..nz-1) are pentadiagonal from
        the compact stencils d0/d2/d4 → bands 2..6.  The four boundary/closure
        rows (0, 1, nz+1, nz+2) are read straight out of the precomputed dense BC
        row templates (cheap, length-Nz vectors).  Bit-identical to extracting the
        bands from the dense build."""
        xp = self.xp
        Nz, nz = self.Nz, self.nz
        k2v = self._k2flat if msl is None else self._k2flat[msl]
        M = int(k2v.shape[0])
        k2 = k2v[:, None, None]                               # (M,1,1)
        d0 = xp.asarray(self.C['d0']); d2 = xp.asarray(self.C['d2'])  # (nz-1,5)
        if kind == 'os':
            d4 = xp.asarray(self.C['d4'])
            sten = (lam * (d2[None] - k2 * d0[None])
                    - self.nu * (d4[None] - 2.0 * k2 * d2[None] + k2 * k2 * d0[None]))
            bc = self._os_bc
        else:  # squire
            sten = lam * d0[None] - self.nu * (d2[None] - k2 * d0[None])
            bc = self._sq_bc
        # sten: (M, nz-1, 5), interior stencil for nodes iz=1..nz-1, offsets -2..2
        B = xp.zeros((M, _KL + _KU + 1, Nz))
        for j, off in enumerate((-2, -1, 0, 1, 2)):           # interior → rows 2..nz
            B[:, _KL + off, 2:nz + 1] = sten[:, :, j]
        for r, row in bc.items():                             # closure/identity rows
            rd = np.asarray(row)
            for off in range(-_KL, _KU + 1):
                col = r + off
                if 0 <= col < Nz and rd[col] != 0.0:
                    B[:, _KL + off, r] = rd[col]
        return B

    def _banded_matvec(self, B, x):
        """A·x from raw bands B (M,9,Nz): (B·x)[i] = Σ_off B[4+off,i]·x[i+off].
        Used by the conditioning guard in place of a dense matmul."""
        N = self.Nz
        out = self.xp.zeros_like(x)
        for off in range(-_KL, _KU + 1):
            d = _KL + off
            if off >= 0: out[:, :N - off] += B[:, d, :N - off] * x[:, off:]
            else:        out[:, -off:]    += B[:, d, -off:] * x[:, :N + off]
        return out

    def _factor_banded(self, B):
        """Equilibrated no-pivot banded LU of the raw band array B (M,9,Nz) from
        _assemble_bands.  Row equilibration (scale by 1/max|row|) makes the
        pivot-free banded LU match the dense solve to ~1e-9 (verified), so no
        per-mode pivoting is needed.  Returns (Bf, sc): Bf (9,Nz,M) band factors
        mode-fastest (kernel layout); sc (Nz,M) row scales."""
        xp = self.xp
        N, M, kl, ku = self.Nz, B.shape[0], _KL, _KU
        sc = 1.0 / xp.max(xp.abs(B), axis=1)                  # (M,N) row max over the 9 bands
        B = B * sc[:, None, :]                                # equilibrate rows (raw B preserved)
        for i in range(N):                                    # no-pivot banded LU
            piv = B[:, kl, i]
            for r in range(1, kl + 1):
                if i + r >= N: break
                mult = B[:, kl - r, i + r] / piv
                B[:, kl - r, i + r] = mult
                for c in range(1, ku + 1):
                    if i + c >= N: break
                    B[:, kl + (c - r), i + r] -= mult * B[:, kl + c, i]
        Bf = xp.ascontiguousarray(B.transpose(1, 2, 0))       # (9,N,M)
        return Bf, xp.ascontiguousarray(sc.T)                 # (N,M)

    def _banded_solve_vec(self, bf, sc, rhs):
        """Vectorised (non-kernel) banded forward/back solve for an (M,N) rhs given
        tile factors bf (9,N,M), sc (N,M).  Used by the tiled build's per-tile
        conditioning guard; mirrors the CPU path of _solve_banded."""
        kl, ku = _KL, _KU
        M, N = rhs.shape
        x = rhs * sc.T
        for i in range(N):
            for r in range(1, kl + 1):
                if i - r < 0: break
                x[:, i] -= bf[kl - r, i] * x[:, i - r]
        for i in range(N - 1, -1, -1):
            for c in range(1, ku + 1):
                if i + c >= N: break
                x[:, i] -= bf[kl + c, i] * x[:, i + c]
            x[:, i] /= bf[kl, i]
        return x

    def _guard_residual(self, B_raw, bf, sc, rng):
        """Equilibrated banded-solve residual for a random rhs (a near-singular
        breakdown check).  A·x is formed from the raw bands (no dense operator);
        measured in the row-equilibrated norm because the OS biharmonic rows scale
        like Δz_min^-4 and would otherwise dominate ||A x - b|| even for an
        accurate solve."""
        xp = self.xp
        M, N = B_raw.shape[0], self.Nz
        bt = xp.asarray(rng.standard_normal((M, N)))
        x = self._banded_solve_vec(bf, sc, bt.astype(complex))
        rowsc = sc.T
        resid = rowsc * (self._banded_matvec(B_raw, x.real) - bt)
        return float(xp.max(xp.abs(resid))) / float(xp.max(xp.abs(rowsc * bt)))

    def _build_factors(self):
        """Precompute banded LU factors of the OS/Squire LHS for each RK substep.
        For fixed dt these are constant (lam=C/dt only), so each substep solve is
        a banded sweep against the stored factors.  Rebuilt only when dt changes.

        The bands are assembled DIRECTLY from the compact stencils
        (_assemble_bands) — the dense (Nmodes,Nz,Nz) operator is never formed — so
        the build footprint is O(Nz·Nmodes) (∝ n³, the factor size) rather than
        O(Nz²·Nmodes) (∝ n⁴).  This is mode-independent: both performance and
        memory build the same way; there is no longer a large build-time transient
        to tile around."""
        xp = self.xp
        worst = 0.0
        rng = np.random.default_rng(0)
        for s in range(3):
            lam = _RK_C[s] / self.dt
            for kind, bf_list, sc_list in (('os', self._bf_os, self._sc_os),
                                           ('squire', self._bf_sq, self._sc_sq)):
                B = self._assemble_bands(kind, lam)           # raw bands, no dense
                bf, sc = self._factor_banded(B)
                worst = max(worst, self._guard_residual(B, bf, sc, rng))
                if self.fused:                                # five bands, column-wise
                    bf, sc = kernels.solve_table(xp, bf, sc), None
                bf_list[s], sc_list[s] = bf, sc
            # CFR: mean (0,0)-mode response to a unit pressure gradient — the
            # k²=0 Squire operator (a single mode, tiny dense solve).
            A0 = self._build_lhs('squire', lam, slice(0, 1))[0]
            zp = _RK_A[s] * xp.linalg.solve(A0, self._cfr_e)
            self._zeta_p[s] = zp
            self._cfr_denom[s] = float((self._bulk_w @ zp).real)
        if not np.isfinite(worst) or worst > 1e-3:
            raise RuntimeError(f"banded solve residual {worst:.2e} too large "
                               "(operator near-singular?)")
        self._factor_dt = self.dt
        # Return the (potentially large) factor-build transient to the device so
        # the pool's steady reservation tracks the live working set, not the
        # build high-water.  Performance mode's all-at-once build spikes ~6 GB at
        # 128^3; without this the pool would hold it resident for the whole run
        # (the build spike remains a momentary peak, but the *steady* footprint
        # drops to the working set).  One-time per build (rare on fixed dt).
        if self._mempool is not None:
            self._mempool.free_all_blocks()

    def _solve_banded(self, bf, sc, rhs):
        """Apply precomputed banded LU factors to rhs (Nkx,Nky,Nz) complex.
        Real and imag are solved as 2·Nmodes independent systems sharing `bf`.
        GPU: one fused RawKernel launch; CPU: a vectorised forward/back sweep.
        With the fused kernels `bf` is the tuple of kernels.solve_table (and sc None)."""
        xp = self.xp
        N, M = self.Nz, self.Nmodes
        if self.fused:
            x = xp.empty_like(rhs)
            self._run("solve", M, *bf, rhs, x, M, N)
            return x
        b = rhs.reshape(M, N)
        if self._fuse:                                        # GPU RawKernel path
            nsys = 2 * M
            b2 = xp.empty((N, nsys))
            b2[:, :M] = xp.ascontiguousarray(b.real.T)
            b2[:, M:] = xp.ascontiguousarray(b.imag.T)
            out = xp.empty_like(b2)
            tpb = 128
            _BANDED_KERNEL(((nsys + tpb - 1) // tpb,), (tpb,),
                           (bf, sc, b2, out, N, M, nsys))
            x = out[:, :M].T + 1j * out[:, M:].T
            return x.reshape(self.Nkx, self.Nky, N)
        # CPU fallback: vectorised over modes, sequential in z (kl=ku=4).
        kl, ku = _KL, _KU
        bs = b * sc.T                                         # row-scaled rhs (M,N)
        y = bs.copy()
        for i in range(N):
            for r in range(1, kl + 1):
                if i - r < 0: break
                y[:, i] -= bf[kl - r, i] * y[:, i - r]
        x = y
        for i in range(N - 1, -1, -1):
            for c in range(1, ku + 1):
                if i + c >= N: break
                x[:, i] -= bf[kl + c, i] * x[:, i + c]
            x[:, i] /= bf[kl, i]
        return x.reshape(self.Nkx, self.Nky, N)

    # ------------------------------------------------------------------
    def _assemble(self, stresses, w, zeta, old_w, old_z, lam, a, b):
        """Explicit forcings and right-hand sides of a substep: (Hw, Hz, rhs_w, rhs_z).

        rhs_w = lam·∇²w + ν∇⁴w + a·Hw − b·old_w,  rhs_z = lam·ζ + ν∇²ζ + a·Hz − b·old_z,
        zero in the boundary rows.  Hz[0,0] stores the mean forcing, streamwise + i·spanwise.
        CPG: it includes the pressure gradient.  CFR: that is solved for afterwards."""
        px, py = (0.0, 0.0) if self.cfr else (self._meanpx, self.meanpy)
        if self.fused:
            out = [self.xp.empty_like(w) for _ in range(4)]
            self._run("rhs", self.Nmodes, self._kx, self._ky, self._stencils,
                      *stresses, w, zeta, old_w, old_z, *out, float(lam), float(self.nu),
                      float(a), float(b), float(px), float(py),
                      self.Nmodes, self.Nz, self.Nky)
            return out

        k2 = self.k2[..., None]
        D0b, D2b, D4b = self.D0_b, self.D2_b, self.D4_b
        Hw, Hz, rhsu, rhsv = self._forcing(*stresses)
        Hz[0, 0, :] = rhsu[0, 0, :] + px + 1j * (rhsv[0, 0, :] + py)

        # z-operator·field products (each computed once, reused below)
        D0w = self._apply_band(D0b, w); D2w = self._apply_band(D2b, w)
        D4w = self._apply_band(D4b, w)
        D0z = self._apply_band(D0b, zeta); D2z = self._apply_band(D2b, zeta)
        rhs_w = self._k['rhsw'](lam, self.nu, k2, a, b, D0w, D2w, D4w, Hw, old_w)
        rhs_z = self._k['rhsz'](lam, self.nu, k2, a, b, D0z, D2z, Hz, old_z)
        for r in self._os_bc:
            rhs_w[:, :, r] = 0.0
        for r in self._sq_bc:
            rhs_z[:, :, r] = 0.0
        return Hw, Hz, rhs_w, rhs_z

    def step(self, state):
        """Advance (u,v,w) one full dt via the 3-substep IMEX RK."""
        xp = self.xp
        u, v, w = state['u'], state['v'], state['w']
        zeta = state['zeta']
        old_w = state.get('old_w', xp.zeros_like(w))
        old_z = state.get('old_z', xp.zeros_like(w))
        dt = self.dt

        if self.dt != self._factor_dt:                # adaptive dt → refactor
            self._build_factors()

        for s in range(3):
            C, a, b = _RK_C[s], _RK_A[s], _RK_B[s]
            lam = C / dt
            Hw, Hz, rhs_w, rhs_z = self._assemble(self.stresses(u, v, w), w, zeta,
                                                  old_w, old_z, lam, a, b)
            old_w = Hw; old_z = Hz

            w = self._solve_banded(self._bf_os[s], self._sc_os[s], rhs_w)
            zeta = self._solve_banded(self._bf_sq[s], self._sc_sq[s], rhs_z)

            if self.cfr:
                # zeta[0,0] is the zero-pressure-gradient mean response. Add the
                # unit-dP/dx streamwise response scaled to hit the target flow
                # rate; the spanwise mean evolves freely (no spanwise forcing).
                zeta0 = zeta[0, 0, :]
                # bulk0x and meanpx stay 0-d device scalars — no float() here, so
                # the substep loop issues no host sync (was 3 D->H syncs/step).
                bulk0x = (self._bulk_w @ zeta0).real
                self._meanpx = (self.meanflowx - bulk0x) / self._cfr_denom[s]
                self.meanpy = 0.0
                zeta[0, 0, :] = zeta0 + self._meanpx * self._zeta_p[s]
                # bake the solved streamwise gradient into the stored explicit term
                Hz[0, 0, :] += self._meanpx

            u, v = self._recover_uv(w, zeta)

        state.update(u=u, v=v, w=w, zeta=zeta, old_w=old_w, old_z=old_z)
        return state

    # ------------------------------------------------------------------
    def _recover_uv(self, w, zeta):
        """Recover (u,v) from (w, ζ) using continuity + vorticity definition.
        For k²≠0:   i·alpha·u + i·beta·v = -dw/dz   (continuity)
                    i·beta·u  - i·alpha·v = ζ        (vorticity def, CPL sign)
        Solve the 2×2 system per mode.  k²=0 (mean) handled separately."""
        xp = self.xp
        if self.fused:
            u, v = xp.empty_like(w), xp.empty_like(w)
            self._run("recover", self.Nmodes, self._kx, self._ky, self._deriv,
                      w, zeta, u, v, self.Nmodes, self.Nz, self.Nky)
            return u, v
        dwdz = self._apply_z(self.Dz_T, w)                    # (Nkx,Nky,Nz)
        ia, ib = self.ialpha[..., None], self.ibeta[..., None]
        k2 = self.k2[..., None]
        safe = xp.where(k2 > 0, k2, 1.0)
        # Continuity  iα·u + iβ·v = -dw/dz   and   vorticity  iβ·u - iα·v = ζ.
        # Cramer (det = α²+β² = k²):
        #   u = ( iα·dw/dz - iβ·ζ )/k²
        #   v = ( iβ·dw/dz + iα·ζ )/k²        (matches CPL linsolve recovery)
        u = xp.where(k2 > 0, (ia * dwdz - ib * zeta) / safe, 0.0)
        v = xp.where(k2 > 0, (ib * dwdz + ia * zeta) / safe, 0.0)
        # mean (0,0) mode: ζ[0,0] holds (mean_u + i·mean_v); unpack to u,v.
        u[0, 0, :] = zeta[0, 0, :].real
        v[0, 0, :] = zeta[0, 0, :].imag
        return u, v
