"""Fused GPU kernels: the wall-normal work of a substep, and the dealiased stresses.

Wall-normal, four launches per substep
--------------------------------------
`rhs`      all z-stencils of a substep: from the stresses, w and ζ to the explicit
           forcings Hw, Hz and the right-hand sides of the OS and Squire solves.
`solve`    one OS or Squire system per mode, from its banded LU factors. The operators are
           pentadiagonal except for the first and the last row, whose closures reach four
           levels: five factors per point and four more per mode, no division.
`recover`  dw/dz by a banded compact solve, then u and v.

One thread per Fourier mode walks its z-column, the contiguous axis, loading TILE levels
at a time: consecutive levels share a memory sector, so each load is used whole. The
stresses enter only through four combinations, formed once per level and kept in a
sliding window of registers. With α = kx, β = ky, k² = α² + β², uu and vv standing for
uu - ww and vv - ww (the trace belongs to the pressure: it drops out of P and R):

    P = -(α² uu + 2αβ uv + β² vv)             Q = i (α uw + β vw)
    R = αβ (uu - vv) + (β² - α²) uv           S = i (α vw - β uw)
    Hw = D1 P + (D2 + k² D0) Q                Hz = D0 R + D1 S

The (0,0) mode of Hz holds rhsu + i·rhsv instead: S = -(uw + i vw), R = 0.

Dealiased stresses, class `Stresses`
------------------------------------
Five products need eight transforms: three velocities out, five stresses back. All
arrays keep z contiguous, and the transforms run along the first axis with a stride, so
nothing is transposed:

    `pad_y`     (kx, ky, z) -> (y, kx, z), zero-padded; only the resolved kx are kept
    FFT in y
    `pack_x`    -> (x, y, z), the whole spectrum of f(z) + i f(z + H), H = ceil(Nz/2)
    FFT in x    real and imaginary parts are the field at the levels z and z + H
    `products`  pointwise, in place
    FFT in x, `unpack_x`, FFT in y, `trim_y`: the way back, scaled once at the end

One complex transform of two packed levels is cheaper than two real ones.

Precision
---------
REAL is the type of the stresses and of all that acts on them: the transforms, the
products and the stencils that form Hw and Hz. With REAL = float (`precision: mixed`)
w, ζ, u, v, the stored forcings, the viscous terms and both solves stay in double.

The source is plain C++ apart from the launch wrappers: without __CUDACC__ it compiles
to loops over the columns, which is how the tests check the arithmetic on a CPU.
"""
from __future__ import annotations
import numpy as np

SOURCE = r'''
#ifndef TILE
#define TILE 2
#endif
#ifdef __CUDACC__
#define FN static __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#else
#define FN static inline
#define UNROLL
#endif
#ifndef REAL
#define REAL double
#endif
struct alignas(16) c2 { double re, im; };                    // evolved fields
struct alignas(2 * sizeof(REAL)) r2 { REAL re, im; };        // stresses, transforms
template <class T> FN T rd(const T* p, int i, int N) {        // zero outside the column
  if (i >= 0 && i < N) return p[i];
  T z = {0, 0}; return z;
}
#define ACC(s, c, x) { s.re += (c) * x.re; s.im += (c) * x.im; }

// D: (N, 20) = D0, D1, D2, D4, five offsets -2..2 each; zero in the four boundary rows
FN void rhs_column(long m, int N, int NKY, const double* kx, const double* ky, const double* D,
                   const r2* uu, const r2* uv, const r2* vv, const r2* uw, const r2* vw,
                   const c2* w, const c2* ze, const c2* old_w, const c2* old_z,
                   c2* Hw, c2* Hz, c2* rhs_w, c2* rhs_z,
                   double lam, double nu, double a, double b, double px, double py) {
  const double al = kx[m / NKY], be = ky[m % NKY];
  const double al2 = al * al, be2 = be * be, ab = al * be, k2 = al2 + be2;
  const double w0 = k2 * (nu * k2 - lam), w2 = lam - 2.0 * nu * k2, z0 = lam - nu * k2;
  const REAL al_ = al, be_ = be, al2_ = al2, be2_ = be2, ab_ = ab, dba = be2 - al2, k2_ = k2;
  const bool mean = (m == 0);
  const long o = m * N;
  uu += o; uv += o; vv += o; uw += o; vw += o; w += o; ze += o; old_w += o; old_z += o;
  Hw += o; Hz += o; rhs_w += o; rhs_z += o;

  r2 P[TILE + 4], Q[TILE + 4], R[TILE + 4], S[TILE + 4];
  c2 W[TILE + 4], Z[TILE + 4];
  // window entry j holds level i0 - 2 + j; load(j, k) fills it from level k
  #define LOAD(j, k) { \
    const r2 a1 = rd(uu, k, N), a2 = rd(uv, k, N), a3 = rd(vv, k, N); \
    const r2 a4 = rd(uw, k, N), a5 = rd(vw, k, N); \
    W[j] = rd(w, k, N); Z[j] = rd(ze, k, N); \
    P[j].re = -(al2_ * a1.re + 2 * ab_ * a2.re + be2_ * a3.re); \
    P[j].im = -(al2_ * a1.im + 2 * ab_ * a2.im + be2_ * a3.im); \
    Q[j].re = -(al_ * a4.im + be_ * a5.im); \
    Q[j].im = al_ * a4.re + be_ * a5.re; \
    if (mean) { \
      R[j].re = 0; R[j].im = 0; \
      S[j].re = a5.im - a4.re; S[j].im = -a4.im - a5.re; \
    } else { \
      R[j].re = ab_ * (a1.re - a3.re) + dba * a2.re; \
      R[j].im = ab_ * (a1.im - a3.im) + dba * a2.im; \
      S[j].re = be_ * a4.im - al_ * a5.im; \
      S[j].im = al_ * a5.re - be_ * a4.re; \
    } }
  UNROLL
  for (int j = 0; j < 4; j++) LOAD(j, j - 2)
  for (int i0 = 0; i0 < N; i0 += TILE) {
    UNROLL
    for (int j = 0; j < TILE; j++) LOAD(j + 4, i0 + j + 2)
    UNROLL
    for (int j = 0; j < TILE; j++) {
      const int i = i0 + j;
      if (i >= N) break;
      r2 fw = {0, 0}, fz = {0, 0};
      c2 rw = {0.0, 0.0}, rz = {0.0, 0.0};
      if (i >= 2 && i < N - 2) {
        const double* d = D + 20 * i;
        UNROLL
        for (int s = 0; s < 5; s++) {
          const double d0 = d[s], d1 = d[5 + s], d2 = d[10 + s], d4 = d[15 + s];
          const REAL s0 = d0, s1 = d1, q = (REAL)d2 + k2_ * s0;
          const double lw = w0 * d0 + w2 * d2 + nu * d4, lz = z0 * d0 + nu * d2;
          ACC(fw, s1, P[j + s]) ACC(fw, q, Q[j + s])
          ACC(fz, s0, R[j + s]) ACC(fz, s1, S[j + s])
          ACC(rw, lw, W[j + s]) ACC(rz, lz, Z[j + s])
        }
      }
      c2 hw = {fw.re, fw.im}, hz = {fz.re, fz.im};
      if (mean) { hz.re += px; hz.im += py; }
      if (i >= 2 && i < N - 2) {                     // boundary rows: homogeneous
        const c2 ow = old_w[i], oz = old_z[i];
        rw.re += a * hw.re - b * ow.re; rw.im += a * hw.im - b * ow.im;
        rz.re += a * hz.re - b * oz.re; rz.im += a * hz.im - b * oz.im;
      }
      Hw[i] = hw; Hz[i] = hz; rhs_w[i] = rw; rhs_z[i] = rz;
    }
    UNROLL
    for (int j = 0; j < 4; j++) {
      P[j] = P[j + TILE]; Q[j] = Q[j + TILE]; R[j] = R[j + TILE];
      S[j] = S[j + TILE]; W[j] = W[j + TILE]; Z[j] = Z[j + TILE];
    }
  }
}

// lo: (M, N, 3) = g, l1, l2 and up: (M, N, 2) = u1, u2, scaled so that U has a unit
// diagonal, g the scale of the right-hand side; ends: (M, 4) = l3, l4 of the last row, u3, u4
// of the first. Real factors, complex right-hand side.
FN void solve_column(long m, int N, const double* lo, const double* up, const double* ends,
                     const c2* b, c2* x) {
  const long o = m * N;
  lo += 3 * o; up += 2 * o; ends += 4 * m; b += o; x += o;
  c2 y1 = {0.0, 0.0}, y2 = {0.0, 0.0};
  for (int i0 = 0; i0 < N; i0 += TILE) {             // up: L
    c2 B[TILE]; double G[TILE], L1[TILE], L2[TILE];
    UNROLL
    for (int j = 0; j < TILE; j++) {
      const int i = i0 + j;
      B[j] = rd(b, i, N);
      const bool in = i < N;
      G[j] = in ? lo[3 * i] : 0.0; L1[j] = in ? lo[3 * i + 1] : 0.0; L2[j] = in ? lo[3 * i + 2] : 0.0;
    }
    UNROLL
    for (int j = 0; j < TILE; j++) {
      const int i = i0 + j;
      if (i >= N) break;
      c2 y = {G[j] * B[j].re, G[j] * B[j].im};
      ACC(y, -L1[j], y1) ACC(y, -L2[j], y2)
      if (i == N - 1) { ACC(y, -ends[0], x[N - 4]) ACC(y, -ends[1], x[N - 5]) }
      y2 = y1; y1 = y;
      x[i] = y;
    }
  }
  c2 x1 = {0.0, 0.0}, x2 = {0.0, 0.0};
  for (int i0 = ((N - 1) / TILE) * TILE; i0 >= 0; i0 -= TILE) {   // down: U
    c2 Y[TILE]; double U1[TILE], U2[TILE];
    UNROLL
    for (int j = 0; j < TILE; j++) {
      const int i = i0 + j;
      Y[j] = rd(x, i, N);
      const bool in = i < N;
      U1[j] = in ? up[2 * i] : 0.0; U2[j] = in ? up[2 * i + 1] : 0.0;
    }
    UNROLL
    for (int j = TILE - 1; j >= 0; j--) {
      const int i = i0 + j;
      if (i >= N) continue;
      c2 y = Y[j];
      ACC(y, -U1[j], x1) ACC(y, -U2[j], x2)
      if (i == 0) { ACC(y, -ends[2], x[3]) ACC(y, -ends[3], x[4]) }
      x2 = x1; x1 = y;
      x[i] = y;
    }
  }
}

// F: (N, 9) = D1 (five entries), l1, l2, u1, u2, rows scaled so that U has a unit diagonal.
// The first and last two rows take their five entries from the five end levels.
// u holds the intermediate solution between the two sweeps.
FN void recover_column(long m, int N, int NKY, const double* kx, const double* ky, const double* F,
                       const c2* w, const c2* ze, c2* u, c2* v) {
  const double al = kx[m / NKY], be = ky[m % NKY], k2 = al * al + be * be;
  const bool mean = (m == 0);
  const double ik2 = mean ? 0.0 : 1.0 / k2, ca = al * ik2, cb = be * ik2;
  const long o = m * N;
  w += o; ze += o; u += o; v += o;

  c2 W[TILE + 4], y1 = {0.0, 0.0}, y2 = {0.0, 0.0};
  UNROLL
  for (int j = 0; j < 4; j++) W[j] = rd(w, j - 2, N);
  for (int i0 = 0; i0 < N; i0 += TILE) {             // up: D1 w, then L
    UNROLL
    for (int j = 0; j < TILE; j++) W[j + 4] = rd(w, i0 + j + 2, N);
    UNROLL
    for (int j = 0; j < TILE; j++) {
      const int i = i0 + j;
      if (i >= N) break;
      const double* f = F + 9 * i;
      c2 y = {0.0, 0.0};
      if (i < 2 || i >= N - 2) {
        const c2* e = w + (i < 2 ? 0 : N - 5);
        UNROLL
        for (int s = 0; s < 5; s++) ACC(y, f[s], e[s])
      } else {
        UNROLL
        for (int s = 0; s < 5; s++) ACC(y, f[s], W[j + s])
      }
      ACC(y, -f[5], y1) ACC(y, -f[6], y2)
      y2 = y1; y1 = y;
      u[i] = y;
    }
    UNROLL
    for (int j = 0; j < 4; j++) W[j] = W[j + TILE];
  }
  c2 x1 = {0.0, 0.0}, x2 = {0.0, 0.0};
  for (int i0 = ((N - 1) / TILE) * TILE; i0 >= 0; i0 -= TILE) {   // down: U, then u and v
    c2 Y[TILE], Z[TILE];
    UNROLL
    for (int j = 0; j < TILE; j++) { Y[j] = rd(u, i0 + j, N); Z[j] = rd(ze, i0 + j, N); }
    UNROLL
    for (int j = TILE - 1; j >= 0; j--) {
      const int i = i0 + j;
      if (i >= N) continue;
      const double* f = F + 9 * i;
      c2 x = Y[j];
      ACC(x, -f[7], x1) ACC(x, -f[8], x2)
      x2 = x1; x1 = x;
      c2 uo, vo;
      if (mean) {
        uo.re = Z[j].re; uo.im = 0.0; vo.re = Z[j].im; vo.im = 0.0;
      } else {                                       // u = i(α dw/dz - β ζ)/k², v = i(β dw/dz + α ζ)/k²
        uo.re = cb * Z[j].im - ca * x.im; uo.im = ca * x.re - cb * Z[j].re;
        vo.re = -(cb * x.im + ca * Z[j].im); vo.im = cb * x.re + ca * Z[j].re;
      }
      u[i] = uo; v[i] = vo;
    }
  }
}

// -- dealiased transforms: one thread per output point, z contiguous everywhere --

// (kx, ky, z) -> (y, kx, z): zero-pad ky from NY to NYD and split both Nyquist modes
FN void pad_y_point(long t, const c2* a, r2* out, int NKX, int NY, int NYD, int N) {
  const int z = t % N, kx = (t / N) % NKX, y = t / ((long)N * NKX), h = NY / 2;
  r2 r = {0, 0};
  if (y <= h || y >= NYD - h) {
    const int ky = y <= h ? y : NY - NYD + y;
    double f = (y == h || y == NYD - h) ? 0.5 : 1.0;
    if (kx == NKX - 1) f *= 0.5;
    const c2 g = a[((long)kx * NY + ky) * N + z];
    r.re = g.re * f; r.im = g.im * f;
  }
  out[t] = r;
}

// (y, kx, z) -> (kx, y, z), all NXD modes of f(z) + i f(z + H)
FN void pack_x_point(long t, const r2* a, r2* out, int NKX, int NXD, int NYD, int N, int H) {
  const int z = t % H, y = (t / H) % NYD, k = t / ((long)H * NYD);
  r2 r = {0, 0};
  if (k < NKX || k > NXD - NKX) {
    const r2* p = a + ((long)y * NKX + (k < NKX ? k : NXD - k)) * N;
    r2 f = p[z], g = {0, 0};
    if (z + H < N) g = p[z + H];
    const REAL s = k == 0 ? 0 : k < NKX ? 1 : -1;            // the mean is real, k < 0 conjugate
    r.re = f.re - s * g.im; r.im = s * f.im + g.re;
  }
  out[t] = r;
}

// (kx, y, z) -> (y, kx, z): separate the two levels, keep the resolved kx
FN void unpack_x_point(long t, const r2* a, r2* out, int NKX, int NXD, int NYD, int N, int H) {
  const int z = t % N, k = (t / N) % NKX, y = t / ((long)N * NKX), zh = z < H ? z : z - H;
  const r2 f = a[((long)k * NYD + y) * H + zh], g = a[((long)(k ? NXD - k : 0) * NYD + y) * H + zh];
  const REAL half = 0.5;
  r2 r;
  if (z < H) { r.re = half * (f.re + g.re); r.im = half * (f.im - g.im); }
  else       { r.re = half * (f.im + g.im); r.im = half * (g.re - f.re); }
  out[t] = r;
}

// (y, kx, z) -> (kx, ky, z): keep the resolved ky, recombine the Nyquist modes, scale
FN void trim_y_point(long t, const r2* a, r2* out, double scale, int NKX, int NY, int NYD, int N) {
  const int z = t % N, ky = (t / N) % NY, kx = t / ((long)N * NY), h = NY / 2;
  const REAL f = kx == NKX - 1 ? 2.0 * scale : scale;
  r2 r = a[((long)(ky <= h ? ky : NYD - NY + ky) * NKX + kx) * N + z];
  if (ky == h) { const r2 g = a[((long)(NYD - h) * NKX + kx) * N + z]; r.re += g.re; r.im += g.im; }
  r.re *= f; r.im *= f;
  out[t] = r;
}

// real and imaginary parts are two independent levels
FN r2 mul(r2 a, r2 b) { r2 r = {a.re * b.re, a.im * b.im}; return r; }
FN r2 dif(r2 a, r2 w) { r2 r = {(a.re - w.re) * (a.re + w.re), (a.im - w.im) * (a.im + w.im)}; return r; }

#ifdef __CUDACC__
#define LAUNCH(call) long m = (long)blockIdx.x * blockDim.x + threadIdx.x; if (m < M) call;
#define KERNEL extern "C" __global__ void
#define R_ __restrict__
#else
#define LAUNCH(call) for (long m = 0; m < M; m++) call;
#define KERNEL extern "C" void
#define R_
#endif
KERNEL rhs(const double* R_ kx, const double* R_ ky, const double* R_ D,
           const r2* R_ uu, const r2* R_ uv, const r2* R_ vv,
           const r2* R_ uw, const r2* R_ vw,
           const c2* R_ w, const c2* R_ ze, const c2* R_ old_w, const c2* R_ old_z,
           c2* R_ Hw, c2* R_ Hz, c2* R_ rhs_w, c2* R_ rhs_z,
           double lam, double nu, double a, double b, double px, double py,
           int M, int N, int NKY) {
  LAUNCH(rhs_column(m, N, NKY, kx, ky, D, uu, uv, vv, uw, vw, w, ze, old_w, old_z,
                    Hw, Hz, rhs_w, rhs_z, lam, nu, a, b, px, py))
}
KERNEL solve(const double* R_ lo, const double* R_ up, const double* R_ ends,
             const c2* R_ b, c2* R_ x, int M, int N) {
  LAUNCH(solve_column(m, N, lo, up, ends, b, x))
}
KERNEL recover(const double* R_ kx, const double* R_ ky, const double* R_ F,
               const c2* R_ w, const c2* R_ ze, c2* R_ u, c2* R_ v, int M, int N, int NKY) {
  LAUNCH(recover_column(m, N, NKY, kx, ky, F, w, ze, u, v))
}
KERNEL pad_y(const c2* R_ a, r2* R_ out, int M, int NKX, int NY, int NYD, int N) {
  LAUNCH(pad_y_point(m, a, out, NKX, NY, NYD, N))
}
KERNEL pack_x(const r2* R_ a, r2* R_ out, int M, int NKX, int NXD, int NYD, int N, int H) {
  LAUNCH(pack_x_point(m, a, out, NKX, NXD, NYD, N, H))
}
KERNEL unpack_x(const r2* R_ a, r2* R_ out, int M, int NKX, int NXD, int NYD, int N, int H) {
  LAUNCH(unpack_x_point(m, a, out, NKX, NXD, NYD, N, H))
}
KERNEL trim_y(const r2* R_ a, r2* R_ out, double scale, int M, int NKX, int NY, int NYD, int N) {
  LAUNCH(trim_y_point(m, a, out, scale, NKX, NY, NYD, N))
}
// u, v, w -> uu - ww, uv, vv - ww in their place, uw, vw
KERNEL products(r2* R_ u, r2* R_ v, r2* R_ w, r2* R_ uw, r2* R_ vw, int M) {
  LAUNCH({ const r2 a = u[m]; const r2 b = v[m]; const r2 c = w[m];
           u[m] = dif(a, c); v[m] = mul(a, b); w[m] = dif(b, c); uw[m] = mul(a, c); vw[m] = mul(b, c); })
}
KERNEL product(const r2* a, const r2* b, r2* R_ out, int M) { LAUNCH(out[m] = mul(a[m], b[m])) }
KERNEL difference(const r2* a, const r2* w, r2* R_ out, int M) { LAUNCH(out[m] = dif(a[m], w[m])) }
'''


def stencil_table(D0, D1, D2, D4):
    """(Nz, 20) coefficients of `rhs` from the four (5, Nz) band arrays."""
    return np.ascontiguousarray(np.concatenate([D0, D1, D2, D4]).T)


def solve_table(xp, Bf, sc):
    """(lo, up, ends) of `solve` from equilibrated LU factors: Bf (9, N, M), unit L below
    band 4, U from band 4 up, and the row scales sc (N, M)."""
    N, M = sc.shape
    d = Bf[4]
    low = lambda r: xp.concatenate([xp.zeros((r, M)), Bf[4 - r, r:] * d[:-r] / d[r:]])
    if float(max(abs(Bf[:2, :-1]).max(), abs(Bf[7:, 1:]).max())) != 0.0:
        raise RuntimeError("OS/Squire factors are not pentadiagonal inside the domain")
    lo = xp.ascontiguousarray(xp.stack([sc / d, low(1), low(2)]).transpose(2, 1, 0))
    up = xp.ascontiguousarray(xp.stack([Bf[5] / d, Bf[6] / d]).transpose(2, 1, 0))
    ends = xp.stack([low(3)[-1], low(4)[-1], Bf[7, 0] / d[0], Bf[8, 0] / d[0]], axis=1)
    return lo, up, xp.ascontiguousarray(ends)


def derivative_table(C, nz):
    """(Nz, 9) coefficients of `recover`: the compact relation D0 f' = D1 f with D0
    factored once, without pivoting (it is well conditioned, cond ≈ 3)."""
    N = nz + 3
    lo2, lo1, dia, up1, up2 = np.zeros((5, N))
    dia[:] = 1.0                                     # end rows: f' given by a closure
    lo2[2:N - 2], lo1[2:N - 2], dia[2:N - 2], up1[2:N - 2], up2[2:N - 2] = C['d0'].T
    D1 = np.zeros((N, 5))
    D1[2:N - 2] = C['d1']
    D1[0], D1[1], D1[N - 2], D1[N - 1] = C['d14m1'], C['d140'], C['d14n'], C['d14np1']
    for i in range(N):                               # L D U, U with a unit diagonal
        if i >= 2:
            lo1[i] -= lo2[i] * up1[i - 2]
            dia[i] -= lo2[i] * up2[i - 2]
        if i >= 1:
            dia[i] -= lo1[i] * up1[i - 1]
            up1[i] -= lo1[i] * up2[i - 1]
        up1[i] /= dia[i]; up2[i] /= dia[i]
    return np.ascontiguousarray(
        np.column_stack([D1, lo1, lo2, dia * up1, dia * up2]) / dia[:, None])


class Stresses:
    """(uu - ww, uv, vv - ww, uw, vw), dealiased and spectral, from spectral u, v, w.

    run(name, n, *args) launches a kernel over n points; fft(a, sign) transforms `a` in
    place along its first axis, unnormalised. `hold_all`: form the five products in one
    launch, five arrays at once; otherwise one at a time, in a fourth array. `ctype`:
    complex type of the transforms and of the result, matching the kernels' REAL."""

    def __init__(self, xp, run, fft, Nx, Ny, Nz, Nxd, Nyd, hold_all=True,
                 ctype=np.complex128):
        self.xp, self.run, self.fft, self.hold_all = xp, run, fft, hold_all
        self.Nkx, self.Ny, self.Nz, self.Nxd, self.Nyd = Nx // 2 + 1, Ny, Nz, Nxd, Nyd
        self.H, self.ctype = (Nz + 1) // 2, ctype

    def _physical(self, f, half, out):
        self.run("pad_y", half.size, f, half, half.size, self.Nkx, self.Ny, self.Nyd, self.Nz)
        self.fft(half, +1)
        self.run("pack_x", out.size, half, out, out.size,
                 self.Nkx, self.Nxd, self.Nyd, self.Nz, self.H)
        self.fft(out, +1)
        return out

    def _spectral(self, p, half):
        out = self.xp.empty((self.Nkx, self.Ny, self.Nz), self.ctype)
        self.fft(p, -1)
        self.run("unpack_x", half.size, p, half, half.size,
                 self.Nkx, self.Nxd, self.Nyd, self.Nz, self.H)
        self.fft(half, -1)
        self.run("trim_y", out.size, half, out, 1.0 / (self.Nxd * self.Nyd), out.size,
                 self.Nkx, self.Ny, self.Nyd, self.Nz)
        return out

    def __call__(self, u, v, w):
        half = self.xp.empty((self.Nyd, self.Nkx, self.Nz), self.ctype)
        phys = lambda: self.xp.empty((self.Nxd, self.Nyd, self.H), self.ctype)
        u, v, w = (self._physical(f, half, phys()) for f in (u, v, w))
        n = u.size
        if self.hold_all:
            uw, vw = phys(), phys()
            self.run("products", n, u, v, w, uw, vw, n)
            return tuple(self._spectral(p, half) for p in (u, v, w, uw, vw))
        p, out = phys(), []
        for name, a, b in (("difference", u, w), ("product", u, v), ("difference", v, w),
                           ("product", u, w), ("product", v, w)):
            self.run(name, n, a, b, p, n)
            out.append(self._spectral(p, half))
        return tuple(out)


class StridedFFT:
    """In-place complex cuFFT along the first axis, plans kept per shape."""

    def __init__(self):
        self._plans = {}

    def __call__(self, a, sign):
        from cupy.cuda import cufft
        n, batch = a.shape[0], a.size // a.shape[0]
        key = n, batch, cufft.CUFFT_C2C if a.dtype == np.complex64 else cufft.CUFFT_Z2Z
        if key not in self._plans:
            self._plans[key] = cufft.PlanNd((n,), (n,), batch, 1, (n,), batch, 1,
                                            key[2], batch, 'C', 0, None)
        self._plans[key].fft(a, a, cufft.CUFFT_INVERSE if sign > 0 else cufft.CUFFT_FORWARD)


def compile_gpu(cp, real="double", tile=2):
    """run(name, n, *args): launch a kernel, one thread per column or point. Python
    scalars go in with the kernel's types."""
    mod = cp.RawModule(code=f"#define TILE {tile}\n#define REAL {real}\n" + SOURCE)
    funcs = {}

    def run(name, n, *args, block=128):
        if name not in funcs:
            funcs[name] = mod.get_function(name)
        args = [np.float64(x) if isinstance(x, float) else np.int32(x) if isinstance(x, int)
                else x for x in args]
        funcs[name](((n + block - 1) // block,), (block,), tuple(args))
    return run
