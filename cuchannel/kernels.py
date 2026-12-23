"""Fused column kernels: the wall-normal work of a substep in two GPU launches.

`rhs`      all z-stencils of a substep: from the six stresses, w and ζ to the explicit
           forcings Hw, Hz and the right-hand sides of the OS and Squire solves.
`recover`  dw/dz by a banded compact solve, then u and v.

One thread per Fourier mode walks its z-column, the contiguous axis, loading TILE levels
at a time: consecutive levels share a memory sector, so each load is used whole. The
stresses enter only through four combinations, formed once per level and kept in a
sliding window of registers. With α = kx, β = ky, k² = α² + β²:

    P = k² ww - α² uu - 2αβ uv - β² vv        Q = i (α uw + β vw)
    R = αβ (uu - vv) + (β² - α²) uv           S = i (α vw - β uw)
    Hw = D1 P + (D2 + k² D0) Q                Hz = D0 R + D1 S

The (0,0) mode of Hz holds rhsu + i·rhsv instead: S = -(uw + i vw), R = 0.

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
struct alignas(16) c2 { double re, im; };
FN c2 rd(const c2* p, int i, int N) {               // zero outside the column
  if (i >= 0 && i < N) return p[i];
  c2 z = {0.0, 0.0}; return z;
}
#define ACC(s, c, x) { s.re += (c) * x.re; s.im += (c) * x.im; }

// D: (N, 20) = D0, D1, D2, D4, five offsets -2..2 each; zero in the four boundary rows
FN void rhs_column(long m, int N, int NKY, const double* kx, const double* ky, const double* D,
                   const c2* uu, const c2* uv, const c2* vv, const c2* uw, const c2* vw, const c2* ww,
                   const c2* w, const c2* ze, const c2* old_w, const c2* old_z,
                   c2* Hw, c2* Hz, c2* rhs_w, c2* rhs_z,
                   double lam, double nu, double a, double b, double px, double py) {
  const double al = kx[m / NKY], be = ky[m % NKY];
  const double al2 = al * al, be2 = be * be, ab = al * be, k2 = al2 + be2;
  const double w0 = k2 * (nu * k2 - lam), w2 = lam - 2.0 * nu * k2, z0 = lam - nu * k2;
  const bool mean = (m == 0);
  const long o = m * N;
  uu += o; uv += o; vv += o; uw += o; vw += o; ww += o; w += o; ze += o; old_w += o; old_z += o;
  Hw += o; Hz += o; rhs_w += o; rhs_z += o;

  c2 P[TILE + 4], Q[TILE + 4], R[TILE + 4], S[TILE + 4], W[TILE + 4], Z[TILE + 4];
  // window entry j holds level i0 - 2 + j; load(j, k) fills it from level k
  #define LOAD(j, k) { \
    const c2 a1 = rd(uu, k, N), a2 = rd(uv, k, N), a3 = rd(vv, k, N); \
    const c2 a4 = rd(uw, k, N), a5 = rd(vw, k, N), a6 = rd(ww, k, N); \
    W[j] = rd(w, k, N); Z[j] = rd(ze, k, N); \
    P[j].re = k2 * a6.re - al2 * a1.re - 2.0 * ab * a2.re - be2 * a3.re; \
    P[j].im = k2 * a6.im - al2 * a1.im - 2.0 * ab * a2.im - be2 * a3.im; \
    Q[j].re = -(al * a4.im + be * a5.im); \
    Q[j].im = al * a4.re + be * a5.re; \
    if (mean) { \
      R[j].re = 0.0; R[j].im = 0.0; \
      S[j].re = a5.im - a4.re; S[j].im = -a4.im - a5.re; \
    } else { \
      R[j].re = ab * (a1.re - a3.re) + (be2 - al2) * a2.re; \
      R[j].im = ab * (a1.im - a3.im) + (be2 - al2) * a2.im; \
      S[j].re = be * a4.im - al * a5.im; \
      S[j].im = al * a5.re - be * a4.re; \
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
      c2 hw = {0.0, 0.0}, hz = {0.0, 0.0}, rw = {0.0, 0.0}, rz = {0.0, 0.0};
      if (i >= 2 && i < N - 2) {
        const double* d = D + 20 * i;
        UNROLL
        for (int s = 0; s < 5; s++) {
          const double d0 = d[s], d1 = d[5 + s], d2 = d[10 + s], d4 = d[15 + s];
          const double q = d2 + k2 * d0, lw = w0 * d0 + w2 * d2 + nu * d4, lz = z0 * d0 + nu * d2;
          ACC(hw, d1, P[j + s]) ACC(hw, q, Q[j + s])
          ACC(hz, d0, R[j + s]) ACC(hz, d1, S[j + s])
          ACC(rw, lw, W[j + s]) ACC(rz, lz, Z[j + s])
        }
      }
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
           const c2* R_ uu, const c2* R_ uv, const c2* R_ vv,
           const c2* R_ uw, const c2* R_ vw, const c2* R_ ww,
           const c2* R_ w, const c2* R_ ze, const c2* R_ old_w, const c2* R_ old_z,
           c2* R_ Hw, c2* R_ Hz, c2* R_ rhs_w, c2* R_ rhs_z,
           double lam, double nu, double a, double b, double px, double py,
           int M, int N, int NKY) {
  LAUNCH(rhs_column(m, N, NKY, kx, ky, D, uu, uv, vv, uw, vw, ww, w, ze, old_w, old_z,
                    Hw, Hz, rhs_w, rhs_z, lam, nu, a, b, px, py))
}
KERNEL recover(const double* R_ kx, const double* R_ ky, const double* R_ F,
               const c2* R_ w, const c2* R_ ze, c2* R_ u, c2* R_ v, int M, int N, int NKY) {
  LAUNCH(recover_column(m, N, NKY, kx, ky, F, w, ze, u, v))
}
'''


def stencil_table(D0, D1, D2, D4):
    """(Nz, 20) coefficients of `rhs` from the four (5, Nz) band arrays."""
    return np.ascontiguousarray(np.concatenate([D0, D1, D2, D4]).T)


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


def compile_gpu(cp, tile=2):
    """{'rhs', 'recover'}: compiled on their first launch."""
    mod = cp.RawModule(code=f"#define TILE {tile}\n" + SOURCE)
    return {k: mod.get_function(k) for k in ("rhs", "recover")}


def launch(kernel, M, *args, block=128):
    """One thread per Fourier mode; Python scalars go in with the kernel's types."""
    args = [np.float64(x) if isinstance(x, float) else np.int32(x) if isinstance(x, int) else x
            for x in args]
    kernel(((M + block - 1) // block,), (block,), tuple(args))
