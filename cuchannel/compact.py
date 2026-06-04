"""
4th-order compact finite differences on a wall-clustered (tanh) mesh.

Port of the `setup_derivatives` / D0..D4 machinery in Luchini & Quadrio's
scddns.cpl.  The wall-normal direction uses a colocated 5-point (±2) compact
scheme: derivatives are obtained implicitly by solving a banded system

        D0 · f^(k)  =  Dk · f

where D0 is the compact "mass" operator and Dk (k=1,2,4) are the explicit
right-hand-side stencils.  All stencil weights come from local polynomial
fits to the actual mesh coordinates, so the scheme is 4th-order on the
non-uniform grid without any analytic mapping.

Index convention (matches the CPL code):
    mesh nodes  z[iz],  iz = -1 .. nz+1     (walls at iz=0 and iz=nz)
    ghost nodes iz=-1 and iz=nz+1 used only for boundary closures.
    stencil offset s = -2..2  →  neighbour node iz+s.

This module is pure-CPU/numpy (setup is done once); the resulting banded
matrices are uploaded to the device by the solver.
"""
from __future__ import annotations
import numpy as np


def make_mesh(nz: int, htcoeff: float, zmin: float = 0.0, zmax: float = 2.0) -> np.ndarray:
    """Wall-clustered tanh mesh, z[-1 .. nz+1] returned as a length-(nz+3) array
    indexed so that element k corresponds to node iz = k-1 (i.e. z_arr[0]=z[-1]).

    z(i) = zmin + ½(zmax-zmin)·[ tanh(h·(2i/nz − 1))/tanh(h) + 1 ],  i=-1..nz+1
    (htcoeff=h controls clustering; h→0 gives a uniform mesh.)
    """
    i = np.arange(-1, nz + 2, dtype=np.float64)            # -1 .. nz+1
    if htcoeff > 1e-12:
        z = zmin + 0.5 * (zmax - zmin) * (
            np.tanh(htcoeff * (2.0 * i / nz - 1.0)) / np.tanh(htcoeff) + 1.0)
    else:
        z = zmin + (zmax - zmin) * i / nz
    return z


def _zget(z_arr, iz):
    """z at node iz (iz from -1), with z_arr[0] == z[-1]."""
    return z_arr[iz + 1]


def _solve5(M, t):
    """Solve a 5x5 linear system (numpy)."""
    return np.linalg.solve(M, t)


def compact_coeffs(z_arr: np.ndarray, nz: int) -> dict:
    """
    Build all compact-difference stencils.

    Returns a dict with:
      d0, d1, d2, d4 : (nz-1, 5) arrays — interior stencils for nodes iz=1..nz-1
                       (row r ↔ iz=r+1, columns are offsets s=-2..2)
      d040, d140     : (5,) wall closures at iz=0   (value / 1st-deriv)
      d14m1          : (5,) 1st-deriv closure at ghost iz=-1
      d04n, d14n     : (5,) wall closures at iz=nz
      d14np1         : (5,) 1st-deriv closure at ghost iz=nz+1
    """
    d0 = np.zeros((nz - 1, 5)); d1 = np.zeros((nz - 1, 5))
    d2 = np.zeros((nz - 1, 5)); d4 = np.zeros((nz - 1, 5))

    pows = np.arange(4, -1, -1)              # [4,3,2,1,0] = (4-i) for i=0..4
    for iz in range(1, nz):
        z0 = _zget(z_arr, iz)
        dz = np.array([_zget(z_arr, iz + s) - z0 for s in (-2, -1, 0, 1, 2)])  # (5,)

        # Solve the polynomial-fit systems in *scaled* offsets ξ = dz/h, where
        # h = max|dz| is the local mesh scale.  The matrix M(i,j)=dz_j^(4-i) is a
        # monomial Vandermonde whose conditioning is ~ (dzmax/dzmin)^4 times a
        # baseline ~ h^4 from the unscaled powers; on a clustered mesh this hits
        # 1e16 and goes singular.  Scaling makes the entries O(1) (cond ~ 30,
        # flat in stretching) while the RHS is rescaled by matching powers of h
        # so the *solved weights come out in physical units, unchanged*.
        h = np.abs(dz).max()
        dn = dz / h                          # O(1) offsets
        M = dn[None, :] ** pows[:, None]     # (5,5)  scaled Vandermonde

        # d4: M d4 = t,  t(0)=24  (extracts the 4th derivative; /h^4 in ξ-space)
        t = np.zeros(5); t[0] = 24.0 * h ** (-4)
        d4r = _solve5(M, t)

        # d0 (compact mass operator):
        #   M0hat(i,j) = (5-i)(6-i)(7-i)(8-i)·dn_j^(4-i)
        #   t0(i)      = h^4 · Σ_j d4(j)·dn_j^(8-i)
        ifac = np.arange(5)
        c = (5 - ifac) * (6 - ifac) * (7 - ifac) * (8 - ifac)        # (5,)
        M0 = c[:, None] * M
        powt = np.arange(8, 3, -1)           # (8-i) for i=0..4 → [8,7,6,5,4]
        t0 = h ** 4 * (d4r[None, :] * (dn[None, :] ** powt[:, None])).sum(axis=1)
        d0r = _solve5(M0, t0)

        # d2: M d2 = t2,  t2(i)=h^-2 Σ_j d0(j)(4-i)(3-i)dn_j^(2-i)  for i=0,1,2
        t2 = np.zeros(5)
        for i in range(3):
            p = 2 - i
            t2[i] = h ** (-2) * ((4 - i) * (3 - i) * d0r * (dn ** p)).sum()
        d2r = _solve5(M, t2)

        # d1: M d1 = t1,  t1(i)=h^-1 Σ_j d0(j)(4-i)dn_j^(3-i)  for i=0,1,2,3
        t1 = np.zeros(5)
        for i in range(4):
            p = 3 - i
            t1[i] = h ** (-1) * ((4 - i) * d0r * (dn ** p)).sum()
        d1r = _solve5(M, t1)

        r = iz - 1
        d0[r] = d0r; d1[r] = d1r; d2[r] = d2r; d4[r] = d4r

    # ---- boundary closures (one-sided 1st-derivative & value stencils) ----
    def closure_1stderiv(center_node, base_node):
        # M(i,j) = (z(base+j) - z(center))^(4-i), t(3)=1 → 1st-deriv stencil.
        # Same offset scaling as the interior: ξ=dz/h, t(3) → 1/h in ξ-space.
        z0 = _zget(z_arr, center_node)
        dz = np.array([_zget(z_arr, base_node + j) - z0 for j in range(5)])
        h = np.abs(dz).max()
        dn = dz / h
        M = dn[None, :] ** pows[:, None]
        t = np.zeros(5); t[3] = 1.0 * h ** (-1)
        return _solve5(M, t)

    # d140: 1st-deriv at iz=0 using nodes -1..3  (deriv routine: f0(1+i), i=-2..2)
    d140 = closure_1stderiv(center_node=0,  base_node=-1)
    # d14m1: 1st-deriv at iz=-1 using nodes -1..3
    d14m1 = closure_1stderiv(center_node=-1, base_node=-1)
    # d14n: 1st-deriv at iz=nz using nodes nz-3..nz+1
    d14n = closure_1stderiv(center_node=nz,   base_node=nz - 3)
    # d14np1: 1st-deriv at iz=nz+1 using nodes nz-3..nz+1
    d14np1 = closure_1stderiv(center_node=nz + 1, base_node=nz - 3)

    # value closures: d04n picks node value at nz, d040 at 0 (simple selectors)
    d04n = np.zeros(5); d04n[1] = 1.0      # CPL: d04n(1)=1
    d040 = np.zeros(5); d040[-1] = 1.0     # CPL: d040(-1)=1  (index -1 → element 4? )

    return dict(d0=d0, d1=d1, d2=d2, d4=d4,
                d040=d040, d140=d140, d14m1=d14m1,
                d04n=d04n, d14n=d14n, d14np1=d14np1)


# ---------------------------------------------------------------------------
# Dense operator assembly over nodes iz=-1..nz+1  (size N = nz+3).
# Matrix row r ↔ node iz = r-1.  These are built once on the CPU; the solver
# batches the per-mode systems on the device.
# ---------------------------------------------------------------------------

def _node_row(iz):       # matrix row index for node iz
    return iz + 1


def _interior_rows(A, stencil, nz):
    """Fill interior rows iz=1..nz-1 with a (nz-1,5) offset-(-2..2) stencil."""
    for iz in range(1, nz):
        r = _node_row(iz)
        for s in range(-2, 3):
            A[r, _node_row(iz + s)] = stencil[iz - 1, s + 2]


def _closure_row(A, row_node, base_node, coeffs5):
    """Set matrix row for `row_node` to the 5-pt stencil `coeffs5` acting on
    nodes base_node .. base_node+4."""
    r = _node_row(row_node)
    A[r, :] = 0.0
    for j in range(5):
        A[r, _node_row(base_node + j)] = coeffs5[j]


def deriv_matrix(coeffs: dict, nz: int) -> np.ndarray:
    """
    Explicit wall-normal 1st-derivative matrix Dz (N×N): (Dz @ f)[node] = df/dz.

    Compact relation D0·f' = D1·f.  We assemble D0full and D1full with matching
    boundary closures, then return Dz = D0full⁻¹ · D1full (precomputed once —
    same for every Fourier mode).
        interior rows : d0 / d1 stencils
        node -1  : 1st-deriv closure d14m1   (nodes -1..3)
        node  0  : 1st-deriv closure d140    (nodes -1..3)
        node nz  : 1st-deriv closure d14n    (nodes nz-3..nz+1)
        node nz+1: 1st-deriv closure d14np1  (nodes nz-3..nz+1)
    D0full boundary rows are identity so f'(boundary)=closure·f.
    """
    N = nz + 3
    D0 = np.zeros((N, N)); D1 = np.zeros((N, N))
    _interior_rows(D0, coeffs['d0'], nz)
    _interior_rows(D1, coeffs['d1'], nz)
    for node in (-1, 0):
        D0[_node_row(node), _node_row(node)] = 1.0
    for node in (nz, nz + 1):
        D0[_node_row(node), _node_row(node)] = 1.0
    _closure_row(D1, -1,     -1,      coeffs['d14m1'])
    _closure_row(D1, 0,      -1,      coeffs['d140'])
    _closure_row(D1, nz,     nz - 3,  coeffs['d14n'])
    _closure_row(D1, nz + 1, nz - 3,  coeffs['d14np1'])
    return np.linalg.solve(D0, D1)


def os_matrix(coeffs: dict, nz: int, k2: float, lam: float, nu: float) -> np.ndarray:
    """
    Orr–Sommerfeld (wall-normal velocity w) operator, dense (N×N):

        interior:  Σ_s [ λ(d2−k²d0) − ν(d4 − 2k²d2 + k⁴d0) ]_s · w(iz+s) = rhs
        BCs:       w(0)=w(nz)=0   and   dw/dz(0)=dw/dz(nz)=0.

    The two no-penetration BCs go on the wall rows (nodes 0, nz); the two
    no-slip BCs go on the ghost rows (nodes -1, nz+1) via the 1st-deriv
    closures d140 / d14n.
    """
    N = nz + 3
    A = np.zeros((N, N))
    d0, d2, d4 = coeffs['d0'], coeffs['d2'], coeffs['d4']
    osten = (lam * (d2 - k2 * d0)
             - nu * (d4 - 2.0 * k2 * d2 + k2 * k2 * d0))   # (nz-1,5)
    _interior_rows(A, osten, nz)
    # w(0)=0, w(nz)=0
    A[_node_row(0),  _node_row(0)]  = 1.0
    A[_node_row(nz), _node_row(nz)] = 1.0
    # dw/dz(0)=0  (ghost row -1) ; dw/dz(nz)=0  (ghost row nz+1)
    _closure_row(A, -1,     -1,     coeffs['d140'])
    _closure_row(A, nz + 1, nz - 3, coeffs['d14n'])
    return A


def squire_matrix(coeffs: dict, nz: int, k2: float, lam: float, nu: float) -> np.ndarray:
    """
    Squire (wall-normal vorticity ζ) operator, dense (N×N):

        interior:  Σ_s [ λ d0 − ν(d2 − k²d0) ]_s · ζ(iz+s) = rhs
        BCs:       ζ(0)=ζ(nz)=0,   ghost rows use a 4th-deriv smoothness
                   closure (CPL uses derivatives(1).d4 / derivatives(nz-1).d4).
    """
    N = nz + 3
    A = np.zeros((N, N))
    d0, d2, d4 = coeffs['d0'], coeffs['d2'], coeffs['d4']
    sqten = lam * d0 - nu * (d2 - k2 * d0)
    _interior_rows(A, sqten, nz)
    A[_node_row(0),  _node_row(0)]  = 1.0
    A[_node_row(nz), _node_row(nz)] = 1.0
    # ghost rows: 4th-deriv extrapolation (smoothness) using nearest interior stencil
    _closure_row(A, -1,     -1,     d4[0])          # derivatives(1).d4 → nodes -1..3
    _closure_row(A, nz + 1, nz - 3, d4[nz - 2])     # derivatives(nz-1).d4 → nodes nz-3..nz+1
    return A
