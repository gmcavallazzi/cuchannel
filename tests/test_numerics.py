"""Numerical-correctness tests: the discretization does the physics it claims."""
import numpy as np


def test_compact_derivative_exact_for_polynomials(solver):
    """The compact 1st-derivative operator Dz is 4th-order: it differentiates
    polynomials up to degree 4 exactly (to round-off) at the interior nodes."""
    z = np.asarray(solver.z); Dz = np.asarray(solver.Dz); nz = solver.nz
    for p in range(5):
        exact = (p * z ** (p - 1)) if p else np.zeros_like(z)
        err = np.abs((Dz @ z ** p)[2:nz] - exact[2:nz]).max()    # interior rows
        assert err < 1e-7, f"degree {p}: err={err:.2e}"


def test_recovered_velocity_is_divergence_free(solver, random_state):
    """u, v recovered from (w, ζ) must satisfy continuity iα·u + iβ·v + ∂w/∂z = 0
    for every non-mean (k≠0) Fourier mode — the defining constraint of the
    velocity–vorticity formulation."""
    st = random_state(solver)
    u, v = solver._recover_uv(st["w"], st["zeta"])
    dwdz = solver._apply_z(solver.Dz_T, st["w"])
    ia, ib = solver.ialpha[..., None], solver.ibeta[..., None]
    resid = ia * u + ib * v + dwdz
    mask = np.asarray(solver.k2[..., None]) > 0              # mean mode handled separately
    assert np.abs(np.where(mask, resid, 0.0)).max() < 1e-9


def test_banded_solve_matches_dense(solver):
    """The equilibrated no-pivot banded OS solve (assemble → factor → solve) must
    match a dense pivoted reference solve of the same operator."""
    s = solver; lam = 3.0
    A = np.asarray(s._build_lhs("os", lam))                  # dense reference (M,Nz,Nz)
    bf, sc = s._factor_banded(s._assemble_bands("os", lam))
    rng = np.random.default_rng(0)
    b = (rng.standard_normal((s.Nkx, s.Nky, s.Nz))
         + 1j * rng.standard_normal((s.Nkx, s.Nky, s.Nz)))
    x = np.asarray(s._solve_banded(bf, sc, b)).reshape(s.Nmodes, s.Nz)
    xref = np.linalg.solve(A, b.reshape(s.Nmodes, s.Nz)[..., None])[..., 0]
    assert np.abs(x - xref).max() / np.abs(xref).max() < 1e-7


def test_cfr_holds_bulk(solver, random_state):
    """Constant-flow-rate forcing must drive the bulk velocity to the target
    (meanflowx=1) after a few steps, from an arbitrary initial state."""
    st = random_state(solver)
    for _ in range(3):
        st = solver.step(st)
    bulk = float((solver._bulk_w @ st["zeta"][0, 0, :]).real)
    assert abs(bulk - solver.meanflowx) < 1e-4
