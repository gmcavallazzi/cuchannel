"""Dual-mode contract + spectral-stats tests: performance and memory modes must
compute exactly the same thing, and the spectral helpers must match physical space."""
import copy

import numpy as np

from cuchannel.solver import Solver
from cuchannel import transform as T


def test_modes_bit_identical(config, random_state):
    """performance and memory modes differ only in buffer management / product
    ordering, so a multi-step trajectory must agree bit-for-bit."""
    sp = Solver(config("performance"), np)
    sm = Solver(config("memory"), np)
    a = random_state(sp); b = copy.deepcopy(a)
    for _ in range(5):
        a = sp.step(a); b = sm.step(b)
    for k in ("w", "zeta", "u", "v"):
        assert np.array_equal(a[k], b[k]), f"{k} differs between modes"


def test_assembled_bands_match_dense(solver):
    """Bands assembled directly from the stencils (the no-dense build) must equal
    the bands extracted from the full dense LHS."""
    s = solver; N = s.Nz; ar = np.arange(N)
    for kind in ("os", "squire"):
        for lam in (3.0, 50.0):
            B = np.asarray(s._assemble_bands(kind, lam))
            A = np.asarray(s._build_lhs(kind, lam))
            Bd = np.zeros((A.shape[0], 9, N))
            for off in range(-4, 5):
                d = 4 + off
                if off >= 0: Bd[:, d, :N - off] = A[:, ar[:N - off], ar[off:]]
                else:        Bd[:, d, -off:] = A[:, ar[-off:], ar[:N + off]]
            assert np.array_equal(B, Bd), f"{kind} lam={lam}"


def test_buffered_pad_matches_fresh(solver, random_state):
    """Performance-mode persistent pad buffers give the same dealiased field as
    the fresh-allocation (memory) path."""
    s = solver; uh = random_state(s)["u"]
    Nkxd = s.Nxd // 2 + 1
    bufs = (np.zeros((Nkxd, s.Nky, s.Nz), complex),
            np.zeros((Nkxd, s.Nyd, s.Nz), complex))
    fresh = T.spec_to_phys_dealiased(uh, s.Nx, s.Ny, s.Nxd, s.Nyd, np, pad_bufs=None)
    buffered = T.spec_to_phys_dealiased(uh, s.Nx, s.Ny, s.Nxd, s.Nyd, np, pad_bufs=bufs)
    assert np.array_equal(fresh, buffered)


def test_parseval_stats_match_physical(solver, random_state):
    """The spectral (Parseval) x-y moments equal the physical-space averages."""
    s = solver; st = random_state(s)
    wkx = T.xy_kx_weight(s.Nkx, np)
    for fld in ("u", "w"):
        fh = T.hermitian_xy(st[fld], np)                     # consistent (real) field
        fp = T.spec_to_phys(fh, s.Nx, s.Ny, np)
        assert np.abs(T.xy_mean(fh) - fp.mean((0, 1))).max() < 1e-12
        assert np.abs(T.xy_cov(fh, fh, wkx) - (fp * fp).mean((0, 1))).max() < 1e-10
