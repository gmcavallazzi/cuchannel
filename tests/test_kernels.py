"""The fused column kernels against the array code.

The kernel source is compiled as C++ and run on the CPU, so the arithmetic is checked
without a GPU; the last test runs the real kernels and is skipped without one."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from cuchannel import kernels
from cuchannel.solver import Solver, _RK_A, _RK_B, _RK_C


def _build(tmp_path_factory, tile, real):
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    d = tmp_path_factory.mktemp("kernels")
    (d / "k.cpp").write_text(kernels.SOURCE)
    subprocess.run([cxx, "-O2", "-Wall", "-Wno-unknown-pragmas", "-Werror", "-shared", "-fPIC",
                    f"-DTILE={tile}", f"-DREAL={real}", str(d / "k.cpp"), "-o", str(d / "k.so")], check=True)
    lib = ctypes.CDLL(str(d / "k.so"))

    def call(name, n, *args):
        conv = [a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray)
                else ctypes.c_double(a) if isinstance(a, float) else ctypes.c_int(a) for a in args]
        getattr(lib, name)(*conv)
    return call


@pytest.fixture(scope="module", params=[2, 4])
def host(request, tmp_path_factory):
    return _build(tmp_path_factory, request.param, "double")


@pytest.fixture(scope="module")
def host_single(tmp_path_factory):
    return _build(tmp_path_factory, 2, "float")


def _fields(s, n, seed=0):
    rng = np.random.default_rng(seed)
    shape = (s.Nkx, s.Nky, s.Nz)
    return [rng.standard_normal(shape) + 1j * rng.standard_normal(shape) for _ in range(n)]


def _fft(a, sign):
    a[...] = np.fft.ifft(a, axis=0) * a.shape[0] if sign > 0 else np.fft.fft(a, axis=0)


def _five(S):
    uu, uv, vv, uw, vw, ww = S
    return uu - ww, uv, vv - ww, uw, vw


def _close(a, b, tol):
    assert np.abs(a - b).max() <= tol * np.abs(b).max()


@pytest.mark.parametrize("nz", [24, 25, 26, 27])         # every remainder of the tiles
@pytest.mark.parametrize("cfr", [True, False])
def test_rhs_matches_reference(host, config, nz, cfr):
    c = config(nz=nz, nx=8, ny=12)
    if not cfr:
        c.forcing.meanflowx, c.forcing.meanpx, c.forcing.meanpy = 0.0, 1.0, 0.3
    s = Solver(c, np)
    f = _fields(s, 10)
    stencils = kernels.stencil_table(s.D0_b, s.D1_b, s.D2_b, s.D4_b)
    px, py = (0.0, 0.0) if cfr else (1.0, 0.3)
    for C, a, b in zip(_RK_C, _RK_A, _RK_B):
        lam = C / s.dt
        ref = s._assemble(f[:6], *f[6:], lam, a, b)
        out = [np.full_like(f[0], np.nan) for _ in range(4)]
        host("rhs", s.Nmodes, s._kx, s._ky, stencils, *_five(f[:6]), *f[6:], *out, lam, s.nu, a, b, px, py,
             s.Nmodes, s.Nz, s.Nky)
        for x, r in zip(out, ref):
            _close(x, r, 1e-13)
        _close(out[1][0, 0], ref[1][0, 0], 1e-13)          # the mean mode on its own


@pytest.mark.parametrize("nz", [24, 25, 26, 27])
@pytest.mark.parametrize("kind", ["os", "squire"])
def test_solve_matches_reference(host, config, nz, kind):
    s = Solver(config(nz=nz, nx=8, ny=12), np)
    b, = _fields(s, 1)
    keep = b.copy()
    for k in range(3):
        bf, sc = (s._bf_os[k], s._sc_os[k]) if kind == "os" else (s._bf_sq[k], s._sc_sq[k])
        x = np.full_like(b, np.nan)
        host("solve", s.Nmodes, *kernels.solve_table(np, bf, sc), b, x, s.Nmodes, s.Nz)
        r = s._solve_banded(bf, sc, b)
        # mode by mode: the solutions span many orders of magnitude
        err = np.abs(x - r).max(-1) / np.abs(r).max(-1)
        assert err.max() < 1e-9
    assert np.array_equal(b, keep)


@pytest.mark.parametrize("nz", [24, 25, 26, 27])
def test_recover_matches_reference(host, config, nz):
    s = Solver(config(nz=nz, nx=8, ny=12), np)
    w, zeta = _fields(s, 2)
    u, v = np.full_like(w, np.nan), np.full_like(w, np.nan)
    host("recover", s.Nmodes, s._kx, s._ky, kernels.derivative_table(s.C, nz), w, zeta, u, v,
         s.Nmodes, s.Nz, s.Nky)
    for x, r in zip((u, v), s._recover_uv(w, zeta)):
        _close(x, r, 1e-13)
        _close(x[0, 0], r[0, 0], 1e-15)


@pytest.mark.parametrize("nx,ny,nz", [(8, 12, 24), (12, 8, 25), (10, 14, 26)])
@pytest.mark.parametrize("hold_all", [True, False])
def test_stresses_match_reference(host, config, nx, ny, nz, hold_all):
    """Any spectral field, Hermitian or not on the kx = 0 and Nyquist planes."""
    s = Solver(config(nx=nx, ny=ny, nz=nz), np)
    f = _fields(s, 3)
    keep = [x.copy() for x in f]
    five = kernels.Stresses(np, host, _fft, nx, ny, s.Nz, s.Nxd, s.Nyd, hold_all)(*f)
    for x, r in zip(five, _five(s.stresses(*f))):
        _close(x, r, 1e-13)
    assert all(np.array_equal(x, k) for x, k in zip(f, keep))


def test_single_precision_stresses_and_forcing(host_single, config):
    """REAL = float: single-precision error in the stresses and in the forcings, none in
    the viscous part of the right-hand sides."""
    s = Solver(config(nx=8, ny=12, nz=25), np)
    f = _fields(s, 7)
    five = kernels.Stresses(np, host_single, _fft, s.Nx, s.Ny, s.Nz, s.Nxd, s.Nyd,
                            ctype=np.complex64)(*f[:3])
    ref = s.stresses(*f[:3])
    for x, r in zip(five, _five(ref)):
        assert x.dtype == np.complex64
        _close(x, r, 2e-6)
    lam, a, b = _RK_C[1] / s.dt, _RK_A[1], _RK_B[1]
    stencils = kernels.stencil_table(s.D0_b, s.D1_b, s.D2_b, s.D4_b)
    for amp, tol in ((1.0, 5e-6), (0.0, 1e-13)):
        S = [np.ascontiguousarray(amp * x).astype(np.complex64) for x in five]
        out = [np.empty_like(f[0]) for _ in range(4)]
        host_single("rhs", s.Nmodes, s._kx, s._ky, stencils, *S, *f[3:], *out,
                    lam, s.nu, a, b, 0.0, 0.0, s.Nmodes, s.Nz, s.Nky)
        for x, r in zip(out, s._assemble([amp * x for x in ref], *f[3:], lam, a, b)):
            assert np.abs(x - r).max() <= tol * max(np.abs(r).max(), 1e-300)


def test_mixed_needs_the_gpu_kernels(config):
    c = config(); c.precision = "mixed"
    with pytest.raises(ValueError):
        Solver(c, np)


def test_steps_match_reference(host, config, random_state):
    """Ten whole steps with the fused kernels in place of the array code."""
    ref, s = Solver(config(), np), Solver(config(), np)
    stencils = kernels.stencil_table(s.D0_b, s.D1_b, s.D2_b, s.D4_b)
    deriv = kernels.derivative_table(s.C, s.nz)

    def assemble(stresses, w, zeta, old_w, old_z, lam, a, b):
        out = [np.empty_like(w) for _ in range(4)]
        host("rhs", s.Nmodes, s._kx, s._ky, stencils, *stresses, w, zeta, old_w, old_z, *out,
             lam, s.nu, a, b, 0.0, 0.0, s.Nmodes, s.Nz, s.Nky)
        return out

    def recover(w, zeta):
        u, v = np.empty_like(w), np.empty_like(w)
        host("recover", s.Nmodes, s._kx, s._ky, deriv, w, zeta, u, v, s.Nmodes, s.Nz, s.Nky)
        return u, v
    tables = {id(bf): kernels.solve_table(np, bf, sc)
              for bf, sc in zip(s._bf_os + s._bf_sq, s._sc_os + s._sc_sq)}

    def solve(bf, sc, rhs):
        x = np.empty_like(rhs)
        host("solve", s.Nmodes, *tables[id(bf)], rhs, x, s.Nmodes, s.Nz)
        return x
    s._assemble, s._recover_uv, s._solve_banded = assemble, recover, solve
    s.stresses = kernels.Stresses(np, host, _fft, s.Nx, s.Ny, s.Nz, s.Nxd, s.Nyd)
    a = random_state(ref); b = {k: x.copy() for k, x in a.items()}
    for _ in range(10):
        a, b = ref.step(a), s.step(b)
    for k in ("u", "v", "w", "zeta", "old_w", "old_z"):
        _close(b[k], a[k], 1e-10)


@pytest.mark.parametrize("mode", ["performance", "memory"])
def test_gpu_step_matches_reference(config, random_state, mode):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no GPU")
    out = []
    for kind, precision in (("reference", "double"), ("fused", "double"), ("fused", "mixed")):
        c = config(mode, nx=16, ny=16, nz=33); c.kernels, c.precision = kind, precision
        s = Solver(c, cp)
        assert s.fused == (kind == "fused")
        st = {k: cp.asarray(x) for k, x in random_state(s).items()}
        for _ in range(5):
            st = s.step(st)
        out.append({k: x.get() for k, x in st.items()})
    for k in ("u", "v", "w", "zeta"):
        assert out[2][k].dtype == np.complex128
        _close(out[1][k], out[0][k], 1e-10)
        _close(out[2][k], out[0][k], 1e-4)
