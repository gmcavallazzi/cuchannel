"""Reading a staggered velocity field saved by torChannel or slChannel."""
import numpy as np
import pytest

from cuchannel import io as cio
from cuchannel import transform as T
from cuchannel.solver import Solver


def _velocity(x, y, z, Lx, Ly):
    """A divergence-free field with no slip at z = 0 and 2, plus a mean flow."""
    a, b = 2 * np.pi / Lx, 2 * np.pi / Ly
    g, dg = (z * (2 - z)) ** 2, 4 * z * (2 - z) * (1 - z)
    px, py = a * x + 0.4, 2 * b * y - 0.7
    u = 1.5 * z * (2 - z) - np.sin(px) * np.cos(py) * dg / a + 0.3 * np.cos(py) * g
    v = 0.2 * np.sin(px) * g
    w = np.cos(px) * np.cos(py) * g
    return u, v, w


def _save(path, Lx, Ly, nx=24, ny=20, nz=64, Lz=2.0):
    zf = 1 + np.tanh(1.6 * (2 * np.arange(nz + 1) / nz - 1)) / np.tanh(1.6)
    zf *= Lz / 2
    zc = np.r_[-zf[1] / 2, (zf[1:] + zf[:-1]) / 2, Lz + zf[1] / 2]
    xf, yf = np.arange(nx + 1) * Lx / nx, np.arange(ny + 1) * Ly / ny
    xc, yc = (np.arange(nx + 2) - 0.5) * Lx / nx, (np.arange(ny + 2) - 0.5) * Ly / ny
    pts = [(xf, yc, zc), (xc, yf, zc), (xc, yc, zf)]
    f = [_velocity(*np.meshgrid(*p, indexing="ij"), Lx, Ly)[i] for i, p in enumerate(pts)]
    np.savez(path, u=f[0], v=f[1], w=f[2], z_c=zc, z_f=zf, Lx=Lx, Ly=Ly)


@pytest.mark.parametrize("nx, ny", [(16, 16), (32, 24)])     # coarser, finer than the file
def test_velocity_is_reproduced(config, tmp_path, nx, ny):
    s = Solver(config(nx=nx, ny=ny, nz=48), np)
    _save(tmp_path / "field.npz", s.Lx, s.Ly)
    st = cio.load_restart(tmp_path / "field.npz", s, np)
    x, y = np.arange(nx) * s.Lx / nx, np.arange(ny) * s.Ly / ny
    exact = _velocity(*np.meshgrid(x, y, s.z[1:-1], indexing="ij"), s.Lx, s.Ly)
    for name, e in zip("uvw", exact):
        got = T.spec_to_phys(st[name], nx, ny, np)[:, :, 1:-1]
        assert np.abs(got - e).max() < 2e-3, name


def test_other_files_are_rejected(config, tmp_path):
    s = Solver(config(), np)
    _save(tmp_path / "open.npz", s.Lx, s.Ly, Lz=1.0)
    with pytest.raises(ValueError, match="height 2"):
        cio.load_restart(tmp_path / "open.npz", s, np)
    np.savez(tmp_path / "other.npz", a=1)
    with pytest.raises(ValueError, match="not a cuchannel restart"):
        cio.load_restart(tmp_path / "other.npz", s, np)
