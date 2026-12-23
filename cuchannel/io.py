"""Initial conditions and restart I/O for the compact-difference DNS."""
from __future__ import annotations
import numpy as np

from cuchannel import transform as T


def laminar_mean(z, meanpx, re):
    """Laminar Poiseuille mean streamwise profile for a constant pressure
    gradient meanpx on the gap z∈[0,2]:  ν u'' = -meanpx  ⇒
        u(z) = (meanpx·Re/2)·z·(2-z),   u(0)=u(2)=0,  U_cl = meanpx·Re/2.
    `z` is the full node array (incl. ghosts); profile evaluated there."""
    return 0.5 * meanpx * re * z * (2.0 - z)


def initial_field(solver, cfg, xp):
    """
    Build an initial state dict {u,v,w,zeta,old_w,old_z} (spectral, on device).

    Laminar Poiseuille mean (stored in ζ[0,0] = mean_u + i·mean_v) plus a small
    real-valued random perturbation on w and ζ, windowed to vanish at the walls.
    """
    Nx, Ny, Nz = solver.Nx, solver.Ny, solver.Nz
    z = solver.z                                   # (Nz,) node coords (incl ghosts)
    rng = np.random.default_rng(7)

    # wall-vanishing envelopes (z∈[0,2]); squared for w (also kills dw/dz≈0)
    zz = np.clip(z, 0.0, 2.0)
    env_w = (zz * (2.0 - zz)) ** 2
    env_w /= env_w.max() if env_w.max() > 0 else 1.0
    env_z = zz * (2.0 - zz)
    env_z /= env_z.max() if env_z.max() > 0 else 1.0

    amp = cfg.amp
    w_phys = amp * rng.standard_normal((Nx, Ny, Nz)) * env_w[None, None, :]
    z_phys = amp * rng.standard_normal((Nx, Ny, Nz)) * env_z[None, None, :]

    w = T.phys_to_spec(xp.asarray(w_phys), xp)
    zeta = T.phys_to_spec(xp.asarray(z_phys), xp)

    # mean profile in ζ[0,0]
    umean = laminar_mean(z, cfg.forcing.meanpx, cfg.physics.re)   # (Nz,)
    zeta[0, 0, :] = xp.asarray(umean.astype(complex))
    # no mean wall-normal flow
    w[0, 0, :] = 0.0

    u, v = solver._recover_uv(w, zeta)
    return dict(u=u, v=v, w=w, zeta=zeta,
                old_w=xp.zeros_like(w), old_z=xp.zeros_like(w))


def save_restart(state, solver, path):
    np.savez_compressed(
        path,
        w=_cpu(state['w']), zeta=_cpu(state['zeta']),
        z=solver.z, nx=solver.Nx, ny=solver.Ny, nz=solver.nz)


def load_restart(path, solver, xp):
    """Load a cuchannel restart, or a velocity field saved by torChannel/slChannel."""
    d = np.load(path)
    if 'zeta' not in d.files:
        return load_channel_field(d, solver, xp)
    w = xp.asarray(d['w']); zeta = xp.asarray(d['zeta'])
    u, v = solver._recover_uv(w, zeta)
    return dict(u=u, v=v, w=w, zeta=zeta,
                old_w=xp.zeros_like(w), old_z=xp.zeros_like(w))


def load_channel_field(d, solver, xp):
    """State from a closed-channel field of torChannel or slChannel (keys u, v, w,
    z_c, z_f: staggered velocities with one ghost layer), on any grid.

    In x and y the Fourier modes both grids resolve are kept, after shifting each
    component from its own points to a common origin; a different box stretches the
    field. In z, cubic splines that satisfy no slip and dw/dz = 0 at the walls.
    """
    from scipy.interpolate import CubicSpline
    if 'z_f' not in d.files:
        raise ValueError("not a cuchannel restart, nor a torChannel/slChannel field")
    z_c, z_f = np.asarray(d['z_c'], float)[1:-1], np.asarray(d['z_f'], float)
    if abs(z_f[-1] - z_f[0] - 2.0) > 1e-6:
        raise ValueError(f"needs a closed channel of height 2, got {z_f[-1] - z_f[0]:g}")
    nx, ny = d['u'].shape[0] - 1, d['v'].shape[1] - 1
    Nx, Ny, Nkx, Nky = solver.Nx, solver.Ny, solver.Nkx, solver.Nky
    mx, my = min(nx, Nx) // 2, min(ny, Ny) // 2        # modes kept: |k| < m
    jy = np.arange(-my + 1, my)
    kx, ky = np.arange(mx)[:, None, None], jy[None, :, None]

    def modes(a, half_x, half_y):
        """Fourier modes of a, whose points sit half a cell off the origin or not."""
        a = np.fft.fft(np.fft.rfft(a, axis=0)[:mx], axis=1)[:, jy] / (nx * ny)
        return a * np.exp(-1j * np.pi * (half_x * kx / nx + half_y * ky / ny))

    def to_nodes(a, z, bc):
        s = CubicSpline(z, a, axis=-1, bc_type=bc)
        out = np.zeros((Nkx, Nky, solver.Nz), dtype=complex)
        out[:mx, jy % Nky] = s(np.asarray(_cpu(solver.z)))
        return out

    # u on x faces, v on y faces, w on z faces; index 0 is the point at the origin
    u = modes(d['u'][:nx, 1:-1, 1:-1], 0, 1)
    v = modes(d['v'][1:-1, :ny, 1:-1], 1, 0)
    w = modes(d['w'][1:-1, 1:-1, :], 1, 1)
    ia = 2j * np.pi / solver.Lx * kx
    ib = 2j * np.pi / solver.Ly * ky
    zeta = ib * u - ia * v
    zeta[0, my - 1] = u[0, my - 1].real + 1j * v[0, my - 1].real      # mean flow
    w[0, my - 1] = 0.0

    zeta = np.pad(zeta, ((0, 0), (0, 0), (1, 1)))                     # zero at the walls
    zeta = xp.asarray(to_nodes(zeta, np.r_[z_f[0], z_c, z_f[-1]], "not-a-knot"))
    w = xp.asarray(to_nodes(w, z_f, "clamped"))
    u, v = solver._recover_uv(w, zeta)
    return dict(u=u, v=v, w=w, zeta=zeta,
                old_w=xp.zeros_like(w), old_z=xp.zeros_like(w))


def load_restart_regrid(path, solver, xp):
    """Load a restart onto the solver's current wall-normal mesh.

    The (x,y) spectral coefficients are kept unchanged, so restarting into a
    smaller box squishes the structures into it and lets them re-adjust (a
    deliberate transient). Only the z grid is remapped — cubic interpolation
    from the stored node coords onto the solver's (possibly re-clustered) mesh.
    """
    d = np.load(path)
    w_old = d['w']; zeta_old = d['zeta']; z_old = np.asarray(d['z'])
    if w_old.shape[:2] != (solver.Nkx, solver.Nky):
        raise ValueError(f"x,y mode count mismatch: restart {w_old.shape[:2]} "
                         f"vs solver ({solver.Nkx},{solver.Nky})")
    z_new = np.asarray(solver.z)
    w = xp.asarray(_interp_z(w_old, z_old, z_new))
    zeta = xp.asarray(_interp_z(zeta_old, z_old, z_new))
    u, v = solver._recover_uv(w, zeta)
    return dict(u=u, v=v, w=w, zeta=zeta,
                old_w=xp.zeros_like(w), old_z=xp.zeros_like(w))


def _interp_z(arr, z_old, z_new):
    """Cubic interpolation of a complex (Nkx,Nky,Nz) array along the z axis."""
    from scipy.interpolate import CubicSpline
    re = CubicSpline(z_old, arr.real, axis=-1)(z_new)
    im = CubicSpline(z_old, arr.imag, axis=-1)(z_new)
    return re + 1j * im


def _cpu(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


# ---------------------------------------------------------------------------
# Reference (CPL scddns) field reader
# ---------------------------------------------------------------------------

def read_cpl_field(path):
    """
    Parse a Luchini-Quadrio `scddns*.dat` field.  Returns a dict with the
    header parameters and complex spectral arrays u,v,w of shape
    (nx+1, 2ny+1, nz+3) in the CPL layout (ix=0..nx, iy=-ny..ny, iz=-1..nz+1).
    Binary layout: C-order grid (ix slow, iz fast) with 6 doubles per point
    (u.re,u.im,v.re,v.im,w.re,w.im), little-endian float64.
    """
    raw = open(path, 'rb').read()
    marker = b"Vfield=\n"
    off = raw.find(marker) + len(marker)
    hdr = raw[:off].decode('latin1')
    p = {}
    for tok in hdr.replace('\t', ' ').split():
        if '=' in tok:
            k, val = tok.split('=', 1)
            try:
                p[k] = float(val) if ('.' in val or 'e' in val.lower()) else int(val)
            except ValueError:
                pass
    nx, ny, nz = int(p['nx']), int(p['ny']), int(p['nz'])
    ng = (nx + 1) * (2 * ny + 1) * (nz + 3)
    data = np.frombuffer(raw[off:off + ng * 6 * 8], dtype='<f8')
    A = data.reshape(nx + 1, 2 * ny + 1, nz + 3, 6)
    u = A[..., 0] + 1j * A[..., 1]
    v = A[..., 2] + 1j * A[..., 3]
    w = A[..., 4] + 1j * A[..., 5]
    return dict(params=p, nx=nx, ny=ny, nz=nz, u=u, v=v, w=w)


def cpl_to_state(path, solver, xp):
    """
    Load a CPL field and map it onto our spectral layout / state.

    CPL stores y modes iy=-ny..ny (2ny+1, symmetric); our FFT uses Ny=2ny
    modes (0..ny-1, then -(ny-1)..-1 with a single ±ny Nyquist).  We map the
    overlapping modes and fold the two ±ny halves into the single Nyquist slot.
    x modes (0..nx = rfft half-spectrum) and z nodes map directly.
    """
    f = read_cpl_field(path)
    nx, ny, nz = f['nx'], f['ny'], f['nz']
    assert solver.Nx == 2 * nx and solver.Ny == 2 * ny and solver.nz == nz, (
        f"grid mismatch: file ({2*nx},{2*ny},{nz}) vs solver "
        f"({solver.Nx},{solver.Ny},{solver.nz})")
    Nkx, Nky, Nz = solver.Nkx, solver.Nky, solver.Nz

    def remap(field):
        out = np.zeros((Nkx, Nky, Nz), dtype=complex)
        # x: ix=0..nx → 0..nx (Nkx = nx+1)
        # y: CPL index j ↔ iy=j-ny.  Our fft index: 0↔0, 1..ny-1↔+, ny↔Nyq, ny+1..2ny-1↔-
        # positive ky = +1..+ny-1  ← CPL j = ny+1..2ny-1
        out[:, 1:ny, :] = field[:, ny + 1:2 * ny, :]
        # ky=0 ← CPL j=ny
        out[:, 0, :] = field[:, ny, :]
        # negative ky = -(ny-1)..-1 → our index Ny-(ny-1)..Ny-1 = ny+1..2ny-1
        out[:, ny + 1:2 * ny, :] = field[:, 1:ny, :]
        # ±ny Nyquist (our index ny) ← fold CPL iy=+ny (j=2ny) and -ny (j=0)
        out[:, ny, :] = field[:, 2 * ny, :] + field[:, 0, :]
        return out

    w = xp.asarray(remap(f['w']))
    u_full = xp.asarray(remap(f['u']))
    v_full = xp.asarray(remap(f['v']))
    # wall-normal vorticity ζ = i·ky·u − i·kx·v (CPL sign), stored from u,v;
    # at (0,0) ζ holds the mean velocity = u_mean + i·v_mean.
    zeta = solver.ibeta[..., None] * solver._apply_band(solver.D0_b, u_full) \
        - solver.ialpha[..., None] * solver._apply_band(solver.D0_b, v_full)
    zeta[0, 0, :] = u_full[0, 0, :].real + 1j * v_full[0, 0, :].real
    u, v = solver._recover_uv(w, zeta)
    return dict(u=u, v=v, w=w, zeta=zeta,
                old_w=xp.zeros_like(w), old_z=xp.zeros_like(w))
