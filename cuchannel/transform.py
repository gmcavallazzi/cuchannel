"""
Fourier transforms with 3/2-rule dealiasing for the wall-parallel (x, y) plane.

Layout
------
Physical field  : (Nx, Ny, Nz)  real        — x, y periodic; z wall-normal
Spectral field  : (Nkx, Nky, Nz) complex
    axis 0 (x): real FFT  → Nkx = Nx//2 + 1   (modes 0..Nx/2)
    axis 1 (y): full FFT  → Nky = Ny          (modes 0..Ny/2, then -Ny/2..-1)
    axis 2 (z): untouched (wall-normal nodes, incl. ghosts)

Dealiasing: products of two resolved fields are computed on the (Nxd, Nyd)
grid with Nxd=3Nx/2, Nyd=3Ny/2, then truncated back.  The x-Nyquist split
(the bug we found in the KMM code) is handled here too.

All transforms run on `xp` (cupy or numpy), batched over the z axis.
"""
from __future__ import annotations


def grid_sizes(Nx, Ny):
    """Dealiased grid sizes (3/2 rule), kept even for FFT friendliness."""
    Nxd = 3 * Nx // 2
    Nyd = 3 * Ny // 2
    Nxd += Nxd % 2
    Nyd += Nyd % 2
    return Nxd, Nyd


# axes=(1,0): real FFT on axis 0 (x), full FFT on axis 1 (y).
_AX = (1, 0)


def phys_to_spec(u, xp):
    """(Nx, Ny, Nz) real → (Nkx, Nky, Nz) complex, normalised by Nx*Ny."""
    Nx, Ny = u.shape[0], u.shape[1]
    return xp.fft.rfft2(u, axes=_AX) / (Nx * Ny)


def spec_to_phys(uh, Nx, Ny, xp):
    """(Nkx, Nky, Nz) complex → (Nx, Ny, Nz) real."""
    return xp.fft.irfft2(uh * (Nx * Ny), s=(Ny, Nx), axes=_AX)


# --------------------------------------------------------------------------
# Dealiased product machinery
# --------------------------------------------------------------------------

def _pad_x(uh, Nx, Nxd, xp, out=None):
    """Zero-pad the rfft-x axis from Nkx=Nx/2+1 to Nxd/2+1, splitting Nyquist.
    `out`: a persistent, pre-zeroed buffer (performance mode). Only the low-mode
    rows 0..Nx/2 are written; rows above stay zero across reuses, so the result
    is identical to a fresh `xp.zeros` allocation but skips the re-zeroing."""
    Nkxd = Nxd // 2 + 1
    if out is None:
        out = xp.zeros((Nkxd,) + uh.shape[1:], dtype=uh.dtype)
    hp = Nx // 2                       # Nyquist index of the coarse rfft
    out[:hp] = uh[:hp]
    # split the coarse Nyquist coefficient (real-fft: it is at index hp)
    out[hp] = 0.5 * uh[hp]
    # note: for rfft the conjugate of the x-Nyquist lives implicitly; halving
    # keeps the round-trip exact (verified in tests).
    return out


def _unpad_x(uhd, Nx, xp):
    """Inverse of _pad_x: truncate rfft-x back to Nkx, recombining Nyquist."""
    Nkx = Nx // 2 + 1
    out = xp.zeros((Nkx,) + uhd.shape[1:], dtype=uhd.dtype)
    hp = Nx // 2
    out[:hp] = uhd[:hp]
    out[hp] = 2.0 * uhd[hp]
    return out


def _pad_y(uh, Ny, Nyd, xp, out=None):
    """Zero-pad the full-fft-y axis from Ny to Nyd, splitting Nyquist.
    `out`: persistent pre-zeroed buffer (performance mode); only low-mode y
    slices are written, the gap stays zero across reuses."""
    shp = (uh.shape[0], Nyd) + uh.shape[2:]
    if out is None:
        out = xp.zeros(shp, dtype=uh.dtype)
    hp = Ny // 2
    # positive modes 0..hp-1
    out[:, :hp] = uh[:, :hp]
    # negative modes -(hp-1)..-1  →  Nyd-hp+1 .. Nyd-1
    out[:, Nyd - hp + 1:] = uh[:, Ny - hp + 1:]
    # Nyquist split
    out[:, hp] = 0.5 * uh[:, hp]
    out[:, Nyd - hp] = 0.5 * uh[:, hp]
    return out


def _unpad_y(uhd, Ny, xp):
    Nyd = uhd.shape[1]
    out = xp.zeros((uhd.shape[0], Ny) + uhd.shape[2:], dtype=uhd.dtype)
    hp = Ny // 2
    out[:, :hp] = uhd[:, :hp]
    out[:, Ny - hp + 1:] = uhd[:, Nyd - hp + 1:]
    out[:, hp] = uhd[:, hp] + uhd[:, Nyd - hp]
    return out


# --------------------------------------------------------------------------
# Spectral (Parseval) x-y statistics — x-y-averaged moments straight from the
# Fourier coefficients, no inverse transform.  <f>(z)=Re f̂(0,0,z); by Parseval
# <f g>_xy(z)=Σ_{kx,ky} w_kx·Re(f̂ ĝ*).  The rfft stores only kx=0..Nx/2, so the
# interior kx=1..Nx/2-1 modes each stand in for their unstored -kx conjugate and
# count double (w_kx=2); kx=0 and the x-Nyquist count once.  y is a full FFT, no
# doubling.  Matches (f*g).mean(axis=(0,1)) to round-off for real fields.
# --------------------------------------------------------------------------

def xy_kx_weight(Nkx, xp):
    """rfft-x Parseval weights, shape (Nkx,1,1): 1 at kx=0 and x-Nyquist, 2 between."""
    w = xp.full((Nkx, 1, 1), 2.0)
    w[0, 0, 0] = 1.0
    w[-1, 0, 0] = 1.0
    return w


def hermitian_xy(fh, xp):
    """Project the kx=0 and x-Nyquist columns onto their ky-Hermitian part — the
    only component that survives irfft2's real reconstruction.  Interior kx pair
    with the unstored -kx and are already exact, so they are left untouched.
    Applying this once to a field before xy_cov makes the spectral (Parseval)
    moments match the physical irfft2 path bit-for-bit; for a clean (consistent)
    field it is a no-op.  fh: (Nkx,Nky,Nz) complex."""
    Nky = fh.shape[1]
    flip = (-xp.arange(Nky)) % Nky                # ky -> -ky index map
    g = fh.copy()
    for c in (0, -1):                             # kx=0 and x-Nyquist columns
        g[c] = 0.5 * (fh[c] + xp.conj(fh[c][flip]))
    return g


def xy_mean(fh):
    """x-y average <f>(z) of a real field = its (kx=ky=0) mode.  (Nz,) real."""
    return fh[0, 0, :].real


def xy_cov(fh, gh, wkx):
    """x-y average <f·g>(z) via Parseval (no IFFT): Σ_{kx,ky} w_kx·Re(f̂ ĝ*).
    Equals (f*g).mean(axis=(0,1)) for real f,g.  Subtract <f>·<g> for the
    fluctuation covariance.  fh,gh: (Nkx,Nky,Nz) complex -> (Nz,) real."""
    return (wkx * (fh * gh.conj()).real).sum(axis=(0, 1))


def spec_to_phys_dealiased(uh, Nx, Ny, Nxd, Nyd, xp, pad_bufs=None):
    """Spectral (Nkx,Nky,Nz) → physical on the dealiased grid (Nxd,Nyd,Nz).
    `pad_bufs=(px_buf, pad_buf)`: persistent pre-zeroed pad buffers (performance
    mode) reused across transforms — avoids re-zeroing the 3/2-padded array each
    call.  Result is identical to the fresh-alloc path (`pad_bufs=None`)."""
    if pad_bufs is None:
        padded = _pad_y(_pad_x(uh, Nx, Nxd, xp), Ny, Nyd, xp)
    else:
        px_buf, pad_buf = pad_bufs
        padded = _pad_y(_pad_x(uh, Nx, Nxd, xp, out=px_buf), Ny, Nyd, xp, out=pad_buf)
    return xp.fft.irfft2(padded * (Nxd * Nyd), s=(Nyd, Nxd), axes=_AX)


def phys_to_spec_dealiased(ud, Nx, Ny, xp):
    """Physical on dealiased grid (Nxd,Nyd,Nz) → spectral (Nkx,Nky,Nz)."""
    Nxd, Nyd = ud.shape[0], ud.shape[1]
    spec_d = xp.fft.rfft2(ud, axes=_AX) / (Nxd * Nyd)
    return _unpad_x(_unpad_y(spec_d, Ny, xp), Nx, xp)
