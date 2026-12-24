#!/usr/bin/env python
"""Build the 128^3 benchmark initial field by regridding a smaller turbulent
restart onto the target config's grid:

  in-plane (x,y): spectral zero-padding (exact sinc interpolation — every stored
                  Fourier mode keeps its index and amplitude, empty high-mode
                  headroom added).  Requires target >= source in-plane.
  wall-normal z : cubic-spline interpolation onto the target node mesh.

No Solver/LU factorisation is built — only the mesh and the transforms — so it
runs fast on CPU.  The output is on the target grid, so main.py / bench.py load
it directly with io.load_restart (no further regrid).

Usage: python make_init.py [src_restart.npz] [config.yaml] [out_init.npz]
Defaults regrid the Re_tau=180 cfr_hi restart (64^2x100) -> 128^3.
"""
import os
import sys
import numpy as np

from cuchannel.config import load_config
from cuchannel import compact, io as cio

src = sys.argv[1] if len(sys.argv) > 1 else "../chanDNS/output/cfr_hi_restart.npz"
cfgp = sys.argv[2] if len(sys.argv) > 2 else "configs/channel128_re180.yaml"
out = sys.argv[3] if len(sys.argv) > 3 else "output/channel128_re180_init.npz"

cfg = load_config(cfgp)
nx, ny, nz = cfg.grid.nx, cfg.grid.ny, cfg.grid.nz
Nkx, Nky = nx // 2 + 1, ny
z_new = compact.make_mesh(nz, cfg.grid.htcoeff)            # target wall-normal mesh

d = np.load(src)
w_o, zeta_o = d['w'], d['zeta']
nx_o, ny_o = int(d['nx']), int(d['ny'])
zo = np.asarray(d['z'])
nkx_o, nky_o = nx_o // 2 + 1, ny_o
assert w_o.shape[:2] == (nkx_o, nky_o), (w_o.shape, nkx_o, nky_o)
if not (Nkx >= nkx_o and Nky >= nky_o):
    raise ValueError("target grid must be >= source in-plane (upsample only)")


def pad_xy(a):
    """Zero-pad spectral (nkx_o,nky_o,Nz) -> (Nkx,Nky,Nz). x = rfft axis (0..nx/2);
    y = full-fft axis with the -mode block placed at its true wavenumbers."""
    p = nky_o // 2
    out = np.zeros((Nkx, Nky, a.shape[2]), dtype=a.dtype)
    out[:nkx_o, :p, :] = a[:, :p, :]                      # ky = 0 .. +(p-1)
    out[:nkx_o, Nky - p:, :] = a[:, p:, :]                # ky = -p .. -1
    return out


w = cio._interp_z(pad_xy(w_o), zo, z_new)
zeta = cio._interp_z(pad_xy(zeta_o), zo, z_new)

os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
np.savez(out, w=w, zeta=zeta, z=z_new, nx=nx, ny=ny, nz=nz)

# diagnostics (no solver): bulk from the mean profile, near-wall spacing
znode = z_new[1:nz + 2]                                   # nodes iz=0..nz
mean_u = zeta[0, 0, 1:nz + 2].real
bulk = float(np.trapezoid(mean_u, znode) / 2.0)
dz = np.diff(znode)
re_tau = 180.0
print(f"regrid {src} ({nx_o}x{ny_o}x{int(d['nz'])}) -> {out} ({nx}x{ny}x{nz})")
print(f"  U_bulk={bulk:.5f}  max|w|={np.abs(w).max():.4e}")
print(f"  dz+_wall~{dz.min()*re_tau:.3f}  dz+_ctr~{dz[len(dz)//2]*re_tau:.2f}  "
      f"max/min dz={dz.max()/dz.min():.2f}  (at Re_tau={re_tau:.0f})")
