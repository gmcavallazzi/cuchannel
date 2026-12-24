#!/usr/bin/env python
"""
Driver for the dual-mode GPU plane-channel DNS (velocity-vorticity, compact FD).

Usage:  python main.py [config.yaml]
        (use a GPU launcher that sets the right cuBLAS libs if needed)
"""
import argparse
import os

import numpy as np

from cuchannel.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/channel128_re180.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    # backend
    if cfg.gpu.use_gpu:
        try:
            import cupy as xp
            xp.cuda.Device(cfg.gpu.device_id).use()
            backend = "cupy"
        except Exception as e:
            print(f"WARNING: cupy unavailable ({e}); using numpy"); import numpy as xp; backend = "numpy"
    else:
        import numpy as xp; backend = "numpy"

    from cuchannel.solver import Solver
    from cuchannel import io as cio

    print(f"GPU channel DNS   backend={backend}   mode={cfg.mode}")
    print(f"  grid  {cfg.grid.nx}x{cfg.grid.ny}x{cfg.grid.nz}  "
          f"Lx={cfg.domain.lx} Ly={cfg.domain.ly}  gap=2")
    print(f"  Re={cfg.physics.re}  meanpx={cfg.forcing.meanpx}  "
          f"meanflowx={cfg.forcing.meanflowx}  htcoeff={cfg.grid.htcoeff}")
    print(f"  dt={cfg.time.dt}  t_max={cfg.time.t_max}")

    solver = Solver(cfg, xp)

    if cfg.init == "perturb":
        state = cio.initial_field(solver, cfg, xp)
        print(f"  IC: laminar Poiseuille + perturbation amp={cfg.amp}")
    else:
        state = cio.load_restart(cfg.init, solver, xp)
        print(f"  IC: restart {cfg.init}")

    # diagnostics helpers
    z = solver.z
    nz = solver.nz
    C = solver.C
    znodes = z[1:nz + 2]                       # z at nodes 0..nz (walls included)

    def diagnostics(state):
        um = state['zeta'][0, 0, :]
        um = (um.get() if hasattr(um, 'get') else np.asarray(um)).real   # mean u
        nu = solver.nu
        tau_lo = nu * sum(C['d140'][j] * um[(-1 + j) + 1] for j in range(5))
        tau_hi = -nu * sum(C['d14n'][j] * um[(nz - 3 + j) + 1] for j in range(5))
        bulk = np.trapezoid(um[1:nz + 2], znodes) / 2.0
        return tau_lo, tau_hi, bulk

    stem = os.path.splitext(os.path.basename(args.config))[0]
    out_dir = f"output/{stem}"                 # per-run folder
    os.makedirs(out_dir, exist_ok=True)
    restart_path = f"{out_dir}/{stem}_restart.npz"
    last_rsave = 0.0

    adaptive = cfg.time.adaptive
    cfl = cfg.time.cfl
    dt_cap = cfg.time.dt
    if adaptive:
        solver.adapt_dt(solver.convective_inv_dt(state), cfl, dt_cap)

    print(f"  adaptive={adaptive}  cfl_target={cfl}\n"
          f"  t         dt        CFL     tau_lo       tau_hi       U_bulk")
    t = 0.0
    last_save = 0.0
    n = 0
    while t < cfg.time.t_max - 1e-12:
        if adaptive and n % cfg.time.dt_check == 0:
            solver.adapt_dt(solver.convective_inv_dt(state), cfl, dt_cap)
        state = solver.step(state)
        t += solver.dt
        n += 1
        if t - last_save >= cfg.time.dt_save - 1e-12 or n == 1:
            last_save = t
            tl, th, ub = diagnostics(state)
            cfl_now = solver.convective_inv_dt(state) * solver.dt
            print(f"  {t:8.4f}  {solver.dt:.2e}  {cfl_now:.3f}  "
                  f"{tl:+.6e}  {th:+.6e}  {ub:.6f}")
            wmax = float(xp.max(xp.abs(state['w'])))
            if not np.isfinite(wmax) or wmax > 1e6:
                print("  DIVERGED — stopping"); break
        if t - last_rsave >= 5.0 - 1e-12:            # crash-safe field checkpoint
            last_rsave = t
            cio.save_restart(state, solver, restart_path)

    cio.save_restart(state, solver, restart_path)
    print(f"Done. saved field -> {restart_path}")


if __name__ == "__main__":
    main()
