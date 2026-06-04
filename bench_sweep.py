#!/usr/bin/env python
"""Grid-size sweep of the two modes, reinterpolating ONE fixed initial field onto
each grid (spectral zero-pad in x,y + cubic z-interp — the field is never changed,
only resampled).  Reports, per grid and mode: per-step time, and the memory split
into the steady step peak vs the one-time factor-build peak (so the source of the
performance/memory difference is explicit), with an NVML hardware cross-check and
OOM detection.

Usage: python bench_sweep.py [src_restart.npz] [n_timed_steps]
"""
import sys
import time

import numpy as np

from cuchannel.config import Config
from cuchannel import compact, io as cio, transform as T

SRC = sys.argv[1] if len(sys.argv) > 1 else "../chanDNS/output/cfr_hi_restart.npz"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
WARMUP = 4
HTCOEFF = 2.04
RE_BULK = 2835.1
LX, LY = 4.759988869075444, 2.379994434537722
GRIDS = [(96, 96, 96), (128, 128, 128), (160, 160, 160), (192, 192, 192), (256, 256, 256)]
# With direct band assembly the factor build is O(n^3) (no dense (Nmodes,Nz,Nz)
# transient), so 256^3 now fits in BOTH modes (it OOM'd in performance mode before
# the no-dense build, when the spike reached ~100 GB).

import cupy as xp
from cupy.cuda import memory_hook
xp.cuda.Device(0).use()
from cuchannel.solver import Solver
mempool = xp.get_default_memory_pool()
MB = 2**20

import os
HAVE_SRC = os.path.exists(SRC)
if HAVE_SRC:                                              # reinterpolate a fixed field
    d = np.load(SRC)
    W_O, Z_O, ZO = d['w'], d['zeta'], np.asarray(d['z'])
    NX_O, NY_O = int(d['nx']), int(d['ny'])
    NKX_O, NKY_O = NX_O // 2 + 1, NY_O
else:                                                    # self-contained: perturb IC per grid
    print(f"(no source restart at {SRC}; using a perturbed laminar IC per grid)")

import threading
try:
    import os
    import pynvml
    pynvml.nvmlInit()
    _H, _PID = pynvml.nvmlDeviceGetHandleByIndex(0), os.getpid()

    def nvml_proc_bytes():
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(_H):
            if p.pid == _PID and p.usedGpuMemory:
                return p.usedGpuMemory
        return 0
except Exception:
    def nvml_proc_bytes():
        return 0


class NvmlSampler:
    """Background thread recording the PEAK actual per-process GPU memory (NVML)."""
    def __init__(self, interval=0.005):
        self.interval = interval; self.peak = 0; self._stop = False; self._t = None

    def _run(self):
        while not self._stop:
            m = nvml_proc_bytes()
            if m > self.peak:
                self.peak = m
            time.sleep(self.interval)

    def __enter__(self):
        self.peak = 0; self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start(); return self

    def __exit__(self, *a):
        self._stop = True; self._t.join()


class PeakHook(memory_hook.MemoryHook):
    name = "PeakHook"

    def __init__(self):
        self.used = 0; self.peak = 0

    def malloc_postprocess(self, device_id, size, mem_size, mem_ptr=0, pmem_id=0):
        self.used += mem_size
        self.peak = max(self.peak, self.used)

    def free_postprocess(self, device_id, mem_size, mem_ptr=0, pmem_id=0):
        self.used -= mem_size


def regrid(nx, ny, nz):
    """Reinterpolate the fixed source field onto (nx,ny,nz): spectral zero-pad in
    plane + cubic z-interp.  Returns host w, zeta on the target grid."""
    Nkx, Nky = nx // 2 + 1, ny
    z_new = compact.make_mesh(nz, HTCOEFF)

    def pad_xy(a):
        p = NKY_O // 2
        out = np.zeros((Nkx, Nky, a.shape[2]), dtype=a.dtype)
        out[:NKX_O, :p, :] = a[:, :p, :]
        out[:NKX_O, Nky - p:, :] = a[:, p:, :]
        return out

    return cio._interp_z(pad_xy(W_O), ZO, z_new), cio._interp_z(pad_xy(Z_O), ZO, z_new)


def make_cfg(nx, ny, nz, mode):
    c = Config()
    c.grid.nx, c.grid.ny, c.grid.nz, c.grid.htcoeff = nx, ny, nz, HTCOEFF
    c.physics.re = RE_BULK
    c.domain.lx, c.domain.ly = LX, LY
    c.forcing.meanpx, c.forcing.meanflowx = 0.0, 1.0
    c.time.dt = 0.02
    c.mode = mode
    return c


def run(nx, ny, nz, mode, w_h, z_h):
    mempool.free_all_blocks()
    try:
        with NvmlSampler() as nvA:                        # real GPU peak incl. build spike
            cfg = make_cfg(nx, ny, nz, mode)
            solver = Solver(cfg, xp)
            if w_h is None:                               # self-contained perturb IC
                state = cio.initial_field(solver, cfg, xp)
            else:                                         # reinterpolated fixed field
                w = xp.asarray(w_h); zeta = xp.asarray(z_h)
                u, v = solver._recover_uv(w, zeta)
                state = dict(u=u, v=v, w=w, zeta=zeta,
                             old_w=xp.zeros_like(w), old_z=xp.zeros_like(w))
            for _ in range(WARMUP + 2):
                state = solver.step(state)
            xp.cuda.runtime.deviceSynchronize()
            with NvmlSampler() as nvS:                    # real GPU peak, steady stepping
                t0 = time.perf_counter()
                for _ in range(N):
                    state = solver.step(state)
                xp.cuda.runtime.deviceSynchronize()
                ms = (time.perf_counter() - t0) / N * 1e3
        del solver, state
        mempool.free_all_blocks()
        return dict(ms=ms, nvml_build_MB=nvA.peak / MB, nvml_step_MB=nvS.peak / MB)
    except xp.cuda.memory.OutOfMemoryError:
        mempool.free_all_blocks()
        return dict(oom=True)


rows = []
print(f"sweep: src={SRC} (reinterpolated), N={N} timed steps, htcoeff={HTCOEFF}")
print(f"  {'grid':>12} {'mode':>11} {'ms/step':>9} {'GPU step MB':>12} {'GPU build MB':>13}")
for (nx, ny, nz) in GRIDS:
    w_h, z_h = regrid(nx, ny, nz) if HAVE_SRC else (None, None)
    row = {"grid": [nx, ny, nz], "modes": {}}
    for mode in ("performance", "memory"):
        r = run(nx, ny, nz, mode, w_h, z_h)
        row["modes"][mode] = r
        g = f"{nx}^3"
        if r.get("oom"):
            print(f"  {g:>12} {mode:>11} {'OOM':>9}")
        else:
            print(f"  {g:>12} {mode:>11} {r['ms']:9.1f} {r['nvml_step_MB']:12.0f} "
                  f"{r['nvml_build_MB']:13.0f}")
    rows.append(row)

# markdown report
lines = [f"# Grid-size sweep — Re_bulk={RE_BULK}, {N} timed steps (one fixed field, reinterpolated)", "",
         "Real per-process GPU memory (NVML, MB).  `GPU step` = steady stepping footprint; "
         "`GPU build` = one-time factor-build spike (the OOM-at-launch number).", "",
         "| grid | perf ms | mem ms | perf GPU step | mem GPU step | perf GPU build | mem GPU build |",
         "|---|--:|--:|--:|--:|--:|--:|"]
for row in rows:
    g = "x".join(map(str, row["grid"]))
    p, m = row["modes"]["performance"], row["modes"]["memory"]
    def c(r, k): return "OOM" if r.get("oom") else (f"{r[k]:.1f}" if k == "ms" else f"{r[k]:.0f}")
    lines.append(f"| {g} | {c(p,'ms')} | {c(m,'ms')} | {c(p,'nvml_step_MB')} | {c(m,'nvml_step_MB')} "
                 f"| {c(p,'nvml_build_MB')} | {c(m,'nvml_build_MB')} |")
report = "\n".join(lines)
print("\n" + report)
open("bench_sweep_report.md", "w").write(report + "\n")
import json
json.dump(rows, open("bench_sweep_results.json", "w"), indent=2)
print("\n-> bench_sweep_report.md, bench_sweep_results.json")
