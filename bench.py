#!/usr/bin/env python
"""Comprehensive dual-mode benchmark for the GPU channel DNS.

Measures, for each execution mode (performance / memory) on a single grid:
  TIMING        full step; component breakdown (nonlinear/FFT, OS+Squire solve,
                u,v recovery); one-time factor-build (setup) time.
  STATISTICS    per-step cost of accumulating x-y-averaged statistics — the
                spectral (Parseval) way vs the old physical (inverse-FFT) way —
                i.e. the overhead if you sample stats every timestep.
  MEMORY        breakdown: resident factors, per-step working set, build-time
                peak, and the actual per-process GPU footprint from NVML.
  I/O           time to write a restart and a stats-series dump to disk.

Peak GPU memory is tracked exactly with a cupy memory hook (true max of live
device bytes); NVML gives the hardware per-process cross-check.  Both modes run
identical numerics.  Run on an idle GPU.  Writes bench_report.md + bench_results.json.

Usage: python bench.py [config.yaml] [n_timed_steps]
"""
import json
import sys
import time

import numpy as np

from cuchannel.config import load_config
from cuchannel import transform as T

cfgp = sys.argv[1] if len(sys.argv) > 1 else "configs/channel128_re180.yaml"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
WARMUP = 5

cfg = load_config(cfgp)
import cupy as xp
from cupy.cuda import memory_hook
xp.cuda.Device(cfg.gpu.device_id).use()
from cuchannel.solver import Solver
from cuchannel import io as cio

mempool = xp.get_default_memory_pool()
MB = 2**20


def sync():
    xp.cuda.runtime.deviceSynchronize()


def timeit(fn, n, warm=3):
    for _ in range(warm):
        fn()
    sync(); t0 = time.perf_counter()
    for _ in range(n):
        fn()
    sync()
    return (time.perf_counter() - t0) / n * 1e3            # ms/call


import threading
try:
    import os
    import pynvml
    pynvml.nvmlInit()
    _H, _PID = pynvml.nvmlDeviceGetHandleByIndex(cfg.gpu.device_id), os.getpid()

    def nvml_proc_bytes():
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(_H):
            if p.pid == _PID and p.usedGpuMemory:
                return p.usedGpuMemory
        return 0
except Exception:
    def nvml_proc_bytes():
        return 0


class NvmlSampler:
    """Background thread that records the PEAK actual per-process GPU memory (as
    the driver reports it via NVML) over the wrapped region — the OOM-relevant
    number, including cuFFT workspace + CUDA context that the cupy allocator count
    does not see."""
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
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True; self._t.join()


class PeakHook(memory_hook.MemoryHook):
    name = "PeakHook"

    def __init__(self):
        self.used = 0; self.peak = 0

    def malloc_postprocess(self, device_id, size, mem_size, mem_ptr=0, pmem_id=0):
        self.used += mem_size
        if self.used > self.peak:
            self.peak = self.used

    def free_postprocess(self, device_id, mem_size, mem_ptr=0, pmem_id=0):
        self.used -= mem_size


def stats_parseval(solver, st, wkx):
    """x-y-averaged moments straight from spectral coeffs (no IFFT)."""
    ia, ib = solver.ialpha[..., None], solver.ibeta[..., None]
    Dz = lambda f: solver._apply_z(solver.Dz_T, f)
    uh = T.hermitian_xy(st['u'], xp); vh = T.hermitian_xy(st['v'], xp); wh = T.hermitian_xy(st['w'], xp)
    out = [T.xy_mean(uh), T.xy_mean(vh), T.xy_mean(wh),
           T.xy_cov(uh, uh, wkx), T.xy_cov(vh, vh, wkx), T.xy_cov(wh, wh, wkx), T.xy_cov(uh, wh, wkx)]
    oxh = ib * wh - Dz(vh); oyh = Dz(uh) - ia * wh; ozh = ia * vh - ib * uh
    out += [T.xy_mean(oxh), T.xy_mean(oyh), T.xy_mean(ozh),
            T.xy_cov(oxh, oxh, wkx), T.xy_cov(oyh, oyh, wkx), T.xy_cov(ozh, ozh, wkx)]
    return out


def stats_physical(solver, st):
    """Same moments via inverse FFT to physical space (the pre-Parseval way)."""
    Nx, Ny = solver.Nx, solver.Ny
    ia, ib = solver.ialpha[..., None], solver.ibeta[..., None]
    Dz = lambda f: solver._apply_z(solver.Dz_T, f)
    u = T.spec_to_phys(st['u'], Nx, Ny, xp); v = T.spec_to_phys(st['v'], Nx, Ny, xp)
    w = T.spec_to_phys(st['w'], Nx, Ny, xp)
    out = [u.mean((0, 1)), v.mean((0, 1)), w.mean((0, 1)),
           (u * u).mean((0, 1)), (v * v).mean((0, 1)), (w * w).mean((0, 1)), (u * w).mean((0, 1))]
    ox = T.spec_to_phys(ib * st['w'] - Dz(st['v']), Nx, Ny, xp)
    oy = T.spec_to_phys(Dz(st['u']) - ia * st['w'], Nx, Ny, xp)
    oz = T.spec_to_phys(ia * st['v'] - ib * st['u'], Nx, Ny, xp)
    out += [ox.mean((0, 1)), oy.mean((0, 1)), oz.mean((0, 1)),
            (ox * ox).mean((0, 1)), (oy * oy).mean((0, 1)), (oz * oz).mean((0, 1))]
    return out


def run_mode(mode):
    cfg.mode = mode
    mempool.free_all_blocks()
    h = PeakHook()
    with NvmlSampler() as nvml_all, h:                    # real GPU peak over the whole run
        t0 = time.perf_counter(); solver = Solver(cfg, xp); sync()
        build_time = time.perf_counter() - t0             # one-time factor build + setup
        state = (cio.initial_field(solver, cfg, xp) if cfg.init == "perturb"
                 else cio.load_restart(cfg.init, solver, xp))
        for _ in range(WARMUP):
            state = solver.step(state)
        sync()
        build_peak = h.peak
        h.peak = h.used
        for _ in range(2):
            state = solver.step(state)
        sync()
        resident = h.used                                 # factors + state + persistent buffers
        h.peak = h.used
        with NvmlSampler() as nvml_step:                  # real GPU peak during steady stepping
            ms_step = timeit(lambda: solver.step(dict(state)), N, warm=2)
        step_peak = h.peak
    nvml_peak = nvml_all.peak / MB                        # OOM-relevant: max device mem any instant
    nvml_step_MB = nvml_step.peak / MB

    # component breakdown + stats + io (re-uses the live solver/state)
    u, v, w, zeta = state['u'], state['v'], state['w'], state['zeta']
    wkx = T.xy_kx_weight(solver.Nkx, xp)
    rhs = solver._apply_band(solver.D0_b, w)
    ms_nl = timeit(lambda: solver.nonlinear(u, v, w), max(N // 2, 10))
    ms_solve = timeit(lambda: solver._solve_banded(solver._bf_os[0], solver._sc_os[0], rhs), N)
    ms_recover = timeit(lambda: solver._recover_uv(w, zeta), N)
    ms_stats_p = timeit(lambda: stats_parseval(solver, state, wkx), N)
    ms_stats_f = timeit(lambda: stats_physical(solver, state), max(N // 2, 10))

    import os
    tmp = "output/_bench_io.npz"
    ms_io_restart = timeit(lambda: cio.save_restart(dict(state), solver, tmp), 5, warm=1)
    series = {k: np.zeros((100, solver.Nz)) for k in
              ("Um", "Vm", "Wm", "uu", "vv", "ww", "uw")}
    ms_io_dump = timeit(lambda: np.savez("output/_bench_series.npz", **series), 5, warm=1)
    for f in (tmp, "output/_bench_series.npz"):
        if os.path.exists(f): os.remove(f)

    del solver, state
    mempool.free_all_blocks()
    return dict(mode=mode, ms_step=ms_step, steps_per_s=1e3 / ms_step,
                ms_nonlinear=ms_nl, ms_solve_x6=ms_solve * 6, ms_recover_x3=ms_recover * 3,
                ms_stats_parseval=ms_stats_p, ms_stats_physical=ms_stats_f,
                build_time_s=build_time,
                resident_MB=resident / MB, working_set_MB=(step_peak - resident) / MB,
                hook_step_peak_MB=step_peak / MB, hook_build_peak_MB=build_peak / MB,
                nvml_peak_MB=nvml_peak, nvml_step_MB=nvml_step_MB,
                ms_io_restart=ms_io_restart, ms_io_dump=ms_io_dump)


nx, ny, nz = cfg.grid.nx, cfg.grid.ny, cfg.grid.nz
res = {"grid": [nx, ny, nz], "re": cfg.physics.re, "n_timed": N}
for mode in ("performance", "memory"):
    res[mode] = run_mode(mode)
p, m = res["performance"], res["memory"]


def fmt(key, unit="", scale=1.0, f="{:.2f}"):
    a, b = p.get(key), m.get(key)
    a = f.format(a * scale) if isinstance(a, (int, float)) else "n/a"
    b = f.format(b * scale) if isinstance(b, (int, float)) else "n/a"
    return f"| {key} {unit} | {a} | {b} |"


lines = [
    f"# Benchmark — {nx}x{ny}x{nz}, Re_bulk={cfg.physics.re} ({N} timed steps)", "",
    "## Timing (ms unless noted)", "",
    "| metric | performance | memory |", "|---|--:|--:|",
    fmt("ms_step"), fmt("steps_per_s", f="{:.2f}"),
    fmt("ms_nonlinear"), fmt("ms_solve_x6"), fmt("ms_recover_x3"),
    fmt("build_time_s", "(s, one-time)"),
    "", "## Per-step statistics overhead (if sampling every step)", "",
    "| metric | performance | memory |", "|---|--:|--:|",
    fmt("ms_stats_parseval"), fmt("ms_stats_physical"),
    f"| stats overhead (Parseval, % of step) | {100*p['ms_stats_parseval']/p['ms_step']:.1f} | "
    f"{100*m['ms_stats_parseval']/m['ms_step']:.1f} |",
    f"| Parseval speedup vs physical | {p['ms_stats_physical']/p['ms_stats_parseval']:.1f}x | "
    f"{m['ms_stats_physical']/m['ms_stats_parseval']:.1f}x |",
    "", "## Memory (MB) — actual GPU (NVML) is the OOM-relevant number", "",
    "| metric | performance | memory |", "|---|--:|--:|",
    fmt("nvml_peak_MB", "(GPU peak, whole run incl. build)", f="{:.0f}"),
    fmt("nvml_step_MB", "(GPU peak, steady stepping)", f="{:.0f}"),
    fmt("hook_build_peak_MB", "(cupy-allocator est., build)", f="{:.0f}"),
    fmt("hook_step_peak_MB", "(cupy-allocator est., steady)", f="{:.0f}"),
    fmt("resident_MB", "(cupy-allocator est., factors+state)", f="{:.0f}"),
    "", "## I/O (ms per write to disk)", "",
    "| metric | performance | memory |", "|---|--:|--:|",
    fmt("ms_io_restart"), fmt("ms_io_dump"),
]
report = "\n".join(l for l in lines if l is not None)
print(report)
print(f"\nsummary: performance {m['ms_step']/p['ms_step']:.2f}x faster per step; "
      f"actual GPU peak (NVML) {p['nvml_peak_MB']:.0f} vs {m['nvml_peak_MB']:.0f} MB "
      f"-> memory {p['nvml_peak_MB']/m['nvml_peak_MB']:.1f}x smaller")
open("bench_report.md", "w").write(report + "\n")
json.dump(res, open("bench_results.json", "w"), indent=2)
print("\n-> bench_report.md, bench_results.json")
