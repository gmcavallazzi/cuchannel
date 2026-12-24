#!/usr/bin/env python
"""How long a time step takes on this machine's GPU.

    python speedtest.py                               # re180, performance mode, double and mixed
    python speedtest.py re180 re395 --mode performance memory --stages

Starts from developed turbulent fields (downloaded from Zenodo into seeds/ if they are not
there) and times steps of the real solver at a fixed dt, without output, statistics or CFL
checks. Prints a table and adds the results to speedtest.jsonl, one line per run.
The cases are those of torChannel's scripts/speedtest.py: same grid, box and start field.

--stages adds the time of each part of a step. Choose the GPU with CUDA_VISIBLE_DEVICES,
and leave it free of other work.
"""
import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

import cupy as cp
from cupy.cuda import memory_hook

from cuchannel import io as cio
from cuchannel.config import (Config, DomainConfig, ForcingConfig, GridConfig, PhysicsConfig,
                              TimeConfig)
from cuchannel.solver import Solver

PI = 3.141592653589793
# case: (bulk Reynolds number, box, grid, wall clustering, Zenodo record, start field, SHA-256)
CASES = {
    "re180": (2792.8, (4 * PI, 2 * PI), (192, 192, 256), 1.6, 22099569, "tor180c256_seed.npz",
              "9630c6fec810920aaf838486dfdbf1ab39be8b9437a6ae341305be4603e769f8"),
    "re395": (6875.0, (7.78, 3.24), (384, 256, 200), 2.6, 22142424,
              "re395full_seed_384x256x200_g26.npz",
              "c7cfe0f35ad2b418f9880d18b3d32a498d2b39936d34497f0c4712a97d3f7577"),
}
sync = cp.cuda.runtime.deviceSynchronize
pool = cp.get_default_memory_pool()


def fetch(case, folder):
    """Path of the start field of a case, downloaded if it is not there."""
    record, file, digest = CASES[case][4:]
    path = os.path.join(folder, file)
    if not os.path.exists(path):
        os.makedirs(folder, exist_ok=True)
        print(f"downloading {file}", flush=True)
        h = hashlib.sha256()
        url = f"https://zenodo.org/records/{record}/files/{file}?download=1"
        with urllib.request.urlopen(url, timeout=300) as r, open(path + ".part", "wb") as f:
            for block in iter(lambda: r.read(1 << 20), b""):
                f.write(block)
                h.update(block)
        if h.hexdigest() != digest:
            os.remove(path + ".part")
            sys.exit(f"{file}: wrong checksum, try again")
        os.replace(path + ".part", path)
    return path


def nvidia_smi(query, what="gpu"):
    """Rows of an nvidia-smi query for the GPU in use, or None."""
    try:
        gpu = f"GPU-{uuid.UUID(bytes=cp.cuda.runtime.getDeviceProperties(0)['uuid'])}"
        out = subprocess.run(["nvidia-smi", "-i", gpu, f"--query-{what}={query}",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        return [[x.strip() for x in line.split(",")] for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return None


def bandwidth():
    """GPU memory bandwidth in GB/s: a = b + 2 c on arrays far larger than any cache."""
    triad = cp.ElementwiseKernel("T b, T c", "T a", "a = b + 2 * c", "triad")
    n = 1 << 26
    a, b, c = (cp.ones(n, cp.float32) for _ in range(3))
    best = 1e9
    for _ in range(6):                        # the first one compiles
        sync()
        t = time.perf_counter()
        for _ in range(10):
            triad(b, c, a)
        sync()
        best = min(best, time.perf_counter() - t)
    return 10 * 3 * 4 * n / best / 1e9


class Run:
    """Solver and state of a case, at the dt of the convective CFL."""

    def __init__(self, case, mode, precision, args):
        re, (lx, ly), (nx, ny, nz), stretch = CASES[case][:4]
        cfg = Config(physics=PhysicsConfig(re), domain=DomainConfig(lx, ly),
                     grid=GridConfig(nx, ny, nz, stretch), time=TimeConfig(dt=0.02),
                     forcing=ForcingConfig(meanpx=0.0, meanflowx=1.0),
                     mode=mode, precision=precision)
        self.solver = Solver(cfg, cp)
        self.state = cio.load_restart(fetch(case, args.seeds), self.solver, cp)
        self.solver.adapt_dt(self.solver.convective_inv_dt(self.state), args.cfl, cfg.time.dt)

    def steps(self, n):
        """Seconds for n steps."""
        sync()
        t = time.perf_counter()
        for _ in range(n):
            self.state = self.solver.step(self.state)
        sync()
        return time.perf_counter() - t


def clock_and_power(run, block):
    """Clock (MHz) and power (W) read while the GPU is running steps."""
    with ThreadPoolExecutor(1) as threads:
        reading = threads.submit(nvidia_smi, "clocks.sm,power.draw")
        while not reading.done():
            run.steps(min(block, 5))
    values = (reading.result() or [[None, None]])[0]
    return [v if v and v[0].isdigit() else None for v in values]


class Peak(memory_hook.MemoryHook):
    """Most memory in use by cupy arrays and FFT work areas."""
    name = "Peak"
    peak = 0

    def malloc_postprocess(self, **kwargs):
        self.peak = max(self.peak, pool.used_bytes())


def stages(run, n):
    """Milliseconds per step in each part of a step. Waiting for the GPU around each part
    makes the total slightly longer than a free step."""
    total = {}

    def wrap(name, label):
        original = getattr(run.solver, name)

        def timed(*args):
            sync()
            t = time.perf_counter()
            out = original(*args)
            sync()
            total[label] = total.get(label, 0.0) + time.perf_counter() - t
            return out
        setattr(run.solver, name, timed)

    parts = {"stresses": "stresses (FFTs)", "_assemble": "right-hand sides",
             "_solve_banded": "implicit solves", "_recover_uv": "recover u, v"}
    for name, label in parts.items():
        wrap(name, label)
    try:
        run.steps(2)
        total.clear()
        whole = run.steps(n)
    finally:
        for name in parts:
            delattr(run.solver, name)         # back to the methods of the class
    total["everything else"] = whole - sum(total.values())
    return {k: 1e3 * v / n for k, v in sorted(total.items(), key=lambda kv: -kv[1])}


def measure(case, mode, precision, args):
    gc.collect()
    pool.free_all_blocks()
    run = Run(case, mode, precision, args)
    grid = CASES[case][2]
    points = grid[0] * grid[1] * grid[2]
    first = run.steps(1)                      # compiles the kernels, factors for this dt
    run.steps(10)
    one = run.steps(5) / 5
    block = max(2, min(int(args.seconds / 5 / one), 400))
    times = [run.steps(block) / block for _ in range(3)]
    clock, power = clock_and_power(run, block)
    times += [run.steps(block) / block for _ in range(2)]
    ms = 1e3 * statistics.median(times)
    with Peak() as hook:
        run.steps(3)
    process = {pid: mb for pid, mb in nvidia_smi("pid,used_memory", "compute-apps") or []}
    process = process.get(str(os.getpid()), "")
    row = {"case": case, "mode": mode, "precision": precision, "grid": grid,
           "dt": run.solver.dt, "cfl": args.cfl, "steps": 5 * block, "ms_per_step": ms,
           "spread_percent": 100 * (max(times) - min(times)) / statistics.median(times),
           "ns_per_point": 1e6 * ms / points, "first_step_s": first,
           "peak_memory_gb": hook.peak / 1e9,
           "process_memory_gb": int(process) * 2**20 / 1e9 if process.isdigit() else None,
           "clock_mhz": clock, "power_w": power}
    if not all(bool(cp.isfinite(run.state[k]).all()) for k in ("w", "zeta")):
        raise RuntimeError("the velocity is not finite after the timed steps")
    print(f"{case:7s}{mode:13s}{precision:8s}{' x '.join(map(str, grid)):>15s}{ms:9.2f}"
          f"{row['spread_percent']:7.1f}%{row['ns_per_point']:10.2f}{row['dt']:9.4f}"
          f"{row['peak_memory_gb']:9.2f}{row['process_memory_gb'] or float('nan'):12.2f}"
          f"{clock or '-':>7s}{power or '-':>8s}", flush=True)
    if args.stages:
        row["stages_ms"] = stages(run, max(5, min(block, 30)))
        whole = sum(row["stages_ms"].values())
        for name, t in row["stages_ms"].items():
            print(f"    {name:20s}{t:9.2f} ms {100 * t / whole:5.1f}%")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="*", metavar="CASE", help=f"{', '.join(CASES)} (default re180)")
    p.add_argument("--mode", nargs="+", default=["performance"], choices=["performance", "memory"])
    p.add_argument("--precision", nargs="+", default=["double", "mixed"],
                   choices=["double", "mixed"])
    p.add_argument("--cfl", type=float, default=0.8, help="sets dt (default 0.8)")
    p.add_argument("--seconds", type=float, default=15.0, help="length of each timing")
    p.add_argument("--stages", action="store_true", help="time of each part of a step")
    p.add_argument("--seeds", default="seeds", help="folder of the start fields")
    p.add_argument("--out", default="speedtest.jsonl")
    args = p.parse_args()
    for c in args.cases:
        if c not in CASES:
            p.error(f"unknown case {c!r}: choose from {', '.join(CASES)}")

    gpu = cp.cuda.runtime.getDeviceProperties(0)
    others = {pid for pid, in nvidia_smi("pid", "compute-apps") or []} - {str(os.getpid())}
    if others:
        print(f"WARNING: {len(others)} other process(es) on this GPU, the times may be too long")
    info = {"gpu": gpu["name"].decode(), "gpu_uuid": str(uuid.UUID(bytes=gpu["uuid"])),
            "memory_gb": gpu["totalGlobalMem"] / 1e9, "cupy": cp.__version__,
            "cuda": cp.cuda.runtime.runtimeGetVersion(),
            "driver": (nvidia_smi("driver_version") or [[None]])[0][0],
            "bandwidth_gb_s": bandwidth(), "date": time.strftime("%Y-%m-%d %H:%M")}
    print(f"\n{info['gpu']}, {info['bandwidth_gb_s']:.0f} GB/s measured, driver {info['driver']}, "
          f"cupy {info['cupy']}, CUDA {info['cuda']}\n")
    print(f"{'case':28s}{'grid':>15s}{'ms/step':>9s}{'spread':>8s}{'ns/point':>10s}{'dt':>9s}"
          f"{'peak GB':>9s}{'process GB':>12s}{'MHz':>7s}{'W':>8s}")
    for case in args.cases or ["re180"]:
        for mode in args.mode:
            for precision in args.precision:
                try:
                    row = measure(case, mode, precision, args)
                except cp.cuda.memory.OutOfMemoryError:
                    print(f"{case:7s}{mode:13s}{precision:8s}  ran out of GPU memory")
                    continue
                with open(args.out, "a") as f:
                    f.write(json.dumps({**info, **row}) + "\n")
    print(f"\nAdded to {args.out}")


if __name__ == "__main__":
    main()
