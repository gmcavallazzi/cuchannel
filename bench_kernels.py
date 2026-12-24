#!/usr/bin/env python
"""Time the fused kernels, double and mixed, against the reference code; compare the fields.

    python bench_kernels.py configs/channel128_re180.yaml [steps] [--n 192]

Needs an idle GPU. Prints ms per step and per part (median of alternating rounds), and
the relative difference between the two after the timed steps from the same field.
"""
import argparse
import copy
import subprocess
import time

import cupy as cp
import numpy as np

from cuchannel import io as cio
from cuchannel.config import load_config
from cuchannel.solver import Solver, _RK_A, _RK_B, _RK_C

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
ap.add_argument("config", nargs="?", default="configs/channel128_re180.yaml")
ap.add_argument("steps", nargs="?", type=int, default=10)
ap.add_argument("--n", type=int, help="use an n^3 grid")
ap.add_argument("--rounds", type=int, default=3)
args = ap.parse_args()
cfg = load_config(args.config)
if args.n:
    cfg.grid.nx = cfg.grid.ny = cfg.grid.nz = args.n
sync = cp.cuda.runtime.deviceSynchronize


def ms(fn, n):
    sync(); t = time.perf_counter()
    for _ in range(n):
        fn()
    sync()
    return (time.perf_counter() - t) / n * 1e3


def clock():
    q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return q.stdout.strip()


cases = {}
for name, kind, precision in (("reference", "reference", "double"), ("fused", "fused", "double"),
                              ("fused, mixed", "fused", "mixed")):
    c = copy.deepcopy(cfg); c.kernels, c.precision = kind, precision
    s = Solver(c, cp)
    if not cases:                                    # one start field for all
        start = (cio.initial_field(s, c, cp) if c.init == "perturb" else cio.load_restart(c.init, s, cp))
        for _ in range(3):
            start = s.step(start)
    cases[name] = s

rows = {name: [] for name in cases}
for r in range(args.rounds + 1):                     # round 0 warms up: compilation, plans, pool
    for name, s in cases.items():
        st = start
        S = s.stresses(st["u"], st["v"], st["w"])
        lam = _RK_C[1] / s.dt
        asm = lambda: s._assemble(S, st["w"], st["zeta"], st["old_w"], st["old_z"], lam, _RK_A[1], _RK_B[1])
        rhs = asm()[2]
        t = [ms(lambda: s.step(dict(st)), args.steps),
             3 * ms(lambda: s.stresses(st["u"], st["v"], st["w"]), args.steps), 3 * ms(asm, args.steps),
             6 * ms(lambda: s._solve_banded(s._bf_os[1], s._sc_os[1], rhs), args.steps),
             3 * ms(lambda: s._recover_uv(st["w"], st["zeta"]), args.steps)]
        if r:
            rows[name].append(t)

g = cfg.grid
print(f"{g.nx}x{g.ny}x{g.nz}, clock {clock()}, ms per step")
print(f"{'':16s} {'step':>8s} {'stresses':>9s} {'rhs':>8s} {'solve':>8s} {'recover':>8s} {'spread %':>9s}")
for name, t in rows.items():
    t = np.array(t); m = np.median(t, 0)
    print(f"{name:16s} {m[0]:8.2f} {m[1]:9.2f} {m[2]:8.2f} {m[3]:8.2f} {m[4]:8.2f} "
          f"{100 * np.ptp(t[:, 0]) / m[0]:9.1f}")

end = {}
for name, s in cases.items():
    st = dict(start)
    for _ in range(args.steps):
        st = s.step(st)
    end[name] = st
for name in list(cases)[1:]:
    d = {k: float(cp.abs(end[name][k] - end["reference"][k]).max() / cp.abs(end["reference"][k]).max())
         for k in ("u", "v", "w", "zeta")}
    print(f"{name} vs reference after {args.steps} steps:", " ".join(f"{k} {x:.1e}" for k, x in d.items()))
