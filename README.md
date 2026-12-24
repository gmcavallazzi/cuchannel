# cuChannel

A compact, GPU-resident **direct numerical simulation** of incompressible plane
channel flow, in the velocity–vorticity (Orr–Sommerfeld / Squire) formulation
with Fourier discretization in the wall-parallel directions and 4th-order compact
finite differences in the wall-normal direction. Time advance is a low-storage
IMEX Runge–Kutta (implicit viscous, explicit nonlinear); constant-flow-rate (CFR)
or constant-pressure-gradient (CPG) forcing.

It runs in **two GPU modes that compute exactly the same thing**, optimized for
opposite ends of the speed/memory trade:

- **`performance`** — *spend memory to go faster.* Persistent, preallocated work
  buffers; the 3/2-dealiased FFT pad buffers are reused (zeroed once, only the
  low modes overwritten); the six symmetric stress products are formed together;
  the cupy memory pool is left to grow.
- **`memory`** — *give memory back whenever it costs little speed.* The dealiased
  stress products are formed one at a time (one resident, not six) and no
  persistent pad buffers are kept — lowering the per-step working set for ~8%
  slower stepping.

Both modes assemble the OS/Squire LU factors **directly in banded form** from the
compact stencils (never forming the dense `(Nmodes,Nz,Nz)` operator), so the
factor build is `O(Nz·Nmodes) ∝ n³` and there is no large build-time transient in
either mode.

The two modes are **numerically identical** — same floating-point operations, only
buffer management and product ordering differ — verified bit-for-bit in
`tests/test_modes_identical.py`.

## Why two modes

The solver is already lean: it evolves two scalars (`w`, `ζ`) instead of three
velocities + pressure (no pressure Poisson solve), uses **banded** compact
operators (`O(N_z)`, not a dense `O(N_z²)` inverse), reconstructs `u, v`
algebraically only when needed, and builds its factors band-directly (no dense
operator). The per-step cost is **compute-bound** (nonlinear FFTs ~78%), so the
performance mode's edge is modest (~8% faster) and it costs ~1.2× the GPU memory
of the memory mode. Both modes scale ∝ n³ in memory, so both reach large grids
(256³ at ~12 GB on the GB10) — the memory mode just sits a bit lower throughout.

## Installation

```bash
pip install -e .                 # core (numpy, scipy, pyyaml) — CPU/test path
pip install cupy-cuda12x         # GPU runtime: the cupy wheel matching your CUDA
pip install -e .[bench]          # optional: nvidia-ml-py for the GPU-memory readout
```
Pure Python — no build step. The CPU/numpy backend runs everywhere (used by the
tests); the GPU path needs cupy.

## Quick start

```bash
# run a simulation (self-contained: default IC is a perturbed laminar mean)
python main.py configs/cube128_re180.yaml          # mode set in the yaml

# benchmark both modes (idle GPU recommended)
python bench.py configs/cube128_re180.yaml 50      # -> bench_report.md, bench_results.json
python bench_sweep.py                              # grid-size sweep -> bench_sweep_report.md

# tests (no GPU needed, a few seconds; one more test runs if there is a GPU)
pytest
```

To start from a **developed turbulent field** instead of the perturbed laminar IC, give
`init` one of the closed-channel fields on Zenodo,
[10.5281/zenodo.22099568](https://doi.org/10.5281/zenodo.22099568) (CC-BY-4.0):

| file | Re_τ | box | size |
|---|--:|---|--:|
| `tor180c256_seed.npz` | 180 | 4π × 2π | 0.5 GB |
| `re395full_seed_384x256x200_g26.npz` | 395 | 7.78 × 3.24 | 0.6 GB |
| `m950_seed_768x640x320.npz` | 912 | 2π × π | 5.1 GB |

```bash
mkdir -p seeds
curl -L -o seeds/tor180c256_seed.npz \
    "https://zenodo.org/records/25556376/files/tor180c256_seed.npz?download=1"
python main.py configs/channel_re180.yaml
```

These are staggered velocity fields saved by
[torChannel](https://github.com/gmcavallazzi/torChannel) or
[slChannel](https://github.com/gmcavallazzi/SLchannel). Any closed-channel field of those
codes works, on any grid: `init` keeps the Fourier modes both grids resolve, interpolates
in z and forms w and ζ. Use the box of the field, or it is stretched.

A cuchannel restart is read as it is, on the same grid. For a finer grid:
```bash
python make_init.py your_restart.npz configs/cube128_re180.yaml output/init.npz
# then set `init: output/init.npz` in the yaml
```

## Benchmark — 128×128×128, Re_τ ≈ 180

Hardware: NVIDIA GB10, with `kernels: reference`. `bench.py` writes the full report to `bench_report.md`.
**The memory number that matters is the actual per-process GPU footprint from
NVML** (what triggers OOM), sampled at its peak by a background thread. A cupy
memory hook also counts *live allocated* bytes, but that under-reports the real
footprint — cuFFT workspace + CUDA context live outside cupy's pool, and NVML sees
them too. Headline:

| metric | performance | memory |
|---|--:|--:|
| ms / step | 152 | 164 |
| steps / s | 6.6 | 6.1 |
| ms / step — nonlinear (×3) · solve (×6) · recover (×3) | 39·9·16 | 43·9·16 |
| per-step stats accumulate (Parseval) | 13.2 ms (8.7%) | 13.4 ms (8.2%) |
| ↳ vs old physical-IFFT stats | 19.6 ms (1.5× slower) | 19.7 ms |
| **GPU memory, NVML peak (MB)** | **1937** | **1639** |
| cupy-allocator estimate, steady (MB) | 1509 | 1226 |
| restart save · stats-dump (ms/write) | 903 · 0.9 | 899 · 1.1 |

**Performance is 1.08× faster per step for ~1.2× the real GPU memory** (1937 vs
1639 MB). There is no longer a separate build spike: the OS/Squire factors are
assembled **directly in banded form** from the compact stencils, so the build is
`O(Nz·Nmodes)` (∝ n³, the factor size) instead of forming the dense
`(Nmodes,Nz,Nz)` operator (∝ n⁴) — peak == steady for both modes. The step is
compute-bound (nonlinear FFTs ~78%), which is why the speed gap is small. Note: a
full-field restart is ~0.9 s to write — accumulate stats in memory each step
(cheap, the Parseval path) and dump the small series periodically; don't
checkpoint fields every step.

### Grid-size scaling (one fixed field, reinterpolated; `bench_sweep.py`)

Peak GPU memory (NVML, MB) — both modes now scale ∝ n³ and 256³ fits in both:

| grid | perf ms/step | mem ms/step | perf GPU | mem GPU |
|---|--:|--:|--:|--:|
| 96³  | 54  | 57  | 1043  | 941  |
| 128³ | 153 | 164 | 1988  | 1710 |
| 160³ | 323 | 348 | 3533  | 2996 |
| 192³ | 555 | 593 | 5836  | 4912 |
| 256³ | 1351 | 1444 | 13291 | 11113 |

### Fused and reference kernels (`bench_kernels.py`)

`kernels: fused` (default on the GPU) runs `cuchannel/kernels.py`; `kernels: reference`
runs the same discretization one array operation at a time, which is also what the CPU
backend does. The two agree to rounding (relative difference below 1e-13 after a few
steps, both in double). NVIDIA GB10 at 710–720 MHz, performance mode, ms per step:

| grid | kernels | step | stresses | right-hand sides | solves | recover u, v |
|---|---|--:|--:|--:|--:|--:|
| 128³ | reference | 327 | 215 | 54 | 12 | 46 |
| 128³ | fused | 87 | 67 | 11 | 5 | 3 |
| 128³ | fused, `precision: mixed` | 33 | 15 | 9 | 5 | 3 |
| 192³ | reference | 1217 | 803 | 178 | 42 | 197 |
| 192³ | fused | 305 | 242 | 32 | 20 | 10 |
| 192³ | fused, `precision: mixed` | 127 | 58 | 36 | 20 | 10 |

`precision: mixed` runs the transforms, the products and the stencils on the stresses in
single precision; the evolved fields, the viscous terms and the implicit solves stay in
double (the default everywhere). On a turbulent 128³ field at Re_τ ≈ 180 one substep then
differs from double precision by 2e-7 in $w$ and 2e-6 in $\zeta$ (relative, maximum).

The two tables above were measured at a higher GPU clock, so their times do not compare
with these. With the fused kernels in mixed precision a 128³ run takes about 1.0 GB in
either mode, and `performance` is 2% faster.

## Governing equations and numerical method

### Flow and non-dimensionalization
Incompressible flow between two parallel walls, periodic in the wall-parallel
directions. Axes: $x$ streamwise, $y$ spanwise, $z$ wall-normal, with walls at
$z=0,2$ (gap $=2$, reference length $=$ half-gap $\delta=1$). Lengths are scaled by
$\delta$; under a constant pressure gradient (CPG) velocity is scaled by the
friction velocity $u_\tau$ so $\mathrm{Re}\equiv\mathrm{Re}_\tau$, while under
constant flow rate (CFR) `re` is the bulk Reynolds number (target bulk $=1$). The
incompressible Navier–Stokes equations are

$$\frac{\partial \mathbf u}{\partial t} + (\mathbf u\cdot\nabla)\mathbf u
   = -\nabla p + \tfrac{1}{\mathrm{Re}}\nabla^2\mathbf u,\qquad \nabla\cdot\mathbf u = 0,$$

with no-slip at the walls.

### Velocity–vorticity (Orr–Sommerfeld / Squire) reduction
Pressure is eliminated analytically by taking the wall-normal components of the
curl and double-curl of the momentum equation. The state is **two scalar fields** —
the wall-normal velocity $w$ and the wall-normal vorticity
$\zeta=\partial_y u-\partial_x v$ — evolved by

$$\frac{\partial}{\partial t}\nabla^2 w = h_v + \tfrac{1}{\mathrm{Re}}\nabla^4 w,
  \qquad w=\partial_z w = 0 \text{ at the walls (4th order)},$$

$$\frac{\partial \zeta}{\partial t} = h_\zeta + \tfrac{1}{\mathrm{Re}}\nabla^2\zeta,
  \qquad \zeta = 0 \text{ at the walls (2nd order)}.$$

The nonlinear forcings are the wall-normal projections of the (double-)curl of the
advective term $H_i=-\partial_j(u_i u_j)$ (divergence form; $=-(\mathbf u\cdot\nabla)u_i$):

$$h_v = -\frac{\partial}{\partial z}\Big(\frac{\partial H_x}{\partial x}+\frac{\partial H_y}{\partial y}\Big) + \nabla_h^2 H_z,
  \qquad h_\zeta = \frac{\partial H_x}{\partial y}-\frac{\partial H_y}{\partial x},$$

with $\nabla_h^2=\partial_x^2+\partial_y^2$. **There is no pressure Poisson solve** —
incompressibility is built into the formulation.

### Recovering $u,v$ and the mean flow
For each non-trivial Fourier mode $(\alpha,\beta)\neq(0,0)$, $u$ and $v$ are
recovered algebraically (a $2\times2$ system) from continuity and the definition of
$\zeta$:

$$i\alpha\,u + i\beta\,v = -\partial_z w,\quad i\beta\,u - i\alpha\,v = \zeta
  \;\Rightarrow\;
  u=\frac{i\alpha\,\partial_z w - i\beta\,\zeta}{k^2},\;
  v=\frac{i\beta\,\partial_z w + i\alpha\,\zeta}{k^2},\;\; k^2=\alpha^2+\beta^2.$$

The $(0,0)$ mode carries the mean profiles $\bar u(z),\bar v(z)$. Under **CFR** the
mean streamwise pressure gradient is the unknown that holds the bulk velocity fixed;
because the mean's response to the gradient is linear it is precomputed once and the
required gradient is obtained by a single scalar rescaling each substep — no
iteration, no extra solve.

### Discretization
- **Fourier** (real FFT) in $x$ and $y$: the modes decouple in-plane, leaving one
  independent 1-D wall-normal problem per $(\alpha,\beta)$.
- **4th-order compact (Padé) finite differences** in $z$ on a wall-clustered
  $\tanh$ mesh. Derivatives satisfy a banded relation $D_0 f^{(k)} = D_k f$, giving
  near-spectral accuracy from a pentadiagonal stencil — $O(N_z)$ work, not $O(N_z^2)$.
- Nonlinear products are formed **pseudo-spectrally** on the $3/2$-dealiased grid.
- **Time advance:** a 3-substep low-storage IMEX Runge–Kutta — viscous (stiff) terms
  implicit, nonlinear (advective) terms explicit. The step is limited only by the
  advective CFL (adaptive `dt`), not the viscous limit. The implicit operators depend
  on `dt` only (through $\lambda=c/\mathrm{d}t$), so they are factored once and reused;
  with adaptive stepping `dt` is quantized so refactorization is rare.

### What makes it fast (and lean)
- **Velocity–vorticity** → no pressure solve, two evolved scalars instead of four.
- **Banded compact operators** → $O(N_z)$. The implicit OS/Squire operators are
  row-equilibrated so a **pivot-free banded LU** matches the dense solve to machine
  precision; factors are stored as $O(N_z)$ bands and applied by a single fused
  forward/back **kernel** (real & imaginary parts as independent right-hand sides;
  mode-fastest layout for coalesced reads).
- **Fused kernels** (`cuchannel/kernels.py`): one launch per substep forms all the
  wall-normal stencils and both right-hand sides, one solves each implicit system along
  the contiguous $z$ axis with five factors per point and no division, and one recovers
  $u,v$, with $\partial_z w$ from a banded compact solve.
- **Eight transforms per substep**: $h_v$ and $h_\zeta$ only see $uu-ww$ and $vv-ww$, the
  trace being absorbed by the pressure, so five stresses are enough. $z$ stays contiguous
  (strided FFTs, no transposes), only the resolved columns are transformed in $y$, and
  each complex FFT in $x$ carries two $z$-levels.
- **Direct banded assembly** of those factors from the stencils — the dense
  $(N_\text{modes},N_z,N_z)$ operator is never formed, so the factor build is $O(n^3)$,
  not $O(n^4)$ (this is what lets large grids fit).
- **Batched over all Fourier modes** (one kernel), **fused elementwise kernels** for
  the RHS assembly / divergence-form nonlinear / stress products (no temporaries).
- **Spectral (Parseval) statistics:** $x$–$y$ averages come straight from the
  coefficients ($\langle f g\rangle(z)=\sum_{\alpha,\beta} w_\alpha\,\mathrm{Re}(\hat f\hat g^{*})$),
  with no inverse transform.
- **Device-resident inner loop:** diagnostics computed in spectral space, no
  per-step host synchronization.
- **Dual mode** (performance / memory): identical numerics, different buffer strategy.

### References
- J. Kim, P. Moin & R. Moser, *Turbulence statistics in fully developed channel flow
  at low Reynolds number*, J. Fluid Mech. **177** (1987) 133–166 — the velocity–vorticity
  spectral channel-DNS formulation.
- P. Luchini & M. Quadrio, *A low-cost parallel implementation of direct numerical
  simulation of wall turbulence*, J. Comput. Phys. **211** (2006) 551–571 — the compact
  finite-difference wall-normal scheme this code ports to the GPU.

## Layout

```
cuchannel/      package: config, compact (mesh+stencils), transform (FFT+stats),
                 kernels (fused GPU kernels), solver (mode-aware), io (restart I/O)
main.py          run a simulation from a yaml
bench.py         dual-mode benchmark (timing breakdown, stats overhead, memory, I/O)
bench_sweep.py   grid-size sweep of both modes
bench_kernels.py fused against reference kernels: timing and agreement
make_init.py     (optional) regrid a turbulent restart onto a target grid
configs/         cube128_re180.yaml, channel_re180.yaml (from a turbulent field)
tests/           numerics / dual-mode / kernel / start-field / config tests (CPU, a few seconds)
pyproject.toml · LICENSE (MIT)
```

Set the mode with `mode: performance` / `mode: memory` in the yaml (default
`performance`). The CPU/numpy backend works for testing; the modes differ only in
the GPU buffer strategy and are verified bit-identical.
