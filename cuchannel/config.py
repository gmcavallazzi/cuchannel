"""Configuration for the compact-difference DNS (Luchini-Quadrio port)."""
from __future__ import annotations
from dataclasses import dataclass, field
import yaml


@dataclass
class PhysicsConfig:
    re: float = 180.0          # Reynolds number; meaning set by the forcing:
                               #   CPG (meanpx=1)  → Re_τ
                               #   CFR (meanflowx) → bulk/centerline Reynolds


@dataclass
class DomainConfig:
    lx: float = 2.67           # streamwise period  (= 2π/α0)
    ly: float = 0.8            # spanwise   period  (= 2π/β0)
    # wall-normal gap is fixed at 2 (reference length = half-gap = 1)


@dataclass
class GridConfig:
    nx: int = 64               # streamwise physical Fourier points
    ny: int = 64               # spanwise   physical Fourier points
    nz: int = 100              # wall-normal intervals (nodes iz=-1..nz+1)
    htcoeff: float = 1.8       # tanh wall-clustering strength


@dataclass
class TimeConfig:
    dt: float = 0.002          # initial timestep (and cap if adaptive)
    t_max: float = 10.0
    dt_save: float = 0.5
    adaptive: bool = False     # adapt dt from the convective CFL each dt_check steps
    cfl: float = 0.8           # target CFL when adaptive
    dt_check: int = 10         # steps between dt recomputations
    dt_quantum: float = 1.0    # quantise dt to a geometric grid dt·q^k (round down)
                               # so the precomputed inverses rebuild only when dt
                               # crosses a level; 1.0 = off (continuous adaptive)


@dataclass
class ForcingConfig:
    meanpx: float = 1.0        # constant streamwise pressure gradient (CPG)
    meanpy: float = 0.0
    meanflowx: float = 0.0     # CFR target (0 = use CPG instead)
    meanflowy: float = 0.0


@dataclass
class GPUConfig:
    use_gpu: bool = True
    device_id: int = 0


@dataclass
class Config:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    domain:  DomainConfig  = field(default_factory=DomainConfig)
    grid:    GridConfig    = field(default_factory=GridConfig)
    time:    TimeConfig    = field(default_factory=TimeConfig)
    forcing: ForcingConfig = field(default_factory=ForcingConfig)
    gpu:     GPUConfig     = field(default_factory=GPUConfig)
    init: str = "perturb"      # "perturb" (laminar+noise) or a restart path
    amp: float = 0.05          # perturbation amplitude (in code velocity units)
    # Execution mode (GPU). Both modes run *identical* numerics — only buffer
    # management differs:
    #   "performance" — spend memory for speed: persistent work/pad buffers,
    #                   the 6 stress products held at once, pool left to grow.
    #   "memory"      — give memory back when it costs little: allocate/free
    #                   intermediates, form stress products one at a time, trim
    #                   the cupy pool each step.
    mode: str = "performance"
    # Wall-normal kernels on the GPU: "fused" (kernels.py) or "reference" (one array
    # operation at a time, what the CPU runs). Same discretisation, equal to rounding.
    kernels: str = "fused"
    # "double", or "mixed": transforms, products and the stencils on the stresses in
    # single precision; evolved fields, viscous terms and solves in double. GPU, fused.
    precision: str = "double"


def validate_config(cfg: "Config") -> None:
    if cfg.mode not in ("performance", "memory"):
        raise ValueError(f"mode must be 'performance' or 'memory', got {cfg.mode!r}")
    if cfg.kernels not in ("fused", "reference"):
        raise ValueError(f"kernels must be 'fused' or 'reference', got {cfg.kernels!r}")
    if cfg.precision not in ("double", "mixed"):
        raise ValueError(f"precision must be 'double' or 'mixed', got {cfg.precision!r}")


def load_config(path: str) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    cfg = Config(
        physics = PhysicsConfig(**raw.get("physics", {})),
        domain  = DomainConfig(**raw.get("domain", {})),
        grid    = GridConfig(**raw.get("grid", {})),
        time    = TimeConfig(**raw.get("time", {})),
        forcing = ForcingConfig(**raw.get("forcing", {})),
        gpu     = GPUConfig(**raw.get("gpu", {})),
        init    = raw.get("init", "perturb"),
        amp     = raw.get("amp", 0.05),
        mode    = raw.get("mode", "performance"),
        kernels = raw.get("kernels", "fused"),
        precision = raw.get("precision", "double"),
    )
    validate_config(cfg)
    return cfg
