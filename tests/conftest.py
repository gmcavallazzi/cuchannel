"""Shared pytest fixtures.  All tests run on the numpy (CPU) backend on a small
grid, so the suite needs no GPU and finishes in a second."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cuchannel.config import Config
from cuchannel.solver import Solver


def _config(mode="performance", nx=8, ny=8, nz=24, htcoeff=1.8):
    c = Config()
    c.grid.nx, c.grid.ny, c.grid.nz, c.grid.htcoeff = nx, ny, nz, htcoeff
    c.physics.re, c.time.dt, c.mode = 180.0, 0.01, mode
    c.forcing.meanpx, c.forcing.meanflowx = 0.0, 1.0      # CFR
    return c


@pytest.fixture
def config():
    """Factory: config(mode=...) -> Config on a small CFR grid."""
    return _config


@pytest.fixture
def solver():
    """A built Solver on the small CFR grid (performance mode, numpy)."""
    return Solver(_config(), np)


@pytest.fixture
def random_state():
    """Factory: random_state(solver, seed=0) -> a random spectral state dict."""
    def _rs(s, seed=0, amp=1e-2):
        rng = np.random.default_rng(seed)
        def fld():
            return (rng.standard_normal((s.Nkx, s.Nky, s.Nz))
                    + 1j * rng.standard_normal((s.Nkx, s.Nky, s.Nz))) * amp
        return {k: fld() for k in ("u", "v", "w", "zeta")}
    return _rs
