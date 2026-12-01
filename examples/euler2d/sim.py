"""simulate solver contract for the hydrofoil Euler solver (see solver.py, sim.yaml)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solver import DT, Config, Hydrofoil, baseline_params  # noqa: E402

CONFIGS = {
    "check": {"ni": 40, "nj": 16, "d_wall": 0.02, "tol": 1e-13},    # seconds: used by `simulate check` (Taylor test)
    "coarse": {"ni": 80, "nj": 24, "d_wall": 0.008},
    "default": {"ni": 160, "nj": 48, "d_wall": 0.004},
    "fine": {"ni": 320, "nj": 96, "d_wall": 0.002},
}
_cache: dict = {}


def _solver(config) -> Hydrofoil:
    cfg = Config(**(config or CONFIGS["default"]))
    key = repr(cfg)
    if key not in _cache:
        _cache[key] = Hydrofoil(cfg)
    return _cache[key]


def default_params() -> dict:
    p = baseline_params(Config())
    return {"y_upper": p["y_upper"].numpy(), "y_lower": p["y_lower"].numpy(), "alpha_deg": 4.0}


def _torch(params) -> dict:
    return {k: torch.as_tensor(np.asarray(v, dtype=float), dtype=DT) for k, v in params.items()}


def simulate(params, config=None) -> dict:
    h = _solver(config)
    p = _torch(params)
    Q, z, info = h.solve(p)
    out = {k: float(v) for k, v in h.outputs(Q, p, z).items()}
    out.update(converged=info.converged, newton_iterations=info.iterations, residual=info.residual_history[-1])
    return out


def gradients(params, outputs=("CL", "CD"), wrt=None, config=None) -> dict:
    h = _solver(config)
    p = _torch(params)
    Q, z, info = h.solve(p)
    _, g, _ = h.gradients(Q, z, p, list(outputs), list(wrt) if wrt else None)
    return {o: {k: v.numpy() for k, v in g[o].items()} for o in g}
