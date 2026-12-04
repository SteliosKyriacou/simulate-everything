"""simulate solver contract for rans3d, example application: the RANS-SST ONERA M6 wing (see wing.py, sim.yaml)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh import MeshConfig, baseline_params  # noqa: E402
from rans import Flow  # noqa: E402
from wing import WingConfig, WingSim  # noqa: E402

RE_MAC = 11.72e6
CONFIGS = {
    # seconds-to-minutes: used by `simulate check` (Taylor test) and the tests. It checks the discrete derivative,
    # not the physics, so the first cell is thick (3 mm, y+ ~ 200): the Taylor test moves every control-point
    # coordinate by 0.43 h m (h <= 1e-5: 4 um), and with first cells of 0.3 / 1 mm the central differences were
    # not in their h^2 regime down to h = 1e-5 (CD error 4e-5 / 1e-3); with 3 mm they converge like h^2 to
    # round-off (NOTES.md, "Gradient verification").
    "check": {"mesh": dict(ni=28, nj=20, nkw=8, ncap=2, nslit=6, d_wall=3e-3, r_far=6.0),
              "flow": dict(mach=0.5, re_per_length=1e6 / 0.64607), "levels": 1, "tol": 1e-13, "adjoint_tol": 1e-13,
              "max_iter": 200},
    # ~120k cells, M6 test conditions
    "coarse": {"mesh": dict(ni=84, nj=40, nkw=24, ncap=2, nslit=10, d_wall=2.8e-6), "flow": {}, "levels": 2},
    # ~0.97M cells, y+ ~ 1, M6 test conditions (M 0.8395, alpha 3.06 deg, Re_MAC 11.72e6)
    "default": {"mesh": {}, "flow": {}, "levels": 3},
    # ~1.07M cells, validation grid: default wall-normal (80, y+ ~ 1) and wing-span (48 + 4 cap) resolution,
    # 196 instead of 168 points around the section with extra LE clustering on the wing (first upper node at x/c
    # 4.2e-4 instead of 1.25e-3 with le_cluster 0.35; 2 instead of 1 intervals in the first 0.3 % chord), relaxed back to the plain
    # distribution over the first 3 slit stations beyond the tip, and 16 instead of 20 slit cells so that it fits in
    # 12 GB. Two sequencing levels (196 / 4 = 49 is odd). It does NOT converge (residual stalls at ~1e-3 in the
    # slit beyond the tip) and is not used for validation. See NOTES.md, "Validation grid fine_le".
    "fine_le": {"mesh": dict(ni=196, nslit=16, le_cluster=0.35, le_width=0.05), "flow": {}, "levels": 2},
}
_cache: dict = {}


def _sim(config) -> WingSim:
    c = config or CONFIGS["default"]
    key = repr(sorted((k, repr(v)) for k, v in c.items()))
    if key not in _cache:
        mc = MeshConfig(**c.get("mesh", {}))
        fl = Flow(**c.get("flow", {}))
        extra = {k: v for k, v in c.items() if k not in ("mesh", "flow")}
        _cache[key] = WingSim(WingConfig(mesh=mc, flow=fl, verbose=c.get("verbose", False), **{k: v for k, v in extra.items() if k != "verbose"}))
    return _cache[key]


def default_params() -> dict:
    return baseline_params(MeshConfig())


def simulate(params, config=None) -> dict:
    s = _sim(config)
    Q, G, info = s.solve(params)
    out = {k: float(v) for k, v in s.outputs(Q, G).items()}
    out.update(converged=bool(info.converged), newton_iterations=info.iterations,
               residual=float(info.history[-1]), seconds=float(info.total_seconds))
    return out


def gradients(params, outputs=("CL", "CD", "CM"), wrt=None, config=None) -> dict:
    s = _sim(config)
    g, _ = s.gradients(params, outputs=list(outputs), wrt=list(wrt) if wrt else ("cp", "weights"))
    return {o: {k: np.asarray(v) for k, v in g[o].items()} for o in g}
