"""The solver contract: every simulator simulate builds is a folder with

  sim.yaml        name, description, domain, tags, outputs, params, gradient_method
  sim.py          default_params() -> {name: float | array}
                  simulate(params, config=None) -> {output: float, ...}          (extra keys allowed)
                  gradients(params, outputs, wrt, config=None) -> {output: {param: array}}   [optional]
                  CONFIGS = {"check": {...cheap...}, "default": {...}}             [optional]
  proofs/*.lean   Lean 4 proofs (import Simulate / Mathlib), checked by `simulate check`
  tests/          pytest verification (MMS / analytic / benchmark / conservation ...)
  LEARNINGS.md    what was learned building it (ingested into the knowledge base)
  results/        outputs, figures, reports

so that `simulate run`, `simulate grad`, `simulate check` work on any solver, in any folder.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml


def load_meta(d: Path) -> dict:
    f = Path(d) / "sim.yaml"
    meta = yaml.safe_load(f.read_text()) if f.exists() else {}
    meta.setdefault("name", Path(d).resolve().name)
    return meta


def load_module(d: Path):
    d = Path(d).resolve()
    f = d / "sim.py"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: not a simulate solver folder")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location(f"simulate_sim_{abs(hash(str(d)))}", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def as_array(v) -> np.ndarray:
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(v, dtype=float)


def config(mod, name: str | None) -> dict:
    cfgs = getattr(mod, "CONFIGS", {}) or {}
    if name is None:
        return dict(cfgs.get("default", {}))
    if name not in cfgs:
        raise KeyError(f"config '{name}' not in CONFIGS ({', '.join(cfgs)})")
    return dict(cfgs[name])


def taylor_test(mod, outputs=None, wrt=None, cfg=None, seed: int = 0,
                hs=(1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5)) -> dict:
    """Directional check of the solver's gradients against central finite differences.

    For a random direction d (scaled per parameter), compare g.d with [f(p+hd) - f(p-hd)] / 2h over a range
    of h: the error must fall like h^2 until round-off, and its minimum must be small. If simulate() returns
    converged=False for a perturbed design, that step is reported but not counted."""
    p0 = {k: as_array(v) for k, v in mod.default_params().items()}
    wrt = list(wrt or [k for k in p0])
    rng = np.random.default_rng(seed)
    d = {k: rng.standard_normal(p0[k].shape) * max(1e-3, float(np.abs(p0[k]).mean() or 1.0)) for k in wrt}
    base = mod.simulate({k: v.copy() for k, v in p0.items()}, cfg)
    outputs = list(outputs or [k for k, v in base.items() if np.ndim(v) == 0 and isinstance(v, (int, float, np.floating))])
    g = mod.gradients({k: v.copy() for k, v in p0.items()}, outputs, wrt, cfg)
    res = {}
    for o in outputs:
        res[o] = {"directional_adjoint": float(sum(np.sum(as_array(g[o][k]) * d[k]) for k in wrt)), "fd": []}
    for h in hs:
        vals = []
        for s in (1, -1):
            pp = {k: v.copy() for k, v in p0.items()}
            for k in wrt:
                pp[k] = pp[k] + s * h * d[k]
            vals.append(mod.simulate(pp, cfg))
        converged = all(v.get("converged", True) is not False for v in vals)   # never trust an unconverged FD
        for o in outputs:
            fd = (float(vals[0][o]) - float(vals[1][o])) / (2 * h)
            ad = res[o]["directional_adjoint"]
            res[o]["fd"].append({"h": h, "fd": fd, "rel_err": abs(fd - ad) / max(abs(ad), abs(fd), 1e-12),
                                 "converged": converged})
    for o in outputs:
        errs = [r["rel_err"] for r in res[o]["fd"] if r["converged"]]
        res[o]["min_rel_err"] = min(errs) if errs else float("inf")
    return {"outputs": outputs, "wrt": wrt, "results": res}
