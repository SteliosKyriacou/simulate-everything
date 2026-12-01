"""simulate solver contract for the FDTD capacitor topology-optimisation solver (see capacitor.py, fdtd.py).

params: {"rho": design densities in [0,1], shape (nxd, nyd, nzd)}. A design of another shape is resampled
(trilinear, differentiable) to the configuration's design grid, so every config accepts every design.
outputs (at f0): C_fF = Im(-Y21)/w [fF] (series capacitance seen between port 1 and port 2), G_uS =
Re(-Y21) [uS], Q = w C / G, C11_fF / C22_fF = shunt capacitances to ground (pi model).
"""
from __future__ import annotations

import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capacitor import CapConfig, Capacitor  # noqa: E402
from fdtd import DT  # noqa: E402

CONFIGS = {
    # seconds: used by `simulate check` (Taylor test); smooth (beta = 1) design, small box
    "check": {"nxd": 8, "nyd": 8, "nzd": 4, "mx": 2, "my": 2, "zb": 3, "mt": 2, "nsteps": 3000, "rmin": 1.5,
              "beta": 1.0, "sigma_floor": 1e-4},
    # the optimisation case: 2 x 2 x 0.5 mm design box, 50 um cells, 5 GHz, final projection sharpness
    "default": {"nsteps": 4000, "rmin": 3.0, "beta": 32.0, "sigma_floor": 1e-4},
}
OUTPUTS = ("C_fF", "G_uS", "Q", "C11_fF", "C22_fF")
_cache: dict = {}


def _cap(config) -> Capacitor:
    cfg = dict(config or CONFIGS["default"])
    cfg.pop("grad", None)
    names = {f.name for f in fields(CapConfig)}
    key = repr(sorted(cfg.items()))
    if key not in _cache:
        _cache[key] = Capacitor(CapConfig(**{k: v for k, v in cfg.items() if k in names}))
    return _cache[key]


def default_params() -> dict:
    """A fixed smooth grey design (reproducible); the optimised design is in results/opt_slow/x_final.npy."""
    rng = np.random.default_rng(7)
    return {"rho": 0.3 + 0.4 * rng.uniform(size=(40, 40, 10))}


def _design(cap: Capacitor, rho):
    x = rho if torch.is_tensor(rho) else torch.as_tensor(np.asarray(rho, dtype=float), dtype=DT, device=cap.device)
    c = cap.cfg
    shape = (c.nxd, c.nyd, c.nzd)
    if tuple(x.shape) != shape:
        x = F.interpolate(x[None, None], size=shape, mode="trilinear", align_corners=True)[0, 0]
    return x


def simulate(params, config=None) -> dict:
    cap = _cap(config)
    with torch.no_grad():
        o, run, _ = cap.evaluate(_design(cap, params["rho"]))
    out = {k: float(o[k]) for k in OUTPUTS}
    out["reciprocity_error"] = float(o["recip"])
    out["volume"] = float(cap.volume(_design(cap, params["rho"])))
    out["V_tail"] = float(run["V"][..., -50:].abs().max() / run["V"].abs().max())   # run-decay indicator
    return out


def gradients(params, outputs=("C_fF",), wrt=None, config=None) -> dict:
    """Exact discrete adjoint (default) or reciprocity adjoint (config['grad'] = 'recip', C_fF only)."""
    cap = _cap(config)
    method = (config or {}).get("grad", "exact")
    res = {}
    for o in outputs:
        rho = torch.as_tensor(np.asarray(params["rho"], dtype=float), dtype=DT, device=cap.device)
        rho = rho.clone().requires_grad_(True)
        if method == "recip":
            assert o == "C_fF", "the reciprocity adjoint is implemented for C_fF"
            xd = _design(cap, rho)
            _, gx = cap.grad_reciprocity(xd.detach())
            (g,) = torch.autograd.grad(xd, rho, gx)
        else:
            out, _, _ = cap.evaluate(_design(cap, rho), grad=True)
            (g,) = torch.autograd.grad(out[o], rho)
        res[o] = {"rho": g.detach().cpu().numpy()}
    return res
