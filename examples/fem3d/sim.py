"""simulate contract for fem3d: S-parameters of a structure (cases.py) at one frequency, and their exact
discrete-adjoint gradients w.r.t. the geometry knots and the dielectric permittivities.

    p = default_params(config)                     # {"knots": (n,), "eps": (m,)}
    out = simulate(p, config)                      # {"S11_dB", "S21_dB", "S11_re", ...}
    g = gradients(p, ["S21_dB"], ["knots", "eps"], config)

Configs: "check" (WR-90 iris + dielectric slab, ~6k unknowns, seconds; used by `simulate check`). The validation
structures (iris filter, patch antenna, low-pass filter) are run by run_validation.py / validate.py.
"""
from __future__ import annotations

import numpy as np
import torch

from cases import get_case

CONFIGS = {
    "check": {"case": "check", "order": 2, "freq": 10e9},
}


def _cfg(config):
    return config if config is not None else CONFIGS["check"]


def default_params(config=None):
    return get_case(_cfg(config)).default_params()


def _outputs(S):
    out = {}
    P = S.shape[0]
    for i in range(P):
        for j in range(P):
            s = S[i, j]
            out[f"S{i+1}{j+1}_dB"] = 20 * torch.log10(s.abs())
            out[f"S{i+1}{j+1}_re"] = s.real
            out[f"S{i+1}{j+1}_im"] = s.imag
    return out


def simulate(params=None, config=None):
    cfg = _cfg(config)
    case = get_case(cfg)
    S, _, _ = case.sparams(cfg.get("freq", case.freq), params)
    return {k: float(v) for k, v in _outputs(S.detach()).items()}


def gradients(params=None, outputs=("S11_dB", "S21_dB"), wrt=("knots", "eps"), config=None):
    """Exact discrete-adjoint gradients: one backward pass per output through the complex-symmetric solve (the
    adjoint solve reuses the forward PARDISO factorisation) and the mesh morphing."""
    cfg = _cfg(config)
    case = get_case(cfg)
    S, kn, ep = case.sparams(cfg.get("freq", case.freq), params, grad=True)
    outs = _outputs(S)
    res = {}
    for k, o in enumerate(outputs):
        gk, ge = torch.autograd.grad(outs[o], [kn, ep], retain_graph=k < len(outputs) - 1, allow_unused=True)
        res[o] = {}
        if "knots" in wrt:
            res[o]["knots"] = np.zeros(len(kn)) if gk is None else gk.numpy()
        if "eps" in wrt:
            res[o]["eps"] = np.zeros(len(ep)) if ge is None else ge.numpy()
    return res
