"""Toy solver used by simulate's own tests: R(u, p) = u^3 + u - p = 0, J = u^2."""
import numpy as np

CONFIGS = {"check": {"tol": 1e-14}, "default": {"tol": 1e-14}}


def default_params():
    return {"p": np.array([2.5])}


def residual(u, p):
    return u * u * u + u - p


def _solve(p, tol):
    u = np.array(p, float)
    for _ in range(100):
        r = residual(u, p)
        if np.abs(r).max() < tol:
            break
        u = u - r / (3 * u**2 + 1)
    return u


def simulate(params, config=None):
    u = _solve(np.asarray(params["p"], float), (config or {}).get("tol", 1e-14))
    return {"J": float(np.sum(u**2))}


def gradients(params, outputs=("J",), wrt=("p",), config=None):
    u = _solve(np.asarray(params["p"], float), (config or {}).get("tol", 1e-14))
    lam = 2 * u / (3 * u**2 + 1)          # (dR/du)^T lam = dJ/du
    return {"J": {"p": lam * 1.0}}         # dJ/dp = 0 - lam * dR/dp, dR/dp = -1
