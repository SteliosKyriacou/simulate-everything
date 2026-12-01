"""Bézier curves (Bernstein basis), differentiable in torch.

Proven in Lean (Simulate.Core.Bezier): the Bernstein basis is a partition of unity, the curve
interpolates its end control points, and the curve is linear in the control points, so
d curve(t) / d P_k = b_{k,n}(t) exactly. Keeping the end points fixed therefore keeps the
leading and trailing edges fixed for every design.
"""
from __future__ import annotations

from math import comb

import numpy as np
import torch


def bernstein_matrix(t, n: int):
    """B[m, k] = C(n,k) t_m^k (1-t_m)^(n-k), shape (len(t), n+1). Works for numpy or torch t."""
    if isinstance(t, torch.Tensor):
        k = torch.arange(n + 1, dtype=t.dtype, device=t.device)
        c = torch.tensor([comb(n, i) for i in range(n + 1)], dtype=t.dtype, device=t.device)
        return c * t[:, None] ** k * (1 - t[:, None]) ** (n - k)
    t = np.asarray(t, dtype=float)
    k = np.arange(n + 1)
    c = np.array([comb(n, i) for i in range(n + 1)], dtype=float)
    return c * t[:, None] ** k * (1 - t[:, None]) ** (n - k)


def bezier(P, t):
    """Points on the Bézier curve with control points P (n+1, 2) at parameters t."""
    return bernstein_matrix(t, P.shape[0] - 1) @ P


def fit_y(xc, t, y_target):
    """Least-squares control-point ordinates for fixed abscissae xc so that the curve's y(t)
    matches y_target at the parameters t. Returns y control values (len(xc),)."""
    B = bernstein_matrix(np.asarray(t), len(xc) - 1)
    yc, *_ = np.linalg.lstsq(B, np.asarray(y_target), rcond=None)
    return yc
