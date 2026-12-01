"""NURBS curves and surfaces (Cox-de Boor B-spline basis, rational weights), differentiable in torch.

S(u, v) = sum_ij w_ij N_i(u) M_j(v) P_ij / sum_ij w_ij N_i(u) M_j(v)

Proven in Lean (proofs/RANS3D.lean): the rational basis R_ij = w_ij N_i M_j / sum w N M is a partition of
unity and non-negative (convex-hull property: the surface lies in the hull of its control points), the
surface is affine-invariant, and dS/dP_ij = R_ij (exact shape derivative); dS/dw_ij = N_i M_j (P_ij - S) / W.
Python computes the same quantities and autograd differentiates them exactly.
"""
from __future__ import annotations

import numpy as np
import torch


def clamped_knots(n_ctrl: int, p: int, interior=None) -> np.ndarray:
    m = n_ctrl - p - 1
    if interior is None:
        interior = np.linspace(0.0, 1.0, m + 2)[1:-1]
    assert len(interior) == m
    return np.concatenate([np.zeros(p + 1), np.asarray(interior, float), np.ones(p + 1)])


def bspline_basis(knots, p: int, u) -> np.ndarray:
    """Cox-de Boor recursion with the convention 0/0 = 0. Returns N (len(u), n_ctrl).
    u = last knot is assigned to the last non-empty span (so the curve interpolates its end point)."""
    t = np.asarray(knots, float)
    u = np.atleast_1d(np.asarray(u, float))
    nspan = len(t) - 1
    N = np.zeros((len(u), nspan))
    for i in range(nspan):
        N[:, i] = (t[i] <= u) & (u < t[i + 1])
    last = int(np.max(np.nonzero(t[:-1] < t[1:])))
    end = u >= t[-1]
    N[end, :] = 0.0
    N[end, last] = 1.0
    for d in range(1, p + 1):
        Nn = np.zeros((len(u), nspan - d))
        for i in range(nspan - d):
            a, b = t[i + d] - t[i], t[i + d + 1] - t[i + 1]
            term = np.zeros(len(u))
            if a > 0:
                term += (u - t[i]) / a * N[:, i]
            if b > 0:
                term += (t[i + d + 1] - u) / b * N[:, i + 1]
            Nn[:, i] = term
        N = Nn
    return N


def greville(knots, p: int) -> np.ndarray:
    t = np.asarray(knots, float)
    n = len(t) - p - 1
    return np.array([t[i + 1:i + p + 1].mean() for i in range(n)])


def nurbs_surface(Nu: torch.Tensor, Mv: torch.Tensor, P: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Points S[a, b] = sum_ij w_ij Nu[a,i] Mv[b,j] P_ij / sum_ij w_ij Nu[a,i] Mv[b,j].
    Nu (na, nu), Mv (nb, nv), P (nu, nv, 3), w (nu, nv) -> (na, nb, 3)."""
    num = torch.einsum("ai,bj,ijc->abc", Nu, Mv, w[..., None] * P)
    den = torch.einsum("ai,bj,ij->ab", Nu, Mv, w)
    return num / den[..., None]


def nurbs_curve(N: torch.Tensor, P: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (N @ (w[:, None] * P)) / (N @ w)[:, None]
