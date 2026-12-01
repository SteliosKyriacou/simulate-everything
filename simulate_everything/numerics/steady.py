"""Steady residual problems: pseudo-transient Newton solve + exact discrete adjoint.

State = (Q, z): a field Q on a structured grid (*grid, nv) plus k global unknowns z (e.g. the
circulation of a far-field vortex, an eigenvalue, a mass-flow rate). Equations:
    R(Q, z, p) = 0   (field, sparse stencil Jacobian)        G(Q, z, p) = 0   (k global equations)
The full Jacobian [[R_Q, R_z], [G_Q, G_z]] is assembled exactly (colouring + AD) and factorised by
sparse LU.

Discrete adjoint theorem (Lean: Simulate.Core.Adjoint.adjoint_gradient), with u = (Q, z):
if R(u(p), p) = 0, and lambda solves (dR/du)^T lambda = df/du, then
    df/dp = (partial f/partial p) - lambda^T (partial R/partial p).
One transposed solve per output, independent of the number of parameters. `tangent_gradients` computes
the same derivative in forward mode (Lean: adjoint_eq_tangent) for cross-checks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from torch.func import jvp, vjp

from .sparse_jacobian import StencilJacobian


@dataclass
class SteadyProblem:
    """residual(Q, p, z) -> tensor like Q;  outputs(Q, p, z) -> {name: scalar tensor}
    global_residual(Q, p, z) -> tensor (k,)   [optional, with n_global = k]
    pseudo_time(Q, p) -> tensor (*grid): cell volume / local time step at CFL 1 (for PTC)
    mass: per-variable weights of the pseudo-time term (e.g. 1/beta for artificial compressibility)."""
    residual: Callable
    outputs: Callable
    jacobian: StencilJacobian
    pseudo_time: Callable | None = None
    mass: tuple | None = None
    global_residual: Callable | None = None
    n_global: int = 0


@dataclass
class SolveInfo:
    converged: bool
    iterations: int
    residual_history: list = field(default_factory=list)
    seconds: float = 0.0


def _vec(t: torch.Tensor) -> np.ndarray:
    return t.detach().reshape(-1).cpu().numpy()


def _zeros_z(prob, Q):
    return torch.zeros(prob.n_global, dtype=Q.dtype, device=Q.device)


def full_residual(prob: SteadyProblem, Q, z, p) -> np.ndarray:
    r = _vec(prob.residual(Q, p, z))
    if prob.n_global:
        r = np.concatenate([r, _vec(prob.global_residual(Q, p, z))])
    return r


def full_jacobian(prob: SteadyProblem, Q, z, p) -> sp.csc_matrix:
    """Exact Jacobian of (R, G) w.r.t. (Q, z)."""
    JQQ = prob.jacobian(lambda q: prob.residual(q, p, z), Q)
    k = prob.n_global
    if not k:
        return JQQ.tocsc()
    eye = torch.eye(k, dtype=Q.dtype, device=Q.device)
    JQz = np.stack([_vec(jvp(lambda zz: prob.residual(Q, p, zz), (z,), (eye[i],))[1]) for i in range(k)], 1)
    _, pull = vjp(lambda q, zz: prob.global_residual(q, p, zz), Q, z)
    GQ, Gz = [], []
    for i in range(k):
        gq, gz = pull(eye[i])
        GQ.append(_vec(gq))
        Gz.append(_vec(gz))
    return sp.bmat([[JQQ, sp.csr_matrix(JQz)], [sp.csr_matrix(np.stack(GQ)), sp.csr_matrix(np.stack(Gz))]]).tocsc()


def solve_steady(prob: SteadyProblem, p: dict, Q0: torch.Tensor, z0: torch.Tensor | None = None, tol: float = 1e-11,
                 max_iter: int = 200, cfl0: float = 10.0, cfl_max: float = 1e12, cfl_exp: float = 1.5,
                 verbose: bool = False):
    """Pseudo-transient continuation (switched evolution relaxation) with exact Newton steps:
        (diag(V / (CFL dt)) M + dF/du) du = -F,   CFL_k = CFL_0 (|F_0| / |F_k|)^cfl_exp
    The pseudo-time term acts on the field only; it vanishes as the residual falls (pure Newton).
    Returns (Q, z, info)."""
    t0 = time.time()
    Q = Q0.detach().clone()
    z = (z0.detach().clone() if z0 is not None else _zeros_z(prob, Q))
    nQ, k = Q.numel(), prob.n_global
    mass = torch.tensor(prob.mass if prob.mass else [1.0] * Q.shape[-1], dtype=Q.dtype, device=Q.device)
    hist, r0, rejected = [], None, 0
    with torch.no_grad():
        F = full_residual(prob, Q, z, p)
    rn = float(np.linalg.norm(F))
    hist.append(rn)
    for it in range(max_iter):
        if verbose:
            print(f"  newton {it:3d}  |R| = {rn:.3e}  CFL0 = {cfl0:.2g}")
        if rn < tol or not np.isfinite(rn):
            break
        r0 = r0 or rn
        cfl = min(cfl_max, cfl0 * (r0 / rn) ** cfl_exp)
        J = full_jacobian(prob, Q, z, p)
        if prob.pseudo_time is not None:
            d = _vec((prob.pseudo_time(Q, p)[..., None] * mass / cfl).expand_as(Q))
            J = J + sp.diags(np.concatenate([d, np.zeros(k)]))
        du = spla.spsolve(J.tocsc(), -F)
        Qn = Q + torch.as_tensor(du[:nQ], dtype=Q.dtype, device=Q.device).reshape(Q.shape)
        zn = z + torch.as_tensor(du[nQ:], dtype=Q.dtype, device=Q.device) if k else z
        with torch.no_grad():
            Fn = full_residual(prob, Qn, zn, p)
        rnn = float(np.linalg.norm(Fn))
        if (not np.isfinite(rnn) or rnn > 3 * rn) and cfl < cfl_max and rejected < 30:
            cfl0 *= 0.25          # reject the step, retreat to a smaller pseudo-time step
            rejected += 1
            continue
        Q, z, F, rn = Qn, zn, Fn, rnn
        hist.append(rn)
    return Q, z, SolveInfo(bool(rn < tol), len(hist) - 1, hist, time.time() - t0)


def _float_params(p: dict, wrt=None) -> list[str]:
    return [k for k, v in p.items() if isinstance(v, torch.Tensor) and v.is_floating_point() and (wrt is None or k in wrt)]


def adjoint_gradients(prob: SteadyProblem, Q: torch.Tensor, z: torch.Tensor, p: dict, outputs: list[str] | None = None,
                      wrt: list[str] | None = None) -> tuple[dict, dict, dict]:
    """Returns (values, grads, info) with grads[output][param] = d output / d param (shape of param)."""
    Q, z = Q.detach(), z.detach()
    wrt = _float_params(p, wrt)
    nQ = Q.numel()
    t0 = time.time()
    lu = spla.splu(full_jacobian(prob, Q, z, p).T.tocsc())
    t_lu = time.time() - t0
    pv = {k: p[k].detach() for k in wrt}

    def outs_fn(q, zz, *ps):
        return prob.outputs(q, {**p, **dict(zip(wrt, ps))}, zz)

    def res_fn(*ps):
        pp = {**p, **dict(zip(wrt, ps))}
        r = prob.residual(Q, pp, z).reshape(-1)
        if prob.n_global:
            r = torch.cat([r, prob.global_residual(Q, pp, z).reshape(-1)])
        return r

    vals0 = outs_fn(Q, z, *pv.values())
    names = outputs or list(vals0)
    _, pull_R = vjp(res_fn, *pv.values())
    values, grads, adj_res = {}, {}, {}
    for name in names:
        values[name] = float(vals0[name].detach())
        _, pull_f = vjp(lambda q, zz, *ps: outs_fn(q, zz, *ps)[name], Q, z, *pv.values())
        df = pull_f(torch.ones((), dtype=Q.dtype))
        dfdu = np.concatenate([_vec(df[0]), _vec(df[1])])
        lam = lu.solve(dfdu)
        lamRp = pull_R(torch.as_tensor(lam, dtype=Q.dtype))
        grads[name] = {k: (a - b).detach() for k, a, b in zip(wrt, df[2:], lamRp)}
        adj_res[name] = float(np.linalg.norm(full_jacobian_T_apply(prob, Q, z, p, lam) - dfdu) / max(1e-300, np.linalg.norm(dfdu)))
    return values, grads, {"lu_seconds": t_lu, "seconds": time.time() - t0, "adjoint_relative_residual": adj_res}


def full_jacobian_T_apply(prob, Q, z, p, lam: np.ndarray) -> np.ndarray:
    """(dF/du)^T lam by one reverse sweep (independent of the assembled matrix)."""
    nQ = Q.numel()

    def F(q, zz):
        r = prob.residual(q, p, zz).reshape(-1)
        if prob.n_global:
            r = torch.cat([r, prob.global_residual(q, p, zz).reshape(-1)])
        return r
    _, pull = vjp(F, Q, z)
    gq, gz = pull(torch.as_tensor(lam, dtype=Q.dtype))
    return np.concatenate([_vec(gq), _vec(gz)])


def tangent_gradients(prob: SteadyProblem, Q: torch.Tensor, z: torch.Tensor, p: dict, outputs: list[str],
                      wrt: list[str]) -> dict:
    """Forward (direct-differentiation) mode: one linear solve per parameter component."""
    Q, z = Q.detach(), z.detach()
    nQ = Q.numel()
    lu = spla.splu(full_jacobian(prob, Q, z, p))
    grads = {o: {} for o in outputs}
    for k in wrt:
        base = p[k].detach()
        flat = base.reshape(-1)
        res = {o: torch.zeros_like(flat) for o in outputs}
        for i in range(flat.numel()):
            e = torch.zeros_like(flat)
            e[i] = 1.0
            e = e.reshape(base.shape)

            def Fp(x):
                pp = {**p, k: x}
                r = prob.residual(Q, pp, z).reshape(-1)
                if prob.n_global:
                    r = torch.cat([r, prob.global_residual(Q, pp, z).reshape(-1)])
                return r
            Rp = jvp(Fp, (base,), (e,))[1]
            du = torch.as_tensor(lu.solve(-_vec(Rp)), dtype=Q.dtype)
            dQ, dz = du[:nQ].reshape(Q.shape), du[nQ:]
            dout = jvp(lambda q, zz, x: prob.outputs(q, {**p, k: x}, zz), (Q, z, base), (dQ, dz, e))[1]
            for o in outputs:
                res[o][i] = dout[o]
        for o in outputs:
            grads[o][k] = res[o].reshape(base.shape)
    return grads
