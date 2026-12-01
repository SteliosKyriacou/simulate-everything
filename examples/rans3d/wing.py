"""ONERA M6 RANS-SST wing: NURBS design -> mesh -> converged flow -> CL, CD, CM, and exact discrete-adjoint
gradients of the coefficients with respect to every NURBS control-point coordinate and weight.

    p = {cp (24, nv, 3), weights (24, nv)}
    X(p) = WingMesh.nodes(p)            differentiable mesh (NURBS surface, tip cap, slit, j-lines)
    d(X) = wall_distance(...)           wall distance (SST): to the baseline's nearest wall triangle, C^1 in p
    G(p) = RANS.geometry(X, d)          metrics: face vectors, volumes, centres, ghost centres
    R(Q, G(p)) = 0                      Newton-Krylov (solver.newton_solve), grid sequencing
    f(Q, G(p))                          CL, CD, CM (pressure + friction, from the wall face fluxes)
    df/dp = f_p - lam^T R_p,  (dR/dQ)^T lam = df/dQ          (Lean: rans_adjoint, adjoint_inexact_error)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.func import vjp

from mesh import MAC, S_REF, X_REF, MeshConfig, WingMesh, baseline_params, nearest_triangle, wall_distance
from rans import DT, RANS, SST, WALL, Flow, Numerics, metrics, prim
from solver import NewtonOptions, adjoint_solve, newton_solve, tangent_solve


@dataclass
class WingConfig:
    mesh: MeshConfig = field(default_factory=MeshConfig)
    flow: Flow = field(default_factory=Flow)
    levels: int = 2                  # grid sequencing levels (1 = no sequencing)
    tol: float = 1e-10               # Newton tolerance on the finest level
    coarse_tol: float = 1e-4
    max_iter: int = 400
    adjoint_tol: float = 1e-10
    verbose: bool = True
    device: str = "cuda"


class WingSim:
    def __init__(self, cfg: WingConfig):
        self.cfg = cfg
        self.mesh = WingMesh(cfg.mesh, cfg.device)
        self.rans = RANS(self.mesh.topo, cfg.flow, device=cfg.device)
        self._last = None             # (params, Q) of the last converged design
        self._bank = []               # converged (params, Q) kept for warm starts (first + 7 most recent)

    # ------------------------------------------------------------------ geometry
    def tensors(self, params):
        return {k: torch.as_tensor(np.asarray(v, dtype=float), dtype=DT, device=self.cfg.device) for k, v in params.items()}

    def geometry(self, p, mesh=None, rans=None):
        mesh = mesh or self.mesh
        rans = rans or self.rans
        X = mesh.nodes(p["cp"], p["weights"])
        G0 = metrics(X, mesh.topo)
        d = wall_distance(G0["xc"], mesh.wall_triangles(X), assign=self.wall_assignment(mesh))
        return rans.geometry(X, d)

    def wall_assignment(self, mesh=None, params=None):
        """Nearest wall triangle of every cell centre, found once for a reference design (default: the
        baseline) and then kept fixed: the SST wall distance is the exact distance to that triangle. It equals the
        true wall distance at the reference design and is C^1 in the design, whereas min over triangles has kinks
        wherever the nearest triangle switches (hundreds of cells within a 1e-4 relative design change), which
        spoil finite-difference checks. Call with params=... to re-anchor it (e.g. between optimisation steps)."""
        mesh = mesh or self.mesh
        if params is not None or getattr(mesh, "_wall_assign", None) is None:
            q = self.tensors(params if params is not None else baseline_params(mesh.cfg))
            with torch.no_grad():
                X = mesh.nodes(q["cp"], q["weights"])
                mesh._wall_assign = nearest_triangle(metrics(X, mesh.topo)["xc"], mesh.wall_triangles(X))
        return mesh._wall_assign

    # ------------------------------------------------------------------ outputs
    def outputs(self, Q, G, rans=None, detail=False):
        rans = rans or self.rans
        flow = rans.flow
        _, parts = rans.residual(Q, G, return_parts=True)
        Fj0 = parts["faces"][1][:, 0]                                # j = 0 faces (ni, nk, 7)
        wall = (rans.topo.j_lo == WALL)
        mom = Fj0[..., 1:4] * wall[..., None]                        # momentum flux into the fluid
        dF = -mom                                                    # force on the body per face
        S = G["S"][1][:, 0]
        pw = parts["W"][:, 0, :, 4]
        dFp = -(pw[..., None] * S) * wall[..., None]
        a = math.radians(flow.alpha_deg)
        q = 0.5
        ed = torch.tensor([math.cos(a), 0.0, math.sin(a)], dtype=DT, device=Q.device)
        el = torch.tensor([-math.sin(a), 0.0, math.cos(a)], dtype=DT, device=Q.device)
        F, Fp = dF.sum((0, 1)), dFp.sum((0, 1))
        r = G["xf"][1][:, 0] - torch.tensor([X_REF, 0.0, 0.0], dtype=DT, device=Q.device)
        My = (r[..., 2] * dF[..., 0] - r[..., 0] * dF[..., 2]).sum()
        out = {"CL": (F * el).sum() / (q * S_REF), "CD": (F * ed).sum() / (q * S_REF),
               "CM": My / (q * S_REF * MAC), "CD_p": (Fp * ed).sum() / (q * S_REF),
               "CL_p": (Fp * el).sum() / (q * S_REF)}
        out["CD_f"] = out["CD"] - out["CD_p"]
        if detail:
            out["_cp"] = (pw - flow.p_inf) / q
            out["_cf"] = (dF - dFp).norm(dim=-1) / (S.norm(dim=-1) * q)
            out["_xw"] = G["xf"][1][:, 0]
        return out

    # ------------------------------------------------------------------ solve
    def solve(self, params, Q0=None, verbose=None):
        cfg = self.cfg
        verbose = cfg.verbose if verbose is None else verbose
        p = self.tensors(params)
        t0 = time.time()
        with torch.no_grad():
            G = self.geometry(p)
        hist = []
        warm = False
        if Q0 is None:
            # warm start from the NEAREST converged design (Newton converges to the same root). Nearest, not last:
            # in a finite-difference sweep the last design is p - h_prev d, the base design is only h away.
            cands = [c for c in self._bank + ([self._last] if self._last is not None else [])
                     if c[0].keys() == p.keys() and all(c[0][k].shape == p[k].shape for k in p)]
            if cands:
                dist = [sum(float(((c[0][k] - p[k]) ** 2).sum()) for k in p) for c in cands]
                Q0, warm = cands[int(np.argmin(dist))][1], True
        if Q0 is None:
            Q0 = self._sequenced_start(p, verbose, hist)
        opt = NewtonOptions(tol=cfg.tol, max_iter=cfg.max_iter, verbose=verbose,
                            cfl0=(1e3 if warm else 5.0))
        Q, info = newton_solve(self.rans, G, Q0, opt)
        hist.append(info)
        if warm and not info.converged:
            # a warm start at CFL 1e3 can fail for a large design change: restart from the free stream
            # (with grid sequencing) instead of returning an unconverged state
            if verbose:
                print("[solve] warm start did not converge: cold restart", flush=True)
            Q0 = self._sequenced_start(p, verbose, hist)
            Q, info = newton_solve(self.rans, G, Q0, NewtonOptions(tol=cfg.tol, max_iter=cfg.max_iter,
                                                                   verbose=verbose, cfl0=5.0))
            hist.append(info)
        if info.converged:                   # never warm-start a later design from an unconverged state
            self._last = (p, Q.detach())
            self._bank = (self._bank[:1] + self._bank[1:][-6:] + [self._last])
        info.total_seconds = time.time() - t0
        return Q, G, info

    def _sequenced_start(self, p, verbose, hist):
        cfg = self.cfg
        if cfg.levels <= 1:
            with torch.no_grad():
                return self.rans.initial_state(self.geometry(p))
        mc = cfg.mesh
        chain = [mc]
        for _ in range(cfg.levels - 1):
            chain.append(chain[-1].coarse())
        Q = None
        for lev in range(len(chain) - 1, 0, -1):
            mcl = chain[lev]
            m = WingMesh(mcl, cfg.device)
            r = RANS(m.topo, cfg.flow, device=cfg.device)
            with torch.no_grad():
                G = self.geometry(p, m, r)
            if Q is None:
                Q = r.initial_state(G)
            if verbose:
                print(f"[grid sequencing] level {lev}: {mcl.ni}x{mcl.nj}x{mcl.nk}", flush=True)
            Q, info = newton_solve(r, G, Q, NewtonOptions(tol=cfg.coarse_tol, max_iter=cfg.max_iter, verbose=verbose))
            hist.append(info)
            Q = self._prolong(Q, chain[lev], chain[lev - 1])
        return Q

    @staticmethod
    def _prolong(Q, c: MeshConfig, f: MeshConfig):
        """Injection: every fine cell takes its parent coarse cell (k regions coarsened separately)."""
        Q = Q.repeat_interleave(2, 0).repeat_interleave(2, 1)
        def kmap(nc, nf):
            return torch.div(torch.arange(nf, device=Q.device) * nc, nf, rounding_mode="floor")
        idx = torch.cat([kmap(c.nkw, f.nkw), c.nkw + kmap(c.ncap, f.ncap), c.nkw + c.ncap + kmap(c.nslit, f.nslit)])
        return Q[:, :, idx]

    # ------------------------------------------------------------------ gradients
    def gradients(self, params, outputs=("CL", "CD", "CM"), wrt=("cp", "weights"), Q=None, verbose=None):
        verbose = self.cfg.verbose if verbose is None else verbose
        p = self.tensors(params)
        if Q is None:
            Q, _, _ = self.solve(params, verbose=verbose)
        Q = Q.detach()
        with torch.no_grad():
            G = self.geometry(p)
        Gd = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in G.items()}
        wrt = list(wrt)
        res, infos = {}, {}
        P = None
        for o in outputs:
            _, pull = vjp(lambda q: self.outputs(q, Gd)[o], Q)
            rhs = pull(torch.ones((), dtype=DT, device=Q.device))[0]
            lam, info, P = adjoint_solve(self.rans, Gd, Q, rhs, tol=self.cfg.adjoint_tol, P=P)
            infos[o] = info
            if verbose:
                print(f"[adjoint] {o}: gmres {info['iters']} its, |A^T lam - g|/|g| = {info['true_rel_residual']:.2e}",
                      flush=True)
            # total derivative: d/dp [ f(Q, G(p)) - lam . R(Q, G(p)) ] at fixed Q, lam
            pv = [p[k].clone().requires_grad_(True) for k in wrt]

            def L(*ps):
                pp = {**p, **dict(zip(wrt, ps))}
                Gp = self.geometry(pp)
                return self.outputs(Q, Gp)[o] - (lam * self.rans.residual(Q, Gp)).sum()
            ck, self.rans.checkpoint = self.rans.checkpoint, True
            gr = torch.autograd.grad(L(*pv), pv)
            self.rans.checkpoint = ck
            res[o] = {k: g.detach().cpu().numpy() for k, g in zip(wrt, gr)}
        return res, infos
