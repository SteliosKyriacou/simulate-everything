"""2-D steady incompressible Euler flow around a Bézier hydrofoil, with exact discrete adjoint gradients.

Model      steady incompressible Euler, solved as the steady state of Chorin's artificial-compressibility
           system   (1/beta) p_t + div u = 0,   u_t + div(u u + p I) = 0   (rho = 1, U_inf = 1, chord = 1)
Space      cell-centred finite volumes on a body-fitted O-grid; central fluxes + scalar JST 4th-difference
           dissipation (smooth spectral radius); slip wall (pressure only); Rusanov far field at R chords imposing free
           stream + the point vortex of the computed circulation (Gamma = CL/2 is a global unknown)
Solver     pseudo-transient continuation with exact Newton steps (sparse Jacobian by colouring, sparse LU)
Gradients  exact discrete adjoint (one transposed solve per output) for every control parameter:
           Bézier control-point ordinates of both surfaces and the angle of attack.
Geometry   two degree-n Bézier curves (upper, lower) from LE (0,0) to TE (1,0); the first interior control
           point sits at x = 0 so the nose is round (vertical tangent). Mesh = differentiable function of
           the control points, so shape gradients include the mesh sensitivity.

Inviscid flow has no drag (d'Alembert). CD reported here is the *numerical* (spurious) pressure drag of
the discretisation; it goes to zero under mesh refinement (see examples/euler2d/README.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from simulate_everything.numerics.bezier import bernstein_matrix, fit_y
from simulate_everything.numerics.sparse_jacobian import StencilJacobian, cross_offsets
from simulate_everything.numerics.steady import SteadyProblem, adjoint_gradients, solve_steady, tangent_gradients

DT = torch.float64


def naca4(x, m=0.04, p=0.4, t=0.12):
    """NACA 4-digit upper/lower y at abscissa x (thickness added vertically; closed TE)."""
    x = np.asarray(x, float)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    p = p or 0.4                                   # symmetric sections: camber is zero anyway
    yc = np.where(x < p, m / p**2 * (2 * p * x - x**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2))
    return yc + yt, yc - yt


@dataclass
class Config:
    ni: int = 160            # cells around the foil (multiple of 5 for the Jacobian colouring)
    nj: int = 48             # cells wall -> far field
    degree: int = 6          # Bézier degree per surface (degree-1 free ordinates per surface)
    x_ctrl: tuple = (0.0, 0.0, 0.12, 0.35, 0.6, 0.82, 1.0)
    r_far: float = 30.0      # far-field radius (chords), centred at mid-chord
    d_wall: float = 0.004    # first cell height (chords)
    blend: float = 0.08      # fraction of the radial distance over which lines turn from wall-normal to radial
    beta: float = 1.0        # artificial compressibility
    eps4: float = 0.02       # JST 4th-difference dissipation coefficient
    tol: float = 1e-13       # Newton residual tolerance (2-norm); tight so FD checks are meaningful
    max_iter: int = 80
    vortex_farfield: bool = True  # far field = free stream + point vortex (Gamma solved with the flow)
    te_cluster: float = 0.5  # 0 = uniform Bézier parameter; c in (0,1) refines the TE by (1-c), coarsens the LE by (1+c)
    baseline: str = "naca4412"

    def __post_init__(self):
        assert self.ni % 10 == 0, "ni must be a multiple of 10 (two surfaces, colouring modulus 5)"
        assert len(self.x_ctrl) == self.degree + 1


def baseline_params(cfg: Config, alpha_deg: float = 4.0) -> dict:
    """Least-squares fit of the Bézier ordinates to a NACA 4-digit section (default NACA 4412)."""
    m, p, t = int(cfg.baseline[4]) / 100, int(cfg.baseline[5]) / 10, int(cfg.baseline[6:8]) / 100
    tt = np.linspace(0, 1, 400)
    B = bernstein_matrix(tt, cfg.degree)
    xt = B @ np.array(cfg.x_ctrl)
    yu, yl = naca4(np.clip(xt, 0, 1), m, p, t)
    # endpoints fixed at 0: fit only the free ordinates
    Bf = B[:, 1:-1]
    cu, *_ = np.linalg.lstsq(Bf, yu, rcond=None)
    cl, *_ = np.linalg.lstsq(Bf, yl, rcond=None)
    return {"y_upper": torch.tensor(cu, dtype=DT), "y_lower": torch.tensor(cl, dtype=DT),
            "alpha_deg": torch.tensor(alpha_deg, dtype=DT)}


class Hydrofoil:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg = cfg or Config()
        ni, nj, ns = cfg.ni, cfg.nj, cfg.ni // 2
        # surface parameters: uniform t per surface; node 0 = TE, CCW: upper (t 1->0), then lower (t 0->1)
        s_ = np.linspace(0, 1, ns + 1)
        tdist = s_ + cfg.te_cluster / np.pi * np.sin(np.pi * s_)   # dt/ds = 1 + c cos(pi s)
        t_up = tdist[::-1].copy()                   # ns+1 nodes, TE..LE
        t_lo = tdist[1:-1]                          # interior lower nodes, LE..TE (exclusive)
        self.t_up, self.t_lo = t_up, t_lo
        self.B_up = torch.tensor(bernstein_matrix(t_up, cfg.degree), dtype=DT)
        self.B_lo = torch.tensor(bernstein_matrix(t_lo, cfg.degree), dtype=DT)
        xc = torch.tensor(cfg.x_ctrl, dtype=DT)
        x_s = torch.cat([self.B_up @ xc, self.B_lo @ xc])            # fixed for all designs
        # outer circle angles: phi = acos(2x-1) upper, 2pi - acos(2x-1) lower -> fixed, monotone
        phi = torch.cat([torch.arccos(torch.clamp(2 * (self.B_up @ xc) - 1, -1, 1)),
                         2 * math.pi - torch.arccos(torch.clamp(2 * (self.B_lo @ xc) - 1, -1, 1))])
        self.x_outer = torch.stack([0.5 + cfg.r_far * torch.cos(phi), cfg.r_far * torch.sin(phi)], -1)
        self.x_surf_fixed = x_s
        # radial distribution D_j in [0,1], geometric with first spacing d_wall / r_far
        d1 = cfg.d_wall / cfg.r_far
        lo, hi = 1.0 + 1e-9, 4.0
        for _ in range(200):
            r = 0.5 * (lo + hi)
            s = d1 * (r**nj - 1) / (r - 1)
            lo, hi = (r, hi) if s < 1 else (lo, r)
        D = d1 * (r ** np.arange(nj + 1) - 1) / (r - 1)
        D[-1] = 1.0
        self.stretch = r
        self.D = torch.tensor(D, dtype=DT)
        w = np.clip(D / cfg.blend, 0, 1)
        self.W = torch.tensor(w * w * (3 - 2 * w), dtype=DT)         # smoothstep blend
        self.jac = StencilJacobian((ni, nj), 3, cross_offsets(2), periodic=(True, False))
        k = 1 if cfg.vortex_farfield else 0
        self.problem = SteadyProblem(residual=self.residual, outputs=self.outputs, jacobian=self.jac,
                                     pseudo_time=self.pseudo_time, mass=(1.0 / cfg.beta, 1.0, 1.0),
                                     global_residual=self.global_residual if k else None, n_global=k)

    # ------------------------------------------------------------------ geometry
    def control_points(self, p):
        z = torch.zeros(1, dtype=DT)
        xc = torch.tensor(self.cfg.x_ctrl, dtype=DT)
        Pu = torch.stack([xc, torch.cat([z, p["y_upper"], z])], -1)
        Pl = torch.stack([xc, torch.cat([z, p["y_lower"], z])], -1)
        return Pu, Pl

    def surface(self, p):
        Pu, Pl = self.control_points(p)
        return torch.cat([self.B_up @ Pu, self.B_lo @ Pl])           # (ni, 2)

    def mesh(self, p):
        """Nodes (ni, nj+1, 2); periodic in i. Wall-normal near the wall, blending into radial lines."""
        xs = self.surface(p)
        tang = torch.roll(xs, -1, 0) - torch.roll(xs, 1, 0)
        n = torch.stack([tang[:, 1], -tang[:, 0]], -1)
        n = n / torch.linalg.vector_norm(n, dim=-1, keepdim=True)
        rad = self.x_outer - xs
        L = torch.linalg.vector_norm(rad, dim=-1, keepdim=True)
        dirn = (1 - self.W)[None, :, None] * (L * n)[:, None, :] + self.W[None, :, None] * rad[:, None, :]
        return xs[:, None, :] + self.D[None, :, None] * dirn

    def metrics(self, p):
        X = self.mesh(p)
        X1 = torch.roll(X, -1, 0)                                     # node i+1
        a, b, c, d = X[:, :-1], X1[:, :-1], X1[:, 1:], X[:, 1:]       # cell corners (i,j),(i+1,j),(i+1,j+1),(i,j+1)
        area = 0.5 * ((c[..., 0] - a[..., 0]) * (d[..., 1] - b[..., 1]) - (d[..., 0] - b[..., 0]) * (c[..., 1] - a[..., 1]))
        vol = -area                                                   # node order is clockwise in physical space
        e = X[:, 1:] - X[:, :-1]                                      # xi-face edges (i,j)->(i,j+1): (ni, nj, 2)
        S_xi = torch.stack([-e[..., 1], e[..., 0]], -1)               # points from cell i-1 into cell i
        f = X1 - X                                                    # eta-face edges (i,j)->(i+1,j): (ni, nj+1, 2)
        S_eta = torch.stack([f[..., 1], -f[..., 0]], -1)              # points from cell j-1 into cell j (outward)
        centre = 0.25 * (a + b + c + d)
        return vol, S_xi, S_eta, centre

    # ------------------------------------------------------------------ fluxes
    @staticmethod
    def _flux(Q, S):
        p, u, v = Q[..., 0], Q[..., 1], Q[..., 2]
        Un = u * S[..., 0] + v * S[..., 1]
        return torch.stack([Un, u * Un + p * S[..., 0], v * Un + p * S[..., 1]], -1)

    def _lam(self, Q, S):
        Un = Q[..., 1] * S[..., 0] + Q[..., 2] * S[..., 1]
        s2 = S[..., 0] ** 2 + S[..., 1] ** 2
        return torch.sqrt(Un**2 + 1e-4 * s2) + torch.sqrt(Un**2 + self.cfg.beta * s2)   # smooth |Un| + c

    def _scaled(self, Q):
        return torch.cat([Q[..., :1] / self.cfg.beta, Q[..., 1:]], -1)

    def _freestream(self, p, like):
        a = p["alpha_deg"] * (math.pi / 180)
        return torch.stack([torch.zeros_like(a), torch.cos(a), torch.sin(a)]).to(like)

    def farfield_state(self, p, z, like):
        """Free stream + point vortex of circulation z[0] at c/4 (Kutta–Joukowski, Gamma = CL/2), Bernoulli pressure,
        at the far-field face midpoints. With vortex_farfield=False: plain free stream."""
        a = p["alpha_deg"] * (math.pi / 180)
        X = self.x_outer
        xm = 0.5 * (X + torch.roll(X, -1, 0))
        u = torch.cos(a) + 0 * xm[:, 0]
        v = torch.sin(a) + 0 * xm[:, 0]
        if self.cfg.vortex_farfield:
            dx, dy = xm[:, 0] - 0.25, xm[:, 1]
            r2 = dx**2 + dy**2
            g = z[0] / (2 * math.pi)
            u, v = u + g * dy / r2, v - g * dx / r2
        pb = 0.5 * (1 - u**2 - v**2)
        return torch.stack([pb, u, v], -1).to(like)

    def global_residual(self, Q, p, z):
        return (z[0] - 0.5 * self.outputs(Q, p, z)["CL"])[None]

    def residual(self, Q, p, z=None):
        F_xi, F_eta = self.face_fluxes(Q, p, z)
        return torch.roll(F_xi, -1, 0) - F_xi + F_eta[:, 1:] - F_eta[:, :-1]

    def face_fluxes(self, Q, p, z=None):
        """F_xi (ni, nj, 3): flux from cell i-1 into cell i; F_eta (ni, nj+1, 3): flux from cell j-1 into j
        (j = 0 wall, j = nj far field). Residual = sum of fluxes out of each cell."""
        cfg = self.cfg
        vol, S_xi, S_eta, _ = self.metrics(p)
        W = self._scaled(Q)
        # xi faces (periodic): face i between L = i-1 and R = i
        QL, QR = torch.roll(Q, 1, 0), Q
        WLL, WL, WR, WRR = torch.roll(W, 2, 0), torch.roll(W, 1, 0), W, torch.roll(W, -1, 0)
        lam = self._lam(0.5 * (QL + QR), S_xi)
        F_xi = 0.5 * (self._flux(QL, S_xi) + self._flux(QR, S_xi)) + cfg.eps4 * lam[..., None] * (WRR - 3 * WR + 3 * WL - WLL)
        # eta faces: j = 0 wall, 1..nj-1 interior, nj far field
        Wg = torch.cat([2 * W[:, :1] - W[:, 1:2], W, 2 * W[:, -1:] - W[:, -2:-1]], 1)   # linear-extrapolation ghosts
        Si = S_eta[:, 1:-1]
        QLi, QRi = Q[:, :-1], Q[:, 1:]
        lam_i = self._lam(0.5 * (QLi + QRi), Si)
        diss = Wg[:, 3:] - 3 * Wg[:, 2:-1] + 3 * Wg[:, 1:-2] - Wg[:, :-3]               # W_{j+1} - 3W_j + 3W_{j-1} - W_{j-2}
        F_int = 0.5 * (self._flux(QLi, Si) + self._flux(QRi, Si)) + cfg.eps4 * lam_i[..., None] * diss
        pw = 1.5 * Q[:, 0, 0] - 0.5 * Q[:, 1, 0]
        Sw = S_eta[:, 0]
        F_wall = torch.stack([torch.zeros_like(pw), pw * Sw[:, 0], pw * Sw[:, 1]], -1)
        Qinf = self.farfield_state(p, z, Q)
        So = S_eta[:, -1]
        QLo = Q[:, -1]
        lam_o = self._lam(0.5 * (QLo + Qinf), So)
        F_far = 0.5 * (self._flux(QLo, So) + self._flux(Qinf, So)) - 0.5 * lam_o[..., None] * (self._scaled(Qinf) - self._scaled(QLo))
        F_eta = torch.cat([F_wall[:, None], F_int, F_far[:, None]], 1)
        return F_xi, F_eta

    def pseudo_time(self, Q, p):
        vol, S_xi, S_eta, _ = self.metrics(p)
        lx = self._lam(Q, S_xi)
        le = self._lam(Q, S_eta[:, :-1]) + self._lam(Q, S_eta[:, 1:])
        return 0.5 * (lx + torch.roll(lx, -1, 0) + le)

    # ------------------------------------------------------------------ outputs
    def wall_pressure(self, Q):
        return 1.5 * Q[:, 0, 0] - 0.5 * Q[:, 1, 0]

    def outputs(self, Q, p, z=None):
        _, _, S_eta, _ = self.metrics(p)
        pw = self.wall_pressure(Q)
        Sw = S_eta[:, 0]                                               # body-outward (into fluid), length-weighted
        F = -(pw[:, None] * Sw).sum(0)                                 # pressure force on the body
        a = p["alpha_deg"] * (math.pi / 180)
        q = 0.5
        CD = (F[0] * torch.cos(a) + F[1] * torch.sin(a)) / q
        CL = (-F[0] * torch.sin(a) + F[1] * torch.cos(a)) / q
        xf = 0.5 * (self.mesh(p)[:, 0] + torch.roll(self.mesh(p)[:, 0], -1, 0))   # wall-face midpoints
        dF = -(pw[:, None] * Sw)
        CM = ((xf[:, 0] - 0.25) * (-dF[:, 1]) + xf[:, 1] * dF[:, 0]).sum() / q     # about c/4, nose-up positive
        out = {"CL": CL, "CD": CD, "CM": CM}
        if z is not None and self.cfg.vortex_farfield:
            out["Gamma"] = z[0]
        return out

    # ------------------------------------------------------------------ drivers
    def initial(self, p):
        return self._freestream(p, torch.zeros(3, dtype=DT)).expand(self.cfg.ni, self.cfg.nj, 3).clone()

    def solve(self, p, Q0=None, z0=None, verbose=False):
        """Returns (Q, z, info); z = [Gamma] with the vortex far field, else empty."""
        return solve_steady(self.problem, p, self.initial(p) if Q0 is None else Q0, z0, tol=self.cfg.tol,
                            max_iter=self.cfg.max_iter, verbose=verbose)

    def gradients(self, Q, z, p, outputs=("CL", "CD"), wrt=None):
        return adjoint_gradients(self.problem, Q, z, p, list(outputs), wrt)

    def tangent(self, Q, z, p, outputs=("CL", "CD"), wrt=("y_upper", "y_lower", "alpha_deg")):
        return tangent_gradients(self.problem, Q, z, p, list(outputs), list(wrt))

    def mesh_quality(self, p):
        vol, S_xi, S_eta, centre = self.metrics(p)
        return {"min_volume": float(vol.min()), "max_volume": float(vol.max()), "valid": bool((vol > 0).all())}
