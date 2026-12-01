"""Cell-centred finite-volume RANS + Menter SST k-omega residual on structured hexahedral grids (PyTorch, fp64, GPU).

State per cell  Q = (rho, rho u, rho v, rho w, rho E, rho k, rho omega)     (7 conservative variables)
Primitive       W = (rho, u, v, w, p, k, omega)

Non-dimensionalisation: rho_inf = 1, |u_inf| = 1, length unit = 1 m (the grid's unit), so
p_inf = 1 / (gamma M^2), mu_inf = 1 / Re_per_length, theta = p / rho (theta_inf = 1 / (gamma M^2)).

Discretisation (all pointwise physics is shared with the MMS source in mms.py)
  convective   Roe flux-difference splitting (smooth entropy fix |l| ~ sqrt(l^2 + d^2)) on MUSCL
               (van Albada, smooth) reconstructed primitive variables; k, omega convected by the Roe
               mass flux with smooth upwinding (antisymmetric => conservative)
  viscous      face gradient = mean of cell Green-Gauss gradients + compact correction along the
               centre-to-centre vector; Sutherland laminar viscosity; mu_t from SST
  SST          Menter SST-2003 (Menter, Kuntz & Langtry 2003): F1/F2 blending with wall distance,
               nu_t = a1 k / max(a1 w, S F2), P_k = min(mu_t S^2, 10 beta* rho k w), omega production
               gamma rho S^2, cross diffusion.  max/min/|.| are smoothed (C^1 residual => exact adjoint
               hypotheses, Lean: smooth_max_* theorems)
  boundaries   ghost cells: no-slip adiabatic wall (omega_w = 60 nu / (beta1 d1^2)), symmetry plane, far
               field (Roe flux to the free stream), slit (zero-thickness internal interface beyond the wing
               tip: cell i couples with its mirror cell across the sheet), Dirichlet (MMS), subsonic
               pressure outlet (p = p_inf, other primitives extrapolated)
               wall faces carry exactly (0, p_w S, 0, 0, 0) convective flux (no penetration)

Residual  R = sum_faces F_out - V * Source   (steady state: R = 0).  `low_order=True` gives the
first-order, compact, frozen-coefficient residual whose Jacobian (7-point stencil) builds the
preconditioner.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.utils.checkpoint

DT = torch.float64
NV = 7

WALL, SLIT, SYM, FAR, DIRI, OUT = 0, 1, 2, 3, 4, 5   # OUT: subsonic pressure outlet


# ----------------------------------------------------------------------------- constants
@dataclass
class Flow:
    mach: float = 0.8395
    alpha_deg: float = 3.06
    re_per_length: float = 11.72e6 / 0.64607      # Re_MAC = 11.72e6, MAC = 0.64607 m
    T_inf: float = 255.56                         # K, for Sutherland's law
    gamma: float = 1.4
    pr: float = 0.72
    prt: float = 0.9
    k_coef: float = 9e-9          # NASA TMR SST far field: k_inf = 9e-9 a_inf^2
    w_coef: float = 1e-6          # omega_inf = 1e-6 rho_inf a_inf^2 / mu_inf
    laminar: bool = False         # True: mu_t = 0 (k, omega still transported)

    @property
    def p_inf(self):
        return 1.0 / (self.gamma * self.mach ** 2)

    @property
    def mu_inf(self):
        return 1.0 / self.re_per_length

    def k_inf(self):
        return self.k_coef / self.mach ** 2

    def w_inf(self):
        return self.w_coef / self.mach ** 2 / self.mu_inf

    def u_inf(self):
        a = math.radians(self.alpha_deg)
        return (math.cos(a), 0.0, math.sin(a))

    def W_inf(self, device=None):
        u = self.u_inf()
        return torch.tensor([1.0, u[0], u[1], u[2], self.p_inf, self.k_inf(), self.w_inf()], dtype=DT, device=device)


@dataclass
class SST:
    a1: float = 0.31
    beta_star: float = 0.09
    beta1: float = 0.075
    beta2: float = 0.0828
    sigk1: float = 0.85
    sigk2: float = 1.0
    sigw1: float = 0.5
    sigw2: float = 0.856
    gam1: float = 5.0 / 9.0
    gam2: float = 0.44
    plim: float = 10.0            # production limiter (SST-2003)
    cdmin: float = 1e-10          # CD_kw floor (SST-2003)


@dataclass
class Numerics:
    muscl: bool = True
    turb_second_order: bool = False
    turb_diff_psi: float | None = 0.5  # limit on the non-orthogonal correction of k, omega diffusion (None: off)   # MUSCL for k, omega convection (off: first order, robust Newton)
    lim_eps: float = 0.05         # van Albada smoothing: eps^2 = (lim_eps)^2 (W_c^2 + ref^2)
    ef_acoustic: float = 0.05     # entropy fix width (fraction of c) for u -+ c waves
    ef_contact: float = 1e-3      # ... for the contact / shear wave (small: protects boundary layers)
    smooth: float = 1e-2          # relative width of smoothed max/min in SST
    k_floor: float = 1e-12        # smooth positive part width for k
    w_floor_rel: float = 1e-3     # omega >= ~ w_floor_rel * omega_inf (smooth)


# ----------------------------------------------------------------------------- smooth functions
def sabs(x, eps):
    """Smooth |x| >= |x| (C-infinity for eps > 0)."""
    return torch.sqrt(x * x + eps * eps)


def _e2(a, b, rel):
    """Smoothing width ~ rel * min(|a|, |b|): e^2 = rel^2 a^2 b^2 / (a^2 + b^2). The error of smax/smin is
    <= sqrt(e^2)/2 <= rel min(|a|,|b|)/2 (Lean: smax_sub_max_le), i.e. relative to the SMALLER argument
    (arguments of the SST switches differ by orders of magnitude)."""
    a2, b2 = a * a, b * b
    return rel * rel * a2 * b2 / (a2 + b2 + 1e-280) + 1e-280


def smax(a, b, rel):
    """Smooth max: 0.5 (a + b + sqrt((a-b)^2 + e^2)) >= max(a, b). Cancellation-free: when a + b < 0 it is
    evaluated as (a b - e^2/4) / smin(a, b)."""
    e2 = _e2(a, b, rel)
    s = torch.sqrt((a - b) ** 2 + e2)
    neg = (a + b) < 0
    lo = torch.where(neg, 0.5 * (a + b - s), -torch.ones_like(s))
    return torch.where(neg, (a * b - 0.25 * e2) / lo, 0.5 * (a + b + s))


def smin(a, b, rel):
    """Smooth min: 0.5 (a + b - sqrt((a-b)^2 + e^2)) <= min(a, b). Evaluated without cancellation as
    (a b - e^2/4) / smax(a, b) when a + b > 0 (smax * smin = a b - e^2/4)."""
    e2 = _e2(a, b, rel)
    s = torch.sqrt((a - b) ** 2 + e2)
    pos = (a + b) > 0
    hi = torch.where(pos, 0.5 * (a + b + s), torch.ones_like(s))
    return torch.where(pos, (a * b - 0.25 * e2) / hi, 0.5 * (a + b - s))


def spos(x, eps):
    """Smooth positive part 0.5 (x + sqrt(x^2 + eps^2)) > 0."""
    return 0.5 * (x + torch.sqrt(x * x + eps * eps))


# ----------------------------------------------------------------------------- state conversion
def prim(Q, g):
    r = Q[..., 0]
    u = Q[..., 1:4] / r[..., None]
    p = (g - 1.0) * (Q[..., 4] - 0.5 * r * (u * u).sum(-1))
    return torch.cat([r[..., None], u, p[..., None], (Q[..., 5:7] / r[..., None])], -1)


def cons(W, g):
    r, u, p = W[..., 0], W[..., 1:4], W[..., 4]
    E = p / (g - 1.0) + 0.5 * r * (u * u).sum(-1)
    return torch.cat([r[..., None], r[..., None] * u, E[..., None], r[..., None] * W[..., 5:7]], -1)


def sutherland(theta, flow: Flow):
    """mu(theta) with theta = p/rho; T/T_inf = theta / theta_inf = gamma M^2 theta."""
    t = theta * (flow.gamma * flow.mach ** 2)
    s = 110.4 / flow.T_inf
    return flow.mu_inf * t ** 1.5 * (1.0 + s) / (t + s)


# ----------------------------------------------------------------------------- pointwise fluxes
def euler_flux(W, S, g):
    """Physical inviscid flux through the area vector S (7 comps)."""
    r, u, p = W[..., 0], W[..., 1:4], W[..., 4]
    un = (u * S).sum(-1)
    H = g / (g - 1.0) * p / r + 0.5 * (u * u).sum(-1)
    m = r * un
    return torch.cat([m[..., None], m[..., None] * u + p[..., None] * S, (m * H)[..., None],
                      (m[..., None] * W[..., 5:7])], -1)


def roe_flux(WL, WR, S, g, num: Numerics):
    """Roe flux for the mean flow + smooth-upwind turbulence convection with the Roe mass flux.
    Antisymmetric: roe_flux(WR, WL, -S) = -roe_flux(WL, WR, S) (Lean: roe_conservative)."""
    area = torch.sqrt((S * S).sum(-1))
    n = S / area[..., None]
    rL, uL, pL = WL[..., 0], WL[..., 1:4], WL[..., 4]
    rR, uR, pR = WR[..., 0], WR[..., 1:4], WR[..., 4]
    HL = g / (g - 1.0) * pL / rL + 0.5 * (uL * uL).sum(-1)
    HR = g / (g - 1.0) * pR / rR + 0.5 * (uR * uR).sum(-1)
    unL, unR = (uL * S).sum(-1), (uR * S).sum(-1)
    mL, mR = rL * unL, rR * unR
    Fc = 0.5 * torch.cat([(mL + mR)[..., None],
                          mL[..., None] * uL + mR[..., None] * uR + (pL + pR)[..., None] * S,
                          (mL * HL + mR * HR)[..., None]], -1)
    sL, sR = torch.sqrt(rL), torch.sqrt(rR)
    rt = sL * sR
    wl, wr = sL / (sL + sR), sR / (sL + sR)
    ut = wl[..., None] * uL + wr[..., None] * uR
    Ht = wl * HL + wr * HR
    q2 = (ut * ut).sum(-1)
    c2 = (g - 1.0) * (Ht - 0.5 * q2)
    c = torch.sqrt(c2)
    Un = (ut * n).sum(-1)
    dp, dr = pR - pL, rR - rL
    du = uR - uL
    dUn = (du * n).sum(-1)
    l1 = sabs(Un - c, num.ef_acoustic * c)
    l2 = sabs(Un, num.ef_contact * c)
    l3 = sabs(Un + c, num.ef_acoustic * c)
    a1 = (dp - rt * c * dUn) / (2 * c2)
    a3 = (dp + rt * c * dUn) / (2 * c2)
    a2 = dr - dp / c2
    D0 = l1 * a1 + l2 * a2 + l3 * a3
    Dm = ((l1 * a1)[..., None] * (ut - c[..., None] * n) + (l2 * a2)[..., None] * ut
          + (l2 * rt)[..., None] * (du - dUn[..., None] * n) + (l3 * a3)[..., None] * (ut + c[..., None] * n))
    DE = (l1 * a1 * (Ht - c * Un) + l2 * a2 * 0.5 * q2 + l2 * rt * ((ut * du).sum(-1) - Un * dUn)
          + l3 * a3 * (Ht + c * Un))
    D = torch.cat([D0[..., None], Dm, DE[..., None]], -1)
    F5 = Fc - 0.5 * area[..., None] * D
    m = F5[..., 0]
    am = sabs(m, 1e-8 * area)
    kw = 0.5 * (m[..., None] * (WL[..., 5:7] + WR[..., 5:7]) - am[..., None] * (WR[..., 5:7] - WL[..., 5:7]))
    return torch.cat([F5, kw], -1)


def vanalbada(a, b, eps2):
    return (a * (b * b + eps2) + b * (a * a + eps2)) / (a * a + b * b + 2 * eps2)


def muscl(WLL, WL, WR, WRR, ref2, num: Numerics):
    """Limited left/right face states (primitive)."""
    eL = num.lim_eps ** 2 * (WL * WL + ref2)
    eR = num.lim_eps ** 2 * (WR * WR + ref2)
    sl = vanalbada(WL - WLL, WR - WL, eL)
    sr = vanalbada(WR - WL, WRR - WR, eR)
    return WL + 0.5 * sl, WR - 0.5 * sr


def viscous_flux(uf, Gu, Gt, Gk, Gw, mu, mut, sigk, sigw, S, flow: Flow):
    """Viscous flux through S (to be SUBTRACTED from the convective flux).
    Gu[..., a, b] = d u_a / d x_b; Gt, Gk, Gw: gradients of theta = p/rho, k, omega."""
    g = flow.gamma
    me = (mu + mut)[..., None, None]
    div = Gu[..., 0, 0] + Gu[..., 1, 1] + Gu[..., 2, 2]
    eye = torch.eye(3, dtype=Gu.dtype, device=Gu.device)
    tau = me * (Gu + Gu.transpose(-1, -2) - (2.0 / 3.0) * div[..., None, None] * eye)
    tS = (tau * S[..., None, :]).sum(-1)                       # tau . S  (3)
    kap = (mu / flow.pr + mut / flow.prt) * g / (g - 1.0)
    fE = (tS * uf).sum(-1) + kap * (Gt * S).sum(-1)
    fk = (mu + sigk * mut) * (Gk * S).sum(-1)
    fw = (mu + sigw * mut) * (Gw * S).sum(-1)
    z = torch.zeros_like(fE)
    return torch.cat([z[..., None], tS, fE[..., None], fk[..., None], fw[..., None]], -1)


def sst_cell(W, Gu, Gk, Gw, d, mu, flow: Flow, c: SST, num: Numerics):
    """Cell SST quantities: mu_t, F1, blended sigma_k, sigma_w, and the source vector (7) per unit volume."""
    r, k, w = W[..., 0], W[..., 5], W[..., 6]
    kp = spos(k, num.k_floor)
    wfl = num.w_floor_rel * flow.w_inf()
    wp = spos(w - wfl, wfl) + wfl
    Sij = 0.5 * (Gu + Gu.transpose(-1, -2))
    S2 = 2.0 * (Sij * Sij).sum((-1, -2))
    Smag = torch.sqrt(S2 + 1e-30)
    nu = mu / r
    gkw = (Gk * Gw).sum(-1)
    cd = smax(2 * r * c.sigw2 / wp * gkw, torch.full_like(gkw, c.cdmin), num.smooth)
    sk = torch.sqrt(kp)
    t1 = sk / (c.beta_star * wp * d)
    t2 = 500.0 * nu / (d * d * wp)
    t3 = 4 * r * c.sigw2 * kp / (cd * d * d)
    arg1 = smin(smax(t1, t2, num.smooth), t3, num.smooth)
    F1 = torch.tanh(arg1 ** 4)
    arg2 = smax(2 * t1, t2, num.smooth)
    F2 = torch.tanh(arg2 ** 2)
    if flow.laminar:
        mut = torch.zeros_like(r)
    else:
        mut = r * c.a1 * kp / smax(c.a1 * wp, Smag * F2, num.smooth)
    sigk = F1 * c.sigk1 + (1 - F1) * c.sigk2
    sigw = F1 * c.sigw1 + (1 - F1) * c.sigw2
    return mut, F1, sigk, sigw, (S2, kp, wp, gkw, Smag * F2)


def sst_source(W, F1, mut, aux, c: SST, num: Numerics, parts=False):
    r = W[..., 0]
    S2, kp, wp, gkw = aux[:4]
    gam = F1 * c.gam1 + (1 - F1) * c.gam2
    bet = F1 * c.beta1 + (1 - F1) * c.beta2
    Pk = smin(mut * S2, c.plim * c.beta_star * r * kp * wp, num.smooth)
    Pw = gam * r * S2
    cross = 2 * (1 - F1) * r * c.sigw2 * gkw / wp
    sk = Pk - c.beta_star * r * wp * kp
    sw = Pw - bet * r * wp * wp + cross
    z = torch.zeros_like(r)
    src = torch.stack([z, z, z, z, z, sk, sw], -1)
    if parts:
        return src, {"Pk": Pk, "Pw": Pw, "cross": cross, "bet": bet}
    return src


def sst_source_split(W, aux, fz, c: SST):
    """Preconditioner source: production and cross diffusion frozen (values at the linearisation state),
    destruction live with frozen blending -> the source Jacobian is diagonal and positive definite
    (d/dk beta* rho w k > 0, d/dw beta rho w^2 > 0): keeps the smoother's diagonal blocks dominant."""
    r = W[..., 0]
    kp, wp = aux[1], aux[2]
    sk = fz["Pk"] - c.beta_star * r * wp * kp
    sw = fz["Pw"] - fz["bet"] * r * wp * wp + fz["cross"]
    z = torch.zeros_like(r)
    return torch.stack([z, z, z, z, z, sk, sw], -1)


# ----------------------------------------------------------------------------- geometry
def quad_vector(a, b, c, d):
    """Area vector of the quad a-b-c-d: 0.5 (c - a) x (d - b) = 0.5 * sum of x_p x x_{p+1} (Lean: quad_vector_loop)."""
    return 0.5 * torch.linalg.cross(c - a, d - b, dim=-1)


@dataclass
class Topology:
    """Boundary description of a structured block with cells (ni, nj, nk).
    i: periodic or (i_lo, i_hi) types (FAR, SYM, DIRI, OUT); j_lo: per-column type array (ni, nk) in {WALL, SLIT, SYM, FAR, DIRI};
    j_hi, k_lo, k_hi: single types. mirror_i[i] = cell across the slit (only used where j_lo == SLIT)."""
    ni: int
    nj: int
    nk: int
    periodic_i: bool
    j_lo: torch.Tensor
    i_lo: int = FAR
    i_hi: int = FAR
    j_hi: int = FAR
    k_lo: int = SYM
    k_hi: int = FAR
    mirror_i: torch.Tensor | None = None


def metrics(X, topo: Topology):
    """Nodes X: (ni [+1 if not periodic], nj+1, nk+1, 3). Returns dict of geometric tensors:
    S_i, S_j, S_k (area vectors along +i/+j/+k), xf_* (face centres), vol, xc."""
    Xp = torch.cat([X, X[:1]], 0) if topo.periodic_i else X
    S_i = quad_vector(Xp[:, :-1, :-1], Xp[:, 1:, :-1], Xp[:, 1:, 1:], Xp[:, :-1, 1:])
    xf_i = 0.25 * (Xp[:, :-1, :-1] + Xp[:, 1:, :-1] + Xp[:, 1:, 1:] + Xp[:, :-1, 1:])
    S_j = quad_vector(Xp[:-1, :, :-1], Xp[:-1, :, 1:], Xp[1:, :, 1:], Xp[1:, :, :-1])
    xf_j = 0.25 * (Xp[:-1, :, :-1] + Xp[:-1, :, 1:] + Xp[1:, :, 1:] + Xp[1:, :, :-1])
    S_k = quad_vector(Xp[:-1, :-1], Xp[1:, :-1], Xp[1:, 1:], Xp[:-1, 1:])
    xf_k = 0.25 * (Xp[:-1, :-1] + Xp[1:, :-1] + Xp[1:, 1:] + Xp[:-1, 1:])
    if topo.periodic_i:
        S_i, xf_i = S_i[:-1], xf_i[:-1]     # face i between cell i-1 (periodic) and cell i
    vol = (1.0 / 3.0) * (_div_dot(S_i, xf_i, 0, topo.periodic_i) + _div_dot(S_j, xf_j, 1, False)
                         + _div_dot(S_k, xf_k, 2, False))
    xc = 0.125 * (Xp[:-1, :-1, :-1] + Xp[1:, :-1, :-1] + Xp[:-1, 1:, :-1] + Xp[1:, 1:, :-1]
                  + Xp[:-1, :-1, 1:] + Xp[1:, :-1, 1:] + Xp[:-1, 1:, 1:] + Xp[1:, 1:, 1:])
    return {"S": (S_i, S_j, S_k), "xf": (xf_i, xf_j, xf_k), "vol": vol, "xc": xc}


def _div_dot(S, xf, axis, periodic):
    f = (S * xf).sum(-1)
    return _diff(f, axis, periodic)


def _diff(F, axis, periodic):
    """Face array -> cell array: F[face +] - F[face -] along axis."""
    if periodic:
        return torch.roll(F, -1, axis) - F
    n = F.shape[axis] - 1
    return F.narrow(axis, 1, n) - F.narrow(axis, 0, n)


# ----------------------------------------------------------------------------- the residual
class RANS:
    def __init__(self, topo: Topology, flow: Flow, sst: SST | None = None, num: Numerics | None = None,
                 dirichlet=None, device="cuda"):
        """dirichlet(xg) -> (W, grads dict) for DIRI ghost cells (MMS)."""
        self.topo, self.flow = topo, flow
        self.sst = sst or SST()
        self.num = num or Numerics()
        self.dirichlet = dirichlet
        self.split_source = True        # preconditioner: positive-definite source linearisation
        self.forcing = None             # MMS: V * S_mms subtracted from R
        self.checkpoint = False          # activation checkpointing per flux direction (reverse mode)
        self.device = device
        self.Winf = flow.W_inf(device)
        p = flow.p_inf
        self.ref2 = torch.tensor([1.0, 1.0, 1.0, 1.0, p * p, flow.k_inf() ** 2, flow.w_inf() ** 2], dtype=DT,
                                 device=device)
        self.ref2_log = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, flow.k_inf() ** 2, flow.w_inf() ** 2], dtype=DT,
                                     device=device)

    # .................................................. geometry (differentiable in X)
    def geometry(self, X, d):
        """X: nodes; d: wall distance per cell (ni,nj,nk). Returns geometry dict incl. ghost centres."""
        G = metrics(X, self.topo)
        G["d"] = d
        t = self.topo
        xc = G["xc"]
        gc = {}
        for ax in range(3):
            if ax == 0 and t.periodic_i:
                continue
            S, xf = G["S"][ax], G["xf"][ax]
            n = xc.shape[ax]
            for side in ("lo", "hi"):
                fi = 0 if side == "lo" else n
                xfb = xf.narrow(ax, fi, 1)
                Sb = S.narrow(ax, fi, 1)
                nb = Sb / torch.sqrt((Sb * Sb).sum(-1, keepdim=True))
                c0 = xc.narrow(ax, 0 if side == "lo" else n - 1, 1)
                c1 = xc.narrow(ax, 1 if side == "lo" else n - 2, 1) if n > 1 else c0
                refl = 2 * xfb - c0                                    # point reflection through the face centre
                refl2 = 2 * xfb - c1
                mir = c0 - 2 * ((c0 - xfb) * nb).sum(-1, keepdim=True) * nb  # plane mirror
                gc[(ax, side)] = {"refl": refl, "refl2": refl2, "mirror": mir, "n": nb}
        G["ghost"] = gc
        if t.mirror_i is not None:
            G["xc_mirror"] = xc.index_select(0, t.mirror_i).narrow(1, 0, 1)
        return G

    # .................................................. ghost construction
    def _btype(self, ax, side):
        t = self.topo
        return {(0, "lo"): t.i_lo, (0, "hi"): t.i_hi, (1, "lo"): None, (1, "hi"): t.j_hi,
                (2, "lo"): t.k_lo, (2, "hi"): t.k_hi}[(ax, side)]

    def _ghost_W(self, W, ax, side, G, mu):
        """Two ghost layers (layer adjacent to the boundary first) for primitive W."""
        n = W.shape[ax]
        L0 = W.narrow(ax, 0 if side == "lo" else n - 1, 1)
        L1 = W.narrow(ax, 1 if side == "lo" else n - 2, 1) if n > 1 else L0
        gc = G["ghost"][(ax, side)]
        typ = self._btype(ax, side)

        def far(L):
            return self.Winf.expand_as(L)

        def sym(L):
            nb = gc["n"]
            u = L[..., 1:4]
            um = u - 2 * (u * nb).sum(-1, keepdim=True) * nb
            return torch.cat([L[..., :1], um, L[..., 4:]], -1)

        def diri(which):
            return self.dirichlet(gc[which])[0]

        if typ == FAR:
            return far(L0), far(L1)
        if typ == OUT:
            # subsonic pressure outlet: static pressure p_inf imposed, all other primitives extrapolated
            # (zero normal gradient; e.g. the outflow of the TMR flat plate, which cuts through the boundary layer)
            gw = torch.cat([L0[..., :4], self.Winf[4:5].expand_as(L0[..., 4:5]), L0[..., 5:]], -1)
            return gw, gw
        if typ == SYM:
            return sym(L0), sym(L1)
        if typ == DIRI:
            return diri("refl"), diri("refl2")
        # mixed j_lo
        jt = self.topo.j_lo[:, None, :, None]                       # (ni,1,nk,1)
        g1, g2 = far(L0), far(L1)
        types = set(self.topo.j_lo.unique().tolist())
        if WALL in types:
            nu0 = mu.narrow(1, 0, 1)[..., None] / L0[..., :1]
            d0 = G["d"].narrow(1, 0, 1)[..., None]
            ww = 60.0 * nu0 / (self.sst.beta1 * d0 * d0)
            G["omega_wall"] = ww[..., 0]
            w1 = torch.cat([L0[..., :1], -L0[..., 1:4], L0[..., 4:5], -L0[..., 5:6], 2 * ww - L0[..., 6:7]], -1)
            w2 = torch.cat([L1[..., :1], -L1[..., 1:4], L1[..., 4:5], -L1[..., 5:6], 2 * ww - L1[..., 6:7]], -1)
            g1, g2 = torch.where(jt == WALL, w1, g1), torch.where(jt == WALL, w2, g2)
        if SYM in types:
            g1, g2 = torch.where(jt == SYM, sym(L0), g1), torch.where(jt == SYM, sym(L1), g2)
        if SLIT in types:
            Wm = W.index_select(0, self.topo.mirror_i)
            g1 = torch.where(jt == SLIT, Wm.narrow(1, 0, 1), g1)
            g2 = torch.where(jt == SLIT, Wm.narrow(1, 1, 1), g2)
        if DIRI in types:
            g1 = torch.where(jt == DIRI, diri("refl"), g1)
            g2 = torch.where(jt == DIRI, diri("refl2"), g2)
        return g1, g2

    def _ghost_cell_values(self, A, ax, side, G, kind):
        """One ghost layer of a cell field A (..., C) for: kind 'grad' (C = 18 gradient comps),
        'xc' (centres), 'coef' (scalar coefficients). Rules: far/wall copy (centres reflected), symmetry mirror,
        slit = mirror cell, Dirichlet = exact."""
        n = A.shape[ax]
        L0 = A.narrow(ax, 0 if side == "lo" else n - 1, 1)
        gc = G["ghost"][(ax, side)]
        typ = self._btype(ax, side)

        def base(t):
            if kind == "xc":
                return gc["mirror"] if t == SYM else gc["refl"]
            if kind == "grad" and t == SYM:
                return _mirror_grad(L0, gc["n"])
            if kind == "grad" and t == FAR:
                return torch.zeros_like(L0)
            if kind == "grad" and t == DIRI:
                return self.dirichlet(gc["refl"])[1]
            if kind == "coef" and t == DIRI:
                return self.dirichlet(gc["refl"])[2]
            return L0

        if typ is not None:
            return base(typ)
        jt = self.topo.j_lo[:, None, :, None]
        types = set(self.topo.j_lo.unique().tolist())
        out = base(FAR)
        for t in (WALL, SYM, DIRI):
            if t in types:
                out = torch.where(jt == t, base(t), out)
        if SLIT in types:
            if kind == "xc":
                ms = G["xc_mirror"]
            else:
                ms = A.index_select(0, self.topo.mirror_i).narrow(1, 0, 1)
            out = torch.where(jt == SLIT, ms, out)
        return out

    def _ext(self, A, ax, glo, ghi):
        """Extend cell array A along ax with ghost layers (lists ordered adjacent-first)."""
        if ax == 0 and self.topo.periodic_i:
            m = len(glo)
            return torch.cat([A[-m:], A, A[:m]], 0)
        return torch.cat(list(reversed(glo)) + [A] + list(ghi), ax)

    # .................................................. residual
    def residual(self, Q, G, low_order=False, frozen=None, return_parts=False):
        """R(Q) on the block. frozen: dict(mu, mut, F1, sigk, sigw) used when low_order (coefficients detached)."""
        flow, num, sst, topo = self.flow, self.num, self.sst, self.topo
        g = flow.gamma
        W = prim(Q, g)
        theta = W[..., 4] / W[..., 0]
        mu = sutherland(theta, flow)
        vol = G["vol"]
        # ---- ghosts for W (2 layers) along each axis, gradient field via Green-Gauss
        Wext = []
        for ax in range(3):
            if ax == 0 and topo.periodic_i:
                Wext.append(self._ext(W, 0, [None, None], None))
                continue
            glo = self._ghost_W(W, ax, "lo", G, mu)
            ghi = self._ghost_W(W, ax, "hi", G, mu)
            Wext.append(self._ext(W, ax, list(glo), list(ghi)))
        # scalar fields for gradients: u, v, w, theta, k, omega
        phis = _phis

        grad = 0
        nfaces = []
        for ax in range(3):
            e = Wext[ax]
            n = W.shape[ax]
            nf = n if (ax == 0 and topo.periodic_i) else n + 1
            nfaces.append(nf)
            pf = 0.5 * (phis(e.narrow(ax, 1, nf)) + phis(e.narrow(ax, 2, nf)))     # face averages
            S = G["S"][ax]
            contrib = pf[..., :, None] * S[..., None, :]                             # (.., 6, 3)
            grad = grad + _diff(contrib, ax, ax == 0 and topo.periodic_i)
        grad = grad / vol[..., None, None]                                           # (ni,nj,nk,6,3)
        Gu, Gk, Gw = grad[..., 0:3, :], grad[..., 4, :], grad[..., 5, :]
        # ---- turbulence model in cells
        mut_c, F1, sigk, sigw, aux = sst_cell(W, Gu, Gk, Gw, G["d"], mu, flow, sst, num)
        src, sparts = sst_source(W, F1, mut_c, aux, sst, num, parts=True)
        if frozen is not None and self.split_source:
            src = sst_source_split(W, aux, frozen, sst)
        if frozen is not None:
            # preconditioner residual: face diffusion coefficients from cell-local quantities only (k, omega of
            # the cell, S F2 and blending frozen) so that the stencil stays 7-point
            sigk, sigw = frozen["sigk"], frozen["sigw"]
            if flow.laminar:
                mut_c = torch.zeros_like(mu)
            else:
                kp, wp = aux[1], aux[2]
                mut_c = W[..., 0] * sst.a1 * kp / smax(sst.a1 * wp, frozen["SF2"], num.smooth)
        coef = torch.stack([mu, mut_c, sigk, sigw], -1)
        gflat = grad.reshape(*grad.shape[:3], 18)
        # ---- face fluxes
        R = -vol[..., None] * src
        faces = []
        for ax in range(3):
            per = ax == 0 and topo.periodic_i
            if self.checkpoint and torch.is_grad_enabled():
                F = torch.utils.checkpoint.checkpoint(
                    lambda e_, g_, k_, W_, ax=ax: self._axis_flux(ax, e_, g_, k_, W_, G, nfaces[ax], low_order),
                    Wext[ax], gflat, coef, W, use_reentrant=False)
            else:
                F = self._axis_flux(ax, Wext[ax], gflat, coef, W, G, nfaces[ax], low_order)
            faces.append(F)
            R = R + _diff(F, ax, per)
        if self.forcing is not None:
            R = R - self.forcing
        if return_parts:
            return R, {"faces": faces, "src": src, "W": W, "grad": grad, "mut": mut_c, "F1": F1, "mu": mu,
                       "sigk": sigk, "sigw": sigw, "SF2": aux[4], **sparts}
        return R

    def _axis_flux(self, ax, e, gflat, coef, W, G, nf, low_order):
        flow, num, topo = self.flow, self.num, self.topo
        g = flow.gamma
        phis = _phis
        per = ax == 0 and topo.periodic_i
        S = G["S"][ax]
        WLL, WL, WR, WRR = (e.narrow(ax, o, nf) for o in range(4))
        if num.muscl and not low_order:
            # reconstruct (log rho, u, v, w, log p, k, omega): positive face density and pressure by construction
            lg = lambda A: torch.cat([torch.log(A[..., :1]), A[..., 1:4], torch.log(A[..., 4:5]), A[..., 5:]], -1)
            fL, fR = muscl(lg(WLL), lg(WL), lg(WR), lg(WRR), self.ref2_log, num)
            ex = lambda A: torch.cat([torch.exp(A[..., :1]), A[..., 1:4], torch.exp(A[..., 4:5]), A[..., 5:]], -1)
            fL, fR = ex(fL), ex(fR)
            if not num.turb_second_order:      # k, omega convected first-order (CFL3D / FUN3D default)
                fL = torch.cat([fL[..., :5], WL[..., 5:]], -1)
                fR = torch.cat([fR[..., :5], WR[..., 5:]], -1)
        else:
            fL, fR = WL, WR
        Fc = roe_flux(fL, fR, S, g, num)
        # gradients / centres / coefficients at the two sides of each face
        if per:
            gx = self._ext(gflat, 0, [None], None)
            cx = self._ext(G["xc"], 0, [None], None)
            kx = self._ext(coef, 0, [None], None)
        else:
            gx = self._ext(gflat, ax, [self._ghost_cell_values(gflat, ax, "lo", G, "grad")],
                           [self._ghost_cell_values(gflat, ax, "hi", G, "grad")])
            cx = self._ext(G["xc"], ax, [self._ghost_cell_values(G["xc"], ax, "lo", G, "xc")],
                           [self._ghost_cell_values(G["xc"], ax, "hi", G, "xc")])
            kx = self._ext(coef, ax, [self._ghost_cell_values(coef, ax, "lo", G, "coef")],
                           [self._ghost_cell_values(coef, ax, "hi", G, "coef")])
        gL, gR = gx.narrow(ax, 0, nf), gx.narrow(ax, 1, nf)
        xL, xR = cx.narrow(ax, 0, nf), cx.narrow(ax, 1, nf)
        kf = 0.5 * (kx.narrow(ax, 0, nf) + kx.narrow(ax, 1, nf))
        dx = xR - xL
        ld = torch.sqrt((dx * dx).sum(-1))
        tt = dx / ld[..., None]
        pL, pR = phis(WL), phis(WR)
        jump = (pR - pL) / ld[..., None]                                          # (.., 6)
        if low_order:
            gf = jump[..., None] * tt[..., None, :]
        else:
            gavg = 0.5 * (gL + gR).reshape(*gL.shape[:-1], 6, 3)
            corr = jump - (gavg * tt[..., None, :]).sum(-1)
            gf = gavg + corr[..., None] * tt[..., None, :]
            if num.turb_diff_psi is not None:
                # k, omega diffusion: limited non-orthogonal correction (positivity on skewed cells).
                # grad.S = o + c with o = jump (t.S) (compact, positive coefficient) and c the correction;
                # c -> c / sqrt(1 + c^2 / (psi o)^2) keeps the face diffusion coefficient >= (1 - psi) o.
                St = (tt * S).sum(-1)
                o = jump[..., 4:6] * St[..., None]
                c = (gf[..., 4:6, :] * S[..., None, :]).sum(-1) - o
                psi = num.turb_diff_psi
                cl = c / torch.sqrt(1.0 + c * c / (psi * psi * o * o + 1e-200))
                S2 = (S * S).sum(-1)
                gt = gf[..., 4:6, :] + ((cl - c) / S2[..., None])[..., None] * S[..., None, :]
                gf = torch.cat([gf[..., :4, :], gt], -2)
        uf = 0.5 * (WL[..., 1:4] + WR[..., 1:4])
        muf, mutf, skf, swf = kf[..., 0], kf[..., 1], kf[..., 2], kf[..., 3]
        if ax == 1 and (topo.j_lo == WALL).any():
            wm = torch.zeros_like(muf, dtype=torch.bool)
            wm[:, 0] = topo.j_lo == WALL
            mutf = torch.where(wm, torch.zeros_like(mutf), mutf)
        Fv = viscous_flux(uf, gf[..., 0:3, :], gf[..., 3, :], gf[..., 4, :], gf[..., 5, :],
                          muf, mutf, skf, swf, S, flow)
        if ax == 1 and (topo.j_lo == WALL).any():
            # exact no-penetration wall: convective flux (0, p_w S, 0, 0, 0), adiabatic: no energy flux
            pw = W[:, 0, :, 4]
            Sw = S[:, 0]
            z = torch.zeros_like(pw)
            Fw = torch.cat([z[..., None], pw[..., None] * Sw, z[..., None], z[..., None], z[..., None]], -1)
            wmask = (topo.j_lo == WALL)[..., None]
            Fc0 = torch.where(wmask, Fw, Fc[:, 0])
            Fv0 = torch.where(wmask, torch.cat([Fv[:, 0, :, :4], z[..., None], Fv[:, 0, :, 5:]], -1), Fv[:, 0])
            Fc = torch.cat([Fc0[:, None], Fc[:, 1:]], 1)
            Fv = torch.cat([Fv0[:, None], Fv[:, 1:]], 1)
        return Fc - Fv

    def frozen_coefficients(self, Q, G):
        with torch.no_grad():
            _, parts = self.residual(Q, G, return_parts=True)
        return {k: parts[k].detach() for k in ("mu", "mut", "F1", "sigk", "sigw", "SF2", "Pk", "Pw", "cross", "bet")}

    def initial_state(self, G, W0=None, k_init=1e-4):
        """Free stream, with omega raised to its exact near-wall solution 6 nu / (beta1 d^2) (Wilcox/Menter) and
        k raised to k_init U_inf^2 (mu_t/mu of a few units: the boundary layers start turbulent instead of
        traversing a laminar -> turbulent transient; the excess free-stream k decays out)."""
        flow = self.flow
        Winf = self.Winf if W0 is None else W0
        W = Winf.expand(*G["vol"].shape, NV).clone()
        W[..., 5] = torch.clamp(W[..., 5], min=k_init)
        if (self.topo.j_lo == WALL).any():
            nu = flow.mu_inf / Winf[0]
            ww = 6.0 * nu / (self.sst.beta1 * G["d"] ** 2)
            W[..., 6] = torch.maximum(W[..., 6], ww)
        return cons(W, flow.gamma)

    # .................................................. local pseudo time step (V / dt at CFL 1)
    def spectral_radius(self, Q, G, frozen=None):
        flow = self.flow
        g = flow.gamma
        with torch.no_grad():
            W = prim(Q, g)
            c = torch.sqrt(g * W[..., 4] / W[..., 0])
            mu = sutherland(W[..., 4] / W[..., 0], flow) if frozen is None else frozen["mu"]
            mut = 0 if frozen is None else frozen["mut"]
            nu = (mu + mut) / W[..., 0] * max(4.0 / 3.0, g / flow.pr)
            lam = 0
            for ax in range(3):
                S = G["S"][ax]
                per = ax == 0 and self.topo.periodic_i
                if per:
                    Sa = 0.5 * (S + torch.roll(S, -1, 0))
                else:
                    n = S.shape[ax] - 1
                    Sa = 0.5 * (S.narrow(ax, 0, n) + S.narrow(ax, 1, n))
                area = torch.sqrt((Sa * Sa).sum(-1))
                un = (W[..., 1:4] * Sa).sum(-1).abs()
                lam = lam + un + c * area + 2 * nu * area * area / G["vol"]
            return lam


def _phis(Wx):
    """Scalar fields whose gradients are needed: u, v, w, theta = p/rho, k, omega."""
    return torch.cat([Wx[..., 1:4], (Wx[..., 4] / Wx[..., 0])[..., None], Wx[..., 5:7]], -1)


def _mirror_grad(Gf, nb):
    """Mirror an 18-component gradient (u, v, w, theta, k, omega gradients) across a plane with unit normal nb."""
    sh = Gf.shape
    Gr = Gf.reshape(*sh[:-1], 6, 3)
    M = torch.eye(3, dtype=Gf.dtype, device=Gf.device) - 2 * nb[..., :, None] * nb[..., None, :]   # (..,3,3)
    Gu = Gr[..., 0:3, :]
    Gu_m = M @ Gu @ M
    Gs = Gr[..., 3:6, :]
    Gs_m = (M[..., None, :, :] @ Gs[..., None]).squeeze(-1)
    return torch.cat([Gu_m, Gs_m], -2).reshape(sh)
