"""Method of manufactured solutions for the full RANS + SST discretisation (rans.py).

Smooth analytic fields q*(x) (all 7 variables, k and omega included) on a smoothly distorted curvilinear box.
The forcing S = div(F_conv(q*) - F_visc(q*, grad q*)) - Source_SST(q*, grad q*, d) is computed by automatic
differentiation of the SAME pointwise functions the solver uses (euler_flux, viscous_flux, sst_cell,
sst_source), so it is the exact continuous residual of the discretised model. The discrete problem
R_h(Q) = V S(x_c) is solved by the Newton-Krylov solver with Dirichlet ghost cells (exact state, gradient and
coefficients at the reflected ghost centres); the error |Q - q*(x_c)| must fall like h^2 (mean flow,
2nd-order MUSCL) and at least like h (k, omega: first-order convection).
"""
from __future__ import annotations

import math

import torch

from rans import DIRI, DT, NV, RANS, SST, Flow, Numerics, Topology, cons, sst_cell, sst_source, sutherland, \
    viscous_flux, euler_flux

FLOW = Flow(mach=0.5, alpha_deg=0.0, re_per_length=500.0, T_inf=288.0)
K0, W0 = 0.02, 20.0


def exact_W(x):
    """Primitive (rho, u, v, w, p, k, omega) at points x (..., 3)."""
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    pi = math.pi
    r = 1.0 + 0.1 * torch.sin(pi * X) * torch.cos(0.5 * pi * Y) + 0.05 * torch.cos(pi * Z)
    u = 0.8 + 0.15 * torch.sin(0.5 * pi * Y) * torch.cos(pi * Z) + 0.05 * X
    v = 0.1 * torch.cos(pi * X) * torch.sin(pi * Z)
    w = 0.08 * torch.sin(pi * Y) + 0.05 * torch.cos(pi * X * Z)
    p = FLOW.p_inf * (1.0 + 0.08 * torch.cos(pi * X) * torch.sin(0.5 * pi * Y) + 0.04 * Z)
    k = K0 * (1.5 + 0.5 * torch.sin(pi * X + 0.3) * torch.cos(pi * Y * Z))
    om = W0 * (1.5 + 0.5 * torch.cos(0.7 * pi * X) * torch.sin(pi * Y + 0.5 * pi * Z))
    return torch.stack([r, u, v, w, p, k, om], -1)


def exact_d(x):
    return 0.5 + 0.3 * x[..., 1] + 0.1 * x[..., 0] ** 2


def _fields(x, rans):
    """Exact W, its gradients (6 scalars x 3) and SST coefficients at x (requires_grad x)."""
    W = exact_W(x)
    th = W[..., 4] / W[..., 0]
    phis = torch.stack([W[..., 1], W[..., 2], W[..., 3], th, W[..., 5], W[..., 6]], -1)
    grads = torch.stack([torch.autograd.grad(phis[..., c].sum(), x, create_graph=True)[0] for c in range(6)], -2)
    return W, grads


def dirichlet_factory(rans):
    cache = {}

    def diri(xg):
        key = (xg.data_ptr(), tuple(xg.shape))
        if key in cache:
            return cache[key]
        x = xg.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            W, gr = _fields(x, rans)
            mu = sutherland(W[..., 4] / W[..., 0], rans.flow)
            mut, F1, sk, sw, _ = sst_cell(W, gr[..., 0:3, :], gr[..., 4, :], gr[..., 5, :], exact_d(x), mu,
                                          rans.flow, rans.sst, rans.num)
        coef = torch.stack([mu, mut, sk, sw], -1)
        cache[key] = (W.detach(), gr.reshape(*gr.shape[:-2], 18).detach(), coef.detach())
        return cache[key]
    return diri


def mms_source(x, rans):
    """S(x) = div(F_conv - F_visc) - Source (7 comps) at points x (N, 3)."""
    x = x.detach().clone().requires_grad_(True)
    flow, g = rans.flow, rans.flow.gamma
    W, gr = _fields(x, rans)
    Gu, Gt, Gk, Gw = gr[..., 0:3, :], gr[..., 3, :], gr[..., 4, :], gr[..., 5, :]
    d = exact_d(x)
    mu = sutherland(W[..., 4] / W[..., 0], flow)
    mut, F1, sk, sw, aux = sst_cell(W, Gu, Gk, Gw, d, mu, flow, rans.sst, rans.num)
    src = sst_source(W, F1, mut, aux, rans.sst, rans.num)
    div = 0
    eye = torch.eye(3, dtype=DT, device=x.device)
    for a in range(3):
        Sa = eye[a].expand_as(x)
        F = euler_flux(W, Sa, g) - viscous_flux(W[..., 1:4], Gu, Gt, Gk, Gw, mu, mut, sk, sw, Sa, flow)
        div = div + torch.stack([torch.autograd.grad(F[..., c].sum(), x, retain_graph=True)[0][..., a]
                                 for c in range(NV)], -1)
    return (div - src).detach()


def box_mesh(n, amp=0.04, device="cuda"):
    s = torch.linspace(0, 1, n + 1, dtype=DT, device=device)
    xi, eta, ze = torch.meshgrid(s, s, s, indexing="ij")
    tp = 2 * math.pi
    X = xi + amp * torch.sin(tp * xi) * torch.sin(tp * eta) * torch.sin(math.pi * ze)
    Y = eta + amp * torch.sin(tp * eta) * torch.sin(tp * ze) * torch.sin(math.pi * xi)
    Z = ze + amp * torch.sin(tp * ze) * torch.sin(tp * xi) * torch.sin(math.pi * eta)
    return torch.stack([X, Y, Z], -1)


def build(n, num: Numerics | None = None, device="cuda"):
    topo = Topology(ni=n, nj=n, nk=n, periodic_i=False, j_lo=torch.full((n, n), DIRI, dtype=torch.long, device=device),
                    i_lo=DIRI, i_hi=DIRI, j_hi=DIRI, k_lo=DIRI, k_hi=DIRI)
    rans = RANS(topo, FLOW, SST(), num or Numerics(), device=device)
    rans.dirichlet = dirichlet_factory(rans)
    X = box_mesh(n, device=device)
    from rans import metrics
    G0 = metrics(X, topo)
    G = rans.geometry(X, exact_d(G0["xc"]))
    xc = G["xc"]
    rans.forcing = G["vol"][..., None] * mms_source(xc.reshape(-1, 3), rans).reshape(*xc.shape[:3], NV)
    Qe = cons(exact_W(xc), FLOW.gamma)
    with torch.no_grad():
        rans.residual(Qe, G)                       # fills the Dirichlet ghost cache outside any AD transform
    return rans, G, Qe
