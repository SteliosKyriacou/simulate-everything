"""Case producer for the Lean <-> solver differential test (`simulate check` runs it).

Every expected value is computed by the solver's OWN functions (nurbs.py, mesh.py, rans.py, wing.py) on the
CPU; nothing here re-implements a formula. The inputs only feed those functions. Lean recomputes the outputs
with the definitions proved in proofs/RANS3D.lean, and `simulate check` compares the two bit pattern by bit
pattern (tolerance 1e-12, scaled, for summation-order differences of torch reductions / einsum / libm).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_everything.difftest import emit  # noqa: E402
from mesh import MAC, NU_SEC, S_REF, X_REF, MeshConfig, WingMesh, baseline_params  # noqa: E402
from nurbs import bspline_basis, clamped_knots, nurbs_surface  # noqa: E402
from rans import (DT, FAR, SLIT, SYM, WALL, Flow, Numerics, SST, Topology, cons, metrics, muscl, prim,  # noqa: E402
                  quad_vector, roe_flux, sabs, smax, smin, spos, sst_cell, sst_source, sutherland, viscous_flux)
from wing import WingConfig, WingSim  # noqa: E402

DEV = "cpu"
rng = np.random.default_rng(20261201)
T = lambda x: torch.as_tensor(np.asarray(x, dtype=float), dtype=DT)  # noqa: E731
L = lambda x: np.asarray(x, dtype=float).reshape(-1).tolist()  # noqa: E731


def prim_state(n=1):
    """Random physical primitive states (rho, u, v, w, p, k, omega)."""
    W = np.empty((n, 7))
    W[:, 0] = rng.uniform(0.3, 2.0, n)
    W[:, 1:4] = rng.normal(size=(n, 3)) * rng.choice([0.1, 0.5, 1.5], (n, 1))
    W[:, 4] = rng.uniform(0.3, 3.0, n)
    W[:, 5] = 10.0 ** rng.uniform(-9, -2, n)
    W[:, 6] = 10.0 ** rng.uniform(0, 6, n)
    return W


# 1. Cox-de Boor basis: clamped knot vectors (uniform and random interior), degrees 1-3, random u, knots, u = 1
for _ in range(60):
    p = int(rng.integers(1, 4))
    n = int(rng.integers(p + 1, 12))
    interior = None if rng.random() < 0.3 else np.sort(rng.uniform(0, 1, n - p - 1))
    t = clamped_knots(n, p, interior)
    for u in [*rng.uniform(0, 1, 4), *t[p:p + 2], 1.0]:
        emit("bspline", [len(t), p, *t, u], bspline_basis(t, p, [u])[0])

# 2. NURBS surface point: random nets and weights, basis rows from bspline_basis
for _ in range(80):
    nu, nv = int(rng.integers(4, 9)), int(rng.integers(3, 6))
    tu, tv = clamped_knots(nu, 3), clamped_knots(nv, 2)
    Nu = T(bspline_basis(tu, 3, rng.uniform(0, 1, 1)))
    Mv = T(bspline_basis(tv, 2, rng.uniform(0, 1, 1)))
    P, w = T(rng.normal(size=(nu, nv, 3))), T(rng.uniform(0.3, 3.0, (nu, nv)))
    S = nurbs_surface(Nu, Mv, P, w)[0, 0]
    emit("nurbs", [nu, nv, *L(Nu), *L(Mv), *L(P), *L(w)], L(S))

# 3. the wing surface of the solver's mesh (closed TE, root row on y = 0), baseline and perturbed designs
for cfg in (MeshConfig(ni=28, nj=8, nkw=8, ncap=2, nslit=4), MeshConfig(ni=40, nj=8, nkw=6, ncap=1, nslit=3, nv=4)):
    m = WingMesh(cfg, DEV)
    p0 = baseline_params(cfg)
    for trial in range(3):
        cp = p0["cp"] + (0 if trial == 0 else rng.normal(size=p0["cp"].shape) * 0.01)
        w = p0["weights"] * (1 if trial == 0 else rng.uniform(0.7, 1.4, p0["weights"].shape))
        with torch.no_grad():
            Sw = m.surface(cp, w)
        for i in range(0, cfg.ni, 3):
            for k in range(0, cfg.nkw + 1, 2):
                emit("wingsurf", [len(m.tu), *m.tu, len(m.tv), *m.tv, m.u[i], m.v[k], cfg.nv, *L(cp), *L(w)],
                     L(Sw[i, k]))

# 4. quad area vectors
for _ in range(200):
    q = rng.normal(size=(4, 3)) * rng.choice([1e-3, 1, 30])
    emit("quadvec", L(q), L(quad_vector(*(T(x) for x in q))))

# 5. hexahedral metrics of whole blocks (periodic and not), random curvilinear nodes and the wing mesh
blocks = []
for per in (False, True):
    for ni, nj, nk in ((2, 2, 2), (3, 2, 4), (4, 3, 2)):
        nI = ni if per else ni + 1
        g = np.stack(np.meshgrid(np.arange(nI), np.arange(nj + 1), np.arange(nk + 1), indexing="ij"), -1) * 1.0
        X = g + rng.normal(size=g.shape) * 0.15 + rng.normal(size=3) * 5
        blocks.append((X, Topology(ni=ni, nj=nj, nk=nk, periodic_i=per, j_lo=torch.full((ni, nk), FAR))))
mc = MeshConfig(ni=8, nj=3, nkw=2, ncap=1, nslit=2, d_wall=1e-3)
mw = WingMesh(mc, DEV)
pw = baseline_params(mc)
with torch.no_grad():
    blocks.append((mw.nodes(pw["cp"], pw["weights"]).numpy(), mw.topo))
for X, topo in blocks:
    G = metrics(T(X), topo)
    out = [*L(G["S"][0]), *L(G["S"][1]), *L(G["S"][2]), *L(G["vol"]), *L(G["xc"])]
    emit("metrics", [topo.ni, topo.nj, topo.nk, float(topo.periodic_i), *L(X)], out)

# 6. state conversions and Sutherland viscosity
for _ in range(200):
    g = rng.uniform(1.1, 1.67)
    W = T(prim_state())
    Q = cons(W, g)
    emit("cons", [g, *L(W)], L(Q))
    Qr = Q + T(rng.normal(size=7) * 0.01)
    emit("prim", [g, *L(Qr)], L(prim(Qr, g)))
    fl = Flow(mach=rng.uniform(0.1, 2.0), T_inf=rng.uniform(200, 400), re_per_length=10 ** rng.uniform(4, 8),
              gamma=g)
    th = rng.uniform(0.2, 3.0) / (g * fl.mach ** 2)
    emit("sutherland", [th, g, fl.mach, fl.T_inf, fl.re_per_length], L(sutherland(T([th]), fl)))

# 7. Roe flux (mean flow + k, omega): random states and faces, equal states, near-sonic normal velocity
for c in range(400):
    WL, WR = prim_state(), prim_state()
    if c % 10 == 0:
        WR = WL.copy()
    S = rng.normal(size=3) * rng.choice([1e-4, 1.0, 20.0])
    if c % 7 == 0:   # |u.n| close to c: the entropy fix is active
        n = S / np.linalg.norm(S)
        WL[0, 1:4] = n * np.sqrt(1.4 * WL[0, 4] / WL[0, 0]) * rng.uniform(0.95, 1.05)
    g = float(rng.choice([1.4, rng.uniform(1.1, 1.67)]))
    num = Numerics(ef_acoustic=rng.uniform(0.01, 0.2), ef_contact=10 ** rng.uniform(-4, -1))
    F = roe_flux(T(WL), T(WR), T(S[None]), g, num)[0]
    emit("roe", [*L(WL), *L(WR), *L(S), g, num.ef_acoustic, num.ef_contact], L(F))

# 8. MUSCL / van Albada: every component of random stencils (smooth, oscillating, uniform)
for c in range(150):
    W4 = prim_state(4)
    if c % 5 == 0:
        W4[:] = W4[0]
    if c % 5 == 1:
        W4[1:] = W4[0] * (1 + 1e-3 * np.arange(1, 4))[:, None]
    num = Numerics(lim_eps=rng.uniform(0.01, 0.2))
    ref2 = W4.mean(0) ** 2 * rng.uniform(0.5, 2)
    fL, fR = muscl(*(T(W4[i]) for i in range(4)), T(ref2), num)
    for q in range(7):
        emit("muscl", [num.lim_eps, ref2[q], *W4[:, q]], [float(fL[q]), float(fR[q])])

# 9. viscous flux
for _ in range(300):
    fl = Flow(gamma=rng.uniform(1.2, 1.67), pr=rng.uniform(0.5, 1.0), prt=rng.uniform(0.7, 1.0))
    uf = rng.normal(size=3)
    Gu, Gt, Gk, Gw = (rng.normal(size=s) * rng.choice([1, 100]) for s in ((3, 3), 3, 3, 3))
    mu, mut = 10 ** rng.uniform(-7, -4), 10 ** rng.uniform(-8, -2)
    sigk, sigw = rng.uniform(0.5, 1.0), rng.uniform(0.5, 1.0)
    S = rng.normal(size=3) * rng.choice([1e-4, 1.0])
    F = viscous_flux(T(uf[None]), T(Gu[None]), T(Gt[None]), T(Gk[None]), T(Gw[None]), T([mu]), T([mut]),
                     T([sigk]), T([sigw]), T(S[None]), fl)[0]
    emit("viscous", [*uf, *L(Gu), *Gt, *Gk, *Gw, mu, mut, sigk, sigw, *S, fl.gamma, fl.pr, fl.prt], L(F))

# 10. smooth max / min / positive part / |.|: both branches, arguments of very different magnitude
for _ in range(400):
    rel = 10 ** rng.uniform(-4, -1)
    a, b = (rng.choice([-1, 1]) * 10 ** rng.uniform(-8, 4) for _ in range(2))
    x, e = rng.normal() * 10 ** rng.uniform(-6, 2), 10 ** rng.uniform(-12, 0)
    ta, tb, tx = T([a]), T([b]), T([x])
    emit("smooth", [rel, a, b, x, e],
         [float(smax(ta, tb, rel)), float(smin(ta, tb, rel)), float(spos(tx, e)), float(sabs(tx, e))])

# 11. SST cell quantities and sources (turbulent and laminar), near-wall to free-stream conditions
c = SST()
consts = [c.a1, c.beta_star, c.beta1, c.beta2, c.sigk1, c.sigk2, c.sigw1, c.sigw2, c.gam1, c.gam2, c.plim, c.cdmin]
for n in range(400):
    fl = Flow(mach=rng.uniform(0.2, 0.9), re_per_length=10 ** rng.uniform(5, 8), laminar=bool(n % 9 == 0))
    num = Numerics(smooth=10 ** rng.uniform(-3, -1), k_floor=10 ** rng.uniform(-14, -10),
                   w_floor_rel=10 ** rng.uniform(-4, -2))
    W = prim_state()
    d = 10 ** rng.uniform(-6, 0)
    mu = fl.mu_inf * rng.uniform(0.8, 1.2)
    Gu = rng.normal(size=(3, 3)) * 10 ** rng.uniform(-1, 5)
    Gk = rng.normal(size=3) * W[0, 5] / d * rng.uniform(0, 1)
    Gw = rng.normal(size=3) * W[0, 6] / d * rng.uniform(0, 1)
    mut, F1, sigk, sigw, aux = sst_cell(T(W), T(Gu[None]), T(Gk[None]), T(Gw[None]), T([d]), T([mu]), fl, c, num)
    src = sst_source(T(W), F1, mut, aux, c, num)[0]
    out = [mut, F1, sigk, sigw, *aux[:5]]
    emit("sst", [*consts, num.smooth, num.k_floor, num.w_floor_rel, fl.w_coef, fl.mach, fl.re_per_length,
                 float(fl.laminar), *L(W)[:1], W[0, 5], W[0, 6], d, mu, *L(Gu), *Gk, *Gw],
         [*(float(v) for v in out), float(src[5]), float(src[6])])

# 12. force coefficients from the wall-face fluxes of the solver's residual (check mesh, random states)
for alpha in (3.06, -2.0, 7.5):
    sim = WingSim(WingConfig(mesh=MeshConfig(ni=28, nj=12, nkw=8, ncap=2, nslit=6, d_wall=1e-4, r_far=6.0),
                             flow=Flow(mach=0.5, alpha_deg=alpha, re_per_length=1e6 / 0.64607), device=DEV,
                             verbose=False))
    p = sim.tensors(baseline_params(sim.cfg.mesh))
    with torch.no_grad():
        G = sim.geometry(p)
        for trial in range(2):
            Q = sim.rans.initial_state(G)
            Q = Q * (1 + 0.05 * T(rng.normal(size=Q.shape)))
            _, parts = sim.rans.residual(Q, G, return_parts=True)
            o = sim.outputs(Q, G)
            Fj0 = parts["faces"][1][:, 0]
            wall = (sim.rans.topo.j_lo == WALL).to(DT)
            S, pw, xf = G["S"][1][:, 0], parts["W"][:, 0, :, 4], G["xf"][1][:, 0]
            faces = torch.cat([wall[..., None], Fj0[..., 1:4], S, pw[..., None], xf], -1).reshape(-1, 11)
            emit("forces", [faces.shape[0], alpha, S_REF, MAC, X_REF, *L(faces)],
                 [float(o[k]) for k in ("CL", "CD", "CM", "CD_p", "CL_p", "CD_f")])
