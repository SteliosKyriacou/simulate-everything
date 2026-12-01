"""Verification of the RANS-SST discretisation, geometry and preconditioner (no flow solve needed).
Each test executes a statement proved in proofs/RANS3D.lean (named in the docstring) on the solver's real
arrays, or checks a numerical property (MMS truncation order, exact Jacobian blocks)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.func import jvp

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from mesh import MeshConfig, WingMesh, baseline_params, point_triangle_distance, section_fit, wall_distance  # noqa
from mesh import ROOT_CHORD, SEMISPAN, TIP_CHORD, LE_SWEEP  # noqa
from nurbs import bspline_basis, clamped_knots, nurbs_surface  # noqa
from rans import (DT, NV, RANS, SLIT, WALL, Flow, Numerics, SST, cons, euler_flux, metrics, prim, quad_vector,  # noqa
                  roe_flux, smax, smin, sabs, spos, viscous_flux, _diff)
from solver import MGPreconditioner, LinePreconditioner, coarsen_blocks, shift  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SMALL = MeshConfig(ni=28, nj=16, nkw=8, ncap=2, nslit=6, d_wall=2e-4)


@pytest.fixture(scope="module")
def wing():
    m = WingMesh(SMALL, DEV)
    p = baseline_params(SMALL)
    X = m.nodes(p["cp"], p["weights"])
    G0 = metrics(X, m.topo)
    d = wall_distance(G0["xc"], m.wall_triangles(X))
    flow = Flow(mach=0.5, re_per_length=1e6 / 0.64607)
    r = RANS(m.topo, flow, device=DEV)
    G = r.geometry(X, d)
    return m, p, X, r, G


# ---------------------------------------------------------------- NURBS (Lean: section 1)
def test_bspline_partition_of_unity():
    """Lean: coxDeBoor_partition, bsp_zero_partition — clamped B-spline basis sums to one on [0, 1]."""
    for n, p in [(25, 3), (5, 3), (8, 2)]:
        t = clamped_knots(n, p, np.sort(np.random.default_rng(0).uniform(0, 1, n - p - 1)))
        N = bspline_basis(t, p, np.linspace(0, 1, 501))
        assert np.abs(N.sum(1) - 1).max() < 1e-13
        assert (N >= -1e-15).all()


def test_nurbs_partition_convex_hull_and_derivatives():
    """Lean: ratBasis_sum, ratBasis_nonneg, nurbs_mem_convexHull, nurbs_ctrl_hasFDerivAt, nurbs_weight_hasDerivAt."""
    rng = np.random.default_rng(1)
    tu, tv = clamped_knots(7, 3), clamped_knots(5, 2)
    Nu = torch.tensor(bspline_basis(tu, 3, rng.uniform(0, 1, 9)), dtype=DT)
    Mv = torch.tensor(bspline_basis(tv, 2, rng.uniform(0, 1, 4)), dtype=DT)
    P = torch.tensor(rng.normal(size=(7, 5, 3)), dtype=DT, requires_grad=True)
    w = torch.tensor(rng.uniform(0.5, 2.0, (7, 5)), dtype=DT, requires_grad=True)
    S = nurbs_surface(Nu, Mv, P, w)
    Rb = torch.einsum("ai,bj,ij->abij", Nu, Mv, w) / torch.einsum("ai,bj,ij->ab", Nu, Mv, w)[..., None, None]
    assert float((Rb.sum((-1, -2)) - 1).abs().max()) < 1e-13 and float(Rb.min()) >= 0
    assert float((torch.einsum("abij,ijc->abc", Rb, P) - S).abs().max()) < 1e-12
    # dS/dP_ij = R_ij (identity in the coordinate)
    gP = torch.autograd.grad(S[3, 2, 1], P, retain_graph=True)[0]
    assert float((gP[..., 1] - Rb[3, 2]).abs().max()) < 1e-13 and float(gP[..., [0, 2]].abs().max()) == 0
    # dS/dw_ij = N_i M_j (P_ij - S) / W
    gw = torch.autograd.grad(S[3, 2, 0], w)[0]
    Wd = torch.einsum("i,j,ij->", Nu[3], Mv[2], w)
    ref = Nu[3][:, None] * Mv[2][None, :] * (P[..., 0] - S[3, 2, 0]) / Wd
    assert float((gw - ref).abs().max()) < 1e-13


def test_section_fit_and_planform():
    """NURBS baseline reproduces the ONERA D section (AGARD AR-138) and the M6 planform."""
    _, _, err = section_fit()
    assert err < 2e-4                                        # chord-normalised max deviation
    cfg = MeshConfig()
    p = baseline_params(cfg)
    m = WingMesh(MeshConfig(ni=168, nj=8, nkw=8, ncap=2, nslit=2), DEV)
    S = m.surface(p["cp"], p["weights"])
    root, tip = S[:, 0], S[:, -1]
    assert abs(float(root[:, 0].max() - root[:, 0].min()) - ROOT_CHORD) < 2e-4
    assert abs(float(tip[:, 0].max() - tip[:, 0].min()) - TIP_CHORD) < 2e-4
    assert abs(float(tip[:, 1].mean()) - SEMISPAN) < 1e-12 and float(root[:, 1].abs().max()) == 0.0
    assert abs(float(tip[:, 0].min()) - SEMISPAN * math.tan(LE_SWEEP)) < 2e-4
    t_root = float(root[:, 2].max() - root[:, 2].min()) / ROOT_CHORD
    assert abs(t_root - 0.0979) < 2e-3                       # 9.8 % thick


# ---------------------------------------------------------------- geometry (Lean: section 2)
def test_quad_vector_loop():
    """Lean: quad_vector_loop — 0.5 (c-a)x(d-b) = 0.5 (a x b + b x c + c x d + d x a)."""
    a, b, c, d = torch.randn(4, 100, 3, dtype=DT)
    lhs = quad_vector(a, b, c, d)
    X = torch.linalg.cross
    rhs = 0.5 * (X(a, b, dim=-1) + X(b, c, dim=-1) + X(c, d, dim=-1) + X(d, a, dim=-1))
    assert float((lhs - rhs).abs().max()) < 1e-14


def test_mesh_valid_gcl_and_slit(wing):
    """Lean: hex_gcl (every cell closes), slit_cancels hypothesis (slit faces are exact mirror pairs)."""
    m, p, X, r, G = wing
    assert bool((G["vol"] > 0).all())
    Si, Sj, Sk = G["S"]
    clos = torch.roll(Si, -1, 0) - Si + Sj[:, 1:] - Sj[:, :-1] + Sk[:, :, 1:] - Sk[:, :, :-1]
    assert float(clos.abs().max()) < 1e-13 * float(Si.abs().max())
    nw = SMALL.nkw + SMALL.ncap
    S0 = Sj[:, 0, nw:]
    assert float((S0 + S0[m.mirror_cell]).abs().max()) < 1e-14 * float(S0.abs().max())
    assert set(m.topo.j_lo[:, nw:].unique().tolist()) == {SLIT} and set(m.topo.j_lo[:, :nw].unique().tolist()) == {WALL}


def test_wall_distance_exact():
    """Point-triangle distance = brute-force sampling of the triangle (upper bound) and >= plane distance."""
    torch.manual_seed(0)
    tri = torch.randn(1, 3, 3, dtype=DT)
    p = torch.randn(200, 3, dtype=DT) * 2
    d = point_triangle_distance(p, tri.expand(200, 3, 3))
    u = torch.rand(20000, 2, dtype=DT)
    u = torch.where((u.sum(1) > 1)[:, None], 1 - u, u)
    pts = tri[0, 0] + u[:, :1] * (tri[0, 1] - tri[0, 0]) + u[:, 1:] * (tri[0, 2] - tri[0, 0])
    brute = torch.cdist(p, pts).min(1).values
    assert bool((d <= brute + 1e-12).all()) and float((brute - d).max()) < 0.05


# ---------------------------------------------------------------- fluxes (Lean: section 3)
def _rand_W(n, flow):
    g = torch.Generator().manual_seed(3)
    W = torch.empty(n, NV, dtype=DT)
    W[:, 0] = 0.5 + torch.rand(n, generator=g, dtype=DT)
    W[:, 1:4] = torch.randn(n, 3, generator=g, dtype=DT)
    W[:, 4] = flow.p_inf * (0.5 + torch.rand(n, generator=g, dtype=DT))
    W[:, 5] = 1e-3 * torch.rand(n, generator=g, dtype=DT)
    W[:, 6] = 10 + 100 * torch.rand(n, generator=g, dtype=DT)
    return W


def test_roe_consistent_and_conservative():
    """Lean: roe_consistent, roe_conservative, turb_flux_conservative."""
    flow, num = Flow(), Numerics()
    WL, WR = _rand_W(500, flow), _rand_W(500, flow).flip(0)
    S = torch.randn(500, 3, dtype=DT)
    F = roe_flux(WL, WR, S, flow.gamma, num)
    Fs = roe_flux(WR, WL, -S, flow.gamma, num)
    assert float((F + Fs).abs().max()) < 1e-12 * float(F.abs().max())
    Fe = roe_flux(WL, WL, S, flow.gamma, num)
    assert float((Fe - euler_flux(WL, S, flow.gamma)).abs().max()) < 1e-12 * float(Fe.abs().max())


def test_freestream_preserved(wing):
    """Lean: freestream_cell, muscl_consistent — uniform flow has zero mean-flow residual away from the wall;
    the k, omega residuals are exactly the free-stream decay V beta* omega k, V beta2 omega^2 (F1 = 0)."""
    m, p, X, r, G = wing
    flow, c = r.flow, SST()
    Q = cons(r.Winf.expand(*G["vol"].shape, NV).clone(), flow.gamma)
    R = r.residual(Q, G)
    ref = float((G["S"][0].norm(dim=-1)).max())
    assert float(R[:, 3:, :, :5].abs().max()) < 1e-12 * ref
    k, w = flow.k_inf(), flow.w_inf()
    V = G["vol"][:, 3:]
    assert float(((R[:, 3:, :, 5] - V * c.beta_star * w * k) / (V * c.beta_star * w * k)).abs().max()) < 1e-5
    _, parts = r.residual(Q, G, return_parts=True)
    F1 = parts["F1"][:, 3:]
    bet = F1 * c.beta1 + (1 - F1) * c.beta2                  # blended (F1 > 0 only close to the wall)
    assert float(((R[:, 3:, :, 6] - V * bet * w * w) / (V * bet * w * w)).abs().max()) < 1e-5


def test_conservation_identity(wing):
    """Lean: structured_conservation3 + slit_cancels — sum of all cell residuals = boundary fluxes - sum V src
    (interior and slit fluxes cancel exactly)."""
    m, p, X, r, G = wing
    Q = r.initial_state(G)
    Q = Q * (1 + 0.02 * torch.randn_like(Q))
    R, parts = r.residual(Q, G, return_parts=True)
    Fi, Fj, Fk = parts["faces"]
    bnd = (Fj[:, -1] - torch.where((m.topo.j_lo == SLIT)[..., None], torch.zeros_like(Fj[:, 0]), Fj[:, 0])).sum((0, 1)) \
        + (Fk[:, :, -1] - Fk[:, :, 0]).sum((0, 1))
    total = R.sum((0, 1, 2))
    src = (G["vol"][..., None] * parts["src"]).sum((0, 1, 2))
    scale = float(Fj.abs().sum((0, 1, 2)).max())
    assert float((total - (bnd - src)).abs().max()) < 1e-12 * scale
    nw = SMALL.nkw + SMALL.ncap
    slit = Fj[:, 0, nw:]
    assert float((slit + slit[m.mirror_cell]).abs().max()) < 1e-12 * float(slit.abs().max())


def test_wall_flux_exact(wing):
    """Lean: wall_flux_no_mass, wall_flux_no_energy (adiabatic no-slip wall: no mass, no energy flux)."""
    m, p, X, r, G = wing
    Q = r.initial_state(G) * (1 + 0.02 * torch.randn(*G["vol"].shape, NV, dtype=DT, device=DEV))
    _, parts = r.residual(Q, G, return_parts=True)
    Fw = parts["faces"][1][:, 0][m.topo.j_lo == WALL]
    assert float(Fw[:, 0].abs().max()) == 0.0 and float(Fw[:, 4].abs().max()) == 0.0
    # (k, omega carry a diffusive wall flux: k_w = 0 and omega_w are Dirichlet values; convection is zero)


# ---------------------------------------------------------------- viscous, SST switches (Lean: 5, 6)
def test_viscous_dissipation_and_switches():
    """Lean: viscous_dissipation_nonneg, smax_ge_*, smin_le_*, smax_sub_max_le, spos_pos, sabs_ge_abs."""
    G = torch.randn(1000, 3, 3, dtype=DT)
    tau = G + G.transpose(-1, -2) - (2 / 3) * torch.diagonal(G, dim1=-2, dim2=-1).sum(-1)[:, None, None] * torch.eye(3, dtype=DT)
    assert float((tau * G).sum((-1, -2)).min()) >= -1e-14
    a = torch.exp(torch.randn(1000, dtype=DT) * 5)
    b = torch.exp(torch.randn(1000, dtype=DT) * 5)
    mx, mn = smax(a, b, 1e-2), smin(a, b, 1e-2)
    assert bool((mx >= torch.maximum(a, b)).all()) and bool((mn <= torch.minimum(a, b)).all())
    assert float(((mx - torch.maximum(a, b)) / torch.minimum(a, b)).max()) <= 1e-2 / 2 + 1e-12
    x = torch.randn(1000, dtype=DT)
    assert bool((spos(x, 1e-6) > 0).all()) and bool((sabs(x, 1e-3) >= x.abs()).all())


# ---------------------------------------------------------------- MMS (consistency / order)
def test_mms_truncation_order():
    """Truncation error of the exact manufactured solution: order >= 1.9 (mean flow), >= 0.9 (k, omega)."""
    import mms
    taus = []
    for n in (8, 16):
        r, G, Qe = mms.build(n, Numerics(turb_diff_psi=None), device=DEV)
        with torch.no_grad():
            R = r.residual(Qe, G) / G["vol"][..., None]
        q = n // 4
        taus.append(R[q:-q, q:-q, q:-q].abs().mean((0, 1, 2)))
    order = torch.log2(taus[0] / taus[1])
    assert float(order[:5].min()) > 1.9, order
    assert float(order[5:].min()) > 0.9, order


# ---------------------------------------------------------------- preconditioner
def test_preconditioner_blocks_exact_and_multigrid(wing):
    """The 49-JVP colour probing recovers the first-order Jacobian exactly; Galerkin coarse operators are
    exact (R A P); the transposed V-cycle is the exact transpose."""
    m, p, X, r, G = wing
    Q = r.initial_state(G)
    P = LinePreconditioner(r, Q, G, cfl=10.0, dtype=torch.float64)
    fz = r.frozen_coefficients(Q, G)
    v = torch.randn_like(Q)
    _, Jv = jvp(lambda q: r.residual(q, G, low_order=True, frozen=fz), (Q,), (v,))
    vv = v[..., None]
    Jb = (P.B[0] @ vv)[..., 0] + P._offline(v) + (P.B[4] @ shift(vv, 1, -1, False))[..., 0] \
        + (P.B[3] @ shift(vv, 1, 1, False))[..., 0]                     # incl. slit-mirror blocks
    assert float((Jb - Jv).abs().max()) < 1e-12 * float(Jv.abs().max())
    M = MGPreconditioner(r, Q, G, cfl=10.0, dtype=torch.float64)
    L0, L1 = M.levels[0], M.levels[1]
    ec = torch.randn(*L1.B[0].shape[0:3], NV, 1, dtype=DT, device=DEV)
    lhs = L1.matvec(ec)
    rhs = M._restrict(L0.matvec(M._prolong(ec, L1.flags)), L1.flags)
    assert float((lhs - rhs).abs().max()) < 1e-12 * float(rhs.abs().max())
    w = torch.randn_like(Q)
    M.apply_T(w)                                              # builds the transposed hierarchy
    a = (w[..., None] * L0.matvec(v[..., None])).sum()
    b = (M.levelsT[0].matvec(w[..., None]) * v[..., None]).sum()
    assert abs(float(a - b)) < 1e-12 * abs(float(a))          # adjoint hierarchy operator = exact A^T
