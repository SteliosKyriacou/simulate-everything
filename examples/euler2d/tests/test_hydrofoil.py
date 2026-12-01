"""Verification of the hydrofoil Euler solver. Each test executes a statement proved in
proofs/Euler2D.lean (named in the docstring) on the solver's real arrays, or checks the numerics
(Newton convergence, adjoint = tangent, lift vs. an independent panel method, d'Alembert)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from panel import hess_smith  # noqa: E402
from solver import DT, Config, Hydrofoil, baseline_params  # noqa: E402


@pytest.fixture(scope="module")
def small():
    cfg = Config(ni=40, nj=16, d_wall=0.02, tol=1e-13)
    h = Hydrofoil(cfg)
    p = baseline_params(cfg)
    Q, z, info = h.solve(p)
    return h, p, Q, z, info


def test_newton_converges(small):
    h, p, Q, z, info = small
    assert info.converged and info.residual_history[-1] < 1e-13
    assert info.iterations < 30


def test_jacobian_colouring_exact(small):
    """The coloured sparse Jacobian equals the dense AD Jacobian (stencil declaration is complete)."""
    h, p, Q, z, _ = small
    assert h.jac.dense_check(lambda q: h.residual(q, p, z), Q) < 1e-12


def test_mesh_valid_and_gcl(small):
    """Lean: closed_normals_sum_zero (every cell is a closed polygon: outward normals sum to 0)."""
    h, p, *_ = small
    vol, S_xi, S_eta, _ = h.metrics(p)
    assert bool((vol > 0).all())
    closure = torch.roll(S_xi, -1, 0) - S_xi + S_eta[:, 1:] - S_eta[:, :-1]
    assert float(closure.abs().max()) < 1e-12


def test_freestream_exact(small):
    """Lean: freestream_exact — uniform flow has zero residual in every interior cell."""
    h, p, *_ = small
    Q = h.initial(p)
    z = torch.zeros(1, dtype=DT)
    R = h.residual(Q, p, z)
    assert float(R[:, 2:-2].abs().max()) < 1e-13


def test_conservation_identity(small):
    """Lean: residual_conservation — sum of all cell residuals = sum(far-field flux - wall flux)."""
    h, p, Q, z, _ = small
    Qr = Q + 0.01 * torch.randn_like(Q)
    R = h.residual(Qr, p, z)
    _, F_eta = h.face_fluxes(Qr, p, z)
    lhs = R.sum((0, 1))
    rhs = (F_eta[:, -1] - F_eta[:, 0]).sum(0)
    assert float((lhs - rhs).abs().max()) < 1e-12


def test_numflux_consistent_and_wall(small):
    """Lean: numFlux_consistent (uniform state -> physical flux), wall_no_penetration."""
    h, p, *_ = small
    q = torch.tensor([0.3, 0.8, -0.2], dtype=DT)
    Q = q.expand(h.cfg.ni, h.cfg.nj, 3).clone()
    F_xi, F_eta = h.face_fluxes(Q, p, torch.zeros(1, dtype=DT))
    _, S_xi, S_eta, _ = h.metrics(p)
    assert float((F_xi - h._flux(Q, S_xi)).abs().max()) < 1e-14
    assert float((F_eta[:, 1:-1] - h._flux(Q[:, 1:], S_eta[:, 1:-1])).abs().max()) < 1e-14
    assert float(F_eta[:, 0, 0].abs().max()) == 0.0


def test_uniform_pressure_zero_force(small):
    """Lean: uniform_pressure_zero_force — constant pressure gives zero lift, drag and moment force."""
    h, p, *_ = small
    Q = torch.zeros(h.cfg.ni, h.cfg.nj, 3, dtype=DT)
    Q[..., 0] = 0.7
    o = h.outputs(Q, p)
    assert abs(float(o["CL"])) < 1e-13 and abs(float(o["CD"])) < 1e-13


def test_foil_edges_fixed():
    """Lean: foil_edges_fixed — LE (0,0) and TE (1,0) do not move for any design."""
    cfg = Config(ni=40, nj=16, d_wall=0.02)
    h = Hydrofoil(cfg)
    p = baseline_params(cfg)
    g = torch.Generator().manual_seed(1)
    for _ in range(3):
        q = {**p, "y_upper": p["y_upper"] + 0.02 * torch.randn(5, generator=g, dtype=DT),
             "y_lower": p["y_lower"] + 0.02 * torch.randn(5, generator=g, dtype=DT)}
        xs = h.surface(q)
        assert torch.allclose(xs[0], torch.tensor([1.0, 0.0], dtype=DT), atol=1e-15)
        assert torch.allclose(xs[cfg.ni // 2], torch.tensor([0.0, 0.0], dtype=DT), atol=1e-15)


def test_adjoint_equals_tangent(small):
    """Lean: adjoint_eq_tangent — reverse (adjoint) and forward (tangent) gradients agree."""
    h, p, Q, z, _ = small
    _, ga, info = h.gradients(Q, z, p, ("CL", "CD"))
    gt = h.tangent(Q, z, p, ("CL", "CD"))
    for o in ("CL", "CD"):
        assert info["adjoint_relative_residual"][o] < 1e-10
        for k in ("y_upper", "y_lower", "alpha_deg"):
            assert torch.allclose(ga[o][k], gt[o][k], rtol=1e-9, atol=1e-12), (o, k)


def test_adjoint_vs_finite_differences(small):
    """Every gradient component vs. central finite differences (converged to 1e-13)."""
    h, p, Q, z, _ = small
    _, g, _ = h.gradients(Q, z, p, ("CL", "CD"))
    eps = 1e-5
    for k in ("y_upper", "y_lower", "alpha_deg"):
        n = p[k].numel()
        for i in range(n):
            vals = []
            for s in (1, -1):
                pk = p[k].clone().reshape(-1)
                pk[i] += s * eps
                q = {**p, k: pk.reshape(p[k].shape)}
                Q2, z2, _ = h.solve(q, Q0=Q, z0=z)
                vals.append(h.outputs(Q2, q, z2))
            for o in ("CL", "CD"):
                fd = float(vals[0][o] - vals[1][o]) / (2 * eps)
                ad = float(g[o][k].reshape(-1)[i])
                assert abs(fd - ad) <= 1e-6 * max(1.0, abs(ad)), (o, k, i, fd, ad)


def test_symmetric_foil_dalembert():
    """Symmetric section at zero incidence: zero lift by symmetry, ~zero drag (d'Alembert)."""
    cfg = Config(ni=80, nj=24, baseline="naca0012", d_wall=0.008)
    h = Hydrofoil(cfg)
    p = baseline_params(cfg, 0.0)
    Q, z, info = h.solve(p)
    o = h.outputs(Q, p, z)
    assert info.converged
    assert abs(float(o["CL"])) < 1e-10
    assert abs(float(o["CD"])) < 1e-3


def test_lift_matches_panel_method():
    """Inviscid lift vs. an independent Hess–Smith panel method on the same Bézier geometry."""
    cfg = Config(ni=80, nj=24, d_wall=0.008)
    h = Hydrofoil(cfg)
    p = baseline_params(cfg, 4.0)
    Q, z, _ = h.solve(p)
    cl = float(h.outputs(Q, p, z)["CL"])
    xs = Hydrofoil(Config(ni=600, nj=12)).surface(p).numpy()
    pts = np.vstack([xs, xs[:1]])[::-1]
    cl_panel = hess_smith(pts[:, 0], pts[:, 1], 4.0)[0]
    assert abs(cl - cl_panel) / cl_panel < 0.05, (cl, cl_panel)
    # Kutta–Joukowski closure of the far field: Gamma = CL / 2
    assert abs(float(z[0]) - cl / 2) < 1e-10
