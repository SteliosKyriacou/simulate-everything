"""Element-level verification: barycentric gradients, Whitney moments, de Rham exactness, symmetry and positivity
of the element matrices, order-1 / order-2 consistency, triangle quadrature."""
import math

import numpy as np
import pytest
import torch

import basis
import fem

rng = np.random.default_rng(1)


def rand_tets(n=20):
    return torch.tensor(rng.normal(size=(n, 4, 3)))


def test_bary_dual_and_sum():
    X = rand_tets()
    G, V = fem.bary_grads(X)
    E = X[:, 1:] - X[:, :1]                                     # edge vectors from vertex 0
    dual = torch.einsum("tkc,tmc->tkm", G[:, 1:], E)
    assert torch.allclose(dual, torch.eye(3, dtype=torch.float64).expand_as(dual), atol=1e-12)
    assert G.sum(1).abs().max() < 1e-12
    vol = torch.det(E).abs() / 6
    assert torch.allclose(V, vol)


def test_whitney_tangential_moments():
    """int_edge w_a . t dl = delta_ab (5-point Gauss on each edge)."""
    X = rand_tets(5)
    G, _ = fem.bary_grads(X)
    gp, gw = np.polynomial.legendre.leggauss(5)
    gp, gw = 0.5 * (gp + 1), 0.5 * gw
    for t in range(5):
        M = np.zeros((6, 6))
        for b, (p, q) in enumerate(fem.TET_EDGES):
            for s, w in zip(gp, gw):
                lam = np.zeros(4)
                lam[p], lam[q] = 1 - s, s
                for a, (i, j) in enumerate(fem.TET_EDGES):
                    wa = lam[i] * G[t, j].numpy() - lam[j] * G[t, i].numpy()
                    M[a, b] += w * wa @ (X[t, q] - X[t, p]).numpy()
        assert np.allclose(M, np.eye(6), atol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_curl_of_gradients_is_zero(order):
    X = rand_tets()
    G, V = fem.bary_grads(X)
    nu = torch.tensor(rng.uniform(0.5, 2, (20, 3)))
    K = basis.stiffness(G, V, nu, order)
    D = torch.tensor(basis.grad_scalar_as_vector(4, order))
    assert (K @ D).abs().max() < 1e-12 * K.abs().max()
    # null space of the curl-curl matrix = discrete gradients (dimension n_scalar - 1)
    ev = torch.linalg.eigvalsh(K)
    assert int((ev < 1e-10 * ev[:, -1:]).sum(1).min()) == D.shape[1] - 1


@pytest.mark.parametrize("order", [1, 2])
def test_mass_spd_and_symmetric(order):
    X = rand_tets()
    G, V = fem.bary_grads(X)
    eps = torch.tensor(rng.uniform(1, 5, (20, 3)))
    M = basis.mass(G, V, eps, order)
    assert (M - M.transpose(1, 2)).abs().max() < 1e-15 * M.abs().max()
    assert torch.linalg.eigvalsh(M).min() > 0


def test_mass_against_quadrature():
    """Exact monomial integrals vs a degree-6 Grundmann-Moeller-like sample: Monte-Carlo free check with a
    high-order Stroud rule built from the triangle rule (tensor collapse) on one tetrahedron."""
    X = rand_tets(1)
    G, V = fem.bary_grads(X)
    eps = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    M = basis.mass(G, V, eps, 2)[0].numpy()
    # Duffy collapse of [0,1]^3 with Gauss-Legendre (exact for the degree-4 integrands)
    gp, gw = np.polynomial.legendre.leggauss(6)
    gp, gw = 0.5 * (gp + 1), 0.5 * gw
    Q = np.zeros_like(M)
    for u, wu in zip(gp, gw):
        for v, wv in zip(gp, gw):
            for w, ww in zip(gp, gw):
                l1 = u
                l2 = (1 - u) * v
                l3 = (1 - u) * (1 - v) * w
                lam = np.array([1 - l1 - l2 - l3, l1, l2, l3])
                jac = (1 - u) ** 2 * (1 - v) * 6 * float(V)
                Wb = basis.evaluate(G[0], lam[None], 2)[0].numpy()          # (n, 3)
                Q += wu * wv * ww * jac * (Wb * eps[0].numpy()) @ Wb.T
    assert np.allclose(M, Q, rtol=1e-11, atol=1e-13 * abs(M).max())


def test_order2_contains_whitney():
    X = rand_tets()
    G, V = fem.bary_grads(X)
    eps = torch.tensor(rng.uniform(1, 5, (20, 3)))
    nu = torch.tensor(rng.uniform(1, 5, (20, 3)))
    M1, K1 = fem.tet_mass(G, V, eps), fem.tet_stiffness(G, V, nu)
    assert (basis.mass(G, V, eps, 2)[:, :6, :6] - M1).abs().max() < 1e-13 * M1.abs().max()
    assert (basis.stiffness(G, V, nu, 2)[:, :6, :6] - K1).abs().max() < 1e-13 * K1.abs().max()


def test_triangle_rule_exact_degree4():
    for a in range(5):
        for b in range(5 - a):
            c = 4 - a - b if a + b <= 4 else 0
            q = sum(w * p[0] ** a * p[1] ** b * p[2] ** c for p, w in zip(basis.TRI_Q_PTS, basis.TRI_Q_W))
            exact = 2 * math.factorial(a) * math.factorial(b) * math.factorial(c) / math.factorial(a + b + c + 2)
            assert abs(q - exact) < 1e-12
