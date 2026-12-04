"""Hierarchical Nedelec (first kind) edge-element bases of order 1 and 2 on tetrahedra and triangles, written as
polynomials in the barycentric coordinates, with exact element matrices.

A vector basis function is a sum of terms  c * lambda^alpha * grad(lambda_m)  (alpha: exponent vector).
  order 1 (Whitney, 6 per tet / 3 per triangle):  w_ij = l_i G_j - l_j G_i
  order 2 adds (20 per tet / 8 per triangle; Nedelec first kind of degree 2, "second-order mixed" as in HFSS):
    edge gradients  g_ij = grad(l_i l_j) = l_i G_j + l_j G_i                          (1 per edge)
    face functions  f1 = l_i w_jk,  f2 = l_j w_ik   for each face (i < j < k)          (2 per face)
With the nodes of every simplex sorted by global index these functions are globally consistent (tangentially
continuous): edge and face functions are defined from the global node order only.

Exact integrals: int_tet l^a dV = 6 V a! / (|a| + 3)!, int_tri l^a dA = 2 A a! / (|a| + 2)!  (a! = prod a_i!).
Element matrices are contractions of fixed weight tensors (computed once here, in exact rational arithmetic
converted to float) with the per-element Gram matrices of the gradients:
  mass       M_ab = meas * sum_{m,n} Wm[a,b,m,n] * (G_m . eps G_n)
  stiffness  K_ab = meas * sum_{p,q} Wk[a,b,p,q] * ((G x G)_p . nu (G x G)_q),  p = (k, m) pairs
so they are exact for affine simplices and differentiable in the vertex coordinates (torch einsum).

Scalar hierarchical Lagrange bases (for the longitudinal field of the port eigenproblem): order 1 = l_i,
order 2 adds l_i l_j per edge; their gradients lie exactly in the vector space (grad l_i = combination of Whitney
functions, grad(l_i l_j) = g_ij).
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import factorial

import numpy as np
import torch

DT = torch.float64


def _e(n, *idx):
    a = [0] * n
    for i in idx:
        a[i] += 1
    return tuple(a)


@lru_cache(None)
def vector_basis(nv: int, order: int):
    """List of basis functions; each a list of (coef, alpha, m). nv = 4 (tet) or 3 (triangle).
    Ordering: [order-1 edge functions] + [order-2 edge gradients] + [face functions (2 per face)]."""
    edges = list(combinations(range(nv), 2))
    B = [[(1, _e(nv, i), j), (-1, _e(nv, j), i)] for i, j in edges]
    if order >= 2:
        B += [[(1, _e(nv, i), j), (1, _e(nv, j), i)] for i, j in edges]
        for i, j, k in combinations(range(nv), 3):
            B.append([(1, _e(nv, i, j), k), (-1, _e(nv, i, k), j)])     # l_i w_jk
            B.append([(1, _e(nv, j, i), k), (-1, _e(nv, j, k), i)])     # l_j w_ik
    return B


@lru_cache(None)
def scalar_basis(nv: int, order: int):
    """Hierarchical Lagrange: [l_i] + (order 2) [l_i l_j per edge]; each a list of (coef, alpha)."""
    B = [[(1, _e(nv, i))] for i in range(nv)]
    if order >= 2:
        B += [[(1, _e(nv, i, j))] for i, j in combinations(range(nv), 2)]
    return B


def n_local(nv, order):
    return len(vector_basis(nv, order))


def _int_mono(alpha, dim):
    """int over the reference-normalised simplex: (dim! meas) alpha! / (|alpha| + dim)! divided by meas."""
    num = factorial(dim)
    for a in alpha:
        num *= factorial(a)
    return Fraction(num, factorial(sum(alpha) + dim))


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


@lru_cache(None)
def mass_weights(nv: int, order: int):
    B = vector_basis(nv, order)
    n, dim = len(B), nv - 1
    W = np.zeros((n, n, nv, nv))
    for a, fa in enumerate(B):
        for b, fb in enumerate(B):
            for ca, al, m in fa:
                for cb, be, k in fb:
                    W[a, b, m, k] += float(ca * cb * _int_mono(_add(al, be), dim))
    return W


def _curl_terms(f, nv):
    """curl(c l^alpha G_m) = c sum_k alpha_k l^(alpha - e_k) (G_k x G_m): list of (coef, alpha', k, m)."""
    out = []
    for c, al, m in f:
        for k in range(nv):
            if al[k] and k != m:
                a2 = list(al)
                a2[k] -= 1
                out.append((c * al[k], tuple(a2), k, m))
    return out


@lru_cache(None)
def stiffness_weights(nv: int, order: int):
    """Weights over ordered pairs p = (k, m) (index k * nv + m)."""
    B = vector_basis(nv, order)
    n, dim = len(B), nv - 1
    W = np.zeros((n, n, nv * nv, nv * nv))
    for a, fa in enumerate(B):
        ta = _curl_terms(fa, nv)
        for b, fb in enumerate(B):
            for ca, al, k, m in ta:
                for cb, be, l, q in _curl_terms(fb, nv):
                    W[a, b, k * nv + m, l * nv + q] += float(ca * cb * _int_mono(_add(al, be), dim))
    return W


@lru_cache(None)
def scalar_mass_weights(nv: int, order: int):
    B = scalar_basis(nv, order)
    n, dim = len(B), nv - 1
    W = np.zeros((n, n))
    for a, fa in enumerate(B):
        for b, fb in enumerate(B):
            for ca, al in fa:
                for cb, be in fb:
                    W[a, b] += float(ca * cb * _int_mono(_add(al, be), dim))
    return W


@lru_cache(None)
def grad_scalar_as_vector(nv: int, order: int):
    """Coefficients D (n_vector x n_scalar): grad(scalar basis j) = sum_a D[a, j] (vector basis a), exact."""
    V = vector_basis(nv, order)
    S = scalar_basis(nv, order)
    edges = list(combinations(range(nv), 2))
    D = np.zeros((len(V), len(S)))
    for e, (i, j) in enumerate(edges):              # grad l_v = sum_{edges (i,j)} (d_vj - d_vi) w_ij
        D[e, j] += 1.0
        D[e, i] -= 1.0
    if order >= 2:
        for e in range(len(edges)):
            D[len(edges) + e, nv + e] = 1.0          # grad(l_i l_j) = g_ij
    return D


@lru_cache(None)
def grad_scalar_mass_weights(nv: int, order: int):
    """int (vector basis a) . eps grad(scalar b): weights over (m, n) like mass_weights (via grad as vector)."""
    W = mass_weights(nv, order)
    D = grad_scalar_as_vector(nv, order)
    return np.einsum("acmn,cb->abmn", W, D)


@lru_cache(None)
def moment_weights(nv: int, order: int):
    """int (vector basis a) dV / meas as sum_m Wq[a, m] G_m (for lumped-port vectors int w . u)."""
    B = vector_basis(nv, order)
    W = np.zeros((len(B), nv))
    for a, f in enumerate(B):
        for c, al, m in f:
            W[a, m] += float(c * _int_mono(al, nv - 1))
    return W


# ------------------------------------------------------------------ element matrices (torch)
# The entries are evaluated in exactly the operation order of the Lean definitions (proofs/FEM3D.lean: mass2,
# stiff2, moment2), so that the differential test compares the same floating-point computation, also on badly
# shaped elements where a different summation order would round differently:
#   mass   meas * ((U00 + U01) + (U10 + U11)),          U_st = (c_s c_t I) * gramD(G, eps, m_s, m_t)
#   stiff  meas * (S_0 + S_1),  S_s = fold_k ( (T_sk0 + T_sk1) ),  T_skt = fold_l (c c a a I) * crossDot
# with fold = ((((0 + f0) + f1) + f2) + f3) and gramD / crossDot written component by component.

def _icast_int(c):
    return float(c)


def _coef_mass(nv, order):
    """C[a, b, s, t] = float(c_s c_t) * float(I(alpha_s + alpha_t)) and the gradient indices m[a, s]."""
    B = vector_basis(nv, order)
    n, dim = len(B), nv - 1
    C = np.zeros((n, n, 2, 2))
    M = np.zeros((n, 2), dtype=np.int64)
    for a, fa in enumerate(B):
        for s, (ca, al, m) in enumerate(fa):
            M[a, s] = m
            for b, fb in enumerate(B):
                for t, (cb, be, _) in enumerate(fb):
                    I = _int_mono(_add(al, be), dim)
                    C[a, b, s, t] = _icast_int(ca * cb) * (float(I.numerator) / float(I.denominator))
    return C, M


def _coef_stiff(nv, order):
    """C[a, b, s, k, t, l] = float(c_s alpha_s[k] c_t alpha_t[l]) * float(I(alpha_s - e_k + alpha_t - e_l))."""
    B = vector_basis(nv, order)
    n, dim = len(B), nv - 1
    C = np.zeros((n, n, 2, nv, 2, nv))
    for a, fa in enumerate(B):
        for s, (ca, al, _) in enumerate(fa):
            for k in range(nv):
                a1 = list(al)
                a1[k] = max(a1[k] - 1, 0)                     # Nat subtraction, as in Lean (subα)
                for b, fb in enumerate(B):
                    for t, (cb, be, _) in enumerate(fb):
                        for l in range(nv):
                            b1 = list(be)
                            b1[l] = max(b1[l] - 1, 0)
                            I = _int_mono(_add(tuple(a1), tuple(b1)), dim)
                            C[a, b, s, k, t, l] = _icast_int(ca * al[k] * cb * be[l]) * \
                                (float(I.numerator) / float(I.denominator))
    return C


_CACHE = {}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


def _gramD(G, eps):
    """D[..., p, q] = ((Gp.x eps.x) Gq.x + (Gp.y eps.y) Gq.y) + (Gp.z eps.z) Gq.z  (Lean gramD)."""
    dt = torch.promote_types(G.dtype, eps.dtype)
    Gc, eps = G.to(dt), eps.to(dt)
    e = eps[..., None, None, :]
    a, b = Gc[..., :, None, :], Gc[..., None, :, :]
    return (a[..., 0] * e[..., 0]) * b[..., 0] + (a[..., 1] * e[..., 1]) * b[..., 1] + (a[..., 2] * e[..., 2]) * b[..., 2]


def _fold(x, dim):
    """((((0 + x0) + x1) + x2) + ...) along `dim` (Lean sumF)."""
    acc = torch.zeros_like(x.select(dim, 0))
    for i in range(x.shape[dim]):
        acc = acc + x.select(dim, i)
    return acc


def mass(G, meas, eps, order, chunk=4096):
    """G (..., nv, 3), meas (...), eps (..., 3) diagonal -> (..., n, n), exact Lean order (mass2)."""
    nv = G.shape[-2]
    C, M = _cached(("m", nv, order), lambda: _coef_mass(nv, order))
    n = C.shape[0]
    lead = G.shape[:-2]
    Gf = G.reshape(-1, nv, 3)
    ef = eps.reshape(-1, 3) if eps.dim() > 1 else eps.expand(Gf.shape[0], 3)
    mf = meas.reshape(-1)
    dtype = torch.promote_types(ef.dtype, Gf.dtype)
    Ct = torch.as_tensor(C, dtype=DT, device=G.device).to(dtype)
    Mi = torch.as_tensor(M, device=G.device)
    rows = Mi[:, None, :, None].expand(n, n, 2, 2)              # m_s of a
    cols = Mi[None, :, None, :].expand(n, n, 2, 2)              # m_t of b
    out = []
    for c0 in range(0, Gf.shape[0], chunk):
        D = _gramD(Gf[c0:c0 + chunk], ef[c0:c0 + chunk])       # (c, nv, nv)
        U = Ct * D[:, rows, cols]                               # (c, n, n, 2, 2)
        S = (U[..., 0, 0] + U[..., 0, 1]) + (U[..., 1, 0] + U[..., 1, 1])
        out.append(mf[c0:c0 + chunk].to(dtype)[:, None, None] * S)
    return torch.cat(out).reshape(*lead, n, n)


def _crossdot(G, nu):
    """P[..., k*nv+m, l*nv+n] = ((cx nu.x) cx' + (cy nu.y) cy') + (cz nu.z) cz', c = G_k x G_m (Lean crossDot)."""
    nv = G.shape[-2]
    a = G[..., :, None, :].expand(*G.shape[:-2], nv, nv, 3)
    b = G[..., None, :, :].expand(*G.shape[:-2], nv, nv, 3)
    c = torch.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1).reshape(*G.shape[:-2], nv * nv, 3)
    dt = torch.promote_types(c.dtype, nu.dtype)
    c, nu = c.to(dt), nu.to(dt)
    e = nu[..., None, None, :]
    x, y = c[..., :, None, :], c[..., None, :, :]
    return (x[..., 0] * e[..., 0]) * y[..., 0] + (x[..., 1] * e[..., 1]) * y[..., 1] + (x[..., 2] * e[..., 2]) * y[..., 2]


def stiffness(G, meas, nu, order, chunk=512):
    """Curl-curl matrix in the exact Lean order (stiff2)."""
    nv = G.shape[-2]
    C = _cached(("k", nv, order), lambda: _coef_stiff(nv, order))
    _, M = _cached(("m", nv, order), lambda: _coef_mass(nv, order))
    n = C.shape[0]
    lead = G.shape[:-2]
    Gf = G.reshape(-1, nv, 3)
    nf = nu.reshape(-1, 3) if nu.dim() > 1 else nu.expand(Gf.shape[0], 3)
    mf = meas.reshape(-1)
    dtype = torch.promote_types(nf.dtype, Gf.dtype)
    Ct = torch.as_tensor(C, dtype=DT, device=G.device).to(dtype)
    Mi = torch.as_tensor(M, device=G.device)
    k = torch.arange(nv, device=G.device)
    # row index into P: k * nv + m_s(a); column: l * nv + m_t(b)
    ridx = (k[None, None, None, :, None, None] * nv + Mi[:, None, :, None, None, None]).expand(n, n, 2, nv, 2, nv)
    cidx = (k[None, None, None, None, None, :] * nv + Mi[None, :, None, None, :, None]).expand(n, n, 2, nv, 2, nv)
    out = []
    for c0 in range(0, Gf.shape[0], chunk):
        P = _crossdot(Gf[c0:c0 + chunk].to(dtype) if dtype.is_complex else Gf[c0:c0 + chunk], nf[c0:c0 + chunk])
        U = Ct * P[:, ridx, cidx]                               # (c, n, n, 2, nv, 2, nv)
        T = _fold(U, -1)                                        # fold over l
        T = T[..., 0] + T[..., 1]                               # t
        T = _fold(T, -1)                                        # fold over k
        S = T[..., 0] + T[..., 1]                               # s
        out.append(mf[c0:c0 + chunk].to(dtype)[:, None, None] * S)
    return torch.cat(out).reshape(*lead, n, n)


def curl_normal(G, nrm):
    """Triangles: (G_k x G_m) . n for all ordered pairs -> (..., 9)."""
    return (cross_pairs(G) * nrm[..., None, :]).sum(-1)


def cross_pairs(G):
    nv = G.shape[-2]
    a = G[..., :, None, :].expand(*G.shape[:-2], nv, nv, 3)
    b = G[..., None, :, :].expand(*G.shape[:-2], nv, nv, 3)
    c = torch.linalg.cross(a, b)
    return c.reshape(*G.shape[:-2], nv * nv, 3)


def stiffness_2d(G, meas, nrm, nu, order):
    """int nu curl_n(w_a) curl_n(w_b) on triangles (scalar curl normal to the face); nu (...) scalar. Used by the
    port eigenproblem (modes.py); its accuracy is checked through the port tests, not the differential test."""
    c = curl_normal(G, nrm).to(nu.dtype)
    P = c[..., :, None] * c[..., None, :] * nu[..., None, None]
    W = torch.as_tensor(stiffness_weights(3, order), dtype=DT, device=G.device).to(P.dtype)
    return meas.to(P.dtype)[..., None, None] * torch.einsum("abpq,...pq->...ab", W, P)


def moments(G, meas, u, order):
    """int w_a . u dS for a constant vector u, exact Lean order (moment2): meas * (U_0 + U_1),
    U_s = (c_s I(alpha_s)) * ((G_m.x u.x + G_m.y u.y) + G_m.z u.z)."""
    nv = G.shape[-2]
    B = vector_basis(nv, order)
    out = []
    for f in B:
        acc = None
        for c, al, m in f:
            I = _int_mono(al, nv - 1)
            coef = _icast_int(c) * (float(I.numerator) / float(I.denominator))
            g = G[..., m, :]
            term = coef * ((g[..., 0] * u[0] + g[..., 1] * u[1]) + g[..., 2] * u[2])
            acc = term if acc is None else acc + term
        out.append(meas * acc)
    return torch.stack(out, -1)


def evaluate(G, lam, order):
    """Vector basis values at points given by barycentric coordinates lam (nq, nv): (..., nq, n, 3)."""
    nv = G.shape[-2]
    B = vector_basis(nv, order)
    lam = torch.as_tensor(np.asarray(lam, float), dtype=DT)
    cols = []
    for f in B:
        v = 0.0
        for c, al, m in f:
            mono = torch.ones(lam.shape[0], dtype=DT)
            for k, p in enumerate(al):
                if p:
                    mono = mono * lam[:, k] ** p
            v = v + c * mono[:, None] * G[..., None, m, :]
        cols.append(v)
    return torch.stack(cols, -2)


# 6-point degree-4 rule on the triangle (Dunavant 1985): barycentric points and weights (sum 1)
TRI_Q_PTS = np.array([[0.108103018168070, 0.445948490915965, 0.445948490915965],
                      [0.445948490915965, 0.108103018168070, 0.445948490915965],
                      [0.445948490915965, 0.445948490915965, 0.108103018168070],
                      [0.816847572980459, 0.091576213509771, 0.091576213509771],
                      [0.091576213509771, 0.816847572980459, 0.091576213509771],
                      [0.091576213509771, 0.091576213509771, 0.816847572980459]])
TRI_Q_W = np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)
