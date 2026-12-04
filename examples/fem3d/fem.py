"""3-D frequency-domain finite elements for Maxwell's equations: first-order Nedelec (Whitney) edge elements on
tetrahedra.

Equation (time factor e^{j w t}, k0 = w/c, Z0 = sqrt(mu0/eps0)):

    curl( mu_r^-1 curl E ) - k0^2 eps_r E = -j k0 Z0 J

Weak form for every edge basis function w_a (E = sum_b x_b w_b):

    sum_b [ S_ab - k0^2 M_ab + B_ab ] x_b = f_a
    S_ab = int (curl w_a) . mu_r^-1 (curl w_b) dV          (curl-curl, "stiffness")
    M_ab = int w_a . eps_r w_b dV                          (mass)
    B_ab = boundary / port terms (surface integrals over triangles, see below)

Whitney functions: on a tetrahedron with barycentric coordinates lambda_i (gradients G_i = grad lambda_i,
constant), the edge (i, j), i < j in GLOBAL node numbering, has
    w_ij = lambda_i G_j - lambda_j G_i ,   curl w_ij = 2 G_i x G_j ,   int_edge w_ij . t dl = 1.
Global orientation: every tetrahedron's nodes are sorted by global index, so each local edge (p, q), p < q,
points from the lower to the higher global node; no sign bookkeeping is needed.

Materials are diagonal tensors per tetrahedron (eps_r, mu_r: (T, 3) complex), which covers isotropic media and
the uniaxial PML. Exact integrals: int lambda_p lambda_q dV = V (1 + delta_pq) / 20, over a triangle
A (1 + delta_pq) / 12.

Everything is PyTorch (float64 / complex128), differentiable with respect to node coordinates and material
values; the sparse solve is a custom autograd function (`solve`) whose backward pass is the discrete adjoint
(complex-symmetric A: the adjoint solve reuses the forward factorisation).

Lean: proofs/FEM3D.lean mirrors `bary_grads`, `tet_curl`, `tet_stiffness`, `tet_mass`, `tri_grads`,
`tri_mass`; difftest.py checks them bit by bit.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from pardiso import Factor

C0 = 299792458.0
MU0 = 4e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0 * C0)
Z0 = MU0 * C0
DT = torch.float64
CT = torch.complex128

TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
TRI_EDGES = ((0, 1), (0, 2), (1, 2))
TET_FACES = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))      # = itertools.combinations order (basis.py)


# ------------------------------------------------------------------ element formulas (mirrored in Lean)
def cross(a, b):
    return torch.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def bary_grads(X):
    """X: (..., 4, 3) vertices -> (G (..., 4, 3) gradients of the barycentric coordinates, V (...) volume > 0).
    G_1 = (e2 x e3)/D, G_2 = (e3 x e1)/D, G_3 = (e1 x e2)/D, G_0 = -(G_1 + G_2 + G_3), e_k = X_k - X_0,
    D = e1 . (e2 x e3) = 6 V (signed)."""
    e1, e2, e3 = X[..., 1, :] - X[..., 0, :], X[..., 2, :] - X[..., 0, :], X[..., 3, :] - X[..., 0, :]
    c23, c31, c12 = cross(e2, e3), cross(e3, e1), cross(e1, e2)
    D = dot(e1, c23)
    g1, g2, g3 = c23 / D[..., None], c31 / D[..., None], c12 / D[..., None]
    g0 = -(g1 + g2 + g3)
    return torch.stack([g0, g1, g2, g3], -2), D.abs() / 6.0


def tet_curl(G):
    """(..., 4, 3) -> (..., 6, 3): curl w_pq = 2 G_p x G_q for the 6 local edges."""
    return torch.stack([2.0 * cross(G[..., p, :], G[..., q, :]) for p, q in TET_EDGES], -2)


def tet_stiffness(G, V, nu):
    """S_ab = V sum_c nu_c (curl w_a)_c (curl w_b)_c ; nu = mu_r^-1 diagonal (..., 3)."""
    C = tet_curl(G).to(nu.dtype)
    return V[..., None, None] * torch.einsum("...ac,...c,...bc->...ab", C, nu, C)


def _whitney_mass(G, meas, eps, edges, denom):
    """int w_a . eps w_b over a simplex with barycentric gradients G (..., n, 3) and measure meas; for edges
    a = (i, j), b = (k, l):  L_ik D_jl - L_il D_jk - L_jk D_il + L_jl D_ik, with D_pq = G_p . eps G_q and
    L_pq = meas (1 + delta_pq) / denom."""
    Gc = G.to(eps.dtype)
    D = torch.einsum("...pc,...c,...qc->...pq", Gc, eps, Gc)
    n = G.shape[-2]
    Lm = (torch.ones(n, n, dtype=DT, device=G.device) + torch.eye(n, dtype=DT, device=G.device)) / denom
    L = meas[..., None, None] * Lm
    i = torch.tensor([e[0] for e in edges], device=G.device)
    j = torch.tensor([e[1] for e in edges], device=G.device)
    Lx = lambda r, c: L[..., r[:, None], c[None, :]]                       # noqa: E731
    Dx = lambda r, c: D[..., r[:, None], c[None, :]]                       # noqa: E731
    return Lx(i, i) * Dx(j, j) - Lx(i, j) * Dx(j, i) - Lx(j, i) * Dx(i, j) + Lx(j, j) * Dx(i, i)


def tet_mass(G, V, eps):
    return _whitney_mass(G, V, eps, TET_EDGES, 20.0)


def tri_grads(X):
    """X: (..., 3, 3) triangle vertices -> (g (..., 3, 3) in-plane gradients of the barycentric coordinates,
    A (...) area, n (..., 3) unit normal (e1 x e2 direction)). g_1 = (n x e2)... written via the dual basis:
    g_1 = ((e2.e2) e1 - (e1.e2) e2)/det, g_2 = ((e1.e1) e2 - (e1.e2) e1)/det, g_0 = -(g_1 + g_2),
    det = (e1.e1)(e2.e2) - (e1.e2)^2 = (2A)^2."""
    e1, e2 = X[..., 1, :] - X[..., 0, :], X[..., 2, :] - X[..., 0, :]
    a11, a22, a12 = dot(e1, e1), dot(e2, e2), dot(e1, e2)
    det = a11 * a22 - a12 * a12
    g1 = (a22[..., None] * e1 - a12[..., None] * e2) / det[..., None]
    g2 = (a11[..., None] * e2 - a12[..., None] * e1) / det[..., None]
    g0 = -(g1 + g2)
    nrm = cross(e1, e2)
    A2 = torch.sqrt(dot(nrm, nrm))
    return torch.stack([g0, g1, g2], -2), 0.5 * A2, nrm / A2[..., None]


def tri_mass(g, A):
    """Tangential surface mass int_tri w_a . w_b dS of the 3 face edges (Whitney functions restricted to the face
    are the 2-D Whitney functions of the triangle)."""
    one = torch.ones(g.shape[:-2] + (3,), dtype=g.dtype, device=g.device)
    return _whitney_mass(g, A, one, TRI_EDGES, 12.0)


def lumped_q(g, A, u):
    """Lumped-port source/voltage vector on one triangle: q_a = int_tri w_a . u dS = A/3 (g_j - g_i) . u for the
    3 face edges (int lambda dS = A/3)."""
    return torch.stack([A / 3.0 * dot(g[..., j, :] - g[..., i, :], u) for i, j in TRI_EDGES], -1)


# ------------------------------------------------------------------ mesh topology
class Mesh:
    """Tetrahedral mesh with global edge numbering.

    nodes (N, 3) float; tets (T, 4) int (any order; sorted here); tet_tag (T,) int region tags;
    faces: dict name -> (F, 3) int boundary/interface triangles (any order; sorted here)."""

    def __init__(self, nodes, tets, tet_tag=None, faces=None):
        self.nodes = torch.as_tensor(np.asarray(nodes), dtype=DT)
        tets = np.sort(np.asarray(tets, dtype=np.int64), axis=1)
        self.tets = torch.as_tensor(tets)
        self.tet_tag = torch.as_tensor(np.zeros(len(tets), np.int64) if tet_tag is None else np.asarray(tet_tag))
        loc = np.array(TET_EDGES)
        pairs = tets[:, loc].reshape(-1, 2)                                     # (6T, 2), low -> high
        key = pairs[:, 0] * (len(nodes) + 1) + pairs[:, 1]
        ukey, inv = np.unique(key, return_inverse=True)
        self.edges = np.stack([ukey // (len(nodes) + 1), ukey % (len(nodes) + 1)], 1)    # (E, 2)
        self.tet_edges = torch.as_tensor(inv.reshape(-1, 6))
        self._key = ukey
        self.n_edges = len(ukey)
        self.faces = {k: np.sort(np.asarray(v, dtype=np.int64), axis=1) for k, v in (faces or {}).items()}

    # ---------------------------------------------------------- faces and degrees of freedom (order 1 or 2)
    def _build_faces(self):
        if hasattr(self, "_fkey"):
            return
        T = self.tets.numpy()
        n1 = len(self.nodes) + 1
        loc = np.array(TET_FACES)
        tri = T[:, loc].reshape(-1, 3)
        key = (tri[:, 0] * n1 + tri[:, 1]) * n1 + tri[:, 2]
        self._fkey, inv = np.unique(key, return_inverse=True)
        self.tet_faces = inv.reshape(-1, 4)
        self.n_faces = len(self._fkey)

    def face_index(self, tris):
        """Global face numbers of (n, 3) node triples; -1 where absent."""
        self._build_faces()
        tris = np.sort(np.asarray(tris, dtype=np.int64), axis=1)
        n1 = len(self.nodes) + 1
        key = (tris[:, 0] * n1 + tris[:, 1]) * n1 + tris[:, 2]
        pos = np.clip(np.searchsorted(self._fkey, key), 0, len(self._fkey) - 1)
        return np.where(self._fkey[pos] == key, pos, -1)

    def n_dofs(self, order):
        if order == 1:
            return self.n_edges
        self._build_faces()
        return 2 * self.n_edges + 2 * self.n_faces

    def tet_dofs(self, order):
        """(T, 6 | 20) global dof numbers in basis.vector_basis(4, order) order:
        [Whitney edges] [edge gradients: E + e] [faces: 2E + 2f, 2E + 2f + 1]."""
        te = self.tet_edges.numpy()
        if order == 1:
            return te
        self._build_faces()
        E = self.n_edges
        tf = self.tet_faces
        fd = np.stack([2 * E + 2 * tf, 2 * E + 2 * tf + 1], -1).reshape(len(te), 8)
        return np.concatenate([te, E + te, fd], 1)

    def tri_dofs(self, name, order):
        """(F, 3 | 8) global dofs of the triangles of face set `name` (basis.vector_basis(3, order) order)."""
        fe = self.face_edges(name)
        if order == 1:
            return fe
        E = self.n_edges
        f = self.face_index(self.faces[name])
        assert (f >= 0).all(), f"face set {name} has triangles that are not faces of the tetrahedra"
        return np.concatenate([fe, E + fe, np.stack([2 * E + 2 * f, 2 * E + 2 * f + 1], 1)], 1)

    def edge_index(self, pairs):
        """Global edge numbers of (n, 2) node pairs (low, high); -1 where absent."""
        pairs = np.sort(np.asarray(pairs, dtype=np.int64), axis=1)
        key = pairs[:, 0] * (len(self.nodes) + 1) + pairs[:, 1]
        pos = np.searchsorted(self._key, key)
        pos = np.clip(pos, 0, len(self._key) - 1)
        return np.where(self._key[pos] == key, pos, -1)

    def face_edges(self, name):
        F = self.faces[name]
        loc = np.array(TRI_EDGES)
        return self.edge_index(F[:, loc].reshape(-1, 2)).reshape(-1, 3)

    def edges_of(self, names):
        """Sorted unique global edges lying on the named face sets."""
        out = [self.face_edges(n).ravel() for n in names if n in self.faces and len(self.faces[n])]
        return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


# ------------------------------------------------------------------ assembly
def tet_matrices(mesh: Mesh, X, eps, nu, order=1):
    """(S, M) per tetrahedron: curl-curl with nu = 1/mu_r and mass with eps_r (frequency independent)."""
    G, V = bary_grads(X[mesh.tets])
    if order == 1:
        return tet_stiffness(G, V, nu), tet_mass(G, V, eps)
    import basis
    return basis.stiffness(G, V, nu, order), basis.mass(G, V, eps, order)


def assemble_tets(mesh: Mesh, X, eps, nu, k0, order=1):
    """Values (T, n, n) of S - k0^2 M per tetrahedron (complex), differentiable in X, eps, nu. Order 1 uses the
    Whitney formulas proved in Lean (tet_stiffness, tet_mass); order 2 the exact polynomial engine (basis.py)."""
    G, V = bary_grads(X[mesh.tets])
    if order == 1:
        return tet_stiffness(G, V, nu) - (k0 * k0) * tet_mass(G, V, eps)
    import basis
    return basis.stiffness(G, V, nu, order) - (k0 * k0) * basis.mass(G, V, eps, order)


def surface_mass_order(mesh: Mesh, X, name, order=1):
    """(F, n, n) tangential surface mass of face set `name` and its (F, n) global dofs."""
    F = torch.as_tensor(mesh.faces[name])
    g, A, _ = tri_grads(X[F])
    if order == 1:
        return tri_mass(g, A), mesh.tri_dofs(name, 1)
    import basis
    return basis.mass(g, A, torch.ones(g.shape[:-2] + (3,), dtype=DT), order), mesh.tri_dofs(name, order)


def surface_mass(mesh: Mesh, X, name):
    """(F, 3, 3) tangential surface mass of face set `name` and its (F, 3) global edges."""
    F = torch.as_tensor(mesh.faces[name])
    g, A, _ = tri_grads(X[F])
    return tri_mass(g, A), mesh.face_edges(name)


def to_sparse(n, idx, vals):
    """Scatter local matrices (K, m, m) with global indices (K, m) into an (n, n) scipy CSR matrix."""
    idx = np.asarray(idx)
    r = np.repeat(idx, idx.shape[1], axis=1).ravel()
    c = np.tile(idx, (1, idx.shape[1])).ravel()
    v = vals.detach().cpu().numpy().ravel()
    ok = (r >= 0) & (c >= 0)
    return sp.csr_matrix((v[ok], (r[ok], c[ok])), shape=(n, n))


# ------------------------------------------------------------------ differentiable solve
class _Solve(torch.autograd.Function):
    """x = A^-1 b for a complex-symmetric sparse A given by its COO values `vals` at (rows, cols).
    Backward (real loss L, PyTorch convention grad = dL/d conj(z)): with A^T = A,
        gb = A^-H gx = conj( A^-1 conj(gx) ),   gA_rc = -gb_r conj(x_c)."""

    @staticmethod
    def forward(ctx, vals, b, rows, cols, n, factor_box):
        A = sp.csr_matrix((vals.detach().cpu().numpy(), (rows, cols)), shape=(n, n))
        F = Factor(A)
        x = torch.as_tensor(F.solve(b.detach().cpu().numpy()), dtype=CT)
        factor_box.append(F)
        ctx.F, ctx.rows, ctx.cols = F, rows, cols
        ctx.save_for_backward(x)
        return x

    @staticmethod
    def backward(ctx, gx):
        (x,) = ctx.saved_tensors
        gb = torch.as_tensor(np.conj(ctx.F.solve(np.conj(gx.numpy()))), dtype=CT)
        gr, xc = gb[torch.as_tensor(ctx.rows)], x[torch.as_tensor(ctx.cols)]
        if gb.ndim == 1:
            gvals = -gr * xc.conj()
        else:
            gvals = -(gr * xc.conj()).sum(-1)
        return gvals, gb, None, None, None, None


def solve(vals, b, rows, cols, n, factor_box=None):
    return _Solve.apply(vals, b, rows, cols, n, [] if factor_box is None else factor_box)
