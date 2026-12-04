"""Port modes on a planar port face, in the face's own edge-element basis (order 1 or 2, basis.py) plus the
hierarchical Lagrange basis for the longitudinal field.

A mode supplies, on the port's dofs, the coefficient vectors of
    e  = transverse electric field pattern
    h  = j beta e_t + grad_t e_z                       (so that n x curl E = -(a - b) h at the port plane)
and its propagation constant beta (propagating: beta > 0; evanescent: beta = -j alpha).
The port enters the 3-D system through c = Mt h and N = e^T Mt h (problem.py, NOTES.md "Wave ports"); the mode
power is P = N / (j k0 Z0) (= N / Z_TE for TE modes).

RectMode       analytic TE_mn of a rectangular waveguide, L2-projected on the port space (Mt e = int w . e_an)
EigenMode      numerical: 2-D vector eigenproblem on the port triangles (Lee, Sun, Cendes 1991 / Jin ch. 8):
               with e_z = j beta phi,
                   [S - k0^2 T_eps   0] [e  ]          [T_nu        G_nu           ] [e  ]
                   [0                0] [phi] = -b^2   [G_nu^T   L_nu - k0^2 P_eps ] [phi]
               S = int nu curl_n w curl_n w, T_x = int x w . w, G = int nu w . grad phi, L = int nu grad phi .
               grad phi, P = int eps phi phi; grad phi = D phi exactly (basis.grad_scalar_as_vector), so
               h = j beta (e + D phi). Dofs on PEC and on the port's perimeter are fixed to 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

import basis
import fem
from fem import CT, DT


def beta_branch(b2):
    """sqrt with propagating beta > 0, evanescent beta = -j alpha."""
    b = np.sqrt(complex(b2))
    if b.real < 0 or (abs(b.real) < 1e-14 * abs(b) and b.imag > 0):
        b = -b
    return b


def _scatter(loc_r, loc_c, vals, shape):
    r = np.repeat(loc_r, loc_c.shape[1], 1).ravel()
    c = np.tile(loc_c, (1, loc_r.shape[1])).ravel()
    return sp.csr_matrix((np.asarray(vals).ravel(), (r, c)), shape=shape)


def port_mass_sparse(port):
    Mt = port["Mt"].detach().numpy()
    n = len(port["dofs"])
    return _scatter(port["loc"], port["loc"], Mt, (n, n)).tocsc()


@dataclass
class RectMode:
    """TE_mn of a rectangular waveguide port: corner o, unit axes ux (width a), uy (height b).
    e = ux (n pi/b) cos(m pi x/a) sin(n pi y/b) - uy (m pi/a) sin(m pi x/a) cos(n pi y/b)."""
    o: tuple
    ux: tuple
    uy: tuple
    a: float
    b: float
    m: int = 1
    n: int = 0
    eps_r: complex = 1.0
    mu_r: complex = 1.0

    def field(self, P):
        d = np.asarray(P) - np.asarray(self.o)
        x, y = d @ np.asarray(self.ux), d @ np.asarray(self.uy)
        ex = (self.n * np.pi / self.b) * np.cos(self.m * np.pi * x / self.a) * np.sin(self.n * np.pi * y / self.b)
        ey = -(self.m * np.pi / self.a) * np.sin(self.m * np.pi * x / self.a) * np.cos(self.n * np.pi * y / self.b)
        return ex[..., None] * np.asarray(self.ux) + ey[..., None] * np.asarray(self.uy)

    def solve(self, problem, X, port, k0):
        m, o = problem.mesh, problem.order
        F = torch.as_tensor(m.faces[port["face"]])
        Xd = X.detach()
        g, A, _ = fem.tri_grads(Xd[F])
        P = torch.einsum("qk,fkc->fqc", torch.as_tensor(basis.TRI_Q_PTS, dtype=DT), Xd[F]).numpy()
        ev = self.field(P)                                                  # (F, q, 3)
        Wb = basis.evaluate(g, basis.TRI_Q_PTS, o).numpy()                   # (F, q, n, 3)
        bl = np.einsum("q,f,fqnc,fqc->fn", basis.TRI_Q_W, A.numpy(), Wb, ev)
        b = np.zeros(len(port["dofs"]))
        np.add.at(b, port["loc"], bl)
        e = spla.spsolve(port_mass_sparse(port), b)
        kc2 = (self.m * np.pi / self.a) ** 2 + (self.n * np.pi / self.b) ** 2
        beta = beta_branch(k0 * k0 * self.eps_r * self.mu_r - kc2)
        e = torch.as_tensor(e, dtype=CT)
        return [(e, 1j * beta * e, beta)]


@dataclass
class EigenMode:
    """The n_modes modes with the largest beta^2 of the port face (quasi-TEM microstrip mode first).
    ref = (p0, p1): integration line (as in HFSS) fixing the polarity: the first mode is signed so that the
    line integral of e from p0 to p1, estimated from the edge moments near the segment, is positive."""
    n_modes: int = 1
    ref: tuple | None = None

    def solve(self, problem, X, port, k0):
        m, o = problem.mesh, problem.order
        E, N = m.n_edges, len(m.nodes)
        F = m.faces[port["face"]]
        dofs, loc = port["dofs"], port["loc"]
        Xd = X.detach()
        g, A, nrm = fem.tri_grads(Xd[torch.as_tensor(F)])
        eps_t, nu_t = problem.face_materials(port["face"])
        ones = torch.ones(len(F), 3, dtype=DT)
        Tw = basis.mass(g, A, ones, o).numpy()                                   # (F, k, k)
        S2 = basis.stiffness_2d(g, A, nrm, torch.ones(len(F), dtype=DT), o).numpy()
        Dl = basis.grad_scalar_as_vector(3, o)                                   # (k, ks)
        A = A.numpy()
        Pw = basis.scalar_mass_weights(3, o)
        # scalar dofs: vertices (global node id) and, for order 2, edge bubbles (N + edge id)
        fe = m.face_edges(port["face"])
        sglob = F if o == 1 else np.concatenate([F, N + fe], 1)
        sdofs = np.unique(sglob)
        sloc = np.searchsorted(sdofs, sglob)
        nE, nS = len(dofs), len(sdofs)
        k2 = k0 * k0
        nu3, eps3 = nu_t[:, None, None], eps_t[:, None, None]
        Att = _scatter(loc, loc, nu3 * S2 - k2 * eps3 * Tw, (nE, nE))
        Btt = _scatter(loc, loc, nu3 * Tw, (nE, nE))
        Btz = _scatter(loc, sloc, nu3 * (Tw @ Dl), (nE, nS))
        Bzz = _scatter(sloc, sloc, nu3 * (Dl.T @ Tw @ Dl) - k2 * eps3 * A[:, None, None] * Pw, (nS, nS))
        # global gradient map D (port vector dofs x port scalar dofs): identical in every element, so dedupe
        rr = np.repeat(loc, Dl.shape[1], 1).ravel()
        cc = np.tile(sloc, (1, Dl.shape[0])).ravel()
        vv = np.broadcast_to(Dl, (len(F),) + Dl.shape).ravel()
        nz = vv != 0
        key = np.unique(np.stack([rr[nz], cc[nz], vv[nz]], 1), axis=0)
        D = sp.csr_matrix((key[:, 2], (key[:, 0].astype(int), key[:, 1].astype(int))), shape=(nE, nS))
        # Dirichlet: globally fixed dofs (PEC) and the perimeter (edges used by one port triangle)
        fixed_v = np.isin(dofs, problem.fixed)
        cnt = np.bincount(fe.ravel(), minlength=E)
        perim_edges = np.where(cnt == 1)[0]
        is_edge_dof = dofs < (E if o == 1 else 2 * E)
        edge_of = np.where(dofs < E, dofs, dofs - E)
        fixed_v |= is_edge_dof & np.isin(edge_of, perim_edges)
        fixed_s = np.zeros(nS, bool)
        fixed_edges = np.unique(edge_of[fixed_v & is_edge_dof])
        fixed_s[np.isin(sdofs, m.edges[fixed_edges].ravel())] = True
        if o >= 2:
            fixed_s[np.isin(sdofs, N + fixed_edges)] = True
        fv, fs = np.where(~fixed_v)[0], np.where(~fixed_s)[0]
        Afull = sp.bmat([[Att[fv][:, fv], None], [None, sp.csr_matrix((len(fs), len(fs)))]]).tocsc()
        Bfull = sp.bmat([[Btt[fv][:, fv], Btz[fv][:, fs]], [Btz[fv][:, fs].T, Bzz[fs][:, fs]]]).tocsc()
        emax = float(np.max(eps_t.real)) * float(np.max((1 / nu_t).real))
        sigma = -k2 * emax * 1.0001
        # B is indefinite (the -k0^2 P block), which ARPACK's generalized shift-invert mode does not allow:
        # eigenvalues mu of (A - sigma B)^-1 B, lambda = sigma + 1/mu.
        lu = spla.splu((Afull - sigma * Bfull).tocsc())
        op = spla.LinearOperator(Afull.shape, matvec=lambda x: lu.solve(Bfull @ x), dtype=complex)
        nev = min(self.n_modes + 4, Afull.shape[0] - 2)
        v0 = np.ones(Afull.shape[0], complex)                       # deterministic start vector
        mu, vecs = spla.eigs(op, k=nev, which="LM", ncv=min(Afull.shape[0] - 1, max(2 * nev + 1, 40)), v0=v0)
        b2 = -(sigma + 1.0 / mu)
        out = []
        for k in np.argsort(-b2.real):
            if len(out) == self.n_modes:
                break
            beta = beta_branch(b2[k])
            if abs(b2[k]) < 1e-6 * k2:
                continue                                  # static solution (beta ~ 0)
            v = vecs[:, k]
            e = np.zeros(nE, complex)
            phi = np.zeros(nS, complex)
            e[fv] = v[: len(fv)]
            phi[fs] = v[len(fv):]
            grad = D @ phi
            if np.linalg.norm(e + grad) < 1e-6 * np.linalg.norm(e):
                continue                                  # spurious static (gradient) solution, beta ~ 0
            h = 1j * beta * (e + grad)
            ph = self._phase(e, dofs, E, m, Xd)
            out.append((torch.as_tensor(e * ph, dtype=CT), torch.as_tensor(h * ph, dtype=CT), beta))
        return out

    def _phase(self, e, dofs, E, m, Xd):
        """Largest edge moment real; polarity from the integration line (edge moments = Whitney coefficients)."""
        w = dofs < E
        ew = e[w]
        j = np.argmax(np.abs(ew))
        ph = np.conj(ew[j]) / abs(ew[j])
        if self.ref is not None:
            p0, p1 = np.asarray(self.ref[0], float), np.asarray(self.ref[1], float)
            Xn = Xd.numpy()
            ed = m.edges[dofs[w]]
            a_, b_ = Xn[ed[:, 0]], Xn[ed[:, 1]]
            d = p1 - p0
            L = np.linalg.norm(d)
            mid = 0.5 * (a_ + b_)
            s_ = np.clip((mid - p0) @ d / (L * L), 0, 1)
            dist = np.linalg.norm(mid - (p0 + s_[:, None] * d), axis=1)
            wgt = np.exp(-(dist / (0.25 * L)) ** 2)
            le = np.linalg.norm(b_ - a_, axis=1)
            proj = ((b_ - a_) @ d) / (le * L)
            if np.real(np.sum(wgt * proj * ew * ph / le)) < 0:
                ph = -ph
        return ph
