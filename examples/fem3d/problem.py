"""Frequency-domain problem: materials, boundary conditions, ports, S-parameters (and their gradients).

Unknowns: the edge-element degrees of freedom of order 1 (Whitney, one per edge) or 2 (hierarchical second-order
Nedelec: two per edge and two per face), see basis.py and fem.Mesh.tet_dofs.

Boundary/port terms added to the weak form (n = outward normal, Mt = tangential surface mass of the face set):
  PEC                 tangential E = 0: the dofs on the face set are removed from the unknowns.
  impedance Zs        + j k0 Z0 / Zs * Mt        (first-order absorbing boundary = impedance Z0: Zs = Z0;
                                                   lossy metal: Zs = (1 + j) sqrt(w mu0 / (2 sigma)))
  resistive sheet     same term on an interior face set (both sides see the same tangential field)
  lumped port         resistive sheet Zs = R w / l on the port rectangle (width w across, length l along the
                      voltage direction u), driven by an impressed current I along u (Norton source):
                      f = - j k0 Z0 (I / w) q,  q_a = int_port w_a . u dS ;  port voltage V = - q . x / w
  wave port           modal expansion of the tangential field over the port face (NOTES.md, "Wave ports"):
                      + sum_m c_m c_m^T / N_m,  f = 2 a c_inc,  c = Mt h, N = e^T Mt h, h = j beta e_t + grad_t e_z
                      (modes.py); modal amplitude p_m = c_m . x / N_m = a_m + b_m at the port plane.
S-matrix from power waves: S_ij = b_i sqrt(P_i) / (a_j sqrt(P_j)), P = N / (j k0 Z0) for wave-port modes, 1/R for
lumped ports (b, a in volts).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

import basis
import fem
from fem import C0, CT, DT, Z0, Mesh
from modes import EigenMode, RectMode, beta_branch  # noqa: F401  (re-exported)


@dataclass
class WavePort:
    face: str
    modes: list
    deembed: float = 0.0          # move the reference plane by this distance INTO the guide (m)


@dataclass
class LumpedPort:
    face: str
    u: tuple                      # unit vector along the voltage path
    width: float
    length: float
    R: float = 50.0


def _cx(v):
    return v.to(CT) if torch.is_tensor(v) else torch.tensor(complex(v), dtype=CT)


@dataclass
class Problem:
    mesh: Mesh
    materials: dict                               # region tag -> (eps_r, mu_r): complex scalars or torch scalars
    pec: list = field(default_factory=list)       # face-set names
    impedance: dict = field(default_factory=dict)  # face-set name -> Zs (ohm; Z0 = first-order ABC)
    ports: list = field(default_factory=list)
    pml: object = None                            # callable(centroids (T,3) np) -> stretch s (T,3) complex or None
    pec_tags: tuple = ()                          # region tags that are solid PEC (their dofs are removed)
    order: int = 1
    eps_tet: object = None                        # optional (T,) complex torch: eps_r per tetrahedron (overrides
                                                  # the region table; used by topology optimisation)

    def __post_init__(self):
        m, o = self.mesh, self.order
        fixed = [m.tri_dofs(n, o).ravel() for n in self.pec if n in m.faces and len(m.faces[n])]
        if self.pec_tags:
            inside = np.isin(m.tet_tag.numpy(), list(self.pec_tags))
            fixed.append(m.tet_dofs(o)[inside].ravel())
        self.fixed = np.unique(np.concatenate(fixed)) if fixed else np.zeros(0, np.int64)
        nd = m.n_dofs(o)
        free = np.ones(nd, bool)
        free[self.fixed] = False
        self.dof = -np.ones(nd, np.int64)
        self.dof[free] = np.arange(free.sum())
        self.n = int(free.sum())

    # -------------------------------------------------------------- materials per tet (with PML)
    def tet_materials(self, X):
        m = self.mesh
        tags = m.tet_tag.numpy()
        keys = sorted(self.materials)
        table_e = torch.stack([_cx(self.materials[k][0]) for k in keys])
        table_u = torch.stack([_cx(self.materials[k][1]) for k in keys])
        pos = torch.as_tensor(np.searchsorted(keys, tags))
        assert np.all(np.asarray(keys)[pos.numpy()] == tags), "a region tag has no material"
        eps = table_e[pos][:, None].expand(-1, 3)
        if self.eps_tet is not None:
            eps = _cx(self.eps_tet)[:, None].expand(-1, 3)
        mu = table_u[pos][:, None].expand(-1, 3)
        if self.pml is not None:
            xc = X[m.tets].mean(1).detach().numpy()
            s = self.pml(xc)
            lam = torch.as_tensor(np.stack([s[:, 1] * s[:, 2] / s[:, 0], s[:, 0] * s[:, 2] / s[:, 1],
                                            s[:, 0] * s[:, 1] / s[:, 2]], 1), dtype=CT)
            eps, mu = eps * lam, mu * lam
        return eps, 1.0 / mu

    def face_materials(self, name):
        """(eps_r, 1/mu_r) of the tetrahedron adjacent to each triangle of face set `name` (np complex)."""
        m = self.mesh
        m._build_faces()
        if not hasattr(self, "_face_tet"):
            ft = -np.ones(m.n_faces, np.int64)
            ft[m.tet_faces.ravel()] = np.repeat(np.arange(len(m.tets)), 4)
            self._face_tet = ft
        tet = self._face_tet[m.face_index(m.faces[name])]
        tags = m.tet_tag.numpy()[tet]
        eps = np.array([complex(_cx(self.materials[t][0]).detach()) for t in tags])
        nu = np.array([1.0 / complex(_cx(self.materials[t][1]).detach()) for t in tags])
        return eps, nu

    # -------------------------------------------------------------- port data (depends on geometry only)
    def port_data(self, X):
        """Per port: its global dofs ("dofs"), the dense tangential mass on them ("M") or the lumped vector q."""
        data = []
        for p in self.ports:
            Mt, fd = fem.surface_mass_order(self.mesh, X, p.face, self.order)
            ud = np.unique(fd)
            loc = np.searchsorted(ud, fd)
            k = fd.shape[1]
            if isinstance(p, WavePort):
                data.append({"face": p.face, "dofs": ud, "loc": loc, "Mt": Mt})
            else:
                F = torch.as_tensor(self.mesh.faces[p.face])
                g, A, _ = fem.tri_grads(X[F])
                u = torch.as_tensor(np.asarray(p.u, float), dtype=DT)
                q_loc = fem.lumped_q(g, A, u) if self.order == 1 else basis.moments(g, A, u, self.order)
                q = torch.zeros(len(ud), dtype=DT).index_add(0, torch.as_tensor(loc.ravel()), q_loc.reshape(-1))
                data.append({"dofs": ud, "q": q, "Mt": Mt, "fd": fd})
        return data

    # -------------------------------------------------------------- system
    def system(self, X, k0):
        """COO values (torch, differentiable), rows, cols of the free-free system, plus the port extraction data.
        Each wave-port mode adds one bordering unknown p = c . x / N (the modal amplitude a + b), keeping the
        system sparse and symmetric:  [K  c; c^T  -N] [x; p] = [f; 0]  (eliminating p gives K + c c^T / N)."""
        m, o = self.mesh, self.order
        eps, nu = self.tet_materials(X)
        vals, idx = [], []
        key = (X.data_ptr(), X._version, tuple(X.shape))
        need_grad = X.requires_grad or eps.requires_grad or nu.requires_grad or self.eps_tet is not None
        cache = getattr(self, "_elem", None)
        if need_grad or cache is None or cache[0] != key:
            Se, Me = fem.tet_matrices(m, X, eps, nu, o)            # frequency independent: cached across freqs
            if not need_grad:
                self._elem = (key, Se, Me)
        else:
            Se, Me = cache[1], cache[2]
        vals.append((Se - (k0 * k0) * Me).reshape(-1))
        idx.append(m.tet_dofs(o))
        for name, Zs in self.impedance.items():
            if name in m.faces and len(m.faces[name]):
                Mt, fd = fem.surface_mass_order(m, X, name, o)
                vals.append((1j * k0 * Z0 / _cx(Zs)) * Mt.to(CT).reshape(-1))
                idx.append(fd)
        extract, border = [], []
        nb = self.n
        for p, d in zip(self.ports, self.port_data(X)):
            if isinstance(p, WavePort):
                ex = []
                loc = torch.as_tensor(d["loc"])
                for md in p.modes:
                    for e, h, beta in md.solve(self, X, d, k0):
                        cl = torch.einsum("fab,fb->fa", d["Mt"].to(CT), h[loc])
                        c = torch.zeros(len(d["dofs"]), dtype=CT).index_add(0, loc.reshape(-1), cl.reshape(-1))
                        N = e @ c
                        border.append((d["dofs"], c, N, nb))
                        ex.append({"c": c, "N": N, "P": N / (1j * k0 * Z0), "beta": beta, "src": 2.0 * c, "j": nb})
                        nb += 1
                extract.append(("wave", d["dofs"], ex, p))
            else:
                Zs = p.R * p.width / p.length
                vals.append((1j * k0 * Z0 / Zs) * d["Mt"].to(CT).reshape(-1))
                idx.append(d["fd"])
                extract.append(("lumped", d["dofs"], d["q"], p))
        rows, cols = [], []
        for I in idx:
            I = self.dof[np.asarray(I)]
            rows.append(np.repeat(I, I.shape[1], axis=1).ravel())
            cols.append(np.tile(I, (1, I.shape[1])).ravel())
        for dofs, c, N, j in border:
            fr = self.dof[dofs]
            ok = fr >= 0
            okt = torch.as_tensor(ok)
            rows += [fr[ok], np.full(ok.sum(), j), [j]]
            cols += [np.full(ok.sum(), j), fr[ok], [j]]
            vals += [c[okt], c[okt], (-N).reshape(1)]
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        v = torch.cat(vals)
        ok = (rows >= 0) & (cols >= 0)
        self.n_total = nb
        return v[torch.as_tensor(ok)], rows[ok], cols[ok], extract

    def rhs(self, extract, k0):
        """(n, P): unit incident amplitude in the first mode of each port (wave: a = 1; lumped: V_s = 1 V)."""
        cols = []
        for kind, dofs, ex, p in extract:
            f = torch.zeros(self.n_total, dtype=CT)
            dof = torch.as_tensor(self.dof[dofs])
            ok = dof >= 0
            if kind == "wave":
                f = f.index_put((dof[ok],), ex[0]["src"][ok], accumulate=True)
            else:
                f = f.index_put((dof[ok],), (-1j * k0 * Z0 / (p.R * p.width)) * ex[ok].to(CT), accumulate=True)
            cols.append(f)
        return torch.stack(cols, 1)

    def sparams(self, freq, X=None, return_fields=False):
        """S-matrix (P, P) complex torch tensor (first mode of each port) at `freq` (Hz); differentiable in X and
        in torch-valued materials."""
        X = self.mesh.nodes if X is None else X
        k0 = 2 * np.pi * freq / C0
        vals, rows, cols, extract = self.system(X, k0)
        b = self.rhs(extract, k0)
        x = fem.solve(vals, b, rows, cols, self.n_total)
        P = len(extract)
        amp, pw, ph = [], [], []
        for kind, dofs, ex, p in extract:
            if kind == "wave":
                e0 = ex[0]
                amp.append(x[e0["j"]])                                # bordering unknown = a + b, per excitation
                pw.append(torch.sqrt(e0["P"].to(CT)))
                d = p.deembed
                ph.append(torch.exp(torch.tensor(1j * e0["beta"] * d, dtype=CT)) if d else torch.tensor(1 + 0j, dtype=CT))
            else:
                dof = torch.as_tensor(self.dof[dofs])
                ok = dof >= 0
                xe = torch.zeros(len(dofs), P, dtype=CT)
                xe[ok] = x[dof[ok]]
                amp.append(2.0 * (-(ex.to(CT) @ xe) / p.width))       # 2V / V_s
                pw.append(torch.tensor(1.0 / np.sqrt(p.R), dtype=CT))
                ph.append(torch.tensor(1 + 0j, dtype=CT))
        S = torch.stack(amp, 0) - torch.eye(P, dtype=CT)
        w, ph = torch.stack(pw), torch.stack(ph)
        S = S * (w[:, None] / w[None, :]) * ph[:, None] * ph[None, :]
        return (S, x) if return_fields else S


def field_at_centroids(problem, x, X=None, column=0):
    """E (T, 3) complex at the tetrahedron centroids from a solution x (problem.sparams(..., return_fields=True)),
    for excitation `column`. Uses the solver's own basis functions (basis.evaluate)."""
    m, o = problem.mesh, problem.order
    X = m.nodes if X is None else X
    full = torch.zeros(m.n_dofs(o), dtype=CT)
    free = torch.as_tensor(problem.dof >= 0)
    xc = x[:, column] if x.ndim == 2 else x
    full[free] = xc[torch.as_tensor(problem.dof[problem.dof >= 0])].detach()
    G, _ = fem.bary_grads(X[m.tets].detach())
    W = basis.evaluate(G, np.full((1, 4), 0.25), o)[:, 0]          # (T, n, 3)
    coef = full[torch.as_tensor(m.tet_dofs(o))]                    # (T, n)
    return torch.einsum("tn,tnc->tc", coef, W.to(CT))
