"""Structures (cases): geometry + materials + ports + parameterisation.

Geometry parameters are "knots": coordinates of the planes that define a structure (iris faces, strip edges, slab
faces ...). The mesh is generated once at the reference knots; a parameter change moves every node by the
piecewise-linear map of each axis that sends the reference knots to the new ones (`morph`). The mesh topology is
fixed, the map is differentiable, and nodes on fixed planes (ports, outer walls) stay where they are, so shape
gradients come from the same discrete adjoint as everything else.

    case = get_case(config)          # cached
    S = case.sparams(freq, params)    # torch (P, P), differentiable in params["knots"], params["eps"]
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import torch

from fem import C0, CT, DT, Z0

MM = 1e-3
UM = 1e-6


def morph(X0, ref, new, taper=None):
    """Piecewise-linear map per axis. ref[axis] (sorted numpy array of knot coordinates) -> new[axis] (torch).
    X0 (N, 3) torch; returns X (N, 3) torch (differentiable in `new`).
    taper[axis] = (other_axis, (a, b, c, d)): the displacement along `axis` is multiplied by a trapezoid in the
    other coordinate (0 outside [a, d], 1 on [b, c], linear between), so that e.g. port planes never move (the
    port modes are computed on the fixed port mesh)."""
    taper = taper or {}
    cols = []
    for ax in range(3):
        x = X0[:, ax]
        if ax not in ref:
            cols.append(x)
            continue
        r = torch.as_tensor(ref[ax], dtype=DT)
        k = new[ax]
        i = torch.clamp(torch.searchsorted(r, x.contiguous(), right=True) - 1, 0, len(r) - 2)
        t = (x - r[i]) / (r[i + 1] - r[i])
        inside = (x >= r[0]) & (x <= r[-1])
        y = torch.where(inside, k[i] + t * (k[i + 1] - k[i]), x)
        if ax in taper:
            o, (a, b, c, d) = taper[ax]
            z = X0[:, o]
            w = torch.clamp(torch.minimum((z - a) / (b - a), (d - z) / (d - c)), 0.0, 1.0)
            y = x + w * (y - x)
        cols.append(y)
    return torch.stack(cols, 1)


@dataclass
class Case:
    name: str
    mesh: object
    make_problem: object                 # callable(materials) -> Problem
    knots: dict                          # axis -> reference coordinates (np, sorted, include fixed planes)
    movable: list                        # [(axis, index into knots[axis])] that are parameters, in order
    eps_regions: list = field(default_factory=list)   # region tags whose eps_r is the parameter "eps" (in order)
    eps0: list = field(default_factory=list)
    taper: dict = field(default_factory=dict)
    base_materials: dict = field(default_factory=dict)
    freq: float = 10e9
    ports: tuple = ("port1", "port2")

    def default_params(self):
        return {"knots": np.array([self.knots[a][i] for a, i in self.movable]),
                "eps": np.array(self.eps0, dtype=float)}

    def problem(self, eps):
        mats = dict(self.base_materials)
        for t, e in zip(self.eps_regions, eps):
            mats[t] = (e, mats.get(t, (1.0, 1.0))[1])
        return self.make_problem(mats)

    def nodes(self, knots):
        new = {a: torch.as_tensor(np.asarray(v, float), dtype=DT).clone() for a, v in self.knots.items()}
        for j, (a, i) in enumerate(self.movable):
            new[a] = torch.cat([new[a][:i], knots[j:j + 1], new[a][i + 1:]])
        return morph(self.mesh.nodes, self.knots, new, self.taper)

    def sparams(self, freq, params, grad=False):
        p = self.default_params()
        p.update({k: v for k, v in (params or {}).items() if v is not None})
        kn = torch.as_tensor(np.asarray(p["knots"], float), dtype=DT).requires_grad_(grad)
        ep = torch.as_tensor(np.asarray(p["eps"], float), dtype=DT).requires_grad_(grad)
        pr = self.problem([ep[i] for i in range(len(ep))])
        S = pr.sparams(freq, self.nodes(kn))
        return S, kn, ep


# ------------------------------------------------------------------ the cheap check case
def _check_case(order=2, h=4 * MM, freq=10e9):
    """WR-90 section (22.86 x 10.16 x 40 mm) with a thin inductive iris (full height, attached to x = 0, 1 mm
    thick, window 13 mm) and a dielectric slab (eps_r 2.2) further down the guide. Knots: x = iris tip; z = iris
    faces and slab faces. Ports: TE10 (analytic) at z = 0 and z = 40 mm."""
    import gmsh
    from meshing import gmsh_session, mesh_from_gmsh
    from problem import Problem, RectMode, WavePort
    a, b, L = 22.86 * MM, 10.16 * MM, 40 * MM
    xt, z0, z1, s0, s1 = 9.86 * MM, 12 * MM, 13 * MM, 22 * MM, 30 * MM
    with gmsh_session():
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, a, b, L)
        iris = occ.addBox(0, -b, z0, xt, 3 * b, z1 - z0)
        air, _ = occ.cut([(3, box)], [(3, iris)])
        slab = occ.addBox(0, 0, s0, a, b, s1 - s0)
        occ.fragment(air, [(3, slab)])
        occ.synchronize()
        vols = {t: occ.getCenterOfMass(3, t)[2] for _, t in gmsh.model.getEntities(3)}
        gmsh.model.addPhysicalGroup(3, [t for t in vols if not s0 < vols[t] < s1], name="air")
        gmsh.model.addPhysicalGroup(3, [t for t in vols if s0 < vols[t] < s1], name="slab")
        p1, p2, w = [], [], []
        for _, t in gmsh.model.getEntities(2):
            bb = gmsh.model.getBoundingBox(2, t)
            if bb[5] < 1e-6:
                p1.append(t)
            elif bb[2] > L - 1e-6:
                p2.append(t)
            elif not (bb[5] - bb[2] < 1e-6 and s0 - 1e-6 < bb[2] < s1 + 1e-6 and bb[3] - bb[0] > a - 1e-6):
                w.append(t)                                   # all outer walls + iris faces (not the slab faces)
        for n, ts in (("port1", p1), ("port2", p2), ("wall", w)):
            gmsh.model.addPhysicalGroup(2, ts, name=n)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.mesh.generate(3)
        mesh = mesh_from_gmsh({1: "air", 2: "slab"}, ["port1", "port2", "wall"])
    ports = [WavePort("port1", [RectMode((0, 0, 0), (1, 0, 0), (0, 1, 0), a, b)]),
             WavePort("port2", [RectMode((0, 0, L), (1, 0, 0), (0, 1, 0), a, b)])]
    knots = {0: np.array([0.0, xt, a]), 2: np.array([0.0, z0, z1, s0, s1, L])}
    movable = [(0, 1), (2, 1), (2, 2), (2, 3), (2, 4)]
    return Case("check", mesh, lambda mats: Problem(mesh, mats, pec=["wall"], ports=ports, order=order),
                knots, movable, eps_regions=[2], eps0=[2.2], base_materials={1: (1.0, 1.0), 2: (2.2, 1.0)},
                freq=freq, taper={0: (2, (4 * MM, z0, z1, 20 * MM))})


BUILDERS = {"check": _check_case}


@lru_cache(None)
def _cached(name, key):
    return BUILDERS[name](**dict(key))


def get_case(config):
    name = config.get("case", "check")
    kw = tuple(sorted((k, v) for k, v in config.items() if k not in ("case", "freq")))
    return _cached(name, kw)
