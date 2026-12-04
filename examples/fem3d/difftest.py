"""Case producer for the Lean <-> solver differential test (`simulate check` runs it).

Every expected value is computed by the solver's OWN functions (fem.py): nothing here re-implements a formula.
Lean recomputes the outputs with the definitions proved in proofs/FEM3D.lean and `simulate check` compares them
(IEEE-754 bit patterns, tolerance 1e-12 relative to the case's scale).

Inputs: random tetrahedra and triangles (well shaped, slivers, mm-sized as in the meshes, and tetrahedra taken
from a real gmsh mesh of the microstrip board), random diagonal materials (vacuum, dielectric, PML-like
anisotropic magnitudes, real parts only: the Lean definitions are generic over a field, exercised at Float).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_everything.difftest import emit  # noqa: E402
import basis  # noqa: E402
import fem  # noqa: E402

rng = np.random.default_rng(20261204)
QUICK = os.environ.get("FEM3D_DIFFTEST_QUICK") == "1"     # small case set (mutation tests); the gate runs the full set
T = lambda x: torch.as_tensor(np.asarray(x, dtype=float), dtype=fem.DT)  # noqa: E731
fl = lambda t: t.detach().reshape(-1).tolist()  # noqa: E731


def tets():
    out = []
    for _ in range(120):                                       # random, unit scale
        out.append(rng.normal(size=(4, 3)))
    for _ in range(60):                                        # mm scale, offset (mesh-like)
        out.append(1e-3 * rng.normal(size=(4, 3)) + rng.uniform(0, 0.03, size=3))
    for _ in range(40):                                        # slivers / needles
        X = rng.normal(size=(4, 3))
        X[3] = X[0] + 0.5 * (X[1] - X[0]) + 0.5 * (X[2] - X[0]) + rng.choice([1e-3, 1e-6]) * rng.normal(size=3)
        out.append(X)
    out.append(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float))          # reference tetrahedron
    return out


def real_mesh_tets(n=40):
    try:
        from geometry import microstrip_board
        m = microstrip_board([(0, 10e-3, 4e-3, 6.4e-3)], 10e-3, 10e-3, 0.794e-3, 2.2, 3e-3, h_max=1.5e-3,
                             h_strip=0.5e-3, ports=(("port1", "x0"), ("port2", "x1")))
        X = m.nodes.numpy()[m.tets.numpy()]
        return [X[i] for i in rng.choice(len(X), n, replace=False)], \
            [m.nodes.numpy()[f] for f in m.faces["port1"][:n]]
    except Exception:   # noqa: BLE001  (gmsh missing: random cases only)
        return [], []


def materials():
    return rng.choice([np.ones(3), np.full(3, 2.2), rng.uniform(0.1, 12, 3), 10 ** rng.uniform(-3, 3, 3)])


mesh_tets, mesh_tris = real_mesh_tets(8 if QUICK else 40)
all_tets = tets() + mesh_tets
if QUICK:
    all_tets = all_tets[:6] + all_tets[120:124] + all_tets[180:184] + mesh_tets
for X in all_tets:
    G, V = fem.bary_grads(T(X))
    emit("bary", X.ravel().tolist(), fl(G) + [float(V)])
    emit("curl", X.ravel().tolist(), fl(fem.tet_curl(G)))
    nu = materials()
    emit("stiff", X.ravel().tolist() + nu.tolist(), fl(fem.tet_stiffness(G, V, T(nu))))
    eps = materials()
    emit("mass", X.ravel().tolist() + eps.tolist(), fl(fem.tet_mass(G, V, T(eps))))
    # second order (basis.py): the matrices the solver assembles with order=2
    emit("mass2", X.ravel().tolist() + eps.tolist(), fl(basis.mass(G, V, T(eps), 2)))
    emit("stiff2", X.ravel().tolist() + nu.tolist(), fl(basis.stiffness(G, V, T(nu), 2)))

tris = [rng.normal(size=(3, 3)) for _ in range(150)]
tris += [1e-3 * rng.normal(size=(3, 3)) + rng.uniform(0, 0.03, size=3) for _ in range(60)]
tris += [np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)]
if QUICK:
    tris = tris[:8] + tris[150:154]
for X in tris + mesh_tris:
    g, A, _ = fem.tri_grads(T(X))
    emit("tri", X.ravel().tolist(), fl(g) + [float(A)])
    emit("trimass", X.ravel().tolist(), fl(fem.tri_mass(g, A)))
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    emit("lumpq", X.ravel().tolist() + u.tolist(), fl(fem.lumped_q(g, A, T(u))))
    emit("trimass2", X.ravel().tolist(), fl(basis.mass(g, A, torch.ones(3, dtype=fem.DT), 2)))
    emit("moment2", X.ravel().tolist() + u.tolist(), fl(basis.moments(g, A, T(u), 2)))
