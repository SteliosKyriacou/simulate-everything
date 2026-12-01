"""Case producer for the Lean ↔ solver differential test (`simulate check` runs it).

Every expected value is computed by the solver's OWN functions (md.py, engine.py): nothing here re-implements a
formula. Lean recomputes the outputs with the definitions proved in proofs/MD.lean and `simulate check`
compares the two bit by bit. rs = 0 selects the truncated-and-shifted potential, rs > 0 the switched one.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_everything.difftest import emit  # noqa: E402
from md import (ACC, DT, M_AR, NeighbourList, boltzmann_average_grad, build_pairs, lj_forces, min_image,  # noqa: E402
                pair_lj, pair_lj_switched, pressure, rdf_counts, rdf_normalize, structure_factor,
                tail_corrections, verlet_step)

rng = np.random.default_rng(20261201)
T = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=DT)  # noqa: E731


def potential():
    sig = rng.uniform(2.5, 4.0)
    rc = sig * rng.uniform(2.0, 3.2)
    rs = rc * rng.uniform(0.6, 0.95) if rng.random() < 0.5 else 0.0
    return rng.uniform(0.3, 1.5), sig, rc, rs


def positions(n, box):
    """Jittered random positions (some outside [0, L): the solver keeps positions unwrapped)."""
    x = rng.uniform(-0.5, 1.5, size=(n, 3)) * box
    return T(x)


def spread(n, box, dmin):
    """Random positions with a minimum separation (rejection), so forces stay moderate."""
    pts = []
    while len(pts) < n:
        p = rng.uniform(0, box, 3)
        if all(np.sum((min_image(T(p - q), box).numpy()) ** 2) > dmin ** 2 for q in pts):
            pts.append(p)
    return T(np.array(pts) + rng.integers(-1, 2, size=(n, 3)) * box)


# 1. minimum image
for _ in range(300):
    L = rng.uniform(5, 60)
    d = rng.uniform(-3, 3) * L * rng.choice([1, 1e-3])
    emit("minimg", [d, L], [float(min_image(T(d), L))])
for _ in range(100):   # near the half-box boundary, where the image switches (and floor vs round matter)
    L = rng.uniform(5, 60)
    d = (int(rng.integers(-3, 3)) + 0.5 + rng.choice([-1, 1]) * 10.0 ** rng.uniform(-12, -3)) * L
    emit("minimg", [d, L], [float(min_image(T(d), L))])

# 2. pair terms, both cutoff schemes, inside / outside / around the switch
for _ in range(600):
    eps, sig, rc, rs = potential()
    r2 = (sig * rng.uniform(0.85, 1.1 * rc / sig)) ** 2
    u, fr, w, _ = (pair_lj(T([r2]), eps, sig, rc) if rs == 0 else pair_lj_switched(T([r2]), eps, sig, rc, rs))
    emit("pair", [r2, eps, sig, rc, rs], [float(u[0]), float(fr[0]), float(w[0])])

# 3. total forces, energy, virial: brute-force pair list and cell list (box >= 3 (rc + skin))
for n, box_f in ((2, 1.0), (5, 1.0), (12, 1.0), (24, 1.0), (40, 1.0), (60, 1.0)):
    for _ in range(3):
        eps, sig, rc, rs = potential()
        box = max(2.05 * rc, (n / 0.02) ** (1 / 3)) * box_f
        if n >= 40:
            box = 3.2 * (rc + 1.0)
        x = spread(n, box, 0.85 * sig)
        pairs = build_pairs(x, box, rc + 1.0)
        F, U, W, _ = lj_forces(x, box, eps, sig, rc, pairs, rs if rs > 0 else None)
        emit("forces", [n, box, eps, sig, rc, rs, *x.reshape(-1).tolist()], [*F.reshape(-1).tolist(), float(U), float(W)])

# 4. velocity-Verlet steps with the solver's own force function (neighbour list)
for n in (2, 6, 16, 32):
    for _ in range(3):
        eps, sig, rc, rs = potential()
        box = max(2.05 * rc, (n / 0.02) ** (1 / 3))
        x = spread(n, box, 0.9 * sig)
        v = T(rng.normal(size=(n, 3)) * 2.0)
        nl = NeighbourList(box, rc, 1.0)

        def ff(y):
            nl.update(y)
            return lj_forces(y, box, eps, sig, rc, nl.pairs, rs if rs > 0 else None)
        F = ff(x)[0]
        dt, cm = rng.uniform(0.002, 0.01), ACC / M_AR
        x1, v1, F1, _, _, _ = verlet_step(x, v, F, dt, cm, ff)
        emit("verlet", [n, box, eps, sig, rc, rs, dt, cm, *x.reshape(-1).tolist(), *v.reshape(-1).tolist(),
                        *F.reshape(-1).tolist()],
             [*x1.reshape(-1).tolist(), *v1.reshape(-1).tolist(), *F1.reshape(-1).tolist()])

# 5. tail corrections and virial pressure
for _ in range(100):
    eps, sig, rc, _ = potential()
    rho = rng.uniform(0.001, 0.03)
    ut, pt = tail_corrections(eps, sig, rc, rho)
    emit("tail", [eps, sig, rc, rho], [ut, pt])
    k2, w, vol = rng.uniform(10, 1e4), rng.uniform(-1e4, 1e4), rng.uniform(1e3, 1e5)
    emit("pressure", [k2, w, vol], [pressure(k2, w, vol)])

# 6. g(r): histogram and normalisation
for n in (3, 10, 30):
    for _ in range(3):
        box = rng.uniform(10, 30)
        nb, rmax = int(rng.integers(5, 40)), 0.5 * box * rng.uniform(0.5, 1.0)
        x = positions(n, box)
        c = rdf_counts(x, box, nb, rmax)
        emit("rdf", [n, box, nb, rmax, *x.reshape(-1).tolist()], c.tolist())
for _ in range(20):
    n, nb, nf = int(rng.integers(2, 3000)), int(rng.integers(5, 300)), int(rng.integers(1, 500))
    vol, rmax = rng.uniform(1e3, 1e5), rng.uniform(5, 20)
    c = T(rng.integers(0, 10000, size=nb))
    g = rdf_normalize(c, n, vol, nb, rmax, nf)
    emit("rdfnorm", [n, vol, nb, rmax, nf, *c.tolist()], g.tolist())

# 7. structure factor
for n in (1, 7, 40):
    for _ in range(5):
        box = rng.uniform(10, 40)
        x = positions(n, box)
        kv = T(2 * math.pi / box * rng.integers(-8, 9, size=(1, 3)))
        emit("sk", [n, *kv[0].tolist(), *x.reshape(-1).tolist()], [float(structure_factor(x, kv)[0])])

# 8. fluctuation formula over a finite set of states
for _ in range(60):
    n = int(rng.integers(1, 30))
    beta = rng.uniform(0.1, 3)
    U, dU, A, dA = (T(rng.normal(size=n) * s) for s in (rng.uniform(0.1, 5), 1.0, 2.0, 0.5))
    a, g = boltzmann_average_grad(U, dU, A, dA, beta)
    emit("fluct", [n, beta, *U.tolist(), *dU.tolist(), *A.tolist(), *dA.tolist()], [float(a), float(g)])
