"""Case producer for the Lean ↔ solver differential test (`simulate check` runs it).

Every expected value is computed by the solver's OWN code (solver.py methods): nothing here re-implements a
formula. The inputs only feed those methods; Lean recomputes the outputs with the definitions proved in
proofs/Euler2D.lean, and `simulate check` compares the two bit by bit.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_everything.difftest import emit  # noqa: E402
from solver import DT, Config, Hydrofoil, baseline_params  # noqa: E402

rng = np.random.default_rng(20261127)
T = lambda x: torch.as_tensor(np.asarray(x, dtype=float), dtype=DT)  # noqa: E731

# 1. physical flux through a face: random states and normals
h0 = Hydrofoil(Config(ni=20, nj=6, d_wall=0.02))
for _ in range(300):
    q, S = rng.normal(size=3) * rng.choice([0.01, 1, 30]), rng.normal(size=2) * rng.choice([1e-3, 1, 50])
    emit("flux", [*q, *S], h0._flux(T(q), T(S)).tolist())

# 2. far-field state at the solver's far-field face midpoints, random incidence and circulation
X = h0.x_outer
xm = 0.5 * (X + torch.roll(X, -1, 0))
for _ in range(20):
    a, g = rng.uniform(-15, 15), rng.uniform(-2, 2)
    st = h0.farfield_state({"alpha_deg": T(a)}, T([g]), torch.zeros(3, dtype=DT))
    for i in range(0, h0.cfg.ni, 3):
        emit("farstate", [a, g, float(xm[i, 0]), float(xm[i, 1])], st[i].tolist())

# 3. the complete residual assembly (all face types, periodic seam, ghosts, wall, far field) on small grids
for ni, nj, d_wall in ((10, 4, 0.05), (20, 6, 0.02), (40, 8, 0.01)):
    for vortex in (True, False):
        h = Hydrofoil(Config(ni=ni, nj=nj, d_wall=d_wall, vortex_farfield=vortex,
                             eps4=float(rng.uniform(0.005, 0.05)), beta=float(rng.uniform(0.5, 3))))
        p = baseline_params(h.cfg, float(rng.uniform(-6, 10)))
        p["y_upper"] = p["y_upper"] + T(rng.normal(size=5) * 0.005)
        _, S_xi, S_eta, _ = h.metrics(p)
        Xo = h.x_outer
        xmo = 0.5 * (Xo + torch.roll(Xo, -1, 0))
        for kind in ("freestream", "perturbed", "random"):
            Q = h.initial(p)
            if kind == "perturbed":
                Q = Q + T(rng.normal(size=Q.shape) * 0.05)
            elif kind == "random":
                Q = T(rng.normal(size=Q.shape))
            z = T([rng.uniform(-1, 1)])
            R = h.residual(Q, p, z)
            args = [ni, nj, h.cfg.beta, h.cfg.eps4, 1e-4, float(p["alpha_deg"]), float(z[0]) if vortex else 0.0,
                    *Q.reshape(-1).tolist(), *S_xi.detach().reshape(-1).tolist(), *S_eta.detach().reshape(-1).tolist(),
                    *xmo[:, 0].tolist(), *xmo[:, 1].tolist()]
            emit("residual", args, R.detach().reshape(-1).tolist())

# 4. lift, drag, moment from wall pressures
for ni, nj in ((20, 6), (80, 8)):
    h = Hydrofoil(Config(ni=ni, nj=nj, d_wall=0.02))
    for _ in range(5):
        p = baseline_params(h.cfg, float(rng.uniform(-8, 12)))
        Q = T(rng.normal(size=(ni, nj, 3)))
        o = h.outputs(Q, p)
        _, _, S_eta, _ = h.metrics(p)
        Xw = h.mesh(p)[:, 0].detach()
        xf = 0.5 * (Xw + torch.roll(Xw, -1, 0))
        args = [ni, float(p["alpha_deg"]), *Q[:, 0, 0].tolist(), *Q[:, 1, 0].tolist(),
                *S_eta[:, 0].detach().reshape(-1).tolist(), *xf[:, 0].tolist(), *xf[:, 1].tolist()]
        emit("outputs", args, [float(o["CL"]), float(o["CD"]), float(o["CM"])])

# 5. the Bézier surface: every surface node of the solver vs. the Bézier coordinate in Lean
h = Hydrofoil(Config(ni=40, nj=6, d_wall=0.02))
for _ in range(3):
    p = baseline_params(h.cfg)
    p["y_upper"] = p["y_upper"] + T(rng.normal(size=5) * 0.01)
    p["y_lower"] = p["y_lower"] + T(rng.normal(size=5) * 0.01)
    xs = h.surface(p).detach()
    Pu, Pl = h.control_points(p)
    ts = list(h.t_up) + list(h.t_lo)
    for k, t in enumerate(ts):
        P = Pu if k <= h.cfg.ni // 2 else Pl
        for c in (0, 1):
            emit("bezier", [h.cfg.degree, float(t), *P[:, c].tolist()], [float(xs[k, c])])
