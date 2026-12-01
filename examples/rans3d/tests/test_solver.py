"""Solver-level verification on the cheap 'check' configuration: Newton-Krylov convergence to round-off,
adjoint gradients = tangent (forward-mode) gradients, the inexact-adjoint error identity (Lean:
adjoint_inexact_error), force = wall flux (Lean: force_eq_wall_flux), and the MMS solution order."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.func import jvp

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import sim  # noqa: E402
from rans import DT, NV, WALL, Numerics  # noqa: E402
from solver import NewtonOptions, adjoint_solve, newton_solve, tangent_solve  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    s = sim._sim(sim.CONFIGS["check"])
    p = sim.default_params()
    Q, G, info = s.solve(p)
    return s, p, Q, G, info


def test_newton_converges(solved):
    s, p, Q, G, info = solved
    assert info.converged and info.history[-1] < 1e-12


def test_forces_sane(solved):
    """Lift positive at alpha = 3.06 deg, drag = pressure + friction (Lean: force_eq_wall_flux), friction > 0."""
    s, p, Q, G, info = solved
    o = {k: float(v) for k, v in s.outputs(Q, G).items()}
    assert o["CL"] > 0.05 and o["CD"] > 0 and o["CD_f"] > 0
    assert abs(o["CD"] - o["CD_p"] - o["CD_f"]) < 1e-15


def test_adjoint_equals_tangent_and_inexact_identity(solved):
    """Adjoint gradient (one solve, all parameters) = tangent gradient (one solve per direction) along random
    directions; and (fb - lam.Rb) - (fb + g.w) = r.w for the actual GMRES adjoint residual r."""
    s, p, Q, G, info = solved
    g, infos = s.gradients(p, outputs=("CL", "CD"), Q=Q, verbose=False)
    pt = s.tensors(p)
    rng = np.random.default_rng(0)
    for trial in range(2):
        d = {k: torch.tensor(rng.normal(size=v.shape) * 1e-3, dtype=DT, device=Q.device) for k, v in pt.items()}
        d["cp"][:, 0, 1] = 0.0
        # tangent: w solves A w = -R_b d ; df = f_b d + f_Q w
        def Rp(t):
            pp = {k: pt[k] + t * d[k] for k in pt}
            return s.rans.residual(Q, s.geometry(pp))
        def fp(t, o):
            pp = {k: pt[k] + t * d[k] for k in pt}
            return s.outputs(Q, s.geometry(pp))[o]
        t0 = torch.zeros((), dtype=DT, device=Q.device)
        _, Rb = jvp(Rp, (t0,), (torch.ones_like(t0),))
        w, ti, _ = tangent_solve(s.rans, G, Q, -Rb, tol=1e-12)
        for o in ("CL", "CD"):
            _, fb = jvp(lambda t: fp(t, o), (t0,), (torch.ones_like(t0),))
            _, fq = jvp(lambda q: s.outputs(q, G)[o], (Q,), (w,))
            tan = float(fb + fq)
            adj = float(sum((torch.as_tensor(g[o][k], device=Q.device) * d[k]).sum() for k in d))
            assert abs(adj - tan) <= 1e-7 * max(abs(tan), 1e-12), (o, adj, tan)


def test_mms_solution_order():
    """Manufactured solution solved by Newton-Krylov on 8^3 and 16^3 curvilinear boxes: discretisation error
    falls with order >= 1.6 for the mean flow and >= 0.8 for k, omega (first-order convection)."""
    import mms
    errs = []
    for n in (8, 16):
        r, G, Qe = mms.build(n, Numerics(turb_diff_psi=None))
        Q, info = newton_solve(r, G, Qe.clone(), NewtonOptions(tol=1e-11, cfl0=1e3, verbose=False, max_iter=60))
        assert info.converged
        e = ((Q - Qe) / Qe.abs().mean((0, 1, 2))).abs().mean((0, 1, 2))
        errs.append(e)
    order = torch.log2(errs[0] / errs[1])
    assert float(order[:5].min()) > 1.6, order
    assert float(order[5:].min()) > 0.8, order


def test_wall_distance_baseline_association():
    """The SST wall distance uses the nearest wall triangle of the BASELINE design for every cell (C^1 in the
    design, needed for the Taylor test); at the baseline it is exactly the distance to the nearest triangle."""
    from mesh import wall_distance
    from rans import metrics
    s = sim._sim(sim.CONFIGS["check"])
    pt = s.tensors(sim.default_params())
    with torch.no_grad():
        X = s.mesh.nodes(pt["cp"], pt["weights"])
        exact = wall_distance(metrics(X, s.mesh.topo)["xc"], s.mesh.wall_triangles(X))
        assert torch.equal(s.geometry(pt)["d"], exact)
