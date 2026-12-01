"""Turbulent flat plate (NASA TMR 2DZP: M = 0.2, Re = 5e6 per unit length, plate 0 <= x <= 2, T = 300 K):
the same RANS-SST discretisation and Newton-Krylov solver on a quasi-2-D block (one cell in y, symmetry
both sides). Validation: skin friction at x = 0.97 vs CFL3D / FUN3D SST on the finest TMR grid (0.00269).

Boundaries as in TMR: far field (free stream) at the inflow and the top, subsonic pressure outlet (p = p_inf,
other variables extrapolated) at x = 2. An earlier version used the free-stream far field at x = 2 too; its
ghost state cuts through the boundary layer and raised Cf over the last 3 cells by up to 130 % (see NOTES.md).
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import torch

from mesh import _geom_dist
from rans import DT, FAR, OUT, RANS, SYM, WALL, Flow, Topology, metrics
from solver import NewtonOptions, newton_solve

TMR_CF_097 = 0.00269   # CFL3D 0.0026909, FUN3D 0.0026905 (545 x 385 grid), data/flatplate_sst_cf.json


def build(nx_up=16, nx=96, nz=64, d_wall=5e-6, device="cuda"):
    # x: inflow -0.333 .. 0 (clustered toward the LE), plate 0 .. 2 (clustered at the LE)
    Dp, _ = _geom_dist(nx, 2e-4, 2.0)
    Du, _ = _geom_dist(nx_up, 2e-4, 0.33333)
    x = np.concatenate([-Du[::-1], Dp[1:]])
    Dz, _ = _geom_dist(nz, d_wall, 1.0)
    ni, nj = len(x) - 1, nz
    xs = torch.tensor(x, dtype=DT, device=device)
    zs = torch.tensor(Dz, dtype=DT, device=device)
    ys = torch.tensor([0.0, -0.05], dtype=DT, device=device)        # right-handed (i=x, j=z, k=-y)
    X = torch.stack(torch.meshgrid(xs, zs, ys, indexing="ij"), -1)[..., [0, 2, 1]]
    xc = 0.5 * (xs[1:] + xs[:-1])
    jlo = torch.where(xc >= 0, WALL, SYM).to(torch.long)[:, None]
    topo = Topology(ni=ni, nj=nj, nk=1, periodic_i=False, j_lo=jlo, i_lo=FAR, i_hi=OUT, j_hi=FAR, k_lo=SYM, k_hi=SYM)
    flow = Flow(mach=0.2, alpha_deg=0.0, re_per_length=5e6, T_inf=300.0)
    rans = RANS(topo, flow, device=device)
    G0 = metrics(X, topo)
    c = G0["xc"]
    d = torch.where(c[..., 0] >= 0, c[..., 2], torch.sqrt(c[..., 0] ** 2 + c[..., 2] ** 2))
    G = rans.geometry(X, d)
    return rans, G


def skin_friction(rans, Q, G):
    _, parts = rans.residual(Q, G, return_parts=True)
    F = parts["faces"][1][:, 0, 0]                    # j = 0 faces (ni, 7)
    S = G["S"][1][:, 0, 0]
    pw = parts["W"][:, 0, 0, 4]
    fric = -(F[:, 1:4] - pw[:, None] * S)               # friction force on the plate per face
    area = S.norm(dim=-1)
    xf = G["xf"][1][:, 0, 0, 0]
    return xf, fric[:, 0] / (0.5 * area)


def main(scale=1, cfl_max=1e8):
    t0 = time.time()
    rans, G = build(nx_up=16 * scale, nx=96 * scale, nz=64 * scale, d_wall=5e-6 / scale)
    Q = rans.initial_state(G)
    Q, info = newton_solve(rans, G, Q, NewtonOptions(tol=1e-12, max_iter=400, cfl_max=cfl_max))
    xf, cf = skin_friction(rans, Q, G)
    xf, cf = xf.cpu().numpy(), cf.cpu().numpy()
    plate = xf > 0
    cf097 = float(np.interp(0.97, xf[plate], cf[plate]))
    res = {"cells": int(G["vol"].numel()), "converged": info.converged, "newton": info.iterations,
           "seconds": time.time() - t0, "cf_x0.97": cf097, "tmr_cf_x0.97": TMR_CF_097,
           "rel_diff": cf097 / TMR_CF_097 - 1}
    print(json.dumps(res), flush=True)
    res["history"] = info.history
    np.savetxt(f"results/flatplate_cf_s{scale}.csv", np.stack([xf[plate], cf[plate]], 1), delimiter=",",
               header="x,cf", comments="")
    json.dump(res, open(f"results/flatplate_s{scale}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, float(sys.argv[2]) if len(sys.argv) > 2 else 1e8)
