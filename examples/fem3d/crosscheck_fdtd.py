"""Independent cross-check of an inductor design with the time-domain FIT/FDTD solver of examples/fdtd.

Both solvers get the same voxel geometry: the PEC shield box, the copper voxels of the design (binary), the
terminal columns and 1-voxel-wide vias from z = port_h to the terminals, and 50 ohm lumped ports from the ground
plane to the vias. Differences that remain by construction: the FDTD port is one Yee z-edge (the FEM port is a
1 x port_h voxel sheet), FDTD conductivities live on edges (mean of the 4 adjacent cells, so cells that touch
along an edge conduct) while the FEM sees face-connected voxels, and FDTD samples the response by a DFT of a
finite time record.

    python crosscheck_fdtd.py results/inductor/opt/x_final.npy --out results/inductor/crosscheck.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inductor import IndConfig, Inductor  # noqa: E402


def fem_binary(cfg, rho_bin, freqs):
    ind = Inductor(cfg)
    out = []
    for f in freqs:
        o = ind.network(torch.as_tensor(rho_bin, dtype=torch.float64), f)
        out.append(dict(f=f, L_nH=float(o["L_nH"]), R_ohm=float(o["R_ohm"]), Q=float(o["Q"])))
    return ind, out


def fdtd_binary(ind, rho_bin, freqs, nsteps, tau_ps=15.0):
    sys.path.insert(0, str(HERE.parent / "fdtd"))
    import fdtd as fd                                                  # noqa: E402
    c = ind.cfg
    nx, ny, nz = ind.shape_all
    sig = ind.fixed.numpy().reshape(nx, ny, nz) * c.sigma_metal
    sig[ind.x0:ind.x0 + c.nxd, ind.y0:ind.y0 + c.nyd, ind.z0:ind.z0 + c.nzd] = rho_bin * c.sigma_metal
    assert ind.port_w == 1, "the FDTD port is a single edge: use port_w = 1"
    ports = [fd.Port(ind.x_t, y, 0, c.R) for y in ind.yt]                # z-edge at node (x_t, y), z 0..1
    assert ind.port_h == 1
    g = fd.Grid(nx, ny, nz, h=c.h, ports=ports)
    solver = fd.FDTD(g)
    s = torch.as_tensor(sig * c.h * fd.ETA0, dtype=fd.DT, device=solver.device)
    out = []
    for f in freqs:
        rs = fd.default_runspec(g, f, nsteps, tau_si=tau_ps * 1e-12)
        with torch.no_grad():
            run = solver.run(s, rs)
        sp = [fd.ETA0 / p.R for p in ports]
        ZL, Y, wt = fd.network(run["Vhat"], run["Ihat"], rs.omega, g.dt, sp)
        Z = torch.linalg.inv(Y / fd.ETA0).cpu()
        Zd = Z[0, 0] + Z[1, 1] - Z[0, 1] - Z[1, 0]
        w_si = float(wt) * fd.C0 / g.h
        tail = float(run["V"][..., -200:].abs().max() / run["V"].abs().max())
        out.append(dict(f=f, L_nH=float(Zd.imag) / w_si * 1e9, R_ohm=float(Zd.real), Q=float(Zd.imag / Zd.real),
                        tail=tail))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("design", help="x (design variables, .npy) of optimize_inductor.py, a binary density "
                    "rho_*.npy written by analyze_inductor.py, or 'hairpin'")
    ap.add_argument("--config", default=None, help="config.json of the run (default: next to the design)")
    ap.add_argument("--beta", type=float, default=32.0)
    ap.add_argument("--freqs", default="1e9")
    ap.add_argument("--nsteps", type=int, default=40000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    freqs = [float(v) for v in a.freqs.split(",")]
    if a.design == "hairpin":
        cfg = IndConfig(nxd=30, nyd=30, nzd=10, mx=6, my=6, zp=3, mt=6)
    else:
        cj = json.loads(Path(a.config or Path(a.design).parent / "config.json").read_text())
        cfg = IndConfig(**cj["cfg"])
    cfg.port_h, cfg.port_w = 1, 1
    ind = Inductor(cfg)
    if a.design == "hairpin":
        rho = np.zeros(ind.shape)
        y1, y2 = ind.yt[0] - ind.y0, ind.yt[1] - ind.y0
        rho[:24, y1:y1 + 2, 5:7] = rho[:24, y2:y2 + 2, 5:7] = 1
        rho[22:24, y1:y2 + 2, 5:7] = 1
    elif Path(a.design).name.startswith("rho_"):
        rho = (np.load(a.design) > 0.5).astype(float)
    else:
        ind.cfg.beta = a.beta
        with torch.no_grad():
            rho = (ind.physical(torch.as_tensor(np.load(a.design), dtype=torch.float64).reshape(ind.shape))
                   .numpy() > 0.5).astype(float)
    _, fem_res = fem_binary(cfg, rho, freqs)
    fdtd_res = fdtd_binary(ind, rho, freqs, a.nsteps)
    res = dict(design=a.design, fem=fem_res, fdtd=fdtd_res, nsteps=a.nsteps,
               dL_rel=[abs(p["L_nH"] - q["L_nH"]) / abs(p["L_nH"]) for p, q in zip(fem_res, fdtd_res)])
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
