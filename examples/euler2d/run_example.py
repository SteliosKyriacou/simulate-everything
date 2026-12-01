"""Reproduce everything in examples/euler2d/results/:

  python examples/euler2d/run_example.py            (~5 min on one CPU core-set)

1. Euler flow around the Bézier-fitted NACA 4412 hydrofoil at alpha = 4 deg (160 x 48 O-grid)
2. adjoint gradients of CL, CD, CM w.r.t. all 10 control-point ordinates + alpha
3. gradient verification: adjoint vs. tangent (forward) vs. central finite differences, every component
4. grid convergence (80x24, 160x48, 320x96) + panel-method lift on the identical geometry
5. figures + REPORT data (summary.json, gradients.csv, gradient_verification.csv, grid_convergence.csv)
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from panel import hess_smith  # noqa: E402
from sim import CONFIGS  # noqa: E402
from solver import Config, Hydrofoil, baseline_params  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
ALPHA = 4.0
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#1f1f1f", "#6b6b6b"
DIVERGING = LinearSegmentedColormap.from_list("div", [BLUE, "#e9e9e9", ORANGE])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "figure.dpi": 130})


def panel_cl(p) -> tuple[float, np.ndarray, np.ndarray]:
    xs = Hydrofoil(Config(ni=600, nj=12)).surface(p).numpy()
    pts = np.vstack([xs, xs[:1]])[::-1]
    cl, cp, mid = hess_smith(pts[:, 0], pts[:, 1], ALPHA)
    return cl, cp, mid


def main():
    log = {}
    cfg = Config(**CONFIGS["default"])
    h = Hydrofoil(cfg)
    p = baseline_params(cfg, ALPHA)
    names = ["y_upper", "y_lower", "alpha_deg"]

    # 1. flow
    t0 = time.time()
    Q, z, info = h.solve(p, verbose=True)
    t_solve = time.time() - t0
    out = {k: float(v) for k, v in h.outputs(Q, p, z).items()}
    print("flow:", out, f"{t_solve:.1f}s")

    # 2. adjoint gradients
    vals, g, ginfo = h.gradients(Q, z, p, ("CL", "CD", "CM"))
    print(f"adjoint: {ginfo['seconds']:.2f}s for 3 outputs x 11 parameters")

    # 3. verification of every component
    t0 = time.time()
    gt = h.tangent(Q, z, p, ("CL", "CD", "CM"), names)
    t_tan = time.time() - t0
    eps, rows = 1e-4, []
    for k in names:
        for i in range(p[k].numel()):
            v = []
            for s in (1, -1):
                pk = p[k].clone().reshape(-1)
                pk[i] += s * eps
                q = {**p, k: pk.reshape(p[k].shape)}
                Q2, z2, inf2 = h.solve(q, Q0=Q, z0=z)
                assert inf2.converged
                v.append({kk: float(vv) for kk, vv in h.outputs(Q2, q, z2).items()})
            for o in ("CL", "CD", "CM"):
                fd = (v[0][o] - v[1][o]) / (2 * eps)
                ad = float(g[o][k].reshape(-1)[i])
                tg = float(gt[o][k].reshape(-1)[i])
                rows.append({"output": o, "param": f"{k}[{i}]" if p[k].numel() > 1 else k, "adjoint": ad,
                             "tangent": tg, "finite_difference": fd,
                             "rel_err_adj_vs_tan": abs(ad - tg) / max(abs(ad), 1e-14),
                             "rel_err_adj_vs_fd": abs(ad - fd) / max(abs(ad), abs(fd), 1e-14)})
    with open(OUT / "gradient_verification.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "gradients.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["parameter", "value", "dCL/dparam", "dCD/dparam", "dCM/dparam"])
        for k in names:
            for i in range(p[k].numel()):
                lab = f"{k}[{i}]" if p[k].numel() > 1 else k
                w.writerow([lab, float(p[k].reshape(-1)[i])] + [float(g[o][k].reshape(-1)[i]) for o in ("CL", "CD", "CM")])
    max_fd = {o: max(r["rel_err_adj_vs_fd"] for r in rows if r["output"] == o) for o in ("CL", "CD", "CM")}
    max_tan = max(r["rel_err_adj_vs_tan"] for r in rows)
    print("max rel err adjoint vs FD:", max_fd, " vs tangent:", max_tan)

    # 4. grid convergence
    cl_panel, cp_panel, mid_panel = panel_cl(p)
    grid = []
    for lvl in ("coarse", "default", "fine"):
        c = Config(**CONFIGS[lvl])
        hh = h if lvl == "default" else Hydrofoil(c)
        if lvl == "default":
            QQ, zz, ii, tt = Q, z, info, t_solve
        else:
            t1 = time.time()
            QQ, zz, ii = hh.solve(p)
            tt = time.time() - t1
        o = {k: float(v) for k, v in hh.outputs(QQ, p, zz).items()}
        t1 = time.time()
        _, gg, _ = hh.gradients(QQ, zz, p, ("CL", "CD"))
        ta = time.time() - t1
        grid.append({"level": lvl, "ni": c.ni, "nj": c.nj, "cells": c.ni * c.nj, "unknowns": 3 * c.ni * c.nj + 1,
                     "CL": o["CL"], "CD": o["CD"], "CM": o["CM"], "newton_iterations": ii.iterations,
                     "solve_s": round(tt, 1), "adjoint_s": round(ta, 2),
                     "dCL_dalpha_per_rad": float(gg["CL"]["alpha_deg"]) * 180 / math.pi})
        print(grid[-1])
    with open(OUT / "grid_convergence.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)

    summary = {
        "case": "Bezier-fitted NACA 4412 hydrofoil, incompressible Euler, alpha = 4 deg, U = 1, chord = 1, rho = 1",
        "grid": {"ni": cfg.ni, "nj": cfg.nj, "far_field_radius_chords": cfg.r_far, "first_cell": cfg.d_wall},
        "results": out, "panel_method_CL_same_geometry": cl_panel,
        "newton": {"iterations": info.iterations, "final_residual": info.residual_history[-1], "seconds": round(t_solve, 1)},
        "adjoint": {"seconds_3_outputs": round(ginfo["seconds"], 2), "adjoint_relative_residual": ginfo["adjoint_relative_residual"]},
        "tangent_seconds_3_outputs_11_params": round(t_tan, 1),
        "control_points": {"x": list(cfg.x_ctrl), "y_upper": [0] + p["y_upper"].tolist() + [0],
                           "y_lower": [0] + p["y_lower"].tolist() + [0]},
        "gradients": {o: {k: g[o][k].reshape(-1).tolist() for k in names} for o in ("CL", "CD", "CM")},
        "gradient_check": {"max_rel_err_adjoint_vs_central_FD": max_fd, "max_rel_err_adjoint_vs_tangent": max_tan,
                           "fd_step": eps},
        "grid_convergence": grid,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))

    figures(h, p, Q, z, info, g, grid, cl_panel, cp_panel, mid_panel)
    print("wrote", OUT)


def figures(h, p, Q, z, info, g, grid, cl_panel, cp_panel, mid_panel):
    X = h.mesh(p).detach().numpy()
    xs = h.surface(p).detach().numpy()
    Pu, Pl = (P.detach().numpy() for P in h.control_points(p))

    # mesh
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, lim in zip(ax, ((-0.25, 1.35, -0.45, 0.45), (-35, 36, -31, 31))):
        for j in range(X.shape[1]):
            a.plot(np.r_[X[:, j, 0], X[0, j, 0]], np.r_[X[:, j, 1], X[0, j, 1]], color=GRAY, lw=0.3)
        for i in range(X.shape[0]):
            a.plot(X[i, :, 0], X[i, :, 1], color=GRAY, lw=0.3)
        a.fill(xs[:, 0], xs[:, 1], color=INK)
        a.set_xlim(lim[:2]); a.set_ylim(lim[2:]); a.set_aspect("equal"); a.grid(False)
    ax[0].set_title(f"O-grid {h.cfg.ni} x {h.cfg.nj} (near field)", loc="left", color=INK)
    ax[1].set_title(f"far field, R = {h.cfg.r_far:g} chords", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "mesh.png"); plt.close(fig)

    # Cp
    pw = h.wall_pressure(Q).detach().numpy()
    xf = 0.5 * (X[:, 0] + np.roll(X[:, 0], -1, 0))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(mid_panel[:, 0], cp_panel, color=ORANGE, lw=2, label=f"panel method (CL = {cl_panel:.4f})")
    ax.plot(xf[:, 0], pw / 0.5, "o", ms=3, color=BLUE, label=f"Euler {h.cfg.ni}x{h.cfg.nj} (CL = {grid[1]['CL']:.4f})")
    ax.invert_yaxis(); ax.set_xlabel("x / c"); ax.set_ylabel("Cp")
    ax.set_title("Surface pressure, alpha = 4 deg", loc="left", color=INK)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "cp.png"); plt.close(fig)

    # pressure field + velocity magnitude
    _, _, _, cen = h.metrics(p)
    cen = cen.detach().numpy()
    Qn = Q.detach().numpy()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    cc = np.concatenate([cen, cen[:1]], 0)
    pc = np.concatenate([Qn[..., 0], Qn[:1, :, 0]], 0) / 0.5
    lev = np.linspace(-1.2, 1.0, 23)
    cs = ax.contourf(cc[..., 0], cc[..., 1], np.clip(pc, -1.2, 1.0), levels=lev, cmap=DIVERGING, extend="both")
    ax.fill(xs[:, 0], xs[:, 1], color=INK)
    ax.set_xlim(-0.4, 1.6); ax.set_ylim(-0.5, 0.55); ax.set_aspect("equal"); ax.grid(False)
    fig.colorbar(cs, ax=ax, label="Cp", shrink=0.85)
    ax.set_title("Pressure coefficient, alpha = 4 deg", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "pressure_field.png"); plt.close(fig)

    # gradients: grouped bars per control point (upper / lower surface)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    xc = list(h.cfg.x_ctrl)[1:-1]
    labels = [f"P{i + 1}\nx={x:g}" for i, x in enumerate(xc)]
    idx = np.arange(len(xc))
    for a, o in zip(axs, ("CL", "CD")):
        gu, gl = g[o]["y_upper"].numpy(), g[o]["y_lower"].numpy()
        a.bar(idx - 0.2, gu, 0.38, color=BLUE, label="upper surface")
        a.bar(idx + 0.2, gl, 0.38, color=ORANGE, label="lower surface")
        a.axhline(0, color=INK2, lw=0.8)
        a.set_xticks(idx, labels)
        a.set_ylabel(f"d{o} / d y_k")
        a.set_title(f"d{o}/d(control-point ordinate)    d{o}/d alpha = {float(g[o]['alpha_deg']):+.4g} /deg",
                    loc="left", color=INK, fontsize=10)
        a.grid(axis="x", visible=False)
    axs[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "gradients.png"); plt.close(fig)

    # control polygon + shape
    fig, a = plt.subplots(figsize=(9, 3.2))
    a.plot(xs[:, 0], xs[:, 1], color=INK, lw=1.5)
    a.plot(Pu[:, 0], Pu[:, 1], "o--", color=BLUE, lw=0.9, ms=5, label="upper control polygon")
    a.plot(Pl[:, 0], Pl[:, 1], "o--", color=ORANGE, lw=0.9, ms=5, label="lower control polygon")
    a.set_aspect("equal"); a.legend(frameon=False, loc="upper right"); a.set_xlabel("x / c")
    a.set_title("Bezier parameterisation (degree 6 per surface; ends and x-positions fixed)", loc="left", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "geometry.png"); plt.close(fig)

    # Newton + grid convergence
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].semilogy(info.residual_history, "o-", color=BLUE, ms=4, lw=2)
    ax[0].set_xlabel("Newton iteration"); ax[0].set_ylabel("|R|"); ax[0].set_title("Pseudo-transient Newton", loc="left", color=INK)
    hh = [1 / math.sqrt(r["cells"]) for r in grid]
    ax[1].plot(hh, [r["CL"] for r in grid], "o-", color=BLUE, lw=2, ms=6, label="Euler")
    ax[1].axhline(cl_panel, color=ORANGE, lw=1.5, ls="--", label="panel method")
    ax[1].set_xlabel("h = 1/sqrt(cells)"); ax[1].set_ylabel("CL"); ax[1].legend(frameon=False)
    ax[1].set_title("Lift vs. grid", loc="left", color=INK); ax[1].set_xlim(0, None)
    ax[2].plot(hh, [r["CD"] for r in grid], "o-", color=ORANGE, lw=2, ms=6)
    ax[2].axhline(0, color=INK2, lw=1)
    ax[2].set_xlabel("h = 1/sqrt(cells)"); ax[2].set_ylabel("CD (numerical; exact = 0)")
    ax[2].set_title("Drag vs. grid", loc="left", color=INK); ax[2].set_xlim(0, None)
    fig.tight_layout(); fig.savefig(OUT / "convergence.png"); plt.close(fig)


if __name__ == "__main__":
    main()
