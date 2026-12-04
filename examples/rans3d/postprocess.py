"""Figures and compact data for results/ from a stored solution.

    python postprocess.py <tag> [solution.pt]        figures: Cp vs experiment, upper-surface Cp, geometry,
                                                    gradient maps (if results/<tag>_gradients.npz exists)
    python postprocess.py <tag> [solution.pt] --csv  only the compact data used by validate.py:
                                                    results/<tag>_cp_stations.csv, results/<tag>_coefficients.json
    python postprocess.py --validation-figure       results/cp_stations.png from those CSVs and the experiment

The solution file defaults to results/<tag>_solution.pt (written by run_case.py; large, not version controlled)."""
from __future__ import annotations

import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import sim
from mesh import SEMISPAN

BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#4a5568"


def load(tag, path=None):
    dat = torch.load(path or f"results/{tag}_solution.pt", weights_only=False, map_location="cpu")
    s = sim._sim({**dat["cfg"], "verbose": False})
    p = s.tensors(sim.default_params())
    with torch.no_grad():
        G = s.geometry(p)
    Q = dat["Q"].to(G["vol"].device)
    return s, p, G, Q, dat


def surface_cp(s, G, Q):
    with torch.no_grad():
        o = s.outputs(Q, G, detail=True)
    nw = s.cfg.mesh.nkw + 1
    return o["_cp"][:, :nw - 1].cpu().numpy(), o["_xw"][:, :nw - 1].cpu().numpy()


def fig_cp_stations(s, G, Q, tag):
    import csv
    cp, xw = surface_cp(s, G, Q)                       # (ni, nkw) on wall faces
    exp = list(csv.DictReader(open("data/m6_exp_cp.csv")))
    etas = [0.20, 0.44, 0.65, 0.80, 0.90, 0.96, 0.99]
    fig, axs = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    yk = xw[0, :, 1] / SEMISPAN
    out = {}
    for ax, eta in zip(axs.flat, etas):
        k = int(np.argmin(abs(yk - eta)))
        x = xw[:, k, 0]
        xle, xte = x.min(), x.max()
        xc = (x - xle) / (xte - xle)
        order = np.argsort(np.arange(len(xc)))
        ax.plot(xc[order], cp[order, k], "-", color=BLUE, lw=1.5, label=f"RANS-SST (η={yk[k]:.2f})")
        e = [r for r in exp if abs(float(r["eta_corrected"]) - eta) < 0.006]
        ax.plot([float(r["x_over_c"]) for r in e], [float(r["cp"]) for r in e], "o", color=ORANGE, ms=4,
                mfc="none", label="experiment (AGARD AR-138)")
        ax.invert_yaxis()
        ax.set_title(f"η = {eta}")
        ax.set_xlabel("x/c")
        ax.set_ylabel("Cp")
        ax.grid(alpha=0.3)
        out[eta] = float(yk[k])
    axs.flat[0].legend(fontsize=8)
    axs.flat[-1].axis("off")
    fig.suptitle(f"ONERA M6, M = {s.cfg.flow.mach}, α = {s.cfg.flow.alpha_deg}°, Re_MAC = 11.72e6 ({tag})")
    fig.savefig(f"results/{tag}_cp_stations.png", dpi=130)
    plt.close(fig)


def fig_surface(s, G, Q, tag):
    cp, xw = surface_cp(s, G, Q)
    ni = cp.shape[0]
    up = slice(0, ni // 2)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    sc = ax.tricontourf(xw[up, :, 0].ravel(), xw[up, :, 1].ravel(), cp[up].ravel(), levels=40, cmap="RdBu")
    plt.colorbar(sc, label="Cp (upper surface)")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Upper-surface pressure (λ-shock pattern)")
    fig.savefig(f"results/{tag}_upper_cp.png", dpi=130)
    plt.close(fig)


def fig_geometry(s, tag):
    p = s.tensors(sim.default_params())
    with torch.no_grad():
        X = s.mesh.nodes(p["cp"], p["weights"]).cpu().numpy()
    cp = p["cp"].cpu().numpy()
    fig = plt.figure(figsize=(14, 5.5), constrained_layout=True)
    a1 = fig.add_subplot(1, 2, 1, projection="3d")
    nw = s.cfg.mesh.nkw + s.cfg.mesh.ncap + 1
    W = X[:, 0, :nw]
    a1.plot_surface(W[..., 0], W[..., 1], W[..., 2], color="#cbd5e0", alpha=0.6, linewidth=0.2, edgecolor=GREY)
    for j in range(cp.shape[1]):
        P = np.concatenate([cp[:, j], cp[:1, j]])
        a1.plot(P[:, 0], P[:, 1], P[:, 2], "o-", color=ORANGE, ms=2.5, lw=0.8)
    a1.set_box_aspect((1.0, 1.25, 0.25))
    a1.set_title("NURBS control net (orange) and wing surface")
    a2 = fig.add_subplot(1, 2, 2)
    k = s.cfg.mesh.nkw // 3
    Y = X[:, :, k]
    for j in range(0, Y.shape[1], 1):
        a2.plot(np.append(Y[:, j, 0], Y[0, j, 0]), np.append(Y[:, j, 2], Y[0, j, 2]), color=GREY, lw=0.3)
    for i in range(Y.shape[0]):
        a2.plot(Y[i, :, 0], Y[i, :, 2], color=GREY, lw=0.3)
    x0, x1 = Y[:, 0, 0].min(), Y[:, 0, 0].max()
    c = x1 - x0
    a2.set_xlim(x0 - 0.15 * c, x1 + 0.15 * c)
    a2.set_ylim(-0.4 * c, 0.4 * c)
    a2.set_aspect("equal")
    a2.set_title(f"mesh section k = {k} (O-grid, {s.cfg.mesh.ni} x {s.cfg.mesh.nj})")
    fig.savefig(f"results/{tag}_geometry_mesh.png", dpi=130)
    plt.close(fig)


def fig_gradients(tag):
    g = np.load(f"results/{tag}_gradients.npz")
    p = sim.default_params()
    cp = p["cp"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for ax, o in zip(axs, ("CL", "CD", "CM")):
        gz = g[f"{o}_cp"][..., 2]                               # d o / d z of each control point
        v = np.abs(gz).max()
        sc = ax.scatter(cp[..., 0].ravel(), cp[..., 1].ravel(), c=gz.ravel(), cmap="RdBu_r", vmin=-v, vmax=v,
                        s=40 + 0 * gz.ravel(), edgecolor=GREY, linewidth=0.3)
        plt.colorbar(sc, ax=ax)
        ax.set_title(f"d{o}/dz of each NURBS control point")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
    fig.savefig(f"results/{tag}_gradients.png", dpi=130)
    plt.close(fig)


ETAS = [0.20, 0.44, 0.65, 0.80, 0.90, 0.96, 0.99]


def export_cp(s, G, Q, dat, tag):
    """Wall Cp along the O-grid lines (constant NURBS u) at the 7 measurement stations, linearly interpolated
    in span between the two neighbouring cell rows, and the force coefficients of the stored solution."""
    import csv
    cp, xw = surface_cp(s, G, Q)                       # (ni, nkw) wall faces: cp, face centres
    ni = cp.shape[0]
    eta = xw[:, :, 1] / SEMISPAN
    p = s.tensors(sim.default_params())
    with torch.no_grad():
        Xn = s.mesh.surface(p["cp"], p["weights"]).cpu().numpy()     # wall nodes (ni, nkw + 1, 3)
    eta_n = Xn[:, :, 1] / SEMISPAN
    with open(f"results/{tag}_cp_stations.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "eta", "i", "surface", "x_over_c", "cp"])
        for st, e in enumerate(ETAS, 1):
            x, c = np.empty(ni), np.empty(ni)
            for i in range(ni):
                k = int(np.clip(np.searchsorted(eta[i], e) - 1, 0, eta.shape[1] - 2))
                t = (e - eta[i, k]) / (eta[i, k + 1] - eta[i, k])
                x[i] = (1 - t) * xw[i, k, 0] + t * xw[i, k + 1, 0]
                c[i] = (1 - t) * cp[i, k] + t * cp[i, k + 1]
            # local chord from the wall NODES of the section at this eta (LE = min x, TE = max x); face
            # centres would shorten the chord by half a cell at the leading and trailing edges
            xn = np.empty(ni)
            for i in range(ni):
                k = int(np.clip(np.searchsorted(eta_n[i], e) - 1, 0, eta_n.shape[1] - 2))
                t = (e - eta_n[i, k]) / (eta_n[i, k + 1] - eta_n[i, k])
                xn[i] = (1 - t) * Xn[i, k, 0] + t * Xn[i, k + 1, 0]
            xc = (x - xn.min()) / (xn.max() - xn.min())
            for i in range(ni):
                w.writerow([st, e, i, "upper" if i < ni // 2 else "lower", f"{xc[i]:.6f}", f"{c[i]:.6f}"])
    m = s.cfg.mesh
    out = {"tag": tag, "cells": int(G["vol"].numel()), "mesh": [m.ni, m.nj, m.nk],
           "flow": {"mach": s.cfg.flow.mach, "alpha_deg": s.cfg.flow.alpha_deg,
                    "re_per_length": s.cfg.flow.re_per_length},
           "coefficients": dat["out"]}
    info = solve_info(dat, tag)
    if info:
        out["solve"] = info
    json.dump(out, open(f"results/{tag}_coefficients.json", "w"), indent=1)


def solve_info(dat, tag):
    """Convergence of the stored solve: from the solution file (run_case.py stores it), else from the RESULT line
    of results/<tag>.log (solutions written before run_case.py stored it)."""
    if "info" in dat:
        return dat["info"]
    try:
        line = [l for l in open(f"results/{tag}.log") if l.startswith(f"RESULT {tag} ")][-1].split()
    except (OSError, IndexError):
        return None
    return {"converged": line[line.index("converged") + 1] == "True",
            "newton_iterations": int(line[line.index("iters") + 1]), "seconds": float(line[line.index("time") + 1])}


def fig_cp_validation():
    """Cp at the 7 stations: coarse, default and fine_le grids (cached CSVs) vs AGARD AR-138 test 2308; the RMS
    in each title is the one of the validation grid (results/VALIDATION.json)."""
    import csv
    import os
    exp = list(csv.DictReader(open("data/m6_exp_cp.csv")))
    vj = json.load(open("results/VALIDATION.json"))
    val = {c["name"]: c for c in vj["cases"]}
    grids = [("coarse", "coarse grid (0.12M cells)", "#f47230", (0, (4, 2)), 1.2),
             ("default", "default grid (0.97M cells)", "#257de0", "-", 1.6),
             ("fine_le", "fine_le grid (1.08M cells, LE-clustered)", "#1a1a1a", "-", 1.1)]
    grids = [g for g in grids if os.path.exists(f"results/{g[0]}_cp_stations.csv")]
    data = {t: list(csv.DictReader(open(f"results/{t}_cp_stations.csv"))) for t, *_ in grids}
    fig, axs = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True, sharey=True)
    for st, ax in enumerate(axs.flat[:7], 1):
        for t, lab, col, ls, lw in grids:
            for surf in ("upper", "lower"):
                r = sorted((float(q["x_over_c"]), float(q["cp"])) for q in data[t]
                           if int(q["station"]) == st and q["surface"] == surf)
                x, c = np.array(r).T
                ax.plot(x, c, color=col, ls=ls, lw=lw, label=lab if surf == "upper" else None)
        e = [q for q in exp if int(q["section"]) == st]
        ax.plot([float(q["x_over_c"]) for q in e], [float(q["cp"]) for q in e], "o", ms=4.5, mfc="none",
                mec="#333333", mew=1.0, label="experiment (AGARD AR-138)")
        eta = float(e[0]["eta_corrected"])
        name = next(k for k in val if k.startswith(f"ONERA M6 Cp, station {st} "))
        ax.set_title(f"η = {eta:.2f}   RMS ΔCp = {val[name]['error']:.3f} ({vj.get('grid', 'default')})", fontsize=10)
        ax.set_xlabel("x/c")
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0, 0].invert_yaxis()
    axs[0, 0].set_ylabel("Cp")
    axs[1, 0].set_ylabel("Cp")
    h, l = axs[0, 0].get_legend_handles_labels()
    axs.flat[-1].axis("off")
    axs.flat[-1].legend(h, l, loc="center", frameon=False)
    fig.suptitle("ONERA M6, M = 0.8395, α = 3.06°, Re_MAC = 11.72e6: RANS-SST vs experiment")
    fig.savefig("results/cp_stations.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    if "--validation-figure" in sys.argv:
        fig_cp_validation()
        sys.exit(0)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tag = args[0]
    s, p, G, Q, dat = load(tag, args[1] if len(args) > 1 else None)
    if "--csv" in sys.argv:
        export_cp(s, G, Q, dat, tag)
        print(json.dumps(dat["out"]))
        sys.exit(0)
    fig_geometry(s, tag)
    fig_cp_stations(s, G, Q, tag)
    fig_surface(s, G, Q, tag)
    try:
        fig_gradients(tag)
    except FileNotFoundError:
        pass
    print(json.dumps(dat["out"]))
