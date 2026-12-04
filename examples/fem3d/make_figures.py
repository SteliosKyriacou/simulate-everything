"""Figures for results/REPORT.md: S-parameter comparisons with measurements and commercial solvers, and field plots.

    python make_figures.py sparams     # from results/*_sparams.csv (seconds)
    python make_figures.py fields      # re-solves one frequency per structure (a few minutes)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES, DATA = HERE / "results", HERE / "data"
import validate as V  # noqa: E402

FEM = "#1f5fbf"          # this solver
MEAS = "#111111"         # measurement
TOOLS = {"HFSS": "#d1495b", "CST_MWS": "#edae49", "MOMENTUM": "#00798c", "FEKO": "#8d6a9f", "IE3D": "#66a182",
         "MAGMAS": "#9e9e9e"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 1.6})


def fig_patch():
    f, S = V.load_s("patch")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, c in TOOLS.items():
        tf, ts = V.read_curve(f"vandenbosch2011_fig8_homog_{k}.csv")
        ax.plot(tf, ts, color=c, lw=1.0, alpha=0.9, label=k.replace("_MWS", " MWS").replace("MOMENTUM", "Momentum"))
    mf, ms = V.read_curve("vandenbosch2011_fig8_homog_meas.csv")
    ax.plot(mf, ms, color=MEAS, lw=2.0, ls="--", label="measured")
    ax.plot(f, V.db(S[:, 0, 0]), color=FEM, lw=2.4, label="fem3d (this solver)")
    ax.axhline(-10, color="#999999", lw=0.8, ls=":")
    ax.set(xlim=(4.5, 6.5), ylim=(-25, 0), xlabel="frequency (GHz)", ylabel="|S11| (dB)",
           title="Inset-fed patch on RO4003: |S11| vs measurement and six commercial solvers")
    ax.legend(ncol=3, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(RES / "patch_s11.png", dpi=160)


def fig_iris():
    f, S = V.load_s("iris")
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    for n, sty in (("S11", "-"), ("S21", "-")):
        hf, hs = V.read_curve(f"lin2022_{n}_sim.csv")
        ax.plot(hf, hs, color=TOOLS["HFSS"], lw=1.0, ls=":", label=f"{n} HFSS (authors)")
        mf, ms = V.read_curve(f"lin2022_{n}_meas.csv")
        ax.plot(mf, ms, color=MEAS, lw=1.6, ls="--", label=f"{n} measured")
    ax.plot(f, V.db(S[:, 0, 0]), color=FEM, lw=2.2, label="S11 fem3d")
    ax.plot(f, V.db(S[:, 1, 0]), color="#6aa0e8", lw=2.2, label="S21 fem3d")
    ax.set(xlim=(266, 320), ylim=(-70, 2), xlabel="frequency (GHz)", ylabel="|S| (dB)",
           title="300 GHz WR-3.4 six-pole iris filter")
    ax.legend(fontsize=8, ncol=2, loc="lower center")
    ax = axs[1]
    fi, si = V.read_curve("lin2022_S21_meas_inset.csv")
    ax.plot(fi, si, color=MEAS, lw=1.6, ls="--", label="measured")
    ax.plot(f, V.db(S[:, 1, 0]), color=FEM, lw=2.2, label="fem3d (σ fitted to straight guide)")
    ax.set(xlim=(276, 310), ylim=(-10, 0), xlabel="frequency (GHz)", ylabel="|S21| (dB)", title="pass band")
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(RES / "iris_sparams.png", dpi=160)


def fig_lowpass():
    import csv
    f, S = V.load_s("lowpass")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    tr = np.loadtxt(HERE.parent / "fdtd" / "data" / "sheen1990_lpf_s21_measured.csv", delimiter=",", skiprows=1)
    ax.plot(tr[:, 0], tr[:, 1], color="#888888", lw=1.0, ls="--", marker=".", ms=4,
            label="measured |S21| (coarse 9-vertex re-trace, SLAC-PUB-10267)")
    ax.plot(f, V.db(S[:, 0, 0]), color="#6aa0e8", lw=1.6, label="|S11| fem3d")
    ax.plot(f, V.db(S[:, 1, 0]), color=FEM, lw=2.4, label="|S21| fem3d")
    rd = list(csv.DictReader(open(DATA / "sheen1991_lpf_read.csv")))
    xs = [float(r["freq_GHz"]) for r in rd]
    ax.errorbar(xs, [-10] * len(xs), xerr=[0.3, 0.3, 0.5], fmt="o", color=MEAS, ms=6, capsize=3,
                label="measured −10 dB crossings (Sheen 1991) ± tolerance")
    ax.axvspan(18, 20, color="#f2f2f2", zorder=0)
    ax.text(18.1, -48, "beyond analyser\nrating (18 GHz)", fontsize=8, color="#666666")
    ax.set(xlim=(0, 20), ylim=(-50, 2), xlabel="frequency (GHz)", ylabel="|S| (dB)",
           title="Microstrip low-pass filter (Sheen et al. 1990)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(RES / "lowpass_sparams.png", dpi=160)


# ------------------------------------------------------------------ fields
def slice_plot(ax, pr, x, axis, value, plane_axes, column=0, comp=None, outline=None, title=""):
    import torch
    from problem import field_at_centroids
    m = pr.mesh
    E = field_at_centroids(pr, x, column=column).abs().numpy() if comp is None else \
        field_at_centroids(pr, x, column=column)[:, comp].abs().numpy()
    if comp is None:
        E = np.linalg.norm(E, axis=1)
    X = m.nodes.numpy()[m.tets.numpy()]
    lo, hi = X[:, :, axis].min(1), X[:, :, axis].max(1)
    sel = (lo <= value) & (hi >= value) & np.isin(m.tet_tag.numpy(), [1, 2])
    c = X[sel].mean(1)
    tri = mtri.Triangulation(c[:, plane_axes[0]] * 1e3, c[:, plane_axes[1]] * 1e3)
    v = E[sel]
    v = v / np.percentile(v, 99.5)
    cs = ax.tricontourf(tri, np.clip(v, 0, 1), levels=np.linspace(0, 1.0001, 21), cmap="Blues")
    if outline:
        for r in outline:
            ax.plot([r[0], r[1], r[1], r[0], r[0]], [r[2], r[2], r[3], r[3], r[2]], color="#d1495b", lw=0.8)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    return cs


def fig_fields():
    import run_validation as RV
    import torch  # noqa: F401
    mm = 1e-3
    # patch at the computed resonance
    m, pr = RV.patch_problem()
    c = RV.PATCH
    S, x = pr.sparams(5.345e9, return_fields=True)
    L1, L2, W, Ws, H, d = c["L1"] / mm, c["L2"] / mm, c["W"] / mm, c["Ws"] / mm, c["H"] / mm, c["d"] / mm
    g = (W - 2 * H - Ws) / 2
    outline = [(0, L1 + L2, -Ws / 2, Ws / 2), (L1, L1 + W, -W / 2, W / 2)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    cs = slice_plot(axs[0], pr, x, 2, c["d"] / 2, (0, 1), comp=2, outline=outline,
                    title="patch, 5.345 GHz: |Ez| in the substrate (z = d/2)")
    axs[0].set(xlim=(0, 70), ylim=(-30, 30), xlabel="x (mm)", ylabel="y (mm)")
    slice_plot(axs[1], pr, x, 1, 0.0, (0, 2), outline=None, title="|E| in the symmetry plane y = 0")
    axs[1].set(xlim=(0, 85), ylim=(0, 40), xlabel="x (mm)", ylabel="z (mm)")
    axs[1].axhline(d, color="#d1495b", lw=0.6)
    fig.colorbar(cs, ax=axs, shrink=0.8, label="normalised magnitude")
    fig.savefig(RES / "patch_fields.png", dpi=160, bbox_inches="tight")
    # 3-D view: |Ez| under the patch as a surface, metal outline
    E = __import__("problem").field_at_centroids(pr, x)[:, 2].abs().numpy()
    X = m.nodes.numpy()[m.tets.numpy()]
    sel = (X[:, :, 2].min(1) <= c["d"] / 2) & (X[:, :, 2].max(1) >= c["d"] / 2) & (m.tet_tag.numpy() == 2)
    cc = X[sel].mean(1) / mm
    v = E[sel] / np.percentile(E[sel], 99.5)
    keep = (cc[:, 0] > 20) & (cc[:, 0] < 55) & (np.abs(cc[:, 1]) < 17)
    fig = plt.figure(figsize=(7.5, 5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_trisurf(cc[keep, 0], cc[keep, 1], np.clip(v[keep], 0, 1), cmap="Blues", linewidth=0, antialiased=True)
    for r in outline:
        ax.plot([r[0], r[1], r[1], r[0], r[0]], [r[2], r[2], r[3], r[3], r[2]], [0.0] * 5, color="#d1495b", lw=1.2)
    ax.set(xlabel="x (mm)", ylabel="y (mm)", zlabel="|Ez| (normalised)",
           title="Patch at resonance (5.345 GHz): |Ez| in the substrate\n(red: metal outline in the plane)")
    ax.view_init(elev=32, azim=-60)
    fig.savefig(RES / "patch_field_3d.png", dpi=160, bbox_inches="tight")
    del pr, m
    # low-pass: pass band and stop band
    m, pr = RV.lowpass_problem()
    c = RV.LPF
    Ls, Wsec, off, Lf, ws = c["Ls"] / mm, c["Wsec"] / mm, c["off"] / mm, c["Lf"] / mm, c["ws"] / mm
    outline = [(0, Ls, Lf, Lf + Wsec), (off, off + ws, 0, Lf), (Ls - off - ws, Ls - off, Lf + Wsec, 2 * Lf + Wsec)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, fr, tt in zip(axs, (3e9, 8e9, 14e9), ("3 GHz, pass band", "8 GHz, stop band", "14 GHz, second pass band")):
        S, x = pr.sparams(fr, return_fields=True)
        cs = slice_plot(ax, pr, x, 2, c["d"] / 2, (0, 1), column=0, comp=2, outline=outline,
                        title=f"{tt}\n|Ez| at z = d/2, |S21| = {abs(complex(S[1,0])):.2f}")
        ax.set(xlim=(-8, 28), ylim=(0, 19.5), xlabel="x (mm)", ylabel="y (mm)")
    fig.suptitle("Low-pass filter, driven from port 1 (top)", fontsize=11)
    fig.colorbar(cs, ax=axs, shrink=0.8, label="normalised magnitude")
    fig.savefig(RES / "lowpass_fields.png", dpi=160, bbox_inches="tight")
    del pr, m
    # iris filter: in band and out of band, mid-height plane
    from geometry import iris_filter
    from problem import Problem, RectMode, WavePort
    I = RV.IRIS
    um = 1e-6
    mi, _ = iris_filter(I["a"], I["b"], I["t"], [w * um for w in I["W"]], [v * um for v in I["L"]], I["feed"],
                        fillet=I["fillet"], h_max=I["h"])
    Li = float(mi.nodes[:, 2].max())
    pr = Problem(mi, {1: (1, 1)}, pec=["wall"], order=2,
                 ports=[WavePort("port1", [RectMode((0, 0, 0), (1, 0, 0), (0, 1, 0), I["a"], I["b"])]),
                        WavePort("port2", [RectMode((0, 0, Li), (1, 0, 0), (0, 1, 0), I["a"], I["b"])])])
    fig, axs = plt.subplots(2, 1, figsize=(11, 4.6))
    for ax, fr in zip(axs, (293e9, 262e9)):
        S, x = pr.sparams(fr, return_fields=True)
        cs = slice_plot(ax, pr, x, 1, I["b"] / 2, (2, 0), comp=1,
                        title=f"iris filter, {fr/1e9:.0f} GHz: |Ey| at mid height, |S21| = {abs(complex(S[1,0])):.3f}")
        ax.set(xlabel="z (mm)", ylabel="x (mm)")
    fig.colorbar(cs, ax=axs, shrink=0.8, label="normalised magnitude (port 1 at z = 0)")
    fig.savefig(RES / "iris_fields.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("sparams", "all"):
        fig_patch()
        fig_iris()
        fig_lowpass()
    if what in ("fields", "all"):
        fig_fields()
