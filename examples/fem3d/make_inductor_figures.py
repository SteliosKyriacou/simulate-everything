"""Figures of the inductor topology optimisation.

    python make_inductor_figures.py results/inductor/opt
history (L, beta, volume, snapshots of the density), the final design in 3-D coloured by current density, the
frequency sweep L(f), Q(f) up to self-resonance -> results/inductor/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inductor import IndConfig, Inductor  # noqa: E402
from problem import field_at_centroids  # noqa: E402

BLUE, ORANGE, GREY, INK = "#2a6fdb", "#e8833a", "#9a9a9a", "#333333"


def voxels(ax, rho, color=None, facecolors=None, alpha=1.0, edge=None):
    m = rho > 0.5
    fc = facecolors if facecolors is not None else np.where(m[..., None], np.array(matplotlib.colors.to_rgba(color, alpha)), 0)
    ax.voxels(m, facecolors=fc, edgecolor=edge, linewidth=0.1)


def frame(ax, ind, title):
    c = ind.cfg
    ax.set_box_aspect((c.nxd + 1, c.nyd, c.nzd))
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
    ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
    ax.set_title(title, fontsize=10)


def with_terminals(ind, rho):
    """Design block with the terminal column prepended at x = -1 (the side of both ports)."""
    c = ind.cfg
    t = np.zeros((1,) + ind.shape[1:])
    for y in ind.yt:
        t[0, y - ind.y0:y - ind.y0 + c.wt, :] = 1.0
    return np.concatenate([t, rho], 0), t


def current_density(ind, rho, f):
    """|J| per design voxel (A/m^2 per volt of excitation at port 1 with port 2 driven in antiphase)."""
    pr = ind.problem
    with torch.no_grad():
        pr.eps_tet = ind.eps_tet(torch.as_tensor(rho, dtype=torch.float64), f)
        S, x = pr.sparams(f, return_fields=True)
        E = field_at_centroids(pr, x[:, 0] - x[:, 1])                  # differential excitation
    sig = (1j * (pr.eps_tet - 1.0) * 2 * np.pi * f * 8.8541878128e-12).real   # sigma per tet
    J = (sig[:, None] * E).abs().pow(2).sum(1).sqrt().numpy()
    nx, ny, nz = ind.shape_all
    Jv = np.zeros(nx * ny * nz)
    np.add.at(Jv, ind.vox.numpy(), J / 6.0)
    Jv = Jv.reshape(nx, ny, nz)
    c = ind.cfg
    return Jv[ind.x_t:ind.x0 + c.nxd, ind.y0:ind.y0 + c.nyd, ind.z0:ind.z0 + c.nzd]


def main(run):
    run = Path(run)
    out = run.parent
    cj = json.loads((run / "config.json").read_text())
    cfg = IndConfig(**cj["cfg"])
    ind = Inductor(cfg)
    H = np.load(run / "history.npz")
    an = json.loads((run / "analysis.json").read_text())
    rho_b = np.load(run / "rho_binary.npy")

    # ---- history with snapshots
    its = np.arange(len(H["L"]))
    snaps = [0, len(its) // 8, len(its) // 4, len(its) // 2, len(its) - 1]
    fig = plt.figure(figsize=(13, 6.4))
    ax = fig.add_axes([0.06, 0.56, 0.88, 0.38])
    ax.plot(its, H["L"], color=BLUE, lw=2, label="objective: KS-min of eroded / dilated L")
    ok = ~np.isnan(H["L_blue"])
    ax.plot(its[ok], H["L_blue"][ok], "o", ms=4, color=ORANGE, label="blueprint L")
    ax.set_ylabel("L at %.0f GHz (nH)" % (cfg.f0 / 1e9))
    ax.set_xlabel("iteration")
    lo = max(np.nanmin(H["L"]), 0)
    ax.set_ylim(lo, 1.08 * np.nanmax(H["L_blue"]))
    for b in np.unique(H["beta"]):
        i0 = int(np.argmax(H["beta"] == b))
        ax.axvline(i0, color=GREY, lw=0.6, ls=":")
        ax.text(i0 + 1, ax.get_ylim()[0] + 0.03 * np.diff(ax.get_ylim())[0], "β=%g" % b, fontsize=8, color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    for k, s in enumerate(snaps):
        a3 = fig.add_axes([0.02 + k * 0.196, 0.02, 0.19, 0.42], projection="3d")
        r = H["rho"][s].astype(float)
        r_t, _ = with_terminals(ind, r)
        cols = np.zeros(r_t.shape + (4,))
        cols[..., :3] = matplotlib.colors.to_rgb(BLUE)
        cols[..., 3] = 0.9
        cols[0, ..., :3] = matplotlib.colors.to_rgb(ORANGE)
        ax3m = r_t > 0.5
        a3.voxels(ax3m, facecolors=cols, edgecolor=None)
        frame(a3, ind, "it %d   L=%.2f nH" % (s, H["L"][s]))
        a3.view_init(32, -125)
    fig.savefig(out / "inductor_history.png", dpi=130)
    plt.close(fig)

    # ---- final design vs conventional loop, current density
    ref = np.load(run / "rho_reference.npy")
    cmap = plt.get_cmap("viridis")
    rows = [(rho_b, "Topology-optimised (random start)", an["binary"]),
            (ref, "Perimeter loop, 2 x 2 voxel wire (4x the copper)", an["reference_loop"])]
    if (run / "rho_reference_1x1.npy").exists():
        r11 = json.loads((run / "reference_1x1.json").read_text())
        rows.append((np.load(run / "rho_reference_1x1.npy"), "Perimeter loop, 1 x 1 voxel wire (same copper)",
                     r11["order1"]))
    nr = len(rows)
    fig = plt.figure(figsize=(13, 4.8 * nr))
    for r_i, (rho, name, o) in enumerate(rows):
        J = current_density(ind, rho, cfg.f0)
        r_t, _ = with_terminals(ind, rho)
        m = r_t > 0.5
        Jn = np.log10(np.maximum(J / J[m].max(), 1e-3))
        cols = cmap((Jn + 3) / 3)
        for k, (el, az, t) in enumerate([(30, -125, "view from the terminal side"), (30, 55, "opposite side"),
                                         (89.9, -90, "top view")]):
            a3 = fig.add_axes([0.0 + k * 0.31, 1 - (r_i + 1) / nr + 0.01, 0.31, 0.84 / nr], projection="3d")
            a3.voxels(m, facecolors=cols, edgecolor="#00000020", linewidth=0.05)
            frame(a3, ind, t)
            a3.view_init(el, az)
        fig.text(0.02, 1 - r_i / nr - 0.045 / nr * 2, f"{name}:  L = {o['L_nH']:.2f} nH at {cfg.f0 / 1e9:.0f} GHz,  "
                 f"metal {100 * float(rho.mean()):.1f} % of the design box", fontsize=11, weight="bold")
    cax = fig.add_axes([0.94, 0.3, 0.012, 0.4])
    sm = matplotlib.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(-3, 0))
    fig.colorbar(sm, cax=cax).set_label("log10 |J| / max  (differential drive)")
    fig.savefig(out / "inductor_design.png", dpi=120)
    plt.close(fig)

    # ---- frequency sweep
    sw = an["sweep"]
    f = np.array([s["f"] for s in sw]) / 1e9
    L = np.array([s["L_nH"] for s in sw])
    Q = np.array([s["Q"] for s in sw])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    pos = L > 0
    a1.semilogx(f[pos], L[pos], "o-", color=BLUE, lw=2, ms=4, label="topology-optimised")
    rs = an.get("reference_sweep")
    if rs:
        fr = np.array([q["f"] for q in rs]) / 1e9
        Lr_ = np.array([q["L_nH"] for q in rs])
        Qr_ = np.array([q["Q"] for q in rs])
        pr_ = Lr_ > 0
        a1.semilogx(fr[pr_], Lr_[pr_], "s--", color=GREY, lw=1.5, ms=4, label="perimeter loop, 2x2 wire")
        a2.semilogx(fr[pr_], Qr_[pr_], "s--", color=GREY, lw=1.5, ms=4, label="perimeter loop, 2x2 wire")
    p11 = run / "reference_1x1.json"
    if p11.exists():
        s11 = json.loads(p11.read_text())["sweep"]
        f11 = np.array([q["f"] for q in s11]) / 1e9
        L11 = np.array([q["L_nH"] for q in s11])
        Q11 = np.array([q["Q"] for q in s11])
        k11 = L11 > 0
        a1.semilogx(f11[k11], L11[k11], "^:", color=ORANGE, lw=1.5, ms=4, label="perimeter loop, same copper")
        a2.semilogx(f11[k11], Q11[k11], "^:", color=ORANGE, lw=1.5, ms=4, label="perimeter loop, same copper")
    a1.set_ylim(0, 12)
    a1.legend(frameon=False, fontsize=9)
    a2.legend(frameon=False, fontsize=9)
    if an.get("srf_GHz"):
        for a_ in (a1, a2):
            a_.axvline(an["srf_GHz"], color=ORANGE, ls="--", lw=1)
        a1.text(an["srf_GHz"] * 0.97, a1.get_ylim()[1] * 0.9, "self-resonance %.1f GHz" % an["srf_GHz"],
                ha="right", fontsize=9, color=INK)
    a1.axvline(cfg.f0 / 1e9, color=GREY, ls=":", lw=1)
    a1.set_xlabel("frequency (GHz)"), a1.set_ylabel("L = Im(Zd)/ω (nH)")
    a2.semilogx(f[pos], Q[pos], "o-", color=BLUE, lw=2, ms=4, label="topology-optimised")
    a2.set_xlabel("frequency (GHz)"), a2.set_ylabel("Q = Im(Zd)/Re(Zd)  (indicative: skin depth not resolved)")
    for a_ in (a1, a2):
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "inductor_sweep.png", dpi=130)
    plt.close(fig)
    p11 = run / "reference_1x1.json"
    runs_figure(out, an["reference_loop"]["L_nH"],
                json.loads(p11.read_text())["order1"]["L_nH"] if p11.exists() else None)


RUNS = [  # (directory, label): every attempt, in the order they were made (results/inductor/INDUCTOR.md)
    ("opt", "A  sigma_floor 0.01 (insulating grey): stuck at the terminals"),
    ("opt_cont", "B  sigma_floor 1e3 (conductive grey); from it 100 floor 1e3 -> 0.01"),
    ("opt_long", "C  long conductive-grey phase + continuation"),
    ("opt_sf300", "D  sigma_floor 300, beta doubling"),
    ("opt_final", "E  sigma_floor 40, beta doubling; from it 260 blueprint-only (binary design open)"),
    ("opt_gentle", "F  sigma_floor 40, gentle beta, robust 0.45/0.55 (final)"),
]


def runs_figure(base, L_ref, L_ref11=None):
    fig, ax = plt.subplots(figsize=(11, 5))
    cm = plt.get_cmap("tab10")
    for k, (d, lab) in enumerate(RUNS):
        p = base / d / "history.npz"
        if not p.exists():
            p = base / d / "metrics.npz"                  # exploratory runs: per-iteration metrics only
        if not p.exists():
            continue
        h = np.load(p)
        lb = h["L_blue"]
        it = np.arange(len(lb))
        ok = ~np.isnan(lb)
        lw = 2.4 if d == "opt_gentle" else 1.0
        ax.plot(it[ok], np.clip(lb[ok], -0.5, None), "-", color=cm(k), lw=lw, label=lab + " (blueprint)")
        if "L_bin" in h.files:
            b = h["L_bin"]
            okb = ~np.isnan(b)
            ax.plot(it[okb], np.clip(b[okb], -0.5, None), "s", ms=3, mfc="none", color=cm(k),
                    label=lab.split()[0] + "  binary copper design")
    ax.axhline(L_ref, color="#333333", ls="--", lw=1.2, label=f"perimeter loop, 2x2 wire (4x copper) {L_ref:.2f} nH")
    if L_ref11:
        ax.axhline(L_ref11, color="#e8833a", ls=":", lw=1.6, label=f"perimeter loop, 1x1 wire (same copper) {L_ref11:.2f} nH")
    ax.set_ylim(-0.6, 8)
    ax.set_xlabel("iteration"), ax.set_ylabel("L at 1 GHz (nH); open designs clipped at -0.5")
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(base / "inductor_runs.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/inductor/opt")
