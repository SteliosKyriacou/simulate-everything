"""Validation of the inviscid hydrofoil solver against measured NACA 4412 data -> results/VALIDATION.json

    python validate.py            # uses the cached solver runs in results/validation_runs.json (seconds)
    python validate.py --rerun    # recomputes every solver run (about 10 min on CPU, of which ~5 min fine grid)

Data (see data/SOURCES.md): Pinkerton, NACA Report 563 (1936), Tables I and II (variable-density tunnel, Re 3.1e6);
Abbott, von Doenhoff & Stivers, NACA Report 824 (1945), p. 141 (two-dimensional tunnel, Re 3-9e6, digitised);
Coles & Wadcock (1979) via NASA TMR (alpha = 13.87 deg, trailing-edge separation; informational only).

The model is inviscid. It should reproduce what is set by the geometry and potential flow: the zero-lift angle, the
pressure distribution over the forward part of the section at a given lift, and a lift-curve slope ABOVE the measured
one by the viscous decambering of the boundary layer. It should NOT reproduce the lift at a given angle (the measured
circulation is smaller), drag, stall or separated flow; those comparisons are reported as informational, not as cases.

The tolerances below were fixed before the comparison was run, from the stated measurement uncertainty and the known
inviscid-vs-viscous differences. They are not to be tuned after seeing the results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim import CONFIGS  # noqa: E402
from solver import Config, Hydrofoil, baseline_params  # noqa: E402

DATA, OUT = HERE / "data", HERE / "results"
CACHE = OUT / "validation_runs.json"
GRID = "default"          # 160 x 48, the documented configuration
FINE = "fine"             # 320 x 96, grid-sensitivity check of the scalar cases

# ---------------------------------------------------------------- pre-registered tolerances
# Zero-lift angle, |computed - measured| in degrees:
#   0.30  viscous decambering: Report 824 (p. 13) finds measured zero-lift angles of 4-digit sections ~0.93 x the
#         thin-airfoil value, i.e. ~0.3 deg less negative than inviscid for |alpha_L0| ~ 4 deg;
#   0.25  measurement: Pinkerton (p. 8) states the angles may be ~1/4 deg too large (stream direction); for the
#         digitised Report 824 curve, reading + the spread between three Reynolds numbers;
#   0.10  geometry: the degree-6 Bezier fit departs from NACA 4412 by up to 0.0037c (mostly at the nose).
TOL_ALPHA_L0 = 0.65
# Lift-curve slope, e = computed/measured - 1. The inviscid slope must not be below the measured one (beyond
# measurement error, 3%) and may exceed it by up to 20% (viscous reduction for a 12% section at Re 3-9e6; both
# reports show measured slopes below potential theory) + 5% measurement (Pinkerton's induced-angle uncertainty of up to
# cl/2 deg changes the slope by ~5%; digitising ~2%).
TOL_SLOPE_HI, TOL_SLOPE_LO = 0.25, -0.03
# Cp at the measured lift, RMS over orifices with 0.02 <= x/c <= 0.60 on both surfaces:
#   0.03 pressure repeatability (+-3% of q, Pinkerton p. 7), 0.05 boundary-layer displacement effect on the
#   pressure distribution at equal lift (forward part), 0.02 geometry (fit + orifice positions near the nose).
TOL_CP_RMS = 0.10
CP_XMIN, CP_XMAX = 0.02, 0.60

PINK_LINEAR = (-4.0, 6.4)      # Pinkerton alpha0 range used for the slope (cl linear up to alpha0 = 6.4 deg)
R824_CL_RANGE = (0.24, 0.80)   # digitised range used for the Report 824 slope


# ---------------------------------------------------------------- data
def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def pinkerton_table2():
    r = read_csv(DATA / "pinkerton1936_table2.csv")
    return {k: np.array([float(q[k]) for q in r]) for k in r[0]}


def pinkerton_table1():
    r = read_csv(DATA / "pinkerton1936_table1_cp.csv")
    return {k: np.array([float(q[k]) for q in r]) for k in r[0]}


def r824_digitised():
    r = read_csv(DATA / "abbott1945_naca4412_cl_alpha_digitised.csv")
    return np.array([float(q["alpha_deg"]) for q in r]), np.array([float(q["cl"]) for q in r])


def coles_wadcock():
    d = np.loadtxt(DATA / "coles_wadcock1979_naca4412_cp_alpha13.87.dat", skiprows=4)
    return d[:, 0], d[:, 1], d[:, 2]


# ---------------------------------------------------------------- solver runs (cached)
class Runner:
    def __init__(self, rerun: bool):
        self.cache = {} if rerun or not CACHE.exists() else json.loads(CACHE.read_text())
        self.solvers, self.last = {}, {}
        self.n_new = 0

    def _h(self, grid):
        if grid not in self.solvers:
            self.solvers[grid] = Hydrofoil(Config(**CONFIGS[grid]))
        return self.solvers[grid]

    def run(self, grid, alpha):
        key = f"{grid}:{alpha:.6f}"
        if key in self.cache:
            return self.cache[key]
        h = self._h(grid)
        p = baseline_params(h.cfg, alpha)
        Q0, z0 = self.last.get(grid, (None, None))
        t0 = time.time()
        Q, z, info = h.solve(p, Q0, z0)
        if not info.converged:
            Q, z, info = h.solve(p)
        out = {k: float(v) for k, v in h.outputs(Q, p, z).items()}
        X = h.mesh(p)[:, 0].detach().numpy()
        xf = 0.5 * (X + np.roll(X, -1, 0))
        cp = (h.wall_pressure(Q) / 0.5).detach().numpy()
        ns = h.cfg.ni // 2                                   # faces 0..ns-1 upper (TE->LE), ns..ni-1 lower
        out.update(alpha=alpha, grid=grid, converged=bool(info.converged), residual=float(info.residual_history[-1]),
                   seconds=round(time.time() - t0, 1),
                   upper=[xf[:ns, 0].round(6).tolist(), cp[:ns].round(6).tolist()],
                   lower=[xf[ns:, 0].round(6).tolist(), cp[ns:].round(6).tolist()])
        self.cache[key] = out
        self.last[grid] = (Q, z)
        self.n_new += 1
        print(f"  {grid:7s} alpha = {alpha:9.5f}  CL = {out['CL']:.5f}  ({out['seconds']} s)", file=sys.stderr)
        CACHE.write_text(json.dumps(self.cache))
        return out

    def alpha_for_cl(self, grid, cl_target, a0, slope):
        """alpha with CL(alpha) = cl_target (secant iteration; CL is nearly linear in alpha). Cached by target."""
        key = f"target:{grid}:{cl_target:.6f}"
        if key in self.cache:
            return self.cache[key]
        a = a0
        r = self.run(grid, a)
        for _ in range(6):
            a_new = round(a + (cl_target - r["CL"]) / slope, 6)
            r_new = self.run(grid, a_new)
            if abs(r_new["CL"] - cl_target) < 2e-4:
                a, r = a_new, r_new
                break
            slope = (r_new["CL"] - r["CL"]) / (a_new - a)
            a, r = a_new, r_new
        self.cache[key] = a
        CACHE.write_text(json.dumps(self.cache))
        return a


def panel_cl(alpha):
    """Hess-Smith panel method (panel.py) on the identical Bezier geometry: inviscid reference where Euler has no
    steady state."""
    from panel import hess_smith
    h = Hydrofoil(Config(ni=600, nj=12))
    xs = h.surface(baseline_params(h.cfg, alpha)).detach().numpy()
    pts = np.vstack([xs, xs[:1]])[::-1]
    return float(hess_smith(pts[:, 0], pts[:, 1], alpha)[0])


def cp_at(run, x, upper):
    xs, cs = (np.array(v) for v in run["upper" if upper else "lower"])
    o = np.argsort(xs)
    return np.interp(x, xs[o], cs[o])


def integrate_cl(x, y, cp, alpha):
    """Section lift from a closed pressure contour (points in contour order)."""
    xs, ys, P = np.r_[x, x[0]], np.r_[y, y[0]], np.r_[cp, cp[0]]
    Pm = 0.5 * (P[1:] + P[:-1])
    cn = -np.sum(Pm * np.diff(xs))
    cc = np.sum(Pm * np.diff(ys))
    a = math.radians(alpha)
    return cn * math.cos(a) - cc * math.sin(a)


# ---------------------------------------------------------------- validation
def main(rerun=False, fine=True):
    OUT.mkdir(exist_ok=True)
    R = Runner(rerun)
    T2, T1 = pinkerton_table2(), pinkerton_table1()
    cases, info = [], []
    src563 = "Pinkerton, NACA Report 563 (1936), Table II (VDT, Re 3.1e6, AR-6 wing midspan, effective 2-D angle)"
    src824 = "Abbott, von Doenhoff & Stivers, NACA Report 824 (1945), p. 141, smooth NACA 4412, R = 3-9e6 (digitised)"

    # inviscid CL(alpha) at Pinkerton's effective angles in the linear range
    lin = (T2["alpha0"] >= PINK_LINEAR[0]) & (T2["alpha0"] <= PINK_LINEAR[1])
    a_lin = T2["alpha0"][lin]
    cl_inv = np.array([R.run(GRID, float(a))["CL"] for a in a_lin])
    k_inv, b_inv = np.polyfit(a_lin, cl_inv, 1)

    # ---- zero-lift angle
    aL0 = R.alpha_for_cl(GRID, 0.0, -b_inv / k_inv, k_inv)
    i = np.where(np.diff(np.sign(T2["cl"])) > 0)[0]
    i = int(i[(T2["alpha0"][i] > -6) & (T2["alpha0"][i] < 0)][0])      # bracket of the low-angle zero crossing
    a1, a2, c1, c2 = T2["alpha0"][i], T2["alpha0"][i + 1], T2["cl"][i], T2["cl"][i + 1]
    aL0_563 = float(a1 - c1 * (a2 - a1) / (c2 - c1))
    ad, cd = r824_digitised()
    k824, b824 = np.polyfit(ad, cd, 1)
    aL0_824 = float(-b824 / k824)
    for name, src, data, meas in (("zero-lift angle (Report 563)", src563, "data/pinkerton1936_table2.csv", aL0_563),
                                  ("zero-lift angle (Report 824)", src824,
                                   "data/abbott1945_naca4412_cl_alpha_digitised.csv", aL0_824)):
        err = abs(aL0 - meas)
        cases.append(dict(name=name, kind="experiment", source=src, data=data, measured=round(meas, 3),
                          computed=round(aL0, 3), metric="|alpha_L0 computed - measured| (deg)", error=round(err, 3),
                          tolerance=TOL_ALPHA_L0, ok=bool(err <= TOL_ALPHA_L0),
                          note="inviscid expected ~0.3 deg more negative (viscous decambering)"))

    # ---- lift-curve slope
    k563 = float(np.polyfit(a_lin, T2["cl"][lin], 1)[0])
    m824 = (cd > R824_CL_RANGE[0]) & (cd < R824_CL_RANGE[1])
    k824s = float(np.polyfit(ad[m824], cd[m824], 1)[0])
    rng = (ad[m824].min(), ad[m824].max())
    sel = (a_lin >= rng[0] - 1.0) & (a_lin <= rng[1] + 1.0)
    k_inv824 = float(np.polyfit(a_lin[sel], cl_inv[sel], 1)[0])
    for name, src, data, meas, comp, rg in (
            ("lift-curve slope (Report 563)", src563, "data/pinkerton1936_table2.csv", k563, float(k_inv), PINK_LINEAR),
            ("lift-curve slope (Report 824)", src824, "data/abbott1945_naca4412_cl_alpha_digitised.csv", k824s,
             k_inv824, (round(float(a_lin[sel].min()), 1), round(float(a_lin[sel].max()), 1)))):
        e = comp / meas - 1
        cases.append(dict(name=name, kind="experiment", source=src, data=data, measured=round(meas, 5),
                          computed=round(comp, 5), metric="computed/measured - 1 (per-degree slopes)",
                          error=round(e, 4), tolerance=TOL_SLOPE_HI, ok=bool(TOL_SLOPE_LO <= e <= TOL_SLOPE_HI),
                          note=f"least-squares slope over alpha {rg[0]}..{rg[1]} deg; pass band "
                               f"{TOL_SLOPE_LO} <= e <= {TOL_SLOPE_HI} (inviscid slope expected above measured)"))

    # ---- Cp at the measured lift (and, informational, at the measured angle)
    xo, yo = T1["station_pct"] / 100, T1["ordinate_pct"] / 100
    cp_cmp = {}
    for col, ag in (("cp_g0", 0.0), ("cp_g2", 2.0), ("cp_g4", 4.0)):
        j = int(np.where(T2["alpha_geo"] == ag)[0][0])
        cl_m, a0 = float(T2["cl"][j]), float(T2["alpha0"][j])
        a_same_lift = R.alpha_for_cl(GRID, cl_m, a0, k_inv)
        r_lift, r_alpha = R.run(GRID, a_same_lift), R.run(GRID, a0)
        m = (xo >= CP_XMIN) & (xo <= CP_XMAX) & (yo != 0)
        meas = T1[col][m]
        comp = np.array([cp_at(r_lift, x, y > 0) for x, y in zip(xo[m], yo[m])])
        comp_a = np.array([cp_at(r_alpha, x, y > 0) for x, y in zip(xo[m], yo[m])])
        rms, rms_a = float(np.sqrt(np.mean((comp - meas) ** 2))), float(np.sqrt(np.mean((comp_a - meas) ** 2)))
        cases.append(dict(name=f"Cp at equal lift, cl = {cl_m} (Report 563, geometric alpha {ag:g} deg)",
                          kind="experiment", source="Pinkerton, NACA Report 563 (1936), Table I (orifice pressures)",
                          data="data/pinkerton1936_table1_cp.csv", measured=meas.round(3).tolist(),
                          computed=comp.round(3).tolist(), metric=f"RMS dCp, {m.sum()} orifices, "
                          f"{CP_XMIN} <= x/c <= {CP_XMAX}, both surfaces", error=round(rms, 4), tolerance=TOL_CP_RMS,
                          ok=bool(rms <= TOL_CP_RMS),
                          note=f"inviscid at alpha = {a_same_lift:.3f} deg (CL = {r_lift['CL']:.4f}); "
                               f"max |dCp| = {np.abs(comp - meas).max():.3f}"))
        info.append(dict(name=f"Cp at the measured effective angle alpha0 = {a0} deg (Report 563)",
                         measured=f"cl = {cl_m}", computed=f"CL = {r_alpha['CL']:.4f}",
                         comparison=f"RMS dCp (same orifices) = {rms_a:.3f}",
                         why="the inviscid circulation is larger than the viscous one at the same angle"))
        cp_cmp[ag] = dict(cl=cl_m, a0=a0, a_lift=a_same_lift, r_lift=r_lift, r_alpha=r_alpha, col=col)

    # ---- informational: lift at given angle, Coles & Wadcock alpha = 13.87 deg, drag
    for a0, clm in zip(a_lin, T2["cl"][lin]):
        r = R.run(GRID, float(a0))
        info.append(dict(name=f"CL at alpha0 = {a0:g} deg (Report 563)", measured=float(clm),
                         computed=round(r["CL"], 4), comparison=f"computed/measured = {r['CL'] / clm:.2f}"
                         if abs(clm) > 0.05 else "near zero lift",
                         why="inviscid lift exceeds viscous lift; not a validation target"))
    xc, yc, cpc = coles_wadcock()
    cl_cw = integrate_cl(xc, yc, cpc, 13.87)
    r13 = R.run(GRID, 13.87)
    cl_panel13 = panel_cl(13.87)
    euler13 = (f"Euler CL = {r13['CL']:.3f}" if r13["converged"] else
               f"Euler: no steady state (Newton stalls at |R| = {r13['residual']:.1e}; on this grid the solver converges "
               f"up to ~11 deg)")
    info.append(dict(name="CL at alpha = 13.87 deg (Coles & Wadcock 1979, trailing-edge separation)",
                     measured=round(cl_cw, 3), computed=f"{euler13}; panel method, same geometry: CL = {cl_panel13:.3f}",
                     comparison=f"inviscid (panel)/measured = {cl_panel13 / cl_cw:.2f}",
                     why="separated flow near maximum lift; an inviscid model cannot represent it (measured cl "
                         "from trapezoidal integration of the TMR surface Cp; small-tunnel effects per TMR)"))
    info.append(dict(name="CD", measured="Report 824: section drag at Re 3-9e6", computed=f"{r_lift['CD']:.5f}",
                     comparison="not compared", why="inviscid drag is zero (d'Alembert); the solver's CD is "
                                                    "discretisation error"))

    # ---- grid sensitivity of the scalar cases (fine grid, two angles)
    grid_note = None
    if fine:
        lo, hi = R.run(FINE, PINK_LINEAR[0]), R.run(FINE, PINK_LINEAR[1])
        lo_d, hi_d = R.run(GRID, PINK_LINEAR[0]), R.run(GRID, PINK_LINEAR[1])
        kf = (hi["CL"] - lo["CL"]) / (PINK_LINEAR[1] - PINK_LINEAR[0])
        kd = (hi_d["CL"] - lo_d["CL"]) / (PINK_LINEAR[1] - PINK_LINEAR[0])
        aL0_f = PINK_LINEAR[0] - lo["CL"] / kf
        aL0_d = PINK_LINEAR[0] - lo_d["CL"] / kd
        grid_note = dict(secant_slope_default=round(kd, 5), secant_slope_fine=round(kf, 5),
                         alpha_L0_default=round(aL0_d, 3), alpha_L0_fine=round(aL0_f, 3))
        info.append(dict(name="grid sensitivity (160x48 -> 320x96)",
                         computed=f"slope {kd:.5f} -> {kf:.5f} /deg, alpha_L0 {aL0_d:.3f} -> {aL0_f:.3f} deg",
                         why="discretisation error of the validated quantities"))

    unconverged = [k for k, v in R.cache.items() if isinstance(v, dict) and not v["converged"] and v["alpha"] != 13.87]
    if unconverged:
        raise RuntimeError(f"solver runs used by the validation cases did not converge: {unconverged}")
    n_ok = sum(c["ok"] for c in cases)
    summary = (f"{n_ok}/{len(cases)} cases within the pre-registered tolerances (inviscid model vs measured NACA 4412: "
               f"zero-lift angle, lift-curve slope, Cp at equal lift). Lift at a given angle, separated flow at 13.87 "
               f"deg and drag are informational (outside an inviscid model).")
    result = dict(cases=cases, informational=info, grid_sensitivity=grid_note, summary=summary,
                  solver_grid=CONFIGS[GRID], tolerances=dict(alpha_L0_deg=TOL_ALPHA_L0, slope_rel=[TOL_SLOPE_LO,
                  TOL_SLOPE_HI], cp_rms=TOL_CP_RMS, cp_range=[CP_XMIN, CP_XMAX]))
    (OUT / "VALIDATION.json").write_text(json.dumps(result, indent=1))
    figures(T1, T2, cp_cmp, R, a_lin, cl_inv, ad, cd, cl_cw, cl_panel13)
    if R.n_new:
        print(f"{R.n_new} new solver runs cached in {CACHE.relative_to(HERE)}", file=sys.stderr)
    for c in cases:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['name']}: error {c['error']} (tol {c['tolerance']})", file=sys.stderr)
    print(json.dumps(result))


# ---------------------------------------------------------------- figures
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#1f1f1f", "#6b6b6b"


def figures(T1, T2, cp_cmp, R, a_lin, cl_inv, ad, cd, cl_cw, cl_panel13):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "figure.dpi": 130})
    xo, yo = T1["station_pct"] / 100, T1["ordinate_pct"] / 100
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, (ag, d) in zip(axs, sorted(cp_cmp.items())):
        for r, ls, lab in ((d["r_lift"], "-", f"Euler, equal lift (alpha = {d['a_lift']:.2f}°)"),
                           (d["r_alpha"], "--", f"Euler, equal angle (alpha = {d['a0']:g}°)")):
            for surf in ("upper", "lower"):
                xs, cs = (np.array(v) for v in r[surf])
                o = np.argsort(xs)
                ax.plot(xs[o], cs[o], ls, color=BLUE if ls == "-" else GRAY, lw=1.6 if ls == "-" else 1.2,
                        label=lab if surf == "upper" else None)
        up = yo > 0
        ax.plot(xo[up], T1[d["col"]][up], "o", ms=5, mfc="white", mec=ORANGE, mew=1.5,
                label="Pinkerton 1936, upper")
        ax.plot(xo[~up], T1[d["col"]][~up], "s", ms=5, color=ORANGE, label="Pinkerton 1936, lower")
        ax.axvspan(CP_XMIN, CP_XMAX, color="#f3f3f3", zorder=0, lw=0)
        ax.set_title(f"cl = {d['cl']}  (alpha0 = {d['a0']:g}°)", loc="left", color=INK)
        ax.set_xlabel("x / c")
        ax.set_ylim(1.15, -1.6)
    axs[0].set_ylabel("Cp")
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("NACA 4412 surface pressure: inviscid Euler (160x48) vs. NACA Report 563 "
                 "(shaded: range of the Cp tolerance check)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "validation_cp.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    al = np.array(sorted({v["alpha"] for k, v in R.cache.items() if k.startswith(GRID + ":") and v["converged"]}))
    cl = np.array([R.cache[f"{GRID}:{a:.6f}"]["CL"] for a in al])
    ax.plot(al, cl, "-", color=BLUE, lw=2, label="Euler (inviscid), 160x48")
    ax.plot(T2["alpha0"], T2["cl"], "o", ms=6, mfc="white", mec=ORANGE, mew=1.5,
            label="Pinkerton 1936 (NACA R-563), Re 3.1e6")
    ax.plot(ad, cd, ".", ms=3, color=AQUA, label="Abbott et al. 1945 (NACA R-824), Re 3-9e6, digitised")
    ax.plot([13.87], [cl_cw], "D", ms=6, color=INK, label="Coles & Wadcock 1979, Re 1.52e6 (integrated Cp)")
    ax.plot([13.87], [cl_panel13], "D", ms=6, mfc="white", mec=BLUE, mew=1.5,
            label="panel method, same geometry (Euler has no steady state here)")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlim(-8, 16)
    ax.set_ylim(-0.6, 2.0)
    ax.set_xlabel("effective angle of attack (deg)")
    ax.set_ylabel("section lift coefficient")
    ax.set_title("NACA 4412 lift: inviscid model vs. measurements", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "validation_lift.png")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rerun", action="store_true", help="recompute all solver runs (ignore the cache)")
    ap.add_argument("--no-fine", action="store_true", help="skip the fine-grid sensitivity runs")
    args = ap.parse_args()
    torch.set_num_threads(8)
    main(rerun=args.rerun, fine=not args.no_fine)
