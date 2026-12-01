"""Validation against public benchmark data -> results/VALIDATION.json (+ results/validation_lowpass.png).

Cases (sources and uncertainties: data/SOURCES.md):
  experiment  Sheen et al. (1990) microstrip low-pass filter, measured |S21| (vector trace in Hussein & Spencer,
              SLAC-PUB-10267, Fig. 2): stop-band edges, pass-band and stop-band levels.
  reference   Sheen et al. (1990) FDTD |S21| of the same filter (same trace source); Hammerstad-Jensen
              eps_eff of the 2.438 mm feed line.
  analytic    TE101 resonance of a dielectric-filled PEC cavity on non-cubic cells: continuum Maxwell value and
              the exact Yee discrete-dispersion value.

Tolerances were fixed from the uncertainty budget in data/SOURCES.md before the errors were computed; they
are not tuned. Run: python validate.py   (GPU: ~10 s; CPU: a few minutes).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import microstrip as ms  # noqa: E402

F_GHZ = np.round(np.arange(0.5, 20.0001, 0.05), 4)


def read_trace(name):
    with open(HERE / "data" / name) as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["f_GHz"]) for r in rows]), np.array([float(r["S21_dB"]) for r in rows])


def crossing(f, db, lo, hi, falling=True, level=-10.0):
    """First frequency in [lo, hi] where the piecewise-linear curve crosses `level` (falling or rising)."""
    for k in range(len(f) - 1):
        if f[k + 1] < lo or f[k] > hi:
            continue
        a, b = db[k], db[k + 1]
        if (falling and a > level >= b) or (not falling and a <= level < b):
            return float(f[k] + (f[k + 1] - f[k]) * (level - a) / (b - a))
    return float("nan")


def band_mean(f, db, lo, hi):
    """Mean of the dB curve over [lo, hi] (linear interpolation on a 0.01 GHz grid)."""
    x = np.arange(lo, hi + 1e-9, 0.01)
    return float(np.interp(x, f, db).mean())


def case(name, kind, source, data, measured, computed, metric, tol, note=""):
    err = abs(computed - measured) if metric.startswith("absolute") else abs(computed / measured - 1)
    ok = bool(np.isfinite(err) and err <= tol)
    return {"name": name, "kind": kind, "source": source, "data": data, "measured": round(measured, 4),
            "computed": round(computed, 4), "metric": metric, "error": round(float(err), 6), "tolerance": tol,
            "ok": ok, "note": note}


def main():
    cases = []
    src_meas = ("Sheen, Ali, Abouzahra & Kong, IEEE Trans. MTT 38(7):849-857 (1990), measured |S21| of the "
                "low-pass filter; vector trace in Hussein & Spencer, SLAC-PUB-10267 (2004), Fig. 2")
    src_fdtd = src_meas.replace("measured |S21|", "FDTD |S21|")
    fm, dbm = read_trace("sheen1990_lpf_s21_measured.csv")
    fs, dbs = read_trace("sheen1990_lpf_s21_fdtd.csv")

    # ---- our FDTD of the filter (Sheen's grid, CPML, two-run S-parameters)
    r = ms.lowpass_sparams(F_GHZ * 1e9, nsteps=6000)
    s21 = 20 * np.log10(r["S21"].abs().numpy())
    s11 = 20 * np.log10(r["S11"].abs().numpy())
    with open(HERE / "results" / "lowpass_sparams.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["f_GHz", "S11_dB", "S21_dB"])
        for a, b, c in zip(F_GHZ, s11, s21):
            w.writerow([f"{a:.2f}", f"{b:.3f}", f"{c:.3f}"])
    lossless = float(np.max(np.abs(r["S11"].abs().numpy() ** 2 + r["S21"].abs().numpy() ** 2 - 1)))

    feats = [  # name, lo, hi, falling, tolerance [GHz]
        ("lower stop band, -10 dB edge (falling)", 4.0, 7.0, True, 0.3),
        ("lower stop band, -10 dB edge (rising)", 7.5, 10.5, False, 0.3),
        ("upper stop band, -10 dB edge (falling)", 14.0, 19.0, True, 0.5)]
    for nm, lo, hi, fall, tol in feats:
        cases.append(case(f"LPF |S21| {nm}", "experiment", src_meas, "data/sheen1990_lpf_s21_measured.csv",
                          crossing(fm, dbm, lo, hi, fall), crossing(F_GHZ, s21, lo, hi, fall),
                          "absolute error [GHz]", tol, "measured value from the piecewise-linear trace"))
    for nm, lo, hi, tol in (("pass band 0.5-4.5 GHz", 0.5, 4.5, 1.0), ("pass band 10.5-14.5 GHz", 10.5, 14.5, 1.0),
                            ("stop band 6.5-8.0 GHz", 6.5, 8.0, 6.0)):
        cases.append(case(f"LPF mean |S21| in the {nm}", "experiment", src_meas,
                          "data/sheen1990_lpf_s21_measured.csv", band_mean(fm, dbm, lo, hi),
                          band_mean(F_GHZ, s21, lo, hi), "absolute error [dB]", tol,
                          "model lossless (no conductor, dielectric or connector loss)"))
    for nm, lo, hi, fall, tol in feats[:2]:
        cases.append(case(f"LPF |S21| {nm} vs Sheen's FDTD", "reference", src_fdtd,
                          "data/sheen1990_lpf_s21_fdtd.csv", crossing(fs, dbs, lo, hi, fall),
                          crossing(F_GHZ, s21, lo, hi, fall), "absolute error [GHz]", tol))

    # ---- feed line eps_eff vs Hammerstad-Jensen (quasi-static, evaluated at 2 GHz)
    ee, amp = ms.line_eps_eff([2e9], nsteps=2000)
    ee_hj, z0 = ms.hammerstad_jensen(6 * 0.4064 / 0.795, 2.2)
    cases.append(case("feed line eps_eff at 2 GHz (w = 2.438 mm, h = 0.795 mm, eps_r = 2.2)", "reference",
                      "Hammerstad & Jensen, IEEE MTT-S Int. Microwave Symp. Digest 1980 (closed-form "
                      "quasi-static microstrip model)", "", ee_hj, float(ee[0]), "relative error", 0.02,
                      f"HJ Z0 = {z0:.1f} ohm; CPML line amplitude ratio over 30 cells {amp:.5f}"))

    # ---- dielectric PEC cavity, non-cubic cells
    f_fdtd, f_disc, f_cont = ms.cavity_te101()
    cases.append(case("TE101 resonance, eps_r = 2.2 PEC cavity, cells 0.5 x 0.4 x 0.3", "analytic",
                      "f = c / (2 sqrt(eps_r)) sqrt(1/a^2 + 1/c^2), TE101 mode of a rectangular cavity", "",
                      f_cont, f_fdtd, "relative error", 0.01, "Yee dispersion error O((k dx)^2) ~ 0.3 %"))
    cases.append(case("TE101 resonance vs the exact Yee discrete dispersion relation", "analytic",
                      "sin^2(w dt/2)/dt^2 = (1/eps_r) sum_i sin^2(k_i d_i/2)/d_i^2, Yee dispersion relation (Taflove & Hagness)", "",
                      f_disc, f_fdtd, "relative error", 1e-9, "tests eps and the FIT factors for non-cubic cells"))

    # ---- informational (not gated): independent modern solvers on the same filter geometry
    src_oe = ("openEMS reference record of the Sheen filter (finest mesh rung, infinite-board CPML box), values "
              "quoted in https://github.com/bk-squared/rfx/pull/1251 (reference/openems_sheen.json there)")
    sel = (F_GHZ > 7.5) & (F_GHZ < 8.6)
    info = [
        {"name": "LPF |S21| stop-band null vs openEMS", "kind": "reference", "source": src_oe, "data": "",
         "measured": 8.0379, "computed": float(F_GHZ[sel][np.argmin(s21[sel])]), "metric": "GHz"},
        {"name": "LPF |S21| -3 dB corner vs openEMS", "kind": "reference", "source": src_oe, "data": "",
         "measured": 5.572, "computed": crossing(F_GHZ, s21, 4.0, 7.0, True, -3.0), "metric": "GHz"},
        {"name": "LPF mean |S21| 1-4 GHz vs openEMS", "kind": "reference", "source": src_oe, "data": "",
         "measured": -0.771, "computed": band_mean(F_GHZ, s21, 1.0, 4.0), "metric": "dB"}]
    for c in info:
        c["error"] = round(abs(c["computed"] - c["measured"]), 4)
        c["computed"] = round(c["computed"], 4)
        c["tolerance"] = None
        c["ok"] = None
        c["note"] = "cross-check of the set-up (REPORT section 8); not a gated case"

    n_ok = sum(c["ok"] for c in cases)
    summary = (f"{n_ok}/{len(cases)} cases within tolerance; Sheen low-pass filter on Sheen's grid, 216k cells, "
               f"6000 steps; |S11|^2 + |S21|^2 - 1 <= {lossless:.1e}; run-decay tail {r['tail']:.1e}")
    out = {"cases": cases, "informational": info, "summary": summary}
    (HERE / "results" / "VALIDATION.json").write_text(json.dumps(out, indent=1))
    plot(fm, dbm, fs, dbs, s21, s11)
    print(json.dumps(out))


def plot(fm, dbm, fs, dbs, s21, s11):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(F_GHZ, s21, color="#1f4e8c", lw=2, label="|S21| this solver (Sheen grid, CPML)")
    ax.plot(F_GHZ, s11, color="#1f4e8c", lw=1, ls=":", label="|S11| this solver")
    ax.plot(fm, dbm, "o-", color="#c0392b", lw=1.2, ms=4, label="|S21| measured (Sheen 1990, traced)")
    ax.plot(fs, dbs, "s--", color="#7f8c8d", lw=1, ms=3, label="|S21| FDTD (Sheen 1990, traced)")
    ax.set_xlim(0, 20)
    ax.set_ylim(-50, 5)
    ax.set_xlabel("frequency [GHz]")
    ax.set_ylabel("dB")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Microstrip low-pass filter (Sheen et al. 1990)")
    fig.tight_layout()
    fig.savefig(HERE / "results" / "validation_lowpass.png", dpi=130)


if __name__ == "__main__":
    main()
