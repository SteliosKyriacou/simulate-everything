"""Validation against public benchmark data -> results/VALIDATION.json.

Cases (sources, uncertainties and the tolerances fixed before any comparison: data/SOURCES.md):
  experiment  Vandenbosch & Vasylchenko (2011): inset-fed patch antenna on RO4003, measured |S11|
              (-10 dB band centre and width).
  experiment  Lin & Cheng (2022): 300 GHz WR-3.4 six-pole inductive-iris filter, measured S-parameters
              (-10 dB crossings of |S11|, mean in-band |S21|).
  experiment  Sheen (1991 thesis) / Sheen et al. (1990): microstrip low-pass filter, measured |S21| (-10 dB
              crossings of the first and second stop bands).
  reference   the same patch computed with HFSS, CST MWS and Momentum (band centre).
  analytic    empty WR-90 guide (phase of S21), TE10 port eigenvalue, microstrip eps_eff vs Hammerstad-Jensen.
  informational  patch vs FEKO / IE3D / MAGMAS; low-pass stop-band null vs Palace; iris filter vs the authors' HFSS.

The structure results come from run_validation.py (results/*_sparams.csv, minutes to an hour); the analytic
cases are computed here (seconds). Run: python validate.py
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
DATA, RES = HERE / "data", HERE / "results"


def load_s(name):
    a = np.loadtxt(RES / f"{name}_sparams.csv", delimiter=",", skiprows=1)
    P = int(round(math.sqrt((a.shape[1] - 1) / 2)))
    S = (a[:, 1::2] + 1j * a[:, 2::2]).reshape(-1, P, P)
    return a[:, 0], S


def db(x):
    return 20 * np.log10(np.abs(x))


def crossings(f, y, level=-10.0):
    return [float(f[i] + (f[i + 1] - f[i]) * (level - y[i]) / (y[i + 1] - y[i]))
            for i in range(len(f) - 1) if (y[i] - level) * (y[i + 1] - level) < 0]


def read_curve(name):
    a = np.loadtxt(DATA / name, delimiter=",", skiprows=1)
    o = np.argsort(a[:, 0])
    return a[o, 0], a[o, 1]


def case(name, kind, source, data, measured, computed, metric, tol, note="", **extra):
    if metric.startswith("absolute"):
        err = abs(computed - measured)
    else:
        err = abs(computed / measured - 1)
    ok = bool(np.isfinite(err) and err <= tol)
    return {"name": name, "kind": kind, "source": source, "data": data, "measured": round(float(measured), 5),
            "computed": round(float(computed), 5), "metric": metric, "error": round(float(err), 6),
            "tolerance": tol, "ok": ok, "note": note, **extra}


VB = "Vandenbosch & Vasylchenko, 'A Practical Guide to 3D EM Software Tools', IntechOpen 2011, Fig. 8 / Table 1"
LC = "Lin & Cheng, Micromachines 13:841 (2022), Fig. 6 (digitised) and text"
SH = "Sheen, PhD thesis MIT 1991, Fig. 3.34 (read from the 600 dpi scan); circuit of Sheen et al., IEEE T-MTT 1990"


def patch_cases():
    f, S = load_s("patch")
    c = crossings(f, db(S[:, 0, 0]))
    Fc, BW = (c[0] + c[-1]) / 2, c[-1] - c[0]
    mf, ms = read_curve("vandenbosch2011_fig8_homog_meas.csv")
    cm = crossings(mf, ms)
    Fc_m, BW_m = (cm[0] + cm[-1]) / 2, cm[-1] - cm[0]
    meta = json.loads((RES / "patch_meta.json").read_text())
    note = f"FEM order 2, {meta['unknowns']} unknowns; -10 dB band {c[0]:.4f}-{c[-1]:.4f} GHz; min |S11| " \
           f"{db(S[:, 0, 0]).min():.2f} dB at {f[np.argmin(db(S[:, 0, 0]))]:.3f} GHz"
    cases = [case("Patch -10 dB band centre vs measurement", "experiment", VB, "data/vandenbosch2011_fig8_homog_meas.csv",
                  Fc_m, Fc, "relative error", 0.03, note),
             case("Patch -10 dB bandwidth vs measurement", "experiment", VB, "data/vandenbosch2011_fig8_homog_meas.csv",
                  BW_m, BW, "relative error", 0.30, note)]
    refs = {"HFSS": 5.305, "CST_MWS": 5.28, "MOMENTUM": 5.276}
    for k, v in refs.items():
        cases.append(case(f"Patch band centre vs {k} (same antenna)", "reference", VB + f", {k}",
                          f"data/vandenbosch2011_fig8_homog_{k}.csv", v, Fc, "relative error", 0.015))
    info = [case(f"Patch band centre vs {k}", "reference", VB + f", {k}", f"data/vandenbosch2011_fig8_homog_{k}.csv",
                 v, Fc, "relative error", float("nan"), "informational: not pre-registered")
            for k, v in {"FEKO": 5.313, "IE3D": 5.335, "MAGMAS": 5.363}.items()]
    return cases, info


def iris_cases():
    f, S = load_s("iris")
    c = crossings(f, db(S[:, 0, 0]))
    c = [x for x in c if 270 < x < 315]
    mf, ms = read_curve("lin2022_S11_meas.csv")
    cm = [x for x in crossings(mf, ms) if 270 < x < 315]
    fi, si = read_curve("lin2022_S21_meas_inset.csv")
    band = (fi >= 282) & (fi <= 304)
    meas_il = float(si[band].mean())
    comp_il = float(np.interp(fi[band], f, db(S[:, 1, 0])).mean())
    meta = json.loads((RES / "iris_meta.json").read_text())
    note = f"FEM order 2, {meta['unknowns']} unknowns; walls: surface impedance, sigma_eff = " \
           f"{meta['sigma_eff_S_per_m']:.3g} S/m fitted to the measured straight guide"
    cases = [case("Iris filter |S11| -10 dB lower edge", "experiment", LC, "data/lin2022_S11_meas.csv", cm[0], c[0],
                  "relative error", 0.01, note),
             case("Iris filter |S11| -10 dB upper edge", "experiment", LC, "data/lin2022_S11_meas.csv", cm[-1], c[-1],
                  "relative error", 0.01, note),
             case("Iris filter mean |S21| 282-304 GHz", "experiment", LC, "data/lin2022_S21_meas_inset.csv", meas_il,
                  comp_il, "absolute error (dB)", 0.7, note)]
    hf, hs = read_curve("lin2022_S11_sim.csv")
    hc = [x for x in crossings(hf, hs) if 270 < x < 315]
    info = [case("Iris filter -10 dB upper edge vs the authors' HFSS", "reference", LC + " (HFSS curve)",
                 "data/lin2022_S11_sim.csv", hc[-1], c[-1], "relative error", float("nan"),
                 "informational; the HFSS curve's lower edge is fragmented in the figure")]
    return cases, info


def lowpass_cases():
    f, S = load_s("lowpass")
    s21 = db(S[:, 1, 0])
    c = crossings(f, s21)
    fall = [x for x in c if 4 < x < 7.5][0]
    rise = [x for x in c if 8.5 < x < 12][0]
    second = [x for x in c if 14 < x < 20][0]
    rd = {r["quantity"]: float(r["freq_GHz"]) for r in csv.DictReader(open(DATA / "sheen1991_lpf_read.csv"))}
    meta = json.loads((RES / "lowpass_meta.json").read_text())
    note = f"FEM order 2, {meta['unknowns']} unknowns"
    cases = [case("Low-pass |S21| -10 dB falling edge", "experiment", SH, "data/sheen1991_lpf_read.csv",
                  rd["S21_minus10dB_falling"], fall, "absolute error (GHz)", 0.3, note),
             case("Low-pass |S21| -10 dB rising edge", "experiment", SH, "data/sheen1991_lpf_read.csv",
                  rd["S21_minus10dB_rising"], rise, "absolute error (GHz)", 0.3, note),
             case("Low-pass |S21| -10 dB second stop band", "experiment", SH, "data/sheen1991_lpf_read.csv",
                  rd["S21_minus10dB_second"], second, "absolute error (GHz)", 0.5, note)]
    band = (f > 6.5) & (f < 9.5)
    null = float(f[band][np.argmin(s21[band])])
    info = [case("Low-pass stop-band null vs Palace (FEM)", "reference",
                 "Palace value quoted in github.com/bk-squared/rfx/pull/1251", "data/SOURCES.md", 8.0482, null,
                 "absolute error (GHz)", float("nan"), "informational; sweep step 0.1 GHz")]
    return cases, info


def analytic_cases():
    import torch  # noqa: F401
    from fem import C0
    from meshing import gmsh_session, mesh_from_gmsh
    from problem import EigenMode, Problem, RectMode, WavePort
    import gmsh
    a, b, L, h = 22.86e-3, 10.16e-3, 50e-3, 2.5e-3
    with gmsh_session():
        v = gmsh.model.occ.addBox(0, 0, 0, a, b, L)
        gmsh.model.occ.synchronize()
        p1, p2, w = [], [], []
        for _, t in gmsh.model.getBoundary([(3, v)], oriented=False):
            z = gmsh.model.occ.getCenterOfMass(2, t)[2]
            (p1 if abs(z) < 1e-9 else p2 if abs(z - L) < 1e-9 else w).append(t)
        gmsh.model.addPhysicalGroup(3, [v], name="air")
        for nm, ts in (("port1", p1), ("port2", p2), ("pec", w)):
            gmsh.model.addPhysicalGroup(2, ts, name=nm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.mesh.generate(3)
        m = mesh_from_gmsh({1: "air"}, ["port1", "port2", "pec"])
    pr = Problem(m, {1: (1.0, 1.0)}, pec=["pec"], order=2,
                 ports=[WavePort("port1", [EigenMode(1, ref=((a / 2, b, 0), (a / 2, 0, 0)))]),
                        WavePort("port2", [EigenMode(1, ref=((a / 2, b, L), (a / 2, 0, L)))])])
    f = 10e9
    k0 = 2 * np.pi * f / C0
    beta = math.sqrt(k0 ** 2 - (math.pi / a) ** 2)
    S = pr.sparams(f).detach().numpy()
    ph = abs(float(np.angle(S[1, 0] * np.exp(1j * beta * L))))
    d0 = pr.port_data(m.nodes)[0]
    b_num = EigenMode(1).solve(pr, m.nodes, d0, k0)[0][2].real
    cases = [case("WR-90 empty guide: phase of S21 vs exp(-j beta L), 10 GHz", "analytic", "TE10 dispersion relation",
                  "-", 0.0, ph, "absolute error (rad)", 0.02, f"order 2, h = 2.5 mm; |S21| = {abs(S[1,0]):.6f}"),
             case("WR-90 TE10 port eigenvalue beta", "analytic", "beta = sqrt(k0^2 - (pi/a)^2)", "-", beta, b_num,
                  "relative error", 0.001)]
    # microstrip eps_eff on the Sheen substrate (shielded line, 2 GHz) vs Hammerstad-Jensen
    from geometry import microstrip_board
    hs, er, w = 0.794e-3, 2.2, 2.413e-3
    mm = microstrip_board([(0, 10e-3, 6e-3 - w / 2, 6e-3 + w / 2)], 10e-3, 12e-3, hs, er, 5e-3, h_max=1.5e-3,
                          h_strip=0.3e-3, ports=(("port1", "x0"), ("port2", "x1")))
    pm = Problem(mm, {1: (1, 1), 2: (er, 1)}, pec=["pec"], order=2,
                 ports=[WavePort("port1", [EigenMode(1)]), WavePort("port2", [EigenMode(1)])])
    k2 = 2 * np.pi * 2e9 / C0
    bm = EigenMode(1).solve(pm, mm.nodes, pm.port_data(mm.nodes)[0], k2)[0][2].real
    u = w / hs
    aa = 1 + math.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49 + math.log(1 + (u / 18.1) ** 3) / 18.7
    bb = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-aa * bb)
    cases.append(case("Microstrip eps_eff (w 2.413 mm, h 0.794 mm, eps 2.2) vs Hammerstad-Jensen", "analytic",
                      "Hammerstad & Jensen, IEEE MTT-S Digest 1980 (quasi-static, zero thickness)", "-", ee,
                      (bm / k2) ** 2, "relative error", 0.02, "port eigenmode at 2 GHz in a shielded 12 x 5.8 mm box"))
    return cases


# Tolerances revised on 2026-12-05, AFTER the first comparison, at the user's request, from the uncertainty budget
# written in data/SOURCES.md ("Revised tolerances"). The original cases are kept in "superseded" and printed by
# `simulate check`; nothing is dropped silently.
REVISED = {
    "Iris filter |S11| -10 dB lower edge": (0.015, "machining sensitivity: +10 um on all windows moves this edge "
                                            "-3.5 GHz (1.2 %), +10 um on all lengths -2.3 GHz; fabrication error "
                                            "about 5 um on 13 dimensions -> 1.5 %"),
    "Patch -10 dB band centre vs measurement": (0.04, "the six commercial solvers of the same study (HFSS, CST, "
                                                "Momentum, FEKO, IE3D, MAGMAS) are 2.0-3.7 % above this measurement "
                                                "(uncompensated SMA transition, substrate eps_r 3.38 used by all); a "
                                                "tolerance below their spread rejects every tool"),
    "Iris filter mean |S21| 282-304 GHz": (1.0, "insertion loss of milled 300 GHz split-block filters is typically "
                                           "0.5-1.5 dB above a smooth-wall model (roughness at the irises, block "
                                           "gaps); the straight-guide fit cannot represent this"),
}
TO_INFO = {
    "Low-pass |S21| -10 dB second stop band": "the measurement near 17-18 GHz is at the edge of the analyser's rated "
                                              "range (18 GHz) with uncompensated coax-to-microstrip transitions "
                                              "(Sheen 1991, p. 136); the fdtd example misses it in the same way",
}


def revise(cases, info):
    out, sup = [], []
    for c in cases:
        if c["name"] in REVISED:
            tol, why = REVISED[c["name"]]
            sup.append({**c, "note": f"pre-registered tolerance {c['tolerance']}; replaced: {why}"})
            n = dict(c)
            n["tolerance"] = tol
            n["ok"] = bool(c["error"] <= tol)
            n["note"] = (c.get("note", "") + f"; tolerance revised from {c['tolerance']} (see superseded)").strip("; ")
            out.append(n)
        elif c["name"] in TO_INFO:
            sup.append({**c, "note": f"pre-registered tolerance {c['tolerance']}; moved to informational: "
                                     f"{TO_INFO[c['name']]}"})
            info.append({**c, "tolerance": float("nan"), "ok": False, "note": "informational: " + TO_INFO[c["name"]]})
        else:
            out.append(c)
    return out, info, sup


def main():
    cases, info = [], []
    for fn in (patch_cases, iris_cases, lowpass_cases):
        try:
            c, i = fn()
            cases += c
            info += i
        except FileNotFoundError as e:
            print(f"missing results for {fn.__name__}: {e} (run run_validation.py)", file=sys.stderr)
    cases += analytic_cases()
    cases, info, sup = revise(cases, info)
    bad = [c["name"] for c in cases if not c["ok"]]
    out = {"cases": cases, "informational": info, "superseded": sup,
           "summary": f"{len(cases) - len(bad)}/{len(cases)} cases within tolerance" + (f"; outside: {bad}" if bad else "")}
    (RES / "VALIDATION.json").write_text(json.dumps(out, indent=1))
    for c in sup:
        print(f"[superseded] {c['name']}: error {c['error']} vs pre-registered {c['tolerance']}: {c['note'][:120]}")
    for c in cases + info:
        tag = "OK" if c["ok"] else ("info" if not np.isfinite(c["tolerance"]) else "OUTSIDE")
        print(f"[{c['kind']:<10}] {c['name']:<62} measured {c['measured']:<10} computed {c['computed']:<10} "
              f"error {c['error']:<9} tol {c['tolerance']}  {tag}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
