"""Validation against public benchmark data -> results/VALIDATION.json (format: simulate_everything/validation.py).

The flow solves take 15 min (coarse) to hours (default grid), so this script does not re-run them. It reads
compact data extracted from the stored solutions (`python postprocess.py <tag> <solution.pt> --csv`,
`python flatplate.py 2`) and compares them with the downloaded benchmark data in data/:

  experiment  ONERA M6, AGARD AR-138 test 2308 (M 0.8395, alpha 3.06 deg, Re_MAC 11.72e6): measured Cp at the
              7 span stations vs the solution on the finest converged grid (GRIDS: fine_le, 1.08M cells, else
              default, 0.97M cells); the other grids' errors are reported with each case (grid convergence). Metric: RMS of Cp(computed) - Cp(measured)
              over the pressure taps of the station (computed Cp interpolated linearly in x/c on the same surface).
  reference   NASA TMR ONERA M6, SA-neg, FUN3D-FV finest grid (60.8M points): CL and CD (converted to this
              solver's reference area; different turbulence model, Mach 0.84, sharp-TE geometry).
  reference   NASA TMR 2DZP turbulent flat plate, SST, CFL3D finest grid (545 x 385): Cf at x = 0.97 and the Cf
              distribution along the plate, vs the 224 x 128 solution of flatplate.py.

Tolerances (fixed before the comparison; see results/REPORT.md section 1):
  Cp:  measurement uncertainty ~0.01-0.02 in Cp (AR-138), plus shock smearing: on the default grid a shock with a
       Cp jump of ~0.6 is spread over 2-3 cells (~4 % chord), so 1-2 taps per station carry errors of 0.2-0.4;
       over ~34-45 taps that alone gives an RMS of ~0.05-0.07. Tolerance 0.08 for eta <= 0.90; 0.12 for
       eta = 0.96 and 0.99, where the modelled tip (30 mm parabolic cap instead of the real 22 mm body of
       revolution) and the tip vortex dominate.
  CL, CD vs TMR SA: grid-convergence index of this solver's default grid, GCI = 1.25 |f_coarse - f_default| /
       (2^p - 1) with p = 1 (shock capturing is first order at shocks; coarse and default differ by 2x in every
       direction), plus 5 % for the turbulence model (SA-neg vs SST) and 1 % for the geometry (blunt vs sharp
       trailing edge, tip shape). The tolerance stays this pre-registered value when the computed value comes
       from fine_le: fine_le is not a uniform refinement of the default grid, so it gives no new GCI.
  Flat plate: TMR's own grids with 13k-52k cells are within 0.3-1.0 % of the finest value, the domain and grid
       stretching here differ from TMR's, and the smoothed SST switches change the model by <= 0.5 %:
       3 % for Cf(0.97); 5 % RMS for the distribution over 0.1 <= x <= 2 (more sensitive near the leading edge).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S_REF = 0.7532                        # this solver's reference area (m^2, mesh.S_REF)
TMR_SCALE_TO_M = 1.1963 / 1.47601797621980          # TMR grids: root chord = 1; semispan 1.1963 m
TMR_SREF_M2 = 1.15315084119231 * TMR_SCALE_TO_M ** 2


def rows(path):
    with open(HERE / path) as f:
        return list(csv.DictReader(f))


GRIDS = ("fine_le", "default", "coarse")      # finest first; validation uses the first converged one


def converged(tag):
    """Whether results/<tag>_* exist and come from a converged solve (coefficients JSON, else the RESULT line of
    results/<tag>.log)."""
    f = HERE / f"results/{tag}_coefficients.json"
    if not f.exists() or not (HERE / f"results/{tag}_cp_stations.csv").exists():
        return False
    solve = json.loads(f.read_text()).get("solve")
    if solve is not None:
        return bool(solve["converged"])
    log = HERE / f"results/{tag}.log"
    lines = [l.split() for l in log.read_text().splitlines() if l.startswith(f"RESULT {tag} ")] if log.exists() else []
    return bool(lines) and lines[-1][lines[-1].index("converged") + 1] == "True"


def grid_label(tag):
    d = json.loads((HERE / f"results/{tag}_coefficients.json").read_text())
    return f"{tag} grid ({d['cells'] / 1e6:.2f}M cells)"


def station_errors(tag, st):
    """Per-tap Cp(computed) - Cp(measured) at station st on grid tag: (eta, [(surface, x/c, measured, computed)])."""
    exp, comp = rows("data/m6_exp_cp.csv"), rows(f"results/{tag}_cp_stations.csv")
    e = [r for r in exp if int(r["section"]) == st]
    c = [r for r in comp if int(r["station"]) == st]
    taps = []
    for surf in ("upper", "lower"):
        cs = sorted((float(r["x_over_c"]), float(r["cp"])) for r in c if r["surface"] == surf)
        x, cp = np.array(cs).T
        for r in e:
            if r["surface"] == surf:
                xe, ce = float(r["x_over_c"]), float(r["cp"])
                taps.append((surf, xe, ce, float(np.interp(xe, x, cp))))
    return float(c[0]["eta"]), e, taps


def cp_cases(tag, others=()):
    cases = []
    for st in range(1, 8):
        eta, e, taps = station_errors(tag, st)
        err = [cc - ce for _, _, ce, cc in taps]
        rms = float(np.sqrt(np.mean(np.square(err))))
        tol = 0.08 if eta <= 0.905 else 0.12
        other = {}
        for o in others:
            eo = [cc - ce for _, _, ce, cc in station_errors(o, st)[2]]
            other[o] = round(float(np.sqrt(np.mean(np.square(eo)))), 4)
        cases.append({
            "name": f"ONERA M6 Cp, station {st} (eta = {float(e[0]['eta_corrected']):.2f})", "kind": "experiment",
            "source": "Schmitt & Charpin, AGARD AR-138 (1979), test 2308; via NASA TMR case_2308.dat",
            "data": "data/m6_exp_cp.csv", "computed_file": f"results/{tag}_cp_stations.csv",
            "metric": "RMS of Cp(computed) - Cp(measured) over the station's pressure taps",
            "n_taps": len(err), "max_abs_diff": float(np.max(np.abs(err))),
            "error": round(rms, 4), "tolerance": tol, "ok": rms <= tol,
            **({"error_on_other_grids": other} if other else {}),
            "note": f"{grid_label(tag)}, computed station eta = {eta}"})
    return cases


def tmr_cases(tag):
    ref = json.loads((HERE / "data/m6_reference_coeffs.json").read_text())
    fun3d = ref["results_by_code_finest_first"]["FUN3D-FV"][0]
    v = json.loads((HERE / f"results/{tag}_coefficients.json").read_text())["coefficients"]
    d = json.loads((HERE / "results/default_coefficients.json").read_text())["coefficients"]
    c = json.loads((HERE / "results/coarse_coefficients.json").read_text())["coefficients"]
    scale = TMR_SREF_M2 / S_REF          # same force, this solver's reference area
    cases = []
    for k, kr in (("CL", "CL"), ("CD", "CD")):
        meas = fun3d[kr] * scale
        rel = (v[k] - meas) / meas
        gci = 1.25 * abs(c[k] - d[k]) / (2 ** 1 - 1) / abs(d[k])
        tol = gci + 0.05 + 0.01
        cases.append({
            "name": f"ONERA M6 {k} vs TMR SA-neg (FUN3D-FV, 60.8M points)", "kind": "reference",
            "source": "NASA TMR ONERA M6 SA verification, combined_forces_pitchmom_maxmut.dat; AIAA 2018-1102",
            "data": "data/m6_reference_coeffs.json", "computed_file": f"results/{tag}_coefficients.json",
            "measured": round(meas, 6), "computed": round(v[k], 6), "metric": "relative difference",
            "error": round(abs(rel), 4), "signed_error": round(rel, 4), "tolerance": round(tol, 4),
            "ok": abs(rel) <= tol,
            "computed_by_grid": {"coarse": round(c[k], 6), "default": round(d[k], 6), tag: round(v[k], 6)},
            "note": (f"{grid_label(tag)}; TMR value x {scale:.4f} (reference area {TMR_SREF_M2:.4f} -> {S_REF} m^2); "
                     f"tolerance = GCI of the default grid {gci:.4f} (coarse {k} = {c[k]:.5f}, default "
                     f"{d[k]:.5f}, p = 1) + 0.05 (SA vs SST) + 0.01 (geometry)")})
    return cases


def flatplate_cases(scale=2):
    fp = json.loads((HERE / f"results/flatplate_s{scale}.json").read_text())
    ref = json.loads((HERE / "data/flatplate_sst_cf.json").read_text())
    cf_ref = ref["Cf_x0.97_by_grid"]["CFL3D"][0]["Cf"]
    rel = fp["cf_x0.97"] / cf_ref - 1
    cases = [{
        "name": f"TMR flat plate Cf(x = 0.97), {fp['cells']} cells", "kind": "reference",
        "source": "NASA TMR 2DZP flat plate, SST, CFL3D 545 x 385 grid (cf_convergence_sstv.dat)",
        "data": "data/flatplate_sst_cf.json", "computed_file": f"results/flatplate_s{scale}.json",
        "measured": cf_ref, "computed": fp["cf_x0.97"], "metric": "relative difference",
        "error": round(abs(rel), 4), "signed_error": round(rel, 4), "tolerance": 0.03, "ok": abs(rel) <= 0.03}]
    dist = [r for r in rows("data/flatplate_sst_cf.csv") if r["code"] == "CFL3D"]
    xr, cr = np.array([[float(r["x"]), float(r["cf"])] for r in dist]).T
    xc, cc = np.loadtxt(HERE / f"results/flatplate_cf_s{scale}.csv", delimiter=",", skiprows=1).T
    m = (xr >= 0.1) & (xr <= 2.0)
    relv = np.interp(xr[m], xc, cc) / cr[m] - 1
    rms = float(np.sqrt(np.mean(relv ** 2)))
    cases.append({
        "name": f"TMR flat plate Cf distribution, 0.1 <= x <= 2, {fp['cells']} cells", "kind": "reference",
        "source": "NASA TMR 2DZP flat plate, SST, CFL3D 545 x 385 grid (cf_plate_sstv.dat)",
        "data": "data/flatplate_sst_cf.csv", "computed_file": f"results/flatplate_cf_s{scale}.csv",
        "metric": "RMS relative difference at the TMR points", "n_points": int(m.sum()),
        "max_rel_diff": round(float(np.max(np.abs(relv))), 4),
        "error": round(rms, 4), "tolerance": 0.05, "ok": rms <= 0.05})
    return cases


def main():
    tag = next(t for t in GRIDS if converged(t))
    cases = cp_cases(tag, [t for t in GRIDS if t != tag and converged(t)]) + tmr_cases(tag) + flatplate_cases()
    bad = [c["name"] for c in cases if not c["ok"]]
    out = {"cases": cases, "grid": tag,
           "summary": (f"{grid_label(tag)}: {len(cases) - len(bad)}/{len(cases)} cases within tolerance"
                       + (f"; outside: {', '.join(bad)}" if bad else ""))}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/VALIDATION.json").write_text(json.dumps(out, indent=1))
    for c in cases:
        print(f"[{c['kind']:<10}] {c['name']:<62} error {c['error']:<8} tol {c['tolerance']:<7} "
              f"{'OK' if c['ok'] else 'OUTSIDE'}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
