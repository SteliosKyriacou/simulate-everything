"""Compute the benchmark structures at the validation settings and store compact results in results/.

    python run_validation.py iris      # 300 GHz WR-3.4 iris filter (Lin & Cheng 2022)      ~10 min
    python run_validation.py patch     # inset-fed patch antenna (Vandenbosch 2011)         ~1 h
    python run_validation.py lowpass   # microstrip low-pass filter (Sheen 1990/1991)       ~20 min
    python run_validation.py all

validate.py compares these files with data/ (fast). Settings are fixed here (mesh, box, PML, sweep) and recorded
in each output file together with the solver order and the number of unknowns.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fem import C0, MU0, Z0  # noqa: E402
from geometry import iris_filter, planar_box, pml_stretch_box  # noqa: E402
from problem import EigenMode, Problem, RectMode, WavePort  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
MM, UM = 1e-3, 1e-6


def _sweep(pr, freqs, log):
    rows = []
    for f in freqs:
        t = time.time()
        S = pr.sparams(f).detach().numpy()
        rows.append([f / 1e9] + [x for s in S.ravel() for x in (s.real, s.imag)])
        print(f"{log} {f/1e9:8.3f} GHz  |S11| {20*np.log10(abs(S[0,0])):7.2f} dB"
              + (f"  |S21| {20*np.log10(abs(S[1,0])):7.2f} dB" if S.shape[0] > 1 else "") + f"  {time.time()-t:.1f}s",
              flush=True)
    return np.array(rows)


def _save(name, rows, P, meta):
    hdr = ["freq_GHz"] + [f"S{i+1}{j+1}_{c}" for i in range(P) for j in range(P) for c in ("re", "im")]
    np.savetxt(RES / f"{name}_sparams.csv", rows, delimiter=",", header=",".join(hdr), comments="", fmt="%.10g")
    (RES / f"{name}_meta.json").write_text(json.dumps(meta, indent=1))


# ------------------------------------------------------------------ 300 GHz iris filter
IRIS = dict(a=864 * UM, b=432 * UM, t=100 * UM, W=[562, 471, 439, 431, 439, 471, 562], L=[441, 507, 531, 531, 507, 441],
            fillet=75 * UM, feed=300 * UM, block=22 * MM, h=55 * UM, f_fit=292.28e9, il_straight_dB=0.91)


def te10_alpha_c(Rs, a, b, f):
    """Conductor attenuation of TE10 (Np/m), Pozar eq. 3.96: Rs (2 b pi^2 + a^3 k^2) / (a^3 b beta k eta)."""
    k = 2 * np.pi * f / C0
    beta = np.sqrt(k * k - (np.pi / a) ** 2)
    return Rs * (2 * b * np.pi ** 2 + a ** 3 * k ** 2) / (a ** 3 * b * beta * k * Z0)


def run_iris():
    c = IRIS
    a, b = c["a"], c["b"]
    # wall surface resistance from the measured straight guide (0.91 dB over 22 mm at the band centre)
    alpha_per_Rs = te10_alpha_c(1.0, a, b, c["f_fit"])
    Rs = c["il_straight_dB"] / (20 * np.log10(np.e) * c["block"]) / alpha_per_Rs
    sigma = 2 * np.pi * c["f_fit"] * MU0 / (2 * Rs ** 2)
    m, _ = iris_filter(a, b, c["t"], [w * UM for w in c["W"]], [x * UM for x in c["L"]], c["feed"], fillet=c["fillet"],
                       h_max=c["h"])
    L = float(m.nodes[:, 2].max())
    extra = (c["block"] - L) / 2                       # unmeshed straight guide on each side, added analytically
    freqs = np.arange(266e9, 320.01e9, 0.25e9)
    rows = []
    pr = Problem(m, {1: (1.0, 1.0)}, impedance={"wall": 1.0},
                 ports=[WavePort("port1", [RectMode((0, 0, 0), (1, 0, 0), (0, 1, 0), a, b)]),
                        WavePort("port2", [RectMode((0, 0, L), (1, 0, 0), (0, 1, 0), a, b)])], order=2)
    for f in freqs:
        Rs_f = np.sqrt(2 * np.pi * f * MU0 / (2 * sigma))
        pr.impedance["wall"] = (1 + 1j) * Rs_f            # Zs = (1 + j) sqrt(w mu0 / (2 sigma))
        S = pr.sparams(f).detach().numpy()
        att = np.exp(-te10_alpha_c(Rs_f, a, b, f) * extra)     # amplitude factor per side
        S = S * np.array([[att ** 2, att ** 2], [att ** 2, att ** 2]])
        rows.append([f / 1e9] + [x for s in S.ravel() for x in (s.real, s.imag)])
        print(f"iris {f/1e9:7.2f} GHz |S11| {20*np.log10(abs(S[0,0])):7.2f} |S21| {20*np.log10(abs(S[1,0])):7.2f}",
              flush=True)
    _save("iris", np.array(rows), 2, {"order": 2, "tets": len(m.tets), "unknowns": pr.n, "h_max_um": c["h"] / UM,
                                      "fillet_um": c["fillet"] / UM, "meshed_length_mm": L / MM,
                                      "analytic_feed_each_side_mm": extra / MM, "sigma_eff_S_per_m": sigma,
                                      "Rs_at_fit_ohm": Rs, "note": "ports at the meshed feed ends; the remaining "
                                      "straight guide of the 22 mm block is applied as TE10 attenuation exp(-alpha_c L) "
                                      "per side (reflections of a lossy uniform guide are negligible)"})


# ------------------------------------------------------------------ patch antenna
PATCH = dict(L1=30.4 * MM, L2=5.7 * MM, W=15.2 * MM, Ws=3.8 * MM, H=5.07 * MM, d=1.52 * MM, eps=3.38 - 0.0074j,
             margin=35 * MM, air=35 * MM, pml=20 * MM, smax=5.0, h_metal=0.2 * MM, h_air=5 * MM, win=(9 * MM, 8 * MM))


def patch_problem(c=PATCH, port_wall="pec"):
    L1, L2, W, Ws, H, d = c["L1"], c["L2"], c["W"], c["Ws"], c["H"], c["d"]
    g = (W - 2 * H - Ws) / 2
    metal = [(0, L1 + L2, -Ws / 2, Ws / 2), (L1, L1 + W, -W / 2, W / 2),
             ("hole", L1, L1 + L2, Ws / 2, Ws / 2 + g), ("hole", L1, L1 + L2, -Ws / 2 - g, -Ws / 2)]
    m, (lo, hi) = planar_box(metal, (0, L1 + W + c["margin"]), (-W / 2 - c["margin"], W / 2 + c["margin"]), d,
                             c["air"], c["pml"], ("x1", "y0", "y1", "z1"), [("port1", "x0", 0.0) + c["win"]],
                             c["h_air"], c["h_metal"])
    pec = ["pec", "pmlout"] + (["portwall"] if port_wall == "pec" else [])
    imp = {"abc": Z0} if port_wall == "pec" else {"abc": Z0, "portwall": Z0}
    pr = Problem(m, {1: (1, 1), 2: (c["eps"], 1), 3: (1, 1), 4: (c["eps"], 1)}, pec=pec, impedance=imp,
                 ports=[WavePort("port1", [EigenMode(1, ref=((0, 0, d), (0, 0, 0)))])],
                 pml=pml_stretch_box(lo, hi, c["pml"], c["smax"]), order=2)
    return m, pr


def run_patch():
    m, pr = patch_problem()
    freqs = np.unique(np.concatenate([np.arange(4.5e9, 6.51e9, 0.1e9), np.arange(5.15e9, 5.451e9, 0.01e9)]))
    rows = _sweep(pr, freqs, "patch")
    _save("patch", rows, 1, {"order": 2, "tets": len(m.tets), "unknowns": pr.n,
                             **{k: (v if not isinstance(v, complex) else [v.real, v.imag]) for k, v in PATCH.items()},
                             "port_wall": "pec (SMA flange)"})


# ------------------------------------------------------------------ microstrip low-pass filter
LPF = dict(d=0.794 * MM, er=2.2, ws=2.413 * MM, Ls=20.32 * MM, Wsec=2.54 * MM, off=5.65 * MM, Lf=8.466 * MM,
           margin=25 * MM, air=20 * MM, pml=10 * MM, smax=5.0, h_metal=0.3 * MM, h_air=3 * MM, win=(12 * MM, 8 * MM))


def lowpass_problem(c=LPF):
    d, ws, Ls, Wsec, off, Lf = c["d"], c["ws"], c["Ls"], c["Wsec"], c["off"], c["Lf"]
    Ly = 2 * Lf + Wsec
    x2, x1 = (off, off + ws), (Ls - off - ws, Ls - off)
    metal = [(0, Ls, Lf, Lf + Wsec), (x2[0], x2[1], 0, Lf), (x1[0], x1[1], Lf + Wsec, Ly)]
    ports = [("port1", "y1", sum(x1) / 2) + c["win"], ("port2", "y0", sum(x2) / 2) + c["win"]]
    m, (lo, hi) = planar_box(metal, (-c["margin"], Ls + c["margin"]), (0, Ly), d, c["air"], c["pml"],
                             ("x0", "x1", "z1"), ports, c["h_air"], c["h_metal"])
    pr = Problem(m, {1: (1, 1), 2: (c["er"], 1), 3: (1, 1), 4: (c["er"], 1)}, pec=["pec", "pmlout", "portwall"],
                 impedance={"abc": Z0},
                 ports=[WavePort("port1", [EigenMode(1, ref=((sum(x1) / 2, Ly, d), (sum(x1) / 2, Ly, 0)))]),
                        WavePort("port2", [EigenMode(1, ref=((sum(x2) / 2, 0, d), (sum(x2) / 2, 0, 0)))])],
                 pml=pml_stretch_box(lo, hi, c["pml"], c["smax"]), order=2)
    return m, pr


def run_lowpass():
    m, pr = lowpass_problem()
    rows = _sweep(pr, np.arange(0.5e9, 20.01e9, 0.1e9), "lowpass")
    _save("lowpass", rows, 2, {"order": 2, "tets": len(m.tets), "unknowns": pr.n, **LPF,
                               "port_wall": "pec (connector flange)"})


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    RES.mkdir(exist_ok=True)
    for name, fn in (("iris", run_iris), ("lowpass", run_lowpass), ("patch", run_patch)):
        if which in (name, "all"):
            t = time.time()
            fn()
            print(f"{name}: {time.time() - t:.0f} s", flush=True)
