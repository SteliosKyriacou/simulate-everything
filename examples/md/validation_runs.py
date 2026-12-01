"""Expensive runs behind the benchmark validation (about 15 min on 8 CPU cores). Writes
results/validation_runs.json and the curves (results/*.csv); validate.py then compares them with the data.

  A  liquid argon at 85 K, NIST saturated-liquid density, 2048 atoms: E_conf, P, g(r), S(Q)
  D  self-diffusion near the triple point (84.4 K, NIST density) for N = 864, 2048, 4000 (finite-size study)
  B  the NIST SRS Lennard-Jones benchmark (T* = 0.85; rho* = 0.776, 0.84, 0.90; N = 500; rc = 3 sigma)

Model for A and D (fixed BEFORE comparing): Lennard-Jones with Rahman's (1964) argon parameters
eps/k = 120 K, sigma = 3.4 Å, truncated and shifted at rc = 3 sigma = 10.2 Å, standard tail corrections.
Usage: python validation_runs.py [--quick] [--only A,D,B] [--eps 120 --sigma 3.4 --out FILE --tag _x]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis import diffusion, msd_curve, rdf, sq_direct, yeh_hummer  # noqa: E402
from engine import build_system, initial_state, run  # noqa: E402
from md import ACC, DT, KB, M_AR, MPA, NA, block_error, k_shells, tail_corrections  # noqa: E402

RES = HERE / "results"


def nist_liquid(T):
    """Saturated-liquid density (Å⁻³), pressure (MPa), internal energy (kJ/mol), viscosity (Pa s) at T,
    linear interpolation in the NIST WebBook table (data/nist_webbook_argon_saturation_84-86K.tsv)."""
    rows = [l.split("\t") for l in (HERE / "data/nist_webbook_argon_saturation_84-86K.tsv").read_text().splitlines()[1:]]
    a = np.array([[float(r[0]), float(r[1]), float(r[2]), float(r[4]), float(r[11])] for r in rows])
    v = [np.interp(T, a[:, 0], a[:, k]) for k in range(1, 5)]
    return {"rho": v[1] * 1e3 * NA / 1e30, "p_MPa": v[0], "U_kJmol": v[2], "eta_Pa_s": v[3] * 1e-6}


def equilibrate(sysm, ncell, T, eps, sig, rc, dt, seed, t_melt=10.0, t_cool=20.0):
    x, v, gen = initial_state(sysm, ncell, T, seed)
    x, v, _, _ = run(sysm, x, v, eps, sig, rc, int(t_melt / dt), dt, mode="langevin", T=max(2.5 * T, 250.0), gamma=5.0, gen=gen)
    x, v, _, _ = run(sysm, x, v, eps, sig, rc, int(t_cool / dt), dt, mode="langevin", T=T, gamma=5.0, gen=gen)
    return x, v, gen


def adjust_T(sysm, x, v, T, eps, sig, rc, dt, rounds=3, steps=2000):
    """NVE segments followed by velocity rescaling so the NVE average temperature is T."""
    for _ in range(rounds):
        x, v, _, tr = run(sysm, x, v, eps, sig, rc, steps, dt)
        tm = np.mean(tr.K2[1:]) / ((3 * sysm.n - 3) * KB)
        v = v * math.sqrt(T / tm)
    return x, v


def thermo(tr, sysm, eps, sig, rc, T):
    """E_conf (truncated LJ + tail, kJ/mol per atom) and P (MPa, with tail) per step, from the trace."""
    u_tail, p_tail = tail_corrections(eps, sig, rc, sysm.rho)
    c2 = sig * sig / (rc * rc)
    uc = 4 * eps * (c2 ** 6 - c2 ** 3)
    U, W, K2, nin = (np.asarray(a[1:], dtype=float) for a in (tr.U, tr.W, tr.K2, tr.n_in))
    E = (U + nin * uc) / sysm.n + u_tail
    P = ((K2 + W) / (3 * sysm.vol) + p_tail) * MPA
    Tk = K2 / ((3 * sysm.n - 3) * KB)
    return E, P, Tk


def case_A(eps_K, sig, ncell, quick, seed=11, tag=""):
    T = 85.0
    st = nist_liquid(T)
    sysm = build_system(ncell, st["rho"], M_AR)
    eps, rc, dt = eps_K * KB, 3 * sig, 0.005
    t0 = time.time()
    x, v, gen = equilibrate(sysm, ncell, T, eps, sig, rc, dt, seed)
    steps = 8000 if quick else 40000
    x, v, _, tr = run(sysm, x, v, eps, sig, rc, steps, dt, mode="langevin", T=T, gamma=1.0, gen=gen, sample_every=200)
    E, P, Tk = thermo(tr, sysm, eps, sig, rc, T)
    r, g = rdf(tr.frames, sysm, nbins=300)
    kv, shell, qc = k_shells(sysm.box, 0.4, 12.0, 0.05, 60, seed=0)
    S = sq_direct(tr.frames, kv, shell)
    np.savetxt(RES / f"argon85_gr{tag}.csv", np.c_[r, g], delimiter=",", header="r_A,g", comments="")
    np.savetxt(RES / f"argon85_sq{tag}.csv", np.c_[qc, S], delimiter=",", header="Q_invA,S", comments="")
    return {"T": T, "rho_A3": st["rho"], "N": sysm.n, "box_A": sysm.box, "eps_K": eps_K, "sigma_A": sig, "rc_A": rc,
            "dt_ps": dt, "production_ps": steps * dt, "frames": len(tr.frames),
            "E_conf": float(E.mean()), "E_conf_err": block_error(E), "P_MPa": float(P.mean()), "P_MPa_err": block_error(P),
            "T_mean": float(Tk.mean()), "nist": st, "seconds": time.time() - t0}


def case_D(eps_K, sig, ncells, quick, seed=21, tag=""):
    T = 84.4
    st = nist_liquid(T)
    out = {"T": T, "rho_A3": st["rho"], "eta_Pa_s": st["eta_Pa_s"], "runs": []}
    eps, rc, dt = eps_K * KB, 3 * sig, 0.005
    for ncell in ncells:
        t0 = time.time()
        sysm = build_system(ncell, st["rho"], M_AR)
        x, v, gen = equilibrate(sysm, ncell, T, eps, sig, rc, dt, seed + ncell)
        x, v = adjust_T(sysm, x, v, T, eps, sig, rc, dt, rounds=2 if quick else 3)
        steps = 6000 if quick else 20000
        x, v, _, tr = run(sysm, x, v, eps, sig, rc, steps, dt, sample_every=20)
        tf = 20 * dt
        t, m = msd_curve(tr.frames, tf, int(10.0 / tf))
        D = diffusion(t, m, 2.0, 10.0)
        Tm = float(np.mean(tr.K2[1:]) / ((3 * sysm.n - 3) * KB))
        Etot = (np.asarray(tr.U) + 0.5 * np.asarray(tr.K2)) / sysm.n
        out["runs"].append({"N": sysm.n, "box_A": sysm.box, "T_mean": Tm, "D_A2ps": D,
                            "D_cm2s": D * 1e-4, "E_drift_kJmol_per_atom": float(Etot[-1] - Etot[0]),
                            "E_fluct_kJmol_per_atom": float(Etot.std()), "seconds": time.time() - t0})
        np.savetxt(RES / f"msd_N{sysm.n}{tag}.csv", np.c_[t, m], delimiter=",", header="t_ps,msd_A2", comments="")
    # finite-size extrapolation D(L) = D_inf - c/L (Yeh & Hummer 2004), and the hydrodynamic correction itself
    L = np.array([r["box_A"] for r in out["runs"]])
    Dv = np.array([r["D_A2ps"] for r in out["runs"]])
    if len(L) > 1:
        p = np.polyfit(1 / L, Dv, 1)
        out["D_inf_extrap_cm2s"] = float(p[1]) * 1e-4
        out["slope_A3ps"] = float(p[0])
    big = out["runs"][-1]
    out["D_YH_cm2s"] = (big["D_A2ps"] + yeh_hummer(big["T_mean"], st["eta_Pa_s"], big["box_A"])) * 1e-4
    return out


def case_B(quick, seed=31):
    sig, eps_K = 3.4, 120.0
    eps = eps_K * KB
    tau = sig * math.sqrt(M_AR / (eps * ACC))          # ps
    dt = 0.005 * tau
    Ts = 0.85
    T = Ts * eps_K
    rc = 3 * sig
    rows = []
    for rs in (0.776, 0.84, 0.90):
        t0 = time.time()
        sysm = build_system(5, rs / sig ** 3, M_AR)
        x, v, gen = initial_state(sysm, 5, T, seed)
        x, v, _, _ = run(sysm, x, v, eps, sig, rc, int(10 * tau / dt), dt, mode="langevin", T=3 * T, gamma=5.0, gen=gen)
        x, v, _, _ = run(sysm, x, v, eps, sig, rc, int(50 * tau / dt), dt, mode="langevin", T=T, gamma=1.0, gen=gen)
        x, v = adjust_T(sysm, x, v, T, eps, sig, rc, dt, rounds=3, steps=int(10 * tau / dt))
        steps = int((20 if quick else 100) * tau / dt)
        x, v, _, tr = run(sysm, x, v, eps, sig, rc, steps, dt, sample_every=20)
        E, P, Tk = thermo(tr, sysm, eps, sig, rc, T)
        tf = 20 * dt
        t, m = msd_curve(tr.frames, tf, int(10 * tau / tf))
        D = diffusion(t, m, 2 * tau, 10 * tau)
        rows.append({"rho_star": rs, "T_star": float(Tk.mean() / eps_K), "U_star": float(E.mean() / eps),
                     "U_star_err": block_error(E) / eps, "p_star": float(P.mean() / MPA * sig ** 3 / eps),
                     "p_star_err": block_error(P) / MPA * sig ** 3 / eps,
                     "D_star": float(D * math.sqrt(M_AR / (eps * ACC)) / sig), "seconds": time.time() - t0})
    return {"N": 500, "rc_sigma": 3.0, "dt_tau": 0.005, "production_tau": 20 if quick else 100, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="A,D,B")
    ap.add_argument("--eps", type=float, default=120.0)
    ap.add_argument("--sigma", type=float, default=3.4)
    ap.add_argument("--out", default="validation_runs.json")
    ap.add_argument("--tag", default="", help="suffix for the curve files (e.g. _fitted)")
    a = ap.parse_args()
    torch.set_num_threads(8)
    RES.mkdir(exist_ok=True)
    f = RES / a.out
    out = json.loads(f.read_text()) if f.exists() else {}
    out["protocol"] = __doc__.strip().splitlines()[0]
    which = a.only.split(",")
    if "A" in which:
        out["A"] = case_A(a.eps, a.sigma, 8, a.quick, tag=a.tag)
        print("A", {k: v for k, v in out["A"].items() if k != "nist"}, flush=True)
    if "D" in which:
        out["D"] = case_D(a.eps, a.sigma, (6, 8) if a.quick else (6, 8, 10), a.quick, tag=a.tag)
        print("D", out["D"], flush=True)
    if "B" in which:
        out["B"] = case_B(a.quick)
        print("B", out["B"], flush=True)
    f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
