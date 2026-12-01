"""Showcase: fit ε and σ of the LJ model to the argon reference EOS at 85 K with fluctuation-formula gradients.

Targets (NIST WebBook, saturated liquid at 85 K, density fixed at the NIST value): the configurational energy
E_conf and the pressure P. Each Newton step runs one canonical (Langevin) simulation, which yields the two
averages AND their exact-in-expectation Jacobian d(<E>, <P>)/d(ε, σ) from the fluctuation formula. No finite
differences, no extra runs. Writes results/fit.json. About 10 min on 8 CPU cores.
Then: python validation_runs.py --eps <ε> --sigma <σ> --only A,D --out validation_runs_fitted.json --tag _fitted
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis import fluct_grad_err, fluct_grad_np, frame_derivatives  # noqa: E402
from engine import build_system, initial_state, run  # noqa: E402
from md import DT, KB, M_AR, block_error  # noqa: E402
from validate import nist_econf  # noqa: E402
from validation_runs import nist_liquid  # noqa: E402

T, RC, DTS = 85.0, 10.2, 0.005


def evaluate(eps_K, sig, steps, seed=3):
    st = nist_liquid(T)
    sysm = build_system(5, st["rho"], M_AR)
    x, v, gen = initial_state(sysm, 5, T, seed)
    e, s = torch.tensor(eps_K * KB, dtype=DT), torch.tensor(sig, dtype=DT)
    x, v, _, _ = run(sysm, x, v, e, s, RC, 2000, DTS, mode="langevin", T=250.0, gamma=5.0, gen=gen)
    x, v, _, _ = run(sysm, x, v, e, s, RC, 4000, DTS, mode="langevin", T=T, gamma=5.0, gen=gen)
    x, v, _, tr = run(sysm, x, v, e, s, RC, steps, DTS, mode="langevin", T=T, gamma=1.0, gen=gen, sample_every=20)
    fd = frame_derivatives(tr.frames, sysm, eps_K, sig, RC, T)
    beta = 1 / (KB * T)
    out = {}
    for key in ("E", "P"):
        out[key] = float(fd[key].mean())
        out[key + "_err"] = block_error(fd[key])
        out["d" + key] = fluct_grad_np(fd[key], fd["d" + key], fd["dU"], beta).tolist()
        out["d" + key + "_err"] = fluct_grad_err(fd[key], fd["d" + key], fd["dU"], beta).tolist()
    return out


def main():
    torch.set_num_threads(8)
    e_ref = nist_econf()[0]
    p_ref = nist_liquid(T)["p_MPa"]
    th = np.array([120.0, 3.4])
    hist = []
    for it in range(6):
        t0 = time.time()
        r = evaluate(*th, steps=20000)
        res = np.array([r["E"] - e_ref, r["P"] - p_ref])
        J = np.array([r["dE"], r["dP"]])
        hist.append({"iter": it, "eps_K": th[0], "sigma_A": th[1], **r, "res": res.tolist(), "seconds": time.time() - t0})
        print(hist[-1], flush=True)
        if abs(res[0]) < 2 * r["E_err"] and abs(res[1]) < 2 * r["P_err"]:
            break
        step = -np.linalg.solve(J, res)
        step *= min(1.0, 0.03 / max(abs(step[0]) / th[0], abs(step[1]) / th[1]))   # trust region: <= 3 % per step
        th = th + step
    out = {"targets": {"E_conf": e_ref, "P_MPa": p_ref, "T": T, "rho_A3": nist_liquid(T)["rho"]},
           "model": {"rc_A": RC, "N": 500, "production_ps": 100, "thermostat": "Langevin, gamma = 1/ps"},
           "start": {"eps_K": 120.0, "sigma_A": 3.4}, "history": hist,
           "fitted": {"eps_K": float(th[0]), "sigma_A": float(th[1])}}
    (HERE / "results/fit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
