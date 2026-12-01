"""simulate solver contract for the Lennard-Jones MD solver (md.py, engine.py; see sim.yaml).

Parameters: eps_K = ε/k_B (K), sigma_A = σ (Å). Two configuration families:
  method "adjoint"      deterministic NVE trajectory from a fixed equilibrated start; outputs are trajectory
                        averages; gradients by the exact discrete adjoint of velocity Verlet (Taylor-testable).
  method "fluctuation"  canonical (Langevin NVT) run; outputs are ensemble averages; gradients by the
                        fluctuation formula d<A>/dθ = −β(<A U_θ> − <A><U_θ>) + <A_θ>.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import fluct_grad_err, fluct_grad_np, frame_derivatives, rdf  # noqa: E402
from engine import Objective, build_system, initial_state, nve_adjoint, run  # noqa: E402
from md import DT, KB, M_AR, MPA, block_error  # noqa: E402

REF = {"eps_K": 120.0, "sigma_A": 3.4}     # Rahman (1964) argon parameters
torch.set_num_threads(min(8, torch.get_num_threads()))   # small systems: more threads only add overhead

CONFIGS = {
    # seconds: used by `simulate check` (Taylor test). 108 atoms, C² switched cutoff, 1 ps NVE.
    "check": dict(method="adjoint", n_cell=3, rho=0.02125, T=85.0, rc=8.0, rs=7.0, dt=0.005,
                  equil_steps=400, steps=200, seed=1, gamma=5.0, ckpt=64),
    # a longer adjoint run in the physical (truncated-and-shifted) model, 256 atoms, 5 ps
    "adjoint": dict(method="adjoint", n_cell=4, rho=0.021249, T=85.0, rc=10.2, rs=None, dt=0.005,
                    equil_steps=4000, steps=1000, seed=1, gamma=5.0, ckpt=250),
    # liquid argon at 85 K, saturated-liquid density (NIST), 500 atoms, 20 ps equilibration + 100 ps NVT
    "default": dict(method="fluctuation", n_cell=5, rho=0.021249, T=85.0, rc=10.2, rs=None, dt=0.005,
                    equil_steps=4000, steps=20000, sample_every=20, seed=1, gamma=1.0),
}
CONFIGS["fast"] = dict(CONFIGS["default"], equil_steps=2000, steps=4000, sample_every=10)


def default_params() -> dict:
    return dict(REF)


def _cfg(config):
    return dict(CONFIGS["default"] if config is None else config)


@lru_cache(maxsize=8)
def _start(key):
    """Equilibrated starting state with the REFERENCE parameters (so it does not depend on θ)."""
    c = dict(key)
    sysm = build_system(c["n_cell"], c["rho"], M_AR)
    x, v, gen = initial_state(sysm, c["n_cell"], c["T"], c["seed"])
    eps, sig = torch.tensor(REF["eps_K"] * KB, dtype=DT), torch.tensor(REF["sigma_A"], dtype=DT)
    x, v, _, _ = run(sysm, x, v, eps, sig, c["rc"], c["equil_steps"], c["dt"], mode="langevin", T=c["T"],
                     gamma=c["gamma"], gen=gen, rs=c.get("rs"))
    return sysm, x, v, gen.get_state()


def _key(c):
    return tuple(sorted((k, c.get(k)) for k in ("n_cell", "rho", "T", "rc", "rs", "dt", "equil_steps", "seed", "gamma")))


def _objectives(sysm, n):
    return {"U_avg": Objective(aU=1 / (n * sysm.n)),
            "P_avg": Objective(aW=MPA / (3 * sysm.vol * n), aK=MPA / (3 * sysm.vol * n)),
            "msd_final": Objective(aM=1 / sysm.n)}


def _adjoint(params, c, want_grad):
    sysm, x0, v0, _ = _start(_key(c))
    th = torch.tensor([float(np.asarray(params["eps_K"])), float(np.asarray(params["sigma_A"]))], dtype=DT)
    eps, sig = th[0] * KB, th[1]
    vals, g = nve_adjoint(sysm, x0, v0, eps, sig, c["rc"], c["dt"], c["steps"], _objectives(sysm, c["steps"]),
                          ckpt=c.get("ckpt", 200), rs=c.get("rs"))
    # chain rule eps_kJ = KB * eps_K
    grads = {k: {"eps_K": float(v[0]) * KB, "sigma_A": float(v[1])} for k, v in g.items()}
    return vals, grads


def _fluctuation(params, c):
    sysm = build_system(c["n_cell"], c["rho"], M_AR)
    x, v, gen = initial_state(sysm, c["n_cell"], c["T"], c["seed"])
    eK, sA = float(np.asarray(params["eps_K"])), float(np.asarray(params["sigma_A"]))
    eps, sig = torch.tensor(eK * KB, dtype=DT), torch.tensor(sA, dtype=DT)
    x, v, _, _ = run(sysm, x, v, eps, sig, c["rc"], c.get("melt_steps", 2000), c["dt"], mode="langevin", T=250.0,
                     gamma=5.0, gen=gen, rs=c.get("rs"))     # melt the initial fcc lattice
    x, v, _, _ = run(sysm, x, v, eps, sig, c["rc"], c["equil_steps"], c["dt"], mode="langevin", T=c["T"],
                     gamma=5.0, gen=gen, rs=c.get("rs"))
    x, v, _, tr = run(sysm, x, v, eps, sig, c["rc"], c["steps"], c["dt"], mode="langevin", T=c["T"],
                      gamma=c["gamma"], gen=gen, sample_every=c["sample_every"], rs=c.get("rs"))
    fd = frame_derivatives(tr.frames, sysm, eK, sA, c["rc"], c["T"], rs=c.get("rs"))
    beta = 1 / (KB * c["T"])
    out = {"E_conf": float(fd["E"].mean()), "P_MPa": float(fd["P"].mean()),
           "E_conf_err": block_error(fd["E"]), "P_MPa_err": block_error(fd["P"]),
           "T": float(np.mean(tr.K2[1:]) / (3 * sysm.n * KB))}
    r, g = rdf(tr.frames[::5], sysm, nbins=150)
    out["g_peak"] = float(g.max())
    out["r_peak_A"] = float(r[g.argmax()])
    grads, errs = {}, {}
    for name, key in (("E_conf", "E"), ("P_MPa", "P")):
        gg = fluct_grad_np(fd[key], fd["d" + key], fd["dU"], beta)
        ee = fluct_grad_err(fd[key], fd["d" + key], fd["dU"], beta)
        grads[name] = {"eps_K": float(gg[0]), "sigma_A": float(gg[1])}
        errs[name] = {"eps_K": float(ee[0]), "sigma_A": float(ee[1])}
    return out, grads, errs


def simulate(params, config=None) -> dict:
    c = _cfg(config)
    if c["method"] == "adjoint":
        vals, _ = _adjoint(params, c, False)
        return {k: float(v) for k, v in vals.items()}
    out, _, _ = _fluctuation(params, c)
    return out


def gradients(params, outputs=None, wrt=None, config=None) -> dict:
    c = _cfg(config)
    wrt = list(wrt or ["eps_K", "sigma_A"])
    if c["method"] == "adjoint":
        _, g = _adjoint(params, c, True)
    else:
        _, g, _ = _fluctuation(params, c)
    outputs = list(outputs or g)
    return {o: {k: np.asarray(g[o][k]) for k in wrt} for o in outputs}
