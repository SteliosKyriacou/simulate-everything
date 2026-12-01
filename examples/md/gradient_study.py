"""Gradient study (about 15 min on 8 CPU cores) -> results/gradient_study.json, results/gradients.png.

1. Trajectory adjoint vs central finite differences as the horizon grows (C² switched model, 256 atoms,
   85 K): exact for every horizon, but its magnitude and spread over initial conditions grow like e^{λt}.
2. Largest Lyapunov exponent λ (Benettin: two trajectories, renormalised separation).
3. Fluctuation-formula gradients of the canonical averages <E_conf>, <P> vs finite differences of independent
   long NVT runs at θ ± Δ (common random numbers), with statistical errors.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analysis import fluct_grad_err, fluct_grad_np, frame_derivatives  # noqa: E402
from engine import Objective, build_system, initial_state, nve_adjoint, run  # noqa: E402
from md import ACC, DT, KB, M_AR, NeighbourList, block_error, lj_forces, verlet_step  # noqa: E402

RES = HERE / "results"
RHO, T, RC, RS, DTS = 0.021249, 85.0, 10.2, 9.2, 0.005
EPS0, SIG0 = 120.0, 3.4


def start(sysm, seed, t_eq=20.0):
    x, v, gen = initial_state(sysm, 4, T, seed)
    e, s = torch.tensor(EPS0 * KB, dtype=DT), torch.tensor(SIG0, dtype=DT)
    x, v, _, _ = run(sysm, x, v, e, s, RC, 2000, DTS, mode="langevin", T=250.0, gamma=5.0, gen=gen, rs=RS)
    x, v, _, _ = run(sysm, x, v, e, s, RC, int(t_eq / DTS), DTS, mode="langevin", T=T, gamma=5.0, gen=gen, rs=RS)
    return x, v


def ubar(sysm, x, v, eps_K, n):
    ob = {"U": Objective(aU=1 / (n * sysm.n))}
    vals, g = nve_adjoint(sysm, x, v, torch.tensor(eps_K * KB, dtype=DT), torch.tensor(SIG0, dtype=DT), RC, DTS, n, ob,
                          ckpt=500, rs=RS)
    return vals["U"], float(g["U"][0]) * KB


def horizon_study(sysm, x, v):
    rows = []
    for tH in (0.25, 0.5, 1, 2, 4, 8, 16, 32):
        n = int(round(tH / DTS))
        t0 = time.time()
        J, g = ubar(sysm, x, v, EPS0, n)
        ta = time.time() - t0
        fds = {}
        for h in (1e-2, 1e-4, 1e-6):
            fds[h] = (ubar(sysm, x, v, EPS0 + h, n)[0] - ubar(sysm, x, v, EPS0 - h, n)[0]) / (2 * h)
        rows.append({"t_ps": tH, "steps": n, "Ubar": J, "adjoint": g, "fd": {str(k): v for k, v in fds.items()},
                     "adjoint_seconds": ta})
        print("horizon", rows[-1], flush=True)
    return rows


def spread_study(sysm, starts):
    out = []
    for tH in (1, 4, 16):
        gs = [ubar(sysm, x, v, EPS0, int(round(tH / DTS)))[1] for x, v in starts]
        out.append({"t_ps": tH, "adjoint": gs, "mean": float(np.mean(gs)), "std": float(np.std(gs, ddof=1))})
        print("spread", out[-1], flush=True)
    return out


def lyapunov(sysm, x, v, t_total=20.0, every=20, d0=1e-8, seed=5):
    e, s = torch.tensor(EPS0 * KB, dtype=DT), torch.tensor(SIG0, dtype=DT)
    gen = torch.Generator().manual_seed(seed)
    dx = torch.randn(x.shape, dtype=DT, generator=gen)
    dx = dx / dx.norm() * d0
    nl1, nl2 = NeighbourList(sysm.box, RC), NeighbourList(sysm.box, RC)
    f1 = lambda y: (nl1.update(y), lj_forces(y, sysm.box, e, s, RC, nl1.pairs, RS))[1]  # noqa: E731
    f2 = lambda y: (nl2.update(y), lj_forces(y, sysm.box, e, s, RC, nl2.pairs, RS))[1]  # noqa: E731
    xa, va, xb, vb = x, v, x + dx, v.clone()
    Fa, Fb = f1(xa)[0], f2(xb)[0]
    cm = ACC / sysm.mass
    logs, ts = [], []
    acc = 0.0
    for k in range(int(t_total / DTS)):
        xa, va, Fa, *_ = verlet_step(xa, va, Fa, DTS, cm, f1)
        xb, vb, Fb, *_ = verlet_step(xb, vb, Fb, DTS, cm, f2)
        if (k + 1) % every == 0:
            d = math.sqrt(float(((xb - xa) ** 2).sum()) + float((((vb - va) * DTS) ** 2).sum()))
            acc += math.log(d / d0)
            logs.append(acc)
            ts.append((k + 1) * DTS)
            xb = xa + (xb - xa) * (d0 / d)
            vb = va + (vb - va) * (d0 / d)
            Fb = f2(xb)[0]
    lam = float(np.polyfit(ts[len(ts) // 4:], logs[len(ts) // 4:], 1)[0])
    return {"lambda_per_ps": lam, "t": ts[::10], "log_growth": logs[::10]}


def nvt_average(sysm, x, v, eps_K, sig, steps, seed):
    gen = torch.Generator().manual_seed(seed)
    e, s = torch.tensor(eps_K * KB, dtype=DT), torch.tensor(sig, dtype=DT)
    x, v, _, _ = run(sysm, x, v, e, s, RC, 2000, DTS, mode="langevin", T=T, gamma=1.0, gen=gen)
    x, v, _, tr = run(sysm, x, v, e, s, RC, steps, DTS, mode="langevin", T=T, gamma=1.0, gen=gen, sample_every=10)
    return frame_derivatives(tr.frames, sysm, eps_K, sig, RC, T)


def fluctuation_study(sysm, x, v, steps=40000):
    beta = 1 / (KB * T)
    base = nvt_average(sysm, x, v, EPS0, SIG0, steps, 7)
    out = {"steps": steps, "N": sysm.n}
    for key in ("E", "P"):
        g = fluct_grad_np(base[key], base["d" + key], base["dU"], beta)
        ge = fluct_grad_err(base[key], base["d" + key], base["dU"], beta)
        out[key] = {"mean": float(base[key].mean()), "fluct": g.tolist(), "fluct_err": ge.tolist(), "fd": [], "fd_err": []}
    for j, (de, ds) in enumerate(((2.0, 0.0), (0.0, 0.02))):
        p = nvt_average(sysm, x, v, EPS0 + de, SIG0 + ds, steps, 7)
        m = nvt_average(sysm, x, v, EPS0 - de, SIG0 - ds, steps, 7)
        h = de + ds
        for key in ("E", "P"):
            out[key]["fd"].append(float((p[key].mean() - m[key].mean()) / (2 * h)))
            out[key]["fd_err"].append(float(math.hypot(block_error(p[key]), block_error(m[key])) / (2 * h)))
        print("fluct", j, out, flush=True)
    return out


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    H = res["horizon"]
    t = [r["t_ps"] for r in H]
    ax[0].loglog(t, [abs(r["adjoint"]) for r in H], "o-", label="|adjoint dŪ/dε| (one trajectory)")
    for h, mk in (("0.01", "x"), ("0.0001", "+"), ("1e-06", "1")):
        ax[0].loglog(t, [abs(r["fd"][h] - r["adjoint"]) / abs(r["adjoint"]) for r in H], mk + "--", label=f"rel. |FD−adj|, h={h} K")
    lam = res["lyapunov"]["lambda_per_ps"]
    ax[0].loglog(t, [1e-10 * math.exp(lam * x) for x in t], ":", color="gray", label=f"∝ exp(λt), λ = {lam:.2f}/ps")
    ax[0].set_xlabel("horizon t (ps)")
    ax[0].set_title("trajectory adjoint vs finite differences")
    ax[0].legend(fontsize=7)
    S = res["spread"]
    for s in S:
        ax[1].plot([s["t_ps"]] * len(s["adjoint"]), s["adjoint"], "o", alpha=0.6)
    ax[1].errorbar([s["t_ps"] for s in S], [s["mean"] for s in S], [s["std"] for s in S], fmt="k_", capsize=6,
                   label="mean ± std over starts")
    F = res["fluct"]["E"]
    ax[1].axhline(F["fluct"][0], color="C3", label=f"fluctuation formula d⟨E⟩/dε = {F['fluct'][0]:.4f}")
    ax[1].set_xscale("log")
    ax[1].set_yscale("symlog", linthresh=0.1)
    ax[1].set_xlabel("horizon t (ps)")
    ax[1].set_ylabel("dŪ/dε (kJ/mol/K)")
    ax[1].set_title("adjoint over 6 initial conditions")
    ax[1].legend(fontsize=7)
    lab = ["d⟨E⟩/dε", "d⟨E⟩/dσ", "d⟨P⟩/dε", "d⟨P⟩/dσ"]
    fl = res["fluct"]["E"]["fluct"] + res["fluct"]["P"]["fluct"]
    fle = res["fluct"]["E"]["fluct_err"] + res["fluct"]["P"]["fluct_err"]
    fd = res["fluct"]["E"]["fd"] + res["fluct"]["P"]["fd"]
    fde = res["fluct"]["E"]["fd_err"] + res["fluct"]["P"]["fd_err"]
    xs = np.arange(4)
    ax[2].errorbar(xs - 0.1, np.array(fl) / np.abs(fd), np.array(fle) / np.abs(fd), fmt="o", label="fluctuation formula")
    ax[2].errorbar(xs + 0.1, np.array(fd) / np.abs(fd), np.array(fde) / np.abs(fd), fmt="s", label="FD of NVT averages")
    ax[2].set_xticks(xs, lab)
    ax[2].set_ylabel("value / |FD|")
    ax[2].set_title("ensemble gradients (N=256, 200 ps each)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "gradients.png", dpi=110)


def main():
    torch.set_num_threads(8)
    RES.mkdir(exist_ok=True)
    sysm = build_system(4, RHO, M_AR)
    starts = [start(sysm, s) for s in range(1, 7)]
    res = {"N": sysm.n, "rho": RHO, "T": T, "rc": RC, "rs": RS, "dt": DTS}
    res["horizon"] = horizon_study(sysm, *starts[0])
    res["spread"] = spread_study(sysm, starts)
    res["lyapunov"] = lyapunov(sysm, *starts[0])
    print("lyapunov", res["lyapunov"]["lambda_per_ps"], flush=True)
    res["fluct"] = fluctuation_study(sysm, *starts[0])
    (RES / "gradient_study.json").write_text(json.dumps(res, indent=1))
    plot(res)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot(json.loads((RES / "gradient_study.json").read_text()))
    else:
        main()
