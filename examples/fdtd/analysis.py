"""Post-optimisation analysis and gradient study.

    python analysis.py results/opt_r3          # final design: metrics, robust variants, baselines,
                                               #   frequency sweep, grid refinement, electrostatic check
    python analysis.py --gradients results/opt_r3   # exact vs reciprocity adjoint vs FD on the full grid
Writes results/analysis.json, results/gradient_study.json and figures in results/."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capacitor import CapConfig, Capacitor  # noqa: E402
from fdtd import C0, DT, EPS0, ETA0, dft, network  # noqa: E402
from reference import electrostatic_C  # noqa: E402

RES = HERE / "results"


def metrics_multi(cap, run, freqs):
    """C(f), G(f) from one broadband run (DFT at several frequencies)."""
    g = cap.grid
    sp = [ETA0 / p.R for p in g.ports]
    out = []
    for f in freqs:
        w = 2 * math.pi * f * g.h / C0
        d = dft(run["V"], run["Vs"], w, g.dt, sp, cap.device)
        _, Y, wt = network(d["Vhat"], d["Ihat"], w, g.dt, sp)
        y21 = -Y[1, 0]
        C = float(y21.imag) / wt * EPS0 * g.h * 1e15
        out.append((f, C, float(y21.real) / ETA0 * 1e6))
    return out


def electrode_labels(sig, cap):
    metal = (sig > 1e3).cpu().numpy()
    lab, _ = ndimage.label(metal, structure=ndimage.generate_binary_structure(3, 2))
    l1, l2 = lab[cap.xt[0], cap.y0, cap.z0], lab[cap.xt[1], cap.y0, cap.z0]
    labels = np.zeros_like(lab)
    labels[lab == l1] = 1
    labels[lab == l2] = 2
    return metal, labels, l1 == l2


def evaluate(cap, x, freqs=None):
    with torch.no_grad():
        o, run, sig = cap.evaluate(x)
    r = {k: float(o[k]) for k in ("C_fF", "G_uS", "Q", "C11_fF", "C22_fF")}
    r["volume"] = float(cap.volume(x))
    if freqs is not None:
        r["sweep"] = metrics_multi(cap, run, freqs)
    return r, sig


def final_analysis(d: Path):
    cfgd = json.loads((d / "config.json").read_text())["cfg"]
    x = torch.as_tensor(np.load(d / "x_final.npy"), dtype=DT)
    base = dict(nsteps=6000, rmin=cfgd["rmin"], sigma_floor=cfgd["sigma_floor"], beta=32.0)
    cap = Capacitor(CapConfig(**base))
    x = x.to(cap.device)
    out = {}
    freqs = np.concatenate([np.linspace(0.25e9, 20e9, 80), [5e9]])
    r, sig = evaluate(cap, x, freqs)
    out["blueprint"] = r
    metal, labels, short = electrode_labels(sig, cap)
    out["blueprint"]["shorted"] = bool(short)
    out["blueprint"]["floating_metal_cells"] = int(((labels == 0) & metal).sum())
    Cs = electrostatic_C(metal, labels) * EPS0 * cap.cfg.h * 1e15
    out["blueprint"]["C_electrostatic_fF"] = float(-Cs[0, 1])
    for name, eta in (("eroded", 0.7), ("dilated", 0.3)):
        cap.cfg.eta = eta
        out[name] = evaluate(cap, x)[0]
    cap.cfg.eta = 0.5
    # baselines on the same grid, same minimum gap (3 cells = 150 um), binary designs
    bcap = Capacitor(CapConfig(nsteps=6000, rmin=1.0, beta=0.0))
    designs = {}
    pp = torch.ones(40, 40, 10, dtype=DT)
    pp[18:21] = 0
    designs["parallel plates, 150 um gap (92 % metal)"] = pp
    comb = torch.zeros(40, 40, 10, dtype=DT)
    for f, y0 in enumerate(range(0, 40, 6)):
        y1 = min(y0 + 3, 40)
        if f % 2 == 0:
            comb[0:37, y0:y1] = 1.0           # fingers of terminal 1, 3-cell gap at the tip
        else:
            comb[3:40, y0:y1] = 1.0           # fingers of terminal 2
    designs["interdigitated comb, 150 um fingers/gaps"] = comb
    comb35 = comb.clone()
    comb35[:, :, 7:] = 0.0                      # fingers 7 of 10 cells tall: same metal volume as the optimum
    designs["interdigitated comb, 150 um, 70 % height (35 % metal)"] = comb35
    out["baselines"] = {}
    for k, xb in designs.items():
        rb, sb = evaluate(bcap, xb.to(bcap.device))
        _, _, sh = electrode_labels(sb, bcap)
        rb["shorted"] = bool(sh)
        for name, eta in (("eroded", 0.7), ("blueprint_filtered", 0.5), ("dilated", 0.3)):
            cap.cfg.eta = eta
            with torch.no_grad():
                rb[f"C_{name}_pipeline_fF"] = float(cap.evaluate(xb.to(cap.device))[0]["C_fF"])
        cap.cfg.eta = 0.5
        out["baselines"][k] = rb
    # grid refinement: same physical design on h/2 (design upsampled with nearest neighbour after projection)
    rho = cap.physical(x).detach()
    rho_b = (rho > 0.5).to(DT)
    fine = Capacitor(CapConfig(nxd=80, nyd=80, nzd=20, mx=10, my=10, zb=8, mt=10, h=25e-6, nsteps=12000,
                               rmin=1.0, beta=0.0))
    up = rho_b.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)
    coarse_bin = Capacitor(CapConfig(nsteps=6000, rmin=1.0, beta=0.0))
    out["refinement"] = {"h50um_binary": evaluate(coarse_bin, rho_b.to(coarse_bin.device))[0],
                         "h25um_binary": evaluate(fine, up.to(fine.device))[0]}
    (d / "analysis.json").write_text(json.dumps(out, indent=1))
    # figure: C(f)
    sw = np.array(out["blueprint"]["sweep"][:-1])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(sw[:, 0] / 1e9, sw[:, 1], color="#1f77b4")
    ax[0].axvline(5, color="k", ls=":", lw=0.8)
    ax[0].axhline(out["blueprint"]["C_electrostatic_fF"], color="#d62728", ls="--", lw=1,
                  label="electrostatic (independent solver)")
    ax[0].set_xlabel("frequency [GHz]")
    ax[0].set_ylabel("C = Im(−Y21)/ω [fF]")
    ax[0].set_title("optimised capacitor: effective series capacitance")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].semilogy(sw[:, 0] / 1e9, np.abs(sw[:, 2]), color="#2ca02c")
    ax[1].set_xlabel("frequency [GHz]")
    ax[1].set_ylabel("|Re(−Y21)| [µS]")
    ax[1].set_title("series conductance (loss)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(d / "frequency_sweep.png", dpi=120)
    print(json.dumps({k: v for k, v in out.items() if k != "blueprint"}, indent=1))
    print({k: v for k, v in out["blueprint"].items() if k != "sweep"})
    return out


def gradient_study(d: Path):
    rho_hist = np.load(d / "history.npz")["rho"]
    x = torch.as_tensor(rho_hist[100].astype(np.float64), dtype=DT)
    out = {"design": f"{d.name} iterate 100 (beta = 4)", "cases": []}
    for ns in (2000, 4000, 8000):
        cap = Capacitor(CapConfig(nsteps=ns, rmin=3.0, beta=4.0, sigma_floor=1e-4))
        xd = x.to(cap.device)
        torch.cuda.synchronize()
        t = time.time()
        with torch.no_grad():
            C0_ = float(cap.evaluate(xd)[0]["C_fF"])
        torch.cuda.synchronize()
        tf = time.time() - t
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        _, ge = cap.grad_exact(xd)
        torch.cuda.synchronize()
        te, me = time.time() - t, torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        _, gr = cap.grad_reciprocity(xd)
        torch.cuda.synchronize()
        tr, mr = time.time() - t, torch.cuda.max_memory_allocated() / 1e9
        rec = {"nsteps": ns, "C_fF": C0_, "t_forward_s": tf, "t_exact_s": te, "t_recip_s": tr,
               "mem_exact_GB": me, "mem_recip_GB": mr,
               "pointwise_rel_diff": float((ge - gr).abs().max() / ge.abs().max()),
               "corr": float(torch.corrcoef(torch.stack([ge.ravel(), gr.ravel()]))[0, 1]), "directions": []}
        rng = np.random.default_rng(11)
        for _ in range(2):
            dd = torch.as_tensor(rng.normal(size=x.shape), dtype=DT, device=cap.device)
            fd = {}
            for h in (1e-4, 1e-5):
                with torch.no_grad():
                    fp = float(cap.evaluate(xd + h * dd)[0]["C_fF"])
                    fm = float(cap.evaluate(xd - h * dd)[0]["C_fF"])
                fd[h] = (fp - fm) / (2 * h)
            ae, ar = float((ge * dd).sum()), float((gr * dd).sum())
            rec["directions"].append({"exact": ae, "recip": ar, "fd_1e-4": fd[1e-4], "fd_1e-5": fd[1e-5],
                                      "err_exact": abs(ae - fd[1e-5]) / abs(fd[1e-5]),
                                      "err_recip": abs(ar - fd[1e-5]) / abs(fd[1e-5])})
        out["cases"].append(rec)
        print(json.dumps(rec, indent=1), flush=True)
        if ns == 4000:
            fig, ax = plt.subplots(figsize=(4.5, 4.2))
            a, b = ge.cpu().numpy().ravel(), gr.cpu().numpy().ravel()
            ax.plot(a, b, ".", ms=1.5, alpha=0.5)
            lim = [a.min(), a.max()]
            ax.plot(lim, lim, "k-", lw=0.6)
            ax.set_xlabel("exact discrete adjoint dC/dρ [fF]")
            ax.set_ylabel("reciprocity adjoint dC/dρ [fF]")
            ax.set_title(f"16000 cells, N = {ns} steps\nmax rel. diff {rec['pointwise_rel_diff']:.1e}", fontsize=9)
            fig.tight_layout()
            fig.savefig(RES / "gradient_exact_vs_recip.png", dpi=130)
    (RES / "gradient_study.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--gradients", action="store_true")
    a = ap.parse_args()
    if a.gradients:
        gradient_study(Path(a.dir))
    else:
        final_analysis(Path(a.dir))
