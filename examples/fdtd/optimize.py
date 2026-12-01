"""Topology optimisation of a two-port capacitor: maximise C = Im(-Y21)/w at f0 s.t. metal volume <= vfrac.

    python optimize.py --iters 300 --vfrac 0.35 --grad recip --out results/opt
Writes <out>/history.npz (every iterate's physical density + metrics) and <out>/state.npz (resume)."""
from __future__ import annotations

import argparse
import math
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capacitor import CapConfig, Capacitor  # noqa: E402
from mma import MMA, MMAm  # noqa: E402


def beta_at(it, schedule):
    b = schedule[0][1]
    for start, val in schedule:
        if it >= start:
            b = val
    return b


def comb_design(nxd, nyd, nzd, finger=3, gap=3, tip=3, height=0.7):
    """Standard interdigitated comb: fingers along x alternate between terminal 1 (x = 0 face) and terminal 2
    (x = nxd face); `finger`/`gap` cells wide in y, `tip` cells from the opposite plate, `height` of the box."""
    x = np.zeros((nxd, nyd, nzd))
    hz = max(1, round(height * nzd))
    for f, y0 in enumerate(range(0, nyd, finger + gap)):
        if f % 2 == 0:
            x[0:nxd - tip, y0:y0 + finger, :hz] = 1.0
        else:
            x[tip:nxd, y0:y0 + finger, :hz] = 1.0
    return x


def stack_design(nxd, nyd, nzd, plate=3, gap=3, tip=3, yfrac=0.75):
    """Standard stacked-plate (multilayer) capacitor: horizontal plates `plate` cells thick, `gap` apart,
    alternately attached to terminal 1 (x = 0) and terminal 2 (x = nxd); plates span `yfrac` of the width."""
    x = np.zeros((nxd, nyd, nzd))
    wy = round(yfrac * nyd)
    y0 = (nyd - wy) // 2
    for k, z0 in enumerate(range(0, nzd, plate + gap)):
        xs = slice(0, nxd - tip) if k % 2 == 0 else slice(tip, nxd)
        x[xs, y0:y0 + wy, z0:z0 + plate] = 1.0
    return x


def prune_floating(cap, x, shape, passes=3):
    """Remove metal not connected to either terminal plate: threshold the physical design at 0.5, label the
    connected metal (18-connectivity, terminal plates included as the x = -1 / x = nx faces) and set the design
    variable of every floating piece to 0; repeat (the filter can leave a remnant). Returns new x, #cells."""
    from scipy import ndimage
    st = ndimage.generate_binary_structure(3, 2)
    x = x.reshape(shape).copy()
    removed = 0
    for _ in range(passes):
        with torch.no_grad():
            rho = cap.physical(torch.as_tensor(x, device=cap.device)).cpu().numpy()
        m = rho > 0.5
        full = np.zeros((shape[0] + 2,) + shape[1:], bool)
        full[1:-1] = m
        full[0] = full[-1] = True
        lab, _ = ndimage.label(full, structure=st)
        keep = (lab == lab[0, 0, 0]) | (lab == lab[-1, 0, 0])
        floating = (full & ~keep)[1:-1]
        if not floating.any():
            break
        removed += int(floating.sum())
        x[floating] = 0.0
    return x.ravel(), removed


def initial_design(kind, shape, seed):
    if kind == "stack":
        return stack_design(*shape)
    if kind == "noise":
        return np.random.default_rng(seed).uniform(0.0, 1.0, size=shape)
    if kind == "comb":
        return comb_design(*shape)
    if kind == "empty":
        return np.zeros(shape)
    if kind == "air":                                          # air everywhere + tiny noise (symmetry breaking)
        return np.random.default_rng(seed).uniform(0.0, 0.01, size=shape)
    return np.load(kind).reshape(shape)                       # path to a saved design (.npy)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--vfrac", type=float, default=0.35)
    ap.add_argument("--grad", choices=["recip", "exact"], default="recip")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/opt")
    ap.add_argument("--nsteps", type=int, default=4000)
    ap.add_argument("--rmin", type=float, default=2.0)
    ap.add_argument("--sigma_floor", type=float, default=1e-4)
    ap.add_argument("--move", type=float, default=0.1)
    ap.add_argument("--beta", default="0:1,60:2,100:4,140:8,180:16,220:32")
    ap.add_argument("--scale", type=float, default=100.0, help="objective scale [fF]")
    ap.add_argument("--small", action="store_true", help="tiny grid for smoke tests")
    ap.add_argument("--robust", default="0.7,0.3", help="eroded,dilated thresholds ('' = blueprint only)")
    ap.add_argument("--guard", action="store_true",
                    help="once no robust copy is shorted, reject (halve) steps that would short the dilated copy")
    ap.add_argument("--f0", type=float, default=5e9)
    ap.add_argument("--box", default="40,40,10", help="design cells nx,ny,nz")
    ap.add_argument("--init", default="noise", help="noise | comb | empty | path.npy")
    ap.add_argument("--formulation", choices=["robust", "ls"], default="robust",
                    help="robust: KS-min of eroded/dilated copies; ls: blueprint C with geometric min-width/gap constraints")
    ap.add_argument("--eps_ls", type=float, default=1e-4)
    ap.add_argument("--ls_beta", type=float, default=0.0, help="ls formulation: length-scale constraints active for beta >= ls_beta")
    ap.add_argument("--prune", action="store_true", help="after every step remove metal not connected to a terminal")
    ap.add_argument("--eps_max", type=float, default=1.0, help="grey-cell dielectric bump (1 = off); needed for an air start")
    ap.add_argument("--qmin", type=float, default=0.0, help="ls formulation: require Q = wC/G >= qmin (0 = off)")
    ap.add_argument("--gdc", type=float, default=0.0, help="ls formulation: require DC conductance between the "
                    "terminals <= gdc [S] (insulation: no bridge; 0 = off)")
    ap.add_argument("--ks", type=float, default=30.0, help="KS soft-min parameter (on C/scale)")
    a = ap.parse_args(argv)
    schedule = [tuple(float(v) for v in s.split(":")) for s in a.beta.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nxd, nyd, nzd = (int(v) for v in a.box.split(","))
    kw = dict(nsteps=a.nsteps, rmin=a.rmin, sigma_floor=a.sigma_floor, f0=a.f0, nxd=nxd, nyd=nyd, nzd=nzd,
              eps_max=a.eps_max)
    if a.small:
        kw.update(nxd=12, nyd=12, nzd=4, mx=3, my=3, zb=3, mt=3)
    cfg = CapConfig(**kw)
    cap = Capacitor(cfg)
    n = cfg.nxd * cfg.nyd * cfg.nzd
    shape = (cfg.nxd, cfg.nyd, cfg.nzd)
    x = initial_design(a.init, shape, a.seed).ravel()
    if a.formulation == "ls":
        a.robust = ""                                          # optimise the design itself
    opt = MMAm(n, 5, move=a.move) if a.formulation == "ls" else MMA(n, move=a.move)
    hist = {k: [] for k in ("C_fF", "G_uS", "Q", "vol", "beta", "f", "time", "C11_fF", "C22_fF", "C_robust",
                            "C_blue")}
    rhos = []
    (out / "config.json").write_text(json.dumps({"args": vars(a), "cfg": asdict(cfg)}, indent=1))
    for it in range(a.iters):
        t0 = time.time()
        cap.cfg.beta = beta_at(it, schedule)
        xt = torch.tensor(x.reshape(shape), dtype=torch.float64, device=cap.device)
        gradf = cap.grad_exact if a.grad == "exact" else cap.grad_reciprocity
        etas = [float(v) for v in a.robust.split(",")] if a.robust else [None]
        if a.formulation == "ls" and a.grad == "recip":
            rq = cap.grad_reciprocity(xt, out_key=("C_fF", "G_uS"))
            vals, grads = (rq["C_fF"][0],), (rq["C_fF"][1],)
            Gv, gG = rq["G_uS"]
        else:
            vals, grads = zip(*[gradf(xt, eta=e) for e in etas])
        # KS soft-min of the robust capacitances (exact min for one design)
        cs = np.array(vals) / a.scale
        w = np.exp(-a.ks * (cs - cs.min()))
        w /= w.sum()
        Cmin = (cs.min() - np.log(np.exp(-a.ks * (cs - cs.min())).sum()) / a.ks) * a.scale
        C = Cmin
        gC = sum(float(wi) * gi for wi, gi in zip(w, grads))
        with torch.no_grad():
            o, _, _ = cap.evaluate(xt) if it % 10 == 0 or it == a.iters - 1 else (None, None, None)
        hist["C_robust"].append(list(vals))
        xg = xt.clone().requires_grad_(True)
        vol = cap.volume(xg)
        (gv,) = torch.autograd.grad(vol, xg)
        rho = cap.physical(xt).detach().cpu().numpy().astype(np.float32)
        f = -C / a.scale
        df = -gC.detach().cpu().numpy().ravel() / a.scale
        g = float(vol.detach()) / a.vfrac - 1.0
        dg = gv.cpu().numpy().ravel() / a.vfrac
        if a.formulation == "ls":
            xg2 = xt.clone().requires_grad_(True)
            gs, gvd = cap.length_scale(xg2)
            (dgs,) = torch.autograd.grad(gs, xg2, retain_graph=True)
            (dgv,) = torch.autograd.grad(gvd, xg2)
            # quality: Qmin G - w C <= 0 (linear in Y21: a leaking grey bridge raises G before any hard short)
            wC = 2 * math.pi * cap.cfg.f0 * 1e-15 / 1e-6                  # C [fF] -> w C [uS]
            if it == 0:
                qref = max(abs(wC * vals[0]), 1e-6)
            if a.qmin > 0:
                gq = (a.qmin * Gv - wC * vals[0]) / qref
                dgq = (a.qmin * gG - wC * grads[0]).cpu().numpy().ravel() / qref
            else:
                gq, dgq = -1.0, np.zeros(n)
            if a.gdc > 0:                                              # insulation: log(G_DC/G_max) <= 0
                xd = xt.clone().requires_grad_(True)
                Gdc = cap.dc_conductance(xd)
                (gGd,) = torch.autograd.grad(Gdc, xd)
                Gd = float(Gdc.detach())
                gins, dgins = math.log(Gd / a.gdc), gGd.cpu().numpy().ravel() / Gd
                hist.setdefault("G_dc", []).append(Gd)
            else:
                gins, dgins = -1.0, np.zeros(n)
            ls_on = cap.cfg.beta >= a.ls_beta
            gw, dgw = (float(gs) / a.eps_ls - 1.0, dgs.cpu().numpy().ravel() / a.eps_ls) if ls_on else (-1.0, np.zeros(n))
            gg, dgg = (float(gvd) / a.eps_ls - 1.0, dgv.cpu().numpy().ravel() / a.eps_ls) if ls_on else (-1.0, np.zeros(n))
            g = np.array([g, gw, gg, gq, gins])
            dg = np.vstack([dg, dgw, dgg, dgq, dgins])
            hist.setdefault("g_ls", []).append(g.tolist())
        xn, lam = opt.step(x, f, df, g, dg)
        lam = float(np.max(lam))
        nhalf = 0
        if a.guard and a.robust and min(vals) > 0:
            eta_d = min(etas)
            while nhalf < 6:
                xd = torch.tensor(xn.reshape(shape), dtype=torch.float64, device=cap.device)
                with torch.no_grad():
                    cd = float(cap.evaluate(xd, eta=eta_d)[0]["C_fF"])
                if cd > 0:
                    break
                xn = x + 0.5 * (xn - x)
                nhalf += 1
            if nhalf == 6:
                xn = x.copy()
        x = xn
        if a.prune:
            x, npr = prune_floating(cap, x, shape)
            hist.setdefault("pruned", []).append(npr)
        hist.setdefault("halvings", []).append(nhalf)
        dt = time.time() - t0
        hist["C_fF"].append(C)
        hist["vol"].append(float(vol.detach()))
        hist["beta"].append(cap.cfg.beta)
        hist["f"].append(f)
        hist["time"].append(dt)
        hist["C_blue"].append(float(o["C_fF"]) if o is not None else np.nan)
        for k in ("G_uS", "Q", "C11_fF", "C22_fF"):
            hist[k].append(float(o[k]) if o is not None else np.nan)
        rhos.append(rho)
        print(f"it {it:4d} beta {cap.cfg.beta:5.1f} C {C:10.4f} fF {np.round(vals, 2)} Cblue {hist['C_blue'][-1]:.2f} vol {float(vol):.4f} "
              f"Q {hist['Q'][-1]:10.4g} lam {lam:.3g} half {nhalf} pruned {hist.get('pruned', [0])[-1] if a.prune else 0} |dC| {float(gC.abs().max()):.3g} {dt:.1f}s", flush=True)
        if it % 10 == 0 or it == a.iters - 1:
            np.savez_compressed(out / "history.npz", rho=np.array(rhos, dtype=np.float16),
                                **{k: np.array(v) for k, v in hist.items()})
            np.savez(out / "state.npz", x=x, it=it)
    np.save(out / "x_final.npy", x.reshape(shape))
    return hist


if __name__ == "__main__":
    main()
