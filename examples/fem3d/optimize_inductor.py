"""Topology optimisation of a two-port inductor (both terminals on the same side): maximise the series
inductance L = Im(-1/Y21)/w at f0 subject to metal volume <= vfrac, from a random initial density field.

    python optimize_inductor.py --out results/inductor/opt --iters 260
Robust formulation (as the fdtd capacitor): objective = KS soft-min of L(eroded, eta = 0.5 + d) and
L(dilated, eta = 0.5 - d). An eroded copy that breaks a turn becomes capacitive (L << 0) and a dilated copy that
shorts turns loses inductance, so the blueprint keeps minimum widths and gaps of a few voxels.
Gradients: exact discrete adjoint (one extra solve with the forward factorisation per copy).
Writes <out>/history.npz, <out>/state.npz (x, it: resume with --resume), <out>/x_final.npy, <out>/config.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inductor import IndConfig, Inductor  # noqa: E402
from mma import MMA  # noqa: E402


def beta_at(it, schedule):
    b = schedule[0][1]
    for start, val in schedule:
        if it >= start:
            b = val
    return b


def ks_min(vals, grads, scale, k):
    v = np.asarray(vals) / scale
    w = np.exp(-k * (v - v.min()))
    s = w.sum()
    w = w / s
    return (v.min() - np.log(s) / k) * scale, sum(wi * gi for wi, gi in zip(w, grads))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/inductor/opt")
    ap.add_argument("--iters", type=int, default=260)
    ap.add_argument("--vfrac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--box", default="30,30,10", help="design voxels nx,ny,nz")
    ap.add_argument("--margin", default="6,6,3,6", help="air voxels mx,my,zp(port gap),mt")
    ap.add_argument("--h", type=float, default=100e-6)
    ap.add_argument("--sep", type=int, default=8)
    ap.add_argument("--f0", type=float, default=1e9)
    ap.add_argument("--rmin", type=float, default=2.0)
    ap.add_argument("--sigma_floor", type=float, default=1e-2, help="S/m, log-interpolation floor")
    ap.add_argument("--sf_schedule", default="", help="it:sigma_floor,... continuation of the floor (overrides "
                    "--sigma_floor): a conductive grey start lets current reach the whole box, the final floor "
                    "makes grey insulating so that the wires must become solid metal")
    ap.add_argument("--move", type=float, default=0.1)
    ap.add_argument("--beta", default="0:1,40:2,80:4,120:8,160:16,200:32")
    ap.add_argument("--robust", type=float, default=0.15, help="eta offset d of the eroded/dilated copies (0 = off)")
    ap.add_argument("--ks", type=float, default=20.0)
    ap.add_argument("--scale", type=float, default=1.0, help="objective scale [nH]")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nxd, nyd, nzd = (int(v) for v in a.box.split(","))
    mx, my, zp, mt = (int(v) for v in a.margin.split(","))
    cfg = IndConfig(nxd=nxd, nyd=nyd, nzd=nzd, mx=mx, my=my, zp=zp, mt=mt, h=a.h, sep=a.sep, f0=a.f0, rmin=a.rmin,
                    sigma_floor=a.sigma_floor)
    ind = Inductor(cfg)
    shape = ind.shape
    n = int(np.prod(shape))
    x = np.random.default_rng(a.seed).uniform(0.0, 1.0, size=n)           # random initial density field
    start = 0
    hist = {k: [] for k in ("L", "L_copies", "L_blue", "L_bin", "Q_blue", "vol", "beta", "sigma_floor", "time")}
    rhos = []
    if a.resume and (out / "state.npz").exists():
        st = np.load(out / "state.npz")
        x, start = st["x"], int(st["it"]) + 1
        h0 = np.load(out / "history.npz")
        hist = {k: list(h0[k]) if k in h0.files else [a.sigma_floor] * len(h0["L"]) for k in hist}
        rhos = list(h0["rho"].astype(np.float32))
    np.save(out / "x_init.npy", np.random.default_rng(a.seed).uniform(0.0, 1.0, size=shape))
    (out / "config.json").write_text(json.dumps({"args": vars(a), "cfg": asdict(cfg),
                                                 "dofs": ind.problem.n}, indent=1))
    print(f"design {shape} = {n} voxels, {len(ind.mesh.tets)} tets, {ind.problem.n} unknowns", flush=True)
    schedule = [tuple(float(v) for v in s.split(":")) for s in a.beta.split(",")]
    sf_schedule = [tuple(float(v) for v in s.split(":")) for s in a.sf_schedule.split(",")] if a.sf_schedule else None
    etas = [0.5 + a.robust, 0.5 - a.robust] if a.robust > 0 else [None]
    opt = MMA(n, move=a.move)
    for it in range(start, a.iters):
        t0 = time.time()
        ind.cfg.beta = beta_at(it, schedule)
        if sf_schedule:
            ind.cfg.sigma_floor = beta_at(it, sf_schedule)
        vals, grads = [], []
        for e in etas:
            L, g, _ = ind.grad_L(x, eta=e)
            vals.append(L)
            grads.append(g.ravel())
        Lr, gL = ks_min(vals, grads, a.scale, a.ks)
        xt = torch.tensor(x.reshape(shape), dtype=torch.float64, requires_grad=True)
        vol = ind.volume(xt)
        (gv,) = torch.autograd.grad(vol, xt)
        f, df = -Lr / a.scale, -gL / a.scale
        g, dg = float(vol) / a.vfrac - 1.0, gv.numpy().ravel() / a.vfrac
        blue = ind.evaluate(x) if (it % 10 == 0 or it == a.iters - 1) else None
        binL = np.nan
        if blue is not None:                               # the design as built: physical density > 0.5 -> copper
            with torch.no_grad():
                rb = (ind.physical(torch.as_tensor(x.reshape(shape))) > 0.5).to(torch.float64)
                binL = float(ind.network(rb, ind.cfg.f0)["L_nH"])
        with torch.no_grad():
            rhos.append(ind.physical(torch.as_tensor(x.reshape(shape))).numpy().astype(np.float32))
        x, lam = opt.step(x, f, df, g, dg)
        dt = time.time() - t0
        hist["L"].append(Lr)
        hist["L_copies"].append(vals if len(vals) == 2 else [vals[0], vals[0]])   # blueprint-only phase: same twice
        hist["L_blue"].append(float(blue["L_nH"]) if blue else np.nan)
        hist["L_bin"].append(binL)
        hist["Q_blue"].append(float(blue["Q"]) if blue else np.nan)
        hist["vol"].append(float(vol))
        hist["beta"].append(ind.cfg.beta)
        hist["sigma_floor"].append(ind.cfg.sigma_floor)
        hist["time"].append(dt)
        print(f"it {it:4d} beta {ind.cfg.beta:5.1f} sf {ind.cfg.sigma_floor:.0e} L {Lr:9.4f} nH copies {np.round(vals, 4)} "
              f"blue {hist['L_blue'][-1]:8.4f} bin {binL:8.3f} Q {hist['Q_blue'][-1]:8.1f} vol {float(vol):.4f} lam {lam:.3g} "
              f"{dt:.1f}s", flush=True)
        if True:                                         # every iteration: the live GIF follows each step
            np.savez_compressed(out / "history.npz", rho=np.array(rhos, dtype=np.float16),
                                **{k: np.array(v) for k, v in hist.items()})
            np.savez(out / "state.npz", x=x, it=it)
    np.save(out / "x_final.npy", x.reshape(shape))
    return hist


if __name__ == "__main__":
    main()
