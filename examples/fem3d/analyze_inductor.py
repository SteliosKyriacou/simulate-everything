"""Analyse an optimised inductor: binary design, convergence (order 2, half voxel), frequency sweep and
self-resonance, robust copies, connectivity, reference designs.

    python analyze_inductor.py results/inductor/opt [--skip-fine]
Writes <run>/analysis.json and <run>/rho_binary.npy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inductor import IndConfig, Inductor  # noqa: E402

FACE = ndimage.generate_binary_structure(3, 1)          # FEM conducts through shared faces only


def net(ind, rho, f):
    t = time.time()
    with torch.no_grad():
        o = ind.network(torch.as_tensor(rho, dtype=torch.float64), f)
    return dict(f=f, L_nH=float(o["L_nH"]), R_ohm=float(o["R_ohm"]), Q=float(o["Q"]), Lpi_nH=float(o["Lpi_nH"]),
                unknowns=ind.problem.n, seconds=time.time() - t)


def connectivity(ind, rho):
    """Label face-connected metal including the terminal columns; returns (n floating voxels, one face-connected piece joins both terminals?)."""
    c = ind.cfg
    nx, ny, nz = ind.shape_all
    m = ind.fixed.numpy().reshape(nx, ny, nz) > 0.5
    m[ind.x0:ind.x0 + c.nxd, ind.y0:ind.y0 + c.nyd, ind.z0:ind.z0 + c.nzd] |= rho > 0.5
    lab, _ = ndimage.label(m, structure=FACE)
    l1 = lab[ind.x_t, ind.yt[0], c.zp]
    l2 = lab[ind.x_t, ind.yt[1], c.zp]
    floating = int(((lab != l1) & (lab != l2) & m).sum())
    return floating, bool(l1 == l2)


def prune(ind, rho):
    c = ind.cfg
    nx, ny, nz = ind.shape_all
    m = ind.fixed.numpy().reshape(nx, ny, nz) > 0.5
    m[ind.x0:ind.x0 + c.nxd, ind.y0:ind.y0 + c.nyd, ind.z0:ind.z0 + c.nzd] |= rho > 0.5
    lab, _ = ndimage.label(m, structure=FACE)
    keep = np.isin(lab, [lab[ind.x_t, ind.yt[0], c.zp], lab[ind.x_t, ind.yt[1], c.zp]])
    return rho * keep[ind.x0:ind.x0 + c.nxd, ind.y0:ind.y0 + c.nyd, ind.z0:ind.z0 + c.nzd]


def bridge_corner_contacts(ind, rho, max_pass=20):
    """Make every metal contact a face contact. In an edge-element FEM, metal pieces that touch only along a
    voxel edge or at a corner share edges with zero tangential field, so they are at one potential, i.e.
    connected; a part built that way would have a zero-area joint. For each pair of metal voxels that touch along
    an edge or corner but lie in different face-connected pieces, the design voxels between them are filled
    (the FEM result barely changes, the part becomes buildable). Returns new rho, number of voxels added."""
    c = ind.cfg
    nx, ny, nz = ind.shape_all
    sl = (slice(ind.x0, ind.x0 + c.nxd), slice(ind.y0, ind.y0 + c.nyd), slice(ind.z0, ind.z0 + c.nzd))
    dmask = np.zeros((nx, ny, nz), bool)
    dmask[sl] = True
    m = ind.fixed.numpy().reshape(nx, ny, nz) > 0.5
    m[sl] |= rho > 0.5
    added = 0
    offs = [(a, b, d) for a in (-1, 0, 1) for b in (-1, 0, 1) for d in (-1, 0, 1) if abs(a) + abs(b) + abs(d) >= 2]
    for _ in range(max_pass):
        lab, _ = ndimage.label(m, structure=FACE)
        changed = False
        for i, j, k in zip(*np.nonzero(m)):
            for a, b, d in offs:
                p, q, r = i + a, j + b, k + d
                if not (0 <= p < nx and 0 <= q < ny and 0 <= r < nz) or not m[p, q, r]:
                    continue
                if lab[p, q, r] == lab[i, j, k]:
                    continue
                # fill the design voxels on a face path from (i,j,k) to (p,q,r), stepping one axis at a time in
                # the first axis order whose intermediate voxels are all metal or design voxels
                for order in itertools.permutations(range(3)):
                    cur, path = [i, j, k], []
                    for ax in order:
                        dd = (a, b, d)[ax]
                        if dd:
                            cur[ax] += dd
                            path.append(tuple(cur))
                    path = path[:-1]
                    if all(m[t] or dmask[t] for t in path):
                        for t in path:
                            if not m[t]:
                                m[t] = True
                                added += 1
                        break
                changed = True
                lab, _ = ndimage.label(m, structure=FACE)
        if not changed:
            break
    return m[sl].astype(float), added


def reference_loop(ind, width=2, height=2, inset=1):
    """Conventional single-turn rectangular loop: from each terminal along x at the top of the design box, around
    the perimeter (inset voxels from the box edge), width x height voxels of copper, face-connected."""
    c = ind.cfg
    r = np.zeros(ind.shape)
    z = slice(c.nzd - height, c.nzd)
    y1, y2 = ind.yt[0] - ind.y0, ind.yt[1] - ind.y0
    lo, hi = inset, c.nyd - inset - width                 # outer y rails
    xe = c.nxd - inset - width                            # far x rail
    r[0:width, lo:y1 + c.wt, z] = 1                       # from terminal 1 out to the y = lo rail
    r[0:width, y2:hi + width, z] = 1                      # from terminal 2 out to the y = hi rail
    r[0:xe + width, lo:lo + width, z] = 1
    r[0:xe + width, hi:hi + width, z] = 1
    r[xe:xe + width, lo:hi + width, z] = 1
    return r


def srf(ind, rho, f_lo, f_hi, iters=12):
    """Self-resonance: Im(Zd) changes sign (parallel resonance: + to -) between f_lo and f_hi; bisection."""
    lo, hi = f_lo, f_hi
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        if net(ind, rho, mid)["L_nH"] > 0:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def refine(cfg: IndConfig, rho, k=2):
    c2 = replace(cfg, nxd=cfg.nxd * k, nyd=cfg.nyd * k, nzd=cfg.nzd * k, mx=cfg.mx * k, my=cfg.my * k,
                 zp=cfg.zp * k, mt=cfg.mt * k, h=cfg.h / k, wt=cfg.wt * k, sep=cfg.sep * k,
                 port_h=cfg.port_h * k, port_w=cfg.port_w * k)
    return c2, rho.repeat(k, 0).repeat(k, 1).repeat(k, 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--beta", type=float, default=32.0)
    ap.add_argument("--skip-fine", action="store_true")
    a = ap.parse_args(argv)
    run = Path(a.run)
    cj = json.loads((run / "config.json").read_text())
    cfg = IndConfig(**cj["cfg"])
    cfg.beta = a.beta
    ind = Inductor(cfg)
    f0 = cfg.f0
    x = np.load(run / "x_final.npy")
    res = {"config": asdict(cfg)}
    xt = torch.as_tensor(x, dtype=torch.float64)
    with torch.no_grad():
        rho_c = ind.physical(xt).numpy()
        rho_e = ind.physical(xt, 0.5 + cj["args"]["robust"]).numpy()
        rho_d = ind.physical(xt, 0.5 - cj["args"]["robust"]).numpy()
    res["grey_fraction"] = float(((rho_c > 0.05) & (rho_c < 0.95)).mean())
    res["continuous"] = net(ind, rho_c, f0)
    res["eroded"] = net(ind, rho_e, f0)
    res["dilated"] = net(ind, rho_d, f0)
    rho_b = (rho_c > 0.5).astype(float)
    res["floating_voxels"], res["path_between_terminals"] = connectivity(ind, rho_b)
    res["binary_before_bridging"] = net(ind, rho_b, f0)
    rho_b, res["bridged_voxels"] = bridge_corner_contacts(ind, rho_b)
    res["floating_after_bridging"], res["path_after_bridging"] = connectivity(ind, rho_b)
    rho_b = prune(ind, rho_b)
    np.save(run / "rho_binary.npy", rho_b)
    res["metal_fraction"] = float(rho_b.mean())
    res["binary"] = net(ind, rho_b, f0)
    print("binary", res["binary"], "floating", res["floating_voxels"], flush=True)
    ref = reference_loop(ind)
    res["reference_loop"] = dict(net(ind, ref, f0), metal_fraction=float(ref.mean()), path=connectivity(ind, ref)[1])
    np.save(run / "rho_reference.npy", ref)
    print("reference", res["reference_loop"], flush=True)
    freqs = [0.1e9, 0.25e9, 0.5e9, 1e9, 2e9, 3e9, 5e9, 7.5e9, 10e9, 12.5e9, 15e9, 20e9, 25e9, 30e9]
    res["sweep"] = [net(ind, rho_b, f) for f in freqs]
    Ls = [s["L_nH"] for s in res["sweep"]]
    cross = [i for i in range(len(Ls) - 1) if Ls[i] > 0 and Ls[i + 1] < 0]
    res["srf_GHz"] = srf(ind, rho_b, freqs[cross[0]], freqs[cross[0] + 1]) / 1e9 if cross else None
    print("srf", res["srf_GHz"], flush=True)
    res["reference_sweep"] = [net(ind, ref, f) for f in freqs]
    Lr = [s["L_nH"] for s in res["reference_sweep"]]
    cr = [i for i in range(len(Lr) - 1) if Lr[i] > 0 and Lr[i + 1] < 0]
    res["reference_srf_GHz"] = srf(ind, ref, freqs[cr[0]], freqs[cr[0] + 1]) / 1e9 if cr else None
    res["reference_order2"] = net(Inductor(replace(cfg, order=2)), ref, f0)
    # convergence: second-order elements on the same mesh, first-order elements on half-size voxels
    res["order2"] = net(Inductor(replace(cfg, order=2)), rho_b, f0)
    print("order2", res["order2"], flush=True)
    if not a.skip_fine:
        c2, r2 = refine(cfg, rho_b)
        res["half_voxel"] = net(Inductor(c2), r2, f0)
        c2r, r2r = refine(cfg, ref)
        res["reference_half_voxel"] = net(Inductor(c2r), r2r, f0)
        print("half", res["half_voxel"], flush=True)
    (run / "analysis.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
