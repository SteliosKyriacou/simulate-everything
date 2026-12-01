"""Render the optimisation history as a GIF (one frame per iteration) and the final-design figures.

    python render.py results/opt_r3 [--every 1] [--gif results/opt_r3/optimisation.gif]
3-D view: metal cells (rho > 0.5) coloured by the electrode they connect to (18-connectivity, i.e. cells
sharing a face or an edge are in electrical contact, as in the solver's edge-averaged conductivity):
terminal 1 blue, terminal 2 orange, floating metal grey. Terminal plates are drawn translucent."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

C1, C2, CF, CT = "#2a6fdb", "#e8833a", "#9a9a9a", "#555555"
STRUCT = ndimage.generate_binary_structure(3, 2)


def electrodes(rho, thr=0.5):
    """Label metal: 1 = connected to terminal 1 (x = -1 plate), 2 = terminal 2, 3 = floating, 0 = air.
    If both terminals share a component the design is shorted (label 4)."""
    m = rho > thr
    nx, ny, nz = m.shape
    full = np.zeros((nx + 2, ny, nz), bool)
    full[1:-1] = m
    full[0] = full[-1] = True
    lab, _ = ndimage.label(full, structure=STRUCT)
    l1, l2 = lab[0, 0, 0], lab[-1, 0, 0]
    out = np.zeros(m.shape, int)
    L = lab[1:-1]
    out[m] = 3
    if l1 == l2:
        out[L == l1] = 4
    else:
        out[L == l1] = 1
        out[L == l2] = 2
    return out


def draw_3d(ax, rho, elev=28, azim=-58):
    lab = electrodes(rho)
    nx, ny, nz = rho.shape
    filled = np.zeros((nx + 2, ny, nz), bool)
    colors = np.empty(filled.shape, dtype=object)
    filled[0] = filled[-1] = True
    colors[0] = C1 + "80"
    colors[-1] = C2 + "80"
    inner = lab > 0
    filled[1:-1] = inner
    cmap = {1: C1, 2: C2, 3: CF, 4: "#d62728"}
    for k, c in cmap.items():
        colors[1:-1][lab == k] = c
    ax.voxels(filled, facecolors=colors, edgecolor=(0, 0, 0, 0.08), linewidth=0.2)
    ax.set_box_aspect((nx + 2, ny, nz * 1.0))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def frame(args):
    it, rho, hist, meta = args
    fig = plt.figure(figsize=(12, 5.6), dpi=80)
    ax = fig.add_axes([-0.04, -0.06, 0.62, 1.08], projection="3d")
    draw_3d(ax, rho)
    fig.text(0.27, 0.95, f"iteration {it}   β = {hist['beta'][it]:g}", fontsize=12, ha="center")
    lab = electrodes(rho)
    status = "SHORT" if (lab == 4).any() else f"floating cells: {(lab == 3).sum()}"
    ax.text2D(0.02, 0.02, f"blue: terminal 1   orange: terminal 2   {status}", transform=ax.transAxes, fontsize=8)
    # history
    axh = fig.add_axes([0.56, 0.42, 0.41, 0.48])
    Cr = np.array(hist["C_robust"])
    its = np.arange(len(Cr))
    lab0 = "design (optimised)" if Cr.shape[1] == 1 else "over-etched copy (optimised)"
    axh.plot(its[: it + 1], Cr[: it + 1, 0], color="#1f77b4", lw=1.6, label=lab0)
    if Cr.shape[1] > 1:
        axh.plot(its[: it + 1], np.clip(Cr[: it + 1, 1], -50, None), color="#aec7e8", lw=0.5, alpha=0.6,
                 label="under-etched copy (−50 = shorted)")
    cb = np.array(hist["C_blue"])
    ok = ~np.isnan(cb[: it + 1])
    axh.plot(its[: it + 1][ok], cb[: it + 1][ok], "o", ms=3, color="#d62728", label="design (what gets built)")
    axh.set_xlim(0, meta.get("iters", len(Cr)))
    # limits from data up to this iteration only, so a frame never changes once rendered (live mode caches)
    top = max(50.0, float(np.nanmax(np.clip(Cr[: it + 1, 0], 0, None))) * 1.25)
    if Cr.shape[1] > 1:
        top = max(top, float(np.nanmax(np.clip(Cr[: it + 1, 1], 0, None))) * 1.05)
    axh.set_ylim(-55, top)
    axh.axhline(0, color="k", lw=0.5)
    axh.set_ylabel("C = Im(−Y21)/ω  [fF]")
    axh.set_title(f"two-port capacitance at {meta['f0'] / 1e9:g} GHz", fontsize=10)
    axh.legend(fontsize=7, loc="lower right")
    axh.grid(alpha=0.3)
    # mid-height slice
    axs = fig.add_axes([0.56, 0.05, 0.41, 0.27])
    k = rho.shape[2] // 2
    sl = np.concatenate([np.ones((1, rho.shape[1])), rho[:, :, k], np.ones((1, rho.shape[1]))], 0)
    axs.imshow(sl.T, origin="lower", cmap="Greys", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    axs.set_xticks([])
    axs.set_yticks([])
    axs.set_title(f"density, mid-height slice (z = {k})   metal volume {hist['vol'][it]:.3f}   grey cells {((rho > 0.1) & (rho < 0.9)).mean():.0%}", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def load(d):
    h = np.load(Path(d) / "history.npz", allow_pickle=True)
    hist = {k: h[k] for k in h.files if k != "rho"}
    conf = json.loads((Path(d) / "config.json").read_text())
    meta = dict(conf["cfg"], iters=conf["args"]["iters"])
    return h["rho"].astype(np.float32), hist, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--gif", default=None)
    ap.add_argument("--ms", type=int, default=90)
    a = ap.parse_args(argv)
    rho, hist, meta = load(a.dir)
    n = len(rho)
    idx = list(range(0, n, a.every))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    hist = {k: np.asarray(v) for k, v in hist.items()}
    with ProcessPoolExecutor(max_workers=min(24, os.cpu_count() or 4)) as ex:
        pngs = list(ex.map(frame, [(i, rho[i], hist, meta) for i in idx], chunksize=2))
    frames = [Image.open(io.BytesIO(p)).convert("RGB") for p in pngs]
    pal = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durs = [a.ms] * (len(q) - 1) + [3000]
    gif = Path(a.gif or Path(a.dir) / "optimisation.gif")
    q[0].save(gif, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    frames[-1].save(gif.with_name("final_frame.png"))
    print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB, {len(q)} frames)")


def write_gif(frames, gif, ms):
    pal = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durs = [ms] * (len(q) - 1) + [3000]
    tmp = gif.with_suffix(".tmp.gif")
    q[0].save(tmp, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    os.replace(tmp, gif)                                    # atomic: a viewer never sees a half-written file
    frames[-1].save(gif.with_name("final_frame.png"))


def live(d, every=1, ms=90, poll=20.0):
    """Re-render <d>/optimisation.gif whenever the optimiser saves history.npz; new frames only (cached).
    Exits after the final render once <d>/x_final.npy exists."""
    import time
    d = Path(d)
    cache, last = {}, None
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        while True:
            done = (d / "x_final.npy").exists()
            hf = d / "history.npz"
            m = hf.stat().st_mtime if hf.exists() else None
            if m is not None and m != last:
                time.sleep(2.0)                             # let the writer finish
                try:
                    rho, hist, meta = load(d)
                except Exception:
                    time.sleep(poll)
                    continue
                last = m
                hist = {k: np.asarray(v) for k, v in hist.items()}
                n = len(rho)
                idx = list(range(0, n, every)) + ([n - 1] if (n - 1) % every else [])
                new = [i for i in idx if i not in cache]
                for i, p in zip(new, ex.map(frame, [(i, rho[i], hist, meta) for i in new], chunksize=1)):
                    cache[i] = Image.open(io.BytesIO(p)).convert("RGB")
                write_gif([cache[i] for i in idx], d / "optimisation.gif", ms)
                print(f"live: {n} iterations, {len(idx)} frames", flush=True)
            elif done:
                return
            time.sleep(poll)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        ap = argparse.ArgumentParser()
        ap.add_argument("--live", dest="dir")
        ap.add_argument("--every", type=int, default=1)
        a = ap.parse_args()
        live(a.dir, every=a.every)
    else:
        main()
