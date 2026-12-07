"""GIF of the inductor optimisation: one frame per iteration (every step).

    python render_inductor.py results/inductor/opt [--every 1] [--ms 80] [--live]
Writes <run>/optimisation.gif and <run>/final_frame.png. 3-D view: metal voxels (physical density > 0.5)
coloured by connectivity through shared faces (the FEM's conduction path): green = part of a path joining the two
terminals, blue / orange = attached to terminal 1 / 2 only, grey = floating. Terminal columns drawn translucent.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

C1, C2, CP, CF = "#2a6fdb", "#e8833a", "#2ca02c", "#9a9a9a"
FACE = ndimage.generate_binary_structure(3, 1)


def label(rho, meta):
    """0 air, 1 terminal-1 only, 2 terminal-2 only, 3 floating, 5 joins both terminals; plus the terminal layer."""
    m = rho > 0.5
    nx, ny, nz = m.shape
    full = np.zeros((nx + 1, ny, nz), bool)
    full[1:] = m
    for y in meta["yt"]:
        full[0, y:y + meta["wt"], :] = True
    lab, _ = ndimage.label(full, structure=FACE)
    l1, l2 = lab[0, meta["yt"][0], 0], lab[0, meta["yt"][1], 0]
    out = np.where(full, 3, 0)
    if l1 == l2:
        out[lab == l1] = 5
    else:
        out[lab == l1] = 1
        out[lab == l2] = 2
    return out


def frame(args):
    it, rho, hist, meta = args
    lab = label(rho, meta)
    fig = plt.figure(figsize=(12, 5.6), dpi=80)
    ax = fig.add_axes([-0.04, -0.06, 0.62, 1.08], projection="3d")
    filled = lab > 0
    cols = np.zeros(lab.shape + (4,))
    for v, c in ((1, C1), (2, C2), (3, CF), (5, CP)):
        cols[lab == v] = matplotlib.colors.to_rgba(c, 0.95)
    cols[0, ..., 3] = np.where(filled[0], 0.35, 0)
    ax.voxels(filled, facecolors=cols, edgecolor=None)
    nx, ny, nz = lab.shape
    ax.set_box_aspect((nx, ny, nz))
    ax.set_xticks([]), ax.set_yticks([]), ax.set_zticks([])
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
    ax.view_init(32, -125)
    ax.set_xlim(0, nx), ax.set_ylim(0, ny), ax.set_zlim(0, nz)
    fig.text(0.27, 0.95, f"iteration {it}   β = {hist['beta'][it]:g}", fontsize=12, ha="center")
    joined = (lab[1:] == 5).any()
    ax.text2D(0.02, 0.02, "green: joins both terminals   blue/orange: one terminal   grey: floating   "
              + ("" if joined else "(no path yet)"), transform=ax.transAxes, fontsize=8)
    axh = fig.add_axes([0.58, 0.42, 0.39, 0.48])
    Lc = np.array(hist["L_copies"])
    its = np.arange(len(Lc))
    axh.plot(its[: it + 1], hist["L"][: it + 1], color=C1, lw=1.8, label="objective (KS-min of copies)")
    axh.plot(its[: it + 1], np.clip(Lc[: it + 1, 0], -1, None), color="#aec7e8", lw=0.6, label="eroded copy")
    axh.plot(its[: it + 1], np.clip(Lc[: it + 1, 1], -1, None), color="#ffbb78", lw=0.6, label="dilated copy")
    lb = np.array(hist["L_blue"])
    ok = ~np.isnan(lb[: it + 1])
    axh.plot(its[: it + 1][ok], lb[: it + 1][ok], "o", ms=3, color="#d62728", label="blueprint (projected density)")
    if "L_bin" in hist:
        lbin = np.array(hist["L_bin"])
        okb = ~np.isnan(lbin[: it + 1])
        axh.plot(its[: it + 1][okb], np.clip(lbin[: it + 1][okb], -1, None), "s", ms=3.5, mfc="none", color="#111111",
                 label="binary copper design (what gets built; −1 = open)")
    axh.set_xlim(0, meta["iters"])
    top = max(2.0, float(np.nanmax(np.r_[Lc[: it + 1].ravel(), lb[: it + 1][ok]])) * 1.15)
    if meta.get("L_ref"):
        top = max(top, meta["L_ref"] * 1.15)
        axh.axhline(meta["L_ref"], color="#555555", ls="--", lw=1.2,
                    label=f"perimeter loop, 2x2 wire ({meta['L_ref']:.2f} nH)")
    if meta.get("L_ref11"):
        top = max(top, meta["L_ref11"] * 1.1)
        axh.axhline(meta["L_ref11"], color="#e8833a", ls=":", lw=1.4,
                    label=f"perimeter loop, same copper ({meta['L_ref11']:.2f} nH)")
    axh.set_ylim(-1.1, top)
    axh.axhline(0, color="k", lw=0.5)
    axh.set_ylabel("L = Im(Zd)/ω  [nH]")
    axh.set_title(f"inductance between the terminals at {meta['f0'] / 1e9:g} GHz", fontsize=10)
    axh.legend(fontsize=7, loc="lower right")
    axh.grid(alpha=0.3)
    axs = fig.add_axes([0.58, 0.05, 0.39, 0.27])
    top_view = rho.max(2)
    axs.imshow(top_view.T, origin="lower", cmap="Greys", vmin=0, vmax=1, aspect="equal", interpolation="nearest")
    axs.set_xticks([]), axs.set_yticks([])
    axs.set_title(f"max density over z (top view)   metal volume {hist['vol'][it]:.3f}   "
                  f"grey voxels {((rho > 0.1) & (rho < 0.9)).mean():.0%}", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def load(d):
    h = np.load(Path(d) / "history.npz", allow_pickle=True)
    hist = {k: h[k] for k in h.files if k != "rho"}
    conf = json.loads((Path(d) / "config.json").read_text())
    c = conf["cfg"]
    yc = c["my"] + c["nyd"] // 2
    yt = [yc - c["sep"] // 2 - c["wt"] // 2 - c["my"], yc + c["sep"] // 2 - c["wt"] // 2 - c["my"]]
    meta = dict(c, iters=conf["args"]["iters"], yt=yt)
    ref = Path(d).parent / "reference_loop.json"
    if ref.exists():
        meta["L_ref"] = json.loads(ref.read_text())["L_nH"]
    r11 = Path(d) / "reference_1x1.json"
    if r11.exists():
        meta["L_ref11"] = json.loads(r11.read_text())["order1"]["L_nH"]
    return h["rho"].astype(np.float32), hist, meta


def write_gif(frames, gif, ms):
    pal = frames[-1].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    durs = [ms] * (len(q) - 1) + [3000]
    tmp = gif.with_suffix(".tmp.gif")
    q[0].save(tmp, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    os.replace(tmp, gif)                                    # atomic: a viewer never sees a half-written file
    frames[-1].save(gif.with_name("final_frame.png"))


def live(d, ms=80, poll=20.0):
    """Re-render <d>/optimisation.gif (all iterations) whenever the optimiser saves history.npz; frames already
    rendered are cached (each frame only uses data up to its own iteration, so it never changes). Stops when
    x_final.npy appears and the last frame is written."""
    import time
    d = Path(d)
    cache, last = {}, None
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        while True:
            hp = d / "history.npz"
            mt = hp.stat().st_mtime if hp.exists() else None
            if mt is not None and mt != last:
                try:
                    rho, hist, meta = load(d)
                except Exception:                           # caught mid-write: retry next poll
                    time.sleep(poll)
                    continue
                last = mt
                new = [i for i in range(len(rho)) if i not in cache]
                for i, p in zip(new, ex.map(frame, [(i, rho[i], hist, meta) for i in new], chunksize=2)):
                    cache[i] = Image.open(io.BytesIO(p)).convert("RGB")
                write_gif([cache[i] for i in sorted(cache)], d / "optimisation.gif", ms)
                print(f"{d}: {len(cache)} frames", flush=True)
                if (d / "x_final.npy").exists() and len(cache) >= meta["iters"]:
                    return
            time.sleep(poll)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--ms", type=int, default=80)
    ap.add_argument("--live", action="store_true", help="keep the GIF updated while the optimiser runs")
    a = ap.parse_args(argv)
    if a.live:
        return live(a.dir, a.ms)
    rho, hist, meta = load(a.dir)
    n = len(rho)
    idx = list(range(0, n, a.every))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        pngs = list(ex.map(frame, [(i, rho[i], hist, meta) for i in idx], chunksize=2))
    frames = [Image.open(io.BytesIO(p)).convert("RGB") for p in pngs]
    gif = Path(a.dir) / "optimisation.gif"
    write_gif(frames, gif, a.ms)
    print(f"wrote {gif} ({gif.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
