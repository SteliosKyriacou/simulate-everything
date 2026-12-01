"""Full computational domain with ports, vias, terminal plates and the opt_slow design: results/geometry.png"""
import sys, json
from pathlib import Path
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(HERE))
from capacitor import CapConfig, Capacitor
from render import electrodes, C1, C2, CF
d = HERE / "results/opt_slow"
cfg = json.loads((d / "config.json").read_text())["cfg"]
cap = Capacitor(CapConfig(rmin=cfg["rmin"], sigma_floor=cfg["sigma_floor"], beta=32.0))
rho = cap.physical(torch.as_tensor(np.load(d / "x_final.npy")).to(cap.device)).detach().cpu().numpy()
c = cap.cfg; lab = electrodes(rho)
X, Y, Z = [int(n) for n in cap.grid.shape] if hasattr(cap.grid, "shape") else (c.mx*2+c.nxd+2, c.my*2+c.nyd, c.zb+c.nzd+c.mt)
fill = np.zeros((X, Y, Z), bool); col = np.empty(fill.shape, object)
x0, y0, z0 = cap.x0, cap.y0, cap.z0
sl = (slice(x0, x0+c.nxd), slice(y0, y0+c.nyd), slice(z0, z0+c.nzd))
fill[sl] = lab > 0
for k, cc in {1: C1, 2: C2, 3: CF}.items(): col[sl][lab == k] = cc
yc = c.my + c.nyd // 2
for xt, cc in zip(cap.xt, (C1, C2)):
    fill[xt, y0:y0+c.nyd, z0:z0+c.nzd] = True; col[xt, y0:y0+c.nyd, z0:z0+c.nzd] = cc + "70"
    fill[xt, yc, 1:c.zb] = True; col[xt, yc, 1:c.zb] = "#333333"            # via
    fill[xt, yc, 0] = True; col[xt, yc, 0] = "#d62728"                       # port cell (50 ohm z-edge)
fig = plt.figure(figsize=(15, 6.5)); ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.voxels(fill, facecolors=col, edgecolor=(0, 0, 0, 0.06), linewidth=0.2)
xx, yy = np.meshgrid([0, X], [0, Y]); ax.plot_surface(xx, yy, 0*xx, color="#999999", alpha=0.15)
for i, xt in enumerate(cap.xt):
    ax.text(xt + 0.5, yc + 0.5, -3, f"PORT {i+1}\n(50 Ω to ground)", color="#d62728", ha="center", fontsize=10, weight="bold")
ax.set_box_aspect((X, Y, Z)); ax.view_init(elev=22, azim=-60)
ax.set_xlabel("x (cells, 50 µm)"); ax.set_ylabel("y"); ax.set_zlabel("z")
ax.set_title("Domain: port (red) → via (dark) → translucent terminal plate → design box\n"
             "blue: terminal-1 metal, orange: terminal-2 metal, grey: floating", fontsize=10)
from matplotlib.colors import to_rgba
a2 = fig.add_subplot(1, 2, 2); img = np.ones((Z, X, 4))
for i in range(X):
    for k in range(Z):
        if fill[i, yc, k]: img[k, i] = to_rgba(col[i, yc, k])
a2.imshow(img, origin="lower", extent=(0, X, 0, Z), aspect="equal")
a2.axhline(0, color="k", lw=3); a2.text(1, 0.3, "ground (PEC shield)", fontsize=8)
a2.add_patch(plt.Rectangle((x0, z0), c.nxd, c.nzd, fill=False, ls="--", lw=1))
a2.text(x0 + 0.5, z0 + c.nzd + 0.4, "design box 2 × 2 × 0.5 mm", fontsize=8)
for i, xt in enumerate(cap.xt):
    a2.annotate(f"PORT {i+1}: 50 Ω, z-edge\nground → via", (xt + 0.5, 0.5), (xt + (6 if i == 0 else -16), -4.5),
                color="#d62728", fontsize=9, weight="bold", arrowprops=dict(arrowstyle="->", color="#d62728"), annotation_clip=False)
a2.set_ylim(-6, Z); a2.set_xlabel("x (cells)"); a2.set_ylabel("z (cells)")
a2.set_title(f"side cut through both ports (y = {yc})", fontsize=10)
fig.tight_layout(); fig.savefig(HERE / "results/geometry.png", dpi=120)
print(X, Y, Z, cap.xt, yc, c.zb)
