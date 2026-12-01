"""Digitise the smooth-airfoil lift curve of NACA 4412 from NACA Report 824, p. 141 (scanned figure).

Input : raw/naca-tr-824_p141_naca4412.png  (page image extracted from the NTRS scan at 300 dpi, rotated upright)
Output: abbott1945_naca4412_cl_alpha_digitised.csv

Method: the grid lines are found from dark-pixel projections and the axes are calibrated on the labelled lines
(alpha = 0 and cl = 0; 2 deg and 0.1 per grid square, checked against the -8/+8 deg and 0.4 labels). In each pixel
row between grid lines with 0.24 < cl < 0.80 the curve strokes are found; in this range the smooth-airfoil curves
(R = 3, 6, 9 x 10^6, drawn nearly on top of each other) form the left stroke and the standard-roughness curve the right
stroke, so the left stroke centre is taken. Near cl = 0 (0 < cl < 0.09) the two curves merge; the left edge of the merged
stroke + half a stroke width is taken. Rows hit by a data symbol give outliers; points more than 0.3 deg from a first
straight-line fit are dropped. Uncertainty: about +-0.05 deg / +-0.004 cl from the pixel size and the stroke width, plus
the spread between the three Reynolds numbers (they overlap within the line width in this range).

    python data/digitise_tr824.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def groups(idx, gap=2):
    g = []
    for x in idx:
        if g and x - g[-1][-1] <= gap:
            g[-1].append(x)
        else:
            g.append([x])
    return g


def main():
    a = np.array(Image.open(HERE / "raw" / "naca-tr-824_p141_naca4412.png").convert("L")) < 128
    gx = np.array([np.mean(q) for q in groups(np.nonzero(a[300:2300, 560:1800].sum(0) > 500)[0])]) + 560
    gy = np.array([np.mean(q) for q in groups(np.nonzero(a[250:2350, 600:1750].sum(1) > 345)[0])]) + 250
    x0 = gx[np.argmin(abs(gx - 1205))]                       # alpha = 0 line
    y0 = gy[np.argmin(abs(gy - 1588))]                       # cl = 0 line
    px_deg = (gx[np.argmin(abs(gx - 1798))] - gx[np.argmin(abs(gx - 612))]) / 64.0   # -32 .. +32 deg
    px_cl = np.median(np.diff(gy)) / 0.1
    pts = []
    for y in range(1180, 1600):
        if np.min(abs(gy - y)) < 5:
            continue
        cl = (y0 - y) / px_cl
        xs = [x for x in np.nonzero(a[y, 1050:1400])[0] + 1050 if np.min(abs(gx - x)) > 4]
        runs = [r for r in groups(xs) if len(r) >= 3]
        if 0.24 < cl < 0.80 and len(runs) == 2:
            pts.append((np.mean(runs[0]), cl))
        elif 0.0 < cl < 0.09 and len(runs) == 1:
            pts.append((runs[0][0] + 1.5, cl))
    pts = np.array([((x - x0) / px_deg, cl) for x, cl in pts])
    c = np.polyfit(pts[:, 0], pts[:, 1], 1)
    keep = np.abs(pts[:, 0] - (pts[:, 1] - c[1]) / c[0]) < 0.3
    pts = pts[keep]
    with open(HERE / "abbott1945_naca4412_cl_alpha_digitised.csv", "w") as f:
        f.write("# Digitised from NACA Report 824 (Abbott, von Doenhoff & Stivers 1945), p. 141, 'Aerodynamic characteristics\n"
                "# of the NACA 4412 airfoil section, 24-inch chord', smooth airfoil, R = 3-9 x 10^6 (curves overlap).\n"
                "# Produced by data/digitise_tr824.py from data/raw/naca-tr-824_p141_naca4412.png.\n"
                "# Uncertainty about +-0.05 deg in alpha and +-0.004 in cl per point (pixel size + stroke width).\n"
                f"# axis calibration: {px_deg:.3f} px/deg, {px_cl:.1f} px per unit cl; {int((~keep).sum())} symbol-hit rows dropped\n"
                "alpha_deg,cl\n")
        for al, cl in pts:
            f.write(f"{al:.3f},{cl:.4f}\n")
    print(f"{len(pts)} points; px/deg {px_deg:.3f}; px/cl {px_cl:.1f}")


if __name__ == "__main__":
    main()
