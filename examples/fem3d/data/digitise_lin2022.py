"""Digitise Fig. 6 of Lin & Cheng, Micromachines 13:841 (2022) (raster JPEG from PMC, CC BY 4.0).

Calibration from the light-grey gridlines (main plot: 10 GHz / 20 dB grid) and the inset frame:
  main   x_px = 66 + 5.975 (f - 220 GHz),  y_px = 13 + 3.975 (-S dB)        (fit residual < 0.5 px)
  inset  x_px = 405 + 6.97 (f - 276 GHz),  y_px = 242 + 16.4 (-S dB)
Curves are separated by colour: measured S11 = saturated red, measured S21 = saturated blue (solid), simulated =
light red / light blue (dashed). For every pixel column the median row of the matching pixels is taken.
Resolution: 0.17 GHz and 0.25 dB per pixel (main), 0.14 GHz and 0.06 dB (inset); JPEG blur ~1 px.

usage: python digitise_lin2022.py raw/lin2022_fig6.jpg   -> lin2022_*.csv in this folder
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

im = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(int)
r, g, b = im[..., 0], im[..., 1], im[..., 2]
masks = {
    "S11_meas": (r > 190) & (g < 70) & (b < 70),
    "S21_meas": (b > 170) & (r < 70) & (g < 90),
    "S11_sim": (r > 220) & (g > 110) & (g < 190) & (b > 110) & (b < 190) & (r - g > 50),
    "S21_sim": (b > 220) & (r > 110) & (r < 190) & (g > 110) & (g < 200) & (b - r > 40),
}
out = Path(__file__).resolve().parent


def trace(mask, x0, x1, y0, y1, fx, fy, exclude=None):
    pts = []
    for j in range(x0, x1):
        rows = np.where(mask[y0:y1, j])[0] + y0
        if exclude is not None:
            rows = np.array([i for i in rows if not exclude(i, j)])
        if len(rows):
            pts.append((fx(j), fy(np.median(rows))))
    return pts


in_inset = lambda i, j: 238 <= i <= 410 and 400 <= j <= 646        # noqa: E731
in_legend = lambda i, j: i >= 440 and j >= 470                       # noqa: E731
main_f = lambda j: 220 + (j - 66) / 5.975                            # noqa: E731
main_s = lambda i: -(i - 13) / 3.975                                 # noqa: E731
for name, m in masks.items():
    pts = trace(m, 66, 724, 8, 575, main_f, main_s, exclude=lambda i, j: in_inset(i, j) or in_legend(i, j))
    np.savetxt(out / f"lin2022_{name}.csv", np.array(pts), delimiter=",", fmt="%.4f", header="freq_GHz,S_dB",
               comments="")
inset = trace(masks["S21_meas"], 406, 642, 243, 405, lambda j: 276 + (j - 405) / 6.97, lambda i: -(i - 242) / 16.4)
np.savetxt(out / "lin2022_S21_meas_inset.csv", np.array(inset), delimiter=",", fmt="%.4f", header="freq_GHz,S_dB",
           comments="")
print({k: int(m.sum()) for k, m in masks.items()}, len(inset))
