"""Extract the measured and FDTD |S21| curves of Sheen et al. (1990) for the low-pass filter from the vector
overlays of Fig. 2 in Hussein & Spencer, SLAC-PUB-10267 (2004), page 2. Needs PyMuPDF (`pip install pymupdf`).

    python extract_sheen_lpf.py slac-pub-10267.pdf      # writes sheen1990_lpf_s21_measured.csv, ..._fdtd.csv

In that figure the authors' own curve is a raster image, and Sheen's "MEASUREMENT [4]" (dotted) and
"CALCULATION [4]" (dashed) curves are vector polylines drawn over it. The polylines are re-traces of Sheen's
figure by Hussein & Spencer, so they carry their tracing error in addition to Sheen's measurement error.

Axis calibration (from the raster rendered at 8x over the image rectangle x 58.32..297.96, y 316.24..508.84 pt):
the frame is at pixel x 124.5 (0 GHz) .. 1873.5 (20 GHz) and y 15 (+10 dB) .. 1360.5 (-50 dB); the dotted
grid lines at 239, 463, 687, 911, 1135 px confirm 22.4 px per dB. One pixel is 0.0114 GHz / 0.045 dB.
"""
import csv
import sys

import pymupdf

X0, Y0, Z = 58.32, 316.24, 8.0


def to_data(x_pt, y_pt):
    px, py = (x_pt - X0) * Z, (y_pt - Y0) * Z
    return (px - 124.5) / (1873.5 - 124.5) * 20.0, 10.0 - (py - 15.0) / (1360.5 - 15.0) * 60.0


def polyline(drawing):
    segs = [(it[1], it[2]) for it in drawing["items"] if it[0] == "l"]
    pts, gaps = [segs[0][0]], []
    for (a, b), (c, _) in zip(segs[:-1], segs[1:]):
        pts.append(pymupdf.Point((b.x + c.x) / 2, (b.y + c.y) / 2))     # joint: mean of the two segment ends
        gaps.append((abs(b.x - c.x) * Z / 87.45, abs(b.y - c.y) * Z / 22.425))   # GHz, dB
    pts.append(segs[-1][1])
    return [to_data(p.x, p.y) for p in pts], gaps


def main(pdf):
    page = pymupdf.open(pdf)[1]
    dr = page.get_drawings()
    for name, k, dash in (("measured", 10, "[ .001 1.813 ] 0"), ("fdtd", 9, "[ 4.836 3.627 ] 0")):
        assert dr[k]["dashes"] == dash, (k, dr[k]["dashes"])
        pts, gaps = polyline(dr[k])
        with open(f"sheen1990_lpf_s21_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["f_GHz", "S21_dB"])
            for fq, db in pts:
                w.writerow([f"{fq:.3f}", f"{db:.2f}"])
        print(name, len(pts), "vertices; max joint gap %.3f GHz, %.2f dB" % (max(g[0] for g in gaps),
                                                                         max(g[1] for g in gaps)))


if __name__ == "__main__":
    main(sys.argv[1])
