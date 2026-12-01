# Measured NACA 4412 data used by `validate.py`

Downloaded 2026-12-01. NACA reports are US-government works (public domain); the NASA Turbulence Modeling
Resource (TMR) data are published by NASA for public use.

## 1. Pinkerton, NACA Report 563 (1936): pressure distributions on NACA 4412

R. M. Pinkerton, *Calculated and Measured Pressure Distributions over the Midspan Section of the N.A.C.A. 4412
Airfoil*, NACA Report No. 563, 1936. https://ntrs.nasa.gov/citations/19930091638
(PDF: https://ntrs.nasa.gov/api/citations/19930091638/downloads/19930091638.pdf)

Variable-density tunnel (VDT), 21 atm, Re ≈ 3.1 × 10⁶, rectangular wing 5 in × 30 in (aspect ratio 6) with 54
orifices at midspan.

| file | content |
|---|---|
| `pinkerton1936_table1_cp.csv` | Table I (p. 15): orifice designation, station and ordinate (% chord), measured P = (p − p∞)/q at **geometric** angles 0°, 2°, 4° (tetrabromoethane runs, VDT test 1099-4) |
| `pinkerton1936_table2.csv` | Table II (p. 15), all 17 angles: geometric α, c_n, c_c, c_m,c/4, c_l, induced angle α_i = 1.584 c_l, effective 2-D angle α₀ = α − α_i |
| `raw/naca-tr-563_p15_tables_I_II.png` | the scanned page (300 dpi, greyscale, cropped) the two tables were read from |

**Transcription, not digitisation.** The numbers are printed in the tables. They were typed by hand from the
300-dpi scan and checked against Tesseract OCR of the same scan; the one ambiguous print (orifice 50, 2°: "−.6?9",
damaged middle digit) reads −.609 and is consistent with its neighbours. Two consistency checks pass:
c_l = c_n cos α − c_c sin α and α₀ = α − 1.584 c_l hold for every Table II row (to the last printed digit), and
trapezoidal integration of the transcribed Table I pressures gives c_n = 0.330 / 0.494 / 0.672 against the
tabulated 0.338 / 0.501 / 0.677 (the report integrated large-scale plots mechanically).

**Stated uncertainty** (pp. 7–8): pressures repeat to about ±3 % of q (mercury runs; the tetrabromoethane runs
used here are more accurate). The effective angles "may be too large by a constant error of approximately ¼°"
(stream direction) or "too small by approximately c_l/2 degrees" (induced-angle estimate).

## 2. Abbott, von Doenhoff & Stivers, NACA Report 824 (1945): section lift curve

I. H. Abbott, A. E. von Doenhoff, L. S. Stivers Jr., *Summary of Airfoil Data*, NACA Report No. 824, 1945.
https://ntrs.nasa.gov/citations/19930090976
(PDF: https://ntrs.nasa.gov/api/citations/19930090976/downloads/19930090976.pdf; NACA 4412 is p. 141 = PDF page 143)

Langley two-dimensional low-turbulence tunnels, 24-in chord, R = 3, 6, 9 × 10⁶.

| file | content |
|---|---|
| `raw/naca-tr-824_p141_naca4412.png` | the scanned page (300 dpi, 1-bit), rotated upright |
| `digitise_tr824.py` | the digitisation script (grid detection, axis calibration, stroke tracking) |
| `abbott1945_naca4412_cl_alpha_digitised.csv` | **digitised** (α, c_l) points of the smooth-airfoil lift curve for 0 < c_l < 0.09 and 0.24 < c_l < 0.80 |

**Digitised from the figure**, so less certain than the tables: about ±0.05° and ±0.004 in c_l per point
(pixel size and stroke width). The R = 3, 6 and 9 × 10⁶ curves overlap within the line width in this range,
so the points stand for all three. Rows crossed by a data symbol are discarded as outliers (0.3° from a first fit).

The report's text (p. 13) is also used for the tolerance budget: measured zero-lift angles of the NACA four-digit
sections are "approximately 0.93 of the value given by thin-airfoil theory", and lift-curve slopes decrease with
thickness for the four-digit series.

## 3. Coles & Wadcock (1979): Cp at α = 13.87° (NASA TMR "2DN44")

D. Coles and A. J. Wadcock, "Flying-Hot-Wire Study of Flow Past an NACA 4412 Airfoil at Maximum Lift",
AIAA J. 17(4), 321–329, 1979, https://doi.org/10.2514/3.61127; A. J. Wadcock, NASA CR-152263, 1979.
Data from the NASA Turbulence Modeling Resource, case 2DN44:
https://tmbwg.github.io/turbmodels/naca4412sep_val.html (official TMBWG mirror of turbmodels.larc.nasa.gov).

| file | content |
|---|---|
| `coles_wadcock1979_naca4412_cp_alpha13.87.dat` | as downloaded from https://tmbwg.github.io/turbmodels/NACA4412sep_validation/naca4412.cp.expt.dat : x/c, y/c, Cp; α = 13.87°, Re = 1.52 × 10⁶ |

Trailing-edge separation near maximum lift, small tunnel; TMR calls the case "somewhat weak" and advises
qualitative comparison. Used for information only (an inviscid model cannot represent separated flow).
