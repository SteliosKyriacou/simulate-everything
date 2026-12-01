# Data sources (downloaded 2026-11-27)

Licence: the NASA NPARC (grc.nasa.gov) and NASA Turbulence Modeling Resource files are works of the U.S.
Government (public domain in the U.S.); AGARD AR-138 data are reproduced from those NASA pages. The two SU2
configuration files in `raw/` are from the SU2 repositories (LGPL-2.1) and are kept only as the record of the
moment-reference convention. `raw/` holds the files exactly as downloaded (no PDFs); the processed files used by
the code are in this folder.

## Processed files used by the code
| file | content | used by |
|---|---|---|
| `onera_d.csv`, `m6_planform.json` | ONERA D section (72 upper-surface points), M6 planform | `mesh.py` |
| `m6_exp_cp.csv` | measured Cp, test 2308, 7 stations (section, eta, eta_corrected, tap, surface, x/c, z/c, Cp) | `validate.py`, `postprocess.py` |
| `m6_reference_coeffs.json` | TMR SA-neg CL, CD, CDp, CDv, CMy by code and grid | `validate.py` |
| `flatplate_sst_cf.json`, `flatplate_sst_cf.csv` | TMR SST flat plate: Cf(0.97) grid study; Cf(x) on the finest grid (CFL3D, FUN3D) | `validate.py`, `flatplate.py` |

Note: the NASA Turbulence Modeling Resource (turbmodels.larc.nasa.gov) now fails TLS
(certificate host mismatch); the same content is served at https://tmbwg.github.io/turbmodels/
(official TMBWG GitHub Pages mirror). All TMR URLs below use that host.

## 1. Geometry -> onera_d.csv, m6_planform.json
- NPARC ONERA M6 page (Table 2: span 1.1963 m, MAC 0.64607 m, AR 3.8, taper 0.562, LE 30 deg, TE 15.8 deg):
  https://www.grc.nasa.gov/WWW/wind/valid/m6wing/m6wing.html  -> raw/m6wing.html
- Root (y=0) streamwise section, AGARD AR-138 Table B1-1, 72 upper-surface points, blunt TE:
  https://www.grc.nasa.gov/WWW/wind/valid/m6wing/airfoil.txt  -> raw/airfoil.txt  (= onera_d.csv)
- Sharp-TE modified version (NPARC): https://www.grc.nasa.gov/WWW/wind/valid/m6wing/foilmod.txt -> raw/foilmod.txt
- AR-138 scanned pages (not redistributed here, download if needed): https://www.grc.nasa.gov/WWW/wind/valid/m6wing/page07.pdf ,
  https://www.grc.nasa.gov/WWW/wind/valid/m6wing/page38.pdf
- TMR ONERA M6 page (CAD-derived planform, ref area/MAC, normalized grid refs, moment center):
  https://tmbwg.github.io/turbmodels/onerawingnumerics_val.html -> raw/tmr_onerawingnumerics_val.html
- ONERA/TMR test-case description (A,B,C planform points, Aref=0.7532 m^2, section table):
  https://tmbwg.github.io/turbmodels/Onerawingnumerics_val/ONERA_M6_Test_Case_TMR.pdf
- Section profiles: https://tmbwg.github.io/turbmodels/Onerawingnumerics_val/profile_ONERA-D.dat ,
  https://tmbwg.github.io/turbmodels/Onerawingnumerics_val/profile_M6_streamwise_alongy=0.dat
- SU2 moment-reference convention: https://raw.githubusercontent.com/su2code/Tutorials/master/compressible_flow/Turbulent_ONERAM6/turb_ONERAM6.cfg
  and https://raw.githubusercontent.com/su2code/SU2/master/TestCases/rans/oneram6/turb_ONERAM6.cfg

## 2. Experimental Cp (test 2308, M=0.8395, alpha=3.06, Re_MAC=11.72e6) -> m6_exp_cp.csv
- Primary: https://tmbwg.github.io/turbmodels/Onerawingnumerics_val/case_2308.dat -> raw/tmr_case_2308.dat
- Cross-checked against (agree within 5e-4 in Cp / x):
  https://www.grc.nasa.gov/WWW/wind/valid/m6wing/ONERAb114.tec and cp{1..7}{u,l}.ex
  (the NPARC .ex files store -Cp, i.e. sign flipped for plotting).
- Section 6: AGARD lists eta=0.95; TMR/ONERA state recent measurements show it is 0.96
  (column eta_corrected). Surface label is from sign of z/c; the tap at x/c=0.00034 (z/c>0) is
  labelled upper although NPARC lists it in the lower-surface file.

## 3. Reference coefficients -> m6_reference_coeffs.json
- https://tmbwg.github.io/turbmodels/onerawingnumerics_val_sa.html
- https://tmbwg.github.io/turbmodels/Onerawingnumerics_val/SA/combined_forces_pitchmom_maxmut.dat
- Paper: AIAA 2018-1102, https://doi.org/10.2514/6.2018-1102
- SA-neg only, M=0.84, Re_root=14.6e6, sharp TE. No SST results on TMR for this wing; none found.
- Not used: NPARC WIND forces https://www.grc.nasa.gov/WWW/wind/valid/m6wing/m6wing01/forces.lis
  (ref area 1 ft^2, wall functions) -> raw/m6wing01_forces.lis

## 4. Flat plate SST -> flatplate_sst_cf.json, flatplate_sst_cf.csv
- https://tmbwg.github.io/turbmodels/flatplate_sst.html (SST-Vm; M=0.2, Re=5e6/unit length, Tref=540 R)
- https://tmbwg.github.io/turbmodels/FlatPlate/SST/cf_convergence_sstv.dat
- https://tmbwg.github.io/turbmodels/FlatPlate/SST/drag_convergence_sstv.dat
- https://tmbwg.github.io/turbmodels/FlatPlate/SST/cf_plate_sstv.dat
