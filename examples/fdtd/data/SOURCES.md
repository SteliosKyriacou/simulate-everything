# Benchmark data: sources

## The benchmark: Sheen et al. (1990), microstrip low-pass filter
D. M. Sheen, S. M. Ali, M. D. Abouzahra, J. A. Kong, "Application of the three-dimensional finite-difference
time-domain method to the analysis of planar microstrip circuits", *IEEE Trans. Microwave Theory Tech.*
38(7):849–857, 1990, doi:10.1109/22.55775. It is the classic measured FDTD benchmark. The paper is behind a
paywall. Sheen's MIT PhD thesis (1991, http://hdl.handle.net/1721.1/13880) is free, but the repository
rate-limited every download attempt while this folder was built, so it was not used.

### `sheen1990_lpf_s21_measured.csv`, `sheen1990_lpf_s21_fdtd.csv`
Sheen's **measured** |S21| (dotted curve, "MEASUREMENT [4]") and Sheen's **FDTD** |S21| (dashed curve,
"CALCULATION [4]") of the low-pass filter, 0–20 GHz. They come from Fig. 2 of

> Y. A. Hussein, J. E. Spencer, "Novel possibilities for coherent radiation sources", SLAC-PUB-10267, Stanford
> Linear Accelerator Center, March 2004 (IMS 2004), https://slac.stanford.edu/pubs/slacpubs/10250/slac-pub-10267.pdf
> (public DOE report, contract DE-AC03-76SF00515; reference [4] there is Sheen et al. 1990).

In that figure the two Sheen curves are **vector polylines** drawn over a raster plot, so the files hold the
polyline vertices exactly as stored in the PDF, mapped to axis units by `extract_sheen_lpf.py`. This is a
reproducible read of the PDF vectors, not a pixel digitisation. Uncertainty of the values:
- Axis calibration: frame and grid lines located to ±1 px, i.e. ±0.012 GHz and ±0.05 dB.
- The polylines are Hussein & Spencer's **re-trace** of Sheen's figure, and they are coarse: 9 vertices
  (measured) and 11 (FDTD). Adjacent segments do not quite meet: the joint gaps are up to 0.12 GHz and 0.7 dB.
  Between vertices the true curve is unknown. A −10 dB crossing read from a straight segment that spans 30 dB
  can be off by several tenths of a GHz.
- The measurement itself: substrate RT/duroid, εr = 2.2 (an assumed tolerance of ±0.02, typical of PTFE
  laminates, is ±0.5 % in frequency), h = 0.794 mm. Connector and conductor losses are included in the data.

### Geometry (used in `microstrip.sheen_lowpass`)
- Fig. 1 of SLAC-PUB-10267 (a redraw of Sheen's figure) gives: low-impedance section 20.32 × 2.54 mm, feed lines
  2.413 mm wide, port-line offset 5.65 mm from the section end, h = 0.794 mm, ε = 2.2.
- Sheen's FDTD grid and the strip coordinates, as reproduced in the IntechOpen book chapter "Analysis of
  Microstrip Circuits Using the FDTD Method in Julia", https://www.intechopen.com/chapters/1181866 (CC BY 3.0;
  it cites Sheen et al. 1990 for this filter). The quotes are: "the cell size is set as Δx=0.4064mm, Δy=0.4233mm, and Δz=0.265mm", "dielectric
  constant of εr=2.2 and a thickness of Δh=0.795mm". The strip rectangles (m) are: 0..0.0203 × 0.0085..0.011
  (section); 0.0056896..0.008128 × 0..0.0085 (port-2 line); 0.012192..0.0146304 × 0.0085..0.0195 (port-1
  line). In cells these are 50 × 6 at y = 20..26, x = 14..20 for y = 0..20, and x = 30..36 for y = 26..46.
  Every coordinate is an integer number of cells to within 0.3 %.

### Independent cross-checks of the set-up (informational, not gated)
- Geometry of the same filter in Elsherbeni & Demir, *The Finite-Difference Time-Domain Method for
  Electromagnetics with MATLAB Simulations*, §6.2, as scripted in the open-source `roseengineering/rffdtd`
  (https://github.com/roseengineering/rffdtd, `examples/lowpass.py`). That script has the section at
  x 1.000–21.320 mm, y 8.466–11.006 mm, and the feeds at x 6.650–9.063 mm (y 0–8.466) and x 13.257–15.670 mm
  (y 11.006–19.472), on h = 0.794 mm, εr = 2.2.
- openEMS reference values for this filter on an infinite board, from a mesh ladder of three rungs, quoted
  in https://github.com/bk-squared/rfx/pull/1251: stop-band nulls 7.9939 / 8.0204 / 8.0379 GHz, −3 dB corner
  5.541 / 5.560 / 5.572 GHz, and 1–4 GHz pass-band mean −0.814 / −0.788 / −0.771 dB. The same page gives a
  Palace (FEM) null of 8.0482 GHz. `validate.py` lists the finest rung under `informational`.

## Reference and analytic cases (closed forms, no data file)
- E. Hammerstad, Ø. Jensen, "Accurate models for microstrip computer-aided design", IEEE MTT-S Int. Microwave
  Symp. Digest, 1980. Closed-form quasi-static εeff and Z0 of a zero-thickness strip, implemented in
  `microstrip.hammerstad_jensen`.
- TE101 resonance of a rectangular cavity, f = c/(2√εr)·√(1/a² + 1/c²), from any microwave textbook (e.g. D. M. Pozar,
  *Microwave Engineering*). The Yee discrete-dispersion relation for a standing wave in the cavity follows from
  the plane-wave dispersion relation of the Yee scheme (A. Taflove, S. C. Hagness, *Computational
  Electrodynamics*).

## Tolerances (fixed before the errors were computed; see validate.py)
- −10 dB edges of the first stop band: ±0.3 GHz. This allows ±0.2 GHz for the trace and the measurement and
  ±0.1 GHz for the model (lossless strips of zero thickness on a 3-cell substrate).
- −10 dB edge of the second stop band (≈ 17 GHz): ±0.5 GHz. The trace is coarser there, and Sheen et al.
  report that their ports are misplaced at high frequency.
- Mean |S21| in the pass bands: ±1 dB. The model has no conductor, dielectric or connector loss.
- Mean |S21| in the stop band (6.5–8 GHz): ±6 dB. Deep nulls are near the measurement floor.
- Feed-line εeff against Hammerstad–Jensen: ±2 %. The strip is 6 cells wide, and the 4-cell εr average at the
  interface gives O(Δ) edge errors.
- Cavity against the continuum: ±1 %, because the Yee dispersion error for these cells is about 0.3 %.
  Cavity against the discrete dispersion relation: 1e-9 (round-off).
