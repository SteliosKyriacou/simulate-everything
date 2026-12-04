# Benchmark data: sources, and the tolerances fixed before any comparison

The tolerances in the last section were written down (this file and `validate.py`) on 2026-12-04, **before** the
solver was run on any of these structures. They come from the measurement and digitisation uncertainty and the
model's known limits, not from the results.

## 1. Patch antenna: Vandenbosch & Vasylchenko (2011), measured |S11| and six commercial solvers

G. A. E. Vandenbosch, A. Vasylchenko, "A Practical Guide to 3D Electromagnetic Software Tools", in *Microstrip
Antennas* (N. Nasimuddin, ed.), IntechOpen, 2011, ISBN 978-953-307-247-0, ch. 22, pp. 506-540,
https://www.intechopen.com/chapters/14726. Licence: Creative Commons Attribution-NonCommercial-ShareAlike 3.0
("© 2011 The Author(s). Licensee IntechOpen."). The data files below are extracted from that chapter and carry
its licence (attribution, non-commercial, share-alike); they are not covered by this repository's MIT licence.
(Based on Vasylchenko, Schols, De Raedt, Vandenbosch, IEEE Antennas Propag. Mag. 51(1):23-38, 2009.)

- `vandenbosch2011_fig8_homog_meas.csv`: **measured** |S11| (dB) of the homogeneous antenna, Fig. 8, 4.5-6.5 GHz.
- `vandenbosch2011_fig8_homog_{HFSS,CST_MWS,MOMENTUM,FEKO,IE3D,MAGMAS}.csv`: the same antenna computed with the six
  commercial tools (reference simulations), Fig. 8.
- `vandenbosch2011_fig7_measured_homogeneous_RO4003.csv`: measured |S11|, Fig. 7, 3-7 GHz.
- How: Figs. 7-9 are vector paths in the PDF; the curves were extracted exactly from the drawing commands, selected
  by stroke colour, with the axis frame and gridlines from the same commands (`raw/vandenbosch2011_cfg_fig8.json`).
  The -10 dB crossings of the extracted curves reproduce the chapter's Tables 1-2 to 0.005 GHz (measured
  5.121 / 5.226 vs table 5.12 / 5.226; HFSS 5.257 / 5.353 vs 5.256 / 5.353). Uncertainty of the extraction:
  ±0.003 GHz, ±0.1 dB.
- Tables 1 of the chapter (−10 dB band, GHz; F_c = centre, BW = width): measurement 5.12-5.226 (F_c 5.173,
  BW 0.106); HFSS 5.256-5.353 (5.305); CST MWS 5.22-5.34 (5.28); Momentum 5.23-5.321 (5.276); FEKO 5.25-5.375
  (5.313); IE3D 5.28-5.39 (5.335); MAGMAS 5.305-5.421 (5.363).
- Geometry (quoted): "grounded dielectric substrate of thickness d = 1.52 mm and permittivity
  ε = (3.38 − j0.0074) ε0"; "The square patch (W = L = 15.2 mm, H = 5.07 mm) is symmetrically fed by a simple
  microstrip line of which the dimensions L1 = 30.4 mm, L2 = 5.7 mm and Ws = 3.8 mm". From Fig. 2: L2 is the inset
  depth and H the patch width on each side of the inset notch, so the notch gap beside the 3.8 mm line is
  (15.2 − 2·5.07 − 3.8)/2 = 0.63 mm (derived). L1 is read as the feed length from the port to the patch edge.
  Not stated: board size, copper thickness. The connector (Huber & Suhner SMA at the board edge) was not
  de-embedded; the authors write that the coax-to-microstrip transition "moves the measured resonance of the
  patch on the homogeneous substrate to lower frequencies". The MoM tools modelled an infinite substrate and
  ground.

## 2. Rectangular waveguide: Lin & Cheng (2022), 300 GHz six-pole inductive-iris filter (WR-3.4)

C.-H. Lin, Y.-H. Cheng, "A THz Waveguide Bandpass Filter Design Using an Artificial Neural Network",
*Micromachines* 13(6):841, 2022, doi:10.3390/mi13060841, https://pmc.ncbi.nlm.nih.gov/articles/PMC9231129/.
Licence: CC BY 4.0.

- `raw/lin2022_fig6.jpg`: Fig. 6 as published (measured and HFSS-simulated S-parameters).
- `lin2022_S11_meas.csv`, `lin2022_S21_meas.csv` (main plot) and `lin2022_S21_meas_inset.csv` (inset, 276-310 GHz,
  0 to −10 dB): **measured**, digitised from Fig. 6 by `digitise_lin2022.py` (colour separation of the solid
  measured curves, gridline calibration). Resolution 0.17 GHz / 0.25 dB per pixel (main), 0.14 GHz / 0.06 dB
  (inset); JPEG blur about 1 px. `lin2022_S11_sim.csv`, `lin2022_S21_sim.csv`: the authors' HFSS curves.
- Measured −10 dB crossings of |S11| (digitised): 275.65 and 307.95 GHz. Text: "the center frequency is
  292.28 GHz and the fractional bandwidth is 11.64% from 276 GHz to 310 GHz ... return loss is better than
  17 dB"; "The insertion loss of the straight waveguide is about 0.91 dB" (a 22 mm straight WR-3.4 guide measured
  for comparison); "The in-band insertion loss is about 3 dB for a 22 mm long waveguide filter".
- Geometry (quoted): "WR-3.4 standard rectangular waveguide (a = 864 μm and b = 432 μm)"; "six waveguide
  resonators operating in the TE 101 mode. The coupling between adjacent resonators is realized by asymmetric
  inductive irises"; "Every iris thickness is set to 100 μm"; Table 1 optimized values (fabricated):
  W1 = 562, W2 = 471, W3 = 439, W4 = 431, L1 = 441, L2 = 507, L3 = 531 μm (windows W1 W2 W3 W4 W3 W2 W1, resonators
  L1 L2 L3 L3 L2 L1; full-height irises attached alternately to the two side walls, Fig. 1a); "A fillet of radius R = 75 μm is added to
  the edge of the iris"; split-block CNC milling, fabrication error "close to" 5 μm. Not stated: wall metal (the
  photo shows gold), feed-section lengths.

## 3. Microstrip low-pass filter: Sheen (1991 PhD thesis), measured |S21| and |S11|

D. M. Sheen, *Numerical Modeling of Microstrip Circuits and Antennas*, PhD thesis, MIT, 1991,
http://hdl.handle.net/1721.1/13880 (retrieved through the Wayback Machine capture of the DSpace bitstream;
600 dpi scan, raster only). The circuit and measurement are those of Sheen, Ali, Abouzahra, Kong, IEEE T-MTT
38(7):849-857, 1990 (the `fdtd` example's benchmark). Measurements by M. Abouzahra (acknowledgements).

- Fig. 3.34 (|S21|, measured dash-dot vs FD-TD solid), 0-20 GHz. The −10 dB crossings in
  `sheen1991_lpf_read.csv` were **read by eye from the 600 dpi scan** (PDF page 116), on 3× enlarged crops with a
  0.1 GHz / 1 dB grid drawn from the axis calibration x_px = 1704.5 + 113.65 f[GHz], y_px = 2313.5 − 28.26 S[dB]
  (ticks at 0/5/10/15/20 GHz and 0/−20/−40 dB; scale 0.009 GHz and 0.035 dB per pixel). Uncertainty of a reading:
  ±0.05 GHz (line width ~10 px, gaps of the dash-dot pattern). The thesis is copyrighted, so only the read numbers
  are stored here, not the figure.
- Geometry: Fig. 3.25 labels 20.32 mm (section length), 2.54 mm (section width), 2.413 mm (feed width), 5.65 mm
  (feed offsets), 0.794 mm, ε = 2.2. The thesis text gives an FD-TD cell of Δx = 0.3948 mm, i.e. 50Δx = 19.74 mm;
  the figure labels are used (as in the `fdtd` example). Measurement notes (p. 136): transitions "not compensated
  for", analyser "only rated to 18 GHz".
- Reference simulations (informational): openEMS and Palace (FEM) values for this filter quoted in
  https://github.com/bk-squared/rfx/pull/1251 (stop-band null 8.0379 GHz openEMS finest, 8.0482 GHz Palace).

## Tolerances (fixed 2026-12-04, before any comparison; `validate.py` repeats them)

Patch (experiment; the measured curve includes an uncompensated SMA transition):
- −10 dB band centre F_c vs measured 5.173 GHz: **±3.0 %**. Allows the connector shift the authors describe and
  the unknown board size; the six commercial tools are 2.0-3.7 % above the measurement.
- −10 dB bandwidth vs measured 0.106 GHz: **±30 %** (tools: 0.091-0.125 GHz).
Patch (reference simulations, same antenna, same ideal model):
- F_c vs HFSS 5.305 GHz, vs CST 5.28 GHz, vs Momentum 5.276 GHz: **±1.5 %** each (the tools spread ±0.8 %
  about their mean; first-order elements add ~0.3 %).

Waveguide filter (experiment):
- −10 dB crossings of |S11| (lower, upper) vs 275.65 / 307.95 GHz: **±1.0 %** (5 μm machining error on
  430-560 μm windows and lengths ≈ 1 % in frequency; digitisation 0.2 GHz).
- Mean |S21| over 282-304 GHz (inset) vs measured: **±0.7 dB**. Wall loss is modelled by a surface impedance
  whose conductivity is fitted to the measured 0.91 dB of the 22 mm straight guide (a separate measurement);
  0.7 dB covers roughness differences between the milled filter and the straight guide and the reading.

Microstrip low-pass filter (experiment):
- −10 dB |S21| edges of the first stop band (falling ~6 GHz, rising ~9.6 GHz): **±0.3 GHz** (as in `fdtd`:
  ±0.2 GHz data, ±0.1 GHz model: zero-thickness lossless strips).
- −10 dB |S21| crossing of the second stop band (~17 GHz): **±0.5 GHz** (above 15 GHz the uncompensated
  transitions matter; the analyser is rated to 18 GHz).
Microstrip low-pass filter (reference, informational): stop-band null vs Palace 8.0482 GHz.

Analytic / verification cases (gated): WR-90 empty guide phase vs exp(−jβL) ≤ 0.02 rad at the validation mesh
density; microstrip ε_eff (2 GHz) vs Hammerstad-Jensen ±2 %; TE10 port eigenvalue β vs analytic ±0.1 %.

## Revised tolerances (2026-12-05, after the first comparison, at the user's request)

The first comparison missed three pre-registered cases. The user judged the tolerances stricter than industry
practice (IEEE Std 1597.1/1597.2 set no fixed numbers; resonant structures typically agree with measurement to
1-3 % in frequency, and measured millimetre-wave insertion loss is typically 0.5-1.5 dB above smooth-wall models).
The revisions below are derived from an uncertainty budget, and the original cases stay in `VALIDATION.json`
under "superseded", where `simulate check` prints them:
- Iris filter, lower −10 dB edge: ±1.0 % → **±1.5 %**. Computed sensitivity: +10 μm on all windows moves the edge
  −3.5 GHz (1.2 %), +10 μm on all lengths −2.3 GHz (0.8 %); the stated machining error is about 5 μm on each of
  13 dimensions.
- Iris filter, mean in-band |S21|: ±0.7 dB → **±1.0 dB** (roughness and block gaps at the irises are not captured
  by the conductivity fitted to the straight guide).
- Low-pass filter, second stop band: moved from a gated experiment to **informational**: the measured curve near
  17-18 GHz is at the limit of the analyser's rated range with uncompensated transitions (Sheen 1991, p. 136).
- Patch antenna, −10 dB band centre vs measurement: ±3.0 % → **±4.0 %** (revised 2026-12-05, user's decision):
  the six commercial solvers of the same study are +2.0 % (Momentum) to +3.7 % (MAGMAS) above the measurement,
  which includes an uncompensated SMA transition; a tolerance below that spread would reject every commercial tool.
