# FDTD example: report

The solver (`fdtd.py`) is a general 3-D Yee FDTD code. This report covers its showcase application, the
topology-optimised two-port capacitor at 5 GHz (§1–7), and its validation against the measured microstrip
low-pass filter of Sheen et al. (1990) (§8). Of the optimisation runs discussed below, only `opt_slow` (the
best design) is kept in the repository. The numbers for the other runs (`opt_r3`, `opt_seed1`, `opt_cube*`)
come from their logs at the time; their run folders were not kept.

## 1. What was computed
- **Physics:** the full 3-D Maxwell equations on a Yee grid (49,400 cells of 50 µm) in a PEC-shielded package.
  A 2 × 2 × 0.5 mm design box holds 16,000 cells, each air or copper (5.8e7 S/m). Two 50 Ω lumped ports go
  to ground through 1-cell vias, and each feeds a terminal plate on one face of the box. `geometry.png` shows
  the ports, vias and plates (the optimisation GIFs draw only the plates, translucent).
- **Output:** the series capacitance seen between the ports, `C = Im(−Y21)/ω`, at f0 = 5 GHz. Y is the device
  admittance with the port resistors removed exactly in the z-domain. We also report G = Re(−Y21), Q, and
  the shunt capacitances C11 and C22.
- **Optimisation:** start from uniform random noise, then a cone filter (r = 150 µm), tanh projection, and log
  conductivity interpolation. The robust objective is a KS soft-min of the eroded and dilated designs, which
  sets the minimum gap and keeps the terminals from shorting. Metal volume ≤ 35 %. MMA. Gradients come from
  the reciprocity adjoint and are certified by the exact discrete adjoint.

## 2. Solver verification
| check | result |
|---|---|
| `CH = CEᵀ` on the 3-D grid (Lean `curl_adjoint`) | executed: < 1e-12 |
| discrete Gauss law `div CH H = 0` (Lean `div_curlH`) | < 1e-12 |
| discrete Poynting identity, lossy metal + port source (Lean `energy_identity`) | < 1e-12 per step |
| energy non-increasing without source; conserved without loss (Lean `energy_bounded`) | yes; 1e-11 |
| CFL hypothesis `dt·‖CE‖ < 2` (power iteration) | 1.98 < 2 |
| FDTD-DFT = independent sparse-LU FDFD in the z-domain (Lean `dft_recurrence`) | 3.6e-6 (4000 steps) → 8.5e-9 (16000) |
| de-embedding = inverse of the unloaded port block (Woodbury) | 1e-5 |
| reciprocity `Y12 = Y21` | 2e-16 |
| electrostatic limit (1 GHz) vs an independent Laplace solver, plate gaps of 2 and 4 cells | 0.2–0.7 % |
| frequency dependence `1/C` linear in f² (series lead inductance) | yes; C(5 GHz)/C(DC) = 1.15–1.20 |
| short circuit is inductive (Im(−Y21) < 0) | yes |
| run length: C at 4000 vs 16000 steps (optimised design) | 1.3e-4 |
| grid refinement of the optimised design, h = 50 → 25 µm | 173 → 161 fF (−7 %) |
| Lean ↔ solver differential test, 944 cases | Yee step 2850/2850, CPML step 6840/6840, edge σ 1820/1820 bit-identical; all ≤ 3e-15 |
| planted transcription bugs caught | 9/9; 2 of them pass every numerical test |

## 3. Gradients: discrete or continuous adjoint?
Two methods were implemented and compared:
- **Exact discrete adjoint:** reverse mode through the checkpointed time loop (Lean `fdtd_exact_adjoint`).
- **Frequency-domain ("continuous") adjoint via reciprocity:** the adjoint field of a port impedance is the
  forward field of the other port (Lean `inv_entry_hasDerivAt`), so `dC/dσₑ ∝ Ê₁ₑ·Ê₂ₑ` from the two forward
  runs. No adjoint solve is needed.

Full grid, 16,000 design variables, grey design (β = 4), errors vs central finite differences
(`results/gradient_study.json`, `gradient_exact_vs_recip.png`):

| steps N | forward | exact: time / GPU mem / error | reciprocity: time / mem / error |
|---|---|---|---|
| 2000 | 0.45 s | 2.8 s / 1.1 GB / 1e-8 | 0.40 s / 0.05 GB / 10 % |
| 4000 | 0.74 s | 4.7 s / 1.15 GB / 2e-8 | 0.80 s / 0.05 GB / 0.7 % |
| 8000 | 1.47 s | 9.7 s / 1.25 GB / 2e-8 | 1.61 s / 0.05 GB / 0.03 % |

Small grid: once the run has decayed, the two agree to 2e-10 for grey designs. For near-binary copper designs
they agree only to about 1e-3, because the Crank–Nicolson modes inside metal decay over about 1e5 steps (the
`dft_recurrence` residual).

The same optimisation was run with each gradient (120 iterations, same seed). The trajectories agree to 3
digits for about 10 iterations, then drift apart (robust optimisation is chaotic: dilated-design shorts switch
the active objective). They reach the same quality (blueprint 175 vs 171 fF at iteration 90), at 2.1 s and
9.7 s per iteration.

**Conclusion.** Optimise with the reciprocity ("continuous") adjoint: it needs no adjoint run, costs 1.1× a
forward run, uses 20× less memory, and is accurate to < 1 % at the optimisation run length. Certify with the
exact discrete adjoint, which is what `sim.gradients()` returns and what `simulate check` Taylor-tests
(4.4e-10). The continuous adjoint's error is exactly the DFT-truncation term (proved), so it cannot hide a
modelling error. It is only limited by how well the run has decayed.

## 4. Optimisation results
| run | continuation | blueprint C @ 5 GHz | eroded / dilated | metal | notes |
|---|---|---|---|---|---|
| `opt_r3` (seed 0) | β doubling every 40 its from it 60, move 0.1, 300 its | 116.8 fF | 114 / 384 | 34 % | meander-gap capacitor, Q 75 |
| `opt_seed1` (seed 1) | same | 128.5 fF | 91 / short | 34 % | |
| **`opt_slow` (seed 0)** | β doubling every 60 its from it 100, move 0.2, 400 its | **175.3 fF** | 153 / 488 | 34 % | wrapped-plate capacitor, 62 floating cells |

Best design (`opt_slow`): **C = 175 fF at 5 GHz** (140 fF electrostatic: the via inductance accounts for the
+25 %). G = 43 µS, C11 = 389 fF, C22 = 170 fF, no short. The h/2 refinement gives 161 fF. Animation:
`opt_slow/optimisation.gif` (400 frames). The first run's animation is `opt_r3/optimisation.gif`.

**Comparison with conventional designs, run through the same solver and the same robust pipeline:**

| design | metal | C blueprint | C eroded (the robust objective) |
|---|---|---|---|
| parallel plates, 150 µm gap | 93 % | 82 fF | 45 fF |
| interdigitated comb, 150 µm fingers/gaps | 49 % | 587 fF | 290 fF |
| interdigitated comb, 150 µm, 70 % height | 34 % | 433 fF | 188 fF |
| stacked horizontal plates (sandwich), 100 µm plates, 150 µm gap | 37 % | 346 fF | 27 fF |
| stacked plates (MLCC-like), 3 × 50 µm plates, 150 µm gaps* | 28 % | 701 fF | 0 |
| stacked plates, 4 × 50 µm plates, 100 µm gaps* | 37 % | 2158 fF (near series resonance) | 0 |
| comb, 100 µm fingers/gaps, 70 % height* | 32 % | 1057 fF | 6 fF |
| **topology optimised (`opt_slow`)** | 34 % | 175 fF | 153 fF |

\* breaks the ≈150 µm minimum feature size that the robust formulation enforces: erosion removes the
plates, so the "eroded" score is ~0. These designs were evaluated with the same `evaluate` as `analysis.py`
(the one-off script is not included).

**This is an honest negative result.** At equal volume, a hand-designed comb beats the optimised design by
about 20 % on the robust objective the optimiser maximised, and by 2.5× on the blueprint. Starting from random
noise, gradient-based topology optimisation found local optima: meanders and wrapped plates rather than
fine combs. The spread is large (117–175 fF across seed and continuation). The gradients are not the problem:
they are verified to 1e-8. The problem is the non-convex landscape: a long, thin, regularly spaced gap is hard
to reach by local moves.

### 4b. True 3-D cube (2 mm, 40³ = 64,000 design cells, 1 GHz)
Run `opt_cube`: random-noise start, the same robust formulation, 16,000 steps (1 GHz needs a longer ring-down),
400 MMA iterations at 8.2 s each. Live GIF: `opt_cube/optimisation.gif`. Analysis: `opt_cube/analysis.json`.

| design (≈ 35 % metal) | C @ 1 GHz | C electrostatic (independent solver) | over-etched copy |
|---|---|---|---|
| topology optimised (`opt_cube`) | **373 fF** | 343 fF | 243 fF |
| stacked plates, 7 × 150 µm, 150 µm gaps | 1264 fF | 1217 fF | 673 fF |
| interdigitated comb, 150 µm, 75 % height | 1218 fF | 1198 fF | 677 fF |

The extra dimension did not produce winding or 3-D interlocking shapes. The result (mid-height slices in
`opt_cube/topology_birth.png`) is a single-gap parallel-plate capacitor folded into an S: two thin walls face
each other across one 150 µm gap in the middle of the box, each fed from its terminal plate by strips along
the outer faces. The 3-D view shows those outer skins, which look like solid blocks; the inside is mostly air.
It is 3.4× below the standard designs. The topology is set during the
grey phase (the first ~100 iterations); each sharpening step only lowers C (the design went 727 → 378 fF).
The cause is the same as in the flat box: a noise start plus local moves cannot open many thin parallel gaps.
The robust formulation is part of the problem: from a good start it collapses (see LEARNINGS.md).

### 4c. Starting from the textbook stack (cube, 1 GHz) – with leak/short protection
The robust (eroded/dilated) formulation destroys good starting designs, and geometric length-scale
constraints alone let the plates creep into a grey-bridged short (`opt_cube_stack_leaky`: thresholded design
SHORTED, Q ≈ 0.5). The final formulation is: maximise C of the design, subject to metal ≤ 36 %, Zhou
minimum-width/gap constraints, Q = ωC/G ≥ 50 (linear in Y₂₁), and DC insulation between the terminals
(G_DC ≤ 1e-4 S). Run `opt_cube_stack`, 200 iterations. Strict verification (`verify_design.py`): design
thresholded at ρ = 0.5.

| (thresholded copper/air) | C full-wave | C electrostatic | shorted | gaps < 150 µm (share of facing surface) |
|---|---|---|---|---|
| textbook stack, 7 plates | 1264 fF | 1217 fF | no | 0 % |
| **optimised from the stack** | **1626 fF** (1591 at 2× steps) | **1530 fF (+26 %)** | no | 22 % (50–100 µm) |

The topology is kept (7 interleaved plates), with plates reshaped and extended. Part of the gain comes from
local gap narrowing that the mean-square length-scale constraint tolerates. A strict minimum gap (DC
insulation of the dilated design) is the next step.

### 4d. Starting from air, with floating-metal pruning (cube, 1 GHz): failed
Run `opt_cube_air`: all-air start; a temporary dielectric bump (ε up to 10 for grey cells) to get non-zero
gradients; the 4c formulation (Q ≥ 50, DC insulation, Zhou length scales); after every MMA step metal not
connected to either terminal is removed. The pruning worked: 4.7k floating cells removed at its 4–8, none after.
The design did not:
| iteration (β) | C reported during the run | thresholded copper, full-wave | shorted |
|---|---|---|---|
| 100 (2) | 156 fF | 13.4 fF | no |
| 158 (4) | 162 fF | 13.2 fF | no |
| 188 (8) | 57 fF | 34.8 fF | no |
| 299 (32) | −32,700 fF | inductive | **yes** |
The grey-phase C was almost all dielectric bump, not copper. At the β = 8 step the length-scale constraints
switched on with large violations. While the design regrew, MMA stepped through the DC-insulation constraint in
one iteration and never recovered. Snapshots: `opt_cube_air/verification_snapshots.json`.

## 5. Limitations
- Copper is modelled as conductivity on 50 µm cells (skin depth 0.9 µm, unresolved). C is reliable. Q depends
  on residual grey cells after projection and is not a physical conductor-loss prediction: the binary design
  gives Q > 1e4.
- Staircase geometry. Minimum gaps are 2–3 cells (100–150 µm), with about 7 % discretisation error on C.
- The minimum gap is enforced only in the robust (eroded/dilated) sense. A few floating metal cells remain in
  `opt_slow` (62 of about 5,400).
- Air dielectric only in the capacitor (the solver supports dielectrics, §8); shielded package; the via
  inductance is part of the reported two-port C.

## 6. Mutation study (why the Lean differential test matters)
| planted bug | numerical tests | differential test |
|---|---|---|
| wrong neighbour in the 4-cell edge average | **all pass** | caught |
| de-embedding without cos(ωdt/2) | **all pass** | caught |
| b = σ·dt instead of σ·dt/2 | 4 fail | caught |
| swapped padded-curl terms | 7 fail | caught |
| source DFT at integer times | 2 fail | caught |
| projection normalisation | 1 fails | caught |
| CPML coefficient `c` sign | 2 fail (line, power balance) | caught |
| CPML memory weights `b`, `c` swapped | 2 fail (line, power balance) | caught |
| FIT factors y/z swapped | 3 fail (cavity, line, power balance) | caught |

## 7. Next steps
- To beat the comb: multi-start or a comb-like initial design (the user asked for noise starts), slower
  continuation (it helped by 50 %), and a proper bound formulation (max z s.t. z ≤ C_e, z ≤ C_d) in place of
  the KS min. The KS min gives |dC| ≈ 1e4 spikes whenever the dilated design shorts.
- Inductors: `fdtd.py` and the reciprocity adjoint are reused unchanged. The objective becomes Im(Z_series)/ω,
  where a connected path is now required.

## 8. Validation: the Sheen et al. (1990) microstrip low-pass filter

**Why this case.** It is the classic measured FDTD benchmark: a 20.32 × 2.54 mm low-impedance section fed by
two 2.41 mm lines on RT/duroid (εr = 2.2, h = 0.794 mm), with measured |S21| from 0 to 20 GHz. Running it
required three solver extensions, all now in `fdtd.py`, proved in `proofs/FDTD.lean` (PROOF.md §9b) and
covered by the differential test:
1. dielectrics and non-cubic cells (finite-integration factors `A/L`);
2. zero-thickness PEC strips (`pec_sheet`);
3. a convolutional PML (`CPML`, `step_cpml`) on five faces, with the ground plane as the sixth.

**Set-up (`microstrip.py`).** The solver runs on Sheen's own grid, Δx, Δy, Δz = 0.4064, 0.4233, 0.265 mm,
with a 3-cell substrate. The domain is 90 × 96 × 25 cells (216k), with 10 CPML cells, the substrate continued
into the PML, and the feed lines running straight into it (matched). A soft current sheet under the port-1
line launches a Gaussian-derivative pulse (τ = 15 ps). Each run takes 6000 steps of 0.62 ps, 4.5 s on an
RTX 4070 Ti. The S-parameters come from the two-run method of Sheen et al.: in the same batch, a straight
line gives the incident wave, so `S11 = (V1 − V_inc)/V_inc` and `|S21| = |V2|/|V_inc|` at the port planes.

**Data.** Sheen's paper is not freely available. Sheen's measured and FDTD |S21| curves are taken from the
vector polylines in Fig. 2 of Hussein & Spencer, SLAC-PUB-10267 (2004). These are exact PDF coordinates,
extracted by `data/extract_sheen_lpf.py`, but they are a coarse re-trace of Sheen's figure: 9 and 11
vertices. See `data/SOURCES.md` for the uncertainties and for how the tolerances were fixed.

**Result.** The figure is `validation_lowpass.png`, the curve `lowpass_sparams.csv`, and the table is in the
README and in `VALIDATION.json`.
- **Agrees with the measurement** on the pass-band levels (0.4 and 0.08 dB), the mean stop-band rejection
  (0.4 dB), and the rising edge of the first stop band (0.07 GHz). The first measured notch is at 6.78 GHz;
  ours is at 6.85 GHz.
- **Disagrees beyond the stated tolerance** on the falling edge of the first stop band (+0.50 GHz against
  ±0.3) and the edge of the second stop band (+1.2 GHz against ±0.5). It is also 0.6–0.7 GHz above Sheen's own
  FDTD trace on both first-band edges.

**What the disagreement is not.** Four checks rule out solver-side causes:
- Grid: refining every cell by 2 (1.1M cells, 12000 steps) moves the edges by +0.06/+0.10 GHz, away from the
  measurement.
- Boundaries: 25 instead of 10 air cells around the circuit, 30 instead of 12 above it, and 16 instead of
  10 PML cells leave the edges unchanged to 3 decimals.
- Run length: 6000 and 12000 steps agree to < 0.05 dB (0.1 dB in the −45 dB notch).
- Power balance: `|S11|² + |S21|² = 1` within 1 % below 4.5 GHz. It falls to 0.66 at 16.5 GHz, which is
  radiation from the resonant open stubs; it is the same with the larger domain.

An independent modern FDTD of the same grid and geometry (the IntechOpen Julia chapter in `data/SOURCES.md`,
with ADE-PML and 50 Ω ports) shows the same curve as ours. Its S21 notches are near 7.0 and 8.3 GHz and its
S11 minima at 5.0, 11.0 and 15.5 GHz; ours are at 6.85 and 8.0 GHz, and 4.95, 10.8 and 15.1 GHz.

**Set-up audit (after the first comparison).** Sheen's own FDTD trace sat 0.6–0.7 GHz from ours, which
pointed to a set-up difference rather than physics, so every input was re-checked:

1. **Dimensions.** The grid matches three independent sources:
   - SLAC Fig. 1 (Sheen's drawing): 20.32 × 2.54 mm section, 2.413 mm feeds, 5.65 mm offsets.
   - The geometry of Elsherbeni & Demir's book example (§6.2), as scripted in the open-source
     `roseengineering/rffdtd` `examples/lowpass.py`: section 1.000–21.320 × 8.466–11.006 mm, feeds
     6.650–9.063 mm and 13.257–15.670 mm, i.e. 5.65 mm from each section end and 8.466 mm = 20 Δy long.
   - The IntechOpen coordinates.

   On Sheen's grid this is a section of 50 Δx × 6 Δy, feeds 6 Δx wide and 14 Δx from each end, and
   3 Δz of substrate, which is our layout. There is no Δx/Δy swap: 20.32 mm = 50 Δx exactly, but 48.0 Δy
   would leave the 2.54 and 2.413 mm widths non-integer. Sanity check: an open stub from the section end to
   the feed centre is 17 Δx = 6.9 mm. With εeff ≈ 1.89, c/(4L√εeff) = 7.9 GHz, or about 7.5 GHz with the
   open-end extension, which brackets our notches at 6.85 and 8.0 GHz. The non-cubic FIT factors of all three
   E polarisations were checked separately: TE cavity modes polarised in x, y and z agree with the discrete
   dispersion relation to 2e-15.
2. **Reference planes and de-embedding.** Moving both probes 5 or 8 cells away from the circuit changes the
   edges by ≤ 0.006 GHz and the null by 0.02 GHz. |S21| needs no phase de-embedding on matched lossless lines,
   and the measured line attenuation over 30 cells is 3e-4.
3. **Excitation.** Moving the current sheet 4 or 14 cells from the port plane, or shortening the pulse from
   15 to 8 ps, changes the edges by ≤ 0.006 GHz. The strips are zero-thickness PEC on the node plane at the
   top of a 3-cell substrate, with 4-cell εr averaging on the interface edges: the standard Yee treatment
   (Sheen's text was not available to compare it with).
4. **The IntechOpen comparison is not the identical geometry.** Its substrate ends at the section ends (a
   20.3 × 19.5 mm board). Running ours with the substrate cut at the section ends moves the null from 7.98
   to 8.24 GHz and the falling edge from 5.91 to 6.06 GHz, which matches IntechOpen's ≈ 8.3 GHz null. A board
   2.5 cells wider is indistinguishable from an infinite one (7.98 → 8.00 GHz).
5. **Independent solvers on the same (infinite-board) geometry.** The openEMS reference record of this
   filter (a mesh-refinement ladder, values quoted in the public rfx PR #1251; `informational` in
   `VALIDATION.json`) gives: null 7.99 / 8.02 / 8.04 GHz, −3 dB corner 5.54 / 5.56 / 5.57 GHz, 1–4 GHz
   pass-band mean −0.81 / −0.79 / −0.77 dB. The Palace FEM null is 8.05 GHz. Ours: 8.00 GHz, 5.48 GHz and
   −0.76 dB, i.e. within 0.5 %, 1.7 % and 0.01 dB of the finest openEMS rung.

**Conclusion of the audit.** No set-up error was found. Our solver, openEMS (FDTD) and Palace (FEM) agree
within ≈ 1 % on this geometry, and all three put the main null near 8.0 GHz. Sheen's 1990 FDTD, as re-traced
in SLAC-PUB-10267, puts its deepest point at 7.3 GHz, and the measured trace puts its notches at 6.8 and
7.7 GHz. The remaining disagreement is with the 1990 curves as publicly available (a coarse re-trace, 9 and
11 vertices), not between solvers. Possible reasons, none of which can be settled without Sheen's paper or
thesis:
- the re-trace itself (the falling edge is a single straight segment from −0.4 to −37.8 dB);
- differences between the fabricated board and the drawing;
- Sheen's own statement that their grid misplaces the ports.

The tolerances and the failing cases are unchanged.

**Other validation cases.**
- The feed line's εeff is 1.909 against 1.881 from Hammerstad–Jensen (1.5 %; tolerance 2 %). Dispersion makes
  εeff rise with frequency, as expected.
- A dielectric PEC cavity on non-cubic cells resonates exactly at the Yee discrete-dispersion frequency
  (2e-15), which is 0.29 % below the continuum value.
