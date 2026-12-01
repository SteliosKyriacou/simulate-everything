# Design notes: fdtd (general Yee FDTD solver; showcase: capacitor topology optimisation)

## Problem (agreed with the user, 2026-11-27)
- Two-port capacitor. Port 1 and port 2 are 50 Ω lumped ports to ground (the bottom wall of a PEC shield
  box). Each feeds one terminal through a 1-cell via. f0 = 5 GHz.
- Design box 2 × 2 × 0.5 mm (40 × 40 × 10 cells of 50 µm). Every cell is air or copper (σ = 5.8e7 S/m).
  The background is air only.
- Objective: maximise the series capacitance C = Im(−Y21)/ω at f0. Constraint: metal volume ≤ 35 %. A minimum
  gap is imposed through the robust (eroded/dilated) formulation.
- The objective does not need an explicit "no short" constraint. A design that connects the terminals is
  inductive (Im(−Y21) < 0, `test_short_is_inductive`), so maximising C rules shorts out.
- Then: inductors (same solver, different objective).

## Geometry and layout (`capacitor.py`)
- x: [5 air][terminal-1 plate, 1 cell][design 40][terminal-2 plate, 1 cell][5 air] → 52 cells.
  y: [5][40][5] = 50. z: [4: port edge + via][10 design][5] = 19. In total 49,400 cells and 6 field arrays,
  with both port excitations batched on the GPU.
- The terminal plates cover the full y–z face of the design box. They and the vias are fixed copper cells.
- Port = the z-edge between the ground wall and the bottom corner of the via cell (classic FDTD lumped port).
  The vias add about 0.1 nH, which shows up as a 5 GHz vs DC difference in C (`test_frequency_dependence`):
  this is real physics of the package as seen from the ports.

## Discretisation decisions
1. **FDTD, not FDFD.** At 5 GHz on a mm-scale part the curl–curl FDFD operator is badly conditioned (low-frequency
   breakdown; metal contrast σ/(ωε₀) ≈ 2e8). It needs a sparse direct solver, and there is none on the GPU here
   (torch is built without cuDSS). FDTD is explicit and GPU-native, and with exact z-domain post-processing it
   gives exactly the FDFD answer (`dft_recurrence`, `test_frequency_response_equals_fdfd`).
2. **Crank–Nicolson conduction term** (the Taflove lossy update). It is rational, so it is Lean-executable and
   A-stable for every σ: copper with σ·dt ≈ 6e5 works. Exponential time differencing was rejected: it needs
   `exp` in the update, and the CN form is what the Lean energy proof covers. The pitfall: CN metal cells
   have Ca ≈ −1, a slowly decaying Nyquist mode inside metal. It is harmless for the DFT at f0, but it sets the
   floor of the reciprocity-adjoint truncation error for grey metal (see LEARNINGS).
3. **Edge conductivity = arithmetic mean of the 4 adjacent cells** (the FIT choice, exact for current along the
   edge). Consequence: cells touching only along an edge are in electrical contact. Connectivity analysis
   therefore uses 18-connectivity (face + edge).
4. **Excitation:** a Gaussian derivative (τ = 15 ps, no DC content). It reaches up to about 30 GHz, and the box
   cavity modes (> 80 GHz) are not excited. 4000 steps (380 ps): on the optimised design C has converged to 1.3e-4
   relative and Q to about 1 % (vs 16000 steps); the port-voltage tail is about 7e-4 of its peak.
5. **Ports and de-embedding:** a Norton source in parallel with R on the port edge. Z_L = V̂/Î_N is exactly
   (M⁻¹)_pp of the z-domain operator. The device admittance is Y = Z_L⁻¹ − cos(ωdt/2)·diag(1/R) (Woodbury),
   and C = Im(−Y21)/ω̃ with ω̃ = 2 sin(ωdt/2)/dt (the discrete-consistent frequency; it differs from ω by 1e-6).

## Design parameterisation
- x ∈ [0,1] per design cell → cone density filter (r = 3 cells, renormalised at the box walls) → tanh
  projection (β continuation 1 → 32; η = 0.5 blueprint, 0.7 eroded, 0.3 dilated).
- **Conductivity interpolation:** σ = σ_void + ρ·(σ_floor·(σ_metal/σ_floor)^ρ − σ_void), with σ_floor = 1e-4 S/m.
  A log scale is necessary because the electrically relevant range runs from σ ≈ ωε₀ (0.28 S/m) to
  σ ≈ 2/(ωμ₀h²) (2e4 S/m: skin depth < cell). With σ_floor = 1e-4 that transition sits at ρ ≈ 0.3–0.7, so
  intermediate densities cost volume without giving the full benefit, which pushes the design towards 0/1.
  The ρ-blend makes ρ = 0 exactly lossless air.
- Rejected: power law σ_metal·ρᵖ. Already at ρ = 0.1 it gives 5.8e4 S/m (metal), so grey cells are free metal.
  Its gradients are tiny in the bulk, and the reciprocity adjoint is 0.4–2 % off there because of the slow
  CN Nyquist modes.
- **Minimum gap:** robust formulation, objective KS-soft-min(C_eroded, C_dilated) with k = 30 on C/100 fF. The
  dilated design must not short, which keeps blueprint gaps ≥ 2–3 cells (100–150 µm). Without it, the
  optimiser converged to 1-cell (50 µm, mesh-dependent) snaking gaps on a test grid.
- Volume constraint on the blueprint (η = 0.5). The optimiser: MMA (Svanberg 1987) for one constraint, with an
  exact dual by bisection and move limit 0.1.

## Gradients: discrete vs continuous adjoint (the question the user asked)
- **Exact discrete adjoint:** reverse mode through the checkpointed time loop (`grad_exact`), exact for the
  objective as computed (truncated DFT). It agrees with FD to 3e-10. Cost on the full grid: about 4.6× an
  iteration with the reciprocity adjoint, and about 10 GB of GPU memory (checkpoints every 200 steps).
- **Continuous / frequency-domain adjoint via reciprocity:** the adjoint problem of a port impedance is the
  forward problem excited at the other port (`inv_entry_hasDerivAt`), so the gradient density is
  −c·Ê₁·Ê₂/(Î₁Î₂) from the DFT fields of the two forward runs we already do. There is no adjoint run, and the
  overhead is 10–20 %. It is exact for the infinite-time response, so the mismatch with the truncated objective
  is the truncation error: 1e-6 to 1e-10.
- Decision: optimise with the reciprocity adjoint and certify with the exact one (Taylor test in
  `simulate check`). Evidence: `results/gradient_study.json`, and the 120-iteration exact-adjoint optimisation
  (`results/opt_r3_exact`), which followed the same path.

## Outcome (2026-11-27)
- Best: `results/opt_slow`: 175 fF at 5 GHz, 34 % metal. An equal-volume comb is better (REPORT §4): a local
  optimum from the noise start. The next attempt should use the bound formulation and multi-start.

## Open issues / limitations
- Skin effect is not resolved (δ_Cu = 0.9 µm ≪ 50 µm cells): metal behaves as a near-perfect conductor. C is
  reliable, but the conductor loss and hence Q are underestimated, so the reported Q is an upper bound on what
  the cell model gives. Dielectric loss is zero (air).
- Staircase (voxel) geometry, 50 µm cells. Gaps of 2–3 cells carry a discretisation error of order 10 % on C
  (see the h/2 refinement in REPORT.md).
- The minimum gap is enforced only in the robust sense (eroded/dilated), not as a hard geometric constraint.
- The shield box is close (5 cells) to the design. It raises the shunt capacitances C11 and C22 but does not
  enter Y21 directly.

## General solver extensions and validation (2026-12-01)
- **Scope.** `fdtd.py` is a general FDTD solver, and the capacitor is one application of it. The Lean file was
  renamed `proofs/FDTD.lean` (namespace `FDTD`) and the device variable `FDTD_DEVICE`.
- **Non-cubic cells by finite integration.** E holds edge voltages and H dual-edge magnetic voltages, so the
  unit-incidence curls stay unchanged: they are still exact transposes, the Lean `curl_adjoint` still applies,
  and the existing `step` stays bit-identical. Geometry enters only as `ε̃ = εA/L` and `μ̃ = A/L`. A lumped
  resistor is an edge conductance (1/R) and is not scaled. Cubic cells take the old code path unchanged.
- **PEC sheets** are edge masks (`pec_sheet`), which is what planar circuits need. Cell conductivity cannot
  represent a zero-thickness strip.
- **CPML** (κ = 1, CFS α, cubic grading, σ_max = 0.8(m+1)/Δ). It is a separate `step_cpml` with 12
  full-size memory arrays; b = c = 0 outside the PML, and that costs nothing on 200k-cell grids. Stretched
  coordinates do not depend on the material, so the substrate and the strips run straight into the PML.
  Mur was rejected because it needs separate code for every face and edge type, and it is not reflectionless
  for dispersive microstrip modes.
- **Validation case.** Sheen et al. (1990): the paper is paywalled and the MIT thesis was rate-limited. The
  measured low-pass-filter |S21| was obtainable as vector overlays in SLAC-PUB-10267, and the grid
  coordinates come from an IntechOpen reproduction. No public measured data for the patch antenna was found.
  S-parameters use Sheen's two-run method with a transparent soft current sheet, and the feed lines run into
  the CPML.
- **Outcome.** 7/11 cases pass. Two measured edge frequencies, and Sheen's own FDTD trace, are 0.5–1.2 GHz
  away (REPORT §8). The tolerances were not changed after the comparison, so the validation step of
  `simulate check` fails. The open issue is to get Sheen's thesis, then check the port and reference-plane
  positions and add the patch antenna.
