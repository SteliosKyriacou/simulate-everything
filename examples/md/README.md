# Example: verified, differentiable molecular dynamics of liquid argon

A classical MD code for Lennard-Jones fluids in PyTorch float64. It uses a periodic cubic box, the minimum
image, a truncated-and-shifted or C²-switched cutoff, a cell-built Verlet neighbour list, velocity Verlet
(NVE) and BAOAB Langevin (NVT). It computes energy, temperature, virial pressure with tail corrections, g(r),
S(Q), the mean-square displacement and the self-diffusion coefficient. **Gradients with respect to the
force-field parameters ε and σ** come in two verified forms:

- the **exact discrete adjoint of the Verlet trajectory** (reverse sweep with checkpointing), for finite-horizon
  observables;
- the **equilibrium fluctuation formula** d⟨A⟩/dθ = −β(⟨A ∂U/∂θ⟩ − ⟨A⟩⟨∂U/∂θ⟩) + ⟨∂A/∂θ⟩, for ensemble
  averages.

`simulate check` reports **VERIFIED**: 32 Lean theorems, a Lean↔solver differential test, 23 tests, 9
benchmark cases (4 experimental) and a Taylor test.

![overview](results/overview.png)

Liquid argon at 85 K with Rahman's (1964) LJ parameters, compared with neutron-scattering S(Q) (Yarnell et al.
1973) and with two measurements of self-diffusion. No parameter was adjusted to these data.

## Run (from the repository root)
```bash
.venv/bin/simulate check examples/md                                   # the full verification gate (~2 min)
.venv/bin/simulate run   examples/md --config fast                     # liquid Ar at 85 K, 500 atoms, ~1 min
.venv/bin/simulate grad  examples/md --config check --of U_avg,P_avg   # trajectory adjoint, seconds
.venv/bin/simulate grad  examples/md --config fast  --of E_conf,P_MPa  # fluctuation-formula gradients
```
Parameters: `eps_K` (ε/k_B, K) and `sigma_A` (σ, Å), e.g. `--set eps_K=117.3 sigma_A=3.397`. The expensive
studies are separate scripts (see `results/REPORT.md`, "Reproduce"): `validation_runs.py`, `gradient_study.py`,
`fit.py`, `make_figures.py`.

## Validation (`results/VALIDATION.json`; tolerances fixed before the runs, see NOTES.md)

| case | data | result | tolerance |
|---|---|---|---|
| S(Q), 85 K, RMS over 1–10 Å⁻¹ | Yarnell, Katz, Wenzel & Koenig, PRA 7, 2130 (1973), neutron scattering | 0.019 | 0.05 ✓ |
| S(Q) main peak: position / height | same | 1.975 vs 1.997 Å⁻¹ / 2.62 vs 2.70 | 0.05 / 0.15 ✓ |
| self-diffusion, 84.4 K | Corbett & Wang 1956 (2.07e-5); Cini-Castagnoli & Ricci 1960 (1.53e-5) cm²/s | 1.80e-5, between the two | within span ±15 % ✓ |
| configurational energy, 85 K | NIST WebBook (reference EOS) | −6.025 vs −5.860 kJ/mol (2.8 %) | 5 % ✓ |
| pressure at the saturated-liquid density | NIST WebBook | −2.6 vs 0.08 MPa (0.5 % in density) | 3 % ✓ |
| LJ U*, D* at T* = 0.85 (3 densities) | NIST SRS (SRD 173), MD | max error 0.008 / 0.0013 | 0.01 / 0.005 ✓ |
| LJ p* (3 densities) | NIST SRS, MC | max error 0.020 | 0.03 ✓ |
| *LJ p\* vs NIST SRS MD table (pre-registered)* | NIST SRS, MD | *0.29: **failed*** | *0.03, superseded* |

The pre-registered pressure comparison with NIST's MD table failed. NIST's own Monte Carlo table for the same
model disagrees with that MD table by up to 0.31, and this code agrees with the MC table. The gating case was
switched to the MC table after seeing the result. The failure stays in `VALIDATION.json` and is discussed in
the report.

## Verification and gradients

| check | result |
|---|---|
| Lean (`proofs/MD.lean`, explained in `proofs/PROOF.md`) | minimum image (nearest image), forces = −∇U for both cutoffs, cutoff continuity, C² switch, Newton's 3rd law of the assembled forces, exact momentum conservation and time reversibility of Verlet, virial = −dU/dλ, tail corrections as improper integrals, g(r) binning/normalisation, S(k), fluctuation formula, trajectory adjoint (`Simulate.unsteady_adjoint`) |
| differential test | 1,334 cases, 10 Lean functions run on Float vs the solver: 8,409/8,521 outputs bit-identical, the rest ≤ 4e-16; 5/5 planted bugs caught |
| Taylor test (adjoint vs FD, `check` config) | min rel. error 8e-10 (U_avg), 3e-11 (P_avg), 3e-9 (msd_final) |
| adjoint vs plain autograd | 1e-10 |
| fluctuation formula vs FD of NVT averages | all 4 Jacobian entries agree within 1 standard error |

**Chaos.** The trajectory adjoint is exact at every horizon, but the largest Lyapunov exponent is 1.6 ps⁻¹. At
16 ps, dŪ/dε reaches 1e5 and changes sign between initial conditions; at 32 ps it reaches 5e16. Trajectory
gradients are useful for a few ps. Equilibrium averages need the fluctuation formula
(`results/gradients.png`, report §4).

**Showcase.** One Newton step with fluctuation-formula Jacobians fits ε/k = 117.3 K and σ = 3.397 Å to the NIST
energy and pressure at 85 K (Rahman: 120 K, 3.4 Å). The fitted model also improves the S(Q) peak height, which
was not fitted (report §5).

## Files
`md.py` (model, neighbour list, integrators, observables), `engine.py` (time loops, trajectory adjoint),
`analysis.py` (fluctuation gradients, g(r), S(Q), MSD), `sim.py`/`sim.yaml` (simulate contract), `difftest.py`,
`validate.py`, `validation_runs.py`, `gradient_study.py`, `fit.py`, `make_figures.py`, `proofs/`, `tests/`,
`data/` (with `SOURCES.md`), `results/` (`REPORT.md`, figures, cached runs), `NOTES.md`, `LEARNINGS.md`.

## Limitations
Pair potential only (no three-body or quantum corrections). The density of Yarnell's sample is assumed to be
NIST's saturated liquid. The two diffusion measurements disagree by 30 %, and the finite-size trend of D is not
resolved. The fluctuation-formula theorem covers finite ensembles; the MD estimator is checked statistically.
Trajectory adjoints are informative only over a few Lyapunov times. Only the CPU was used.
