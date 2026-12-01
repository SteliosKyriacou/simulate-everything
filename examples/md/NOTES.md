# md-lj: design notes

Headless build. Every assumption and choice is recorded here.

## Model and units
- Lennard-Jones pair potential. Internal units: Å, ps, g/mol (amu), kJ/mol, K. A force in kJ/mol/Å divided
  by a mass in amu gives an acceleration in units of `ACC` = 100 Å/ps².
- User parameters: `eps_K` = ε/k_B (K) and `sigma_A` = σ (Å). The default is Rahman's (1964) argon,
  ε/k = 120 K and σ = 3.4 Å (the classic first MD of liquid argon). The values are as quoted in a public summary
  of Rahman's paper (see `data/SOURCES.md`); they are used as given and are not fitted.
- Cutoffs (`rs` in the config):
  - `rs = None`: **truncated and shifted** energy, truncated forces. This is the physical model (the NIST SRS
    and Rahman both use truncated forces). Energy is continuous at r_c (Lean `pairLJ_continuousAt_cutoff`), but
    the force jumps there.
  - `rs < rc`: LJ times a **C² quintic switch** in r² between r_s and r_c (Lean `switch_*`, `pairSw_force`).
    Trajectories are then C² in the parameters. This is used for the `check` config: with the shifted model, a
    pair crossing r_c makes the trajectory only piecewise smooth in (ε, σ). Central finite differences at the
    Taylor-test step sizes (relative 1e-2..1e-5) then straddle those kinks and disagree with the exact
    adjoint, while they agree at h = 1e-8 (measured: 200 steps, dU/dσ adjoint −55356.11 vs FD(1e-8)
    −55356.11 vs FD(1e-6) −52915).
  - `rc` is an absolute length (Å), independent of σ. With rc = κσ, the per-sample derivative of the
    *truncated* energy would miss a boundary (delta) term of about 2 % in the fluctuation formula.
- Positions are kept **unwrapped** (for the MSD); only separations use the minimum image
  `d − L⌊d/L + 1/2⌋`. Floor is used rather than `round`, because torch rounds half to even while Lean's
  `Float.round` rounds half away from zero.
- Neighbour list: Verlet list with a 1 Å skin, built with a cell list (brute force when fewer than 3 cells fit
  per direction). Pairs are sorted by (i, j), and the list is rebuilt when an atom has moved more than skin/2.
  The adjoint also forces a rebuild at every checkpoint, so recomputing from a checkpoint reproduces the forward
  run bit for bit.
- Integrators: velocity Verlet (NVE); BAOAB Langevin (NVT) for equilibration and canonical sampling;
  velocity rescaling only to set the NVE temperature before NVE production.
- Observables: E_conf is the truncated (unshifted) LJ energy plus the standard tail correction. P is the virial
  pressure with the tail correction (`ρkT + W/3V + p_tail` in NVT). g(r) uses all pairs and N(N−1)/2
  normalisation. S(Q) = ⟨|ρ_k|²⟩/N on k = 2πn/L, averaged in shells of width 0.05 Å⁻¹, with at most 60 random
  vectors per shell (fixed seed). D comes from a linear fit of the MSD (multiple time origins, COM removed)
  over 2–10 ps.

## Gradients
1. **Trajectory adjoint** (`engine.nve_adjoint`). The augmented state is (x, v, F, θ). One VJP of the step map
   (x, v, F, θ) → (x', v', F'(x', θ)) per step, run backward; the θ-adjoint accumulates the gradient. The
   initial F(x₀, θ) contributes at the end. The forward run is checkpointed every `ckpt` steps and each
   segment is recomputed in reverse. Memory is O(ckpt + n/ckpt) states; cost is about 3 forward runs. Lean:
   `trajectory_adjoint` (an instance of `Simulate.unsteady_adjoint`). Tests: agrees with plain autograd
   through the loop to 1e-12, and with central FD.
   The equilibrated start of the `check`/`adjoint` configs is generated with the reference parameters, so it
   does not depend on θ.
2. **Fluctuation formula** (`analysis.fluct_grad_np`, `md.fluctuation_gradient`, exact finite-ensemble
   version `md.boltzmann_average_grad`). This is NVT (Langevin samples the canonical ensemble). Per frame,
   autograd gives ∂U/∂θ and ∂A/∂θ (A = E_conf, P). The tail corrections are analytic in θ and enter ∂A/∂θ.
   Lean: `fluct_formula`, `boltz_shift`, `fluctGrad_correct`.
3. Chaos: a trajectory adjoint is exact for the discrete map, but its norm grows like e^{λt} (λ is the
   largest Lyapunov exponent). So beyond a few ps it is the gradient of one chaotic realisation, not of the
   ensemble average. Evidence is in `results/REPORT.md` §4 (`gradient_study.py`).

## Validation plan (written before any validation run; tolerances in validate.py)
Model: LJ with ε/k = 120 K and σ = 3.4 Å (Rahman), truncated and shifted at 3σ = 10.2 Å, with tail
corrections. No parameter is adjusted to the data.

| case | data | metric | tolerance | why |
|---|---|---|---|---|
| S(Q) 85 K | Yarnell et al. 1973 (neutron) | RMS over 1–10 Å⁻¹ | 0.05 | exp. ±0.01, MD noise ~0.01, pair-potential limits |
| S(Q) peak position | same | abs. error | 0.05 Å⁻¹ | table spacing 0.029 + MD shell width 0.05 |
| S(Q) peak height | same | abs. error | 0.15 | ~5 %: peak height is the most model-sensitive feature |
| D near 84.4 K | Corbett & Wang 1956; Cini-Castagnoli & Ricci 1960 | relative distance outside the measured span | 0.15 | the two measurements disagree by 30 %; allow 15 % for the LJ model |
| E_conf 85 K | NIST WebBook EOS | relative | 5 % | effective pair potential, no 3-body/quantum terms |
| P at ρ_sat(85 K) | NIST WebBook EOS | abs/K_T | 3 % in density | K_T ≈ 0.5 GPa: 15 MPa |
| NIST SRS LJ (U*, p*, D*) | SRD 173 MD table | max abs error over 3 densities | 0.01, 0.03, 0.005 | ~3× combined statistical errors + T mismatch |

State points: Yarnell's measurement at 85 K. The abstract gives no density, so the NIST saturated-liquid
density at 85 K (35.284 mol/L = 0.021249 Å⁻³) is assumed. The Dissolve example that ships these data uses
0.0213 Å⁻³. For D, the two measurements were at 84.31 and 84.56 K under roughly 0.9 bar, so the
saturated-liquid density at 84.4 K is used. Finite-size effects: D is extrapolated linearly in 1/L from
N = 864, 2048 and 4000. The Yeh–Hummer correction with the NIST viscosity is reported as a cross-check.

### Outcome and the one deviation from the plan
Every pre-registered case passed except **p\* against the NIST SRS MD table** (errors 0.032, 0.036, 0.29; tolerance
0.03). It is not hidden: it stays in `results/VALIDATION.json` under `superseded`. NIST's own NVT Monte Carlo
table for the same model (same N, cutoff and tail correction) differs from the NIST MD table by 0.02 at
ρ* = 0.776, 0.016 at 0.86 and 0.31 at 0.90. This solver agrees with the MC table within 0.02 at all three
densities, with the same, unchanged tolerance. After seeing the result, the gating pressure case was switched
to the MC table (quadratic interpolation at ρ* = 0.84). This decision was made post hoc and is reported as such
in REPORT.md and the README. U* and D* are still compared with the MD table as planned, and both pass.

## Open issues / not done
- No electrostatics, no many-body terms, classical nuclei (quantum effects in argon at 85 K are about 1 %).
- NVT runs use Langevin dynamics. Dynamical properties (D) come from NVE runs only.
- Device-agnostic code (tensors follow their inputs), but only the CPU was used and tested (the GPU was shared).
  `index_add` is non-deterministic on the GPU, so the bit-for-bit checkpoint recomputation needs the CPU.
