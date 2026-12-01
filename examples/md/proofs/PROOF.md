# What the Lean proof of the MD solver says, and why it matters

`MD.lean` contains 32 theorems and 7 helper lemmas about the Lennard-Jones molecular-dynamics solver in
`../md.py` and `../engine.py`. It builds on the simulate core library (`lean/Simulate/Core`) and on Mathlib, and
Lean's kernel checks every step. `simulate check` also confirms that each theorem uses only Lean's three
standard axioms (`propext`, `Classical.choice`, `Quot.sound`): there is no `sorry` and no added `axiom`.

You do not need to read Lean to follow this document. Each section states the claim in plain words, says why it
matters for a simulation, and sketches the proof.

---

## 0. What is and is not proved

```
 physics (Newton + LJ pair potential) ──► discrete model (minimum image, cutoff, Verlet, virial, g(r), S(k),
                                           fluctuation formula)  ──► solver code (Python / torch)
                                           ▲ written ONCE in Lean, generic over the number type α
                                           ├─ at ℝ:     the theorems below are PROVED about it
                                           └─ at Float: the same definitions are RUN and compared with the
                                                        solver's own functions (differential test, §9)
```

- **Proved:** properties of the *discrete model* that the code implements: the minimum image, the pair energy
  and force of both cutoff schemes, the force assembly, the velocity-Verlet step, the virial pressure, the tail
  corrections, the g(r) histogram and its normalisation, the structure factor, and the fluctuation formula. Also
  proved: the theorem that makes the trajectory-adjoint gradient the true derivative of the discrete trajectory.
- **Checked by the differential test, not proved:** that the Python code computes these same definitions.
  `simulate check` runs the Lean definitions on `Float` and compares them, bit pattern by bit pattern, with the
  solver's own functions on about 1,400 inputs (§9). Almost every output is bit-identical. The few that are
  not differ only in the order of a floating-point sum (torch reductions), by at most 6e-16 relative. Five
  planted transcription bugs are all caught.
- **Not proved:** floating-point round-off (it is measured instead: momentum is conserved to 1e-11, and Verlet
  is reversible to 1e-9 over 50 steps). Also not proved: the statistical convergence of time averages
  (block-averaged error bars), ergodicity of the thermostat, and how faithful the LJ model is to argon. That last
  question is answered by validation against experiments, not by proofs.

The Lean definitions use the solver's units implicitly; no theorem depends on them. A configuration is
`x : ℕ → ℝ³` (atom index ↦ position).

```lean
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [LT α] … [Transc α] [MDOps α]   -- ℝ or Float
def minImg (d L : α) : α := d - L * MDOps.floor (d / L + 1 / 2)
def pairLJ (r2 ε σ rc : α) : V3 α := …   -- (energy, force factor, pair virial), as the code computes them
```

`MDOps` adds `floor` and `exp`, which the core `Transc` class lacks: Mathlib's at ℝ, IEEE/libm at `Float`.

---

## 1. Minimum image (`minImg_image`, `minImg_bounds`, `minImg_nearest`, `minImg_scale`)

**Claim.** `minImg d L = d − L⌊d/L + 1/2⌋` is a periodic image of `d` (it differs from `d` by an integer
number of boxes). It lies in `[−L/2, L/2)`. It is the *nearest* image: `|minImg d L| ≤ |d − kL|` for every
integer `k`. Scaling coordinates and box by `λ > 0` scales it by `λ`.

**Why it matters.** Every interaction in a periodic system must use the closest copy of the partner atom. If the
code picked a farther image, it would silently drop interactions. The solver keeps positions unwrapped (for the
mean-square displacement), so this formula must work for any displacement, not just one inside the box.

**Proof idea.** The bounds come from `⌊y⌋ ≤ y < ⌊y⌋ + 1`, multiplied by `L > 0` (`nlinarith`). For
nearest-ness, write `d − kL = m + jL` with `j = ⌊·⌋ − k ∈ ℤ` and split on `j < 0`, `j = 0`, `j > 0`: when
`|j| ≥ 1`, the term `jL` pushes the value outside `[−L/2, L/2]`.

## 2. Pair potential: forces are the energy gradient, and the cutoff is continuous

`pairLJ_force`, `pairSw_force`, `pairLJ_continuousAt_cutoff`, `switch_values`, `switch_hasDerivAt`,
`switch_deriv_hasDerivAt`

**Claim.** For the truncated-and-shifted potential, inside the cutoff, the code's force factor `fr` satisfies
`du/d(r²) = −fr/2`. So the force `fr·d` on atom `i` is exactly `−∇ᵢu`. The same holds for the switched
potential `u_LJ·S(t)` in the switching region, where the force carries the extra `−2 u_LJ dS` term the code
adds. The shifted energy is continuous at `r_c`. The quintic switch `S(t) = 1 − t³(10 − 15t + 6t²)` has
`S(0) = 1` and `S(1) = 0`. Its derivative `S′ = −30t²(1−t)²` and second derivative `S″ = −60t(1−t)(1−2t)`
vanish at both ends, so the switched energy, force and force derivative are continuous everywhere.

**Why it matters.** If forces are not the gradient of the energy, the energy is not conserved, Verlet is not
symplectic, the fluctuation formula (which needs `∂U/∂θ` of the *same* potential that drives the dynamics) is
wrong, and the adjoint differentiates something other than the dynamics. The continuity results explain why
there are two cutoff schemes. The shifted potential has continuous energy, but its force jumps at `r_c`. A
trajectory is then only piecewise smooth in (ε, σ): the adjoint is still exact, but finite differences with
moderate steps straddle the kinks. The C² switch removes the kinks, and the `check` config uses it so that the
Taylor test can verify the adjoint.

**Proof idea.** Write `q = σ²/s`, so that `dq/ds = −q/s`. The chain and product rules (`HasDerivAt.mul`,
`.inv`, `.const_mul`) then give the derivative, and `field_simp; ring` close the identity. The `if` in the
definition is handled by `HasDerivAt.congr_of_eventuallyEq`: near `r²` (strictly inside the cutoff, an open set)
the function equals its smooth branch. Continuity at `r_c` uses left/right continuity: on `(−∞, r_c²]` the
function equals the smooth branch, which vanishes at `r_c²`; on `[r_c², ∞)` it is 0.

## 3. Newton's third law and exact momentum conservation (`force_sum_zero`, `verlet_momentum`)

**Claim.** For any potential, box and positions, the total force assembled as the code does it sums to zero.
The code adds `+f_ij` to atom `i` and then `−f_ij` to atom `j`, for every pair `i < j`. As a consequence, one
velocity-Verlet step leaves the total momentum `Σ v` unchanged (equal masses), component by component.

**Why it matters.** Momentum conservation is the first invariant a reader checks in an MD code. Here it holds by
construction of the assembly, not by luck of the potential. The Lean statement is about the *executed*
`forceC`, which mirrors the code's two `index_add` calls in order. Pairs outside the neighbour list contribute
an exact zero.

**Proof idea.** Split the `2n`-term sum (`Finset.sum_range_add`) into the `+f` and `−f` halves. Swapping the
order of summation (`Finset.sum_comm`) shows they are equal. The momentum statement then follows from
linearity of the sums.

## 4. Time reversibility (`vv_reversible`, `verletStep_eq_vv`, `verlet_reversible`)

**Claim.** Take one velocity-Verlet step from `(x, v)`, flip the velocities, and take another step. The result
is exactly `(x, −v)`, for *any* force field and time step.

**Why it matters.** Reversibility, together with symplecticity, is why Verlet has no secular energy drift. It is
also why a trajectory adjoint can in principle be run with stored checkpoints. `test_time_reversibility` runs the
statement on a liquid: after 50 steps forward and 50 back, positions return to 1e-9 Å.

**Proof idea.** Prove it once in an abstract real vector space (`vv`, closed with the `module` tactic), then
observe that the solver's step on `ℕ → ℝ³` *is* `vv` definitionally (`verletStep_eq_vv` is `rfl`).

## 5. Virial pressure (`pair_virial_scaling`, `virial_scaling`)

**Claim.** Dilate the whole periodic system (all positions and the box) by `λ`. Then
`dU/dλ |_{λ=1} = −W`, where `W = Σ_{i<j} w_ij` is the virial the solver accumulates (`w = fr·r²`). With
`V = λ³V₀` this is `−∂U/∂V = W/(3V)`, the configurational part of `P = (2K + W)/(3V)`.

**Why it matters.** It ties the code's pressure formula to thermodynamics (the pressure is minus the volume
derivative of the free energy). It also checks that the minimum image is compatible with box scaling
(`minImg_scale`): a wrong image convention would break it. The test `test_virial_is_scaling_derivative` checks it
with autograd on a liquid to 1e-10.

**Proof idea.** A pair at `λ` has `r² ↦ λ²r²`. Apply the chain rule with `pairLJ_force` inside the cutoff; a pair
beyond the cutoff stays beyond it near `λ = 1`, so its derivative is 0. Sum with `HasDerivAt.fun_sum`.
Hypothesis: no pair sits exactly at `r_c` (a set of measure zero).

## 6. Tail corrections (`uLJ_hasDerivAt`, `tail_energy_integral`, `tail_virial_integral`)

**Claim.** The solver's `u_tail = (8/3)πρεσ³((σ/r_c)⁹/3 − (σ/r_c)³)` equals `(ρ/2)∫_{r_c}^∞ 4πr² u(r) dr`.
The solver's `p_tail = (16/3)πρ²εσ³((2/3)(σ/r_c)⁹ − (σ/r_c)³)` equals `−(2π/3)ρ²∫_{r_c}^∞ r³u′(r) dr`, with
`u′` from `uLJ_hasDerivAt`. Both are *improper* integrals in Lean's measure theory.

**Why it matters.** These standard formulas are usually copied from a textbook. A wrong coefficient shifts every
pressure by megapascals. Here they are derived. `test_tail_corrections_are_integrals` also checks them against
numerical quadrature.

**Proof idea.** The fundamental theorem of calculus on `(r_c, ∞)` (`integral_Ioi_of_hasDerivAt_of_tendsto'`)
with antiderivative `−(A/9)r⁻⁹ − (B/3)r⁻³` of `A r⁻¹⁰ + B r⁻⁴`. Integrability comes from Mathlib's
`integrableOn_Ioi_rpow_of_lt`.

## 7. g(r) and S(k) (`rdf_bin_iff`, `rdf_one_bin`, `rdf_total`, `shell_sum`, `rdf_ideal`, `structureFactor_nonneg`, `structureFactor_zero`)

**Claim.** The code's bin test (`k ≤ r/Δ < k+1`, the executed `inBin`) is `⌊r/Δ⌋ = k`. Each pair distance is
counted in exactly one bin if `r < r_max`, and in none otherwise. Summed over bins, the histogram equals the
number of pairs closer than `r_max`. The shell volumes tile the ball (`Σ V_k = 4π r_max³/3`). Counts equal to
the ideal-gas expectation give `g = 1`. Also `S(k) ≥ 0` and `S(0) = N`.

**Why it matters.** Off-by-one binning and wrong normalisation (`N²` vs `N(N−1)`) are the classic g(r) bugs. The
second is one of the planted mutations: it is invisible to statistical tests and caught by the differential
test.

## 8. Gradients

### 8a. Fluctuation formula (`fluct_formula`, `boltz_shift`, `fluctGrad_correct`)

**Setting.** A finite set of states `s` with energies `U_s(θ)` and observables `A_s(θ)`, both differentiable
in `θ`. Canonical average `⟨A⟩ = Σ A e^{−βU}/Σ e^{−βU}`.

**Claim.** `d⟨A⟩/dθ = −β(⟨A U′⟩ − ⟨A⟩⟨U′⟩) + ⟨A′⟩`. The weights the code uses, `e^{−β(U_s − U_0)}`
(shifted to avoid overflow), give the same averages. So the second output of the executed `fluctGrad` (the
code's `boltzmann_average_grad`) is exactly the derivative of its first output.

**Hypotheses and how the code meets them.** Differentiability of `U_s` and `A_s` in θ: the LJ energy is smooth
in (ε, σ) at fixed configuration (§2), and the tail terms are explicit. The energy `U` in the formula must be
the one that generates the ensemble: the code uses the potential that drives the Langevin dynamics, and
differentiates the observables separately (`analysis.frame_derivatives`). A continuous configuration space is
not a finite set. The MD estimator applies the same formula with sample means, so the theorem covers its
algebra, and `gradient_study.py` checks the estimator statistically against finite differences of independent
NVT runs.

**Proof idea.** Quotient and chain rules on the two finite sums (`HasDerivAt.fun_sum`, `.exp`, `.div`). Then a
little algebra moves `β` out of the sums. `boltz_shift` factors `e^{βU₀}` out of numerator and denominator.

### 8b. Trajectory adjoint (`trajectory_adjoint`, `vv_differentiableAt`)

**Setting.** Augmented state `z = (x, v, F, θ, running sums)` in a normed space `E`. An initial map
`ι(θ) = (x₀, v₀, F(x₀, θ), θ, 0)` (the initial forces depend on θ). A list `L` of step maps (velocity Verlet
with θ carried along unchanged), with Jacobians `M` along the forward trajectory. An objective `J` read from the
final state.

**Claim.** `θ ↦ J(run(ι θ))` has derivative `reverseSweep(DJ, M) ∘ Dι`: start from `DJ` at the final time,
pull it back through every step Jacobian, then through `Dι`. This is an instance of the core theorem
`Simulate.unsteady_adjoint`, composed with the initial map. `vv_differentiableAt` shows that the step Jacobians
exist wherever the force field is differentiable: always for the switched potential, and away from `r = r_c`
for the shifted one.

**How the code meets it.** `engine.nve_adjoint` does exactly this, one vector-Jacobian product of the step
`(x, v, F, θ) ↦ (x′, v′, F(x′, θ))` per step in reverse. The θ-adjoint accumulates the gradient, and the
initial-force term is added at the end. Checkpoint recomputation reproduces the forward states bit for bit (the
neighbour list is rebuilt at every checkpoint), so the `M` used in reverse are the Jacobians at the states the
forward run visited. Tests: the result equals plain autograd through the loop to 1e-10, and equals central
finite differences (h = 1e-8 for the shifted model; the Taylor test for the switched model).

**What it does not say.** The theorem is about the *discrete trajectory*. It says nothing about how large the
derivative is. For a chaotic system it grows like `e^{λt}` (see `results/REPORT.md` §4), so long-horizon
trajectory gradients are exact but are not useful estimates of the derivative of an ensemble average. For
that, use §8a.

## 9. Theorem ↔ code ↔ test

| theorem | code | executed by |
|---|---|---|
| `minImg_image`, `minImg_bounds`, `minImg_nearest` | `md.min_image` | `test_min_image`; difftest `minimg` (incl. half-box cases) |
| `minImg_scale` | `md.min_image` | `test_virial_is_scaling_derivative` |
| `pairLJ_force`, `pairSw_force` | `md.pair_lj`, `md.pair_lj_switched` | `test_force_is_energy_gradient`; difftest `pair` |
| `pairLJ_continuousAt_cutoff`, `switch_values` | same | `test_cutoff_continuity` |
| `switch_hasDerivAt`, `switch_deriv_hasDerivAt` | `md.pair_lj_switched` | Taylor test (`simulate check`) |
| `force_sum_zero`, `verlet_momentum` | `md.lj_forces`, `md.verlet_step` | `test_momentum_conservation`; difftest `forces`, `verlet` |
| `vv_reversible`, `verletStep_eq_vv`, `verlet_reversible` | `md.verlet_step` | `test_time_reversibility`; difftest `verlet` |
| `pair_virial_scaling`, `virial_scaling` | `md.lj_forces` (W), `md.pressure` | `test_virial_is_scaling_derivative`; difftest `forces`, `pressure` |
| `uLJ_hasDerivAt`, `tail_energy_integral`, `tail_virial_integral` | `md.tail_corrections` | `test_tail_corrections_are_integrals`; difftest `tail` |
| `rdf_bin_iff`, `rdf_one_bin`, `rdf_total`, `shell_sum`, `rdf_ideal` | `md.rdf_counts`, `md.rdf_normalize` | `test_rdf_ideal_gas_and_counts`; difftest `rdf`, `rdfnorm` |
| `structureFactor_nonneg`, `structureFactor_zero` | `md.structure_factor` | `test_structure_factor`; difftest `sk` |
| `fluct_formula`, `boltz_shift`, `fluctGrad_correct` | `md.boltzmann_average_grad`, `analysis.fluct_grad_np` | `test_fluctuation_formula_finite_ensemble`; difftest `fluct`; `gradient_study.py` |
| `trajectory_adjoint`, `vv_differentiableAt` | `engine.nve_adjoint` | `test_trajectory_adjoint_*`; Taylor test |

Mutation tests (`tests/test_difftest_mutations.py`) plant five plausible bugs: shift sign, g(r) pair count,
S(k) normalisation, pressure-tail coefficient, and the half-box offset of the minimum image. The differential
test catches all five. Four of them pass every numerical test.

## 10. How to check it

```bash
simulate lean examples/md/proofs/MD.lean    # compile + axiom audit (32 theorems + 7 lemmas)
simulate check examples/md                  # Lean + PROOF.md + differential test + tests + validation + Taylor
```
