# What the Lean proof of the FDTD solver says, and why it matters

`FDTD.lean` holds 58 theorems and lemmas about the general full-wave solver in `../fdtd.py` and its two
applications: the capacitor topology optimisation (`../capacitor.py`) and the planar microstrip circuits of the
validation (`../microstrip.py`). The proofs use Mathlib and the simulate core library
(`Simulate.unsteady_adjoint`). Lean's kernel checks every step. `simulate check` confirms that every theorem
depends only on Lean's three standard axioms (`propext`, `Classical.choice`, `Quot.sound`): there is no
`sorry`, `admit`, `axiom` or `native_decide`.

You do not need to read Lean to follow this document. Each section gives the claim in plain words, why it
matters for the simulation, and the idea of the proof.

---

## 0. What is and is not proved

```
 Maxwell's equations ──► discrete scheme (Yee curls, CN conduction, dielectrics, non-cubic cells, PEC sheets,
                          CPML, ports, DFT, de-embedding, design map) ──► torch code
                          ▲ written ONCE in Lean, generic over the number type α
                          ├─ at ℝ:     the theorems below are PROVED about it
                          └─ at Float: the same definitions are RUN and compared with the solver's own
                                       functions on 944 cases (differential test, §10)
```

- **Proved:** properties of the *discrete scheme*. These are: the exact transpose relation between the two Yee
  curls on the PEC box, the discrete Gauss law, the discrete Poynting theorem and energy stability, the same
  Poynting identity with permittivity and non-cubic cells, the Crank–Nicolson conduction update (also with
  permittivity and the FIT cell factors), the CFL time step for non-cubic cells, PEC edges, the CPML
  coefficients, its memory recursion (an exact discrete convolution, bounded by the differences it filters),
  the consistency of the general CPML step with the plain Yee step, the z-domain meaning of the running DFT,
  reciprocity, the reciprocity gradient formula, the 2×2 network inverse, the design parameterisation, and the
  theorem that makes the reverse-mode sweep the exact gradient.
- **Checked by the differential test, not proved:** that the torch code computes these same definitions. The
  Lean definitions are executed on `Float` and compared with the solver's own functions on 944 inputs. The
  complete Yee step (2850 outputs), the complete CPML step with non-cubic coefficients (`stepg`, 6840
  outputs), the edge-conductivity assembly (1820) and the CFL/FIT factors (160) are **bit-identical**. The
  coefficients, DFT, network, projection and filter differ only by summation order, division rounding or the
  `tanh` formula (≤ 3e-15 relative). All nine planted transcription bugs are caught (§10).
- **Not proved:**
  - Floating-point round-off (measured: ≤ 3e-15).
  - That the time loop has decayed when the DFT is read. Measured: C changes by 1.3e-4 between 4000 and 16000
    steps on the optimised design; on a small grid the DFT matches an independent sparse FDFD solve to 1e-8.
  - The CFL bound `‖CE‖ ≤ 2√3`, a hypothesis of `energy_bounded`. Measured by power iteration:
    `dt·‖CE‖ = 1.98 < 2`.
  - Convergence to the continuum Maxwell solution. Measured: the electrostatic limit, the frequency
    dependence, the cavity resonance, the line εeff and grid refinement; see `results/REPORT.md`.
  - **For the CPML, only the algebra is proved:** the coefficient bounds, the memory recursion and consistency
    outside the PML. Neither the absorption itself (a reflection bound) nor stability of the whole scheme
    with the PML is proved, and a PML is not energy-stable in general. Both are measured: a matched line
    through the CPML loses < 1e-3 between probes, and the filter result is unchanged when the air margins
    and the PML are enlarged.
  - **For dielectrics and non-cubic cells, the energy identity is proved (`energy_identity_eps`) but the
    stability bound is not.** The `energy_bounded` argument needs a lower bound on `⟨Mε e, e⟩` and a CFL
    norm bound in the material-weighted norms, and those were not formalised. The CFL time step itself is
    proved (`stableDt_cfl`). The 4-cell εr average at a dielectric interface is a modelling choice, so no
    theorem applies to it; its effect is measured by the line εeff, 1.5 % from Hammerstad–Jensen.
  - Not in Lean at all: the microstrip source, the probes and the two-run S-parameter extraction of
    `microstrip.py` (plain post-processing of probe voltages).

Units are normalised: length unit `h` (cell size for cubic cells), `c = ε₀ = μ₀ = 1`.

---

## 1. The conduction update (`cn_update`, `ca_abs_le_one`, `cb_pos`, `ca_hasDerivAt`, `cb_hasDerivAt`)

**Claim.** The code updates every edge as `E' = Ca·E + Cb·g`, with `Ca = (1−b)/(1+b)`, `Cb = dt/(1+b)` and
`b = σ·dt/2`. `cn_update` proves this is exactly the Crank–Nicolson discretisation
`E' − E = dt·(g − σ·(E + E')/2)`. For `σ ≥ 0`, `|Ca| ≤ 1` and `Cb > 0` (`ca_abs_le_one`, `cb_pos`): the conduction
term never amplifies, for any conductivity up to copper (`σ·dt ≈ 6·10⁵` here). `ca_hasDerivAt` and
`cb_hasDerivAt` give the exact derivatives `−dt/(1+b)²` and `−dt²/2/(1+b)²`, so the step is smooth in the
design variables.

**Why it matters.** A topology optimiser sweeps every cell from air (`σ = 0`) to copper. The update must stay
stable and differentiable over the whole range, including grey intermediate values.

**Proof idea.** Clear the denominator (`field_simp`) and use `linear_combination`. The bound is two linear
inequalities after `abs_div`. The derivatives come from the quotient rule (`HasDerivAt.div`).

### 1b. Grey-cell permittivity (`cn_update_eps`, `caE_abs_le_one`, `caE_one`)

For the air start the grey cells also carry a relative permittivity `ε = 1 + 4(ε_max − 1)ρ(1 − ρ)` (exactly
1 for air and copper). `cn_update_eps`: with `Ca = (ε − b)/(ε + b)`, `Cb = dt/(ε + b)` the update is the
Crank–Nicolson discretisation of `ε ∂ₜE = g − σE`. `caE_abs_le_one`: non-amplifying for `ε > 0`, `σ ≥ 0`.
`caE_one`: `ε = 1` reproduces the vacuum coefficients, so binary designs are unaffected. **Why it matters:**
without a permittivity the capacitance gradient at an all-air design is exactly zero to first order (a weak
conductor in air only adds loss); the bump gives a first-order gradient that grows metal from the terminals.
The reciprocity adjoint uses the same fields with the factor `j w̃` (permittivity) in place of `cos(w dt/2)`
(conductivity) – executed in `test_eps_gradient` (reciprocity vs exact vs FD).

## 2. The two curls are transposes (`sbp_dpad`, `sbp_x`, `sbp_y`, `sbp_z`, `box_sub`, `pad_succ`, `curl_adjoint`)

**Claim.** On the whole `nx × ny × nz` Yee grid in a PEC box, the curl the E update uses
(`CH`: backward differences of H with zero padding outside the box) is exactly the transpose of the curl the
H update uses (`CE`: forward differences of E):

```lean
theorem curl_adjoint (nx ny nz) (Ex Ey Ez Hx Hy Hz) :
  innerH nx ny nz Hx Hy Hz (cEx Ey Ez) (cEy Ex Ez) (cEz Ex Ey) =
    innerE nx ny nz Ex Ey Ez (cHx ny nz Hy Hz) (cHy nx nz Hx Hz) (cHz nx ny Hx Hy)
```

The inner products run over each component's own index box, including the wall edges.

**Why it matters.** This single identity carries most of the physics. It gives the discrete Poynting theorem
(§4). It makes the frequency-domain operator symmetric, which gives reciprocity (`Z₁₂ = Z₂₁`, §6). It also lets
the adjoint of the time loop be another Yee loop, and makes the reciprocity gradient exact (§7).

**Proof idea.** `sbp_dpad` is one-dimensional summation by parts:
`Σ_{k<n} g_k (f_{k+1} − f_k) = −Σ_{k≤n} f_k (g_k − g_{k−1})`, with `g` padded by zeros (`pad_succ` evaluates
the padding). `sbp_x`, `sbp_y` and `sbp_z` lift it to triple sums along each axis, swapping summation order
with `Finset.sum_comm`. The six curl terms are then rewritten (`box_sub`) and paired. They cancel by `ring`.

## 3. Discrete Gauss law (`pad_of`, `div_curlH`)

**Claim.** At every interior node, the divergence of `CH H` is zero. In air (`σ = 0`, no source) the E update
therefore never creates charge: `div E` is conserved exactly by the time stepping.

**Why it matters.** Spurious charge would show up as a static field that never decays. That would corrupt the
DFT, and so the capacitance, at low frequency (the "low-frequency breakdown" of many FDTD codes).

**Proof idea.** `pad_of` evaluates the padded accessor inside the box. After `simp` (with `omega` discharging
the index bounds), the 12 mixed second differences cancel pairwise (`ring`).

## 4. Discrete Poynting theorem and stability (`energy_identity`, `energy_lower_bound`, `energy_bounded`)

**Claim.** Take the discrete energy `Wⁿ = ½‖Eⁿ‖² + ½⟨H^{n−½}, H^{n+½}⟩`. For the leapfrog H update and the
Crank–Nicolson E update with `CH = CEᵀ`,

`W^{n+1} − W^n = −dt·(⟨σĒ, Ē⟩ + ⟨J, Ē⟩)`,  with `Ē = (Eⁿ + E^{n+1})/2`

(`energy_identity`). This is the exact discrete form of Poynting's theorem: the field energy changes only
through Joule loss in metal and in the port resistors, and through the work done by the source.

If `‖CE e‖ ≤ L‖e‖` and `dt·L < 2` (the CFL condition), then
`W ≥ ½(1 − dt·L/2)(‖E‖² + ‖H‖²)` (`energy_lower_bound`). So with `σ ≥ 0` and no source, every field the time
loop visits is bounded by the initial energy (`energy_bounded`): the scheme is stable for every design.

**Why it matters.** The optimiser visits thousands of designs with arbitrary grey conductivities. Stability
must not depend on the design, and it doesn't: only on `dt·‖CE‖ < 2`. The code uses `dt = 0.99/√3`, and
`‖CE‖ ≤ 2√3`.

**Proof idea.** These are abstract statements in real inner-product spaces, with `CE`, `CH` linear maps
related by `hadj` (supplied by §2), and `S` (the conductivity) positive semidefinite. Expand the inner products
(`inner_sub_left`, `real_inner_comm`, …) and finish with `nlinarith`. Cauchy–Schwarz (`real_inner_le_norm`)
and AM–GM give the lower bound. Induction gives the bound for all `n`.

**Executed in tests:** `test_energy_identity` checks the identity on the solver's own `step` with lossy metal
and a port source, to 1e-12. `test_energy_bounded` checks monotone decay, and exact conservation without loss.
`test_curl_norm_cfl` checks the CFL hypothesis.

## 5. What the running DFT computes (`dft_recurrence`)

**Claim.** Take any linear time-invariant recurrence `x_{n+1} = A xₙ + bₙ` started at `x₀ = 0` (here `x` is
the whole FDTD state and `A` one step). Its running DFT `X_N = Σ_{n≤N} wⁿ xₙ` satisfies

`Σ_{n<N} w^{n+1} bₙ = X_N − w·A X_N + w^{N+1}·A x_N`.

So `X_N` solves the z-domain equation `(1 − wA) X = B` exactly, apart from a term proportional to the **last
state** `x_N`.

**Why it matters.** This justifies reading the frequency response off a time-domain run. When the fields have
decayed, the DFT of the port voltage is exactly the solution of the frequency-domain (FDFD) system at
`z = e^{jωdt}`. In that system the frequency is `ω̃ = 2 sin(ωdt/2)/dt` and the conductivity is
`σ·cos(ωdt/2)`. The z-domain de-embedding `Y = Z_L⁻¹ − cos(ωdt/2)·diag(1/R)` and the capacitance
`C = Im(−Y₂₁)/ω̃` are built on this.

**Proof idea.** Induction on `N` in any module over a commutative ring (`sum_range_succ`, `abel`).

**Executed in tests:** `test_frequency_response_equals_fdfd` assembles the z-domain operator independently
(sparse Kronecker products, scipy) and solves it with a sparse LU. The FDTD's DFT agrees to < 1e-6, and to 1e-8
for longer runs (the residual term `x_N` → 0). `test_deembedding_woodbury` checks the de-embedded `Y` against
the inverse of the unloaded port block.

## 6. Reciprocity (`fdfd_symm`, `inv_symm_of_symm`)

**Claim.** The z-domain operator `M = s·1 + c·diag(σ) + k·CᵀC` is symmetric (`fdfd_symm`), so `M⁻¹` is
symmetric (`inv_symm_of_symm`), and therefore `Z₁₂ = Z₂₁` and `Y₁₂ = Y₂₁`.

**Why it matters.** This is the discrete form of Lorentz reciprocity. It is the basis of the cheap gradient
(§7). It is also a sanity check: the solver gives `|Y₁₂ − Y₂₁|/|Y₂₁| ≈ 1e-16` (`test_reciprocity`).

## 7. The reciprocity ("continuous") adjoint (`resolvent`, `resolvent_entry`, `mul_single_mul_apply`, `inv_entry_hasDerivAt`)

**Claim.** For an invertible, symmetric complex matrix `A`, and a change of the conductivity on one edge `e`
(`A + t·c·Eₑₑ`),

`d/dt (A + t c Eₑₑ)⁻¹ᵢⱼ |_{t=0} = −c·(A⁻¹)ₑᵢ·(A⁻¹)ₑⱼ`.

`(A⁻¹)ₑⱼ` is the field at edge `e` excited by a unit current at port `j`. The gradient of the port-to-port
impedance with respect to every cell is therefore the **product of the two forward port fields**. No separate
adjoint solve is needed: the adjoint field *is* the forward field of the other port.

**The setting and its hypotheses, and how the code meets them:**
- `A` invertible (`IsUnit A.det`): the z-domain operator with port resistors (`M` above) is non-singular
  because the resistors make the problem dissipative. The FDFD reference solve succeeds for every design
  tested.
- `Aᵀ = A`: `fdfd_symm` (§6), which rests on `curl_adjoint` (§2).
- `∂M/∂σₑ = c·Eₑₑ` with `c = cos(ωdt/2)`: read off the z-domain operator (§5). The code uses exactly this
  factor (`Capacitor.grad_reciprocity`).

**Proof idea.** `resolvent` is the exact secant identity `B⁻¹ − A⁻¹ = −B⁻¹(B − A)A⁻¹`, and
`resolvent_entry` is its entry for a one-edge change (`mul_single_mul_apply`). Two entries of it give an
explicit Sherman–Morrison formula, which is a rational function of `t` near 0. It holds wherever `det ≠ 0`,
and the determinant is continuous (`Continuous.matrix_det`). Its derivative at 0 is computed with the quotient
rule and transferred with `HasDerivAt.congr_of_eventuallyEq`. Symmetry turns `(A⁻¹)ᵢₑ` into `(A⁻¹)ₑᵢ`.

**Limit, measured:** this gradient is exact for the *infinite-time* response. The solver's objective uses the
*truncated* DFT, so the two differ by the truncation term of §5: about 2e-6 relative after 3000 steps and 2e-10
after 12000 (`results/gradient_study.json`).

## 8. Exact discrete adjoint of the time loop (`edge_update_hasDerivAt_sigma`, `fdtd_exact_adjoint`)

**Claim.** `fdtd_exact_adjoint` instantiates the core theorem `Simulate.unsteady_adjoint`. The conductivities
are carried in the state (`φ_k(fields, σ) = (step_k(fields, σ), σ)`), `A_k` is the Jacobian of step `k` at
the visited state, and `g` is the derivative of the objective (DFT → `Z_L` → `Y` → `C`). Then the backward
sweep `λ_{k−1} = λ_k ∘ A_k` started from `g` is the exact derivative of the objective of the whole truncated
run. This holds for any number of steps and wherever the checkpoints are recomputed.
`edge_update_hasDerivAt_sigma` proves that the step is differentiable in the conductivity wherever
`1 + σ dt/2 ≠ 0`, which holds for all `σ ≥ 0`. The state dependence is linear.

**How the code meets it:** `Capacitor.grad_exact` runs torch reverse mode through the time loop, with
`torch.utils.checkpoint` every 200 steps. Recomputing a segment reproduces the same `A_k` (deterministic
float64 kernels), so the sweep is the one in the theorem. Checked: it agrees with central finite differences
to 3e-10 relative (`test_exact_adjoint_vs_fd`, and the Taylor test of `simulate check`).

## 9. Port network, design map, edge conductivity (`toC_mul`, `toC_sub`, `toC_neg`, `toC_div`, `cinv2_eq`, `inv2_mul`, `tanhE_neg`, `tanhE_pos`, `proj_zero`, `proj_one`, `interp_void`, `interp_metal`, `filter_const`, `edgeSigma_nonneg`, `edgeSigma_const`)

- `toC_mul`, `toC_sub`, `toC_neg`, `toC_div`: the executed pair arithmetic is complex arithmetic.
  `cinv2_eq` shows the executed 2×2 inverse is the adjugate formula, and `inv2_mul` shows that is the inverse:
  the device admittance `Y` really is `Z_L⁻¹` minus the port loads.
- `proj_zero` and `proj_one` (via `tanhE_neg`, `tanhE_pos`): the threshold projection keeps void at 0 and
  metal at 1 for every sharpness `β` and threshold `η`. This matters for the eroded/dilated robust designs
  (η = 0.7, 0.3).
- `interp_void` and `interp_metal`: the conductivity interpolation gives exactly `σ_void` (air) at ρ = 0 and
  exactly copper at ρ = 1.
- `filter_const`: the renormalised cone filter reproduces a uniform design, including at the design-box walls.
- `edgeSigma_nonneg` and `edgeSigma_const`: an edge's conductivity (the mean of its 4 cells) is non-negative,
  which `energy_bounded` needs, and exact for uniform material.

## 9b. Dielectrics, non-cubic cells, PEC sheets and the CPML (`fitFactor_cubic`, `stableDt_cubic`, `stableDt_cfl`, `pec_edge`, `cn_update_fit`, `energy_identity_eps`, `cpmlB_pos`, `cpmlB_le_one`, `cpmlC_abs_le`, `pml_profile_nonneg`, `psi_conv`, `psi_bounded`, `stepG_noPml`, `stepG_psi_zero`)

These are the parts that make the solver general: they are needed for planar circuits on a substrate with an
open boundary, such as the Sheen et al. microstrip filter of the validation.

**Non-cubic cells (finite integration).** With cell lengths `(dx, dy, dz)` the solver keeps the unit-incidence
curls of §2, which are still exact transposes, and stores E as edge voltages and H as dual-edge magnetic
voltages. The geometry then enters only as material factors `A/L`: `ε̃ = ε·A/L` on edges, `μ̃ = A/L` on
faces (`fitFactor`). Three theorems cover this:
- `fitFactor_cubic` and `stableDt_cubic`: for cubic cells the factors are 1 and the time step is the
  capacitor's `0.99/√3`, so the original solver is a special case.
- `stableDt_cfl`: the time step `f/√(1/dx² + 1/dy² + 1/dz²)` satisfies the 3-D CFL condition for `f ≤ 1`.
- `cn_update_fit`: an edge with factor `f` is the Crank–Nicolson discretisation of `εf ∂ₜE = g − σfE`.

**Dielectric energy (`energy_identity_eps`).** This generalises §4 to symmetric material operators: with
`Mμ(H¹ − H⁰) = −dt·CE·E⁰` and `Mε(E¹ − E⁰) = dt(CH·H¹ − S·Ē − J)`, the energy `½⟨MεE, E⟩ + ½⟨MμH⁻, H⁺⟩`
changes exactly by the Joule loss and the source work. It is the Poynting theorem of the code as it runs on a
substrate with non-cubic cells. Proof: as in §4, using the symmetry of `Mε` and `Mμ` to split the
cross terms. It is executed in `test_energy_identity_eps_noncubic`, which checks a lossy dielectric with
random εr on 0.41 × 0.42 × 0.27 cells to 1e-12.

**PEC sheets (`pec_edge`).** Zero-thickness strips (microstrip lines, patches) are edges with mask 0. Both
coefficients are then 0 for any material, so `E = 0` on the strip at every step.

**CPML.** Every spatial difference `Δ` in the two curls becomes `Δ + ψ'` with the memory update
`ψ' = bψ + cΔ`, where `b = exp(−(σ + α)dt)` and `c = σ/(σ + α)·(b − 1)`. The profile is graded as
`σ = σ_max dᵐ` with `α = α_max(1 − d)`.
- `cpmlB_pos`, `cpmlB_le_one`, `cpmlC_abs_le`, `pml_profile_nonneg`: `0 < b ≤ 1` and `|c| ≤ 1 − b`, with a
  non-negative profile whose CFS shift vanishes at the outer wall.
- `psi_conv`: the recursion is exactly the discrete convolution `ψⁿ = Σ_{m<n} b^{n−1−m}·c·Dᵐ`. This is
  the recursive-convolution form of the stretched-coordinate kernel, with no truncation.
- `psi_bounded`: if every difference satisfies `|Dᵐ| ≤ M`, then `|ψⁿ| ≤ M`. The memory never amplifies.
- `stepG_noPml`: with `b = c = 0` and `D = dt`, the general step `stepG` (which is `step_cpml`) is exactly
  the Yee step `step` of §2–§4. All results proved for `step` therefore hold in the interior of a CPML run.
- `stepG_psi_zero`: outside the PML (`b = c = 0`) the memory variables stay zero for any fields.

**Why it matters.** An open circuit (antenna, filter) cannot be closed in a PEC box: the box resonances
would swamp the S-parameters. The CPML is the standard remedy. A sign error in `c`, swapped `b`/`c`, or swapped
FIT factors gives a plausible but wrong solver. The differential test catches all three, and so do the line
and power-balance tests (§10).

## 10. The differential test (Lean ↔ solver)

`difftest.py` calls the solver's own functions: `update_coeffs`, `sigma_edges`, `step`, `dft`, `network` with
`Capacitor.outputs`, `Capacitor.project`, `Capacitor.interp`, `Capacitor.filt`, and for the general solver
`stable_dt`, `fit_factors`, `FDTD.coeffs` on non-cubic grids with dielectric, `pml_profile`, `cpml_b`, `cpml_c`
and `step_cpml`. The inputs are random states, grids from 1×1×1 to 4×4×3, ports at random edges,
conductivities from 0 to 10⁷, permittivities from 1 to 12, cell lengths from 0.2 to 2, random CPML profiles
and memories, and β ∈ {1, 4, 32}. The Lean server (`main` at the end of `FDTD.lean`) evaluates the proved
definitions on the same inputs.

| function | cases | outputs | bit-identical | max scaled diff |
|---|---|---|---|---|
| `coeffs` | 200 | 400 | 389 | 4e-17 |
| `coeffseps` | 120 | 240 | 233 | 1e-16 |
| `edgesig` | 16 | 1820 | 1820 | 0 |
| `step` | 20 | 2850 | 2850 | 0 |
| `dft` | 30 | 120 | 40 | 5e-16 |
| `network` | 60 | 540 | 185 | 3e-15 |
| `project` | 135 | 135 | 87 | 2e-16 |
| `interp` | 32 | 32 | 32 | 0 |
| `filter` | 15 | 822 | 643 | 7e-17 |
| `geom` | 40 | 160 | 160 | 0 |
| `coeffsfit` | 180 | 360 | 309 | 2e-16 |
| `cpml` | 80 | 320 | 311 | 2e-17 |
| `stepg` | 16 | 6840 | 6840 | 0 |

**It has teeth.** `tests/test_difftest_mutations.py` plants nine plausible transcription bugs. Each is caught
by the differential test:

1. Wrong neighbour in the edge average.
2. `b = σ·dt` instead of `σ·dt/2` in the conduction update.
3. Swapped terms in one padded curl component.
4. Source DFT at integer instead of half-integer times.
5. De-embedding without the `cos(ωdt/2)` factor.
6. Wrong projection normalisation.
7. CPML coefficient `c` with the wrong sign.
8. CPML memory weights `b` and `c` swapped.
9. FIT factors of the y and z components swapped.

Some of them pass every numerical test (see `results/REPORT.md` §6). The solver stays self-consistent and
convergent; only the model is wrong.

## 11. Theorem ↔ code ↔ test

| theorem | code | executed by |
|---|---|---|
| `cn_update`, `ca_abs_le_one`, `cb_pos` | `fdtd.update_coeffs` | `test_coefficients`, difftest `coeffs` |
| `cn_update_eps`, `caE_abs_le_one`, `caE_one` | `fdtd.update_coeffs(eps=…)`, `Capacitor.eps_cells` | `test_eps_gradient`, difftest `coeffseps` |
| `ca_hasDerivAt`, `cb_hasDerivAt`, `edge_update_hasDerivAt_sigma` | autograd through `update_coeffs` | `test_exact_adjoint_vs_fd` |
| `sbp_dpad`, `sbp_x`, `sbp_y`, `sbp_z`, `box_sub`, `pad_succ`, `curl_adjoint` | `curl_E`, `curl_H` | `test_curl_adjoint`, difftest `step` |
| `pad_of`, `div_curlH` | `curl_H` | `test_div_curlH` |
| `energy_identity` | `fdtd.step` | `test_energy_identity` |
| `energy_lower_bound`, `energy_bounded` | `Grid.courant` | `test_energy_bounded`, `test_curl_norm_cfl` |
| `dft_recurrence` | `fdtd.dft`, `FDTD.run` | `test_frequency_response_equals_fdfd`, difftest `dft` |
| `fdfd_symm`, `inv_symm_of_symm` | `network` | `test_reciprocity` |
| `resolvent`, `resolvent_entry`, `mul_single_mul_apply`, `inv_entry_hasDerivAt` | `Capacitor.grad_reciprocity` | `test_reciprocity_adjoint_matches_exact` |
| `fdtd_exact_adjoint` | `Capacitor.grad_exact` | `test_exact_adjoint_vs_fd`, Taylor test |
| `toC_mul`, `toC_sub`, `toC_neg`, `toC_div`, `cinv2_eq`, `inv2_mul` | `network`, `Capacitor.outputs` | `test_deembedding_woodbury`, difftest `network` |
| `tanhE_neg`, `tanhE_pos`, `proj_zero`, `proj_one` | `Capacitor.project` | `test_parameterisation_lemmas`, difftest `project` |
| `interp_void`, `interp_metal` | `Capacitor.interp` | `test_parameterisation_lemmas`, difftest `interp` |
| `filter_const` | `Capacitor.filt` | `test_parameterisation_lemmas`, difftest `filter` |
| `edgeSigma_nonneg`, `edgeSigma_const` | `fdtd.edge_sigma`, `sigma_edges` | `test_edge_sigma_lemmas`, difftest `edgesig` |
| `fitFactor_cubic`, `stableDt_cubic`, `stableDt_cfl` | `fdtd.fit_factors`, `stable_dt` | difftest `geom`, `test_cavity_discrete_dispersion` |
| `cn_update_fit`, `pec_edge` | `FDTD.coeffs` (non-cubic, dielectric), `FDTD.pec_sheet` | difftest `coeffsfit`, `test_energy_identity_eps_noncubic` |
| `energy_identity_eps` | `fdtd.step_cpml` with `FDTD.h_coeffs` | `test_energy_identity_eps_noncubic` |
| `cpmlB_pos`, `cpmlB_le_one`, `cpmlC_abs_le`, `pml_profile_nonneg` | `cpml_b`, `cpml_c`, `pml_profile`, `cpml_coeffs` | `test_cpml_coefficients_and_memory`, difftest `cpml` |
| `psi_conv`, `psi_bounded` | the memory update in `step_cpml` | `test_cpml_coefficients_and_memory` |
| `stepG_noPml`, `stepG_psi_zero` | `fdtd.step_cpml` vs `fdtd.step` | `test_stepG_noPml_equals_step`, difftest `stepg` |

## 12. How to check it

```bash
simulate lean proofs/FDTD.lean       # compile + axiom audit (58 theorems and lemmas, standard axioms only)
simulate check .                     # Lean + PROOF.md + differential test + pytest + validation + Taylor test
```
