# What the Lean proof of the 3-D RANS–SST solver says, and why it matters

`RANS3D.lean` holds 87 theorems and 6 helper lemmas about the compressible RANS–SST finite-volume solver in
`../rans.py`, its NURBS geometry (`../nurbs.py`, `../mesh.py`) and the force integration and adjoint in
`../wing.py`. The proofs use Mathlib and the simulate core library (`lean/Simulate/Core`). Lean's kernel checks
every step, and `simulate check` confirms that every theorem depends only on Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`). Nothing is assumed with `sorry` or `axiom`.

You do not need to read Lean to follow this document. Each section gives the claim in plain words, why it
matters for the simulation, and the idea of the proof.

---

## 0. What is and is not proved

```
 physics (RANS + SST) ──► discrete pointwise formulas (NURBS, metrics, fluxes, SST, forces) ──► Python/torch code
                           ▲ written ONCE in Lean, generic over the number type α
                           ├─ at ℝ:     the theorems below are PROVED about it
                           └─ at Float: the same definitions are RUN and compared with the solver's
                                        own functions on 4,181 cases (differential test, §12)
```

- **Proved:** properties of the solver's *pointwise* discrete formulas, as the code evaluates them: the Cox–de
  Boor recursion with its guards, the rational NURBS surface, the hexahedral face vectors and volumes (GCL),
  the state conversions, Sutherland's law, the Roe flux with its entropy fix and the k-ω upwinding, the MUSCL /
  van Albada step, the viscous flux, the smoothed max/min with the cancellation-free branches, the SST cell
  quantities and sources, and the CL/CD/CM integration. Also proved: structural facts about the assembled
  residual (telescoping conservation, slit cancellation) and the theorem that makes the adjoint gradient the
  true derivative of the discrete model.
- **Checked by the differential test, not proved:** that the Python code computes those same definitions.
  `simulate check` runs the Lean definitions on IEEE doubles and compares them with the solver's own functions,
  bit pattern by bit pattern (§12). Eight deliberately planted transcription bugs were all caught.
- **Not covered by Lean:** the assembly of the full 3-D residual (ghost cells, Green–Gauss gradients, the
  face-gradient correction and its limiter as array code, slit coupling), the mesh generator and the wall
  distance. These are verified numerically: free-stream preservation, the conservation identity, MMS order of
  accuracy, exact Jacobian blocks (`../tests/test_discretisation.py`). Floating-point round-off is measured,
  not proved. So are Newton convergence (|R| ≤ 1e-12) and grid convergence (see `../results/REPORT.md`).

State conventions in Lean: primitive state `Prim = (ρ, u, p, k, ω)`, conservative `Cons = (ρ, ρu, ρE, ρk, ρω)`,
face area vector `S` (3 components), mean-flow fluxes `MF = (mass, momentum, energy)`.

```lean
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [OfNat α 0] … [OfScientific α] [Transc α] [Ext α]
  [LT α] [LE α] [∀ a b : α, Decidable (a < b)] [∀ a b : α, Decidable (a ≤ b)]      -- ℝ or Float
def sabs (x e : α) : α := Transc.sqrt (x * x + e * e)                                  -- rans.sabs
```

`Ext` adds `tanh` (SST blending) and `pow` (Sutherland's `T^1.5`) to the core `Transc` class; at ℝ they are
Mathlib's `Real.tanh` and `x ^ y`, at Float they are libm's.

---

## 1. NURBS surface

**Rational basis** (`ratBasis_sum`, `ratBasis_nonneg`, `nurbs_eq_quotient`). For weights `w ≥ 0` and B-spline
values `N ≥ 0`, the rational functions `R_i = w_i N_i / Σ w_j N_j` sum to one and are non-negative, and
`Σ R_i P_i = (Σ w_i N_i P_i) / (Σ w_j N_j)`. *Why it matters:* the code evaluates the quotient form, and the
properties below are proved for the `Σ R_i P_i` form. *Proof:* `Finset.sum_div`, `div_self`, `smul_smul`.

**Convex hull, affine invariance** (`nurbs_mem_convexHull`, `nurbs_affine`). The surface lies in the convex
hull of its control points, and moving or scaling the whole control net moves the surface the same way.
*Why it matters:* a design that keeps the control net inside a box keeps the wing inside it, and the
planform transformation of the baseline (`mesh.baseline_params`) is exact. *Proof:* `Convex.sum_mem`; linearity
of sums.

**Exact shape derivatives** (`nurbs_ctrl_update`, `nurbs_ctrl_hasFDerivAt`, `nurbs_weight_hasDerivAt`).
Moving control point `j` by `d` moves the surface by exactly `R_j d` (the map is affine), so `∂S/∂P_j = R_j`.
For the weights, `∂S/∂w_j = N_j (P_j − S) / Σ w N`. *Why it matters:* these are the first links in the design
gradient chain, which autograd differentiates. The adjoint gradient is therefore exact back to the control net.
*Proof:* split the sum at `j` (`Finset.sum_ite_eq'`); the quotient rule `HasDerivAt.div`.

**The executed surface is the NURBS point** (`surfCoord_eq_nurbsPt`). `surfCoord` is what `nurbs_surface`
computes: the double sum `Σ_i Σ_j N_i M_j (w_ij P_ij)` over `Σ_i Σ_j N_i M_j w_ij`, as finite sums that run on
Float. At ℝ it equals `nurbsPt` over the index set `Fin nu × Fin nv` with weights `w_ij` and basis
`N_i M_j`. *Why it matters:* all the properties above therefore hold for the very function that the
differential test compares with the code (`nurbs`, `wingsurf`). *Proof:* `sumN_eq_sum`,
`Fintype.sum_prod_type`, `Fin.sum_univ_eq_sum_range`, then `ring` termwise.

**Tensor product** (`tensor_partition`). If `Σ N_i = 1` and `Σ M_j = 1` then `Σ_ij N_i M_j = 1`.

**Wing root on the symmetry plane** (`wing_root_on_symmetry_plane`). `wingPt` is `WingMesh.surface`: the 25
section basis functions with the last folded onto the first (closed trailing edge), and the root row's `y`
multiplied by 0 (`control_net`). Where only the root row of the spanwise basis is active (`M_j = 0` for `j ≥ 1`,
which holds at `v = 0` for clamped knots), the surface `y` is exactly 0 *for every design*. *Why it matters:* the
symmetry-plane boundary condition at `y = 0` stays consistent with the geometry for any optimiser step, and the
gradient of anything with respect to the root-row `y` is exactly zero. *Proof:* every term of the numerator is
`… · 0` or `0 · …` (`Finset.sum_eq_zero`).

## 2. Cox–de Boor B-splines

`bsp` is the textbook recursion with Lean's convention `x / 0 = 0`.

- `bsp_support`: `N_{i,p}(u) ≠ 0 ⇒ t_i ≤ u < t_{i+p+1}` for monotone knots (induction on `p`).
- `coxDeBoor_coeff`, `coxDeBoor_sum_step`, `coxDeBoor_partition`: summing one degree up gives the degree-`p`
  sum minus two boundary terms; when these vanish (interior of a clamped knot vector) the sum is unchanged.
- `bsp_zero_partition`: the degree-0 indicators sum to one on `[t_0, t_n)`. With `coxDeBoor_partition`, by
  induction, `Σ_i N_{i,p}(u) = 1`.

**The executed recursion is the textbook one** (`bspG_eq_bsp`, `bsp0_interior`). `bspG` is exactly what
`bspline_basis` runs: a term is added only when its knot difference is positive (`if a > 0`), and `bsp0`
applies the end-point rule (at `u ≥ t_last` the last non-empty span is 1). For monotone knots and `u` below the
last knot, `bspG` started from `bsp0` equals `bsp`. *Why it matters:* the guards are where hand-written B-spline
code usually goes wrong (repeated knots of clamped vectors give `0/0`). The theorem shows that skipping the term
is the same as the `x / 0 = 0` convention, under which partition of unity is proved. *Proof:* induction on `p`;
when the guard fails, the difference is `0` by monotonicity, and `div_zero`.

## 3. Hexahedral metrics: the geometric conservation law

`quadVec a b c d = ½ (c − a) × (d − b)` is the face area vector of `rans.quad_vector`. `Si`, `Sj`, `Sk` take the
four nodes of each face in the order of `rans.metrics`. `cellVol` is `⅓ Σ_faces S · x_f` (divergence theorem
applied to the position vector). `cellCtr` is the mean of the 8 nodes.

- `quad_vector_loop`: `½ (c − a) × (d − b) = ½ (a × b + b × c + c × d + d × a)`. The diagonal formula equals the
  polygon-loop formula, so adjacent cells sharing a face compute the same vector.
- `hex_gcl`, `metrics_gcl`: **for any 8 nodes** (curved, twisted, degenerate), the six face vectors of the cell
  as the code orients them sum to zero. *Why it matters:* this is the discrete geometric conservation law.
  Without it a uniform flow would not be a solution on a curved mesh (§4, `freestream_cell`).
  *Proof:* component-wise polynomial identity (`ext; simp; ring`).
- `cellVol_translate`: moving all nodes by a constant vector leaves the computed volume unchanged.
  *Why it matters:* the volume formula depends on absolute positions (`x_f`). Translation invariance holds
  only because the face vectors close. *Proof:* face vectors are translation invariant (`quadVec_translate`);
  the extra term `⅓ (Σ S) · c` vanishes by `metrics_gcl` (`linear_combination`).

## 4. State, viscosity, inviscid flux, free-stream preservation

- `prim_cons`: `prim ∘ cons` is the identity for `ρ ≠ 0`, `γ ≠ 1` (`field_simp; ring`). The two conversions in
  `rans.py` are mutually inverse, so the Newton unknowns and the fluxes describe the same state.
- `sutherland_pos`: Sutherland's viscosity in the solver's units is positive for positive temperature, Mach,
  `T∞` and Reynolds number (`Real.rpow_pos_of_pos`, `positivity`).
- `euler_flux_linear`, `euler_flux_sub`, `euler_flux_zero`: for a fixed state the physical inviscid flux is
  linear in the face vector.
- `freestream_cell`: with a uniform state, the physical fluxes through the six faces of any hexahedron sum to
  zero. *Why it matters:* together with `roe_consistent` and `muscl_uniform`, a uniform flow is an exact
  discrete solution of the convective operator on the curved wing mesh (checked numerically in
  `test_freestream_preserved`). *Proof:* linearity, then `hex_gcl`.

## 5. The Roe flux as executed

`roeFlux` is `rans.roe_flux` in its own operation order: the central part
`½ (m_L + m_R, m_L u_L + m_R u_R + (p_L + p_R) S, m_L H_L + m_R H_R)` (`roeCentral`), Roe averages with
square-root density weights (`roeAvg`, including `c̃² = (γ−1)(H̃ − ½|ũ|²)` and `c̃ = √c̃²`), and the dissipation
`roeDn` along `n = S/|S|`. The dissipation has three waves with *smoothed* eigenvalues `sabs(Uₙ ∓ c̃, ε_a c̃)`
and `sabs(Uₙ, ε_c c̃)` (entropy fix). The flux is `F_c − ½|S| D`. `roeTurb` is the k, ω convection with the Roe
mass flux and smooth upwinding `turbFlux`.

- `sabs_neg`, `sabs_ge_abs`, `sabs_pos`, `sabs_hasDerivAt`: the smoothed `|x|` is even, at least `|x|`,
  positive and differentiable. *Why it matters:* the entropy fix never removes dissipation, and the
  residual stays differentiable (a hypothesis of the adjoint theorem, §11).
- `roe_consistent`: equal left and right states give the physical flux `eulerFlux`. All jumps are zero, so the
  wave strengths `a₁ = (0 − ρ̃c̃·0)/(2c̃²)`, … vanish (`simp; ring`).
- `roeDn_odd`, `roeAvg_symm`, `area_neg`, **`roe_conservative`**: computed from cell R's side (states swapped,
  `S → −S`), the flux is exactly the negative of the flux computed from cell L's side. *Why it matters:* this
  is discrete conservation: what leaves one cell enters its neighbour, which is the hypothesis of
  `structured_conservation3`. *Proof:* the Roe averages are symmetric (commutativity of the weights); reversing
  `n` and the jumps swaps the acoustic waves `Uₙ − c̃ ↔ Uₙ + c̃` (`sabs_neg`) and negates every wave strength,
  so `D` is odd; the central part is odd; `ring` closes each component.
- `turb_flux_conservative`, `turb_flux_consistent`, `roe_turb_conservative`: the k, ω convection is
  antisymmetric and reduces to `m k` for equal states; with `roe_conservative` the k, ω fluxes of the full
  `roe_flux` are conservative too.

## 6. Wall, conservation, slit

- `wall_flux_no_mass`, `wall_flux_no_energy`, `wall_flux_no_turb`: the no-slip adiabatic wall face carries only
  pressure, `(0, p_w S, 0)`, and no k-ω convection.
- `force_eq_wall_flux`: the force on the body is minus the sum of the wall momentum fluxes (pressure +
  friction), as `WingSim.outputs` computes it.
- `structured_conservation3`: on a block periodic in `i` and bounded in `j`, `k`, the sum over all cells of the
  flux differences equals the boundary fluxes (periodic telescoping `Simulate.periodic_telescope` plus
  `Finset.sum_range_sub`).
- `slit_cancels`: on the zero-thickness sheet beyond the tip, each slit face is paired with its mirror (an
  involution) and antisymmetric fluxes cancel in the global balance (`Equiv.sum_comp`).

## 7. Viscous terms

- `stress_symm`, `viscous_dissipation_nonneg`: the Newtonian stress `τ = μ(G + Gᵀ − ⅔ tr G I)` used by
  `viscous_flux` is symmetric, and `τ : ∇u ≥ 0` for `μ ≥ 0`: viscosity only dissipates kinetic energy.
  *Proof:* the double sum equals `μ (Σ off-diagonal squares + ⅔ Σ (G_aa − G_bb)²)` (`ring`, `nlinarith`).
- `viscous_flux_odd`, `viscous_flux_no_mass`: the executed viscous flux (stress, heat flux `κ∇θ·S` with
  `κ = (μ/Pr + μ_t/Pr_t) γ/(γ−1)`, k-ω diffusion) is odd in `S`, so it is conservative across a face, and it
  carries no mass.
- `face_gradient_normal`: the face gradient `Ḡ + (j − Ḡ·t) t` has the compact difference `j` as its
  derivative along the cell-to-cell direction `t`.
- `wall_shear_dissipative`: the thin-layer wall shear does negative work on the first cell.
- `limited_correction_bound`: the limited non-orthogonal correction `c/√(1 + c²/a)` of the k, ω diffusion is
  bounded by `√a`. With `a = ψ² o²` the face diffusion keeps the sign of its compact part on skewed cells.

## 8. Smooth switches and the SST model

`rans.py` replaces `max`, `min`, `|·|` and the positive part by smooth versions, so that the residual is
differentiable. The closed forms are `smax = ½(a + b + √((a−b)² + e²))` and `smin = ½(a + b − √(…))`.

- `sqrt_ge_abs_sub`, `smax_ge_left`, `smax_ge_right`, `smin_le_left`, `smin_le_right`: `smax ≥ max`,
  `smin ≤ min`.
- `smax_sub_max_le`: the smoothing error is at most `√e²/2`. The code takes `e² ≈ rel² min(a², b²)` (`_e2`), so
  the model changes by at most `rel/2` of the smaller argument.
- `e2w_pos`: the executed width `e² = rel²a²b²/(a² + b² + 10⁻²⁸⁰) + 10⁻²⁸⁰` is strictly positive.
- **`smaxC_eq_smax`, `sminC_eq_smin`**: the code does not evaluate the closed form when it would cancel. For
  `a + b < 0`, `smax` returns `(ab − e²/4)/smin`, and for `a + b > 0`, `smin` returns `(ab − e²/4)/smax`. These
  theorems show the branches are *exactly* the closed forms (`smax · smin = ab − e²/4`), so the bounds above
  hold for what is executed. *Proof:* `div_eq_iff` (the denominator has the sign of `a + b`), then
  `linear_combination` with `(√s)² = s`.
- `spos_pos`: the smooth positive part `½(x + √(x² + e²))` is strictly positive (`k⁺`, `ω⁺` never vanish).
- Closed-form SST facts: `mut_nonneg` (`μ_t ≥ 0`), `F_blend_bounds` (`tanh x ∈ [0, 1)` for `x ≥ 0`),
  `blend_between` (blended constants lie between the two sets), `destruction_nonpos`, `Pk_le_limit`
  (production limiter).

**The executed SST cell** (`sstCell` = `sst_cell` + `sst_source`: `k⁺`, `ω⁺` with floors, `S²`, cross
diffusion `CD_kω`, the three arguments of `F₁`, `F₂`, `μ_t = ρ a₁ k⁺ / smax(a₁ ω⁺, S F₂)`, the limited
production and both sources):

- `sst_F1_bounds`, `sst_F2_bounds`: `F₁, F₂ ∈ [0, 1)` for *every* input (their arguments are even powers).
- `sst_sigk_between`: `σ_k` lies between `σ_k1` and `σ_k2`.
- `sst_wp_pos`: `ω⁺ > 0` whenever the floor is positive.
- `sst_mut_nonneg`: the executed eddy viscosity is non-negative (`ρ ≥ 0`, `a₁ > 0`, positive floors), in the
  turbulent and the laminar branch. *Why it matters:* a negative eddy viscosity would make the diffusion
  anti-dissipative and Newton would blow up. Here it cannot happen, whatever state Newton visits.
- `sst_Pk_le_limit`: the executed production never exceeds `10 β* ρ k⁺ ω⁺`.
- `sst_k_source_le_production`: the k source never exceeds the limited production (destruction ≥ 0).

**Preconditioner source** (`split_source_k_hasDerivAt`, `split_source_w_hasDerivAt`, `split_source_diag_pos`):
with production and cross diffusion frozen, the k and ω sources have strictly positive derivatives in their
own variable. The diagonal blocks of the smoother stay dominant at any CFL.

## 9. MUSCL reconstruction

`vanAlbada a b e = (a(b² + e) + b(a² + e))/(a² + b² + 2e)` and `muscl` (`W_L + ½ va(W_L − W_{L−1}, W_R − W_L,
ε²(W_L² + ref²))`, and the mirror for `W_R`) are `rans.vanalbada` and `rans.muscl`.

- `vanalbada_uniform`, `vanalbada_symm`, `muscl_consistent`, **`muscl_uniform`**: uniform data is
  reconstructed exactly (`muscl … w w w w = (w, w)`), and the limiter is symmetric in its two slopes. With
  `roe_consistent` this gives free-stream preservation of the second-order scheme.

## 10. Force coefficients

`coeffs` is `WingSim.outputs`: per wall face, `dF = −(wall · F_mom)` and `dF_p = −(p_w S) · wall`. Sums are
rotated with `e_D = (cos α, 0, sin α)` and `e_L = (−sin α, 0, cos α)`, the pitching moment is taken about
`(x_ref, 0, 0)`, and everything is divided by `q∞ S_ref` (and the MAC).

- `forces_rotation`: `CL² + CD² = (F_x² + F_z²)/(q S)²`. The coefficients are a rotation of the force, with
  no angle-dependent scaling error (`sin² + cos² = 1`).
- `forces_split`: `CD = CD_p + CD_f` exactly, as reported.
- `forces_inviscid`: if every wall momentum flux is pure pressure (no friction), then `CD = CD_p` and
  `CL = CL_p`. The friction part is exactly what the viscous wall flux adds.

## 11. The gradient theorems

**`rans_adjoint`** (instance of the core theorem `Simulate.adjoint_gradient`). Setting: `Q(b)` is the converged
RANS state for the design `b` (360 control-point coordinates and 120 weights, which enter through the NURBS
surface, the mesh, the metrics and the wall distance), so `R(Q(b), b) = 0`. `f ∈ {CL, CD, CM}`. If `λ`
solves the adjoint equation `λ ∘ R_Q = f_Q`, then the derivative of `b ↦ f(Q(b), b)` is `f_b − λ ∘ R_b`.

Hypotheses and how they are met:
- `hR`, `hf` (differentiability of the residual and outputs): every operation is smooth. `|·|`, `max`, `min`
  and the positive part are smoothed (§8, `sabs_hasDerivAt`). `tanh`, `sqrt` (of positive arguments), `exp` and
  `log` are smooth. The wall distance is the distance from each cell centre to one fixed wall triangle (its
  nearest triangle in the baseline design), which is C¹ in the mesh; a minimum over triangles re-selected for
  every design would have kinks where the nearest triangle switches (`../NOTES.md`). Smooth is not the same as
  mildly curved: the smoothing widths are small, so finite differences need small steps (`../NOTES.md`,
  "Gradient verification").
- `hQ` (differentiable solution map): implicit function theorem; `∂R/∂Q` is invertible at the solution, as
  GMRES converges on it.
- `hsol`: Newton converges to |R| ≤ 1e-12 (logs in `../results/`).
- `hadj`: the adjoint is solved by GMRES. It is not solved exactly, which the next theorem quantifies.

**`adjoint_inexact_error`**. If GMRES returns `λ` with `Aᵀλ = g + r`, then the computed gradient differs from the
exact one by exactly `r · w`, where `w` is the tangent `A w = −R_b`. A relative adjoint residual `ε` gives a
gradient error of at most `ε |g| |w|`. *Why it matters:* it turns the GMRES tolerance into a gradient-accuracy
statement. It is checked on real arrays in `test_adjoint_equals_tangent_and_inexact_identity`.

---

## 12. The differential test: is the Python the code that was proved?

Every definition above is written once, generically over the number type, in the solver's floating-point
operation order. `def main` at the bottom of the file serves 14 functions at `Float`. `../difftest.py` calls the
solver's **own** functions on the CPU (`bspline_basis`, `nurbs_surface`, `WingMesh.surface`, `quad_vector`,
`metrics`, `prim`, `cons`, `sutherland`, `roe_flux`, `muscl`, `viscous_flux`, `smax`/`smin`/`spos`/`sabs`,
`sst_cell` + `sst_source`, `WingSim.outputs`) and prints inputs and results as exact 64-bit patterns. The inputs
include random physical states, near-sonic faces where the entropy fix is active, both branches of the smooth
switches with arguments 12 orders of magnitude apart, laminar and turbulent SST cells, whole periodic and
non-periodic blocks, a real wing mesh, the real wing surface for baseline and perturbed designs, and the
wall-face fluxes of the solver's residual for three angles of attack. `simulate check` sends the inputs to
Lean and compares:

| function | cases | outputs bit-identical | largest difference (relative to the case's scale) |
|---|---|---|---|
| `bspline` (Cox–de Boor, degrees 1–3) | 420 | 2,765 / 2,765 | 0 |
| `nurbs` (surface point) | 80 | 86 / 240 | 1.1e-16 |
| `wingsurf` (the solver's wing surface) | 318 | 503 / 954 | 2.3e-17 |
| `quadvec` | 200 | 465 / 600 | 2.4e-16 |
| `metrics` (whole blocks: S_i, S_j, S_k, volume, centre) | 7 | 2,698 / 3,538 | 3.3e-16 |
| `prim`, `cons` | 200 + 200 | 2,800 / 2,800 | 0 |
| `sutherland` | 200 | 200 / 200 | 0 |
| `roe` (7 components) | 400 | 2,723 / 2,800 | 4.1e-16 |
| `muscl` | 1,050 | 2,100 / 2,100 | 0 |
| `viscous` | 300 | 2,100 / 2,100 | 0 |
| `smooth` (smax, smin, spos, sabs) | 400 | 1,592 / 1,600 | 3.3e-17 |
| `sst` (11 outputs) | 400 | 3,784 / 4,400 | 3.2e-16 |
| `forces` (CL, CD, CM, CD_p, CL_p, CD_f; 448 wall faces) | 6 | 0 / 36 | 1.2e-17 |

The remaining differences are round-off: torch reductions, `einsum` and vectorised `cross`/`pow`/`tanh` use a
different summation order or a different (1-ulp) libm path than Lean's left-to-right sums. The tolerance is
1e-12 of the case's scale, so a transcription error is caught unless its effect is at round-off level.

**Does it catch real bugs?** Eight plausible transcription bugs were planted in a copy of the solver. The
differential test failed on all eight, and all are kept as permanent tests
(`../tests/test_difftest_mutations.py`). The discretisation test suite (`../tests/test_discretisation.py`, the
tests that need no flow solve) missed seven of them: for each of those seven, all 13 of its tests still pass.

| planted bug | differential test | `test_discretisation.py` |
|---|---|---|
| Roe contact wave with the acoustic entropy-fix width | caught (`roe`) | missed |
| van Albada denominator `+ e` instead of `+ 2e` | caught (`muscl`) | caught |
| stress trace factor ⅓ instead of ⅔ | caught (`viscous`) | missed |
| SST `F₁ = tanh(arg₁²)` instead of `tanh(arg₁⁴)` | caught (`sst`) | missed |
| SST cross-diffusion factor 1 instead of 2 | caught (`sst`) | missed |
| k-face centre with a repeated node | caught (`metrics`) | missed |
| pitching-moment arm with the wrong sign | caught (`forces`) | missed |
| trailing-edge basis folded onto row 23 instead of 24 | caught (`wingsurf`) | missed |

**What remains outside it:** the residual *assembly* (ghost layers, Green–Gauss gradients, the face-gradient
correction and its k-ω limiter, wall and slit treatment as array code, the log-variable MUSCL wrapper in
`_axis_flux`), the mesh generator (`WingMesh.nodes`) and the wall distance. Lean does not see these. They are
tested numerically: free-stream preservation on the curved mesh, the global conservation identity, exact
wall fluxes, MMS truncation order 2 (mean flow) and 1 (k, ω), and exact preconditioner blocks. The torch
autograd/adjoint machinery is checked by adjoint = tangent (to 1e-10) and the Taylor test against finite
differences.

---

## Theorem ↔ code ↔ test

| Lean | code | executed by |
|---|---|---|
| `ratBasis_sum`, `ratBasis_nonneg`, `nurbs_eq_quotient`, `nurbs_mem_convexHull`, `nurbs_ctrl_update`, `nurbs_ctrl_hasFDerivAt`, `nurbs_weight_hasDerivAt` | `nurbs.nurbs_surface` | `test_nurbs_partition_convex_hull_and_derivatives` |
| `nurbs_affine` | `mesh.baseline_params` | `test_section_fit_and_planform` (planform reproduced) |
| `surfCoord_eq_nurbsPt`, `tensor_partition` | `nurbs_surface` | difftest `nurbs`, `wingsurf` |
| `wing_root_on_symmetry_plane` | `WingMesh.control_net`, `surface` | difftest `wingsurf` |
| `bsp_support`, `coxDeBoor_coeff`, `coxDeBoor_sum_step`, `coxDeBoor_partition`, `bsp_zero_partition` | `nurbs.bspline_basis` | `test_bspline_partition_of_unity` |
| `bspG_eq_bsp`, `bsp0_interior` | `bspline_basis` | difftest `bspline` |
| `quad_vector_loop` | `rans.quad_vector` | `test_quad_vector_loop`; difftest `quadvec` |
| `hex_gcl`, `metrics_gcl`, `cellVol_translate` | `rans.metrics` | `test_mesh_valid_gcl_and_slit`; difftest `metrics` |
| `prim_cons`, `sutherland_pos` | `rans.prim`, `cons`, `sutherland` | difftest `prim`, `cons`, `sutherland` |
| `euler_flux_linear`, `euler_flux_sub`, `euler_flux_zero`, `freestream_cell` | `rans.euler_flux`, `RANS.residual` | `test_freestream_preserved` |
| `sabs_neg`, `sabs_ge_abs`, `sabs_pos`, `sabs_hasDerivAt` | `rans.sabs` | `test_viscous_dissipation_and_switches`; difftest `smooth` |
| `roeDn_odd`, `roeAvg_symm`, `area_neg`, `roe_consistent`, `roe_conservative`, `turb_flux_conservative`, `turb_flux_consistent`, `roe_turb_conservative` | `rans.roe_flux` | `test_roe_consistent_and_conservative`; difftest `roe` |
| `wall_flux_no_mass`, `wall_flux_no_energy`, `wall_flux_no_turb` | `RANS._axis_flux` (wall faces) | `test_wall_flux_exact` |
| `force_eq_wall_flux`, `forces_rotation`, `forces_split`, `forces_inviscid` | `WingSim.outputs` | `test_forces_sane`; difftest `forces` |
| `structured_conservation3`, `slit_cancels` | `RANS.residual` | `test_conservation_identity`, `test_mesh_valid_gcl_and_slit` |
| `stress_symm`, `viscous_dissipation_nonneg`, `viscous_flux_odd`, `viscous_flux_no_mass` | `rans.viscous_flux` | `test_viscous_dissipation_and_switches`; difftest `viscous` |
| `face_gradient_normal`, `wall_shear_dissipative`, `limited_correction_bound` | `RANS._axis_flux` | proved only (MMS order in `test_mms_truncation_order`) |
| `sqrt_ge_abs_sub`, `smax_ge_left`, `smax_ge_right`, `smin_le_left`, `smin_le_right`, `smax_sub_max_le`, `spos_pos` | `rans.smax`, `smin`, `spos` | `test_viscous_dissipation_and_switches`; difftest `smooth` |
| `e2w_pos`, `smaxC_eq_smax`, `sminC_eq_smin` | `rans._e2`, `smax`, `smin` | difftest `smooth` |
| `mut_nonneg`, `F_blend_bounds`, `blend_between`, `destruction_nonpos`, `Pk_le_limit` | `rans.sst_cell`, `sst_source` | proved only (closed forms) |
| `sst_F1_bounds`, `sst_F2_bounds`, `sst_sigk_between`, `sst_wp_pos`, `sst_mut_nonneg`, `sst_Pk_le_limit`, `sst_k_source_le_production` | `sst_cell`, `sst_source` | difftest `sst` |
| `split_source_k_hasDerivAt`, `split_source_w_hasDerivAt`, `split_source_diag_pos` | `rans.sst_source_split` | `test_preconditioner_blocks_exact_and_multigrid` |
| `vanalbada_uniform`, `vanalbada_symm`, `muscl_consistent`, `muscl_uniform` | `rans.vanalbada`, `muscl` | `test_freestream_preserved`; difftest `muscl` |
| `rans_adjoint` | `WingSim.gradients` | `test_adjoint_equals_tangent_and_inexact_identity`; Taylor test in `simulate check` |
| `adjoint_inexact_error` | GMRES tolerance in `solver.adjoint_solve` | `test_adjoint_equals_tangent_and_inexact_identity` |

## Checking it yourself

```bash
simulate lean examples/rans3d/proofs/RANS3D.lean   # compiles and lists every theorem with its axioms
python examples/rans3d/difftest.py | head            # the cases (bit patterns) sent to Lean
simulate check examples/rans3d                      # Lean + PROOF.md + differential test + tests + validation + Taylor test
```
