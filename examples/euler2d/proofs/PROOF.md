# What the Lean proof of the hydrofoil solver says, and why it matters

`Euler2D.lean` holds 21 theorems and 7 helper lemmas about the Euler solver in `../solver.py`. The proofs
build on the simulate core library (`lean/Simulate/Core`) and Mathlib. Lean's kernel checks every step.
`simulate check` also confirms that each theorem depends only on Lean's three standard axioms (`propext`,
`Classical.choice`, `Quot.sound`), so nothing is assumed with `sorry` or an `axiom`.

You do not need to read Lean to follow this document. Each section gives the claim in plain words, why it
matters for the simulation, the idea of the proof, and the Lean statement.

---

## 0. What is and is not proved

```
 physics (incompressible Euler) ──► discrete scheme (fluxes, BCs, residual, CL/CD) ──► solver code (Python/torch)
                                     ▲ written ONCE in Lean, generic over the number type
                                     ├─ at ℝ:     the theorems below are PROVED about it
                                     └─ at Float: the same definitions are RUN and compared with the
                                                  solver's own functions on 708 cases (differential test, §11)
```

- **Proved:** properties of the *discrete scheme*: the flux, the dissipation, the wall and far-field boundary
  conditions, **the complete residual as the solver assembles it** (neighbours, periodic seam, ghost cells),
  lift/drag/moment, the Bézier curve. Also proved: the theorem that makes the adjoint gradient the true
  derivative of the discrete model.
- **Checked by the differential test, not proved:** that the Python code computes those same definitions. The
  test does not take this on trust: `simulate check` evaluates the Lean definitions on floating-point numbers and
  compares them with the solver's own methods on 708 inputs, bit by bit (§11). On the hydrofoil, 10,113 of
  10,230 outputs are bit-identical, and the rest differ by at most 2e-16 relative (summation order). Seven
  deliberately planted transcription bugs were all caught. Five of them passed every numerical test.
- **Not proved:** floating-point round-off (it is measured: Lean-on-Float and the solver agree to 1e-16),
  Newton convergence (measured: |R| < 1e-13), and convergence of the discrete solution to the exact PDE solution
  (measured with a grid study and a panel method).

The model in Lean uses: state `q = (p, u, v)` (kinematic pressure, velocity), density 1, and each cell face
described by its area-weighted normal `S = (sx, sy)`.

```lean
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [OfNat α 0] … [Transc α]   -- ℝ or Float
def Un (q : V3 α) (S : V2 α) : α := q.2.1 * S.1 + q.2.2 * S.2                      -- volume flux u·S
def flux (q : V3 α) (S : V2 α) : V3 α :=
  (Un q S, q.2.1 * Un q S + q.1 * S.1, q.2.2 * Un q S + q.1 * S.2)                  -- mass, x-, y-momentum
```

---

## 1. The flux (`flux_linear`)

**Claim.** For a fixed flow state, the flux through a face is a *linear* function of the face normal:
`flux q (a•S + b•T) = a•flux q S + b•flux q T`.

**Why it matters.** It is the hinge of free-stream preservation (§4): the flux through the faces of a closed cell
adds up exactly like the face normals do.

**Proof idea.** Every component is a polynomial of degree 1 in `S`. Lean packages `flux q` as a linear map
`fluxLin q` (checking additivity and homogeneity with `ring`), and the theorem then follows from linearity.

---

## 2. The numerical flux is consistent (`numFlux_consistent`)

The solver's flux between two cells is a central average plus Jameson's 4th-difference dissipation, acting on
the scaled variables `(p/β, u, v)`:

```lean
def numFlux (β ε lam : ℝ) (qLL qL qR qRR : State) (S : Normal) : State :=
  (1/2 : ℝ) • (flux qL S + flux qR S)
    + (ε * lam) • (scaled β qRR - 3 • scaled β qR + 3 • scaled β qL - scaled β qLL)
```

**Claim.** If all four cells hold the same state `q`, then `numFlux … q q q q S = flux q S`.

**Why it matters.** This is *consistency*: the scheme reproduces the exact physical flux when the solution is
locally uniform. A scheme without it converges to the wrong equations.

**Proof idea.** The dissipation stencil has coefficients `1 − 3 + 3 − 1 = 0`, so it vanishes (`abel`), and
`½(F + F) = F`.

## 3. The numerical flux is conservative (`numFlux_conservative`)

**Claim.** `numFlux qRR qR qL qLL (−S) = −numFlux qLL qL qR qRR S`. Looking at the same face from the other side
(neighbours mirrored, normal reversed) gives exactly the negative flux.

**Why it matters.** Whatever leaves one cell enters its neighbour, to the last bit of the formula. No mass or
momentum is created or destroyed inside the domain. §5 builds on this.

**Proof idea.** `flux q (−S) = −flux q S` (linearity, §1), and the 4th-difference stencil is antisymmetric
under mirroring; `ring` closes it component by component. A companion theorem, `lam_symm`, shows both sides
also compute the *same* dissipation coefficient: the face average is symmetric, and `Uₙ` only enters squared.

---

## 4. Uniform flow is an exact solution (`freestream_exact`)

**Claim.** For any cell (any closed polygon with vertices `(X k, Y k)`) and any uniform state `q`, the sum of the
numerical fluxes over its faces is zero.

```lean
theorem freestream_exact (n : ℕ) [NeZero n] (X Y : ZMod n → ℝ) (q : State) (β ε : ℝ) (lam : ZMod n → ℝ) :
    ∑ k, numFlux β ε (lam k) q q q q (edgeNormal n X Y k) = 0
```

**Why it matters.** On a curved, stretched, skewed body-fitted mesh, a careless scheme makes spurious flow out of
nothing: uniform flow would not stay uniform. Here no mesh distortion can do that. This is the discrete
*geometric conservation law* (GCL).

**Proof idea.** By §2 each face contributes `flux q S_k`, which is linear in `S_k` (§1), so the sum is
`flux q (Σ S_k)`. The core lemma `Simulate.closed_normals_sum_zero` shows that the edge normals of any closed
polygon sum to zero: the sum telescopes around the polygon, using sums over `ZMod n` so the last vertex wraps to
the first.

---

## 5. Global conservation of the assembled residual (`residual_conservation`)

**Claim.** Lean contains the residual *exactly as the solver assembles it*: `resid F i j = Fxi(i+1) − Fxi(i) +
Feta(j+1) − Feta(j)`, built from the face fluxes (`Fxi`, `Feta`). Those include the periodic neighbour indexing
`(i ± 1) mod ni` across the wake cut, the linear-extrapolation ghost cells at the wall and at the far field
(`Wr`), the wall flux at `j = 0` and the far-field flux at `j = nj`. For any flow field, its sum over all cells
equals `Σ_i (Feta i nj − Feta i 0)`, the far-field flux minus the wall flux.

**Why it matters.** At a converged solution every residual is zero. So **the force the fluid exerts on the foil
(through the wall flux) equals the momentum flux through the far field, exactly, at the discrete level.** Lift
cannot leak away in the interior. And this is proved for the very assembly that the differential test (§11)
compares with `solver.residual` on whole grids.

**Proof idea.** Swap the order of summation. The `ξ` part telescopes to zero around the periodic direction
(core lemma `Simulate.mod_telescope`: `Σ_{i<n} (f((i+1) mod n) − f i) = 0`). The `η` part telescopes along each
radial line to last minus first (`Finset.sum_range_sub`).

---

## 6. The wall, the force, and lift/drag

- `wall_no_penetration`: the slip-wall flux `(0, p_w sx, p_w sy)` carries **zero mass** through the foil
  surface. The proof is `rfl`: true by definition, so the code cannot "leak" through the wall.
- `uniform_pressure_zero_force`: if the wall-face normals are the edge normals of the closed surface polygon
  (as the solver builds them) and the wall pressure is the same constant everywhere, the force
  `F = −Σ p_w S_k` (`forceX`, `forceY`) on the body is **zero**. So CL and CD do not depend on the arbitrary pressure level
  (`p∞ = 0` in the code); only pressure differences produce force. The proof is periodic telescoping
  (`mod_telescope`) of the edge vectors.
- `coeffs_rotation`: `CL² + CD² = (Fx² + Fy²)/q²`. Lift and drag are the force rotated into wind axes by the
  angle of attack: a rotation, with no scaling or mixing errors. The proof uses `sin² α + cos² α = 1` with
  `linear_combination`.

---

## 7. Smoothness and stability of the dissipation

- `smoothAbs_hasDerivAt`: the code uses `√(Uₙ² + δ)` in place of `|Uₙ|` in the dissipation coefficient. For
  `δ > 0` this is differentiable everywhere, with derivative `x/√(x² + δ)`. **Why it matters:** the adjoint theorem
  (§10) needs a differentiable residual, and a true `|·|` would make the residual non-differentiable wherever the
  flow is exactly tangent to a face.
- `lam_pos`: the dissipation coefficient `√(Uₙ² + δ|S|²) + √(Uₙ² + β|S|²)` is strictly positive on every real
  face. The dissipation therefore never acts with the wrong sign.
- `jst_dissipative`: for `ε, λ ≥ 0`, `0 ≤ ε λ Σᵢ wᵢ (δ⁴w)ᵢ` on a periodic line. The 4th-difference dissipation
  **removes** discrete energy and never adds it, which is what damps odd-even oscillations. The proof is two
  summations by parts (core lemma `Simulate.fourth_difference_energy`): `Σ w·δ²(δ²w) = Σ (δ²w)² ≥ 0`. A further core
  lemma (`Simulate.jst_flux_difference`) shows the code's face form `w_{i+2} − 3w_{i+1} + 3w_i − w_{i−1}`
  differences to exactly `δ⁴w`, and `jst_eq_core` shows the solver's stencil `jst` *is* that face form.

---

## 8. The far-field boundary condition is physically exact

At 30 chords the solver imposes the free stream plus the flow of a point vortex at the quarter chord, whose
circulation `Γ = CL/2` is solved together with the flow (Kutta–Joukowski). Pressure comes from Bernoulli.

```lean
def uFar (α g a x y : ℝ) : ℝ := Real.cos α + g * y / ((x - a) ^ 2 + y ^ 2)
def vFar (α g a x y : ℝ) : ℝ := Real.sin α - g * (x - a) / ((x - a) ^ 2 + y ^ 2)      -- g = Γ / 2π
```

- `farfield_divergence_free`: `∂u/∂x + ∂v/∂y = 0` everywhere except at the vortex. The imposed flow is
  **incompressible**.
- `farfield_irrotational`: `∂v/∂x − ∂u/∂y = 0` there too. With the Bernoulli pressure this makes it an exact
  steady incompressible Euler solution.

- `farState_u`, `farState_v`: the far-field state *as executed* (`farState`, which takes the angle in degrees
  and the circulation Γ, as the solver does) is exactly this `uFar`/`vFar` with `α = αdeg·π/180`,
  `g = Γ/(2π)` and the vortex at the quarter chord.

**Why it matters.** The boundary does not impose anything that conflicts with the equations inside.
(The plain free-stream condition we started with gave three times more spurious drag; see `../LEARNINGS.md`.)

**Proof idea.** The helper lemmas `du_dx`, `dv_dy`, `du_dy`, `dv_dx` compute the four partial derivatives with
Mathlib's derivative rules (quotient and constant rules, `hd_x` and `hd_y` for the derivative of
`(x−a)² + y²`). `r2_ne` shows that the denominator vanishes only at the vortex. The sums then reduce to `0` by
`ring` / `field_simp`.

---

## 9. The shape parameterisation

The upper and lower surfaces are degree-6 Bézier curves. The executed coordinate function is
`bez n P t = Σ_k C(n,k) tᵏ (1−t)ⁿ⁻ᵏ P k` (with powers and sums written so they also run on floats), and
`bez_eq_core` proves it equals the core library's `Simulate.bezier`. Every core theorem then applies.

- `foil_edges_fixed`: if the first and last control ordinates are 0 (leading edge `(0,0)`, trailing edge
  `(1,0)`), the curve passes through both, **for every design**. The optimiser can move the 10 free ordinates
  however it likes; the chord and the edges stay put. (Core: `Simulate.bezier_zero` and `bezier_one`, from the
  Bernstein basis being `1` or `0` at the ends.)
- `foil_shape_derivative`: moving control point `j` moves the surface point at parameter `t` by exactly
  `b_{6,j}(t)` times the displacement. Formally, the Fréchet derivative is `b_{6,j}(t) • id`. This is the
  geometric part of the shape gradient. Because the curve is linear in its control points, the derivative is
  exact, not a linearisation. (Core: `Simulate.bezier_update` and `bezier_hasFDerivAt_ctrl`; partition of unity
  `bernstein_sum` via the binomial theorem.)

---

## 10. The gradients are correct (`hydrofoil_adjoint`)

This is the central theorem behind the gradients `dCL/dp`, `dCD/dp` and `dCM/dp` that the example reports.

**Setting.** Let `u = (Q, Γ)` be all `N` discrete unknowns, and `p` the `m` parameters (10 control ordinates and
α). The solver finds `u(p)` with `R(u(p), p) = 0`. An output is `f(u, p)` (CL, CD or CM). The code then:
1. solves the **adjoint equation** `(∂R/∂u)ᵀ λ = ∂f/∂u` with one sparse LU of the transposed Jacobian;
2. returns `∂f/∂p − λᵀ ∂R/∂p`.

**Claim.** That vector **is** the derivative of the map `p ↦ f(u(p), p)`. It is exact for the discrete model,
and it does not depend on how many parameters there are.

```lean
theorem hydrofoil_adjoint ... (hR : HasFDerivAt R DR (Q b₀, b₀)) (hf : HasFDerivAt f Df (Q b₀, b₀))
    (hQ : HasFDerivAt Q dQ b₀) (hsol : ∀ b, R (Q b, b) = 0) (hadj : lam.comp (dState DR) = dState Df) :
    HasFDerivAt (fun b => f (Q b, b)) (dParam Df - lam.comp (dParam DR)) b₀
```

(`hadj : λ ∘ R_u = f_u` is the adjoint equation `R_uᵀ λ = f_u` written with linear functionals.)

**Proof idea** (core theorem `Simulate.adjoint_gradient`, valid in any real normed spaces):
1. `b ↦ R(u(b), b)` is identically zero, so its derivative is zero. By the chain rule that derivative is
   `R_u ∘ u' + R_p`, which gives the *state sensitivity* `R_u ∘ u' = −R_p` (`Simulate.state_sensitivity`, using
   uniqueness of Fréchet derivatives).
2. By the chain rule the derivative of `f(u(b), b)` is `f_u ∘ u' + f_p`.
   Substituting `f_u = λ ∘ R_u` gives `λ ∘ (R_u ∘ u') + f_p = −λ ∘ R_p + f_p`.

**Hypotheses, and how each is met:**
- `hR`, `hf`: the residual and outputs are differentiable. They are compositions of polynomials, quotients and
  the smoothed square root (§7). There is no `|·|`, `max` or branch.
- `hQ`: the solution map is differentiable. This follows from the implicit function theorem when `∂R/∂u` is
  invertible, which the successful sparse LU factorisation shows numerically at the computed solution.
- `hsol`: `R = 0` holds to |R| < 1e-13.

**Companion results in the core library:**
- `Simulate.adjoint_eq_tangent` / `adjoint_component`: the adjoint result equals the *forward* (tangent) result,
  `∂f/∂p_k + (∂f/∂u)·w_k` with `R_u w_k = −∂R/∂p_k`. The code computes both, and they agree to 2e-12.
- `Simulate.unsteady_adjoint`: the corresponding theorem for time-stepping solvers, for future unsteady problems.

---

## 11. The differential test: is the Python the code that was proved?

Every definition above is written once, generically over the number type, in the order of the solver's
floating-point operations. The theorems use it at `ℝ`. `def main` at the bottom of the file serves the same
definitions at `Float` (Lean's IEEE-754 doubles): `flux`, `farstate`, `residual`, `outputs` (CL, CD, CM) and
`bezier`.

`../difftest.py` calls **the solver's own methods** (`_flux`, `farfield_state`, `residual`, `outputs`,
`surface`) on 708 inputs and prints them with the results as exact 64-bit patterns. These include random
states and normals, three grid sizes, vortex far field on and off, and free-stream, perturbed and random flow
fields. `simulate check` sends the inputs to Lean and compares:

| function | cases | outputs bit-identical | largest difference (relative to the case's scale) |
|---|---|---|---|
| `flux` | 300 | 900 / 900 | 0 |
| `farstate` | 140 | 420 / 420 | 0 |
| `residual` (whole grids: 10×4, 20×6, 40×8) | 18 | 8,613 / 8,640 | 1.7e-16 |
| `outputs` (CL, CD, CM) | 10 | 11 / 30 | 2.2e-17 |
| `bezier` (every surface node, x and y) | 240 | 120 / 240 | 1.9e-17 |

The remaining differences are round-off from a different summation order (torch reductions and matmul vs.
Lean's left-to-right sums). The tolerance is 1e-12 of the case's scale, so a transcription error is caught
unless its effect is at round-off level.

**Does it catch real bugs?** Seven plausible transcription bugs were planted in a copy of `solver.py`. The
differential test failed on all seven. The 12 numerical tests and the gradient checks missed five of them,
because each gives a converged, self-consistent, but *different* scheme:

| planted bug | differential test | numerical tests |
|---|---|---|
| wall pressure extrapolated from cell j = 2 instead of j = 1 | caught (`residual`) | missed |
| sign of `W_{L−1}` in the JST stencil | caught | caught |
| periodic neighbour rolled the wrong way | caught | caught |
| sign of the vortex v-component in the far field | caught (`farstate`, `residual`) | missed |
| zero-order instead of linear ghost cell | caught | missed |
| far-field dissipation factor 1.0 instead of 0.5 | caught | missed |
| pitching moment taken about c/3 instead of c/4 | caught (`outputs`) | missed |

Four of these are kept as permanent tests (`../tests/test_difftest_mutations.py`). The producer can be written
in any language: it only prints lines `fn <arg bits> ; <expected bits>` (see `simulate_everything/difftest.py`).

**What remains outside it:** the mesh generator and the metrics (`mesh`, `metrics`) are *inputs* to the
residual case, not compared against Lean. Their key property, closed cells (GCL), is checked by
`test_mesh_valid_and_gcl`. The torch autograd/adjoint machinery is checked by adjoint = tangent = finite
differences, not by Lean.

---

## Theorem ↔ code ↔ test

| Lean | code (`solver.py`) | executed in `tests/test_hydrofoil.py` |
|---|---|---|
| `flux_linear`, `numFlux_consistent` | `_flux`, `face_fluxes` | `test_numflux_consistent_and_wall`; difftest `flux`, `residual` |
| `numFlux_conservative`, `lam_symm`, `residual_conservation` | `face_fluxes`, `residual` | `test_conservation_identity`; difftest `residual` |
| `freestream_exact` (+ GCL) | `metrics`, `residual` | `test_freestream_exact`, `test_mesh_valid_and_gcl` |
| `wall_no_penetration` | `F_wall` | `test_numflux_consistent_and_wall` |
| `uniform_pressure_zero_force`, `coeffs_rotation` | `outputs` | `test_uniform_pressure_zero_force`; difftest `outputs` |
| `smoothAbs_hasDerivAt`, `lam_pos`, `jst_eq_core`, `jst_dissipative` | `_lam`, `eps4` term | difftest `residual` (the code computes these definitions); the properties themselves are proved only |
| `farState_u`, `farState_v`, `farfield_divergence_free`, `farfield_irrotational` | `farfield_state` | difftest `farstate`; `test_lift_matches_panel_method` (Γ = CL/2) |
| `bez_eq_core`, `foil_edges_fixed`, `foil_shape_derivative` | `control_points`, `surface` | `test_foil_edges_fixed`; difftest `bezier` |
| `hydrofoil_adjoint` | `gradients` → `simulate_everything.numerics.steady.adjoint_gradients` | `test_adjoint_equals_tangent`, `test_adjoint_vs_finite_differences` |

## Checking it yourself

```bash
simulate lean examples/euler2d/proofs/Euler2D.lean     # compiles and lists every theorem with its axioms
simulate check examples/euler2d                          # Lean + PROOF.md + differential test + tests + Taylor test
```
