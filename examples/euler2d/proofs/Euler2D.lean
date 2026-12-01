import Simulate

/-!
# Correctness of the hydrofoil Euler solver (`examples/euler2d/solver.py`)

Every definition below is written **once, generically over the scalar type `α`**, following the
solver's floating-point operation order. The theorems are proved at `α := ℝ`. The *same* definitions are
run at `α := Float` by `main` (bottom of the file), which `simulate check` drives with the cases printed
by `../difftest.py` and compares bit pattern by bit pattern with the solver (differential test). So the
definitions that are proved here are the ones checked against the code, with no hand-written third copy.

State `q = (p, u, v)`, area-weighted face normal `S = (sx, sy)`, `ρ = 1`.

| theorem | statement | code |
|---|---|---|
| `flux_linear` | the physical flux is linear in the face normal | `Euler2D._flux` |
| `numFlux_consistent` | central + JST flux of a uniform state = physical flux | `face_fluxes` |
| `numFlux_conservative`, `lam_symm` | the flux leaving L through S equals the flux entering R | `face_fluxes` |
| `freestream_exact` | uniform flow gives zero residual in every closed cell | `face_fluxes` |
| `residual_conservation` | Σ of the *assembled* residual = Σ (far-field − wall) fluxes | `residual` |
| `wall_no_penetration` | the slip wall carries no mass flux | `F_wall` |
| `uniform_pressure_zero_force` | constant pressure gives zero force on the closed foil | `outputs` |
| `coeffs_rotation` | (CL, CD) is a rotation of (Fx, Fy): CL² + CD² = (Fx² + Fy²)/q² | `outputs` |
| `smoothAbs_hasDerivAt` | the smoothed `|Uₙ|` is differentiable ⇒ R is C¹ | `_lam` |
| `lam_pos` | the spectral radius is positive | `_lam` |
| `jst_eq_core`, `jst_dissipative` | the JST face stencil is the core one; it removes discrete energy | `eps4 * lam * (...)` |
| `farState_u`, `farState_v`, `farfield_divergence_free`, `farfield_irrotational` | the executed far-field state is free stream + vortex Γ = CL/2: an exact incompressible, irrotational flow | `farfield_state` |
| `bez_eq_core`, `foil_edges_fixed`, `foil_shape_derivative` | the executed Bézier curve is the core one; LE/TE fixed; ∂point/∂P_j = Bernstein b_{n,j}(t) | `surface`, `mesh` |
| `hydrofoil_adjoint` | adjoint gradient = total derivative of CL/CD/CM w.r.t. every parameter | `gradients` |
-/

namespace Euler2D

open Simulate Finset BigOperators

noncomputable section

/-! ## Definitions (generic: ℝ for proofs, Float for the differential test) -/

abbrev V3 (α : Type) := α × α × α
abbrev V2 (α : Type) := α × α

section Generic
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α]
  [OfNat α 0] [OfNat α 1] [OfNat α 2] [OfNat α 3] [OfNat α 4] [OfNat α 180] [Transc α]

/-- Normal velocity `u·S`. -/
def Un (q : V3 α) (S : V2 α) : α := q.2.1 * S.1 + q.2.2 * S.2

/-- Artificial-compressibility Euler flux through `S`: `(u·S, u (u·S) + p sx, v (u·S) + p sy)`. -/
def flux (q : V3 α) (S : V2 α) : V3 α :=
  (Un q S, q.2.1 * Un q S + q.1 * S.1, q.2.2 * Un q S + q.1 * S.2)

/-- Scaled variables `(p/β, u, v)` on which the dissipation acts. -/
def scaled (β : α) (q : V3 α) : V3 α := (q.1 / β, q.2.1, q.2.2)

/-- Face average `½ (a + b)`. -/
def avg (a b : V3 α) : V3 α := ((1 / 2) * (a.1 + b.1), (1 / 2) * (a.2.1 + b.2.1), (1 / 2) * (a.2.2 + b.2.2))

/-- Smoothed spectral radius `√(Uₙ² + δ|S|²) + √(Uₙ² + β|S|²)`. -/
def lamOf (δ β : α) (q : V3 α) (S : V2 α) : α :=
  Transc.sqrt (Un q S * Un q S + δ * (S.1 * S.1 + S.2 * S.2))
    + Transc.sqrt (Un q S * Un q S + β * (S.1 * S.1 + S.2 * S.2))

/-- JST 4th-difference face stencil `w_{R+1} − 3 w_R + 3 w_L − w_{L−1}`. -/
def jst (wRR wR wL wLL : α) : α := wRR - 3 * wR + 3 * wL - wLL

/-- Interior face flux: central average + `ε λ ×` JST stencil of the scaled variables. -/
def numFlux (ε lam : α) (qL qR wLL wL wR wRR : V3 α) (S : V2 α) : V3 α :=
  ((1 / 2) * ((flux qL S).1 + (flux qR S).1) + ε * lam * jst wRR.1 wR.1 wL.1 wLL.1,
   (1 / 2) * ((flux qL S).2.1 + (flux qR S).2.1) + ε * lam * jst wRR.2.1 wR.2.1 wL.2.1 wLL.2.1,
   (1 / 2) * ((flux qL S).2.2 + (flux qR S).2.2) + ε * lam * jst wRR.2.2 wR.2.2 wL.2.2 wLL.2.2)

/-- Wall pressure by linear extrapolation `3/2 p₀ − 1/2 p₁`. -/
def wallP (p0 p1 : α) : α := (3 / 2) * p0 - (1 / 2) * p1

/-- Slip-wall flux: pressure only. -/
def wallFlux (pw : α) (S : V2 α) : V3 α := (0, pw * S.1, pw * S.2)

/-- Far-field state at `(x, y)`: free stream at `αdeg` degrees + point vortex `Γ = z` at `(1/4, 0)`,
Bernoulli pressure. -/
def farState (αdeg z x y : α) : V3 α :=
  let a := αdeg * (Transc.pi / 180)
  let g := z / (2 * Transc.pi)
  let dx := x - 1 / 4
  let r2 := dx * dx + y * y
  let u := Transc.cos a + g * y / r2
  let v := Transc.sin a - g * dx / r2
  ((1 / 2) * (1 - u * u - v * v), u, v)

/-- Far-field face flux: Rusanov flux towards the far-field state. -/
def farFlux (δ β : α) (qL qI : V3 α) (S : V2 α) : V3 α :=
  let k := (1 / 2) * lamOf δ β (avg qL qI) S
  ((1 / 2) * ((flux qL S).1 + (flux qI S).1) - k * ((scaled β qI).1 - (scaled β qL).1),
   (1 / 2) * ((flux qL S).2.1 + (flux qI S).2.1) - k * ((scaled β qI).2.1 - (scaled β qL).2.1),
   (1 / 2) * ((flux qL S).2.2 + (flux qI S).2.2) - k * ((scaled β qI).2.2 - (scaled β qL).2.2))

/-- Everything the residual of one O-grid flow field depends on (cells `i < ni` around, `j < nj` out). -/
structure Flow (α : Type) where
  ni : ℕ
  nj : ℕ
  Q : ℕ → ℕ → V3 α            -- cell states
  Sxi : ℕ → ℕ → V2 α          -- ξ-face normals, face i between cells i-1 and i
  Seta : ℕ → ℕ → V2 α         -- η-face normals, j = 0 wall … j = nj far field
  xm : ℕ → α                  -- far-field face midpoints
  ym : ℕ → α
  β : α
  ε : α
  δ : α
  αdeg : α
  z : α                       -- circulation Γ

variable (F : Flow α)

def nxt (i : ℕ) : ℕ := (i + 1) % F.ni
def prv (i : ℕ) : ℕ := (i + F.ni - 1) % F.ni
def W (i j : ℕ) : V3 α := scaled F.β (F.Q i j)

/-- Scaled variables along a radial line with linear-extrapolation ghosts; `k = j + 1`. -/
def Wr (i k : ℕ) : V3 α :=
  if k = 0 then
    (2 * (W F i 0).1 - (W F i 1).1, 2 * (W F i 0).2.1 - (W F i 1).2.1, 2 * (W F i 0).2.2 - (W F i 1).2.2)
  else if k = F.nj + 1 then
    (2 * (W F i (F.nj - 1)).1 - (W F i (F.nj - 2)).1, 2 * (W F i (F.nj - 1)).2.1 - (W F i (F.nj - 2)).2.1,
     2 * (W F i (F.nj - 1)).2.2 - (W F i (F.nj - 2)).2.2)
  else W F i (k - 1)

/-- ξ-face flux, from cell `prv i` into cell `i`. -/
def Fxi (i j : ℕ) : V3 α :=
  numFlux F.ε (lamOf F.δ F.β (avg (F.Q (prv F i) j) (F.Q i j)) (F.Sxi i j)) (F.Q (prv F i) j) (F.Q i j)
    (W F (prv F (prv F i)) j) (W F (prv F i) j) (W F i j) (W F (nxt F i) j) (F.Sxi i j)

/-- η-face flux, from cell `j-1` into cell `j` (wall at `j = 0`, far field at `j = nj`). -/
def Feta (i j : ℕ) : V3 α :=
  if j = 0 then wallFlux (wallP (F.Q i 0).1 (F.Q i 1).1) (F.Seta i 0)
  else if j = F.nj then
    farFlux F.δ F.β (F.Q i (F.nj - 1)) (farState F.αdeg F.z (F.xm i) (F.ym i)) (F.Seta i F.nj)
  else
    numFlux F.ε (lamOf F.δ F.β (avg (F.Q i (j - 1)) (F.Q i j)) (F.Seta i j)) (F.Q i (j - 1)) (F.Q i j)
      (Wr F i (j - 1)) (Wr F i j) (Wr F i (j + 1)) (Wr F i (j + 2)) (F.Seta i j)

/-- Cell residual = Σ fluxes out of cell `(i, j)` (as assembled by the solver). -/
def resid (i j : ℕ) : V3 α := Fxi F (nxt F i) j - Fxi F i j + Feta F i (j + 1) - Feta F i j

/-- Pressure force on the foil from the wall cells, and the coefficients (`q = ½`). -/
structure Wall (α : Type) where
  ni : ℕ
  p0 : ℕ → α                  -- pressure in wall cells (j = 0)
  p1 : ℕ → α                  -- pressure in the next cells (j = 1)
  S : ℕ → V2 α                -- wall-face normals (into the fluid)
  xf : ℕ → α                  -- wall-face midpoints
  yf : ℕ → α
  αdeg : α

def forceX (B : Wall α) : α := -sumN (fun i => wallP (B.p0 i) (B.p1 i) * (B.S i).1) B.ni
def forceY (B : Wall α) : α := -sumN (fun i => wallP (B.p0 i) (B.p1 i) * (B.S i).2) B.ni

def CD (Fx Fy αdeg : α) : α :=
  (Fx * Transc.cos (αdeg * (Transc.pi / 180)) + Fy * Transc.sin (αdeg * (Transc.pi / 180))) / (1 / 2)
def CL (Fx Fy αdeg : α) : α :=
  (-Fx * Transc.sin (αdeg * (Transc.pi / 180)) + Fy * Transc.cos (αdeg * (Transc.pi / 180))) / (1 / 2)
def CM (B : Wall α) : α :=
  sumN (fun i => (B.xf i - 1 / 4) * -(-(wallP (B.p0 i) (B.p1 i) * (B.S i).2))
      + B.yf i * -(wallP (B.p0 i) (B.p1 i) * (B.S i).1)) B.ni / (1 / 2)

/-- Degree-`n` Bézier coordinate `Σ_k C(n,k) tᵏ (1-t)ⁿ⁻ᵏ P k`. -/
def bez (n : ℕ) (P : ℕ → α) (t : α) : α :=
  sumN (fun k => Transc.natCast (n.choose k) * npow t k * npow (1 - t) (n - k) * P k) (n + 1)

end Generic

/-! ## Fluxes -/

/-- The flux of a fixed state as a linear map of the face normal. -/
def fluxLin (q : V3 ℝ) : V2 ℝ →ₗ[ℝ] V3 ℝ where
  toFun S := flux q S
  map_add' S T := by ext <;> simp [flux, Un] <;> ring
  map_smul' c S := by ext <;> simp [flux, Un] <;> ring

theorem flux_linear (q : V3 ℝ) (S T : V2 ℝ) (a b : ℝ) :
    flux q (a • S + b • T) = a • flux q S + b • flux q T := by
  ext <;> simp [flux, Un] <;> ring

theorem numFlux_consistent (ε lam : ℝ) (q w : V3 ℝ) (S : V2 ℝ) :
    numFlux ε lam q q w w w w S = flux q S := by
  ext <;> simp [numFlux, jst] <;> ring

/-- Seen from the other side (cells mirrored, normal reversed) a face carries exactly the negative flux. -/
theorem numFlux_conservative (ε lam : ℝ) (qL qR wLL wL wR wRR : V3 ℝ) (S : V2 ℝ) :
    numFlux ε lam qR qL wRR wR wL wLL (-S) = -numFlux ε lam qL qR wLL wL wR wRR S := by
  ext <;> simp [numFlux, flux, Un, jst] <;> ring

/-- …and both sides compute the same dissipation coefficient. -/
theorem lam_symm (δ β : ℝ) (qL qR : V3 ℝ) (S : V2 ℝ) :
    lamOf δ β (avg qR qL) (-S) = lamOf δ β (avg qL qR) S := by
  simp only [lamOf, avg, Un, Prod.fst_neg, Prod.snd_neg, Transc.sqrt_real]
  ring_nf

/-- Uniform flow is an exact discrete solution of every closed cell. -/
theorem freestream_exact (n : ℕ) [NeZero n] (X Y : ZMod n → ℝ) (q w : V3 ℝ) (ε : ℝ) (lam : ZMod n → ℝ) :
    ∑ k, numFlux ε (lam k) q q w w w w (edgeNormal n X Y k) = 0 := by
  simp only [numFlux_consistent]
  exact freestream_preservation n X Y (fluxLin q)

/-! ## Conservation of the assembled residual -/

/-- Σ over all cells of the residual *as the solver assembles it* = far-field minus wall fluxes. -/
theorem residual_conservation (F : Flow ℝ) (hn : 0 < F.ni) :
    ∑ i ∈ range F.ni, ∑ j ∈ range F.nj, resid F i j = ∑ i ∈ range F.ni, (Feta F i F.nj - Feta F i 0) := by
  have h : ∀ i j, resid F i j = (Fxi F (nxt F i) j - Fxi F i j) + (Feta F i (j + 1) - Feta F i j) :=
    fun i j => by simp only [resid]; abel
  simp only [h, Finset.sum_add_distrib]
  rw [Finset.sum_comm (f := fun i j => Fxi F (nxt F i) j - Fxi F i j)]
  have hz : ∀ j, ∑ i ∈ range F.ni, (Fxi F (nxt F i) j - Fxi F i j) = 0 :=
    fun j => mod_telescope (fun i => Fxi F i j) F.ni hn
  simp only [hz, Finset.sum_const_zero, zero_add]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_range_sub (Feta F i) F.nj

/-! ## Wall, force, coefficients -/

theorem wall_no_penetration (pw : ℝ) (S : V2 ℝ) : (wallFlux pw S).1 = 0 := rfl

/-- If the wall normals are the edge normals of the closed surface polygon and the pressure is the same
everywhere, the force on the foil vanishes: CL, CD do not depend on the pressure level. -/
theorem uniform_pressure_zero_force (B : Wall ℝ) (X Y : ℕ → ℝ) (p : ℝ) (hn : 0 < B.ni)
    (hS : ∀ i, B.S i = (Y ((i + 1) % B.ni) - Y i, -(X ((i + 1) % B.ni) - X i)))
    (h0 : ∀ i, B.p0 i = p) (h1 : ∀ i, B.p1 i = p) : forceX B = 0 ∧ forceY B = 0 := by
  simp only [forceX, forceY, sumN_eq_sum, hS, h0, h1, ← Finset.mul_sum]
  constructor
  · rw [mod_telescope Y B.ni hn]; simp
  · rw [Finset.sum_neg_distrib, mod_telescope X B.ni hn]; simp

theorem coeffs_rotation (Fx Fy αdeg : ℝ) :
    CL Fx Fy αdeg ^ 2 + CD Fx Fy αdeg ^ 2 = (Fx ^ 2 + Fy ^ 2) / (1 / 2) ^ 2 := by
  have h := Real.sin_sq_add_cos_sq (αdeg * (Real.pi / 180))
  have e1 : CL Fx Fy αdeg
      = 2 * (-Fx * Real.sin (αdeg * (Real.pi / 180)) + Fy * Real.cos (αdeg * (Real.pi / 180))) := by
    simp only [CL, Transc.sin_real, Transc.cos_real, Transc.pi_real]
    ring
  have e2 : CD Fx Fy αdeg
      = 2 * (Fx * Real.cos (αdeg * (Real.pi / 180)) + Fy * Real.sin (αdeg * (Real.pi / 180))) := by
    simp only [CD, Transc.sin_real, Transc.cos_real, Transc.pi_real]
    ring
  rw [e1, e2]
  linear_combination (4 * (Fx ^ 2 + Fy ^ 2)) * h

/-! ## Smoothness, positivity, dissipation -/

theorem smoothAbs_hasDerivAt (δ x : ℝ) (hδ : 0 < δ) :
    HasDerivAt (fun y => Real.sqrt (y ^ 2 + δ)) (x / Real.sqrt (x ^ 2 + δ)) x := by
  have hpos : x ^ 2 + δ ≠ 0 := by positivity
  have h := ((hasDerivAt_pow 2 x).add_const δ).sqrt hpos
  convert h using 1
  field_simp
  ring

theorem lam_pos (δ β : ℝ) (q : V3 ℝ) (S : V2 ℝ) (hS : S ≠ 0) (hβ : 0 < β) :
    0 < lamOf δ β q S := by
  have hs : 0 < S.1 * S.1 + S.2 * S.2 := by
    rcases S with ⟨a, b⟩
    by_contra h
    apply hS
    have ha : a = 0 := by nlinarith [mul_self_nonneg a, mul_self_nonneg b]
    have hb : b = 0 := by nlinarith [mul_self_nonneg a, mul_self_nonneg b]
    simp [ha, hb]
  have : 0 < Real.sqrt (Un q S * Un q S + β * (S.1 * S.1 + S.2 * S.2)) :=
    Real.sqrt_pos.mpr (by nlinarith [mul_self_nonneg (Un q S)])
  simp only [lamOf, Transc.sqrt_real]
  positivity

theorem jst_eq_core (n : ℕ) (w : ZMod n → ℝ) (i : ZMod n) :
    jst (w (i + 2)) (w (i + 1)) (w i) (w (i - 1)) = jstFace w i := rfl

theorem jst_dissipative (n : ℕ) [NeZero n] (w : ZMod n → ℝ) (ε lam : ℝ) (hε : 0 ≤ ε) (hl : 0 ≤ lam) :
    0 ≤ ε * lam * ∑ i, w i * d2 (d2 w) i :=
  mul_nonneg (mul_nonneg hε hl) (fourth_difference_nonneg w)

/-! ## Shape parameterisation -/

theorem bez_eq_core (n : ℕ) (P : ℕ → ℝ) (t : ℝ) : bez n P t = bezier P n t := by
  simp [bez, bezier, Simulate.bernstein, sumN_eq_sum, smul_eq_mul]

theorem foil_edges_fixed (P : ℕ → ℝ) (n : ℕ) (h0 : P 0 = 0) (hn : P n = 0) :
    bez n P 0 = 0 ∧ bez n P 1 = 0 := by
  rw [bez_eq_core, bez_eq_core, bezier_zero, bezier_one]
  exact ⟨h0, hn⟩

theorem foil_shape_derivative [DecidableEq ℕ] (P : ℕ → ℝ) (n j : ℕ) (hj : j ≤ n) (t : ℝ) :
    HasFDerivAt (fun x : ℝ => bez n (Function.update P j x) t)
      (Simulate.bernstein n j t • ContinuousLinearMap.id ℝ ℝ) (P j) := by
  simp only [bez_eq_core]
  exact bezier_hasFDerivAt_ctrl P n j hj t (P j)

/-! ## Gradient correctness -/

/-- With `Q b` the converged flow for design `b` (`R (Q b, b) = 0`), and `λ` solving
`(∂R/∂Q)ᵀ λ = ∂f/∂Q` (`λ ∘ R_Q = f_Q`), the computed gradient `f_b − λ ∘ R_b` is the derivative of
`b ↦ f (Q b, b)` for `f ∈ {CL, CD, CM}`. -/
theorem hydrofoil_adjoint {N m : ℕ} (R : (Fin N → ℝ) × (Fin m → ℝ) → (Fin N → ℝ))
    (f : (Fin N → ℝ) × (Fin m → ℝ) → ℝ) (Q : (Fin m → ℝ) → (Fin N → ℝ)) (b₀ : Fin m → ℝ)
    (DR : (Fin N → ℝ) × (Fin m → ℝ) →L[ℝ] (Fin N → ℝ)) (Df : (Fin N → ℝ) × (Fin m → ℝ) →L[ℝ] ℝ)
    (dQ : (Fin m → ℝ) →L[ℝ] (Fin N → ℝ)) (lam : (Fin N → ℝ) →L[ℝ] ℝ)
    (hR : HasFDerivAt R DR (Q b₀, b₀)) (hf : HasFDerivAt f Df (Q b₀, b₀)) (hQ : HasFDerivAt Q dQ b₀)
    (hsol : ∀ b, R (Q b, b) = 0) (hadj : lam.comp (dState DR) = dState Df) :
    HasFDerivAt (fun b => f (Q b, b)) (dParam Df - lam.comp (dParam DR)) b₀ :=
  adjoint_gradient R f Q b₀ DR Df dQ lam hR hf hQ hsol hadj

/-! ## Far-field boundary condition -/

/-- Far-field velocity: free stream at angle `α` + clockwise point vortex `Γ = 2π g` at `(a, 0)`. -/
def uFar (α g a x y : ℝ) : ℝ := Real.cos α + g * y / ((x - a) ^ 2 + y ^ 2)
def vFar (α g a x y : ℝ) : ℝ := Real.sin α - g * (x - a) / ((x - a) ^ 2 + y ^ 2)

/-- The executed far-field state is exactly this free stream + vortex, with `α = αdeg·π/180`,
`g = Γ/(2π)`, vortex at the quarter chord. -/
theorem farState_u (αdeg z x y : ℝ) :
    (farState αdeg z x y).2.1 = uFar (αdeg * (Real.pi / 180)) (z / (2 * Real.pi)) (1 / 4) x y := by
  simp [farState, uFar, sq]

theorem farState_v (αdeg z x y : ℝ) :
    (farState αdeg z x y).2.2 = vFar (αdeg * (Real.pi / 180)) (z / (2 * Real.pi)) (1 / 4) x y := by
  simp [farState, vFar, sq]

lemma r2_ne (a x y : ℝ) (h : (x, y) ≠ (a, 0)) : (x - a) ^ 2 + y ^ 2 ≠ 0 := by
  intro h0
  apply h
  have hx : (x - a) ^ 2 = 0 := by nlinarith [sq_nonneg (x - a), sq_nonneg y]
  have hy : y ^ 2 = 0 := by nlinarith [sq_nonneg (x - a), sq_nonneg y]
  simp only [pow_eq_zero_iff, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, sub_eq_zero] at hx hy
  rw [hx, hy]

lemma hd_x (a x y : ℝ) : HasDerivAt (fun x => (x - a) ^ 2 + y ^ 2) (2 * (x - a)) x := by
  have := ((hasDerivAt_id x).sub_const a).pow 2
  simpa using this.add_const (y ^ 2)

lemma hd_y (a x y : ℝ) : HasDerivAt (fun y => (x - a) ^ 2 + y ^ 2) (2 * y) y := by
  have := (hasDerivAt_id y).pow 2
  simpa using this.const_add ((x - a) ^ 2)

lemma du_dx (α g a x y : ℝ) (h : (x, y) ≠ (a, 0)) :
    HasDerivAt (fun x => uFar α g a x y) (-(g * y) * (2 * (x - a)) / ((x - a) ^ 2 + y ^ 2) ^ 2) x := by
  show HasDerivAt (fun x => Real.cos α + g * y / ((x - a) ^ 2 + y ^ 2)) _ x
  convert ((hasDerivAt_const x (g * y)).div (hd_x a x y) (r2_ne a x y h)).const_add (Real.cos α) using 1
  ring

lemma dv_dy (α g a x y : ℝ) (h : (x, y) ≠ (a, 0)) :
    HasDerivAt (fun y => vFar α g a x y) (g * (x - a) * (2 * y) / ((x - a) ^ 2 + y ^ 2) ^ 2) y := by
  show HasDerivAt (fun y => Real.sin α - g * (x - a) / ((x - a) ^ 2 + y ^ 2)) _ y
  convert ((hasDerivAt_const y (g * (x - a))).div (hd_y a x y) (r2_ne a x y h)).const_sub (Real.sin α) using 1
  ring

lemma du_dy (α g a x y : ℝ) (h : (x, y) ≠ (a, 0)) :
    HasDerivAt (fun y => uFar α g a x y)
      ((g * ((x - a) ^ 2 + y ^ 2) - g * y * (2 * y)) / ((x - a) ^ 2 + y ^ 2) ^ 2) y := by
  show HasDerivAt (fun y => Real.cos α + g * y / ((x - a) ^ 2 + y ^ 2)) _ y
  have hn : HasDerivAt (fun y => g * y) g y := by simpa using (hasDerivAt_id y).const_mul g
  exact (hn.div (hd_y a x y) (r2_ne a x y h)).const_add (Real.cos α)

lemma dv_dx (α g a x y : ℝ) (h : (x, y) ≠ (a, 0)) :
    HasDerivAt (fun x => vFar α g a x y)
      (-((g * ((x - a) ^ 2 + y ^ 2) - g * (x - a) * (2 * (x - a))) / ((x - a) ^ 2 + y ^ 2) ^ 2)) x := by
  show HasDerivAt (fun x => Real.sin α - g * (x - a) / ((x - a) ^ 2 + y ^ 2)) _ x
  have hn : HasDerivAt (fun x => g * (x - a)) g x := by
    simpa using ((hasDerivAt_id x).sub_const a).const_mul g
  exact (hn.div (hd_x a x y) (r2_ne a x y h)).const_sub (Real.sin α)

/-- The imposed far-field velocity is divergence-free (incompressible) away from the vortex. -/
theorem farfield_divergence_free (α g a x y : ℝ) (h : (x, y) ≠ (a, 0)) :
    deriv (fun x => uFar α g a x y) x + deriv (fun y => vFar α g a x y) y = 0 := by
  rw [(du_dx α g a x y h).deriv, (dv_dy α g a x y h).deriv]
  ring

/-- … and irrotational: with the Bernoulli pressure it is an exact steady incompressible Euler flow. -/
theorem farfield_irrotational (α g a x y : ℝ) (h : (x, y) ≠ (a, 0)) :
    deriv (fun x => vFar α g a x y) x - deriv (fun y => uFar α g a x y) y = 0 := by
  rw [(dv_dx α g a x y h).deriv, (du_dy α g a x y h).deriv]
  have hr := r2_ne a x y h
  field_simp
  ring

end

/-! ## Differential-test server (the definitions above, run on `Float`) -/

section Exec
open Simulate.Exec

def v3 (a : Array Float) (o : ℕ) : V3 Float := (arg a o, arg a (o + 1), arg a (o + 2))
def v2 (a : Array Float) (o : ℕ) : V2 Float := (arg a o, arg a (o + 1))
def out3 (q : V3 Float) : Array Float := #[q.1, q.2.1, q.2.2]

/-- `flux`: `p u v sx sy` ↦ 3 values. -/
def runFlux (a : Array Float) : Array Float := out3 (flux (v3 a 0) (v2 a 3))

/-- `farstate`: `αdeg Γ x y` ↦ `(p, u, v)`. -/
def runFar (a : Array Float) : Array Float := out3 (farState (arg a 0) (arg a 1) (arg a 2) (arg a 3))

/-- `residual`: `ni nj β ε δ αdeg Γ Q[ni·nj·3] Sxi[ni·nj·2] Seta[ni·(nj+1)·2] xm[ni] ym[ni]` ↦ R[ni·nj·3]. -/
def runResidual (a : Array Float) : Array Float :=
  let ni := argN a 0
  let nj := argN a 1
  let oQ := 7
  let oX := oQ + ni * nj * 3
  let oE := oX + ni * nj * 2
  let oM := oE + ni * (nj + 1) * 2
  let F : Flow Float :=
    { ni, nj, β := arg a 2, ε := arg a 3, δ := arg a 4, αdeg := arg a 5, z := arg a 6
      Q := fun i j => v3 a (oQ + (i * nj + j) * 3)
      Sxi := fun i j => v2 a (oX + (i * nj + j) * 2)
      Seta := fun i j => v2 a (oE + (i * (nj + 1) + j) * 2)
      xm := fun i => arg a (oM + i)
      ym := fun i => arg a (oM + ni + i) }
  ((List.range ni).flatMap fun i => (List.range nj).flatMap fun j => (out3 (resid F i j)).toList).toArray

/-- `outputs`: `ni αdeg p0[ni] p1[ni] S[ni·2] xf[ni] yf[ni]` ↦ `CL CD CM`. -/
def runOutputs (a : Array Float) : Array Float :=
  let ni := argN a 0
  let B : Wall Float :=
    { ni, αdeg := arg a 1, p0 := fun i => arg a (2 + i), p1 := fun i => arg a (2 + ni + i)
      S := fun i => v2 a (2 + 2 * ni + 2 * i), xf := fun i => arg a (2 + 4 * ni + i)
      yf := fun i => arg a (2 + 5 * ni + i) }
  #[CL (forceX B) (forceY B) B.αdeg, CD (forceX B) (forceY B) B.αdeg, CM B]

/-- `bezier`: `n t P0 … Pn` ↦ the curve coordinate. -/
def runBezier (a : Array Float) : Array Float :=
  let n := argN a 0
  #[bez n (fun k => arg a (2 + k)) (arg a 1)]

end Exec

end Euler2D

def main : IO Unit :=
  Simulate.Exec.serve [("flux", Euler2D.runFlux), ("farstate", Euler2D.runFar), ("residual", Euler2D.runResidual),
    ("outputs", Euler2D.runOutputs), ("bezier", Euler2D.runBezier)]
