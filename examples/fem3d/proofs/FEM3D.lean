import Simulate

/-!
# Correctness of the 3-D frequency-domain FEM (first-order Nédélec / Whitney edge elements), `fem.py`, `problem.py`

Every definition in `section Generic` is written **once, generically over the scalar type `α`**, following the
solver's floating-point operation order. The theorems are proved at `α := ℝ` (or over any field, which covers the
complex materials of the solver). The same definitions run at `α := Float` through `main` (bottom of the file);
`simulate check` feeds them the cases printed by `../difftest.py`, which calls the solver's own torch functions,
and compares the results (differential test).

| theorem | statement | code |
|---|---|---|
| `bary_sum` | the four barycentric gradients sum to zero | `fem.bary_grads` |
| `bary_dual` | λₖ(Xₘ) = δₖₘ: the computed gradients define the barycentric coordinates exactly | `fem.bary_grads` |
| `bary_diff` | Gₖ · (X_q − X_p) = δ_kq − δ_kp | `fem.bary_grads` |
| `segment_avg` | ∫₀¹ of a linear function = mean of its end values | (moment integral) |
| `whitney_moment` | ∫_edge w_a · t = δ_ab: edge unknowns are tangential line integrals of E | `fem.TET_EDGES`, `RectMode.solve` |
| `whitney_affine`, `whitney_curl` | w = λᵢGⱼ − λⱼGᵢ is affine and its curl is the constant 2 Gᵢ × Gⱼ | `fem.tet_curl` |
| `whitney_grad` | Σ (φ_q − φ_p) w_pq = Σ φₖ Gₖ: discrete gradients are exactly in the edge space | `modes.EigenMode` (`D`) |
| `curl_grad_zero` | the discrete curl of a discrete gradient is 0 (de Rham exactness: no spurious modes) | `fem.tet_curl` |
| `stiffness_symm`, `mass_symm` | element matrices are symmetric (any field: complex materials, PML) | `fem.tet_stiffness`, `fem.tet_mass` |
| `stiffness_psd`, `mass_psd`, `trimass_psd` | xᵀSx ≥ 0, xᵀMx ≥ 0 for real non-negative materials (energy) | same, `fem.tri_mass` |
| `mass_gram` | xᵀMx = meas/denom · (‖Σ U_p‖² + Σ‖U_p‖²): the mass form is the exact integral of λ_pλ_q terms | `fem._whitney_mass` |
| `tri_sum`, `tri_dual` | in-plane barycentric gradients of a triangle: sum 0, dual to the edge vectors | `fem.tri_grads` |
| `local_edge_increasing` | in a sorted tetrahedron every local edge points from the lower to the higher global node | `fem.Mesh` |
| `inv_symm`, `port_reciprocity`, `smatrix_symm` | A = Aᵀ ⇒ cᵢᵀA⁻¹cⱼ = cⱼᵀA⁻¹cᵢ ⇒ S = Sᵀ (reciprocity) | `Problem.sparams` |
| `wave_port_exact` | for a field that is exactly the port mode, the port term is the exact modal boundary term | `Problem.system` |
| `lumped_waves` | Norton source: incident/reflected power waves of a lumped port | `Problem.sparams` |
| `adjoint_eq_tangent_field` | Aᵀλ = g, Aw = r ⇒ λ·r = g·w over any commutative ring (complex adjoint) | `fem._Solve.backward` |
-/

open Simulate Matrix

namespace FEM3D

/-- Absolute value (ℝ: `|x|`; Float: `Float.abs`). -/
class HasAbs (α : Type) where
  abs : α → α

noncomputable instance : HasAbs ℝ := ⟨fun x => |x|⟩
instance : HasAbs Float := ⟨Float.abs⟩

@[simp] lemma HasAbs.abs_real (x : ℝ) : HasAbs.abs x = |x| := rfl

@[ext] structure V3 (α : Type) where
  x : α
  y : α
  z : α

section Generic
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [OfNat α 0] [OfNat α 1] [OfNat α 2]
  [OfNat α 3] [OfNat α 6] [Transc α] [HasAbs α]

def vsub (a b : V3 α) : V3 α := ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩
def vadd (a b : V3 α) : V3 α := ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩
def vneg (a : V3 α) : V3 α := ⟨-a.x, -a.y, -a.z⟩
def vdiv (a : V3 α) (s : α) : V3 α := ⟨a.x / s, a.y / s, a.z / s⟩
def vscale (s : α) (a : V3 α) : V3 α := ⟨s * a.x, s * a.y, s * a.z⟩
def cross (a b : V3 α) : V3 α := ⟨a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x⟩
def dot (a b : V3 α) : α := a.x * b.x + a.y * b.y + a.z * b.z

/-- `fem.bary_grads`: gradients of the barycentric coordinates of a tetrahedron, `G₀ = −(G₁ + G₂ + G₃)`. -/
def baryG (X : Fin 4 → V3 α) : Fin 4 → V3 α :=
  let e1 := vsub (X 1) (X 0)
  let e2 := vsub (X 2) (X 0)
  let e3 := vsub (X 3) (X 0)
  let D := dot e1 (cross e2 e3)
  let g1 := vdiv (cross e2 e3) D
  let g2 := vdiv (cross e3 e1) D
  let g3 := vdiv (cross e1 e2) D
  ![vneg (vadd (vadd g1 g2) g3), g1, g2, g3]

/-- `fem.bary_grads`: volume `|D| / 6`. -/
def tetVol (X : Fin 4 → V3 α) : α :=
  HasAbs.abs (dot (vsub (X 1) (X 0)) (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0)))) / 6

/-- `fem.TET_EDGES`. -/
def tetEdges : Fin 6 → Fin 4 × Fin 4 := ![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
/-- `fem.TRI_EDGES`. -/
def triEdges : Fin 3 → Fin 3 × Fin 3 := ![(0, 1), (0, 2), (1, 2)]

/-- `fem.tet_curl`: curl of the Whitney function of edge `a`, `2 Gᵢ × Gⱼ`. -/
def tetCurl (G : Fin 4 → V3 α) (a : Fin 6) : V3 α :=
  vscale 2 (cross (G (tetEdges a).1) (G (tetEdges a).2))

/-- `fem.tet_stiffness`: `S_ab = V Σ_c ν_c (curl w_a)_c (curl w_b)_c`. -/
def stiffness (G : Fin 4 → V3 α) (V : α) (nu : V3 α) (a b : Fin 6) : α :=
  V * ((tetCurl G a).x * nu.x * (tetCurl G b).x + (tetCurl G a).y * nu.y * (tetCurl G b).y
    + (tetCurl G a).z * nu.z * (tetCurl G b).z)

/-- `D_pq = G_p · ε G_q` (`fem._whitney_mass`). -/
def gramD {n : ℕ} (G : Fin n → V3 α) (eps : V3 α) (p q : Fin n) : α :=
  (G p).x * eps.x * (G q).x + (G p).y * eps.y * (G q).y + (G p).z * eps.z * (G q).z

/-- `L_pq = meas (1 + δ_pq) / denom = ∫ λ_p λ_q` (denom 20 on a tetrahedron, 12 on a triangle). -/
def lmat {n : ℕ} (meas denom : α) (p q : Fin n) : α :=
  meas * ((1 + (if p = q then 1 else 0)) / denom)

/-- `fem._whitney_mass`: `∫ w_a · ε w_b` for edges a = (i, j), b = (k, l). -/
def whitneyMass {n m : ℕ} (G : Fin n → V3 α) (meas : α) (eps : V3 α) (E : Fin m → Fin n × Fin n) (denom : α)
    (a b : Fin m) : α :=
  lmat meas denom (E a).1 (E b).1 * gramD G eps (E a).2 (E b).2
    - lmat meas denom (E a).1 (E b).2 * gramD G eps (E a).2 (E b).1
    - lmat meas denom (E a).2 (E b).1 * gramD G eps (E a).1 (E b).2
    + lmat meas denom (E a).2 (E b).2 * gramD G eps (E a).1 (E b).1

/-- `fem.tri_grads`: in-plane gradients of a triangle's barycentric coordinates (dual basis of e₁, e₂). -/
def triG (X : Fin 3 → V3 α) : Fin 3 → V3 α :=
  let e1 := vsub (X 1) (X 0)
  let e2 := vsub (X 2) (X 0)
  let a11 := dot e1 e1
  let a22 := dot e2 e2
  let a12 := dot e1 e2
  let det := a11 * a22 - a12 * a12
  let g1 := vdiv (vsub (vscale a22 e1) (vscale a12 e2)) det
  let g2 := vdiv (vsub (vscale a11 e2) (vscale a12 e1)) det
  ![vneg (vadd g1 g2), g1, g2]

/-- `fem.tri_grads`: area `‖e₁ × e₂‖ / 2` (the code computes `0.5 * ‖·‖`, the same double). -/
def triArea (X : Fin 3 → V3 α) : α :=
  let c := cross (vsub (X 1) (X 0)) (vsub (X 2) (X 0))
  Transc.sqrt (dot c c) / 2

/-- `problem.port_data` (lumped port): `q_a = ∫_tri w_a · u = A/3 (g_j − g_i) · u`. -/
def lumpQ (X : Fin 3 → V3 α) (u : V3 α) (a : Fin 3) : α :=
  triArea X / 3 * dot (vsub (triG X (triEdges a).2) (triG X (triEdges a).1)) u

end Generic

/-! ### Vector algebra lemmas -/

lemma dot_vdiv (a b : V3 ℝ) (s : ℝ) : dot (vdiv a s) b = dot a b / s := by
  simp only [dot, vdiv]; ring

lemma dot_vneg3 (a b c e : V3 ℝ) : dot (vneg (vadd (vadd a b) c)) e = -(dot a e + dot b e + dot c e) := by
  simp only [dot, vneg, vadd]; ring

lemma dot_vsub_self (g p : V3 ℝ) : dot g (vsub p p) = 0 := by
  simp only [dot, vsub, sub_self, mul_zero, add_zero]

lemma dot_comm' (a b : V3 ℝ) : dot a b = dot b a := by simp only [dot]; ring

/-- Triple-product identities: `(e₂ × e₃) · e₁ = D`, `(e₂ × e₃) · e₂ = 0`, … -/
lemma triple (e1 e2 e3 : V3 ℝ) :
    dot (cross e2 e3) e1 = dot e1 (cross e2 e3) ∧ dot (cross e2 e3) e2 = 0 ∧ dot (cross e2 e3) e3 = 0 ∧
    dot (cross e3 e1) e1 = 0 ∧ dot (cross e3 e1) e2 = dot e1 (cross e2 e3) ∧ dot (cross e3 e1) e3 = 0 ∧
    dot (cross e1 e2) e1 = 0 ∧ dot (cross e1 e2) e2 = 0 ∧ dot (cross e1 e2) e3 = dot e1 (cross e2 e3) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp only [dot, cross] <;> ring

/-! ### Barycentric coordinates -/

section Bary
variable (X : Fin 4 → V3 ℝ)

/-- The barycentric coordinate `λₖ(p) = δₖ₀ + Gₖ · (p − X₀)` built from the gradients. -/
noncomputable def lam (k : Fin 4) (p : V3 ℝ) : ℝ :=
  (if k = 0 then 1 else 0) + dot (baryG X k) (vsub p (X 0))

lemma baryG0 : baryG X 0 = vneg (vadd (vadd (baryG X 1) (baryG X 2)) (baryG X 3)) := rfl
lemma baryG1 : baryG X 1 = vdiv (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0)))
    (dot (vsub (X 1) (X 0)) (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0)))) := rfl
lemma baryG2 : baryG X 2 = vdiv (cross (vsub (X 3) (X 0)) (vsub (X 1) (X 0)))
    (dot (vsub (X 1) (X 0)) (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0)))) := rfl
lemma baryG3 : baryG X 3 = vdiv (cross (vsub (X 1) (X 0)) (vsub (X 2) (X 0)))
    (dot (vsub (X 1) (X 0)) (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0)))) := rfl

theorem bary_sum : vadd (vadd (vadd (baryG X 0) (baryG X 1)) (baryG X 2)) (baryG X 3) = ⟨0, 0, 0⟩ := by
  rw [baryG0]; ext <;> simp only [vadd, vneg] <;> ring

theorem bary_dual (hD : dot (vsub (X 1) (X 0)) (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0))) ≠ 0)
    (k m : Fin 4) : lam X k (X m) = if k = m then 1 else 0 := by
  obtain ⟨t1, t2, t3, t4, t5, t6, t7, t8, t9⟩ := triple (vsub (X 1) (X 0)) (vsub (X 2) (X 0)) (vsub (X 3) (X 0))
  fin_cases k <;> fin_cases m <;> simp only [lam] <;> norm_num <;>
    first
    | (rw [baryG0, dot_vneg3, baryG1, baryG2, baryG3, dot_vdiv, dot_vdiv, dot_vdiv]
       simp only [dot_vsub_self, t1, t2, t3, t4, t5, t6, t7, t8, t9, div_self hD, zero_div]; norm_num)
    | (rw [baryG1, dot_vdiv]; simp only [dot_vsub_self, t1, t2, t3, div_self hD, zero_div])
    | (rw [baryG2, dot_vdiv]; simp only [dot_vsub_self, t4, t5, t6, div_self hD, zero_div])
    | (rw [baryG3, dot_vdiv]; simp only [dot_vsub_self, t7, t8, t9, div_self hD, zero_div])

/-- `Gₖ · (X_q − X_p) = λₖ(X_q) − λₖ(X_p) = δ_kq − δ_kp`. -/
theorem bary_diff (hD : dot (vsub (X 1) (X 0)) (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0))) ≠ 0)
    (k p q : Fin 4) :
    dot (baryG X k) (vsub (X q) (X p)) = (if k = q then 1 else 0) - (if k = p then 1 else 0) := by
  have hq := bary_dual X hD k q
  have hp := bary_dual X hD k p
  simp only [lam] at hq hp
  have : dot (baryG X k) (vsub (X q) (X p)) =
      dot (baryG X k) (vsub (X q) (X 0)) - dot (baryG X k) (vsub (X p) (X 0)) := by
    simp only [dot, vsub]; ring
  rw [this]; linarith

end Bary

/-! ### Whitney edge functions -/

/-- The integral of a linear function over [0, 1] is the mean of its end values (used for the moment). -/
theorem segment_avg (a b : ℝ) : ∫ t in (0 : ℝ)..1, (a * (1 - t) + b * t) = (a + b) / 2 := by
  have h1 : IntervalIntegrable (fun _ : ℝ => a) MeasureTheory.volume 0 1 := intervalIntegrable_const
  have h2 : IntervalIntegrable (fun t : ℝ => (b - a) * t) MeasureTheory.volume 0 1 :=
    (continuous_const.mul continuous_id).intervalIntegrable 0 1
  calc ∫ t in (0 : ℝ)..1, (a * (1 - t) + b * t) = ∫ t in (0 : ℝ)..1, (a + (b - a) * t) := by
        congr 1; ext t; ring
    _ = (∫ t in (0 : ℝ)..1, a) + ∫ t in (0 : ℝ)..1, (b - a) * t := intervalIntegral.integral_add h1 h2
    _ = (a + b) / 2 := by
        rw [intervalIntegral.integral_const, intervalIntegral.integral_const_mul, integral_id]; simp; ring

/-- Tangential moment of `w_a = λᵢGⱼ − λⱼGᵢ` along edge `b = (p, q)`: `λ` is linear on the edge, so the line
integral is `((λᵢ(X_p) + λᵢ(X_q))/2) Gⱼ·(X_q − X_p) − ((λⱼ(X_p) + λⱼ(X_q))/2) Gᵢ·(X_q − X_p)` (`segment_avg`). -/
noncomputable def moment (X : Fin 4 → V3 ℝ) (a b : Fin 6) : ℝ :=
  (lam X (tetEdges a).1 (X (tetEdges b).1) + lam X (tetEdges a).1 (X (tetEdges b).2)) / 2
      * dot (baryG X (tetEdges a).2) (vsub (X (tetEdges b).2) (X (tetEdges b).1))
    - (lam X (tetEdges a).2 (X (tetEdges b).1) + lam X (tetEdges a).2 (X (tetEdges b).2)) / 2
      * dot (baryG X (tetEdges a).1) (vsub (X (tetEdges b).2) (X (tetEdges b).1))

theorem whitney_moment (X : Fin 4 → V3 ℝ)
    (hD : dot (vsub (X 1) (X 0)) (cross (vsub (X 2) (X 0)) (vsub (X 3) (X 0))) ≠ 0) (a b : Fin 6) :
    moment X a b = if a = b then 1 else 0 := by
  have hl := bary_dual X hD
  have hd := bary_diff X hD
  fin_cases a <;> fin_cases b <;> simp only [moment, hl, hd] <;> simp [tetEdges] <;> norm_num

/-- The Whitney field `w(x) = λᵢ(x) Gⱼ − λⱼ(x) Gᵢ` with affine `λₖ(x) = cₖ + Gₖ · x`. -/
def whitney (ci cj : ℝ) (Gi Gj : V3 ℝ) (x : V3 ℝ) : V3 ℝ :=
  vsub (vscale (ci + dot Gi x) Gj) (vscale (cj + dot Gj x) Gi)

/-- `w` is affine: `w(x + t v) = w(x) + t ((Gᵢ·v) Gⱼ − (Gⱼ·v) Gᵢ)`, i.e. its Jacobian is `J v = (Gᵢ·v) Gⱼ − (Gⱼ·v) Gᵢ`. -/
theorem whitney_affine (ci cj t : ℝ) (Gi Gj x v : V3 ℝ) :
    whitney ci cj Gi Gj (vadd x (vscale t v)) =
      vadd (whitney ci cj Gi Gj x) (vscale t (vsub (vscale (dot Gi v) Gj) (vscale (dot Gj v) Gi))) := by
  ext <;> simp only [whitney, vadd, vsub, vscale, dot] <;> ring

/-- The curl of the affine field with Jacobian `J(a, b) = (a·Gⱼ)(b·Gᵢ) − (a·Gᵢ)(b·Gⱼ)` (`whitney_affine`) is
`(J(z,y) − J(y,z), J(x,z) − J(z,x), J(y,x) − J(x,y)) = 2 Gᵢ × Gⱼ` (`fem.tet_curl`). -/
theorem whitney_curl (Gi Gj : V3 ℝ) :
    let J : V3 ℝ → V3 ℝ → ℝ := fun ea eb => dot ea Gj * dot eb Gi - dot ea Gi * dot eb Gj
    let ex : V3 ℝ := ⟨1, 0, 0⟩
    let ey : V3 ℝ := ⟨0, 1, 0⟩
    let ez : V3 ℝ := ⟨0, 0, 1⟩
    (⟨J ez ey - J ey ez, J ex ez - J ez ex, J ey ex - J ex ey⟩ : V3 ℝ) = vscale 2 (cross Gi Gj) := by
  ext <;> simp only [dot, vscale, cross] <;> ring

/-- Discrete gradients lie in the edge space, read through any linear functional `c ·`:
`Σ_a (φ_q − φ_p) c·w_a = Σₖ φₖ c·Gₖ` whenever `Σ λₖ = 1` and `G₀ = −(G₁ + G₂ + G₃)` (as in `baryG`). -/
theorem whitney_grad (g1 g2 g3 : V3 ℝ) (l : Fin 4 → ℝ) (hl : l 0 + l 1 + l 2 + l 3 = 1) (φ : Fin 4 → ℝ)
    (c : V3 ℝ) :
    let G : Fin 4 → V3 ℝ := ![vneg (vadd (vadd g1 g2) g3), g1, g2, g3]
    ∑ a : Fin 6, (φ (tetEdges a).2 - φ (tetEdges a).1) *
        dot c (vsub (vscale (l (tetEdges a).1) (G (tetEdges a).2)) (vscale (l (tetEdges a).2) (G (tetEdges a).1)))
      = ∑ k : Fin 4, φ k * dot c (G k) := by
  have h0 : l 0 = 1 - l 1 - l 2 - l 3 := by linarith
  simp [Fin.sum_univ_succ, tetEdges, dot, vsub, vscale, vneg, vadd, h0]
  ring

/-- de Rham exactness: the discrete curl annihilates discrete gradients, `Σ_a (φ_q − φ_p) c·curl w_a = 0`
(the solver therefore has no spurious curl-free solutions at nonzero frequency). -/
theorem curl_grad_zero (g1 g2 g3 : V3 ℝ) (φ : Fin 4 → ℝ) (c : V3 ℝ) :
    let G : Fin 4 → V3 ℝ := ![vneg (vadd (vadd g1 g2) g3), g1, g2, g3]
    ∑ a : Fin 6, (φ (tetEdges a).2 - φ (tetEdges a).1) * dot c (tetCurl G a) = 0 := by
  simp [Fin.sum_univ_succ, tetEdges, tetCurl, dot, vscale, cross, vneg, vadd]
  ring

/-- `baryG` has exactly the form used in `whitney_grad` and `curl_grad_zero`. -/
theorem baryG_form (X : Fin 4 → V3 ℝ) :
    baryG X = ![vneg (vadd (vadd (baryG X 1) (baryG X 2)) (baryG X 3)), baryG X 1, baryG X 2, baryG X 3] := by
  funext k; fin_cases k <;> rfl

/-! ### Element matrices -/

section Symm
variable {K : Type} [Field K]

theorem stiffness_symm (G : Fin 4 → V3 K) (V : K) (nu : V3 K) (a b : Fin 6) :
    stiffness G V nu a b = stiffness G V nu b a := by
  simp only [stiffness]; ring

lemma lmat_symm {n : ℕ} (meas denom : K) (p q : Fin n) : lmat meas denom p q = lmat meas denom q p := by
  simp only [lmat, eq_comm]

lemma gramD_symm {n : ℕ} (G : Fin n → V3 K) (eps : V3 K) (p q : Fin n) : gramD G eps p q = gramD G eps q p := by
  simp only [gramD]; ring

theorem mass_symm {n m : ℕ} (G : Fin n → V3 K) (meas : K) (eps : V3 K) (E : Fin m → Fin n × Fin n) (denom : K)
    (a b : Fin m) : whitneyMass G meas eps E denom a b = whitneyMass G meas eps E denom b a := by
  simp only [whitneyMass]
  rw [lmat_symm meas denom (E b).1 (E a).1, gramD_symm G eps (E b).2 (E a).2,
    lmat_symm meas denom (E b).1 (E a).2, gramD_symm G eps (E b).2 (E a).1,
    lmat_symm meas denom (E b).2 (E a).1, gramD_symm G eps (E b).1 (E a).2,
    lmat_symm meas denom (E b).2 (E a).2, gramD_symm G eps (E b).1 (E a).1]
  ring

end Symm

theorem stiffness_psd (G : Fin 4 → V3 ℝ) (V : ℝ) (nu : V3 ℝ) (hV : 0 ≤ V) (hx : 0 ≤ nu.x) (hy : 0 ≤ nu.y)
    (hz : 0 ≤ nu.z) (x : Fin 6 → ℝ) : 0 ≤ ∑ a, ∑ b, x a * stiffness G V nu a b * x b := by
  have h : ∑ a, ∑ b, x a * stiffness G V nu a b * x b =
      V * (nu.x * (∑ a, x a * (tetCurl G a).x) ^ 2 + nu.y * (∑ a, x a * (tetCurl G a).y) ^ 2
        + nu.z * (∑ a, x a * (tetCurl G a).z) ^ 2) := by
    simp only [stiffness, Fin.sum_univ_succ, Fin.sum_univ_zero]; ring
  rw [h]; positivity

/-- Coefficient field `U_p = Σ_{a=(p,j)} x_a Gⱼ − Σ_{a=(i,p)} x_a Gᵢ`, read through a linear functional `c`, so
that `Σ_a x_a w_a = Σ_p λ_p U_p`. -/
noncomputable def Uc {n m : ℕ} (E : Fin m → Fin n × Fin n) (G : Fin n → V3 ℝ) (x : Fin m → ℝ) (c : V3 ℝ → ℝ)
    (p : Fin n) : ℝ :=
  ∑ a, ((if (E a).1 = p then x a * c (G (E a).2) else 0) - (if (E a).2 = p then x a * c (G (E a).1) else 0))

set_option maxHeartbeats 4000000 in
/-- The mass quadratic form is the integral of `|Σ_p λ_p U_p|²_ε` with `∫λ_pλ_q = meas (1 + δ_pq)/denom`:
`xᵀMx = meas/denom · Σ_c ε_c ((Σ_p U_p,c)² + Σ_p U_p,c²)`. -/
theorem mass_gram (G : Fin 4 → V3 ℝ) (meas denom : ℝ) (eps : V3 ℝ) (x : Fin 6 → ℝ) :
    ∑ a, ∑ b, x a * whitneyMass G meas eps tetEdges denom a b * x b =
      meas / denom * (eps.x * ((∑ p, Uc tetEdges G x V3.x p) ^ 2 + ∑ p, (Uc tetEdges G x V3.x p) ^ 2)
        + eps.y * ((∑ p, Uc tetEdges G x V3.y p) ^ 2 + ∑ p, (Uc tetEdges G x V3.y p) ^ 2)
        + eps.z * ((∑ p, Uc tetEdges G x V3.z p) ^ 2 + ∑ p, (Uc tetEdges G x V3.z p) ^ 2)) := by
  simp only [whitneyMass, lmat, gramD, Uc, Fin.sum_univ_succ, Fin.sum_univ_zero, tetEdges]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_succ,
    Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
  norm_num
  ring

theorem mass_psd (G : Fin 4 → V3 ℝ) (meas denom : ℝ) (eps : V3 ℝ) (hm : 0 ≤ meas) (hd : 0 < denom)
    (hx : 0 ≤ eps.x) (hy : 0 ≤ eps.y) (hz : 0 ≤ eps.z) (x : Fin 6 → ℝ) :
    0 ≤ ∑ a, ∑ b, x a * whitneyMass G meas eps tetEdges denom a b * x b := by
  rw [mass_gram]
  have := div_nonneg hm hd.le
  positivity

set_option maxHeartbeats 4000000 in
/-- Surface (tangential) mass on a triangle: same Gram structure, `ε = 1`, `∫λ_pλ_q = A(1 + δ)/12`. -/
theorem trimass_psd (G : Fin 3 → V3 ℝ) (A : ℝ) (hA : 0 ≤ A) (x : Fin 3 → ℝ) :
    0 ≤ ∑ a, ∑ b, x a * whitneyMass G A ⟨1, 1, 1⟩ triEdges 12 a b * x b := by
  have h : ∑ a, ∑ b, x a * whitneyMass G A ⟨1, 1, 1⟩ triEdges 12 a b * x b =
      A / 12 * (((∑ p, Uc triEdges G x V3.x p) ^ 2 + ∑ p, (Uc triEdges G x V3.x p) ^ 2)
        + ((∑ p, Uc triEdges G x V3.y p) ^ 2 + ∑ p, (Uc triEdges G x V3.y p) ^ 2)
        + ((∑ p, Uc triEdges G x V3.z p) ^ 2 + ∑ p, (Uc triEdges G x V3.z p) ^ 2)) := by
    simp only [whitneyMass, lmat, gramD, Uc, Fin.sum_univ_succ, Fin.sum_univ_zero, triEdges]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one,
      Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
    norm_num
    ring
  rw [h]; positivity

/-! ### Triangle gradients -/

lemma dot_vdiv_vsub_vscale (s t d : ℝ) (a b c : V3 ℝ) :
    dot (vdiv (vsub (vscale s a) (vscale t b)) d) c = (s * dot a c - t * dot b c) / d := by
  simp only [dot, vdiv, vsub, vscale]; ring

theorem tri_sum (X : Fin 3 → V3 ℝ) : vadd (vadd (triG X 0) (triG X 1)) (triG X 2) = ⟨0, 0, 0⟩ := by
  have h0 : triG X 0 = vneg (vadd (triG X 1) (triG X 2)) := rfl
  rw [h0]; ext <;> simp only [vadd, vneg] <;> ring

/-- `g_k · e_m = δ_km` (k, m ∈ {1, 2}): the in-plane gradients are the dual basis of the edge vectors. -/
theorem tri_dual (X : Fin 3 → V3 ℝ)
    (hdet : dot (vsub (X 1) (X 0)) (vsub (X 1) (X 0)) * dot (vsub (X 2) (X 0)) (vsub (X 2) (X 0))
      - dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0)) * dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0)) ≠ 0) :
    dot (triG X 1) (vsub (X 1) (X 0)) = 1 ∧ dot (triG X 1) (vsub (X 2) (X 0)) = 0 ∧
    dot (triG X 2) (vsub (X 1) (X 0)) = 0 ∧ dot (triG X 2) (vsub (X 2) (X 0)) = 1 := by
  have h1 : triG X 1 = vdiv (vsub (vscale (dot (vsub (X 2) (X 0)) (vsub (X 2) (X 0))) (vsub (X 1) (X 0)))
      (vscale (dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0))) (vsub (X 2) (X 0))))
      (dot (vsub (X 1) (X 0)) (vsub (X 1) (X 0)) * dot (vsub (X 2) (X 0)) (vsub (X 2) (X 0))
        - dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0)) * dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0))) := rfl
  have h2 : triG X 2 = vdiv (vsub (vscale (dot (vsub (X 1) (X 0)) (vsub (X 1) (X 0))) (vsub (X 2) (X 0)))
      (vscale (dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0))) (vsub (X 1) (X 0))))
      (dot (vsub (X 1) (X 0)) (vsub (X 1) (X 0)) * dot (vsub (X 2) (X 0)) (vsub (X 2) (X 0))
        - dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0)) * dot (vsub (X 1) (X 0)) (vsub (X 2) (X 0))) := rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h1, dot_vdiv_vsub_vscale, div_eq_one_iff_eq hdet]; simp only [dot]; ring
  · rw [h1, dot_vdiv_vsub_vscale]; exact div_eq_zero_iff.mpr (Or.inl (by simp only [dot]; ring))
  · rw [h2, dot_vdiv_vsub_vscale]; exact div_eq_zero_iff.mpr (Or.inl (by simp only [dot]; ring))
  · rw [h2, dot_vdiv_vsub_vscale, div_eq_one_iff_eq hdet]

/-! ### Mesh orientation -/

/-- `fem.Mesh` sorts each tetrahedron's nodes; then every local edge `(p, q)`, `p < q`, runs from the lower to the
higher global node, so two tetrahedra sharing an edge orient it the same way (tangential continuity). -/
theorem local_edge_increasing (nd : Fin 4 → ℕ) (h01 : nd 0 < nd 1) (h12 : nd 1 < nd 2) (h23 : nd 2 < nd 3)
    (a : Fin 6) : nd (tetEdges a).1 < nd (tetEdges a).2 := by
  fin_cases a <;> simp [tetEdges] <;> omega

/-! ### Ports, reciprocity, adjoint -/

section Ports
variable {n : Type} [Fintype n] [DecidableEq n] {K : Type} [Field K]

theorem inv_symm (A : Matrix n n K) (h : Aᵀ = A) : (A⁻¹)ᵀ = A⁻¹ := by
  rw [transpose_nonsing_inv, h]

/-- With a symmetric system matrix, the port response `cᵢ · A⁻¹ cⱼ` is symmetric in the ports. -/
theorem port_reciprocity (A : Matrix n n K) (h : Aᵀ = A) (ci cj : n → K) :
    ci ⬝ᵥ (A⁻¹ *ᵥ cj) = cj ⬝ᵥ (A⁻¹ *ᵥ ci) := by
  rw [dotProduct_mulVec, ← mulVec_transpose, inv_symm A h, dotProduct_comm]

/-- `Problem.sparams` (wave ports): RHS `2 cⱼ`, modal amplitude `pᵢ = cᵢ · x / Nᵢ`, `Sᵢⱼ = (pᵢ − δᵢⱼ) wᵢ/wⱼ` with
power weights `wᵢ² = Nᵢ` (up to the common factor 1/(j k₀ Z₀)): the S-matrix is symmetric. -/
theorem smatrix_symm {P : Type} [DecidableEq P] (A : Matrix n n K) (h : Aᵀ = A) (c : P → n → K) (N w : P → K)
    (hw : ∀ i, N i = w i * w i) (hw0 : ∀ i, w i ≠ 0) (i j : P) :
    let S : P → P → K := fun i j => ((c i ⬝ᵥ (A⁻¹ *ᵥ ((2 : K) • c j))) / N i - if i = j then 1 else 0) * w i / w j
    S i j = S j i := by
  simp only
  rw [mulVec_smul, dotProduct_smul, mulVec_smul, dotProduct_smul, port_reciprocity A h (c i) (c j), hw i, hw j]
  have hi := hw0 i
  have hj := hw0 j
  by_cases hij : i = j
  · subst hij; rfl
  · simp [hij, Ne.symm hij]
    field_simp

omit [DecidableEq n] in
/-- `Problem.system` (wave ports): with `c = M h`, `N = e · c` and a port field that is exactly the mode,
`x = (a + b) e`, the extracted amplitude is `a + b` and the port term `p c − 2a c` equals the exact modal
boundary term `−(a − b) c` (= ∫ v · (n × curl E)). -/
theorem wave_port_exact (M : Matrix n n K) (e h : n → K) (a b : K) (hN : e ⬝ᵥ (M *ᵥ h) ≠ 0) :
    let c := M *ᵥ h
    let N := e ⬝ᵥ c
    let p := (c ⬝ᵥ ((a + b) • e)) / N
    p = a + b ∧ p • c - (2 * a) • c = (-(a - b)) • c := by
  simp only
  have hp : ((M *ᵥ h) ⬝ᵥ ((a + b) • e)) / (e ⬝ᵥ (M *ᵥ h)) = a + b := by
    rw [dotProduct_smul, dotProduct_comm, smul_eq_mul]; field_simp
  refine ⟨hp, ?_⟩
  rw [hp, ← sub_smul]; congr 1; ring

end Ports

/-- Lumped port (Norton source `I_s = V_s / R` in parallel with the port resistance `R`, current into the device
`I = I_s − V/R`): the power waves `a = (V + R I)/(2√R)`, `b = (V − R I)/(2√R)` are `V_s/(2√R)` and
`(2V − V_s)/(2√R)`, so `S_jj = 2V/V_s − 1` and `S_ij = 2Vᵢ/V_s` (`Problem.sparams`). -/
theorem lumped_waves (R V Vs : ℝ) (hR : 0 < R) :
    let I := Vs / R - V / R
    (V + R * I) / (2 * Real.sqrt R) = Vs / (2 * Real.sqrt R) ∧
    (V - R * I) / (2 * Real.sqrt R) = (2 * V - Vs) / (2 * Real.sqrt R) := by
  simp only
  constructor <;> congr 1 <;> field_simp <;> ring

/-- Discrete adjoint over any commutative ring (complex FEM systems): `Aᵀλ = g`, `A w = r` ⇒ `λ · r = g · w`.
With the complex-symmetric `A = Aᵀ` the adjoint solve reuses the forward factorisation (`fem._Solve.backward`). -/
theorem adjoint_eq_tangent_field {n : Type} [Fintype n] {R : Type} [CommRing R] (A : Matrix n n R)
    (g lm w r : n → R) (hl : Aᵀ *ᵥ lm = g) (hw : A *ᵥ w = r) : lm ⬝ᵥ r = g ⬝ᵥ w := by
  rw [← hw, ← hl, dotProduct_mulVec, mulVec_transpose]

/-! ### Second-order hierarchical Nédélec elements (`basis.py`)

A basis function is a sum of two terms `c · λ^α · ∇λ_m`. Element matrices use the exact monomial integral
`∫ λ^α = dim! · meas · α! / (|α| + dim)!` (`intMono`, divided by `meas`). -/

structure Term (nv : ℕ) where
  c : Int
  α : Fin nv → ℕ
  m : Fin nv

/-- Unit exponent vector `e_i`, and pointwise sum / difference of exponent vectors. -/
def ev {nv : ℕ} (i : Fin nv) : Fin nv → ℕ := fun k => if k = i then 1 else 0
def addα {nv : ℕ} (f g : Fin nv → ℕ) : Fin nv → ℕ := fun k => f k + g k
def subα {nv : ℕ} (f g : Fin nv → ℕ) : Fin nv → ℕ := fun k => f k - g k

lemma addα_comm {nv : ℕ} (f g : Fin nv → ℕ) : addα f g = addα g f := by
  funext k; simp only [addα]; omega

lemma subα_ev_self {nv : ℕ} (i : Fin nv) : subα (ev i) (ev i) = fun _ => 0 := by
  funext k; simp only [subα, ev]; split_ifs <;> rfl

/-- `basis.vector_basis(4, 2)`: 6 Whitney, 6 edge gradients, 8 face functions (2 per face). -/
def tetBasis2 : Fin 20 → Fin 2 → Term 4 := ![
  ![⟨1, ev 0, 1⟩, ⟨-1, ev 1, 0⟩], ![⟨1, ev 0, 2⟩, ⟨-1, ev 2, 0⟩], ![⟨1, ev 0, 3⟩, ⟨-1, ev 3, 0⟩],
  ![⟨1, ev 1, 2⟩, ⟨-1, ev 2, 1⟩], ![⟨1, ev 1, 3⟩, ⟨-1, ev 3, 1⟩], ![⟨1, ev 2, 3⟩, ⟨-1, ev 3, 2⟩],
  ![⟨1, ev 0, 1⟩, ⟨1, ev 1, 0⟩], ![⟨1, ev 0, 2⟩, ⟨1, ev 2, 0⟩], ![⟨1, ev 0, 3⟩, ⟨1, ev 3, 0⟩],
  ![⟨1, ev 1, 2⟩, ⟨1, ev 2, 1⟩], ![⟨1, ev 1, 3⟩, ⟨1, ev 3, 1⟩], ![⟨1, ev 2, 3⟩, ⟨1, ev 3, 2⟩],
  ![⟨1, addα (ev 0) (ev 1), 2⟩, ⟨-1, addα (ev 0) (ev 2), 1⟩], ![⟨1, addα (ev 1) (ev 0), 2⟩, ⟨-1, addα (ev 1) (ev 2), 0⟩],
  ![⟨1, addα (ev 0) (ev 1), 3⟩, ⟨-1, addα (ev 0) (ev 3), 1⟩], ![⟨1, addα (ev 1) (ev 0), 3⟩, ⟨-1, addα (ev 1) (ev 3), 0⟩],
  ![⟨1, addα (ev 0) (ev 2), 3⟩, ⟨-1, addα (ev 0) (ev 3), 2⟩], ![⟨1, addα (ev 2) (ev 0), 3⟩, ⟨-1, addα (ev 2) (ev 3), 0⟩],
  ![⟨1, addα (ev 1) (ev 2), 3⟩, ⟨-1, addα (ev 1) (ev 3), 2⟩], ![⟨1, addα (ev 2) (ev 1), 3⟩, ⟨-1, addα (ev 2) (ev 3), 1⟩]]

/-- `basis.vector_basis(3, 2)`: 3 Whitney, 3 edge gradients, 2 face functions. -/
def triBasis2 : Fin 8 → Fin 2 → Term 3 := ![
  ![⟨1, ev 0, 1⟩, ⟨-1, ev 1, 0⟩], ![⟨1, ev 0, 2⟩, ⟨-1, ev 2, 0⟩], ![⟨1, ev 1, 2⟩, ⟨-1, ev 2, 1⟩],
  ![⟨1, ev 0, 1⟩, ⟨1, ev 1, 0⟩], ![⟨1, ev 0, 2⟩, ⟨1, ev 2, 0⟩], ![⟨1, ev 1, 2⟩, ⟨1, ev 2, 1⟩],
  ![⟨1, addα (ev 0) (ev 1), 2⟩, ⟨-1, addα (ev 0) (ev 2), 1⟩], ![⟨1, addα (ev 1) (ev 0), 2⟩, ⟨-1, addα (ev 1) (ev 2), 0⟩]]

section Generic2
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [OfNat α 0] [OfNat α 1] [OfNat α 2] [Transc α]

def icast (c : Int) : α := if 0 ≤ c then Transc.natCast c.toNat else -(Transc.natCast (-c).toNat)

def sum2 (f : Fin 2 → α) : α := f 0 + f 1
def sumF {nv : ℕ} (f : Fin nv → α) : α := (List.finRange nv).foldl (fun acc k => acc + f k) 0

/-- `∫ λ^a / meas = dim! a! / (|a| + dim)!` (`basis._int_mono`). -/
def intMono {nv : ℕ} (dim : ℕ) (a : Fin nv → ℕ) : α :=
  Transc.natCast (Nat.factorial dim * (List.finRange nv).foldl (fun acc k => acc * Nat.factorial (a k)) 1) /
    Transc.natCast (Nat.factorial ((List.finRange nv).foldl (fun acc k => acc + a k) 0 + dim))

/-- `basis.mass`: `meas Σ_{s,t} c_s c_t ∫λ^(α_s+α_t) (G_{m_s} · ε G_{m_t})`. -/
def mass2 {nv n : ℕ} (B : Fin n → Fin 2 → Term nv) (dim : ℕ) (G : Fin nv → V3 α) (meas : α) (eps : V3 α)
    (a b : Fin n) : α :=
  meas * sum2 (fun s => sum2 (fun t =>
    icast ((B a s).c * (B b t).c) * intMono dim (addα (B a s).α (B b t).α) * gramD G eps (B a s).m (B b t).m))

/-- `(G_k × G_m) · ν (G_l × G_n)`. -/
def crossDot {nv : ℕ} (G : Fin nv → V3 α) (nu : V3 α) (k m l n : Fin nv) : α :=
  (cross (G k) (G m)).x * nu.x * (cross (G l) (G n)).x + (cross (G k) (G m)).y * nu.y * (cross (G l) (G n)).y
    + (cross (G k) (G m)).z * nu.z * (cross (G l) (G n)).z

/-- `basis.stiffness`: curl(c λ^α ∇λ_m) = Σ_k c α_k λ^(α−e_k) (∇λ_k × ∇λ_m). -/
def stiff2 {nv n : ℕ} (B : Fin n → Fin 2 → Term nv) (dim : ℕ) (G : Fin nv → V3 α) (meas : α) (nu : V3 α)
    (a b : Fin n) : α :=
  meas * sum2 (fun s => sumF (fun k => sum2 (fun t => sumF (fun l =>
    icast ((B a s).c * ((B a s).α k : Int) * (B b t).c * ((B b t).α l : Int)) *
      intMono dim (addα (subα (B a s).α (ev k)) (subα (B b t).α (ev l))) *
      crossDot G nu k (B a s).m l (B b t).m))))

/-- `basis.moments`: `∫ w_a · u = meas Σ_s c_s ∫λ^(α_s) (G_{m_s} · u)`. -/
def moment2 {nv n : ℕ} (B : Fin n → Fin 2 → Term nv) (dim : ℕ) (G : Fin nv → V3 α) (meas : α) (u : V3 α)
    (a : Fin n) : α :=
  meas * sum2 (fun s => icast (B a s).c * intMono dim (B a s).α * dot (G (B a s).m) u)

end Generic2

section Order2Proofs

lemma icast_real (c : Int) : (icast c : ℝ) = (c : ℝ) := by
  unfold icast
  split_ifs with h
  · rw [Transc.natCast_real]
    have h1 := congrArg (fun z : ℤ => (z : ℝ)) (Int.toNat_of_nonneg h)
    simp only [Int.cast_natCast] at h1
    exact h1
  · rw [Transc.natCast_real]
    have h1 : (((-c).toNat : ℤ) : ℝ) = ((-c : ℤ) : ℝ) := by rw [Int.toNat_of_nonneg (by omega)]
    simp only [Int.cast_natCast] at h1
    rw [h1]; push_cast; ring

/-- The term of the curl-curl entry for (function a, term s, curl index k) × (function b, term t, index l). -/
noncomputable def sTerm {n : ℕ} (B : Fin n → Fin 2 → Term 4) (dim : ℕ) (G : Fin 4 → V3 ℝ) (nu : V3 ℝ)
    (a : Fin n) (p : Fin 2 × Fin 4) (b : Fin n) (q : Fin 2 × Fin 4) : ℝ :=
  icast ((B a p.1).c * ((B a p.1).α p.2 : Int) * (B b q.1).c * ((B b q.1).α q.2 : Int)) *
    intMono dim (addα (subα (B a p.1).α (ev p.2)) (subα (B b q.1).α (ev q.2))) *
    crossDot G nu p.2 (B a p.1).m q.2 (B b q.1).m

lemma sumF_four (f : Fin 4 → ℝ) : sumF f = ∑ k, f k := by
  simp [sumF, List.finRange_succ, List.foldl, Fin.sum_univ_succ]; ring

lemma stiff2_eq {n : ℕ} (B : Fin n → Fin 2 → Term 4) (dim : ℕ) (G : Fin 4 → V3 ℝ) (meas : ℝ) (nu : V3 ℝ)
    (a b : Fin n) : stiff2 B dim G meas nu a b = meas * ∑ p, ∑ q, sTerm B dim G nu a p b q := by
  simp only [stiff2, sum2, sumF_four, sTerm, Fintype.sum_prod_type, Fin.sum_univ_two]

lemma crossDot_symm {K : Type} [Field K] {nv : ℕ} (G : Fin nv → V3 K) (nu : V3 K) (k m l n : Fin nv) :
    crossDot G nu k m l n = crossDot G nu l n k m := by
  simp only [crossDot, cross]; ring

lemma sTerm_symm {n : ℕ} (B : Fin n → Fin 2 → Term 4) (dim : ℕ) (G : Fin 4 → V3 ℝ) (nu : V3 ℝ)
    (a : Fin n) (p : Fin 2 × Fin 4) (b : Fin n) (q : Fin 2 × Fin 4) :
    sTerm B dim G nu a p b q = sTerm B dim G nu b q a p := by
  simp only [sTerm, icast_real]
  rw [addα_comm, crossDot_symm]
  push_cast; ring

theorem stiff2_symm {n : ℕ} (B : Fin n → Fin 2 → Term 4) (dim : ℕ) (G : Fin 4 → V3 ℝ) (meas : ℝ) (nu : V3 ℝ)
    (a b : Fin n) : stiff2 B dim G meas nu a b = stiff2 B dim G meas nu b a := by
  rw [stiff2_eq, stiff2_eq, Finset.sum_comm]
  refine congrArg (fun z => meas * z) ?_
  refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun p _ => ?_
  exact sTerm_symm B dim G nu a p b q

lemma mTerm_symm {K : Type} [Field K] [Transc K] {nv n : ℕ} (B : Fin n → Fin 2 → Term nv) (dim : ℕ)
    (G : Fin nv → V3 K) (eps : V3 K) (a : Fin n) (s : Fin 2) (b : Fin n) (t : Fin 2) :
    icast ((B a s).c * (B b t).c) * intMono dim (addα (B a s).α (B b t).α) * gramD G eps (B a s).m (B b t).m =
      icast ((B b t).c * (B a s).c) * intMono dim (addα (B b t).α (B a s).α) * gramD G eps (B b t).m (B a s).m := by
  rw [mul_comm (B a s).c, addα_comm, gramD_symm]

theorem mass2_symm {K : Type} [Field K] [Transc K] {nv n : ℕ} (B : Fin n → Fin 2 → Term nv) (dim : ℕ)
    (G : Fin nv → V3 K) (meas : K) (eps : V3 K) (a b : Fin n) :
    mass2 B dim G meas eps a b = mass2 B dim G meas eps b a := by
  simp only [mass2, sum2]
  rw [mTerm_symm B dim G eps a 0 b 0, mTerm_symm B dim G eps a 0 b 1, mTerm_symm B dim G eps a 1 b 0,
    mTerm_symm B dim G eps a 1 b 1]
  ring

/-- No spurious modes at order 2: every edge-gradient function `∇(λᵢλⱼ)` has zero curl; its curl terms cancel
for every term `q` of every other function, so its row of the curl-curl matrix vanishes. -/
theorem stiff2_grad_row_zero (G : Fin 4 → V3 ℝ) (meas : ℝ) (nu : V3 ℝ) (e : Fin 6) (b : Fin 20) :
    stiff2 tetBasis2 3 G meas nu ⟨6 + e.val, by omega⟩ b = 0 := by
  rw [stiff2_eq, Finset.sum_comm]
  have : ∀ q : Fin 2 × Fin 4, ∑ p, sTerm tetBasis2 3 G nu ⟨6 + e.val, by omega⟩ p b q = 0 := by
    intro q
    fin_cases e <;>
      simp only [sTerm, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.sum_univ_four, tetBasis2, Fin.isValue,
        icast_real] <;>
      simp [ev, subα_ev_self, crossDot, cross] <;> ring
  simp [this]

lemma intMono_pair (i j : Fin 4) : (intMono 3 (addα (ev i) (ev j)) : ℝ) = if i = j then 1 / 10 else 1 / 20 := by
  fin_cases i <;> fin_cases j <;>
    simp [intMono, addα, ev, List.finRange_succ, List.foldl, Nat.factorial, Transc.natCast_real] <;> norm_num

lemma intMono_zero : (intMono 3 (fun _ : Fin 4 => 0) : ℝ) = 1 := by
  simp [intMono, List.finRange_succ, List.foldl, Nat.factorial, Transc.natCast_real]

set_option maxHeartbeats 2000000 in
/-- On the Whitney functions the order-2 engine reproduces the proved first-order mass matrix exactly. -/
theorem mass2_whitney (G : Fin 4 → V3 ℝ) (meas : ℝ) (eps : V3 ℝ) (a b : Fin 6) :
    mass2 tetBasis2 3 G meas eps ⟨a.val, by omega⟩ ⟨b.val, by omega⟩ = whitneyMass G meas eps tetEdges 20 a b := by
  fin_cases a <;> fin_cases b <;>
    simp only [mass2, sum2, tetBasis2, Fin.isValue, icast_real, whitneyMass, lmat, tetEdges] <;>
    simp [intMono, addα, ev, List.finRange_succ, List.foldl, Nat.factorial, Transc.natCast_real] <;> ring

set_option maxHeartbeats 4000000 in
set_option linter.unreachableTactic false in
set_option linter.unusedTactic false in
/-- … and the proved first-order curl-curl matrix. -/
theorem stiff2_whitney (G : Fin 4 → V3 ℝ) (V : ℝ) (nu : V3 ℝ) (a b : Fin 6) :
    stiff2 tetBasis2 3 G V nu ⟨a.val, by omega⟩ ⟨b.val, by omega⟩ = stiffness G V nu a b := by
  rw [stiff2_eq]
  fin_cases a <;> fin_cases b <;>
    simp only [sTerm, Fintype.sum_prod_type, Fin.sum_univ_two, Fin.sum_univ_four, tetBasis2, Fin.isValue,
      icast_real] <;>
    simp [ev, subα_ev_self, intMono, addα, List.finRange_succ, List.foldl, Nat.factorial, Transc.natCast_real,
      crossDot, cross, stiffness, tetCurl, tetEdges, vscale] <;> first | ring1 | (left; ring1) | simp

end Order2Proofs

/-! ### Executable versions for the differential test -/

def v3 (a : Array Float) (i : ℕ) : V3 Float := ⟨Exec.arg a i, Exec.arg a (i + 1), Exec.arg a (i + 2)⟩
def pts4 (a : Array Float) : Fin 4 → V3 Float := fun k => v3 a (3 * k.val)
def pts3 (a : Array Float) : Fin 3 → V3 Float := fun k => v3 a (3 * k.val)
def flat (v : V3 Float) : List Float := [v.x, v.y, v.z]

/-- `bary X(12)` → G₀..G₃ (12), V. -/
def runBary (a : Array Float) : Array Float :=
  let G := baryG (pts4 a)
  ((List.finRange 4).flatMap (fun k => flat (G k)) ++ [tetVol (pts4 a)]).toArray

/-- `curl X(12)` → curl w for the 6 edges (18). -/
def runCurl (a : Array Float) : Array Float :=
  ((List.finRange 6).flatMap (fun e => flat (tetCurl (baryG (pts4 a)) e))).toArray

/-- `stiff X(12) nu(3)` → S (36, row major). -/
def runStiff (a : Array Float) : Array Float :=
  let G := baryG (pts4 a)
  let V := tetVol (pts4 a)
  let nu := v3 a 12
  ((List.finRange 6).flatMap (fun i => (List.finRange 6).map (fun j => stiffness G V nu i j))).toArray

/-- `mass X(12) eps(3)` → M (36, row major). -/
def runMass (a : Array Float) : Array Float :=
  let G := baryG (pts4 a)
  let V := tetVol (pts4 a)
  let eps := v3 a 12
  ((List.finRange 6).flatMap (fun i => (List.finRange 6).map (fun j => whitneyMass G V eps tetEdges 20 i j))).toArray

/-- `tri X(9)` → g₀..g₂ (9), A. -/
def runTri (a : Array Float) : Array Float :=
  let G := triG (pts3 a)
  ((List.finRange 3).flatMap (fun k => flat (G k)) ++ [triArea (pts3 a)]).toArray

/-- `trimass X(9)` → Mt (9, row major). -/
def runTriMass (a : Array Float) : Array Float :=
  let G := triG (pts3 a)
  let A := triArea (pts3 a)
  ((List.finRange 3).flatMap (fun i => (List.finRange 3).map (fun j => whitneyMass G A ⟨1, 1, 1⟩ triEdges 12 i j))).toArray

/-- `lumpq X(9) u(3)` → q (3). -/
def runLumpQ (a : Array Float) : Array Float :=
  ((List.finRange 3).map (fun e => lumpQ (pts3 a) (v3 a 9) e)).toArray

/-- `mass2 X(12) eps(3)` → order-2 tet mass (400); `stiff2 X(12) nu(3)` → order-2 stiffness (400). -/
def runMass2 (a : Array Float) : Array Float :=
  let G := baryG (pts4 a)
  ((List.finRange 20).flatMap (fun i => (List.finRange 20).map (fun j =>
    mass2 tetBasis2 3 G (tetVol (pts4 a)) (v3 a 12) i j))).toArray

def runStiff2 (a : Array Float) : Array Float :=
  let G := baryG (pts4 a)
  ((List.finRange 20).flatMap (fun i => (List.finRange 20).map (fun j =>
    stiff2 tetBasis2 3 G (tetVol (pts4 a)) (v3 a 12) i j))).toArray

/-- `trimass2 X(9)` → order-2 tangential surface mass (64); `moment2 X(9) u(3)` → ∫ w · u (8). -/
def runTriMass2 (a : Array Float) : Array Float :=
  let G := triG (pts3 a)
  ((List.finRange 8).flatMap (fun i => (List.finRange 8).map (fun j =>
    mass2 triBasis2 2 G (triArea (pts3 a)) ⟨1, 1, 1⟩ i j))).toArray

def runMoment2 (a : Array Float) : Array Float :=
  ((List.finRange 8).map (fun i => moment2 triBasis2 2 (triG (pts3 a)) (triArea (pts3 a)) (v3 a 9) i)).toArray

end FEM3D

def main : IO Unit :=
  Simulate.Exec.serve [("bary", FEM3D.runBary), ("curl", FEM3D.runCurl), ("stiff", FEM3D.runStiff),
    ("mass", FEM3D.runMass), ("tri", FEM3D.runTri), ("trimass", FEM3D.runTriMass), ("lumpq", FEM3D.runLumpQ),
    ("mass2", FEM3D.runMass2), ("stiff2", FEM3D.runStiff2), ("trimass2", FEM3D.runTriMass2), ("moment2", FEM3D.runMoment2)]
