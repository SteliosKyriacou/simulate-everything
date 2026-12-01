import Simulate

/-!
# Correctness of the 3-D RANS–SST finite-volume solver (`examples/rans3d/`)

The solver's pointwise formulas are written **once, generically over the scalar type `α`**, following the
operation order of the Python/torch code. The theorems are proved at `α := ℝ`. The *same* definitions are
executed at `α := Float` by `main` (end of file); `simulate check` feeds them the cases printed by
`../difftest.py` (which calls the solver's own functions) and compares the outputs bit pattern by bit pattern.

| theorem | statement | code (differential-test function) |
|---|---|---|
| `ratBasis_sum`, `ratBasis_nonneg` | NURBS rational basis: partition of unity, non-negative | `nurbs.nurbs_surface` |
| `nurbs_eq_quotient` | `Σ Rᵢ Pᵢ = (Σ wᵢNᵢPᵢ)/(Σ wᵢNᵢ)` | `nurbs_surface` |
| `surfCoord_eq_nurbsPt` | the executed tensor-product quotient *is* the rational NURBS point | `nurbs_surface` (`nurbs`, `wingsurf`) |
| `nurbs_mem_convexHull`, `nurbs_affine` | convex-hull property, affine invariance | geometry sanity |
| `nurbs_ctrl_update`, `nurbs_ctrl_hasFDerivAt`, `nurbs_weight_hasDerivAt` | exact shape derivatives `∂S/∂P_j`, `∂S/∂w_j` | design gradients |
| `wing_root_on_symmetry_plane` | the masked root row puts the root section exactly on `y = 0` | `WingMesh.surface` (`wingsurf`) |
| `bsp_support`, `coxDeBoor_coeff`, `coxDeBoor_sum_step`, `coxDeBoor_partition`, `bsp_zero_partition`, `tensor_partition` | Cox–de Boor: support, partition of unity | `nurbs.bspline_basis` |
| `bspG_eq_bsp`, `bsp0_interior` | the executed recursion (`a > 0` guards, end-point rule) = textbook Cox–de Boor | `bspline_basis` (`bspline`) |
| `quad_vector_loop`, `hex_gcl`, `metrics_gcl` | face vectors close every hexahedron (discrete GCL) | `rans.quad_vector`, `rans.metrics` (`quadvec`, `metrics`) |
| `cellVol_translate` | the executed cell volume is translation invariant | `rans.metrics` (`metrics`) |
| `prim_cons` | primitive ∘ conservative = identity | `rans.prim`, `rans.cons` (`prim`, `cons`) |
| `sutherland_pos` | Sutherland viscosity is positive | `rans.sutherland` (`sutherland`) |
| `euler_flux_linear`, `euler_flux_sub`, `euler_flux_zero`, `freestream_cell` | inviscid flux linear in `S`; uniform flow is exact in any hex | `rans.euler_flux` |
| `roe_consistent`, `roeDn_odd`, `roeAvg_symm`, `area_neg`, `roe_conservative`, `roe_turb_conservative` | executed Roe flux: consistent, antisymmetric (mean flow and k-ω) | `rans.roe_flux` (`roe`) |
| `turb_flux_conservative`, `turb_flux_consistent` | k-ω convection by the Roe mass flux | `roe_flux` (k, ω part) |
| `sabs_neg`, `sabs_ge_abs`, `sabs_pos`, `sabs_hasDerivAt` | smooth `|·|` (entropy fix) | `rans.sabs` (`smooth`) |
| `wall_flux_no_mass`, `wall_flux_no_energy`, `wall_flux_no_turb`, `force_eq_wall_flux` | no-slip wall fluxes; force = −Σ wall momentum flux | `RANS._axis_flux`, `WingSim.outputs` |
| `structured_conservation3`, `slit_cancels` | Σ residuals = boundary fluxes; slit fluxes cancel | `RANS.residual` |
| `stress_symm`, `viscous_dissipation_nonneg`, `viscous_flux_odd`, `viscous_flux_no_mass` | executed viscous flux: symmetric stress, `τ:∇u ≥ 0`, conservative | `rans.viscous_flux` (`viscous`) |
| `face_gradient_normal`, `wall_shear_dissipative`, `limited_correction_bound` | face gradient, wall shear, limited k-ω correction | `RANS._axis_flux` |
| `sqrt_ge_abs_sub`, `smax_ge_left`, `smax_ge_right`, `smin_le_left`, `smin_le_right`, `smax_sub_max_le`, `spos_pos`, `e2w_pos`, `smaxC_eq_smax`, `sminC_eq_smin` | smoothed max/min/positive part; the executed cancellation-free branches equal the closed forms | `rans.smax`, `smin`, `spos`, `_e2` (`smooth`) |
| `mut_nonneg`, `F_blend_bounds`, `blend_between`, `destruction_nonpos`, `Pk_le_limit` | SST sign / bound properties (closed forms) | `rans.sst_cell`, `sst_source` |
| `sst_F1_bounds`, `sst_F2_bounds`, `sst_sigk_between`, `sst_wp_pos`, `sst_mut_nonneg`, `sst_Pk_le_limit`, `sst_k_source_le_production` | the same properties for the executed SST cell function | `sst_cell`, `sst_source` (`sst`) |
| `split_source_k_hasDerivAt`, `split_source_w_hasDerivAt`, `split_source_diag_pos` | preconditioner source linearisation has a positive diagonal | `sst_source_split` |
| `vanalbada_uniform`, `vanalbada_symm`, `muscl_consistent`, `muscl_uniform` | the limiter reconstructs uniform data exactly | `rans.vanalbada`, `rans.muscl` (`muscl`) |
| `forces_rotation`, `forces_split`, `forces_inviscid` | executed CL/CD/CM: rotation of the force, CD = CD_p + CD_f, no friction ⇒ CD = CD_p | `WingSim.outputs` (`forces`) |
| `rans_adjoint`, `adjoint_inexact_error` | adjoint gradient = total derivative; inexact-adjoint error `rᵀw` | `WingSim.gradients` |
-/

namespace RANS3D

open Simulate Finset BigOperators

/-- Scalar functions beyond `Simulate.Transc` that the solver uses (`tanh` in the SST blending, `pow` in
Sutherland's law). ℝ: Mathlib's; Float: libm. -/
class Ext (α : Type) where
  tanh : α → α
  rpow : α → α → α

noncomputable instance : Ext ℝ := ⟨Real.tanh, fun x y => x ^ y⟩
instance : Ext Float := ⟨Float.tanh, Float.pow⟩

@[simp] lemma Ext.tanh_real (x : ℝ) : Ext.tanh x = Real.tanh x := rfl
@[simp] lemma Ext.rpow_real (x y : ℝ) : Ext.rpow x y = x ^ y := rfl

noncomputable section

/-! ## 0. Generic definitions (ℝ for the proofs, Float for the differential test) -/

abbrev V3 (α : Type) := α × α × α
/-- Mean-flow flux / state vector `(mass, momentum, energy)`. -/
abbrev MF (α : Type) := α × V3 α × α

/-- Primitive state `(ρ, u, p, k, ω)` (`rans.prim`). -/
structure Prim (α : Type) where
  r : α
  u : V3 α
  p : α
  k : α
  w : α

/-- Conservative state `(ρ, ρu, ρE, ρk, ρω)`. -/
structure Cons (α : Type) where
  r : α
  m : V3 α
  E : α
  rk : α
  rw : α

/-- Roe-averaged quantities `(ρ̃, ũ, H̃, |ũ|², c̃², c̃)`. -/
structure Avg (α : Type) where
  rt : α
  ut : V3 α
  Ht : α
  q2 : α
  c2 : α
  c : α

/-- SST-2003 model constants (`rans.SST`). -/
structure SSTc (α : Type) where
  a1 : α
  bs : α
  b1 : α
  b2 : α
  sk1 : α
  sk2 : α
  sw1 : α
  sw2 : α
  g1 : α
  g2 : α
  plim : α
  cdmin : α

/-- Everything `sst_cell` + `sst_source` return for one cell. -/
structure SSTout (α : Type) where
  mt : α
  F1 : α
  sigk : α
  sigw : α
  S2 : α
  kp : α
  wp : α
  gkw : α
  SF2 : α
  srck : α
  srcw : α
  Pk : α

section Generic
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [OfNat α 0] [OfNat α 1] [OfNat α 2]
  [OfNat α 3] [OfNat α 4] [OfNat α 8] [OfNat α 180] [OfNat α 500] [OfScientific α] [Transc α] [Ext α]
  [LT α] [LE α] [∀ a b : α, Decidable (a < b)] [∀ a b : α, Decidable (a ≤ b)]

/-! ### Vectors -/

def sm (c : α) (v : V3 α) : V3 α := (c * v.1, c * v.2.1, c * v.2.2)
def sdiv (v : V3 α) (c : α) : V3 α := (v.1 / c, v.2.1 / c, v.2.2 / c)
def dot (a b : V3 α) : α := a.1 * b.1 + a.2.1 * b.2.1 + a.2.2 * b.2.2
def cross (a b : V3 α) : V3 α :=
  (a.2.1 * b.2.2 - a.2.2 * b.2.1, a.2.2 * b.1 - a.1 * b.2.2, a.1 * b.2.1 - a.2.1 * b.1)
def area (S : V3 α) : α := Transc.sqrt (dot S S)

/-! ### NURBS (`nurbs.py`, `mesh.WingMesh.surface`) -/

/-- Index of the last non-empty knot span below knot `n` (`np.max(np.nonzero(t[:-1] < t[1:]))`). -/
def lastSpan (t : ℕ → α) : ℕ → ℕ
  | 0 => 0
  | n + 1 => if t n < t (n + 1) then n else lastSpan t n

/-- Degree-0 B-splines of `bspline_basis`, knots `t 0 … t n`: span indicators; at `u ≥ t n` the last
non-empty span takes the value 1 (so the curve interpolates its end point). -/
def bsp0 (t : ℕ → α) (n : ℕ) (u : α) (i : ℕ) : α :=
  if t n ≤ u then (if i = lastSpan t n then 1 else 0)
  else if t i ≤ u ∧ u < t (i + 1) then 1 else 0

/-- Cox–de Boor recursion exactly as executed: a term is skipped when its knot difference is not positive. -/
def bspG (t : ℕ → α) (u : α) (N0 : ℕ → α) : ℕ → ℕ → α
  | 0, i => N0 i
  | p + 1, i =>
    (if 0 < t (i + p + 1) - t i then (u - t i) / (t (i + p + 1) - t i) * bspG t u N0 p i else 0)
    + (if 0 < t (i + p + 2) - t (i + 1) then
        (t (i + p + 2) - u) / (t (i + p + 2) - t (i + 1)) * bspG t u N0 p (i + 1) else 0)

/-- One coordinate of the tensor-product NURBS point `Σ NᵢMⱼ(wᵢⱼPᵢⱼ) / Σ NᵢMⱼwᵢⱼ` (`nurbs_surface`). -/
def surfCoord (nu nv : ℕ) (Nu Mv : ℕ → α) (P w : ℕ → ℕ → α) : α :=
  sumN (fun i => sumN (fun j => Nu i * Mv j * (w i j * P i j)) nv) nu
    / sumN (fun i => sumN (fun j => Nu i * Mv j * w i j) nv) nu

def surfPt (nu nv : ℕ) (Nu Mv : ℕ → α) (P : ℕ → ℕ → V3 α) (w : ℕ → ℕ → α) : V3 α :=
  (surfCoord nu nv Nu Mv (fun i j => (P i j).1) w, surfCoord nu nv Nu Mv (fun i j => (P i j).2.1) w,
   surfCoord nu nv Nu Mv (fun i j => (P i j).2.2) w)

/-- The wing surface of `WingMesh.surface`: the 25 section basis functions with the last one folded onto
the first (row 24 ≡ row 0: closed trailing edge), and the root row held on the symmetry plane (`y ← 0·y`). -/
def closeTE (N : ℕ → α) (i : ℕ) : α := if i = 0 then N 0 + N 24 else N i
def maskRoot (P : ℕ → ℕ → V3 α) (i j : ℕ) : V3 α :=
  if j = 0 then ((P i j).1, (P i j).2.1 * 0, (P i j).2.2) else P i j
def wingPt (nv : ℕ) (Nfull Mv : ℕ → α) (P : ℕ → ℕ → V3 α) (w : ℕ → ℕ → α) : V3 α :=
  surfPt 24 nv (closeTE Nfull) Mv (maskRoot P) w

/-! ### Hexahedral metrics (`rans.quad_vector`, `rans.metrics`) -/

/-- Area vector of the quad `a b c d`: `½ (c − a) × (d − b)`. -/
def quadVec (a b c d : V3 α) : V3 α := sm (1 / 2) (cross (c - a) (d - b))
/-- Face centre `¼ (a + b + c + d)`. -/
def fctr (a b c d : V3 α) : V3 α := sm (1 / 4) (a + b + c + d)

variable (X : ℕ → ℕ → ℕ → V3 α)
def Si (i j k : ℕ) : V3 α := quadVec (X i j k) (X i (j + 1) k) (X i (j + 1) (k + 1)) (X i j (k + 1))
def Sj (i j k : ℕ) : V3 α := quadVec (X i j k) (X i j (k + 1)) (X (i + 1) j (k + 1)) (X (i + 1) j k)
def Sk (i j k : ℕ) : V3 α := quadVec (X i j k) (X (i + 1) j k) (X (i + 1) (j + 1) k) (X i (j + 1) k)
def xfi (i j k : ℕ) : V3 α := fctr (X i j k) (X i (j + 1) k) (X i (j + 1) (k + 1)) (X i j (k + 1))
def xfj (i j k : ℕ) : V3 α := fctr (X i j k) (X i j (k + 1)) (X (i + 1) j (k + 1)) (X (i + 1) j k)
def xfk (i j k : ℕ) : V3 α := fctr (X i j k) (X (i + 1) j k) (X (i + 1) (j + 1) k) (X i (j + 1) k)
/-- Cell volume `⅓ Σ_faces S·x_f` (divergence theorem applied to `x`). -/
def cellVol (i j k : ℕ) : α :=
  (1 / 3) * (((dot (Si X (i + 1) j k) (xfi X (i + 1) j k) - dot (Si X i j k) (xfi X i j k))
    + (dot (Sj X i (j + 1) k) (xfj X i (j + 1) k) - dot (Sj X i j k) (xfj X i j k)))
    + (dot (Sk X i j (k + 1)) (xfk X i j (k + 1)) - dot (Sk X i j k) (xfk X i j k)))
/-- Cell centre: mean of the 8 nodes. -/
def cellCtr (i j k : ℕ) : V3 α :=
  sm (1 / 8) (X i j k + X (i + 1) j k + X i (j + 1) k + X (i + 1) (j + 1) k + X i j (k + 1)
    + X (i + 1) j (k + 1) + X i (j + 1) (k + 1) + X (i + 1) (j + 1) (k + 1))

/-! ### State conversion, viscosity (`rans.prim`, `rans.cons`, `rans.sutherland`) -/

def prim (g : α) (Q : Cons α) : Prim α :=
  ⟨Q.r, sdiv Q.m Q.r, (g - 1) * (Q.E - (1 / 2) * Q.r * dot (sdiv Q.m Q.r) (sdiv Q.m Q.r)), Q.rk / Q.r,
   Q.rw / Q.r⟩

def cons (g : α) (W : Prim α) : Cons α :=
  ⟨W.r, sm W.r W.u, W.p / (g - 1) + (1 / 2) * W.r * dot W.u W.u, W.r * W.k, W.r * W.w⟩

/-- Sutherland's law in the solver's units: `θ = p/ρ`, `T/T∞ = γM²θ`, `μ∞ = 1/Re`. -/
def sutherland (θ g mach Tinf re : α) : α :=
  (1 / re) * Ext.rpow (θ * (g * (mach * mach))) 1.5 * (1 + 110.4 / Tinf)
    / (θ * (g * (mach * mach)) + 110.4 / Tinf)

/-! ### Convective fluxes (`rans.euler_flux`, `rans.roe_flux`) -/

def enthalpy (g : α) (W : Prim α) : α := g / (g - 1) * W.p / W.r + (1 / 2) * dot W.u W.u

/-- Physical inviscid flux through `S` (mean flow). -/
def eulerFlux (g : α) (W : Prim α) (S : V3 α) : MF α :=
  (W.r * dot W.u S, sm (W.r * dot W.u S) W.u + sm W.p S, W.r * dot W.u S * enthalpy g W)

/-- Smoothed absolute value `√(x² + e²)` (`rans.sabs`). -/
def sabs (x e : α) : α := Transc.sqrt (x * x + e * e)

/-- Central part of the Roe flux, `½ (F(L) + F(R))`, in the solver's operation order. -/
def roeCentral (g : α) (L R : Prim α) (S : V3 α) : MF α :=
  ((1 / 2) * (L.r * dot L.u S + R.r * dot R.u S),
   sm (1 / 2) (sm (L.r * dot L.u S) L.u + sm (R.r * dot R.u S) R.u + sm (L.p + R.p) S),
   (1 / 2) * (L.r * dot L.u S * enthalpy g L + R.r * dot R.u S * enthalpy g R))

/-- Roe weights `√ρ_L/(√ρ_L + √ρ_R)`, `√ρ_R/(√ρ_L + √ρ_R)`. -/
def wL (L R : Prim α) : α := Transc.sqrt L.r / (Transc.sqrt L.r + Transc.sqrt R.r)
def wR (L R : Prim α) : α := Transc.sqrt R.r / (Transc.sqrt L.r + Transc.sqrt R.r)
def utOf (L R : Prim α) : V3 α := sm (wL L R) L.u + sm (wR L R) R.u
def HtOf (g : α) (L R : Prim α) : α := wL L R * enthalpy g L + wR L R * enthalpy g R
def c2Of (g : α) (L R : Prim α) : α := (g - 1) * (HtOf g L R - (1 / 2) * dot (utOf L R) (utOf L R))

/-- Roe averages: square-root density weighting. -/
def roeAvg (g : α) (L R : Prim α) : Avg α :=
  ⟨Transc.sqrt L.r * Transc.sqrt R.r, utOf L R, HtOf g L R, dot (utOf L R) (utOf L R), c2Of g L R,
   Transc.sqrt (c2Of g L R)⟩

/-- Roe dissipation `|Â| ΔW` for the unit normal `n`, with entropy-fix widths `ea c̃` (acoustic waves) and
`ec c̃` (contact / shear wave). -/
def roeDn (A : Avg α) (ea ec : α) (n : V3 α) (dr dp : α) (du : V3 α) : MF α :=
  let Un := dot A.ut n
  let dUn := dot du n
  let l1 := sabs (Un - A.c) (ea * A.c)
  let l2 := sabs Un (ec * A.c)
  let l3 := sabs (Un + A.c) (ea * A.c)
  let a1 := (dp - A.rt * A.c * dUn) / (2 * A.c2)
  let a3 := (dp + A.rt * A.c * dUn) / (2 * A.c2)
  let a2 := dr - dp / A.c2
  (l1 * a1 + l2 * a2 + l3 * a3,
   sm (l1 * a1) (A.ut - sm A.c n) + sm (l2 * a2) A.ut + sm (l2 * A.rt) (du - sm dUn n)
     + sm (l3 * a3) (A.ut + sm A.c n),
   l1 * a1 * (A.Ht - A.c * Un) + l2 * a2 * (1 / 2) * A.q2 + l2 * A.rt * (dot A.ut du - Un * dUn)
     + l3 * a3 * (A.Ht + A.c * Un))

/-- `F − c D` componentwise. -/
def mfSub (F : MF α) (c : α) (D : MF α) : MF α := (F.1 - c * D.1, F.2.1 - sm c D.2.1, F.2.2 - c * D.2.2)

/-- Roe flux (mean flow): `½(F(L) + F(R)) − ½|S| |Â|(R − L)` with `n = S/|S|`. -/
def roeFlux (g ea ec : α) (L R : Prim α) (S : V3 α) : MF α :=
  mfSub (roeCentral g L R S) ((1 / 2) * area S)
    (roeDn (roeAvg g L R) ea ec (sdiv S (area S)) (R.r - L.r) (R.p - L.p) (R.u - L.u))

/-- k-ω convection with the Roe mass flux `m` (smooth upwinding, width `em`). -/
def turbFlux (m em kL kR : α) : α := (1 / 2) * (m * (kL + kR) - sabs m em * (kR - kL))

/-- The k and ω fluxes of `roe_flux` (width `1e-8 |S|`). -/
def roeTurb (g ea ec : α) (L R : Prim α) (S : V3 α) : α × α :=
  (turbFlux (roeFlux g ea ec L R S).1 (1e-8 * area S) L.k R.k,
   turbFlux (roeFlux g ea ec L R S).1 (1e-8 * area S) L.w R.w)

/-- No-slip adiabatic wall face: `(0, p_w S, 0)`. -/
def wallFlux (pw : α) (S : V3 α) : MF α := (0, sm pw S, 0)

/-! ### MUSCL / van Albada (`rans.vanalbada`, `rans.muscl`) -/

def vanAlbada (a b e : α) : α := (a * (b * b + e) + b * (a * a + e)) / (a * a + b * b + 2 * e)

/-- Limited left/right face values from `W_{L-1}, W_L, W_R, W_{R+1}` (one component). -/
def muscl (le ref2 WLL WL WR WRR : α) : α × α :=
  (WL + (1 / 2) * vanAlbada (WL - WLL) (WR - WL) (le * le * (WL * WL + ref2)),
   WR - (1 / 2) * vanAlbada (WR - WL) (WRR - WR) (le * le * (WR * WR + ref2)))

/-! ### Viscous flux (`rans.viscous_flux`) -/

/-- Newtonian stress `τ = μ(G + Gᵀ − ⅔ tr G I)`, `G a b = ∂u_a/∂x_b`. -/
def stress (μ : α) (G : Fin 3 → Fin 3 → α) (a b : Fin 3) : α :=
  μ * (G a b + G b a - (2 / 3) * (G 0 0 + G 1 1 + G 2 2) * (if a = b then 1 else 0))

/-- `τ S` (row `a`). -/
def tauS (μ : α) (G : Fin 3 → Fin 3 → α) (S : V3 α) : V3 α :=
  (stress μ G 0 0 * S.1 + stress μ G 0 1 * S.2.1 + stress μ G 0 2 * S.2.2,
   stress μ G 1 0 * S.1 + stress μ G 1 1 * S.2.1 + stress μ G 1 2 * S.2.2,
   stress μ G 2 0 * S.1 + stress μ G 2 1 * S.2.1 + stress μ G 2 2 * S.2.2)

/-- Viscous face flux `(0, τS, τS·u + κ ∇θ·S)` and the k, ω diffusion fluxes. -/
def viscousFlux (uf : V3 α) (G : Fin 3 → Fin 3 → α) (Gt Gk Gw : V3 α) (mu mt sigk sigw g pr prt : α)
    (S : V3 α) : MF α × α × α :=
  ((0, tauS (mu + mt) G S,
    dot (tauS (mu + mt) G S) uf + (mu / pr + mt / prt) * g / (g - 1) * dot Gt S),
   (mu + sigk * mt) * dot Gk S, (mu + sigw * mt) * dot Gw S)

/-! ### Smooth switches and the SST model (`rans._e2`, `smax`, `smin`, `spos`, `sst_cell`, `sst_source`) -/

/-- Smoothing width `e² = rel² a² b² / (a² + b² + 10⁻²⁸⁰) + 10⁻²⁸⁰`. -/
def e2w (rel a b : α) : α := rel * rel * (a * a) * (b * b) / (a * a + b * b + 1e-280) + 1e-280

/-- Executed smooth max: `½(a + b + s)`, or the cancellation-free `(ab − e²/4) / smin` when `a + b < 0`. -/
def smaxC (a b e2 : α) : α :=
  if a + b < 0 then (a * b - (1 / 4) * e2) / ((1 / 2) * (a + b - Transc.sqrt ((a - b) * (a - b) + e2)))
  else (1 / 2) * (a + b + Transc.sqrt ((a - b) * (a - b) + e2))

/-- Executed smooth min: `½(a + b − s)`, or `(ab − e²/4) / smax` when `a + b > 0`. -/
def sminC (a b e2 : α) : α :=
  if 0 < a + b then (a * b - (1 / 4) * e2) / ((1 / 2) * (a + b + Transc.sqrt ((a - b) * (a - b) + e2)))
  else (1 / 2) * (a + b - Transc.sqrt ((a - b) * (a - b) + e2))

def smaxE (rel a b : α) : α := smaxC a b (e2w rel a b)
def sminE (rel a b : α) : α := sminC a b (e2w rel a b)

/-- Smooth positive part `½(x + √(x² + e²))`. -/
def spos (x e : α) : α := (1 / 2) * (x + Transc.sqrt (x * x + e * e))

/-- `Sᵢⱼ = ½(Gᵢⱼ + Gⱼᵢ)` and `2 SᵢⱼSᵢⱼ`. -/
def sij (G : Fin 3 → Fin 3 → α) (a b : Fin 3) : α := (1 / 2) * (G a b + G b a)
def strain2 (G : Fin 3 → Fin 3 → α) : α :=
  2 * (sij G 0 0 * sij G 0 0 + sij G 0 1 * sij G 0 1 + sij G 0 2 * sij G 0 2
    + sij G 1 0 * sij G 1 0 + sij G 1 1 * sij G 1 1 + sij G 1 2 * sij G 1 2
    + sij G 2 0 * sij G 2 0 + sij G 2 1 * sij G 2 1 + sij G 2 2 * sij G 2 2)

/-- One SST cell: `sst_cell` (μ_t, F1, σ_k, σ_ω, aux) and `sst_source` (k and ω sources). `wfl` is the ω
floor `w_floor_rel · ω∞`; `lam > 0` switches μ_t off (laminar). -/
def sstCell (c : SSTc α) (smooth kfloor wfl lam : α) (r k w d mu : α) (G : Fin 3 → Fin 3 → α)
    (Gk Gw : V3 α) : SSTout α :=
  let kp := spos k kfloor
  let wp := spos (w - wfl) wfl + wfl
  let S2 := strain2 G
  let Smag := Transc.sqrt (S2 + 1e-30)
  let nu := mu / r
  let gkw := dot Gk Gw
  let cd := smaxE smooth (2 * r * c.sw2 / wp * gkw) c.cdmin
  let t1 := Transc.sqrt kp / (c.bs * wp * d)
  let t2 := 500 * nu / (d * d * wp)
  let t3 := 4 * r * c.sw2 * kp / (cd * d * d)
  let F1 := Ext.tanh (npow (sminE smooth (smaxE smooth t1 t2) t3) 4)
  let a2 := smaxE smooth (2 * t1) t2
  let F2 := Ext.tanh (a2 * a2)
  let mt := if 0 < lam then 0 else r * c.a1 * kp / smaxE smooth (c.a1 * wp) (Smag * F2)
  let Pk := sminE smooth (mt * S2) (c.plim * c.bs * r * kp * wp)
  ⟨mt, F1, F1 * c.sk1 + (1 - F1) * c.sk2, F1 * c.sw1 + (1 - F1) * c.sw2, S2, kp, wp, gkw, Smag * F2,
   Pk - c.bs * r * wp * kp,
   (F1 * c.g1 + (1 - F1) * c.g2) * r * S2 - (F1 * c.b1 + (1 - F1) * c.b2) * r * wp * wp
     + 2 * (1 - F1) * r * c.sw2 * gkw / wp, Pk⟩

/-! ### Force integration (`WingSim.outputs`) -/

/-- Wall faces `f < n`: wall mask `wm`, momentum flux `Fm` (into the fluid), area vector `S`, wall
pressure `pw`, face centre `xf`. -/
structure Wall (α : Type) where
  n : ℕ
  wm : ℕ → α
  Fm : ℕ → V3 α
  S : ℕ → V3 α
  pw : ℕ → α
  xf : ℕ → V3 α

def dF (B : Wall α) (f : ℕ) : V3 α := -(sm (B.wm f) (B.Fm f))
def dFp (B : Wall α) (f : ℕ) : V3 α := sm (B.wm f) (-(sm (B.pw f) (B.S f)))
def vsum (B : Wall α) (v : ℕ → V3 α) : V3 α :=
  (sumN (fun f => (v f).1) B.n, sumN (fun f => (v f).2.1) B.n, sumN (fun f => (v f).2.2) B.n)

def eD (αdeg : α) : V3 α :=
  (Transc.cos (αdeg * (Transc.pi / 180)), 0, Transc.sin (αdeg * (Transc.pi / 180)))
def eL (αdeg : α) : V3 α :=
  (-Transc.sin (αdeg * (Transc.pi / 180)), 0, Transc.cos (αdeg * (Transc.pi / 180)))

def momentY (B : Wall α) (xref : α) : α :=
  sumN (fun f => (B.xf f).2.2 * (dF B f).1 - ((B.xf f).1 - xref) * (dF B f).2.2) B.n

/-- `(CL, CD, CM, CD_p, CL_p, CD_f)`, q∞ = ½, moment about `(xref, 0, 0)` around +y. -/
def coeffs (B : Wall α) (αdeg Sref mac xref : α) : α × α × α × α × α × α :=
  (dot (vsum B (dF B)) (eL αdeg) / ((1 / 2) * Sref), dot (vsum B (dF B)) (eD αdeg) / ((1 / 2) * Sref),
   momentY B xref / ((1 / 2) * Sref * mac), dot (vsum B (dFp B)) (eD αdeg) / ((1 / 2) * Sref),
   dot (vsum B (dFp B)) (eL αdeg) / ((1 / 2) * Sref),
   dot (vsum B (dF B)) (eD αdeg) / ((1 / 2) * Sref) - dot (vsum B (dFp B)) (eD αdeg) / ((1 / 2) * Sref))

end Generic

@[simp] lemma sm_real (c : ℝ) (v : V3 ℝ) : sm c v = c • v := rfl

/-! ## 1. NURBS -/

section NURBS

variable {ι : Type*} [Fintype ι]

/-- Rational basis `R_i = w_i N_i / Σ_j w_j N_j`. -/
def ratBasis (w N : ι → ℝ) (i : ι) : ℝ := w i * N i / ∑ j, w j * N j

theorem ratBasis_sum (w N : ι → ℝ) (h : ∑ j, w j * N j ≠ 0) : ∑ i, ratBasis w N i = 1 := by
  unfold ratBasis
  rw [← Finset.sum_div]
  exact div_self h

theorem ratBasis_nonneg (w N : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hN : ∀ i, 0 ≤ N i) (i : ι) :
    0 ≤ ratBasis w N i :=
  div_nonneg (mul_nonneg (hw i) (hN i)) (Finset.sum_nonneg fun j _ => mul_nonneg (hw j) (hN j))

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- NURBS point `Σ R_i • P_i`. -/
def nurbsPt (w N : ι → ℝ) (P : ι → E) : E := ∑ i, ratBasis w N i • P i

theorem nurbs_eq_quotient (w N : ι → ℝ) (P : ι → E) :
    nurbsPt w N P = (∑ j, w j * N j)⁻¹ • ∑ i, (w i * N i) • P i := by
  unfold nurbsPt ratBasis
  rw [Finset.smul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [smul_smul, div_eq_inv_mul]

theorem nurbs_affine (w N : ι → ℝ) (h : ∑ j, w j * N j ≠ 0) (L : E →ₗ[ℝ] E) (c : E) (P : ι → E) :
    nurbsPt w N (fun i => L (P i) + c) = L (nurbsPt w N P) + c := by
  unfold nurbsPt
  simp only [smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, ratBasis_sum w N h, one_smul,
    map_sum, map_smul]

theorem nurbs_mem_convexHull (w N : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (hN : ∀ i, 0 ≤ N i)
    (h : ∑ j, w j * N j ≠ 0) (P : ι → E) :
    nurbsPt w N P ∈ convexHull ℝ (Set.range P) :=
  (convex_convexHull ℝ _).sum_mem (fun i _ => ratBasis_nonneg w N hw hN i) (ratBasis_sum w N h)
    (fun i _ => subset_convexHull ℝ _ (Set.mem_range_self i))

variable [DecidableEq ι]

/-- Moving control point `j` to `Q` moves the surface by `R_j • (Q - P_j)` (exact affinity). -/
theorem nurbs_ctrl_update (w N : ι → ℝ) (P : ι → E) (j : ι) (Q : E) :
    nurbsPt w N (Function.update P j Q) = nurbsPt w N P + ratBasis w N j • (Q - P j) := by
  unfold nurbsPt
  have h1 : ∀ i, ratBasis w N i • Function.update P j Q i
      = ratBasis w N i • P i + (if i = j then ratBasis w N j • (Q - P j) else 0) := by
    intro i
    by_cases hij : i = j
    · subst hij; simp [smul_sub]
    · simp [hij]
  simp only [h1, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

theorem nurbs_ctrl_hasFDerivAt {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (w N : ι → ℝ) (P : ι → F) (j : ι) (Q : F) :
    HasFDerivAt (fun X : F => nurbsPt w N (Function.update P j X))
      ((ratBasis w N j) • (ContinuousLinearMap.id ℝ F : F →L[ℝ] F)) Q := by
  have h : (fun X : F => nurbsPt w N (Function.update P j X))
      = fun X => nurbsPt w N P + ratBasis w N j • (X - P j) := by
    funext X; exact nurbs_ctrl_update w N P j X
  rw [h]
  have := ((hasFDerivAt_id (𝕜 := ℝ) Q).sub_const (P j)).const_smul (ratBasis w N j)
  simpa using this.const_add (nurbsPt w N P)

/-- Weight derivative of one NURBS coordinate: `∂S/∂w_j = N_j (P_j − S)/W`. -/
theorem nurbs_weight_hasDerivAt (w N P : ι → ℝ) (j : ι) (hW : ∑ i, w i * N i ≠ 0) :
    HasDerivAt (fun t => (∑ i, Function.update w j t i * N i * P i) / ∑ i, Function.update w j t i * N i)
      (N j * (P j - (∑ i, w i * N i * P i) / ∑ i, w i * N i) / ∑ i, w i * N i) (w j) := by
  have hnum : ∀ t, ∑ i, Function.update w j t i * N i * P i
      = ∑ i, w i * N i * P i + (t - w j) * (N j * P j) := by
    intro t
    have : ∀ i, Function.update w j t i * N i * P i
        = w i * N i * P i + (if i = j then (t - w j) * (N j * P j) else 0) := by
      intro i; by_cases hij : i = j
      · subst hij; simp; ring
      · simp [hij]
    simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have hden : ∀ t, ∑ i, Function.update w j t i * N i = ∑ i, w i * N i + (t - w j) * N j := by
    intro t
    have : ∀ i, Function.update w j t i * N i = w i * N i + (if i = j then (t - w j) * N j else 0) := by
      intro i; by_cases hij : i = j
      · subst hij; simp; ring
      · simp [hij]
    simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  simp only [hnum, hden]
  set A := ∑ i, w i * N i * P i
  set W := ∑ i, w i * N i
  have hn : HasDerivAt (fun t => A + (t - w j) * (N j * P j)) (N j * P j) (w j) := by
    simpa using (((hasDerivAt_id (w j)).sub_const (w j)).mul_const (N j * P j)).const_add A
  have hd : HasDerivAt (fun t => W + (t - w j) * N j) (N j) (w j) := by
    simpa using (((hasDerivAt_id (w j)).sub_const (w j)).mul_const (N j)).const_add W
  have hW' : W + (w j - w j) * N j ≠ 0 := by simpa using hW
  convert hn.div hd hW' using 1
  simp only [sub_self, zero_mul, add_zero]
  field_simp

end NURBS

lemma sumN_range2 (f : ℕ → ℕ → ℝ) (nu nv : ℕ) :
    sumN (fun i => sumN (fun j => f i j) nv) nu = ∑ ij : Fin nu × Fin nv, f ij.1 ij.2 := by
  rw [Fintype.sum_prod_type, sumN_eq_sum, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sumN_eq_sum, ← Fin.sum_univ_eq_sum_range (fun j => f i j)]

/-- **The executed surface formula is the rational NURBS point**: one coordinate of `nurbs_surface`
(tensor-product numerator over denominator) equals `Σ R_ij P_ij` with `R_ij = w_ij N_i M_j / Σ w N M`. So
partition of unity, the convex-hull property and the shape derivatives above hold for what the code computes. -/
theorem surfCoord_eq_nurbsPt (nu nv : ℕ) (Nu Mv : ℕ → ℝ) (P w : ℕ → ℕ → ℝ) :
    surfCoord nu nv Nu Mv P w
      = nurbsPt (fun ij : Fin nu × Fin nv => w ij.1 ij.2) (fun ij => Nu ij.1 * Mv ij.2)
          (fun ij => P ij.1 ij.2) := by
  rw [nurbs_eq_quotient, surfCoord, sumN_range2, sumN_range2, div_eq_inv_mul, smul_eq_mul]
  congr 1
  · congr 1
    exact Finset.sum_congr rfl fun ij _ => by ring
  · exact Finset.sum_congr rfl fun ij _ => by rw [smul_eq_mul]; ring

/-- **The wing root lies on the symmetry plane**: where only the root row of the spanwise basis is active
(`M_j = 0` for `j ≥ 1`, i.e. at `v = 0` for clamped knots), the `y` coordinate of the executed wing surface is
exactly 0, for every design (`control_net` zeroes the root-row `y`). -/
theorem wing_root_on_symmetry_plane (nv : ℕ) (Nfull Mv : ℕ → ℝ) (P : ℕ → ℕ → V3 ℝ) (w : ℕ → ℕ → ℝ)
    (hM : ∀ j, 1 ≤ j → Mv j = 0) : (wingPt nv Nfull Mv P w).2.1 = 0 := by
  simp only [wingPt, surfPt, surfCoord]
  have : sumN (fun i => sumN (fun j => closeTE Nfull i * Mv j * (w i j * (maskRoot P i j).2.1)) nv) 24 = 0 := by
    rw [sumN_eq_sum]
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [sumN_eq_sum]
    refine Finset.sum_eq_zero fun j _ => ?_
    rcases Nat.eq_zero_or_pos j with h | h
    · subst h; simp [maskRoot]
    · rw [hM j h]; ring
  rw [this, zero_div]

/-- Tensor-product basis: if `Σ Nᵢ = 1` and `Σ Mⱼ = 1` then `Σᵢⱼ Nᵢ Mⱼ = 1`. -/
theorem tensor_partition {ι κ : Type*} [Fintype ι] [Fintype κ] (N : ι → ℝ) (M : κ → ℝ)
    (hN : ∑ i, N i = 1) (hM : ∑ j, M j = 1) : ∑ i, ∑ j, N i * M j = 1 := by
  simp only [← Finset.mul_sum, hM, mul_one, hN]

/-! ### Cox–de Boor B-spline basis (textbook form, convention `x / 0 = 0`) -/

/-- `bsp t p i u = N_{i,p}(u)` for the knot sequence `t`. -/
def bsp (t : ℕ → ℝ) : ℕ → ℕ → ℝ → ℝ
  | 0, i, u => if t i ≤ u ∧ u < t (i + 1) then 1 else 0
  | p + 1, i, u => (u - t i) / (t (i + p + 1) - t i) * bsp t p i u
      + (t (i + p + 2) - u) / (t (i + p + 2) - t (i + 1)) * bsp t p (i + 1) u

/-- Support: `N_{i,p}(u) ≠ 0 ⇒ t_i ≤ u < t_{i+p+1}` (monotone knots). -/
theorem bsp_support (t : ℕ → ℝ) (ht : Monotone t) :
    ∀ p i u, bsp t p i u ≠ 0 → t i ≤ u ∧ u < t (i + p + 1) := by
  intro p
  induction p with
  | zero =>
    intro i u h
    simp only [bsp] at h
    split_ifs at h with hc
    · exact hc
    · exact absurd rfl h
  | succ p ih =>
    intro i u h
    simp only [bsp] at h
    by_cases h1 : bsp t p i u = 0
    · rw [h1, mul_zero, zero_add] at h
      have h2 : bsp t p (i + 1) u ≠ 0 := fun h0 => h (by rw [h0, mul_zero])
      obtain ⟨a, b⟩ := ih (i + 1) u h2
      exact ⟨le_trans (ht (Nat.le_succ i)) a, by
        have : i + 1 + p + 1 = i + (p + 1) + 1 := by ring
        rw [this] at b; exact b⟩
    · obtain ⟨a, b⟩ := ih i u h1
      exact ⟨a, lt_of_lt_of_le b (ht (by omega))⟩

theorem coxDeBoor_coeff (t : ℕ → ℝ) (ht : Monotone t) (p i : ℕ) (u : ℝ) :
    ((u - t i) / (t (i + p + 1) - t i) + (t (i + p + 1) - u) / (t (i + p + 1) - t i)) * bsp t p i u
      = bsp t p i u := by
  by_cases h : bsp t p i u = 0
  · rw [h, mul_zero]
  · obtain ⟨a, b⟩ := bsp_support t ht p i u h
    have hne : t (i + p + 1) - t i ≠ 0 := by linarith
    rw [← add_div, show u - t i + (t (i + p + 1) - u) = t (i + p + 1) - t i by ring, div_self hne, one_mul]

theorem coxDeBoor_sum_step (t : ℕ → ℝ) (ht : Monotone t) (p n : ℕ) (u : ℝ) :
    ∑ i ∈ range n, bsp t (p + 1) i u
      = ∑ i ∈ range (n + 1), bsp t p i u
        - (t (0 + p + 1) - u) / (t (0 + p + 1) - t 0) * bsp t p 0 u
        - (u - t n) / (t (n + p + 1) - t n) * bsp t p n u := by
  induction n with
  | zero =>
    simp only [range_zero, sum_empty, zero_add, range_one, sum_singleton]
    have := coxDeBoor_coeff t ht p 0 u
    simp only [zero_add] at this
    linarith [this]
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, Finset.sum_range_succ (fun i => bsp t p i u) (n + 1)]
    simp only [bsp]
    have hc := coxDeBoor_coeff t ht p (n + 1) u
    have e1 : n + p + 2 = n + 1 + p + 1 := by ring
    rw [e1]
    linarith [hc]

theorem coxDeBoor_partition (t : ℕ → ℝ) (ht : Monotone t) (p n : ℕ) (u : ℝ)
    (h0 : bsp t p 0 u = 0) (hn : bsp t p n u = 0) :
    ∑ i ∈ range n, bsp t (p + 1) i u = ∑ i ∈ range (n + 1), bsp t p i u := by
  rw [coxDeBoor_sum_step t ht p n u, h0, hn]
  ring

theorem bsp_zero_partition (t : ℕ → ℝ) (ht : Monotone t) (n : ℕ) (u : ℝ) (h0 : t 0 ≤ u) (hn : u < t n) :
    ∑ i ∈ range n, bsp t 0 i u = 1 := by
  induction n with
  | zero => exact absurd (lt_of_le_of_lt h0 hn) (lt_irrefl _)
  | succ n ih =>
    rw [Finset.sum_range_succ]
    by_cases hu : u < t n
    · rw [ih hu]
      have : ¬ (t n ≤ u ∧ u < t (n + 1)) := fun h => absurd h.1 (not_le.mpr hu)
      simp [bsp, this]
    · have hz : ∀ i ∈ range n, bsp t 0 i u = 0 := by
        intro i hi
        have hi' := Finset.mem_range.mp hi
        have : ¬ (t i ≤ u ∧ u < t (i + 1)) := fun h =>
          hu (lt_of_lt_of_le h.2 (ht (by omega)))
        simp [bsp, this]
      rw [Finset.sum_eq_zero hz, zero_add]
      have : t n ≤ u ∧ u < t (n + 1) := ⟨not_lt.mp hu, hn⟩
      simp [bsp, this]

/-- **The executed recursion is Cox–de Boor.** With monotone knots, the guarded recursion of
`bspline_basis` (a term is added only if its knot difference is positive) started from the span
indicators equals the textbook `N_{i,p}` (where `x/0 = 0` makes the skipped terms vanish). -/
theorem bspG_eq_bsp (t : ℕ → ℝ) (ht : Monotone t) (u : ℝ) :
    ∀ p i, bspG t u (fun i => if t i ≤ u ∧ u < t (i + 1) then 1 else 0) p i = bsp t p i u := by
  intro p
  induction p with
  | zero => intro i; rfl
  | succ p ih =>
    intro i
    simp only [bspG, bsp, ih]
    have ha : 0 ≤ t (i + p + 1) - t i := sub_nonneg.mpr (ht (by omega))
    have hb : 0 ≤ t (i + p + 2) - t (i + 1) := sub_nonneg.mpr (ht (by omega))
    congr 1
    · split_ifs with h
      · rfl
      · rw [show t (i + p + 1) - t i = 0 by linarith [not_lt.mp h], div_zero, zero_mul]
    · split_ifs with h
      · rfl
      · rw [show t (i + p + 2) - t (i + 1) = 0 by linarith [not_lt.mp h], div_zero, zero_mul]

/-- Below the last knot the executed degree-0 basis is the span indicator (so `bspG_eq_bsp` applies). -/
theorem bsp0_interior (t : ℕ → ℝ) (n : ℕ) (u : ℝ) (hu : u < t n) (i : ℕ) :
    bsp0 t n u i = if t i ≤ u ∧ u < t (i + 1) then 1 else 0 := by
  simp [bsp0, not_le.mpr hu]

/-! ## 2. Hexahedral cell geometry -/

theorem quad_vector_loop (a b c d : V3 ℝ) :
    quadVec a b c d = (1 / 2 : ℝ) • (cross a b + cross b c + cross c d + cross d a) := by
  unfold quadVec cross
  ext <;> simp <;> ring

/-- Discrete geometric conservation law for any 8 nodes `X i j k` (`i j k ∈ {0,1}`). -/
theorem hex_gcl (X : Fin 2 → Fin 2 → Fin 2 → V3 ℝ) :
    (quadVec (X 1 0 0) (X 1 1 0) (X 1 1 1) (X 1 0 1) - quadVec (X 0 0 0) (X 0 1 0) (X 0 1 1) (X 0 0 1))
  + (quadVec (X 0 1 0) (X 0 1 1) (X 1 1 1) (X 1 1 0) - quadVec (X 0 0 0) (X 0 0 1) (X 1 0 1) (X 1 0 0))
  + (quadVec (X 0 0 1) (X 1 0 1) (X 1 1 1) (X 0 1 1) - quadVec (X 0 0 0) (X 1 0 0) (X 1 1 0) (X 0 1 0)) = 0 := by
  unfold quadVec cross
  ext <;> simp <;> ring

/-- **GCL for the executed metrics**: in every cell of every block the six face vectors produced by
`metrics` (taken along +i, +j, +k) close. -/
theorem metrics_gcl (X : ℕ → ℕ → ℕ → V3 ℝ) (i j k : ℕ) :
    (Si X (i + 1) j k - Si X i j k) + (Sj X i (j + 1) k - Sj X i j k) + (Sk X i j (k + 1) - Sk X i j k) = 0 := by
  simp only [Si, Sj, Sk, quadVec, cross, sm_real]
  ext <;> simp <;> ring

lemma quadVec_translate (a b c d e : V3 ℝ) : quadVec (a + e) (b + e) (c + e) (d + e) = quadVec a b c d := by
  simp only [quadVec, add_sub_add_right_eq_sub]

/-- **The executed cell volume is translation invariant** (a consequence of the GCL: the extra
`⅓ Σ S·c` vanishes). -/
theorem cellVol_translate (X : ℕ → ℕ → ℕ → V3 ℝ) (c : V3 ℝ) (i j k : ℕ) :
    cellVol (fun i j k => X i j k + c) i j k = cellVol X i j k := by
  have g := metrics_gcl X i j k
  have g1 := congrArg Prod.fst g
  have g2 := congrArg (fun v : V3 ℝ => v.2.1) g
  have g3 := congrArg (fun v : V3 ℝ => v.2.2) g
  simp only [cellVol, Si, Sj, Sk, xfi, xfj, xfk, quadVec_translate] at *
  simp only [fctr, dot, sm_real] at *
  simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul, Prod.fst_sub,
    Prod.snd_sub, Prod.fst_zero, Prod.snd_zero] at *
  linear_combination (1 / 3 : ℝ) * (c.1 * g1 + c.2.1 * g2 + c.2.2 * g3)

/-! ## 3. State conversion and viscosity -/

/-- `prim ∘ cons = id` (for `ρ ≠ 0`, `γ ≠ 1`): the two conversions of the code are inverse. -/
theorem prim_cons (g : ℝ) (W : Prim ℝ) (hr : W.r ≠ 0) (hg : g - 1 ≠ 0) : prim g (cons g W) = W := by
  obtain ⟨r, ⟨u1, u2, u3⟩, p, k, w⟩ := W
  simp only at hr
  simp only [prim, cons, sm, sdiv, dot, Prim.mk.injEq, Prod.mk.injEq]
  refine ⟨?_, ⟨?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  all_goals first | trivial | (field_simp; ring) | field_simp

/-- Sutherland's viscosity is positive for positive temperature, Mach, `T∞` and Reynolds number. -/
theorem sutherland_pos (θ g mach Tinf re : ℝ) (hθ : 0 < θ) (hg : 0 < g) (hm : 0 < mach) (hT : 0 < Tinf)
    (hre : 0 < re) : 0 < sutherland θ g mach Tinf re := by
  have ht : 0 < θ * (g * (mach * mach)) := by positivity
  have hs : (0 : ℝ) < 110.4 / Tinf := by positivity
  simp only [sutherland, Ext.rpow_real]
  have := Real.rpow_pos_of_pos ht 1.5
  positivity

/-! ## 4. Convective fluxes -/

theorem euler_flux_linear (g : ℝ) (W : Prim ℝ) (S T : V3 ℝ) (a b : ℝ) :
    eulerFlux g W (a • S + b • T) = a • eulerFlux g W S + b • eulerFlux g W T := by
  unfold eulerFlux dot
  ext <;> simp <;> ring

theorem euler_flux_sub (g : ℝ) (W : Prim ℝ) (S T : V3 ℝ) :
    eulerFlux g W S - eulerFlux g W T = eulerFlux g W (S - T) := by
  unfold eulerFlux dot
  ext <;> simp <;> ring

theorem euler_flux_zero (g : ℝ) (W : Prim ℝ) : eulerFlux g W 0 = 0 := by
  unfold eulerFlux dot
  ext <;> simp

/-- **Free-stream preservation** in any hexahedral cell. -/
theorem freestream_cell (g : ℝ) (W : Prim ℝ) (X : Fin 2 → Fin 2 → Fin 2 → V3 ℝ) :
    (eulerFlux g W (quadVec (X 1 0 0) (X 1 1 0) (X 1 1 1) (X 1 0 1))
      - eulerFlux g W (quadVec (X 0 0 0) (X 0 1 0) (X 0 1 1) (X 0 0 1)))
  + (eulerFlux g W (quadVec (X 0 1 0) (X 0 1 1) (X 1 1 1) (X 1 1 0))
      - eulerFlux g W (quadVec (X 0 0 0) (X 0 0 1) (X 1 0 1) (X 1 0 0)))
  + (eulerFlux g W (quadVec (X 0 0 1) (X 1 0 1) (X 1 1 1) (X 0 1 1))
      - eulerFlux g W (quadVec (X 0 0 0) (X 1 0 0) (X 1 1 0) (X 0 1 0))) = 0 := by
  have lin : ∀ A B C : V3 ℝ, eulerFlux g W A + eulerFlux g W B + eulerFlux g W C = eulerFlux g W (A + B + C) := by
    intro A B C
    have h1 := euler_flux_linear g W A B 1 1
    have h2 := euler_flux_linear g W (A + B) C 1 1
    simp only [one_smul] at h1 h2
    rw [h2, h1]
  rw [euler_flux_sub, euler_flux_sub, euler_flux_sub, lin, hex_gcl X, euler_flux_zero]

theorem sabs_neg (x e : ℝ) : sabs (-x) e = sabs x e := by simp [sabs]

theorem sabs_ge_abs (x e : ℝ) : |x| ≤ sabs x e := by
  unfold sabs
  rw [Transc.sqrt_real, ← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (by nlinarith [mul_self_nonneg e])

theorem sabs_pos (x e : ℝ) (he : e ≠ 0) : 0 < sabs x e := by
  unfold sabs
  simp only [Transc.sqrt_real, ← sq]
  exact Real.sqrt_pos.mpr (by positivity)

theorem sabs_hasDerivAt (x e : ℝ) (he : e ≠ 0) :
    HasDerivAt (fun y => sabs y e) (x / sabs x e) x := by
  unfold sabs
  simp only [Transc.sqrt_real, ← sq]
  have hpos : x ^ 2 + e ^ 2 ≠ 0 := by positivity
  have h := ((hasDerivAt_pow 2 x).add_const (e ^ 2)).sqrt hpos
  convert h using 1
  field_simp
  ring

/-- The dissipation flips sign when the normal and all jumps are reversed (the acoustic waves swap). -/
theorem roeDn_odd (A : Avg ℝ) (ea ec : ℝ) (n : V3 ℝ) (dr dp : ℝ) (du : V3 ℝ) :
    roeDn A ea ec (-n) (-dr) (-dp) (-du) = - roeDn A ea ec n dr dp du := by
  have e1 : dot A.ut (-n) = - dot A.ut n := by simp only [dot, Prod.fst_neg, Prod.snd_neg]; ring
  have e2 : dot (-du) (-n) = dot du n := by simp only [dot, Prod.fst_neg, Prod.snd_neg]; ring
  have e3 : dot A.ut (-du) = - dot A.ut du := by simp only [dot, Prod.fst_neg, Prod.snd_neg]; ring
  have s1 : sabs (-dot A.ut n - A.c) (ea * A.c) = sabs (dot A.ut n + A.c) (ea * A.c) := by
    rw [← sabs_neg]; ring_nf
  have s3 : sabs (-dot A.ut n + A.c) (ea * A.c) = sabs (dot A.ut n - A.c) (ea * A.c) := by
    rw [← sabs_neg]; ring_nf
  have s2 : sabs (-dot A.ut n) (ec * A.c) = sabs (dot A.ut n) (ec * A.c) := sabs_neg _ _
  simp only [roeDn, e1, e2, e3, s1, s2, s3, sm_real]
  ext <;> simp <;> ring

theorem roeAvg_symm (g : ℝ) (L R : Prim ℝ) : roeAvg g R L = roeAvg g L R := by
  have h1 : wL R L = wR L R := by simp only [wL, wR, add_comm]
  have h2 : wR R L = wL L R := by simp only [wL, wR, add_comm]
  have hu : utOf R L = utOf L R := by simp only [utOf, h1, h2, add_comm]
  have hH : HtOf g R L = HtOf g L R := by simp only [HtOf, h1, h2, add_comm]
  have hc : c2Of g R L = c2Of g L R := by simp only [c2Of, hu, hH]
  simp only [roeAvg, hu, hH, hc, mul_comm (Transc.sqrt R.r) (Transc.sqrt L.r)]

theorem area_neg (S : V3 ℝ) : area (-S) = area S := by
  unfold area dot; congr 1; simp only [Prod.fst_neg, Prod.snd_neg]; ring

/-- **Consistency**: the executed Roe flux of two equal states is the physical flux. -/
theorem roe_consistent (g ea ec : ℝ) (W : Prim ℝ) (S : V3 ℝ) : roeFlux g ea ec W W S = eulerFlux g W S := by
  simp only [roeFlux, roeDn, roeCentral, eulerFlux, mfSub, sub_self, dot, sm_real]
  ext <;> simp <;> ring

lemma roeCentral_odd (g : ℝ) (L R : Prim ℝ) (S : V3 ℝ) : roeCentral g R L (-S) = -roeCentral g L R S := by
  simp only [roeCentral, dot, sm_real]
  ext <;> simp <;> ring

/-- **Conservation of the executed Roe flux**: the flux computed from cell R's side (states swapped,
normal reversed) is exactly minus the flux from cell L's side. -/
theorem roe_conservative (g ea ec : ℝ) (L R : Prim ℝ) (S : V3 ℝ) :
    roeFlux g ea ec R L (-S) = - roeFlux g ea ec L R S := by
  have hn : sdiv (-S) (area S) = -sdiv S (area S) := by
    simp only [sdiv, Prod.neg_mk, Prod.fst_neg, Prod.snd_neg, neg_div]
  have hj : roeDn (roeAvg g L R) ea ec (-sdiv S (area S)) (L.r - R.r) (L.p - R.p) (L.u - R.u)
      = - roeDn (roeAvg g L R) ea ec (sdiv S (area S)) (R.r - L.r) (R.p - L.p) (R.u - L.u) := by
    rw [← roeDn_odd]; congr 1 <;> simp
  simp only [roeFlux, area_neg, roeAvg_symm g L R, hn, hj, roeCentral_odd]
  simp only [mfSub, sm_real]
  ext <;> simp <;> ring

/-- k-ω convection with the Roe mass flux: antisymmetric and consistent. -/
theorem turb_flux_conservative (m em kL kR : ℝ) : turbFlux (-m) em kR kL = - turbFlux m em kL kR := by
  unfold turbFlux; rw [sabs_neg]; ring

theorem turb_flux_consistent (m em k : ℝ) : turbFlux m em k k = m * k := by unfold turbFlux; ring

/-- …and so the k, ω fluxes of the executed `roe_flux` are conservative as well. -/
theorem roe_turb_conservative (g ea ec : ℝ) (L R : Prim ℝ) (S : V3 ℝ) :
    roeTurb g ea ec R L (-S) = - roeTurb g ea ec L R S := by
  simp only [roeTurb, roe_conservative, area_neg, Prod.fst_neg, turb_flux_conservative, Prod.neg_mk]

/-! ### No-slip adiabatic wall -/

theorem wall_flux_no_mass (pw : ℝ) (S : V3 ℝ) : (wallFlux pw S).1 = 0 := rfl
theorem wall_flux_no_energy (pw : ℝ) (S : V3 ℝ) : (wallFlux pw S).2.2 = 0 := rfl
theorem wall_flux_no_turb (em k : ℝ) : turbFlux 0 em k k = 0 := by unfold turbFlux; ring

def bodyForce {ι : Type*} [Fintype ι] (mom : ι → V3 ℝ) : V3 ℝ := - ∑ f, mom f

theorem force_eq_wall_flux {ι : Type*} [Fintype ι] (pw : ι → ℝ) (S : ι → V3 ℝ) (tauS : ι → V3 ℝ) :
    bodyForce (fun f => (wallFlux (pw f) (S f)).2.1 - tauS f) = ∑ f, (-(pw f) • S f + tauS f) := by
  unfold bodyForce wallFlux
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun f _ => ?_
  simp [neg_smul]; abel

/-! ## 5. Discrete conservation -/

theorem structured_conservation3 {M : Type*} [AddCommGroup M] [Module ℝ M] (n : ℕ) [NeZero n] (m l : ℕ)
    (Fi : ZMod n → ℕ → ℕ → M) (Fj : ZMod n → ℕ → ℕ → M) (Fk : ZMod n → ℕ → ℕ → M) :
    ∑ i : ZMod n, ∑ j ∈ range m, ∑ k ∈ range l,
      ((Fi (i + 1) j k - Fi i j k) + (Fj i (j + 1) k - Fj i j k) + (Fk i j (k + 1) - Fk i j k))
    = ∑ i : ZMod n, ∑ k ∈ range l, (Fj i m k - Fj i 0 k) + ∑ i : ZMod n, ∑ j ∈ range m, (Fk i j l - Fk i j 0) := by
  simp only [Finset.sum_add_distrib]
  have hi : ∑ i : ZMod n, ∑ j ∈ range m, ∑ k ∈ range l, (Fi (i + 1) j k - Fi i j k) = 0 := by
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun k _ => periodic_telescope n (fun i => Fi i j k)
  have hj : ∀ i, ∑ j ∈ range m, ∑ k ∈ range l, (Fj i (j + 1) k - Fj i j k)
      = ∑ k ∈ range l, (Fj i m k - Fj i 0 k) := by
    intro i; rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_range_sub (fun j => Fj i j k) m
  have hk : ∀ i j, ∑ k ∈ range l, (Fk i j (k + 1) - Fk i j k) = Fk i j l - Fk i j 0 :=
    fun i j => Finset.sum_range_sub (fun k => Fk i j k) l
  rw [hi, zero_add]
  simp only [hj, hk]

theorem slit_cancels {ι M : Type*} [Fintype ι] [AddCommGroup M] [Module ℝ M] (σ : ι → ι)
    (hσ : Function.Involutive σ) (F : ι → M) (hF : ∀ i, F (σ i) = - F i) : ∑ i, F i = 0 := by
  have h : ∑ i, F i = ∑ i, F (σ i) := (Equiv.sum_comp (Function.Involutive.toPerm σ hσ) F).symm
  simp only [hF, Finset.sum_neg_distrib] at h
  have h2 : (2 : ℝ) • ∑ i, F i = 0 := by rw [two_smul]; nth_rewrite 1 [h]; simp
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-! ## 6. Viscous terms -/

theorem stress_symm (μ : ℝ) (G : Fin 3 → Fin 3 → ℝ) (a b : Fin 3) : stress μ G a b = stress μ G b a := by
  unfold stress; by_cases h : a = b
  · subst h; rfl
  · have h' : b ≠ a := Ne.symm h
    simp only [h, h', ite_false]; ring

/-- **Viscous dissipation is non-negative**: `τ : ∇u ≥ 0` for `μ ≥ 0`. -/
theorem viscous_dissipation_nonneg (μ : ℝ) (hμ : 0 ≤ μ) (G : Fin 3 → Fin 3 → ℝ) :
    0 ≤ ∑ a, ∑ b, stress μ G a b * G a b := by
  simp only [stress, Fin.sum_univ_three]
  simp
  have key : (G 0 0 + G 0 0 - 2 / 3 * (G 0 0 + G 1 1 + G 2 2)) * G 0 0 + (G 0 1 + G 1 0) * G 0 1
      + (G 0 2 + G 2 0) * G 0 2 + ((G 1 0 + G 0 1) * G 1 0 + (G 1 1 + G 1 1 - 2 / 3 * (G 0 0 + G 1 1 + G 2 2)) * G 1 1
      + (G 1 2 + G 2 1) * G 1 2) + ((G 2 0 + G 0 2) * G 2 0 + (G 2 1 + G 1 2) * G 2 1
      + (G 2 2 + G 2 2 - 2 / 3 * (G 0 0 + G 1 1 + G 2 2)) * G 2 2)
      = (G 0 1 + G 1 0) ^ 2 + (G 0 2 + G 2 0) ^ 2 + (G 1 2 + G 2 1) ^ 2
        + (2 / 3) * ((G 0 0 - G 1 1) ^ 2 + (G 1 1 - G 2 2) ^ 2 + (G 0 0 - G 2 2) ^ 2) := by ring
  nlinarith [mul_nonneg hμ (show (0:ℝ) ≤ (G 0 1 + G 1 0) ^ 2 + (G 0 2 + G 2 0) ^ 2 + (G 1 2 + G 2 1) ^ 2
        + (2 / 3) * ((G 0 0 - G 1 1) ^ 2 + (G 1 1 - G 2 2) ^ 2 + (G 0 0 - G 2 2) ^ 2) by positivity), key]

/-- **The executed viscous flux is conservative**: with the same face data, the flux through `−S` is minus
the flux through `S` (what leaves one cell enters its neighbour). -/
theorem viscous_flux_odd (uf : V3 ℝ) (G : Fin 3 → Fin 3 → ℝ) (Gt Gk Gw : V3 ℝ) (mu mt sigk sigw g pr prt : ℝ)
    (S : V3 ℝ) :
    viscousFlux uf G Gt Gk Gw mu mt sigk sigw g pr prt (-S)
      = - viscousFlux uf G Gt Gk Gw mu mt sigk sigw g pr prt S := by
  simp only [viscousFlux, tauS, dot]
  ext <;> simp <;> ring

/-- The viscous flux carries no mass. -/
theorem viscous_flux_no_mass (uf : V3 ℝ) (G : Fin 3 → Fin 3 → ℝ) (Gt Gk Gw : V3 ℝ)
    (mu mt sigk sigw g pr prt : ℝ) (S : V3 ℝ) :
    (viscousFlux uf G Gt Gk Gw mu mt sigk sigw g pr prt S).1.1 = 0 := rfl

/-- Face gradient `G_f = Ḡ + (j − Ḡ·t) t`: its derivative along `t` is the compact difference `j`. -/
theorem face_gradient_normal (Gbar t : V3 ℝ) (j : ℝ) (ht : dot t t = 1) :
    dot (Gbar + (j - dot Gbar t) • t) t = j := by
  have : dot (Gbar + (j - dot Gbar t) • t) t = dot Gbar t + (j - dot Gbar t) * dot t t := by
    unfold dot; simp; ring
  rw [this, ht]; ring

/-- Thin-layer wall shear does negative work on the near-wall flow: friction removes kinetic energy. -/
theorem wall_shear_dissipative (μ d : ℝ) (hμ : 0 ≤ μ) (hd : 0 < d) (u n : V3 ℝ) :
    0 ≤ dot ((μ / d) • (u + ((1 / 3 : ℝ) * dot n u) • n)) u := by
  have : dot ((μ / d) • (u + ((1 / 3 : ℝ) * dot n u) • n)) u = (μ / d) * (dot u u + (1 / 3) * dot n u ^ 2) := by
    unfold dot; simp; ring
  rw [this]
  apply mul_nonneg (div_nonneg hμ hd.le)
  unfold dot
  nlinarith [mul_self_nonneg u.1, mul_self_nonneg u.2.1, mul_self_nonneg u.2.2,
    sq_nonneg (n.1 * u.1 + n.2.1 * u.2.1 + n.2.2 * u.2.2)]

/-! ## 7. Smooth switches and the SST model -/

/-- Closed-form smooth max / min (the mathematical definitions). -/
def smax (a b e2 : ℝ) : ℝ := (a + b + Real.sqrt ((a - b) ^ 2 + e2)) / 2
def smin (a b e2 : ℝ) : ℝ := (a + b - Real.sqrt ((a - b) ^ 2 + e2)) / 2

theorem sqrt_ge_abs_sub (a b e2 : ℝ) (he : 0 ≤ e2) : |a - b| ≤ Real.sqrt ((a - b) ^ 2 + e2) := by
  rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt (by linarith)

theorem smax_ge_left (a b e2 : ℝ) (he : 0 ≤ e2) : a ≤ smax a b e2 := by
  unfold smax; have := sqrt_ge_abs_sub a b e2 he; have := le_abs_self (a - b); linarith
theorem smax_ge_right (a b e2 : ℝ) (he : 0 ≤ e2) : b ≤ smax a b e2 := by
  unfold smax; have := sqrt_ge_abs_sub a b e2 he; have := neg_abs_le (a - b); linarith
theorem smin_le_left (a b e2 : ℝ) (he : 0 ≤ e2) : smin a b e2 ≤ a := by
  unfold smin; have := sqrt_ge_abs_sub a b e2 he; have := neg_abs_le (a - b); linarith
theorem smin_le_right (a b e2 : ℝ) (he : 0 ≤ e2) : smin a b e2 ≤ b := by
  unfold smin; have := sqrt_ge_abs_sub a b e2 he; have := le_abs_self (a - b); linarith

/-- The smoothing error is at most `√e2 / 2`. -/
theorem smax_sub_max_le (a b e2 : ℝ) (he : 0 ≤ e2) : smax a b e2 - max a b ≤ Real.sqrt e2 / 2 := by
  unfold smax
  have h1 : Real.sqrt ((a - b) ^ 2 + e2) ≤ Real.sqrt ((a - b) ^ 2) + Real.sqrt e2 := by
    rw [Real.sqrt_le_left (by positivity)]
    have := Real.sqrt_nonneg e2
    nlinarith [Real.sq_sqrt (sq_nonneg (a - b)), Real.sq_sqrt he, Real.sqrt_nonneg ((a - b) ^ 2),
      mul_nonneg (Real.sqrt_nonneg ((a - b) ^ 2)) this]
  rw [Real.sqrt_sq_eq_abs] at h1
  rcases le_total a b with h | h
  · rw [max_eq_right h, abs_of_nonpos (by linarith)] at *; linarith
  · rw [max_eq_left h, abs_of_nonneg (by linarith)] at *; linarith

set_option exponentiation.threshold 300 in
lemma tiny_pos : (0 : ℝ) < 1e-280 := by rw [NNRatCast.ofScientific_eq_ite]; norm_num

/-- The executed smoothing width is strictly positive. -/
theorem e2w_pos (rel a b : ℝ) : 0 < e2w rel a b := by
  unfold e2w
  have h1 : (0 : ℝ) < 1e-280 := tiny_pos
  have h2 : 0 ≤ rel * rel * (a * a) * (b * b) / (a * a + b * b + 1e-280) := by
    apply div_nonneg
    · have := mul_self_nonneg rel; have := mul_self_nonneg a; have := mul_self_nonneg b; positivity
    · nlinarith [mul_self_nonneg a, mul_self_nonneg b]
  linarith

/-- **The cancellation-free evaluation is exact**: for `e2 > 0`, the executed `smax` (which switches to
`(ab − e²/4)/smin` when `a + b < 0`) equals the closed form `½(a + b + √((a−b)² + e²))`. -/
theorem smaxC_eq_smax (a b e2 : ℝ) (he : 0 < e2) : smaxC a b e2 = smax a b e2 := by
  have hs := Real.sq_sqrt (show 0 ≤ (a - b) * (a - b) + e2 by nlinarith [mul_self_nonneg (a - b)])
  have hsn := Real.sqrt_nonneg ((a - b) * (a - b) + e2)
  have hsq : (a - b) ^ 2 = (a - b) * (a - b) := sq (a - b)
  unfold smaxC smax
  simp only [Transc.sqrt_real, hsq]
  split_ifs with h
  · have hne : (1 / 2) * (a + b - Real.sqrt ((a - b) * (a - b) + e2)) ≠ 0 := by
      intro h0; nlinarith
    rw [div_eq_iff hne]
    linear_combination (1 / 4 : ℝ) * hs
  · ring

theorem sminC_eq_smin (a b e2 : ℝ) (he : 0 < e2) : sminC a b e2 = smin a b e2 := by
  have hs := Real.sq_sqrt (show 0 ≤ (a - b) * (a - b) + e2 by nlinarith [mul_self_nonneg (a - b)])
  have hsn := Real.sqrt_nonneg ((a - b) * (a - b) + e2)
  have hsq : (a - b) ^ 2 = (a - b) * (a - b) := sq (a - b)
  unfold sminC smin
  simp only [Transc.sqrt_real, hsq]
  split_ifs with h
  · have hne : (1 / 2) * (a + b + Real.sqrt ((a - b) * (a - b) + e2)) ≠ 0 := by
      intro h0; nlinarith
    rw [div_eq_iff hne]
    linear_combination (1 / 4 : ℝ) * hs
  · ring

lemma smaxE_eq (rel a b : ℝ) : smaxE rel a b = smax a b (e2w rel a b) := smaxC_eq_smax a b _ (e2w_pos rel a b)
lemma sminE_eq (rel a b : ℝ) : sminE rel a b = smin a b (e2w rel a b) := sminC_eq_smin a b _ (e2w_pos rel a b)

theorem spos_pos (x e : ℝ) (he : e ≠ 0) : 0 < spos x e := by
  unfold spos
  rw [Transc.sqrt_real]
  have h1 : |x| < Real.sqrt (x * x + e * e) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_lt_sqrt (sq_nonneg _) (by have := mul_self_pos.mpr he; nlinarith)
  have := neg_abs_le x; linarith

/-- SST eddy viscosity `μ_t = ρ a₁ k⁺ / smax(a₁ ω⁺, S F₂)` is non-negative (closed form). -/
theorem mut_nonneg (ρ a1 k e w SF2 e2 : ℝ) (hρ : 0 ≤ ρ) (ha : 0 < a1) (he : e ≠ 0) (hw : 0 < w) (h2 : 0 ≤ e2) :
    0 ≤ ρ * a1 * spos k e / smax (a1 * w) SF2 e2 := by
  have hk := spos_pos k e he
  have hd : 0 < smax (a1 * w) SF2 e2 := lt_of_lt_of_le (mul_pos ha hw) (smax_ge_left _ _ _ h2)
  positivity

/-- Blending functions `F = tanh(x)`, `x ≥ 0`, lie in `[0, 1)`. -/
theorem F_blend_bounds (x : ℝ) (hx : 0 ≤ x) : 0 ≤ Real.tanh x ∧ Real.tanh x < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh]
  have hc := Real.cosh_pos x
  refine ⟨div_nonneg (Real.sinh_nonneg_iff.mpr hx) hc.le, (div_lt_one hc).mpr (Real.sinh_lt_cosh x)⟩

theorem blend_between (F p1 p2 : ℝ) (h0 : 0 ≤ F) (h1 : F ≤ 1) :
    min p1 p2 ≤ F * p1 + (1 - F) * p2 ∧ F * p1 + (1 - F) * p2 ≤ max p1 p2 := by
  constructor
  · nlinarith [min_le_left p1 p2, min_le_right p1 p2]
  · nlinarith [le_max_left p1 p2, le_max_right p1 p2]

theorem destruction_nonpos (bs ρ w k : ℝ) (h1 : 0 ≤ bs) (h2 : 0 ≤ ρ) (h3 : 0 ≤ w) (h4 : 0 ≤ k) :
    -(bs * ρ * w * k) ≤ 0 := by
  have := mul_nonneg (mul_nonneg (mul_nonneg h1 h2) h3) h4; linarith

theorem Pk_le_limit (P lim e2 : ℝ) (he : 0 ≤ e2) : smin P lim e2 ≤ lim := smin_le_right P lim e2 he

/-! ### The executed SST cell function -/

section SSTexec
variable (c : SSTc ℝ) (smooth kfloor wfl lam r k w d mu : ℝ) (G : Fin 3 → Fin 3 → ℝ) (Gk Gw : V3 ℝ)

/-- `F₁ ∈ [0, 1)` for every input. -/
theorem sst_F1_bounds : 0 ≤ (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).F1
    ∧ (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).F1 < 1 := by
  simp only [sstCell, Ext.tanh_real, npow_real]
  exact F_blend_bounds _ (by positivity)

/-- `F₂ ∈ [0, 1)` for every input (it enters through `S F₂`). -/
theorem sst_F2_bounds (a : ℝ) : 0 ≤ Real.tanh (a * a) ∧ Real.tanh (a * a) < 1 :=
  F_blend_bounds _ (mul_self_nonneg a)

/-- The blended diffusion coefficient `σ_k` lies between `σ_k1` and `σ_k2`. -/
theorem sst_sigk_between :
    min c.sk1 c.sk2 ≤ (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).sigk
    ∧ (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).sigk ≤ max c.sk1 c.sk2 := by
  have hF := sst_F1_bounds c smooth kfloor wfl lam r k w d mu G Gk Gw
  simp only [sstCell] at hF ⊢
  exact blend_between _ _ _ hF.1 hF.2.le

/-- The floored specific dissipation `ω⁺` is positive (`wfl > 0`). -/
theorem sst_wp_pos (hw : 0 < wfl) : 0 < (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).wp := by
  simp only [sstCell]
  have := spos_pos (w - wfl) wfl hw.ne'
  linarith

/-- **The executed eddy viscosity is non-negative** (`ρ ≥ 0`, `a₁ > 0`, floors positive). -/
theorem sst_mut_nonneg (hr : 0 ≤ r) (ha : 0 < c.a1) (hk : kfloor ≠ 0) (hw : 0 < wfl) :
    0 ≤ (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).mt := by
  have hwp := sst_wp_pos c smooth kfloor wfl lam r k w d mu G Gk Gw hw
  simp only [sstCell] at hwp ⊢
  split_ifs
  · exact le_refl 0
  · rw [smaxE_eq]
    exact mut_nonneg r c.a1 k kfloor _ _ _ hr ha hk hwp (e2w_pos _ _ _).le

/-- **Production limiter** of the executed source: `P̃_k ≤ 10 β* ρ k⁺ ω⁺`. -/
theorem sst_Pk_le_limit :
    (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).Pk
      ≤ c.plim * c.bs * r * (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).kp
          * (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).wp := by
  simp only [sstCell, sminE_eq]
  exact Pk_le_limit _ _ _ (e2w_pos _ _ _).le

/-- The k source never exceeds the limited production (destruction `β* ρ ω⁺ k⁺ ≥ 0`). -/
theorem sst_k_source_le_production (hr : 0 ≤ r) (hb : 0 ≤ c.bs) (hk : kfloor ≠ 0) (hw : 0 < wfl) :
    (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).srck
      ≤ (sstCell c smooth kfloor wfl lam r k w d mu G Gk Gw).Pk := by
  have hwp := sst_wp_pos c smooth kfloor wfl lam r k w d mu G Gk Gw hw
  have hkp := spos_pos k kfloor hk
  simp only [sstCell] at hwp ⊢
  have := destruction_nonpos c.bs r _ _ hb hr hwp.le hkp.le
  linarith

end SSTexec

/-- Limited non-orthogonal correction for k, ω diffusion: `|c / √(1 + c²/a)| ≤ √a`. -/
theorem limited_correction_bound (c a : ℝ) (ha : 0 < a) :
    |c / Real.sqrt (1 + c ^ 2 / a)| ≤ Real.sqrt a := by
  have h1 : 0 < 1 + c ^ 2 / a := by positivity
  rw [abs_div, abs_of_pos (Real.sqrt_pos.mpr h1), div_le_iff₀ (Real.sqrt_pos.mpr h1), ← Real.sqrt_mul ha.le,
    ← Real.sqrt_sq_eq_abs]
  apply Real.sqrt_le_sqrt
  rw [mul_add, mul_one, mul_div_cancel₀ _ ha.ne']
  linarith [ha]

theorem split_source_k_hasDerivAt (bs ρ w P k : ℝ) :
    HasDerivAt (fun k => bs * ρ * w * k - P) (bs * ρ * w) k := by
  simpa using ((hasDerivAt_id k).const_mul (bs * ρ * w)).sub_const P

theorem split_source_w_hasDerivAt (b ρ Pw C w : ℝ) :
    HasDerivAt (fun w => b * ρ * w ^ 2 - Pw - C) (2 * b * ρ * w) w := by
  have := ((hasDerivAt_pow 2 w).const_mul (b * ρ)).sub_const Pw
  convert this.sub_const C using 1
  ring

theorem split_source_diag_pos (bs b ρ w : ℝ) (h1 : 0 < bs) (h2 : 0 < b) (h3 : 0 < ρ) (h4 : 0 < w) :
    0 < bs * ρ * w ∧ 0 < 2 * b * ρ * w := ⟨by positivity, by positivity⟩

/-! ## 8. MUSCL reconstruction -/

theorem vanalbada_uniform (e : ℝ) : vanAlbada 0 0 e = 0 := by unfold vanAlbada; simp

theorem vanalbada_symm (a b e : ℝ) : vanAlbada a b e = vanAlbada b a e := by unfold vanAlbada; ring_nf

theorem muscl_consistent (w e : ℝ) : w + vanAlbada (w - w) (w - w) e / 2 = w := by
  simp [vanalbada_uniform]

/-- **The executed MUSCL step reconstructs uniform data exactly** (so `roe_consistent` applies). -/
theorem muscl_uniform (le ref2 w : ℝ) : muscl le ref2 w w w w = (w, w) := by
  simp [muscl, vanalbada_uniform]

/-! ## 9. Force coefficients -/

/-- `(CL, CD)` is a rotation of `(Fx, Fz)`: `CL² + CD² = (Fx² + Fz²)/(q S)²`. -/
theorem forces_rotation (B : Wall ℝ) (αdeg Sref mac xref : ℝ) :
    (coeffs B αdeg Sref mac xref).1 ^ 2 + (coeffs B αdeg Sref mac xref).2.1 ^ 2
      = ((vsum B (dF B)).1 ^ 2 + (vsum B (dF B)).2.2 ^ 2) / ((1 / 2) * Sref) ^ 2 := by
  have h := Real.sin_sq_add_cos_sq (αdeg * (Real.pi / 180))
  simp only [coeffs, dot, eD, eL, Transc.sin_real, Transc.cos_real, Transc.pi_real]
  rw [div_pow, div_pow, ← add_div]
  congr 1
  linear_combination ((vsum B (dF B)).1 ^ 2 + (vsum B (dF B)).2.2 ^ 2) * h

/-- Drag = pressure drag + friction drag (exactly, as reported). -/
theorem forces_split (B : Wall ℝ) (αdeg Sref mac xref : ℝ) :
    (coeffs B αdeg Sref mac xref).2.1
      = (coeffs B αdeg Sref mac xref).2.2.2.1 + (coeffs B αdeg Sref mac xref).2.2.2.2.2 := by
  simp only [coeffs]; ring

/-- If every wall momentum flux is pure pressure (`Fm = p_w S`, no friction), the total force equals the
pressure force: `CD = CD_p` and `CL = CL_p`. -/
theorem forces_inviscid (B : Wall ℝ) (αdeg Sref mac xref : ℝ) (h : ∀ f, B.Fm f = B.pw f • B.S f) :
    (coeffs B αdeg Sref mac xref).2.1 = (coeffs B αdeg Sref mac xref).2.2.2.1
    ∧ (coeffs B αdeg Sref mac xref).1 = (coeffs B αdeg Sref mac xref).2.2.2.2.1 := by
  have e : dF B = dFp B := funext fun f => by
    simp only [dF, dFp, h, sm_real, smul_neg, smul_comm (B.wm f) (B.pw f)]
  simp [coeffs, e]

/-! ## 10. Gradients -/

theorem rans_adjoint {N m : ℕ} (R : (Fin N → ℝ) × (Fin m → ℝ) → (Fin N → ℝ))
    (f : (Fin N → ℝ) × (Fin m → ℝ) → ℝ) (Q : (Fin m → ℝ) → (Fin N → ℝ)) (b₀ : Fin m → ℝ)
    (DR : (Fin N → ℝ) × (Fin m → ℝ) →L[ℝ] (Fin N → ℝ)) (Df : (Fin N → ℝ) × (Fin m → ℝ) →L[ℝ] ℝ)
    (dQ : (Fin m → ℝ) →L[ℝ] (Fin N → ℝ)) (lam : (Fin N → ℝ) →L[ℝ] ℝ)
    (hR : HasFDerivAt R DR (Q b₀, b₀)) (hf : HasFDerivAt f Df (Q b₀, b₀)) (hQ : HasFDerivAt Q dQ b₀)
    (hsol : ∀ b, R (Q b, b) = 0) (hadj : lam.comp (dState DR) = dState Df) :
    HasFDerivAt (fun b => f (Q b, b)) (dParam Df - lam.comp (dParam DR)) b₀ :=
  adjoint_gradient R f Q b₀ DR Df dQ lam hR hf hQ hsol hadj

open Matrix in
theorem adjoint_inexact_error {n : Type*} [Fintype n] (A : Matrix n n ℝ) (g r lam w Rb : n → ℝ) (fb : ℝ)
    (hadj : Aᵀ *ᵥ lam = g + r) (htan : A *ᵥ w = -Rb) :
    (fb - lam ⬝ᵥ Rb) - (fb + g ⬝ᵥ w) = r ⬝ᵥ w := by
  have h1 : lam ⬝ᵥ Rb = -(lam ⬝ᵥ (A *ᵥ w)) := by rw [htan, dotProduct_neg, neg_neg]
  have h2 : lam ⬝ᵥ (A *ᵥ w) = (Aᵀ *ᵥ lam) ⬝ᵥ w := by
    rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]
  rw [h1, h2, hadj, add_dotProduct]; ring

end

/-! ## 11. Differential-test server (the definitions above, run on `Float`) -/

section Exec
open Simulate.Exec

def v3 (a : Array Float) (o : ℕ) : V3 Float := (arg a o, arg a (o + 1), arg a (o + 2))
def l3 (v : V3 Float) : List Float := [v.1, v.2.1, v.2.2]
def lMF (F : MF Float) : List Float := [F.1] ++ l3 F.2.1 ++ [F.2.2]
def primAt (a : Array Float) (o : ℕ) : Prim Float :=
  ⟨arg a o, v3 a (o + 1), arg a (o + 4), arg a (o + 5), arg a (o + 6)⟩
def mat3 (a : Array Float) (o : ℕ) : Fin 3 → Fin 3 → Float := fun i j => arg a (o + 3 * i.val + j.val)

/-- `bspline`: `m p t₀ … t_{m−1} u` ↦ `N_{i,p}(u)`, `i < m − 1 − p`. -/
def runBspline (a : Array Float) : Array Float :=
  let m := argN a 0
  let p := argN a 1
  let t := fun i => arg a (2 + i)
  let u := arg a (2 + m)
  ((List.range (m - 1 - p)).map fun i => bspG t u (bsp0 t (m - 1) u) p i).toArray

/-- `nurbs`: `nu nv Nu[nu] Mv[nv] P[nu·nv·3] w[nu·nv]` ↦ point. -/
def runNurbs (a : Array Float) : Array Float :=
  let nu := argN a 0
  let nv := argN a 1
  let oP := 2 + nu + nv
  let oW := oP + nu * nv * 3
  (l3 (surfPt nu nv (fun i => arg a (2 + i)) (fun j => arg a (2 + nu + j))
    (fun i j => v3 a (oP + (i * nv + j) * 3)) (fun i j => arg a (oW + i * nv + j)))).toArray

/-- `wingsurf`: `mu tu[mu] mv tv[mv] u v nv cp[24·nv·3] w[24·nv]` ↦ the wing surface point (cubic × cubic). -/
def runWing (a : Array Float) : Array Float :=
  let mu := argN a 0
  let tu := fun i => arg a (1 + i)
  let mv := argN a (1 + mu)
  let tv := fun i => arg a (2 + mu + i)
  let o := 2 + mu + mv
  let u := arg a o
  let v := arg a (o + 1)
  let nv := argN a (o + 2)
  let oP := o + 3
  let oW := oP + 24 * nv * 3
  (l3 (wingPt nv (fun i => bspG tu u (bsp0 tu (mu - 1) u) 3 i) (fun j => bspG tv v (bsp0 tv (mv - 1) v) 3 j)
    (fun i j => v3 a (oP + (i * nv + j) * 3)) (fun i j => arg a (oW + i * nv + j)))).toArray

/-- `quadvec`: four nodes ↦ area vector. -/
def runQuad (a : Array Float) : Array Float := (l3 (quadVec (v3 a 0) (v3 a 3) (v3 a 6) (v3 a 9))).toArray

/-- `metrics`: `ni nj nk periodic X` ↦ `S_i, S_j, S_k, vol, xc` (row-major, as `rans.metrics`). -/
def runMetrics (a : Array Float) : Array Float :=
  let ni := argN a 0
  let nj := argN a 1
  let nk := argN a 2
  let per := (0.5 : Float) < arg a 3
  let X : ℕ → ℕ → ℕ → V3 Float := fun i j k =>
    v3 a (4 + (((if per then i % ni else i) * (nj + 1) + j) * (nk + 1) + k) * 3)
  let nfi := if per then ni else ni + 1
  let cells (n1 n2 n3 : ℕ) (f : ℕ → ℕ → ℕ → List Float) : List Float :=
    (List.range n1).flatMap fun i => (List.range n2).flatMap fun j => (List.range n3).flatMap fun k => f i j k
  (cells nfi nj nk (fun i j k => l3 (Si X i j k)) ++ cells ni (nj + 1) nk (fun i j k => l3 (Sj X i j k))
    ++ cells ni nj (nk + 1) (fun i j k => l3 (Sk X i j k)) ++ cells ni nj nk (fun i j k => [cellVol X i j k])
    ++ cells ni nj nk (fun i j k => l3 (cellCtr X i j k))).toArray

/-- `prim`: `γ Q[7]` ↦ `W[7]`. -/
def runPrim (a : Array Float) : Array Float :=
  let W := prim (arg a 0) ⟨arg a 1, v3 a 2, arg a 5, arg a 6, arg a 7⟩
  ([W.r] ++ l3 W.u ++ [W.p, W.k, W.w]).toArray

/-- `cons`: `γ W[7]` ↦ `Q[7]`. -/
def runCons (a : Array Float) : Array Float :=
  let Q := cons (arg a 0) (primAt a 1)
  ([Q.r] ++ l3 Q.m ++ [Q.E, Q.rk, Q.rw]).toArray

/-- `sutherland`: `θ γ M T∞ Re` ↦ `μ`. -/
def runSutherland (a : Array Float) : Array Float :=
  #[sutherland (arg a 0) (arg a 1) (arg a 2) (arg a 3) (arg a 4)]

/-- `roe`: `WL[7] WR[7] S[3] γ ea ec` ↦ 7 flux components. -/
def runRoe (a : Array Float) : Array Float :=
  let L := primAt a 0
  let R := primAt a 7
  let S := v3 a 14
  let g := arg a 17
  let ea := arg a 18
  let ec := arg a 19
  (lMF (roeFlux g ea ec L R S) ++ [(roeTurb g ea ec L R S).1, (roeTurb g ea ec L R S).2]).toArray

/-- `muscl`: `ε ref² W_{L−1} W_L W_R W_{R+1}` ↦ `(W_L⁺, W_R⁻)`. -/
def runMuscl (a : Array Float) : Array Float :=
  let r := muscl (arg a 0) (arg a 1) (arg a 2) (arg a 3) (arg a 4) (arg a 5)
  #[r.1, r.2]

/-- `viscous`: `u_f[3] Gu[9] Gθ[3] Gk[3] Gω[3] μ μ_t σk σω S[3] γ Pr Pr_t` ↦ 7 components. -/
def runViscous (a : Array Float) : Array Float :=
  let F := viscousFlux (v3 a 0) (mat3 a 3) (v3 a 12) (v3 a 15) (v3 a 18) (arg a 21) (arg a 22) (arg a 23)
    (arg a 24) (arg a 28) (arg a 29) (arg a 30) (v3 a 25)
  (lMF F.1 ++ [F.2.1, F.2.2]).toArray

/-- `smooth`: `rel a b x e` ↦ `smax(a,b), smin(a,b), spos(x,e), sabs(x,e)`. -/
def runSmooth (a : Array Float) : Array Float :=
  #[smaxE (arg a 0) (arg a 1) (arg a 2), sminE (arg a 0) (arg a 1) (arg a 2), spos (arg a 3) (arg a 4),
    sabs (arg a 3) (arg a 4)]

/-- `sst`: 12 constants, `smooth kfloor wfr wcoef M Re laminar ρ k ω d μ Gu[9] Gk[3] Gω[3]` ↦
`μ_t F1 σk σω S² k⁺ ω⁺ ∇k·∇ω SF2 src_k src_ω`. -/
def runSST (a : Array Float) : Array Float :=
  let c : SSTc Float := ⟨arg a 0, arg a 1, arg a 2, arg a 3, arg a 4, arg a 5, arg a 6, arg a 7, arg a 8,
    arg a 9, arg a 10, arg a 11⟩
  let mach := arg a 16
  let wfl := arg a 14 * (arg a 15 / (mach * mach) / (1 / arg a 17))
  let o := sstCell c (arg a 12) (arg a 13) wfl (arg a 18) (arg a 19) (arg a 20) (arg a 21) (arg a 22) (arg a 23)
    (mat3 a 24) (v3 a 33) (v3 a 36)
  #[o.mt, o.F1, o.sigk, o.sigw, o.S2, o.kp, o.wp, o.gkw, o.SF2, o.srck, o.srcw]

/-- `forces`: `n α S_ref MAC x_ref` then per wall face `wall Fm[3] S[3] p_w xf[3]` ↦
`CL CD CM CD_p CL_p CD_f`. -/
def runForces (a : Array Float) : Array Float :=
  let n := argN a 0
  let o := fun f => 5 + 11 * f
  let B : Wall Float := ⟨n, fun f => arg a (o f), fun f => v3 a (o f + 1), fun f => v3 a (o f + 4),
    fun f => arg a (o f + 7), fun f => v3 a (o f + 8)⟩
  let r := coeffs B (arg a 1) (arg a 2) (arg a 3) (arg a 4)
  #[r.1, r.2.1, r.2.2.1, r.2.2.2.1, r.2.2.2.2.1, r.2.2.2.2.2]

end Exec

end RANS3D

def main : IO Unit :=
  Simulate.Exec.serve [("bspline", RANS3D.runBspline), ("nurbs", RANS3D.runNurbs), ("wingsurf", RANS3D.runWing),
    ("quadvec", RANS3D.runQuad), ("metrics", RANS3D.runMetrics), ("prim", RANS3D.runPrim),
    ("cons", RANS3D.runCons), ("sutherland", RANS3D.runSutherland), ("roe", RANS3D.runRoe),
    ("muscl", RANS3D.runMuscl), ("viscous", RANS3D.runViscous), ("smooth", RANS3D.runSmooth),
    ("sst", RANS3D.runSST), ("forces", RANS3D.runForces)]
