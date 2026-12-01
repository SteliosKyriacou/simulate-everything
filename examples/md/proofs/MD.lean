import Simulate

/-!
# Correctness of the Lennard-Jones molecular-dynamics solver (`examples/md/md.py`, `engine.py`)

Every definition below is written **once, generically over the scalar type `α`**, following the solver's
floating-point operation order. The theorems are proved at `α := ℝ`. The *same* definitions run at
`α := Float` in `main` (bottom of the file); `simulate check` feeds them the cases printed by `../difftest.py`
(which calls the solver's own functions) and compares the bit patterns (differential test).

Units are those of the solver (Å, ps, amu, kJ/mol); nothing below depends on them.

| theorem | statement | code |
|---|---|---|
| `minImg_image`, `minImg_bounds`, `minImg_nearest`, `minImg_scale` | the minimum image is a periodic image of `d`, lies in `[-L/2, L/2)`, is the nearest one, and scales with the box | `min_image` |
| `pairLJ_force`, `pairSw_force` | force factor = `−2 du/dr²`: forces are minus the gradient of the energy (both cutoff schemes) | `pair_lj`, `pair_lj_switched` |
| `pairLJ_continuousAt_cutoff` | the shifted energy is continuous at the cutoff | `pair_lj` |
| `switch_values`, `switch_hasDerivAt`, `switch_deriv_hasDerivAt` | the quintic switch goes 1 → 0 with zero 1st and 2nd derivatives at both ends (C² cutoff) | `pair_lj_switched` |
| `force_sum_zero` | the assembled forces (each pair once, `+` then `−`) sum to zero | `lj_forces` |
| `verlet_momentum` | a velocity-Verlet step conserves the total momentum exactly | `verlet_step` |
| `vv_reversible`, `verletStep_eq_vv`, `verlet_reversible` | velocity Verlet is time reversible | `verlet_step` |
| `pair_virial_scaling`, `virial_scaling` | `W = Σ r·F = −dU(λx, λL)/dλ` at `λ = 1`: the virial pressure is the volume derivative | `lj_forces`, `pressure` |
| `uLJ_hasDerivAt`, `tail_energy_integral`, `tail_virial_integral` | the tail corrections are the exact integrals of the LJ tail | `tail_corrections` |
| `rdf_bin_iff`, `rdf_one_bin`, `rdf_total`, `shell_sum`, `rdf_ideal` | each pair is counted in exactly one bin; the shells tile the ball; ideal counts give g = 1 | `rdf_counts`, `rdf_normalize` |
| `structureFactor_nonneg`, `structureFactor_zero` | `S(k) ≥ 0`, `S(0) = N` | `structure_factor` |
| `fluct_formula`, `boltz_shift`, `fluctGrad_correct` | the fluctuation formula is the exact derivative of a finite canonical average; the code's shifted weights do not change it | `boltzmann_average_grad`, `fluctuation_gradient` |
| `trajectory_adjoint`, `vv_differentiableAt` | the reverse sweep through the augmented (state, θ) Verlet map is the exact gradient | `engine.nve_adjoint` |
-/

namespace MD

open Simulate Finset BigOperators

/-- `floor` and `exp`, which `Simulate.Transc` does not provide. -/
class MDOps (α : Type) where
  floor : α → α
  exp : α → α

noncomputable instance : MDOps ℝ := ⟨fun x => (⌊x⌋ : ℝ), Real.exp⟩
instance : MDOps Float := ⟨Float.floor, Float.exp⟩

@[simp] lemma MDOps.floor_real (x : ℝ) : MDOps.floor x = (⌊x⌋ : ℝ) := rfl
@[simp] lemma MDOps.exp_real (x : ℝ) : MDOps.exp x = Real.exp x := rfl

abbrev V3 (α : Type) := α × α × α

/-! ## Definitions (generic: ℝ for proofs, Float for the differential test) -/

section Generic
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [LT α] [DecidableRel (fun a b : α => a < b)]
  [OfNat α 0] [OfNat α 1] [OfNat α 2] [OfNat α 3] [OfNat α 4] [OfNat α 6] [OfNat α 8] [OfNat α 10]
  [OfNat α 15] [OfNat α 16] [OfNat α 24] [OfNat α 30] [Transc α] [MDOps α]

/-- Minimum image of one separation component: `d − L ⌊d/L + 1/2⌋`. -/
def minImg (d L : α) : α := d - L * MDOps.floor (d / L + 1 / 2)

/-- Truncated-and-shifted LJ as a function of `r²`: `(u, fr, w)` = energy, force factor (force on `i` is
`fr · d`), pair virial `fr · r²`; all zero beyond the cutoff. -/
def pairLJ (r2 ε σ rc : α) : V3 α :=
  let sig2 := σ * σ
  let rc2 := rc * rc
  let s2 := sig2 / r2
  let s6 := s2 * s2 * s2
  let s12 := s6 * s6
  let c2 := sig2 / rc2
  let c6 := c2 * c2 * c2
  let c12 := c6 * c6
  if r2 < rc2 then
    (4 * ε * (s12 - s6) - 4 * ε * (c12 - c6), 24 * ε * (2 * s12 - s6) / r2,
      24 * ε * (2 * s12 - s6) / r2 * r2)
  else (0, 0, 0)

/-- Quintic switch `S(t) = 1 − t³(10 − 15t + 6t²)` and its derivative `S'(t) = −30 t²(1 − t)²`. -/
def sw (t : α) : α := 1 - t * t * t * (10 - 15 * t + 6 * t * t)

/-- LJ times the C² switch between `rs` and `rc` (in `r²`). -/
def pairSw (r2 ε σ rc rs : α) : V3 α :=
  let sig2 := σ * σ
  let rc2 := rc * rc
  let rs2 := rs * rs
  let s2 := sig2 / r2
  let s6 := s2 * s2 * s2
  let s12 := s6 * s6
  let ulj := 4 * ε * (s12 - s6)
  let flj := 24 * ε * (2 * s12 - s6) / r2
  let dd := rc2 - rs2
  let t := (r2 - rs2) / dd
  let S := if rs2 < r2 then sw t else 1
  let dS := if rs2 < r2 then -30 * t * t * (1 - t) * (1 - t) / dd else 0
  if r2 < rc2 then (ulj * S, flj * S - 2 * ulj * dS, (flj * S - 2 * ulj * dS) * r2) else (0, 0, 0)

/-- The potential the solver uses: switched if `swOn`, otherwise truncated-and-shifted. -/
structure Pot (α : Type) where
  ε : α
  σ : α
  rc : α
  rs : α
  swOn : Bool

def pair (p : Pot α) (r2 : α) : V3 α := if p.swOn then pairSw r2 p.ε p.σ p.rc p.rs else pairLJ r2 p.ε p.σ p.rc

/-- Minimum-image separation `x_i − x_j`. -/
def sep (L : α) (x : ℕ → V3 α) (i j : ℕ) : V3 α :=
  (minImg ((x i).1 - (x j).1) L, minImg ((x i).2.1 - (x j).2.1) L, minImg ((x i).2.2 - (x j).2.2) L)

def r2of (d : V3 α) : α := d.1 * d.1 + d.2.1 * d.2.1 + d.2.2 * d.2.2

/-- Force of `j` on `i`. -/
def pairF (p : Pot α) (L : α) (x : ℕ → V3 α) (i j : ℕ) : V3 α :=
  let d := sep L x i j
  let fr := (pair p (r2of d)).2.1
  (fr * d.1, fr * d.2.1, fr * d.2.2)

/-- One Cartesian component (`comp`) of the total force on atom `a`, assembled as the solver does: first
`+f_aj` for every pair `(a, j)`, `a < j`, then `−f_ia` for every pair `(i, a)`, `i < a`. -/
def forceC (comp : V3 α → α) (p : Pot α) (L : α) (n : ℕ) (x : ℕ → V3 α) (a : ℕ) : α :=
  sumN (fun k => if k < n then (if a < k then comp (pairF p L x a k) else 0)
    else (if k - n < a then -comp (pairF p L x (k - n) a) else 0)) (n + n)

def force (p : Pot α) (L : α) (n : ℕ) (x : ℕ → V3 α) (a : ℕ) : V3 α :=
  (forceC Prod.fst p L n x a, forceC (fun v => v.2.1) p L n x a, forceC (fun v => v.2.2) p L n x a)

/-- Total potential energy and virial `Σ_{i<j}`. -/
def pairSum (f : V3 α → α) (p : Pot α) (L : α) (n : ℕ) (x : ℕ → V3 α) : α :=
  sumN (fun i => sumN (fun j => if i < j then f (pair p (r2of (sep L x i j))) else 0) n) n

/-- Componentwise `v + h (cm F)` and `x + dt v`. -/
def kick (h cm : α) (v F : V3 α) : V3 α :=
  (v.1 + h * (cm * F.1), v.2.1 + h * (cm * F.2.1), v.2.2 + h * (cm * F.2.2))
def drift (dt : α) (x v : V3 α) : V3 α := (x.1 + dt * v.1, x.2.1 + dt * v.2.1, x.2.2 + dt * v.2.2)

/-- One velocity-Verlet step with an arbitrary force field `Fn` (positions ↦ forces). -/
def verletStep (Fn : (ℕ → V3 α) → ℕ → V3 α) (dt cm : α) (x v F : ℕ → V3 α) :
    (ℕ → V3 α) × (ℕ → V3 α) × (ℕ → V3 α) :=
  let h := 1 / 2 * dt
  let vh := fun a => kick h cm (v a) (F a)
  let x1 := fun a => drift dt (x a) (vh a)
  let F1 := Fn x1
  (x1, fun a => kick h cm (vh a) (F1 a), F1)

/-- Standard tail corrections (per atom energy, pressure). -/
def tailU (ε σ rc ρ : α) : α :=
  let s := σ / rc
  let s3 := s * s * s
  let s9 := s3 * s3 * s3
  8 / 3 * Transc.pi * ρ * ε * (σ * σ * σ) * (1 / 3 * s9 - s3)
def tailP (ε σ rc ρ : α) : α :=
  let s := σ / rc
  let s3 := s * s * s
  let s9 := s3 * s3 * s3
  16 / 3 * Transc.pi * ρ * ρ * ε * (σ * σ * σ) * (2 / 3 * s9 - s3)

/-- Virial pressure `(2K + W)/(3V)`. -/
def pressure (k2 w vol : α) : α := (k2 + w) / (3 * vol)

/-- Pair-distance histogram: pairs `i < j` with `k ≤ r/Δ < k + 1`, `Δ = r_max/n_b`. -/
def inBin (y : α) (k : ℕ) : Bool := !(decide (y < Transc.natCast k)) && decide (y < Transc.natCast k + 1)

def rdfCount (L : α) (n nb : ℕ) (rmax : α) (x : ℕ → V3 α) (k : ℕ) : α :=
  let dr := rmax / Transc.natCast nb
  sumN (fun i => sumN (fun j =>
    if i < j ∧ inBin (Transc.sqrt (r2of (sep L x i j)) / dr) k then 1 else 0) n) n

/-- `g_k = counts_k / (n_f · N(N−1)/2 · V_shell,k / V)`. -/
def shellVol (dr : α) (k : ℕ) : α :=
  let lo := Transc.natCast k * dr
  let hi := (Transc.natCast k + 1) * dr
  4 / 3 * Transc.pi * (hi * hi * hi - lo * lo * lo)
def rdfNorm (n : ℕ) (vol : α) (nb : ℕ) (rmax : α) (nf : ℕ) (c : α) (k : ℕ) : α :=
  let dr := rmax / Transc.natCast nb
  c / (Transc.natCast nf * (Transc.natCast n * (Transc.natCast n - 1) / 2) * shellVol dr k / vol)

/-- `S(k) = (|Σ cos k·x|² + |Σ sin k·x|²)/N`. -/
def phase (x : V3 α) (kv : V3 α) : α := x.1 * kv.1 + x.2.1 * kv.2.1 + x.2.2 * kv.2.2
def structureFactor (n : ℕ) (x : ℕ → V3 α) (kv : V3 α) : α :=
  let c := sumN (fun j => Transc.cos (phase (x j) kv)) n
  let s := sumN (fun j => Transc.sin (phase (x j) kv)) n
  (c * c + s * s) / Transc.natCast n

/-- Canonical average over `n` states and the fluctuation-formula derivative, with the solver's shifted
weights `exp(−β(U_s − U_0))`. Returns `(⟨A⟩, d⟨A⟩/dθ)`. -/
def fluctGrad (n : ℕ) (β : α) (U dU A dA : ℕ → α) : α × α :=
  let w := fun s => MDOps.exp (-β * (U s - U 0))
  let z := sumN w n
  let a := sumN (fun s => w s * A s) n / z
  let adu := sumN (fun s => w s * (A s * dU s)) n / z
  let du := sumN (fun s => w s * dU s) n / z
  let da := sumN (fun s => w s * dA s) n / z
  (a, -β * (adu - a * du) + da)

end Generic


/-! ## Theorems (at ℝ) -/

section MinImage

/-- The minimum image is a periodic image of `d`: it differs from `d` by a whole number of boxes. -/
theorem minImg_image (d L : ℝ) : ∃ k : ℤ, minImg d L = d - k * L :=
  ⟨⌊d / L + 1 / 2⌋, by simp only [minImg, MDOps.floor_real]; ring⟩

/-- The minimum image lies in `[-L/2, L/2)`. -/
theorem minImg_bounds (d L : ℝ) (hL : 0 < L) : -(L / 2) ≤ minImg d L ∧ minImg d L < L / 2 := by
  simp only [minImg, MDOps.floor_real]
  have h1 := Int.floor_le (d / L + 1 / 2)
  have h2 := Int.lt_floor_add_one (d / L + 1 / 2)
  have e : d / L * L = d := div_mul_cancel₀ d hL.ne'
  constructor
  · have := mul_le_mul_of_nonneg_right h1 hL.le
    nlinarith
  · have := mul_lt_mul_of_pos_right h2 hL
    nlinarith

/-- The minimum image is the nearest periodic image: `|minImg d L| ≤ |d − k L|` for every integer `k`. -/
theorem minImg_nearest (d L : ℝ) (hL : 0 < L) (k : ℤ) : |minImg d L| ≤ |d - k * L| := by
  obtain ⟨hlo, hhi⟩ := minImg_bounds d L hL
  have hm : d - k * L = minImg d L + ((⌊d / L + 1 / 2⌋ - k : ℤ) : ℝ) * L := by
    simp only [minImg, MDOps.floor_real]; push_cast; ring
  rw [hm]
  set m := minImg d L
  set j : ℤ := ⌊d / L + 1 / 2⌋ - k
  rcases lt_trichotomy j 0 with hj | hj | hj
  · have : (j : ℝ) ≤ -1 := by exact_mod_cast Int.le_sub_one_of_lt hj
    have : (j : ℝ) * L ≤ -L := by nlinarith
    rw [abs_of_neg (by linarith : m + j * L < 0)]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · simp [hj]
  · have : (1 : ℝ) ≤ j := by exact_mod_cast hj
    have : L ≤ (j : ℝ) * L := by nlinarith
    rw [abs_of_nonneg (by linarith : 0 ≤ m + j * L)]
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- Scaling coordinates and box together scales the minimum image. -/
theorem minImg_scale (d L l : ℝ) (hl : 0 < l) : minImg (l * d) (l * L) = l * minImg d L := by
  simp only [minImg, MDOps.floor_real, mul_div_mul_left d L hl.ne']
  ring

end MinImage


section Pair

/-- The LJ energy `4ε((σ²/s)⁶ − (σ²/s)³)` as a function of `s = r²`, written as the code computes it. -/
noncomputable def ljU (ε σ s : ℝ) : ℝ :=
  let s2 := σ * σ / s
  let s6 := s2 * s2 * s2
  4 * ε * (s6 * s6 - s6)

lemma ljU_hasDerivAt (ε σ : ℝ) {s : ℝ} (hs : 0 < s) :
    HasDerivAt (ljU ε σ) (-(24 * ε * (2 * ((σ * σ / s) * (σ * σ / s) * (σ * σ / s)) *
      ((σ * σ / s) * (σ * σ / s) * (σ * σ / s)) - (σ * σ / s) * (σ * σ / s) * (σ * σ / s)) / s) / 2) s := by
  have hq : HasDerivAt (fun t => σ * σ / t) (σ * σ * (-(s ^ 2)⁻¹)) s := by
    have := (hasDerivAt_inv hs.ne').const_mul (σ * σ)
    simpa [div_eq_mul_inv] using this
  have h6 := (hq.mul hq).mul hq
  have h := ((h6.mul h6).sub h6).const_mul (4 * ε)
  have e : ljU ε σ = fun t => 4 * ε * ((σ * σ / t) * (σ * σ / t) * (σ * σ / t) * ((σ * σ / t) * (σ * σ / t) *
      (σ * σ / t)) - (σ * σ / t) * (σ * σ / t) * (σ * σ / t)) := by
    funext t; simp only [ljU]
  rw [e]
  simp only [Pi.mul_apply] at h
  convert h using 1
  field_simp
  ring

/-- **Forces are minus the energy gradient** (truncated-and-shifted LJ): inside the cutoff
`du/d(r²) = −fr/2`, i.e. the force `fr · d` is `−∇_x u`. -/
theorem pairLJ_force (ε σ rc r2 : ℝ) (h0 : 0 < r2) (h1 : r2 < rc * rc) :
    HasDerivAt (fun s => (pairLJ s ε σ rc).1) (-(pairLJ r2 ε σ rc).2.1 / 2) r2 := by
  have he : (fun s => ljU ε σ s - ljU ε σ (rc * rc)) =ᶠ[nhds r2] (fun s => (pairLJ s ε σ rc).1) := by
    filter_upwards [Iio_mem_nhds h1] with s hs
    simp only [pairLJ, ljU, Set.mem_Iio.mp hs, ↓reduceIte]
  have hd := ((ljU_hasDerivAt ε σ h0).sub_const (ljU ε σ (rc * rc))).congr_of_eventuallyEq he.symm
  convert hd using 1
  simp only [pairLJ, h1, ↓reduceIte]
  ring

/-- **Continuity at the cutoff**: the shifted energy goes to 0 at `r = r_c` (no energy jump when a pair
crosses the cutoff, so the total energy is continuous along a trajectory). -/
theorem pairLJ_continuousAt_cutoff (ε σ rc : ℝ) (hrc : rc ≠ 0) :
    ContinuousAt (fun s => (pairLJ s ε σ rc).1) (rc * rc) := by
  have hpos : 0 < rc * rc := mul_self_pos.mpr hrc
  have hg : ContinuousAt (fun s => ljU ε σ s - ljU ε σ (rc * rc)) (rc * rc) :=
    (ljU_hasDerivAt ε σ hpos).continuousAt.sub continuousAt_const
  rw [continuousAt_iff_continuous_left_right]
  constructor
  · refine hg.continuousWithinAt.congr (fun s hs => ?_) ?_
    · rcases (Set.mem_Iic.mp hs).lt_or_eq with h | h
      · simp only [pairLJ, ljU, h, ↓reduceIte]
      · subst h; simp [pairLJ]
    · simp [pairLJ]
  · refine (continuousWithinAt_const (b := (0 : ℝ))).congr (fun s hs => ?_) ?_
    · simp [pairLJ, not_lt.mpr (Set.mem_Ici.mp hs)]
    · simp [pairLJ]

/-- The switch goes from 1 to 0 with zero first and second derivatives at both ends. -/
theorem switch_values :
    sw (0 : ℝ) = 1 ∧ sw (1 : ℝ) = 0 ∧
    (-30 * 0 * 0 * (1 - 0) * (1 - 0) : ℝ) = 0 ∧ (-30 * 1 * 1 * (1 - 1) * (1 - 1) : ℝ) = 0 ∧
    (-60 * 0 * (1 - 0) * (1 - 2 * 0) : ℝ) = 0 ∧ (-60 * 1 * (1 - 1) * (1 - 2 * 1) : ℝ) = 0 := by
  norm_num [sw]

/-- `S'(t) = −30 t² (1 − t)²` (the `dS` of the code, before dividing by `r_c² − r_s²`). -/
theorem switch_hasDerivAt (t : ℝ) : HasDerivAt (sw : ℝ → ℝ) (-30 * t * t * (1 - t) * (1 - t)) t := by
  have e : (sw : ℝ → ℝ) = fun t => 1 - 10 * t ^ 3 + 15 * t ^ 4 - 6 * t ^ 5 := by
    funext t; simp only [sw]; ring
  rw [e]
  have h := ((((hasDerivAt_pow 3 t).const_mul 10).const_sub 1).add ((hasDerivAt_pow 4 t).const_mul 15)).sub
    ((hasDerivAt_pow 5 t).const_mul 6)
  convert h using 1
  push_cast; ring

/-- `S''(t) = −60 t (1 − t)(1 − 2t)`: vanishes at both ends, so the switched force is C¹. -/
theorem switch_deriv_hasDerivAt (t : ℝ) :
    HasDerivAt (fun t : ℝ => -30 * t * t * (1 - t) * (1 - t)) (-60 * t * (1 - t) * (1 - 2 * t)) t := by
  have e : (fun t : ℝ => -30 * t * t * (1 - t) * (1 - t)) = fun t => -30 * t ^ 2 + 60 * t ^ 3 - 30 * t ^ 4 := by
    funext t; ring
  rw [e]
  have h := (((hasDerivAt_pow 2 t).const_mul (-30)).add ((hasDerivAt_pow 3 t).const_mul 60)).sub
    ((hasDerivAt_pow 4 t).const_mul 30)
  convert h using 1
  push_cast; ring

/-- **Forces are minus the energy gradient** for the switched potential in the switching region
`r_s < r < r_c` (inside `r_s` it is the plain LJ case). -/
theorem pairSw_force (ε σ rc rs r2 : ℝ) (h0 : rs * rs < r2) (h1 : r2 < rc * rc) (hs : 0 ≤ rs * rs) :
    HasDerivAt (fun s => (pairSw s ε σ rc rs).1) (-(pairSw r2 ε σ rc rs).2.1 / 2) r2 := by
  have hr : 0 < r2 := lt_of_le_of_lt hs h0
  have hdd : rc * rc - rs * rs ≠ 0 := by linarith
  set dd := rc * rc - rs * rs with hdd_def
  have he : (fun s => ljU ε σ s * sw ((s - rs * rs) / dd)) =ᶠ[nhds r2] (fun s => (pairSw s ε σ rc rs).1) := by
    filter_upwards [Iio_mem_nhds h1, Ioi_mem_nhds h0] with s hs1 hs2
    simp only [pairSw, ljU, Set.mem_Iio.mp hs1, Set.mem_Ioi.mp hs2, ↓reduceIte, hdd_def]
  have ht : HasDerivAt (fun s => (s - rs * rs) / dd) (1 / dd) r2 := by
    simpa using ((hasDerivAt_id r2).sub_const (rs * rs)).div_const dd
  have hS := (switch_hasDerivAt ((r2 - rs * rs) / dd)).comp r2 ht
  have hd := ((ljU_hasDerivAt ε σ hr).mul hS).congr_of_eventuallyEq he.symm
  simp only [Function.comp_apply] at hd
  convert hd using 1
  simp only [pairSw, ljU, h1, h0, ↓reduceIte, ← hdd_def]
  generalize sw ((r2 - rs * rs) / dd) = S
  generalize (r2 - rs * rs) / dd = t
  field_simp
  ring

end Pair


section Dynamics

/-- **Newton's third law for the assembled forces**: whatever the potential, box and positions, each
Cartesian component of the total force sums to zero over the atoms (each pair is added once with `+` and
once with `−`, exactly as the solver's two `index_add` calls do). -/
theorem force_sum_zero (comp : V3 ℝ → ℝ) (p : Pot ℝ) (L : ℝ) (n : ℕ) (x : ℕ → V3 ℝ) :
    ∑ a ∈ range n, forceC comp p L n x a = 0 := by
  have h : ∀ a, forceC comp p L n x a = ∑ k ∈ range n, (if a < k then comp (pairF p L x a k) else 0)
      - ∑ k ∈ range n, (if k < a then comp (pairF p L x k a) else 0) := by
    intro a
    rw [forceC, sumN_eq_sum, Finset.sum_range_add, sub_eq_add_neg, ← Finset.sum_neg_distrib]
    congr 1
    · exact Finset.sum_congr rfl fun k hk => by simp [Finset.mem_range.mp hk]
    · exact Finset.sum_congr rfl fun k _ => by
        simp only [add_lt_iff_neg_left, not_lt_zero, ↓reduceIte, add_tsub_cancel_left]
        split_ifs <;> simp
  simp only [h, Finset.sum_sub_distrib]
  rw [sub_eq_zero, Finset.sum_comm]

/-- **Exact momentum conservation**: one velocity-Verlet step with the assembled LJ forces leaves the total
momentum `Σ_a v_a` (equal masses) unchanged, component by component. -/
theorem verlet_momentum (p : Pot ℝ) (L dt cm : ℝ) (n : ℕ) (x v : ℕ → V3 ℝ) :
    let s := verletStep (force p L n) dt cm x v (force p L n x)
    (∑ a ∈ range n, (s.2.1 a).1 = ∑ a ∈ range n, (v a).1) ∧
    (∑ a ∈ range n, (s.2.1 a).2.1 = ∑ a ∈ range n, (v a).2.1) ∧
    (∑ a ∈ range n, (s.2.1 a).2.2 = ∑ a ∈ range n, (v a).2.2) := by
  refine ⟨?_, ?_, ?_⟩ <;>
  · simp only [verletStep, kick, force, Finset.sum_add_distrib, ← Finset.mul_sum, force_sum_zero]
    ring

/-- Velocity Verlet in any real vector space (positions, velocities, forces in `E`). -/
def vv {E : Type*} [AddCommGroup E] [Module ℝ E] (Fn : E → E) (dt h c : ℝ) (x v F : E) : E × E × E :=
  let vh := v + h • c • F
  let x1 := x + dt • vh
  (x1, vh + h • c • Fn x1, Fn x1)

theorem vv_reversible {E : Type*} [AddCommGroup E] [Module ℝ E] (Fn : E → E) (dt h c : ℝ) (x v : E) :
    let s := vv Fn dt h c x v (Fn x)
    vv Fn dt h c s.1 (-s.2.1) s.2.2 = (x, -v, Fn x) := by
  simp only [vv]
  have hx : x + dt • (v + h • c • Fn x) + dt • (-(v + h • c • Fn x + h • c • Fn (x + dt • (v + h • c • Fn x)))
      + h • c • Fn (x + dt • (v + h • c • Fn x))) = x := by module
  rw [hx]
  ext <;> simp only [neg_add_rev]
  module

/-- The solver's step is `vv` on the space of configurations `ℕ → ℝ³` (definitional). -/
theorem verletStep_eq_vv (Fn : (ℕ → V3 ℝ) → ℕ → V3 ℝ) (dt cm : ℝ) (x v F : ℕ → V3 ℝ) :
    verletStep Fn dt cm x v F = vv Fn dt (1 / 2 * dt) cm x v F := rfl

/-- **Time reversibility**: step forward, reverse the velocities, step again: back at the start with
reversed velocities (exact over ℝ, for any force field). -/
theorem verlet_reversible (Fn : (ℕ → V3 ℝ) → ℕ → V3 ℝ) (dt cm : ℝ) (x v : ℕ → V3 ℝ) :
    let s := verletStep Fn dt cm x v (Fn x)
    verletStep Fn dt cm s.1 (fun a => -s.2.1 a) s.2.2 = (x, fun a => -v a, Fn x) := by
  simp only [verletStep_eq_vv]
  exact vv_reversible Fn dt (1 / 2 * dt) cm x v

end Dynamics


section Virial

/-- **Pair virial = scaling derivative**: stretching a pair separation by `λ` changes its energy at rate
`−w = −fr r²` at `λ = 1` (for `r ≠ r_c`; beyond the cutoff both sides are 0). -/
theorem pair_virial_scaling (ε σ rc r2 : ℝ) (h0 : 0 < r2) (h1 : r2 ≠ rc * rc) :
    HasDerivAt (fun l => (pairLJ (l * l * r2) ε σ rc).1) (-(pairLJ r2 ε σ rc).2.2) 1 := by
  have hl : HasDerivAt (fun l : ℝ => l * l * r2) (2 * r2) 1 := by
    convert ((hasDerivAt_id' (1 : ℝ)).mul (hasDerivAt_id' 1)).mul_const r2 using 1; ring
  rcases lt_or_gt_of_ne h1 with h | h
  · have hin : HasDerivAt (fun s => (pairLJ s ε σ rc).1) (-(pairLJ r2 ε σ rc).2.1 / 2) ((fun l : ℝ => l * l * r2) 1) := by
      simpa using pairLJ_force ε σ rc r2 h0 h
    refine (hin.comp 1 hl).congr_deriv ?_
    simp only [pairLJ, h, ↓reduceIte]
    field_simp
  · have hc : Continuous fun l : ℝ => l * l * r2 := by fun_prop
    have hev : (fun _ : ℝ => (0 : ℝ)) =ᶠ[nhds 1] fun l => (pairLJ (l * l * r2) ε σ rc).1 := by
      have : (fun l : ℝ => l * l * r2) ⁻¹' Set.Ioi (rc * rc) ∈ nhds (1 : ℝ) :=
        hc.continuousAt.preimage_mem_nhds (Ioi_mem_nhds (by simpa using h))
      filter_upwards [this] with l hlm
      simp [pairLJ, not_lt.mpr (le_of_lt (Set.mem_Ioi.mp (Set.mem_preimage.mp hlm)))]
    convert (hasDerivAt_const (1 : ℝ) (0 : ℝ)).congr_of_eventuallyEq hev.symm using 1
    simp [pairLJ, not_lt.mpr h.le]

/-- Scaling every position and the box by `λ > 0` scales every minimum-image separation by `λ`. -/
lemma r2of_scale (L l : ℝ) (hl : 0 < l) (x : ℕ → V3 ℝ) (i j : ℕ) :
    r2of (sep (l * L) (fun a => l • x a) i j) = l * l * r2of (sep L x i j) := by
  simp only [sep, r2of, Prod.smul_fst, Prod.smul_snd, smul_eq_mul, ← mul_sub, minImg_scale _ _ _ hl]
  ring

/-- **The virial pressure is the thermodynamic pressure**: for a uniform dilation of the whole periodic
system (positions and box) by `λ`, `dU/dλ = −W` at `λ = 1`, where `W = Σ_{i<j} w_ij` is the virial the
solver accumulates. With `V = λ³V₀` this is `−∂U/∂V = W/(3V)`, the configurational part of
`P = (2K + W)/(3V)`. Hypothesis: no pair sits exactly at the cutoff or on top of another. -/
theorem virial_scaling (p : Pot ℝ) (hp : p.swOn = false) (L : ℝ) (n : ℕ) (x : ℕ → V3 ℝ)
    (hgen : ∀ i j, i < j → 0 < r2of (sep L x i j) ∧ r2of (sep L x i j) ≠ p.rc * p.rc) :
    HasDerivAt (fun l => pairSum Prod.fst p (l * L) n (fun a => l • x a))
      (-pairSum (fun q => q.2.2) p L n x) 1 := by
  have hev : (fun l => ∑ i ∈ range n, ∑ j ∈ range n,
      (if i < j then (pairLJ (l * l * r2of (sep L x i j)) p.ε p.σ p.rc).1 else 0))
      =ᶠ[nhds 1] fun l => pairSum Prod.fst p (l * L) n (fun a => l • x a) := by
    filter_upwards [Ioi_mem_nhds one_pos] with l hl
    simp only [pairSum, sumN_eq_sum, pair, hp, Bool.false_eq_true, ↓reduceIte, r2of_scale L l (Set.mem_Ioi.mp hl)]
  suffices hs : HasDerivAt (fun l => ∑ i ∈ range n, ∑ j ∈ range n,
      (if i < j then (pairLJ (l * l * r2of (sep L x i j)) p.ε p.σ p.rc).1 else 0))
      (-pairSum (fun q => q.2.2) p L n x) 1 from hs.congr_of_eventuallyEq hev.symm
  simp only [pairSum, sumN_eq_sum, pair, hp, Bool.false_eq_true, ↓reduceIte, ← Finset.sum_neg_distrib]
  apply HasDerivAt.fun_sum
  intro i _
  apply HasDerivAt.fun_sum
  intro j _
  by_cases hij : i < j
  · simp only [hij, ↓reduceIte]
    exact pair_virial_scaling _ _ _ _ (hgen i j hij).1 (hgen i j hij).2
  · simp only [hij, ↓reduceIte, neg_zero]
    exact hasDerivAt_const _ _

end Virial


section Tail

open MeasureTheory Filter Topology

lemma inv_pow_hasDerivAt (k : ℕ) {r : ℝ} (hr : 0 < r) :
    HasDerivAt (fun t : ℝ => (t ^ (k + 1))⁻¹) (-((k + 1 : ℝ) * (r ^ (k + 2))⁻¹)) r := by
  have h := (hasDerivAt_pow (k + 1) r).inv (pow_ne_zero _ hr.ne')
  convert h using 1
  field_simp
  push_cast
  ring

lemma inv_pow_tendsto (k : ℕ) : Tendsto (fun t : ℝ => (t ^ (k + 1))⁻¹) atTop (𝓝 0) :=
  tendsto_inv_atTop_zero.comp (tendsto_pow_atTop (Nat.succ_ne_zero k))

lemma inv_pow_integrable (k : ℕ) (hk : 2 ≤ k) {rc : ℝ} (hrc : 0 < rc) :
    IntegrableOn (fun t : ℝ => (t ^ k)⁻¹) (Set.Ioi rc) := by
  have h := integrableOn_Ioi_rpow_of_lt (a := -(k : ℝ)) (by
    have : (2 : ℝ) ≤ k := by exact_mod_cast hk
    linarith) hrc
  refine h.congr_fun (fun t ht => ?_) measurableSet_Ioi
  simp [Real.rpow_neg (le_of_lt (lt_trans hrc ht)), Real.rpow_natCast]

/-- `∫_{r_c}^∞ (A r⁻¹⁰ + B r⁻⁴) dr = A/(9 r_c⁹) + B/(3 r_c³)` — the two LJ tail integrals. -/
lemma tail_integral (A B rc : ℝ) (hrc : 0 < rc) :
    ∫ r in Set.Ioi rc, (A * (r ^ 10)⁻¹ + B * (r ^ 4)⁻¹) = A / (9 * rc ^ 9) + B / (3 * rc ^ 3) := by
  have hd : ∀ r ∈ Set.Ici rc, HasDerivAt (fun t => -(A / 9) * (t ^ 9)⁻¹ - B / 3 * (t ^ 3)⁻¹)
      (A * (r ^ 10)⁻¹ + B * (r ^ 4)⁻¹) r := by
    intro r hr
    have hr0 : 0 < r := lt_of_lt_of_le hrc hr
    have h := ((inv_pow_hasDerivAt 8 hr0).const_mul (-(A / 9))).sub ((inv_pow_hasDerivAt 2 hr0).const_mul (B / 3))
    convert h using 1
    push_cast
    ring
  have hi : IntegrableOn (fun r : ℝ => A * (r ^ 10)⁻¹ + B * (r ^ 4)⁻¹) (Set.Ioi rc) :=
    ((inv_pow_integrable 10 (by norm_num) hrc).const_mul A).add ((inv_pow_integrable 4 (by norm_num) hrc).const_mul B)
  have hl : Tendsto (fun t : ℝ => -(A / 9) * (t ^ 9)⁻¹ - B / 3 * (t ^ 3)⁻¹) atTop (𝓝 0) := by
    simpa using ((inv_pow_tendsto 8).const_mul (-(A / 9))).sub ((inv_pow_tendsto 2).const_mul (B / 3))
  rw [integral_Ioi_of_hasDerivAt_of_tendsto' hd hi hl]
  field_simp
  ring

/-- The LJ pair potential `u(r) = 4ε((σ/r)¹² − (σ/r)⁶)` and its derivative. -/
noncomputable def uLJ (ε σ r : ℝ) : ℝ := 4 * ε * ((σ / r) ^ 12 - (σ / r) ^ 6)

theorem uLJ_hasDerivAt (ε σ : ℝ) {r : ℝ} (hr : 0 < r) :
    HasDerivAt (uLJ ε σ) (4 * ε * (-12 * σ ^ 12 * (r ^ 13)⁻¹ + 6 * σ ^ 6 * (r ^ 7)⁻¹)) r := by
  have e : uLJ ε σ = fun t => 4 * ε * (σ ^ 12 * (t ^ 12)⁻¹ - σ ^ 6 * (t ^ 6)⁻¹) := by
    funext t; simp only [uLJ, div_pow]; ring
  rw [e]
  have h := (((inv_pow_hasDerivAt 11 hr).const_mul (σ ^ 12)).sub ((inv_pow_hasDerivAt 5 hr).const_mul (σ ^ 6))).const_mul (4 * ε)
  convert h using 1
  push_cast
  ring

/-- **Energy tail correction**: with `g(r) = 1` beyond the cutoff, the missing energy per atom
`(ρ/2) ∫_{r_c}^∞ 4π r² u(r) dr` is exactly the solver's `u_tail`. -/
theorem tail_energy_integral (ε σ rc ρ : ℝ) (hrc : 0 < rc) :
    ρ / 2 * ∫ r in Set.Ioi rc, 4 * Real.pi * r ^ 2 * uLJ ε σ r = tailU ε σ rc ρ := by
  have h : ∫ r in Set.Ioi rc, 4 * Real.pi * r ^ 2 * uLJ ε σ r
      = ∫ r in Set.Ioi rc, (16 * Real.pi * ε * σ ^ 12 * (r ^ 10)⁻¹ + (-16 * Real.pi * ε * σ ^ 6) * (r ^ 4)⁻¹) := by
    refine setIntegral_congr_fun measurableSet_Ioi (fun r hr => ?_)
    have hr0 : r ≠ 0 := (lt_trans hrc hr).ne'
    simp only [uLJ]
    field_simp
    ring
  rw [h, tail_integral _ _ _ hrc]
  simp only [tailU, Transc.pi_real]
  field_simp
  ring

/-- **Pressure tail correction**: `−(2π/3) ρ² ∫_{r_c}^∞ r³ u'(r) dr` is exactly the solver's `p_tail`. -/
theorem tail_virial_integral (ε σ rc ρ : ℝ) (hrc : 0 < rc) :
    -(2 * Real.pi / 3) * ρ ^ 2 *
      ∫ r in Set.Ioi rc, r ^ 3 * (4 * ε * (-12 * σ ^ 12 * (r ^ 13)⁻¹ + 6 * σ ^ 6 * (r ^ 7)⁻¹))
      = tailP ε σ rc ρ := by
  have h : ∫ r in Set.Ioi rc, r ^ 3 * (4 * ε * (-12 * σ ^ 12 * (r ^ 13)⁻¹ + 6 * σ ^ 6 * (r ^ 7)⁻¹))
      = ∫ r in Set.Ioi rc, ((-48 * ε * σ ^ 12) * (r ^ 10)⁻¹ + (24 * ε * σ ^ 6) * (r ^ 4)⁻¹) := by
    refine setIntegral_congr_fun measurableSet_Ioi (fun r hr => ?_)
    have hr0 : r ≠ 0 := (lt_trans hrc hr).ne'
    field_simp
    ring
  rw [h, tail_integral _ _ _ hrc]
  simp only [tailP, Transc.pi_real]
  field_simp
  ring

end Tail


section Structure

/-- A distance `y = r/Δ ≥ 0` is in bin `k` exactly when `⌊y⌋ = k`. -/
theorem rdf_bin_iff (y : ℝ) (hy : 0 ≤ y) (k : ℕ) : inBin y k = true ↔ ⌊y⌋₊ = k := by
  rw [Nat.floor_eq_iff hy]
  simp [inBin, Transc.natCast_real, not_lt]

/-- Each distance is counted in exactly one bin if `r < r_max`, and in none otherwise. -/
theorem rdf_one_bin (y : ℝ) (hy : 0 ≤ y) (nb : ℕ) :
    ∑ k ∈ range nb, (if inBin y k = true then (1 : ℝ) else 0) = if y < nb then 1 else 0 := by
  simp_rw [rdf_bin_iff y hy, Finset.sum_ite_eq, Finset.mem_range, Nat.floor_lt hy]

/-- **The histogram counts every pair once**: summed over all bins, the counts equal the number of pairs
`i < j` closer than `r_max`. -/
theorem rdf_total (L rmax : ℝ) (hr : 0 < rmax) (n nb : ℕ) (hnb : 0 < nb) (x : ℕ → V3 ℝ) :
    ∑ k ∈ range nb, rdfCount L n nb rmax x k
      = ∑ i ∈ range n, ∑ j ∈ range n, (if i < j ∧ Real.sqrt (r2of (sep L x i j)) < rmax then 1 else 0) := by
  simp only [rdfCount, sumN_eq_sum, Transc.sqrt_real, Transc.natCast_real]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hdr : 0 < rmax / nb := div_pos hr (by exact_mod_cast hnb)
  set r := Real.sqrt (r2of (sep L x i j))
  have hy : 0 ≤ r / (rmax / nb) := div_nonneg (Real.sqrt_nonneg _) hdr.le
  by_cases hij : i < j
  · simp only [hij, true_and]
    rw [rdf_one_bin _ hy]
    have : r / (rmax / nb) < nb ↔ r < rmax := by
      rw [div_lt_iff₀ hdr]; field_simp
    simp only [this]
    rfl
  · simp [hij]

/-- The bin shells tile the ball: `Σ_k V_shell,k = (4/3) π r_max³`. -/
theorem shell_sum (rmax : ℝ) (nb : ℕ) (hnb : 0 < nb) :
    ∑ k ∈ range nb, shellVol (rmax / Transc.natCast nb) k = 4 / 3 * Real.pi * rmax ^ 3 := by
  have h : ∀ k, shellVol (rmax / Transc.natCast nb) k
      = 4 / 3 * Real.pi * (((k + 1 : ℕ) * (rmax / nb)) ^ 3 - ((k : ℕ) * (rmax / nb)) ^ 3) := by
    intro k; simp only [shellVol, Transc.natCast_real, Transc.pi_real]; push_cast; ring
  simp_rw [h, ← Finset.mul_sum]
  rw [Finset.sum_range_sub (fun k : ℕ => ((k : ℝ) * (rmax / nb)) ^ 3)]
  have : (nb : ℝ) ≠ 0 := by exact_mod_cast hnb.ne'
  field_simp
  simp only [Nat.cast_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sub_zero]
  ring

/-- **Normalisation**: counts equal to the ideal-gas expectation give `g = 1`. -/
theorem rdf_ideal (n : ℕ) (vol : ℝ) (nb : ℕ) (rmax : ℝ) (nf k : ℕ)
    (h : Transc.natCast nf * (Transc.natCast n * (Transc.natCast n - 1) / 2) *
      shellVol (rmax / Transc.natCast nb) k / vol ≠ (0 : ℝ)) :
    rdfNorm n vol nb rmax nf (Transc.natCast nf * (Transc.natCast n * (Transc.natCast n - 1) / 2) *
      shellVol (rmax / Transc.natCast nb) k / vol) k = 1 := by
  simp only [rdfNorm]
  exact div_self h

/-- `S(k) ≥ 0`. -/
theorem structureFactor_nonneg (n : ℕ) (x : ℕ → V3 ℝ) (kv : V3 ℝ) : 0 ≤ structureFactor n x kv := by
  simp only [structureFactor, Transc.natCast_real]
  exact div_nonneg (add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)) (Nat.cast_nonneg n)

/-- `S(0) = N`. -/
theorem structureFactor_zero (n : ℕ) (hn : 0 < n) (x : ℕ → V3 ℝ) : structureFactor n x (0, 0, 0) = n := by
  simp only [structureFactor, phase, mul_zero, add_zero, Transc.cos_real, Transc.sin_real, Real.cos_zero,
    Real.sin_zero, sumN_eq_sum, Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_one, Transc.natCast_real]
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp

end Structure

section Fluctuation

open Real

/-- **Fluctuation formula** for a finite canonical ensemble: if the energies `U_s(θ)` and observables
`A_s(θ)` of the states are differentiable, then the Boltzmann average `⟨A⟩ = Σ A e^{−βU}/Σ e^{−βU}` has
derivative `−β(⟨A U'⟩ − ⟨A⟩⟨U'⟩) + ⟨A'⟩`. -/
theorem fluct_formula {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (β θ : ℝ) (U A : ι → ℝ → ℝ)
    (dU dA : ι → ℝ) (hU : ∀ s ∈ S, HasDerivAt (U s) (dU s) θ) (hA : ∀ s ∈ S, HasDerivAt (A s) (dA s) θ) :
    HasDerivAt (fun t => (∑ s ∈ S, exp (-β * U s t) * A s t) / ∑ s ∈ S, exp (-β * U s t))
      (-β * ((∑ s ∈ S, exp (-β * U s θ) * (A s θ * dU s)) / ∑ s ∈ S, exp (-β * U s θ)
          - (∑ s ∈ S, exp (-β * U s θ) * A s θ) / (∑ s ∈ S, exp (-β * U s θ))
            * ((∑ s ∈ S, exp (-β * U s θ) * dU s) / ∑ s ∈ S, exp (-β * U s θ)))
        + (∑ s ∈ S, exp (-β * U s θ) * dA s) / ∑ s ∈ S, exp (-β * U s θ)) θ := by
  have hw : ∀ s ∈ S, HasDerivAt (fun t => exp (-β * U s t)) (exp (-β * U s θ) * (-β * dU s)) θ :=
    fun s hs => ((hU s hs).const_mul (-β)).exp
  have hN := HasDerivAt.fun_sum (fun s hs => (hw s hs).mul (hA s hs))
  have hZ := HasDerivAt.fun_sum hw
  have hZpos : 0 < ∑ s ∈ S, exp (-β * U s θ) := Finset.sum_pos (fun s _ => exp_pos _) hS
  have h := hN.div hZ hZpos.ne'
  simp only [Pi.mul_apply] at h
  convert h using 1
  have e1 : ∑ s ∈ S, (exp (-β * U s θ) * (-β * dU s) * A s θ + exp (-β * U s θ) * dA s)
      = -β * ∑ s ∈ S, exp (-β * U s θ) * (A s θ * dU s) + ∑ s ∈ S, exp (-β * U s θ) * dA s := by
    rw [Finset.sum_add_distrib, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun _ _ => by ring
  have e2 : ∑ s ∈ S, exp (-β * U s θ) * (-β * dU s) = -β * ∑ s ∈ S, exp (-β * U s θ) * dU s := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [e1, e2]
  field_simp
  ring

/-- Multiplying every weight by the same nonzero constant does not change a weighted average. -/
lemma avg_shift {ι : Type*} (S : Finset ι) (w f : ι → ℝ) (c : ℝ) (hc : c ≠ 0) :
    (∑ s ∈ S, w s * c * f s) / ∑ s ∈ S, w s * c = (∑ s ∈ S, w s * f s) / ∑ s ∈ S, w s := by
  rw [show ∑ s ∈ S, w s * c * f s = (∑ s ∈ S, w s * f s) * c by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring, ← Finset.sum_mul,
    mul_div_mul_right _ _ hc]

/-- **The solver's shifted weights** `exp(−β(U_s − U_0))` (used to avoid overflow) give the same averages
as the Boltzmann weights `exp(−β U_s)`. -/
theorem boltz_shift {ι : Type*} (S : Finset ι) (β c : ℝ) (U f : ι → ℝ) :
    (∑ s ∈ S, exp (-β * (U s - c)) * f s) / ∑ s ∈ S, exp (-β * (U s - c))
      = (∑ s ∈ S, exp (-β * U s) * f s) / ∑ s ∈ S, exp (-β * U s) := by
  have h : ∀ s, exp (-β * (U s - c)) = exp (-β * U s) * exp (β * c) := fun s => by
    rw [← exp_add]; ring_nf
  simp_rw [h]
  exact avg_shift S _ f _ (exp_ne_zero _)

/-- **The executed fluctuation formula is the exact derivative**: for `n > 0` states, the second output of
`fluctGrad` (the code's `boltzmann_average_grad`) is the derivative of its first output (the canonical
average) with respect to the parameter. -/
theorem fluctGrad_correct (n : ℕ) (hn : 0 < n) (β θ : ℝ) (U A : ℕ → ℝ → ℝ) (dU dA : ℕ → ℝ)
    (hU : ∀ s ∈ range n, HasDerivAt (U s) (dU s) θ) (hA : ∀ s ∈ range n, HasDerivAt (A s) (dA s) θ) :
    HasDerivAt (fun t => (fluctGrad n β (fun s => U s t) dU (fun s => A s t) dA).1)
      (fluctGrad n β (fun s => U s θ) dU (fun s => A s θ) dA).2 θ := by
  simp only [fluctGrad, MDOps.exp_real, sumN_eq_sum]
  have hs : ∀ (t : ℝ) (f : ℕ → ℝ), (∑ s ∈ range n, exp (-β * (U s t - U 0 t)) * f s) /
      ∑ s ∈ range n, exp (-β * (U s t - U 0 t))
      = (∑ s ∈ range n, exp (-β * U s t) * f s) / ∑ s ∈ range n, exp (-β * U s t) :=
    fun t f => boltz_shift _ β (U 0 t) (fun s => U s t) f
  simp only [hs]
  exact fluct_formula (range n) ⟨0, Finset.mem_range.mpr hn⟩ β θ U A dU dA hU hA

end Fluctuation

section Adjoint

/-- **Exact discrete trajectory adjoint.** Let the augmented state `z = (positions, velocities, forces,
parameters, running sums)` live in a normed space `E`, let `ι : P → E` build the initial state from the
parameters `θ` (the initial forces depend on `θ`), let `L` be the list of time steps (velocity Verlet with
the parameters carried along unchanged) with step Jacobians `M` along the forward trajectory, and let `J`
read the objective from the final state. Then the reverse sweep started from `g = DJ` and pulled back through
every step, then through `Dι`, is the exact gradient of `θ ↦ J(run(ι θ))`. This is what
`engine.nve_adjoint` computes, one vector-Jacobian product per step. -/
theorem trajectory_adjoint {E P : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup P]
    [NormedSpace ℝ P] (L : List (E → E)) (M : List (E →L[ℝ] E)) (ι : P → E) (Dι : P →L[ℝ] E) (θ : P)
    (J : E → ℝ) (g : E →L[ℝ] ℝ) (hι : HasFDerivAt ι Dι θ) (hJ : HasFDerivAt J g (runSteps L (ι θ)))
    (hM : HasStepDerivs L M (ι θ)) :
    HasFDerivAt (fun q => J (runSteps L (ι q))) ((reverseSweep g M).comp Dι) θ :=
  (unsteady_adjoint L M (ι θ) J g hJ hM).comp θ hι

/-- The velocity-Verlet step is differentiable wherever the force field is (so the step Jacobians `M`
of `trajectory_adjoint` exist along any trajectory that avoids `r = 0`, and, for the switched
potential, at every configuration). -/
theorem vv_differentiableAt {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (Fn : E → E)
    (dt h c : ℝ) (z : E × E × E) (hF : DifferentiableAt ℝ Fn (z.1 + dt • (z.2.1 + h • c • z.2.2))) :
    DifferentiableAt ℝ (fun z : E × E × E => vv Fn dt h c z.1 z.2.1 z.2.2) z := by
  have hx1 : DifferentiableAt ℝ (fun z : E × E × E => z.1 + dt • (z.2.1 + h • c • z.2.2)) z := by fun_prop
  have hF1 : DifferentiableAt ℝ (fun z : E × E × E => Fn (z.1 + dt • (z.2.1 + h • c • z.2.2))) z :=
    hF.comp z hx1
  simp only [vv]
  exact hx1.prodMk (((by fun_prop : DifferentiableAt ℝ (fun z : E × E × E => z.2.1 + h • c • z.2.2) z).add
    (hF1.const_smul _ |>.const_smul _)).prodMk hF1)

end Adjoint

/-! ## Differential-test server (the definitions above, run on `Float`) -/

section Exec
open Simulate.Exec

def vec (a : Array Float) (o i : ℕ) : V3 Float := (arg a (o + 3 * i), arg a (o + 3 * i + 1), arg a (o + 3 * i + 2))
def flat (n : ℕ) (f : ℕ → V3 Float) : List Float := (List.range n).flatMap fun i => [(f i).1, (f i).2.1, (f i).2.2]
def potOf (a : Array Float) (o : ℕ) : Pot Float :=
  { ε := arg a o, σ := arg a (o + 1), rc := arg a (o + 2), rs := arg a (o + 3), swOn := decide (0 < arg a (o + 3)) }

/-- `minimg`: `d L` ↦ minimum image. -/
def runMinImg (a : Array Float) : Array Float := #[minImg (arg a 0) (arg a 1)]

/-- `pair`: `r2 ε σ rc rs` ↦ `(u, fr, w)` (`rs = 0`: truncated-and-shifted). -/
def runPair (a : Array Float) : Array Float :=
  let q := pair (potOf a 1) (arg a 0)
  #[q.1, q.2.1, q.2.2]

/-- `forces`: `n L ε σ rc rs x[3n]` ↦ `F[3n] U W`. -/
def runForces (a : Array Float) : Array Float :=
  let n := argN a 0
  let L := arg a 1
  let p := potOf a 2
  let x := vec a 6
  (flat n (force p L n x) ++ [pairSum Prod.fst p L n x, pairSum (fun q => q.2.2) p L n x]).toArray

/-- `verlet`: `n L ε σ rc rs dt cm x[3n] v[3n] F[3n]` ↦ `x' v' F'`. -/
def runVerlet (a : Array Float) : Array Float :=
  let n := argN a 0
  let L := arg a 1
  let p := potOf a 2
  let o := 8
  let r := verletStep (force p L n) (arg a 6) (arg a 7) (vec a o) (vec a (o + 3 * n)) (vec a (o + 6 * n))
  (flat n r.1 ++ flat n r.2.1 ++ flat n r.2.2).toArray

/-- `tail`: `ε σ rc ρ` ↦ `(u_tail, p_tail)`. -/
def runTail (a : Array Float) : Array Float :=
  #[tailU (arg a 0) (arg a 1) (arg a 2) (arg a 3), tailP (arg a 0) (arg a 1) (arg a 2) (arg a 3)]

/-- `pressure`: `2K W V` ↦ `P`. -/
def runPressure (a : Array Float) : Array Float := #[pressure (arg a 0) (arg a 1) (arg a 2)]

/-- `rdf`: `n L nb rmax x[3n]` ↦ `counts[nb]`. -/
def runRdf (a : Array Float) : Array Float :=
  let n := argN a 0
  let nb := argN a 2
  ((List.range nb).map (rdfCount (arg a 1) n nb (arg a 3) (vec a 4))).toArray

/-- `rdfnorm`: `n V nb rmax nf counts[nb]` ↦ `g[nb]`. -/
def runRdfNorm (a : Array Float) : Array Float :=
  let nb := argN a 2
  ((List.range nb).map fun k => rdfNorm (argN a 0) (arg a 1) nb (arg a 3) (argN a 4) (arg a (5 + k)) k).toArray

/-- `sk`: `n kx ky kz x[3n]` ↦ `S(k)`. -/
def runSk (a : Array Float) : Array Float :=
  #[structureFactor (argN a 0) (vec a 4) (arg a 1, arg a 2, arg a 3)]

/-- `fluct`: `n β U[n] dU[n] A[n] dA[n]` ↦ `(⟨A⟩, d⟨A⟩/dθ)`. -/
def runFluct (a : Array Float) : Array Float :=
  let n := argN a 0
  let r := fluctGrad n (arg a 1) (fun s => arg a (2 + s)) (fun s => arg a (2 + n + s))
    (fun s => arg a (2 + 2 * n + s)) (fun s => arg a (2 + 3 * n + s))
  #[r.1, r.2]

end Exec

end MD

def main : IO Unit :=
  Simulate.Exec.serve [("minimg", MD.runMinImg), ("pair", MD.runPair), ("forces", MD.runForces),
    ("verlet", MD.runVerlet), ("tail", MD.runTail), ("pressure", MD.runPressure), ("rdf", MD.runRdf),
    ("rdfnorm", MD.runRdfNorm), ("sk", MD.runSk), ("fluct", MD.runFluct)]
