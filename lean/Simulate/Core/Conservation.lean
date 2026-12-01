import Mathlib

/-!
# Discrete conservation (finite volumes)

* `sum_antisymm` — face fluxes with `F i j = -F j i` cancel in the global sum.
* `fv_conservation` — for a finite-volume residual `R i = Σ_j F i j + b i`, `Σ_i R i = Σ_i b i`:
  only boundary fluxes change the total (mass, momentum, energy, charge, species, …).
* `periodic_telescope` — `Σ_{i ∈ ℤ/n} (f (i+1) - f i) = 0` (periodic directions).
* `structured_conservation` — the residual of a structured grid, periodic in `i` and bounded in `j`,
  `R i j = (Fξ (i+1) j - Fξ i j) + (Fη i (j+1) - Fη i j)`, sums to the boundary fluxes
  `Σ_i (Fη i m - Fη i 0)` (e.g. far field minus wall on an O-grid).
Values live in any real vector space `M`, so these hold for every conserved vector.
-/

namespace Simulate

open Finset BigOperators

variable {M : Type*} [AddCommGroup M] [Module ℝ M]

theorem sum_antisymm {ι : Type*} [Fintype ι] (F : ι → ι → M) (h : ∀ i j, F i j = -F j i) :
    ∑ i, ∑ j, F i j = 0 := by
  have h1 : ∑ i, ∑ j, F i j = -∑ i, ∑ j, F i j := by
    conv_lhs => rw [Finset.sum_comm]
    simp only [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => h j i
  have h2 : (2 : ℝ) • ∑ i, ∑ j, F i j = 0 := by
    rw [two_smul]
    nth_rewrite 2 [h1]
    exact add_neg_cancel _
  exact (smul_eq_zero.mp h2).resolve_left two_ne_zero

theorem fv_conservation {ι : Type*} [Fintype ι] (F : ι → ι → M) (b : ι → M)
    (h : ∀ i j, F i j = -F j i) : ∑ i, (∑ j, F i j + b i) = ∑ i, b i := by
  rw [Finset.sum_add_distrib, sum_antisymm F h, zero_add]

omit [Module ℝ M] in
theorem periodic_telescope (n : ℕ) [NeZero n] (f : ZMod n → M) :
    ∑ i : ZMod n, (f (i + 1) - f i) = 0 := by
  rw [Finset.sum_sub_distrib, sub_eq_zero]
  exact Fintype.sum_equiv (Equiv.addRight 1) _ _ (fun _ => rfl)

omit [Module ℝ M] in
theorem structured_conservation (n : ℕ) [NeZero n] (m : ℕ) (Fξ Fη : ZMod n → ℕ → M) :
    ∑ i : ZMod n, ∑ j ∈ range m, ((Fξ (i + 1) j - Fξ i j) + (Fη i (j + 1) - Fη i j))
      = ∑ i : ZMod n, (Fη i m - Fη i 0) := by
  simp only [Finset.sum_add_distrib]
  rw [Finset.sum_comm (f := fun i j => Fξ (i + 1) j - Fξ i j)]
  have hz : ∀ j, ∑ i : ZMod n, (Fξ (i + 1) j - Fξ i j) = 0 := fun j => periodic_telescope n (fun i => Fξ i j)
  simp only [hz, Finset.sum_const_zero, zero_add]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_range_sub (Fη i) m

end Simulate
