import Mathlib

/-!
# Artificial dissipation is dissipative (energy stability)

On a periodic grid `ℤ/n`, with `δ² w i = w (i+1) - 2 w i + w (i-1)`:

* `sbp_second_difference` — summation by parts: `δ²` is self-adjoint.
* `fourth_difference_energy` — `Σ w · δ²(δ² w) = Σ (δ² w)² ≥ 0`: the JST 4th-difference term removes
  discrete energy, never adds it (constant coefficient).
* `jst_flux_difference` — the face form `d_{i+1/2} = w_{i+2} - 3w_{i+1} + 3w_i - w_{i-1}` used in code
  has `d_{i+1/2} - d_{i-1/2} = δ²(δ² w) i`, so the conservative face flux implements exactly that term.
-/

namespace Simulate

open Finset BigOperators

variable {n : ℕ} [NeZero n]

/-- Periodic second difference. -/
def d2 (w : ZMod n → ℝ) (i : ZMod n) : ℝ := w (i + 1) - 2 * w i + w (i - 1)

lemma sum_shift (f : ZMod n → ℝ) (c : ZMod n) : ∑ i, f (i + c) = ∑ i, f i :=
  Fintype.sum_equiv (Equiv.addRight c) _ _ (fun _ => rfl)

theorem sbp_second_difference (w v : ZMod n → ℝ) : ∑ i, w i * d2 v i = ∑ i, d2 w i * v i := by
  unfold d2
  have e1 : ∑ i, w i * v (i + 1) = ∑ i, w (i - 1) * v i := by
    rw [← sum_shift (fun i => w (i - 1) * v i) 1]
    simp
  have e2 : ∑ i, w i * v (i - 1) = ∑ i, w (i + 1) * v i := by
    rw [← sum_shift (fun i => w (i + 1) * v i) (-1)]
    simp [sub_eq_add_neg]
  have l : ∑ i, w i * (v (i + 1) - 2 * v i + v (i - 1))
      = ∑ i, w i * v (i + 1) - 2 * ∑ i, w i * v i + ∑ i, w i * v (i - 1) := by
    simp only [mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
    congr 2
    exact Finset.sum_congr rfl fun i _ => by ring
  have r : ∑ i, (w (i + 1) - 2 * w i + w (i - 1)) * v i
      = ∑ i, w (i + 1) * v i - 2 * ∑ i, w i * v i + ∑ i, w (i - 1) * v i := by
    simp only [add_mul, sub_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
    congr 2
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [l, r, e1, e2]
  ring

theorem fourth_difference_energy (w : ZMod n → ℝ) :
    ∑ i, w i * d2 (d2 w) i = ∑ i, (d2 w i) ^ 2 := by
  rw [sbp_second_difference]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem fourth_difference_nonneg (w : ZMod n → ℝ) : 0 ≤ ∑ i, w i * d2 (d2 w) i := by
  rw [fourth_difference_energy]
  exact Finset.sum_nonneg fun i _ => sq_nonneg _

/-- JST face dissipation at face `i+1/2` (between cells `i` and `i+1`). -/
def jstFace (w : ZMod n → ℝ) (i : ZMod n) : ℝ := w (i + 2) - 3 * w (i + 1) + 3 * w i - w (i - 1)

omit [NeZero n] in
theorem jst_flux_difference (w : ZMod n → ℝ) (i : ZMod n) :
    jstFace w i - jstFace w (i - 1) = d2 (d2 w) i := by
  unfold jstFace d2
  have a : i - 1 + 2 = i + 1 := by ring
  have b : i - 1 + 1 = i := by ring
  have c : i + 1 + 1 = i + 2 := by ring
  have d : i + 1 - 1 = i := by ring
  rw [a, b, c, d]
  ring

end Simulate
