import Mathlib

/-!
# Bézier curves (shape parameterisation)

`bezier P n t = Σ_{k ≤ n} b_{n,k}(t) • P k`, with Bernstein basis `b_{n,k}(t) = C(n,k) tᵏ (1-t)ⁿ⁻ᵏ`.

* `bernstein_sum` — partition of unity.
* `bezier_zero`, `bezier_one` — the curve interpolates its end control points, so fixed end points
  (leading/trailing edge) stay fixed for every design.
* `bezier_affine` — affine invariance (translating/scaling the control polygon moves the curve alike).
* `bezier_update`, `bezier_hasFDerivAt_ctrl` — the curve is affine in each control point with slope
  `b_{n,j}(t)`: the exact shape derivative used by every Bézier-parameterised solver.
-/

namespace Simulate

open Finset BigOperators

/-- Bernstein basis polynomial `C(n,k) tᵏ (1-t)ⁿ⁻ᵏ`. -/
noncomputable def bernstein (n k : ℕ) (t : ℝ) : ℝ := (n.choose k : ℝ) * t ^ k * (1 - t) ^ (n - k)

theorem bernstein_sum (n : ℕ) (t : ℝ) : ∑ k ∈ range (n + 1), bernstein n k t = 1 := by
  have h := add_pow t (1 - t) n
  rw [add_sub_cancel, one_pow] at h
  rw [h]
  exact Finset.sum_congr rfl fun k _ => by unfold bernstein; ring

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- Point of the Bézier curve of degree `n` with control points `P 0, …, P n`. -/
noncomputable def bezier (P : ℕ → E) (n : ℕ) (t : ℝ) : E := ∑ k ∈ range (n + 1), bernstein n k t • P k

theorem bezier_zero (P : ℕ → E) (n : ℕ) : bezier P n 0 = P 0 := by
  unfold bezier
  rw [Finset.sum_eq_single 0]
  · simp [bernstein]
  · intro k _ hk
    simp [bernstein, zero_pow hk]
  · intro h; simp at h

theorem bezier_one (P : ℕ → E) (n : ℕ) : bezier P n 1 = P n := by
  unfold bezier
  rw [Finset.sum_eq_single n]
  · simp [bernstein]
  · intro k hk hkn
    have : 0 < n - k := by
      have := Finset.mem_range.mp hk
      omega
    simp [bernstein, zero_pow this.ne']
  · intro h; simp at h

theorem bezier_affine (P : ℕ → E) (n : ℕ) (t a : ℝ) (c : E) :
    bezier (fun k => a • P k + c) n t = a • bezier P n t + c := by
  unfold bezier
  simp only [smul_add, Finset.sum_add_distrib, ← Finset.sum_smul, bernstein_sum, one_smul,
    Finset.smul_sum, smul_comm a]

/-- Moving control point `j ≤ n` to `s` moves the curve by `b_{n,j}(t) • s` (exact linearity). -/
theorem bezier_update [DecidableEq ℕ] (P : ℕ → E) (n j : ℕ) (hj : j ≤ n) (t : ℝ) (s : E) :
    bezier (Function.update P j s) n t = bezier (Function.update P j 0) n t + bernstein n j t • s := by
  unfold bezier
  have hm : j ∈ range (n + 1) := Finset.mem_range.mpr (by omega)
  rw [← Finset.add_sum_erase _ _ hm, ← Finset.add_sum_erase _ _ hm]
  have : ∀ k ∈ (range (n + 1)).erase j,
      bernstein n k t • Function.update P j s k = bernstein n k t • Function.update P j 0 k := by
    intro k hk
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hk), Function.update_of_ne (Finset.ne_of_mem_erase hk)]
  rw [Finset.sum_congr rfl this]
  simp only [Function.update_self, smul_zero, zero_add]
  abel

/-- Shape derivative: `∂ bezier / ∂ P j = b_{n,j}(t) • id`. -/
theorem bezier_hasFDerivAt_ctrl {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [DecidableEq ℕ]
    (P : ℕ → F) (n j : ℕ) (hj : j ≤ n) (t : ℝ) (s : F) :
    HasFDerivAt (fun x : F => bezier (Function.update P j x) n t)
      (bernstein n j t • ContinuousLinearMap.id ℝ F) s := by
  have h : (fun x : F => bezier (Function.update P j x) n t)
      = fun x => bezier (Function.update P j 0) n t + bernstein n j t • x :=
    funext fun x => bezier_update P n j hj t x
  rw [h]
  exact (hasFDerivAt_const _ s).add ((hasFDerivAt_id s).const_smul (bernstein n j t))
    |>.congr_fderiv (by simp)

end Simulate
