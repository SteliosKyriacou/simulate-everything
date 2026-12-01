import Mathlib
import Simulate.Core.Conservation

/-!
# Closed polygons: geometric conservation and free-stream preservation

For a closed polygon with vertices `(X k, Y k)`, `k ∈ ℤ/n`, the edge normals
`S k = (Y (k+1) - Y k, -(X (k+1) - X k))` (any fixed rotation of the edge vectors) sum to zero.

* `closed_normals_sum_zero` — the discrete geometric conservation law (GCL) of a cell or of a body.
* `uniform_pressure_no_force` — a uniform pressure exerts zero net force on a closed body,
  `Σ p S k = 0`; so lift/drag do not depend on the pressure reference level.
* `freestream_preservation` — any face flux that, for a uniform state, is a linear function of the face
  normal (`F (S k) = A (S k)`) gives a zero cell residual: uniform flow is an exact discrete solution.
-/

namespace Simulate

open Finset BigOperators

variable (n : ℕ) [NeZero n]

/-- Edge normal of edge `k → k+1` of a closed polygon. -/
def edgeNormal (X Y : ZMod n → ℝ) (k : ZMod n) : ℝ × ℝ := (Y (k + 1) - Y k, -(X (k + 1) - X k))

theorem closed_normals_sum_zero (X Y : ZMod n → ℝ) : ∑ k, edgeNormal n X Y k = 0 := by
  ext
  · simp only [edgeNormal, Prod.fst_sum, Prod.fst_zero]
    exact periodic_telescope n Y
  · simp only [edgeNormal, Prod.snd_sum, Prod.snd_zero, Finset.sum_neg_distrib, neg_eq_zero]
    exact periodic_telescope n X

theorem uniform_pressure_no_force (X Y : ZMod n → ℝ) (p : ℝ) :
    ∑ k, p • edgeNormal n X Y k = 0 := by
  rw [← Finset.smul_sum, closed_normals_sum_zero, smul_zero]

theorem freestream_preservation {M : Type*} [AddCommGroup M] [Module ℝ M]
    (X Y : ZMod n → ℝ) (A : ℝ × ℝ →ₗ[ℝ] M) : ∑ k, A (edgeNormal n X Y k) = 0 := by
  rw [← map_sum, closed_normals_sum_zero, map_zero]

end Simulate
