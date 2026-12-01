import Simulate

/-! Toy solver: `R u p = u^3 + u - p`. The state Jacobian `3u^2 + 1` never vanishes, so the solution
map is well defined and differentiable (implicit function theorem) and the adjoint is well posed.
`resid` is generic: proved at ℝ, run at Float by `main` for the differential test. -/
namespace Toy

def resid {α : Type} [Add α] [Sub α] [Mul α] (u p : α) : α := u * u * u + u - p

theorem jacobian_pos (u : ℝ) : 0 < 3 * u ^ 2 + 1 := by positivity

theorem residual_strictMono (p : ℝ) : StrictMono (fun u : ℝ => resid u p) := by
  intro a b h
  have : 0 < (b - a) * ((a + b / 2) ^ 2 + 3 * b ^ 2 / 4 + 1) :=
    mul_pos (sub_pos.mpr h) (by positivity)
  simp only [resid]
  nlinarith [this]

end Toy

def main : IO Unit := Simulate.Exec.serve [("resid", fun a => #[Toy.resid (Simulate.Exec.arg a 0) (Simulate.Exec.arg a 1)])]
