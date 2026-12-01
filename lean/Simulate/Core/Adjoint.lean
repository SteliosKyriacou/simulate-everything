import Mathlib

/-!
# Discrete adjoint theorems

The correctness of every gradient simulate computes rests on the statements in this file.

* `state_sensitivity` — differentiating the state equation `R (u b, b) = 0`.
* `adjoint_gradient` — **steady discrete adjoint**: if `λ ∘ R_u = f_u` (i.e. `R_uᵀ λ = ∂f/∂u`), then
  `d/db f (u b, b) = f_b - λ ∘ R_b`.  One adjoint solve per output, any number of parameters.
* `adjoint_eq_tangent` — the adjoint and the forward (tangent / direct-differentiation) gradients are
  the same number, in matrix form (`gᵀ w = λᵀ r` when `A w = r`, `Aᵀ λ = g`).
* `chain_hasFDerivAt`, `reverse_sweep_eq` — **unsteady / time-stepping adjoint**: the derivative of an
  N-step time integrator is the composition of the step Jacobians, and the backward (reverse) sweep
  `λ_{k-1} = λ_k ∘ A_k` started from `g` yields exactly `g ∘ D(run)`. Checkpointing/recomputation
  produces the same `A_k`, hence the same gradient.

All spaces are arbitrary real normed spaces, so the theorems apply to every discretisation.
-/

namespace Simulate

open ContinuousLinearMap Matrix

section Steady

variable {U B V : Type*}
  [NormedAddCommGroup U] [NormedSpace ℝ U]
  [NormedAddCommGroup B] [NormedSpace ℝ B]
  [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- Partial derivative with respect to the state. -/
noncomputable abbrev dState (D : U × B →L[ℝ] V) : U →L[ℝ] V := D.comp (inl ℝ U B)
/-- Partial derivative with respect to the parameters. -/
noncomputable abbrev dParam (D : U × B →L[ℝ] V) : B →L[ℝ] V := D.comp (inr ℝ U B)

lemma comp_prod_id (D : U × B →L[ℝ] V) (du : B →L[ℝ] U) :
    D.comp (du.prod (ContinuousLinearMap.id ℝ B)) = (dState D).comp du + dParam D := by
  ext x
  show D (du x, x) = D (du x, 0) + D (0, x)
  rw [← map_add, Prod.mk_add_mk, add_zero, zero_add]

/-- Linearised state equation: `R_u ∘ u' + R_b = 0` whenever `R (u b, b) = 0` for all `b`. -/
theorem state_sensitivity (R : U × B → V) (u : B → U) (b₀ : B)
    (DR : U × B →L[ℝ] V) (du : B →L[ℝ] U)
    (hR : HasFDerivAt R DR (u b₀, b₀)) (hu : HasFDerivAt u du b₀)
    (hsol : ∀ b, R (u b, b) = 0) :
    (dState DR).comp du + dParam DR = 0 := by
  have hp : HasFDerivAt (fun b => (u b, b)) (du.prod (ContinuousLinearMap.id ℝ B)) b₀ :=
    hu.prodMk (hasFDerivAt_id b₀)
  have h1 : HasFDerivAt (fun b => R (u b, b)) (DR.comp (du.prod (ContinuousLinearMap.id ℝ B))) b₀ :=
    HasFDerivAt.comp (g := R) (f := fun b => (u b, b)) b₀ hR hp
  have h2 : HasFDerivAt (fun b => R (u b, b)) (0 : B →L[ℝ] V) b₀ := by
    have : (fun b => R (u b, b)) = fun _ => (0 : V) := funext hsol
    rw [this]
    exact hasFDerivAt_const 0 b₀
  rw [← comp_prod_id]
  exact h1.unique h2

/-- **Steady discrete adjoint theorem.** If the state `u b` solves `R (u b, b) = 0`, and the adjoint
functional `λ` satisfies the adjoint equation `λ ∘ R_u = f_u`, then the total derivative of the
reduced objective `b ↦ f (u b, b)` is `f_b - λ ∘ R_b`. -/
theorem adjoint_gradient (R : U × B → V) (f : U × B → ℝ) (u : B → U) (b₀ : B)
    (DR : U × B →L[ℝ] V) (Df : U × B →L[ℝ] ℝ) (du : B →L[ℝ] U) (lam : V →L[ℝ] ℝ)
    (hR : HasFDerivAt R DR (u b₀, b₀)) (hf : HasFDerivAt f Df (u b₀, b₀))
    (hu : HasFDerivAt u du b₀) (hsol : ∀ b, R (u b, b) = 0)
    (hadj : lam.comp (dState DR) = dState Df) :
    HasFDerivAt (fun b => f (u b, b)) (dParam Df - lam.comp (dParam DR)) b₀ := by
  have hs := state_sensitivity R u b₀ DR du hR hu hsol
  have hp : HasFDerivAt (fun b => (u b, b)) (du.prod (ContinuousLinearMap.id ℝ B)) b₀ :=
    hu.prodMk (hasFDerivAt_id b₀)
  have h : HasFDerivAt (fun b => f (u b, b)) (Df.comp (du.prod (ContinuousLinearMap.id ℝ B))) b₀ :=
    HasFDerivAt.comp (g := f) (f := fun b => (u b, b)) b₀ hf hp
  convert h using 1
  rw [comp_prod_id, ← hadj]
  have : (dState DR).comp du = - dParam DR := eq_neg_of_add_eq_zero_left hs
  rw [ContinuousLinearMap.comp_assoc, this, ContinuousLinearMap.comp_neg]
  abel

end Steady

section Matrix

variable {n m : Type*} [Fintype n]

/-- **Adjoint = tangent** (finite-dimensional form). For a linear system `A w = r` and the adjoint
system `Aᵀ λ = g`, the two ways of computing the sensitivity agree: `g ⬝ w = λ ⬝ r`. With
`A = ∂R/∂u`, `r = -∂R/∂b_k`, `g = ∂f/∂u` this is "tangent gradient = adjoint gradient". -/
theorem adjoint_eq_tangent (A : Matrix n n ℝ) (g lam w r : n → ℝ)
    (hadj : Aᵀ *ᵥ lam = g) (htan : A *ᵥ w = r) : g ⬝ᵥ w = lam ⬝ᵥ r := by
  rw [← hadj, ← htan, Matrix.mulVec_transpose, Matrix.dotProduct_mulVec]

/-- The gradient formula used by `simulate_everything.numerics.steady.adjoint_gradients`, component-wise:
`df/db_k = f_b k - λ ⬝ R_b k` equals the direct formula `f_b k + g ⬝ w_k` with `A w_k = -R_b k`. -/
theorem adjoint_component (A : Matrix n n ℝ) (Rb : m → n → ℝ) (fb : m → ℝ) (g lam : n → ℝ)
    (w : m → n → ℝ) (hadj : Aᵀ *ᵥ lam = g) (htan : ∀ k, A *ᵥ w k = - Rb k) (k : m) :
    fb k + g ⬝ᵥ w k = fb k - lam ⬝ᵥ Rb k := by
  rw [adjoint_eq_tangent A g lam (w k) (-Rb k) hadj (htan k), dotProduct_neg, sub_eq_add_neg]

end Matrix

section Unsteady

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Run a list of time steps, first step first. -/
def runSteps : List (E → E) → E → E
  | [], x => x
  | φ :: L, x => runSteps L (φ x)

/-- Composition of the step Jacobians along the trajectory (first step applied first). -/
noncomputable def chain : List (E →L[ℝ] E) → (E →L[ℝ] E)
  | [] => ContinuousLinearMap.id ℝ E
  | A :: M => (chain M).comp A

/-- The backward adjoint sweep: start from `g` at the final time and pull back through every step. -/
noncomputable def reverseSweep (g : E →L[ℝ] ℝ) : List (E →L[ℝ] E) → (E →L[ℝ] ℝ)
  | [] => g
  | A :: M => (reverseSweep g M).comp A

/-- `A_k` is the Jacobian of step `k` at the state the forward run actually visits. -/
def HasStepDerivs : List (E → E) → List (E →L[ℝ] E) → E → Prop
  | [], [], _ => True
  | φ :: L, A :: M, x => HasFDerivAt φ A x ∧ HasStepDerivs L M (φ x)
  | _, _, _ => False

/-- The derivative of the time integrator is the composition of the step Jacobians. -/
theorem chain_hasFDerivAt : ∀ (L : List (E → E)) (M : List (E →L[ℝ] E)) (x : E),
    HasStepDerivs L M x → HasFDerivAt (runSteps L) (chain M) x
  | [], [], x, _ => by
      have : runSteps ([] : List (E → E)) = id := funext fun _ => rfl
      rw [this]
      exact hasFDerivAt_id x
  | φ :: L, A :: M, x, h => by
      have ih := chain_hasFDerivAt L M (φ x) h.2
      have : runSteps (φ :: L) = runSteps L ∘ φ := rfl
      rw [this]
      exact ih.comp x h.1
  | [], _ :: _, _, h => h.elim
  | _ :: _, [], _, h => h.elim

/-- The reverse sweep computes `g ∘ chain`, i.e. the exact gradient of `g (run x)`. -/
theorem reverse_sweep_eq (g : E →L[ℝ] ℝ) : ∀ M : List (E →L[ℝ] E), reverseSweep g M = g.comp (chain M)
  | [] => by simp [reverseSweep, chain]
  | A :: M => by simp [reverseSweep, chain, reverse_sweep_eq g M, ContinuousLinearMap.comp_assoc]

/-- **Unsteady discrete adjoint theorem.** -/
theorem unsteady_adjoint (L : List (E → E)) (M : List (E →L[ℝ] E)) (x : E) (J : E → ℝ)
    (g : E →L[ℝ] ℝ) (hJ : HasFDerivAt J g (runSteps L x)) (hM : HasStepDerivs L M x) :
    HasFDerivAt (fun y => J (runSteps L y)) (reverseSweep g M) x := by
  rw [reverse_sweep_eq]
  exact hJ.comp x (chain_hasFDerivAt L M x hM)

end Unsteady

end Simulate
