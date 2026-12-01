import Mathlib

/-!
# Executable definitions: one definition, proved over ℝ and run over `Float`

To tie a proof to the solver code, a solver's Lean definitions are written **generically over the scalar
type** `α` (with `+ - * /`, numerals and `Transc α`). Theorems are proved at `α := ℝ`. The very same
definitions are executed at `α := Float` by a differential-test server and compared, bit pattern by bit
pattern, with the solver implementation (in any language) on many inputs. What is tested is literally what
is proved: no third, hand-written copy.

* `Transc` — `sqrt`, `sin`, `cos`, `pi`, `natCast` (ℝ: Mathlib's; Float: IEEE-754 / libm).
* `npow`, `sumN` — power and finite sum by plain recursion (so they run on `Float`), with lemmas
  `npow_real`, `sumN_eq_sum` turning them into `x ^ k` and `∑ k ∈ range n` at ℝ.
* `Exec.serve` — the differential-test server: reads lines `fn x₁ … xₖ` (IEEE-754 double bit patterns
  as decimal integers) on stdin and prints the bit patterns of `f x` for the function registered as `fn`.
-/

namespace Simulate

/-- The non-field operations a solver needs. -/
class Transc (α : Type) where
  sqrt : α → α
  sin : α → α
  cos : α → α
  pi : α
  natCast : ℕ → α

noncomputable instance : Transc ℝ := ⟨Real.sqrt, Real.sin, Real.cos, Real.pi, fun n => (n : ℝ)⟩
instance : Transc Float := ⟨Float.sqrt, Float.sin, Float.cos, 3.141592653589793, Float.ofNat⟩

@[simp] lemma Transc.sqrt_real (x : ℝ) : Transc.sqrt x = Real.sqrt x := rfl
@[simp] lemma Transc.sin_real (x : ℝ) : Transc.sin x = Real.sin x := rfl
@[simp] lemma Transc.cos_real (x : ℝ) : Transc.cos x = Real.cos x := rfl
@[simp] lemma Transc.pi_real : (Transc.pi : ℝ) = Real.pi := rfl
@[simp] lemma Transc.natCast_real (n : ℕ) : (Transc.natCast n : ℝ) = n := rfl

section Generic
variable {α : Type} [Add α] [Mul α] [OfNat α 0] [OfNat α 1]

/-- `x ^ k` by repeated multiplication (`npow x (k+1) = npow x k * x`). -/
def npow (x : α) : ℕ → α
  | 0 => 1
  | k + 1 => npow x k * x

/-- `f 0 + f 1 + … + f (n-1)`, accumulated left to right. -/
def sumN (f : ℕ → α) : ℕ → α
  | 0 => 0
  | n + 1 => sumN f n + f n

end Generic

@[simp] lemma npow_real (x : ℝ) (k : ℕ) : npow x k = x ^ k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [npow, ih, pow_succ]

lemma sumN_eq_sum (f : ℕ → ℝ) (n : ℕ) : sumN f n = ∑ k ∈ Finset.range n, f k := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sumN, ih, Finset.sum_range_succ]

/-- `Σ_{i<n} (f ((i+1) mod n) - f i) = 0`: periodic telescoping with natural-number indices. -/
lemma mod_telescope {M : Type*} [AddCommGroup M] (f : ℕ → M) (n : ℕ) (hn : 0 < n) :
    ∑ i ∈ Finset.range n, (f ((i + 1) % n) - f i) = 0 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  rw [Finset.sum_sub_distrib, sub_eq_zero, Finset.sum_range_succ, Nat.mod_self, Finset.sum_range_succ']
  congr 1
  exact Finset.sum_congr rfl fun i hi => by rw [Nat.mod_eq_of_lt (by simp at hi; omega)]

namespace Exec

def tokens (l : String) : List String :=
  (l.split (fun c => c == ' ' || c == '\n' || c == '\t' || c == '\r')).toList.map toString |>.filter (· ≠ "")

def ofBits (s : String) : Option Float := s.toNat?.map fun n => Float.ofBits (UInt64.ofNat n)

def showBits (x : Float) : String := toString x.toBits.toNat

/-- Differential-test server. Each stdin line `fn x₁ … xₖ` (double bit patterns, decimal) produces one
stdout line with the bit patterns of the outputs of the function registered under `fn`. -/
def serve (table : List (String × (Array Float → Array Float))) : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    match tokens line with
    | [] => pure ()
    | fn :: xs =>
      match table.lookup fn with
      | none => stdout.putStrLn s!"ERROR unknown function {fn}"
      | some f =>
        let args := (xs.filterMap ofBits).toArray
        stdout.putStrLn (" ".intercalate ((f args).toList.map showBits))
  stdout.flush

/-- Argument `i` of an input vector (0 if missing). -/
def arg (a : Array Float) (i : ℕ) : Float := a.getD i 0

/-- Natural number stored as a double (grid sizes, degrees …). -/
def argN (a : Array Float) (i : ℕ) : ℕ := (arg a i).toUInt64.toNat

end Exec

end Simulate
