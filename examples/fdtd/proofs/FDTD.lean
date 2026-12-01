import Simulate

/-!
# Correctness of the general 3-D Yee FDTD solver (`fdtd.py`) and its applications (`capacitor.py`, `microstrip.py`)

Every definition in `section Generic` is written **once, generically over the scalar type `α`**, following
the solver's floating-point operation order. The theorems are proved at `α := ℝ`. The same definitions run
at `α := Float` through `main` (bottom of the file); `simulate check` feeds them the cases printed by
`../difftest.py` (which calls the solver's own torch functions) and compares the results bit pattern by
bit pattern (differential test).

Normalised units: length unit `h` (the cell size for cubic cells), `c = ε₀ = μ₀ = 1`.

| theorem | statement | code |
|---|---|---|
| `cn_update` | the coefficient update `E' = Ca E + Cb g` is the Crank–Nicolson discretisation of `∂ₜE = g − σE` | `update_coeffs`, `step` |
| `cn_update_eps`, `caE_abs_le_one`, `caE_one` | same with a grey-cell permittivity `ε` (`ε ∂ₜE = g − σE`), non-amplifying, `ε = 1` is vacuum | `update_coeffs(eps=…)` |
| `ca_abs_le_one`, `cb_pos` | for `σ ≥ 0` the conduction update is non-amplifying | `update_coeffs` |
| `ca_hasDerivAt`, `cb_hasDerivAt` | the coefficients are differentiable in `σ` (exact derivatives) | autograd through `update_coeffs` |
| `edgeSigma_nonneg`, `edgeSigma_const` | edge conductivity = mean of the 4 adjacent cells: non-negative, exact for uniform material | `edge_sigma` |
| `sbp_dpad` | 1-D summation by parts: forward difference vs. zero-padded backward difference | `curl_E`, `curl_H` |
| `curl_adjoint` | `⟨CE E, H⟩ = ⟨E, CH H⟩` on the whole 3-D Yee grid: `CH = CEᵀ` exactly | `curl_E`, `curl_H` |
| `div_curlH` | `div (CH H) = 0` at every node: discrete Gauss law / charge conservation in air | `curl_H` |
| `energy_identity` | discrete Poynting theorem for the leapfrog + CN scheme | `step` |
| `energy_lower_bound`, `energy_bounded` | under the CFL condition the energy is positive definite ⇒ stability for `σ ≥ 0` | `courant` |
| `dft_recurrence` | the running DFT of a recurrence satisfies the z-domain equation up to the final state | `dft` |
| `inv_symm_of_symm`, `fdfd_symm` | the z-domain operator is complex symmetric ⇒ `Z₁₂ = Z₂₁` (reciprocity) | `network` |
| `resolvent_entry`, `inv_entry_hasDerivAt` | `∂(M⁻¹)ᵢⱼ/∂σₑ = −c (M⁻¹)ₑᵢ (M⁻¹)ₑⱼ`: the adjoint field is the forward field of the other port | `grad_reciprocity` |
| `inv2_mul` , `cinv2_eq` | the executed 2×2 complex inverse is the inverse | `network` (`torch.linalg.inv`) |
| `proj_zero`, `proj_one`, `tanhE_neg` | the projection fixes void and solid | `project` |
| `interp_void`, `interp_metal` | the conductivity interpolation hits σ_void at ρ = 0 and σ_metal at ρ = 1 | `interp` |
| `filter_const` | the normalised density filter preserves uniform designs | `filt` |
| `fdtd_exact_adjoint` | reverse-mode sweep through the time loop = exact gradient of the truncated-DFT objective | `grad_exact` |
| `fitFactor_cubic`, `stableDt_cubic`, `stableDt_cfl` | FIT factors and CFL time step for non-cubic cells (cubic = the original) | `fit_factors`, `stable_dt` |
| `cn_update_fit`, `pec_edge` | CN update with `ε̃ = εA/L`, `σ̃ = σA/L`; PEC edges stay 0 | `FDTD.coeffs`, `pec_sheet` |
| `energy_identity_eps` | discrete Poynting theorem with permittivity / FIT material operators | `step_cpml`, `h_coeffs` |
| `cpmlB_pos`, `cpmlB_le_one`, `cpmlC_abs_le`, `pml_profile_nonneg` | CPML coefficients: `0 < b ≤ 1`, `|c| ≤ 1 − b` | `cpml_b`, `cpml_c`, `pml_profile` |
| `psi_conv`, `psi_bounded` | CPML memory = exact discrete convolution, bounded by its input | `step_cpml` |
| `stepG_noPml`, `stepG_psi_zero` | the general CPML step is the Yee step outside the PML | `step_cpml` |
-/

open Simulate

namespace FDTD

/-- Exponential (ℝ: `Real.exp`; Float: libm `exp`). -/
class HasExp (α : Type) where
  exp : α → α

noncomputable instance : HasExp ℝ := ⟨Real.exp⟩
instance : HasExp Float := ⟨Float.exp⟩

@[simp] lemma HasExp.exp_real (x : ℝ) : HasExp.exp x = Real.exp x := rfl

section Generic
variable {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α] [OfNat α 0] [OfNat α 1] [OfNat α 2]
  [OfNat α 4] [Transc α] [HasExp α]

/-! ### Conduction update coefficients (`update_coeffs`) -/

/-- `b = σ · (dt/2)`. -/
def bOf (σ dt : α) : α := σ * ((1 / 2) * dt)
/-- `Ca = mask · (1 − b)/(1 + b)`. -/
def caOf (mask σ dt : α) : α := mask * ((1 - bOf σ dt) / (1 + bOf σ dt))
/-- `Cb = mask · dt/(1 + b)`. -/
def cbOf (mask σ dt : α) : α := mask * (dt / (1 + bOf σ dt))
/-- With relative permittivity `ε` (grey-cell dielectric): `Ca = mask · (ε − b)/(ε + b)`. -/
def caOfE (mask σ dt ε : α) : α := mask * ((ε - bOf σ dt) / (ε + bOf σ dt))
/-- `Cb = mask · dt/(ε + b)`. -/
def cbOfE (mask σ dt ε : α) : α := mask * (dt / (ε + bOf σ dt))

/-! ### Grid fields, padding, curls (`curl_E`, `curl_H`) -/

/-- Zero-padded accessor: position `m ∈ 0..n+1` of the padded array `[0, a₀, …, a_{n-1}, 0]`. -/
def pad (n : ℕ) (a : ℕ → α) (m : ℕ) : α := if m = 0 then 0 else if n < m then 0 else a (m - 1)

/-- Backward difference with zero padding, `k = 0..n`: `a_k − a_{k−1}` (`_dpad`). -/
def dpad (n : ℕ) (a : ℕ → α) (k : ℕ) : α := pad n a (k + 1) - pad n a k

/-- A Yee state on an `nx × ny × nz` box: E on edges, H on faces (index functions). -/
structure Fields (α : Type) where
  Ex : ℕ → ℕ → ℕ → α
  Ey : ℕ → ℕ → ℕ → α
  Ez : ℕ → ℕ → ℕ → α
  Hx : ℕ → ℕ → ℕ → α
  Hy : ℕ → ℕ → ℕ → α
  Hz : ℕ → ℕ → ℕ → α

/-- `CE`: forward-difference curl of the edge field (on faces). -/
def cEx (Ey Ez : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α := (Ez i (j + 1) k - Ez i j k) - (Ey i j (k + 1) - Ey i j k)
def cEy (Ex Ez : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α := (Ex i j (k + 1) - Ex i j k) - (Ez (i + 1) j k - Ez i j k)
def cEz (Ex Ey : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α := (Ey (i + 1) j k - Ey i j k) - (Ex i (j + 1) k - Ex i j k)

/-- `CH`: zero-padded backward-difference curl of the face field (on edges). -/
def cHx (ny nz : ℕ) (Hy Hz : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α :=
  dpad ny (fun j => Hz i j k) j - dpad nz (fun k => Hy i j k) k
def cHy (nx nz : ℕ) (Hx Hz : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α :=
  dpad nz (fun k => Hx i j k) k - dpad nx (fun i => Hz i j k) i
def cHz (nx ny : ℕ) (Hx Hy : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α :=
  dpad nx (fun i => Hy i j k) i - dpad ny (fun j => Hx i j k) j

/-- Coefficients of one Yee step. `src` is the Norton source pattern on Ez edges, `vs` the waveform value. -/
structure Coeffs (α : Type) where
  nx : ℕ
  ny : ℕ
  nz : ℕ
  dt : α
  CaX : ℕ → ℕ → ℕ → α
  CaY : ℕ → ℕ → ℕ → α
  CaZ : ℕ → ℕ → ℕ → α
  CbX : ℕ → ℕ → ℕ → α
  CbY : ℕ → ℕ → ℕ → α
  CbZ : ℕ → ℕ → ℕ → α
  src : ℕ → ℕ → ℕ → α
  vs : α

/-- One Yee step (`fdtd.step`): H first (with the old E), then E (with the new H). -/
def step (K : Coeffs α) (S : Fields α) : Fields α :=
  let Hx := fun i j k => S.Hx i j k - K.dt * cEx S.Ey S.Ez i j k
  let Hy := fun i j k => S.Hy i j k - K.dt * cEy S.Ex S.Ez i j k
  let Hz := fun i j k => S.Hz i j k - K.dt * cEz S.Ex S.Ey i j k
  { Hx, Hy, Hz
    Ex := fun i j k => K.CaX i j k * S.Ex i j k + K.CbX i j k * cHx K.ny K.nz Hy Hz i j k
    Ey := fun i j k => K.CaY i j k * S.Ey i j k + K.CbY i j k * cHy K.nx K.nz Hx Hz i j k
    Ez := fun i j k => K.CaZ i j k * S.Ez i j k +
      K.CbZ i j k * (cHz K.nx K.ny Hx Hy i j k - K.src i j k * K.vs) }

/-! ### Edge conductivity (`edge_sigma`) -/

/-- Cell array padded by one zero layer in two axes (`F.pad`): `p a b` is cell `(a-1, b-1)` or 0. -/
def pad2 (n1 n2 : ℕ) (s : ℕ → ℕ → α) (a b : ℕ) : α :=
  if a = 0 then 0 else if n1 < a then 0 else if b = 0 then 0 else if n2 < b then 0 else s (a - 1) (b - 1)

/-- Mean of the 4 cells around an edge, in the solver's summation order. -/
def mean4 (p : ℕ → ℕ → α) (a b : ℕ) : α := (1 / 4) * (((p a b + p (a + 1) b) + p a (b + 1)) + p (a + 1) (b + 1))

/-- x-edge `(i, j, k)`: cells `(i, j-1..j, k-1..k)`. -/
def sigX (ny nz : ℕ) (s : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α := mean4 (pad2 ny nz (fun a b => s i a b)) j k
/-- y-edge: cells `(i-1..i, j, k-1..k)` (x first, then z). -/
def sigY (nx nz : ℕ) (s : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α := mean4 (pad2 nx nz (fun a b => s a j b)) i k
/-- z-edge: cells `(i-1..i, j-1..j, k)`. -/
def sigZ (nx ny : ℕ) (s : ℕ → ℕ → ℕ → α) (i j k : ℕ) : α := mean4 (pad2 nx ny (fun a b => s a b k)) i j

/-! ### Running DFT and two-port network (`dft`, `network`) -/

/-- `Σ_{n ≤ N} V n · cos(w n dt)` (real part of the DFT). -/
def dftRe (V : ℕ → α) (w dt : α) (N : ℕ) : α := sumN (fun n => V n * Transc.cos (w * Transc.natCast n * dt)) (N + 1)
/-- `Σ_{n ≤ N} V n · (−sin(w n dt))` (imaginary part). -/
def dftIm (V : ℕ → α) (w dt : α) (N : ℕ) : α :=
  sumN (fun n => V n * -Transc.sin (w * Transc.natCast n * dt)) (N + 1)
/-- Half-step DFT of the source waveform, `Σ_{m < N} Vs m · e^{−j w (m+½) dt}`. -/
def dftHalfRe (Vs : ℕ → α) (w dt : α) (N : ℕ) : α :=
  sumN (fun m => Vs m * Transc.cos (w * (Transc.natCast m + 1 / 2) * dt)) N
def dftHalfIm (Vs : ℕ → α) (w dt : α) (N : ℕ) : α :=
  sumN (fun m => Vs m * -Transc.sin (w * (Transc.natCast m + 1 / 2) * dt)) N

/-- Complex numbers as pairs (real, imaginary). -/
abbrev Cx (α : Type) := α × α
def cmul (a b : Cx α) : Cx α := (a.1 * b.1 - a.2 * b.2, a.1 * b.2 + a.2 * b.1)
def csub (a b : Cx α) : Cx α := (a.1 - b.1, a.2 - b.2)
def cneg (a : Cx α) : Cx α := (-a.1, -a.2)
def cdiv (a b : Cx α) : Cx α :=
  ((a.1 * b.1 + a.2 * b.2) / (b.1 * b.1 + b.2 * b.2), (a.2 * b.1 - a.1 * b.2) / (b.1 * b.1 + b.2 * b.2))

/-- 2×2 complex inverse by the adjugate: `[[a, b], [c, d]]⁻¹ = [[d, −b], [−c, a]] / (ad − bc)`. -/
def cinv2 (a b c d : Cx α) : Cx α × Cx α × Cx α × Cx α :=
  let det := csub (cmul a d) (cmul b c)
  (cdiv d det, cdiv (cneg b) det, cdiv (cneg c) det, cdiv a det)

/-- Device admittance from the loaded transfer impedances `Z_L = Vhat/Ihat` (port resistors removed):
returns `(Y11, Y12, Y21, Y22)`. -/
def deviceY (z11 z12 z21 z22 : Cx α) (c sp1 sp2 : α) : Cx α × Cx α × Cx α × Cx α :=
  let Y := cinv2 z11 z12 z21 z22
  (csub Y.1 (c * sp1, 0), Y.2.1, Y.2.2.1, csub Y.2.2.2 (c * sp2, 0))

/-- Normalised series capacitance `Im(−Y21)/w̃`, `w̃ = 2 sin(w dt/2)/dt`. -/
def capN (y21 : Cx α) (w dt : α) : α := (-y21.2) / (2 * Transc.sin ((1 / 2) * w * dt) / dt)

/-! ### Design parameterisation (`filt`, `project`, `interp`) -/

/-- `tanh x = (e^{2x} − 1)/(e^{2x} + 1)`. -/
def tanhE (x : α) : α := (HasExp.exp (2 * x) - 1) / (HasExp.exp (2 * x) + 1)

/-- Threshold projection `(tanh βη + tanh β(x−η)) / (tanh βη + tanh β(1−η))`. -/
def proj (β η x : α) : α := (tanhE (β * η) + tanhE (β * (x - η))) / (tanhE (β * η) + tanhE (β * (1 - η)))

/-- Conductivity interpolation `σ_void + ρ (σ_floor e^{ρ L} − σ_void)`, `L = log(σ_metal/σ_floor)`. -/
def interp (svoid sfloor L ρ : α) : α := svoid + ρ * (sfloor * HasExp.exp (ρ * L) - svoid)

/-- Cone filter weight `max(r − |d|, 0)` (the caller passes only offsets with positive weight). -/
def coneW (r : α) (d2 : α) : α := r - Transc.sqrt d2

/-- Normalised weighted average `Σ wₖ xₖ / Σ wₖ`. -/
def wavg (w x : ℕ → α) (n : ℕ) : α := sumN (fun k => w k * x k) n / sumN w n

/-! ### Non-cubic cells, PEC sheets, CPML (`stable_dt`, `fit_factors`, `cpml_*`, `step_cpml`) -/

/-- `factor / √(1/dx² + 1/dy² + 1/dz²)` (`stable_dt`; Python `sum` starts from 0). -/
def stableDt (f sx sy sz : α) : α :=
  f / Transc.sqrt (((0 + 1 / (sx * sx)) + 1 / (sy * sy)) + 1 / (sz * sz))

/-- FIT material factor `A/L` of an edge along axis `a` (cell lengths `sa`, `sb`, `sc`): `sb·sc/sa`. -/
def fitFactor (sa sb sc : α) : α := sb * sc / sa

/-- CPML recursion coefficient `b = exp(−(σ + α) dt)`. -/
def cpmlB (σ a dt : α) : α := HasExp.exp (-(σ + a) * dt)
/-- CPML coefficient `c = σ/(σ + α) · (b − 1)`. -/
def cpmlC (σ a b : α) : α := σ / (σ + a) * (b - 1)
/-- Graded PML profile at relative depth `d`: `σ = σ_max dᵐ`. -/
def pmlSigma (smax d : α) (m : ℕ) : α := smax * npow d m
/-- CFS shift `α = α_max (1 − d)`. -/
def pmlAlpha (amax d : α) : α := amax * (1 - d)

/-- One CPML memory update `ψ' = b ψ + c D`. -/
def psiUpd (b c psi d : α) : α := b * psi + c * d

/-- The 12 CPML memory variables (one per spatial difference in the two curls). -/
structure Psi (α : Type) where
  hxy : ℕ → ℕ → ℕ → α
  hxz : ℕ → ℕ → ℕ → α
  hyz : ℕ → ℕ → ℕ → α
  hyx : ℕ → ℕ → ℕ → α
  hzx : ℕ → ℕ → ℕ → α
  hzy : ℕ → ℕ → ℕ → α
  exy : ℕ → ℕ → ℕ → α
  exz : ℕ → ℕ → ℕ → α
  eyz : ℕ → ℕ → ℕ → α
  eyx : ℕ → ℕ → ℕ → α
  ezx : ℕ → ℕ → ℕ → α
  ezy : ℕ → ℕ → ℕ → α

/-- 1-D CPML coefficient profiles: `bh*`, `ch*` at cell centres (used by H), `be*`, `ce*` at nodes (used by E). -/
structure Prof (α : Type) where
  bhx : ℕ → α
  bhy : ℕ → α
  bhz : ℕ → α
  chx : ℕ → α
  chy : ℕ → α
  chz : ℕ → α
  bex : ℕ → α
  bey : ℕ → α
  bez : ℕ → α
  cex : ℕ → α
  cey : ℕ → α
  cez : ℕ → α

/-- One Yee step with per-component H coefficients `D = dt/μ̃` and CPML (`fdtd.step_cpml`): every difference
`Δ` in the curls becomes `Δ + ψ'`, `ψ' = b ψ + c Δ`. Returns the new fields and memory variables. -/
def stepG (K : Coeffs α) (Dx Dy Dz : α) (B : Prof α) (S : Fields α) (Q : Psi α) : Fields α × Psi α :=
  let dzy := fun i j k => S.Ez i (j + 1) k - S.Ez i j k
  let dyz := fun i j k => S.Ey i j (k + 1) - S.Ey i j k
  let dxz := fun i j k => S.Ex i j (k + 1) - S.Ex i j k
  let dzx := fun i j k => S.Ez (i + 1) j k - S.Ez i j k
  let dyx := fun i j k => S.Ey (i + 1) j k - S.Ey i j k
  let dxy := fun i j k => S.Ex i (j + 1) k - S.Ex i j k
  let hxy := fun i j k => psiUpd (B.bhy j) (B.chy j) (Q.hxy i j k) (dzy i j k)
  let hxz := fun i j k => psiUpd (B.bhz k) (B.chz k) (Q.hxz i j k) (dyz i j k)
  let hyz := fun i j k => psiUpd (B.bhz k) (B.chz k) (Q.hyz i j k) (dxz i j k)
  let hyx := fun i j k => psiUpd (B.bhx i) (B.chx i) (Q.hyx i j k) (dzx i j k)
  let hzx := fun i j k => psiUpd (B.bhx i) (B.chx i) (Q.hzx i j k) (dyx i j k)
  let hzy := fun i j k => psiUpd (B.bhy j) (B.chy j) (Q.hzy i j k) (dxy i j k)
  let Hx := fun i j k => S.Hx i j k - Dx * ((dzy i j k + hxy i j k) - (dyz i j k + hxz i j k))
  let Hy := fun i j k => S.Hy i j k - Dy * ((dxz i j k + hyz i j k) - (dzx i j k + hyx i j k))
  let Hz := fun i j k => S.Hz i j k - Dz * ((dyx i j k + hzx i j k) - (dxy i j k + hzy i j k))
  let ezy' := fun i j k => dpad K.ny (fun j => Hz i j k) j
  let eyz' := fun i j k => dpad K.nz (fun k => Hy i j k) k
  let exz' := fun i j k => dpad K.nz (fun k => Hx i j k) k
  let ezx' := fun i j k => dpad K.nx (fun i => Hz i j k) i
  let eyx' := fun i j k => dpad K.nx (fun i => Hy i j k) i
  let exy' := fun i j k => dpad K.ny (fun j => Hx i j k) j
  let exy := fun i j k => psiUpd (B.bey j) (B.cey j) (Q.exy i j k) (ezy' i j k)
  let exz := fun i j k => psiUpd (B.bez k) (B.cez k) (Q.exz i j k) (eyz' i j k)
  let eyz := fun i j k => psiUpd (B.bez k) (B.cez k) (Q.eyz i j k) (exz' i j k)
  let eyx := fun i j k => psiUpd (B.bex i) (B.cex i) (Q.eyx i j k) (ezx' i j k)
  let ezx := fun i j k => psiUpd (B.bex i) (B.cex i) (Q.ezx i j k) (eyx' i j k)
  let ezy := fun i j k => psiUpd (B.bey j) (B.cey j) (Q.ezy i j k) (exy' i j k)
  ({ Hx, Hy, Hz
     Ex := fun i j k => K.CaX i j k * S.Ex i j k +
       K.CbX i j k * ((ezy' i j k + exy i j k) - (eyz' i j k + exz i j k))
     Ey := fun i j k => K.CaY i j k * S.Ey i j k +
       K.CbY i j k * ((exz' i j k + eyz i j k) - (ezx' i j k + eyx i j k))
     Ez := fun i j k => K.CaZ i j k * S.Ez i j k +
       K.CbZ i j k * (((eyx' i j k + ezx i j k) - (exy' i j k + ezy i j k)) - K.src i j k * K.vs) },
   { hxy, hxz, hyz, hyx, hzx, hzy, exy, exz, eyz, eyx, ezx, ezy })

end Generic

open Finset

/-! ## Conduction update -/

theorem cn_update (σ dt e0 g : ℝ) (hb : 1 + σ * ((1 / 2) * dt) ≠ 0) :
    let e1 := caOf 1 σ dt * e0 + cbOf 1 σ dt * g
    e1 - e0 = dt * (g - σ * ((e0 + e1) / 2)) := by
  intro e1
  have key : e1 * (1 + σ * ((1 / 2) * dt)) = (1 - σ * ((1 / 2) * dt)) * e0 + dt * g := by
    have h2 : (2 + σ * dt) ≠ 0 := by intro h; apply hb; linarith
    simp only [e1, caOf, cbOf, bOf, one_mul]
    field_simp
  linear_combination key

/-- With permittivity: the update `E' = Ca E + Cb g` is the Crank–Nicolson discretisation of
`ε ∂ₜE = g − σE`. -/
theorem cn_update_eps (σ dt ε e0 g : ℝ) (hb : ε + σ * ((1 / 2) * dt) ≠ 0) :
    let e1 := caOfE 1 σ dt ε * e0 + cbOfE 1 σ dt ε * g
    ε * (e1 - e0) = dt * (g - σ * ((e0 + e1) / 2)) := by
  intro e1
  have key : e1 * (ε + σ * ((1 / 2) * dt)) = (ε - σ * ((1 / 2) * dt)) * e0 + dt * g := by
    have h2 : (ε * 2 + σ * dt) ≠ 0 := by intro h; apply hb; linarith
    simp only [e1, caOfE, cbOfE, bOf, one_mul]
    field_simp
  linear_combination key

/-- For `ε > 0`, `σ ≥ 0` the permittivity update is non-amplifying, and `ε = 1` is the vacuum update. -/
theorem caE_abs_le_one (σ dt ε : ℝ) (hσ : 0 ≤ σ) (hdt : 0 ≤ dt) (hε : 0 < ε) : |caOfE 1 σ dt ε| ≤ 1 := by
  simp only [caOfE, bOf, one_mul]
  have hb : 0 ≤ σ * (1 / 2 * dt) := by positivity
  rw [abs_div, abs_of_pos (by linarith : (0:ℝ) < ε + σ * (1 / 2 * dt)), div_le_one (by linarith)]
  rw [abs_le]; constructor <;> linarith

theorem caE_one (mask σ dt : ℝ) : caOfE mask σ dt 1 = caOf mask σ dt ∧ cbOfE mask σ dt 1 = cbOf mask σ dt := by
  simp [caOfE, cbOfE, caOf, cbOf]

theorem cb_pos (σ dt : ℝ) (hσ : 0 ≤ σ) (hdt : 0 < dt) : 0 < cbOf 1 σ dt := by
  simp only [cbOf, bOf, one_mul]
  exact div_pos hdt (by positivity)

theorem ca_abs_le_one (σ dt : ℝ) (hσ : 0 ≤ σ) (hdt : 0 ≤ dt) : |caOf 1 σ dt| ≤ 1 := by
  simp only [caOf, bOf, one_mul]
  have hb : 0 ≤ σ * (1 / 2 * dt) := by positivity
  rw [abs_div, abs_of_pos (by linarith : (0:ℝ) < 1 + σ * (1 / 2 * dt)), div_le_one (by linarith)]
  rw [abs_le]; constructor <;> linarith

theorem ca_hasDerivAt (σ dt : ℝ) (hb : 1 + σ * ((1 / 2) * dt) ≠ 0) :
    HasDerivAt (fun s => caOf 1 s dt) (-dt / (1 + σ * ((1 / 2) * dt)) ^ 2) σ := by
  have h1 : HasDerivAt (fun s : ℝ => 1 - s * ((1 / 2) * dt)) (-(1 * ((1 / 2) * dt))) σ :=
    ((hasDerivAt_id σ).mul_const _).const_sub 1
  have h2 : HasDerivAt (fun s : ℝ => 1 + s * ((1 / 2) * dt)) (1 * ((1 / 2) * dt)) σ :=
    ((hasDerivAt_id σ).mul_const _).const_add 1
  have h := h1.div h2 hb
  simp only [caOf, bOf, one_mul]
  convert h using 1
  field_simp
  ring

theorem cb_hasDerivAt (σ dt : ℝ) (hb : 1 + σ * ((1 / 2) * dt) ≠ 0) :
    HasDerivAt (fun s => cbOf 1 s dt) (-(dt * ((1 / 2) * dt)) / (1 + σ * ((1 / 2) * dt)) ^ 2) σ := by
  have h2 : HasDerivAt (fun s : ℝ => 1 + s * ((1 / 2) * dt)) (1 * ((1 / 2) * dt)) σ :=
    ((hasDerivAt_id σ).mul_const _).const_add 1
  have h := (hasDerivAt_const σ dt).div h2 hb
  simp only [cbOf, bOf, one_mul]
  convert h using 1
  ring

/-! ## Summation by parts and the adjoint curl -/

lemma pad_succ {n k : ℕ} (g : ℕ → ℝ) (hk : k < n) : pad n g (k + 1) = g k := by
  simp [pad, show ¬ n < k + 1 by omega]

theorem sbp_dpad (n : ℕ) (f g : ℕ → ℝ) :
    ∑ k ∈ range n, g k * (f (k + 1) - f k) = -∑ k ∈ range (n + 1), f k * dpad n g k := by
  simp only [dpad, mul_sub, sum_sub_distrib]
  rw [sum_range_succ (fun k => f k * pad n g (k + 1)), sum_range_succ' (fun k => f k * pad n g k)]
  have e0 : pad n g 0 = 0 := by simp [pad]
  have en : pad n g (n + 1) = 0 := by simp [pad]
  rw [e0, en, mul_zero, mul_zero, add_zero, add_zero]
  have a1 : ∑ k ∈ range n, f k * pad n g (k + 1) = ∑ k ∈ range n, g k * f k :=
    sum_congr rfl fun k hk => by rw [pad_succ g (mem_range.mp hk), mul_comm]
  have a2 : ∑ k ∈ range n, f (k + 1) * pad n g (k + 1) = ∑ k ∈ range n, g k * f (k + 1) :=
    sum_congr rfl fun k hk => by rw [pad_succ g (mem_range.mp hk), mul_comm]
  rw [a1, a2]
  ring

/-- Triple sum over a box `[0,a) × [0,b) × [0,c)`. -/
def box (a b c : ℕ) (F : ℕ → ℕ → ℕ → ℝ) : ℝ := ∑ i ∈ range a, ∑ j ∈ range b, ∑ k ∈ range c, F i j k

lemma box_sub (a b c : ℕ) (F G : ℕ → ℕ → ℕ → ℝ) :
    box a b c (fun i j k => F i j k - G i j k) = box a b c F - box a b c G := by
  simp only [box, sum_sub_distrib]

lemma sbp_z (a b n : ℕ) (f g : ℕ → ℕ → ℕ → ℝ) :
    box a b n (fun i j k => g i j k * (f i j (k + 1) - f i j k)) =
      -box a b (n + 1) (fun i j k => f i j k * dpad n (fun k => g i j k) k) := by
  unfold box
  rw [← sum_neg_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_neg_distrib]
  exact sum_congr rfl fun j _ => sbp_dpad n (f i j) (g i j)

lemma sbp_y (a n c : ℕ) (f g : ℕ → ℕ → ℕ → ℝ) :
    box a n c (fun i j k => g i j k * (f i (j + 1) k - f i j k)) =
      -box a (n + 1) c (fun i j k => f i j k * dpad n (fun j => g i j k) j) := by
  unfold box
  rw [← sum_neg_distrib]
  refine sum_congr rfl fun i _ => ?_
  calc ∑ j ∈ range n, ∑ k ∈ range c, g i j k * (f i (j + 1) k - f i j k)
      = ∑ k ∈ range c, ∑ j ∈ range n, g i j k * (f i (j + 1) k - f i j k) := sum_comm
    _ = ∑ k ∈ range c, -∑ j ∈ range (n + 1), f i j k * dpad n (fun j => g i j k) j :=
        sum_congr rfl fun k _ => sbp_dpad n (fun j => f i j k) (fun j => g i j k)
    _ = -∑ k ∈ range c, ∑ j ∈ range (n + 1), f i j k * dpad n (fun j => g i j k) j := by
        rw [sum_neg_distrib]
    _ = -∑ j ∈ range (n + 1), ∑ k ∈ range c, f i j k * dpad n (fun j => g i j k) j := by rw [sum_comm]

lemma sbp_x (n b c : ℕ) (f g : ℕ → ℕ → ℕ → ℝ) :
    box n b c (fun i j k => g i j k * (f (i + 1) j k - f i j k)) =
      -box (n + 1) b c (fun i j k => f i j k * dpad n (fun i => g i j k) i) := by
  unfold box
  calc ∑ i ∈ range n, ∑ j ∈ range b, ∑ k ∈ range c, g i j k * (f (i + 1) j k - f i j k)
      = ∑ j ∈ range b, ∑ k ∈ range c, ∑ i ∈ range n, g i j k * (f (i + 1) j k - f i j k) := by
        rw [sum_comm]; exact sum_congr rfl fun j _ => sum_comm
    _ = ∑ j ∈ range b, ∑ k ∈ range c, -∑ i ∈ range (n + 1), f i j k * dpad n (fun i => g i j k) i :=
        sum_congr rfl fun j _ => sum_congr rfl fun k _ => sbp_dpad n (fun i => f i j k) (fun i => g i j k)
    _ = -∑ j ∈ range b, ∑ k ∈ range c, ∑ i ∈ range (n + 1), f i j k * dpad n (fun i => g i j k) i := by
        simp only [sum_neg_distrib]
    _ = -∑ i ∈ range (n + 1), ∑ j ∈ range b, ∑ k ∈ range c, f i j k * dpad n (fun i => g i j k) i := by
        congr 1; symm; rw [sum_comm]; exact sum_congr rfl fun j _ => sum_comm

/-- Euclidean inner product of two edge fields (each component over its own index box). -/
def innerE (nx ny nz : ℕ) (Ex Ey Ez Fx Fy Fz : ℕ → ℕ → ℕ → ℝ) : ℝ :=
  box nx (ny + 1) (nz + 1) (fun i j k => Ex i j k * Fx i j k) +
  box (nx + 1) ny (nz + 1) (fun i j k => Ey i j k * Fy i j k) +
  box (nx + 1) (ny + 1) nz (fun i j k => Ez i j k * Fz i j k)

/-- Euclidean inner product of two face fields. -/
def innerH (nx ny nz : ℕ) (Hx Hy Hz Gx Gy Gz : ℕ → ℕ → ℕ → ℝ) : ℝ :=
  box (nx + 1) ny nz (fun i j k => Hx i j k * Gx i j k) +
  box nx (ny + 1) nz (fun i j k => Hy i j k * Gy i j k) +
  box nx ny (nz + 1) (fun i j k => Hz i j k * Gz i j k)

/-- **`CH = CEᵀ`.** On the whole Yee grid of the PEC box, the zero-padded backward-difference curl used
for the E update is exactly the transpose of the forward-difference curl used for the H update. -/
theorem curl_adjoint (nx ny nz : ℕ) (Ex Ey Ez Hx Hy Hz : ℕ → ℕ → ℕ → ℝ) :
    innerH nx ny nz Hx Hy Hz (cEx Ey Ez) (cEy Ex Ez) (cEz Ex Ey) =
      innerE nx ny nz Ex Ey Ez (cHx ny nz Hy Hz) (cHy nx nz Hx Hz) (cHz nx ny Hx Hy) := by
  have e1 : (fun i j k => Hx i j k * cEx Ey Ez i j k) = fun i j k =>
      Hx i j k * (Ez i (j + 1) k - Ez i j k) - Hx i j k * (Ey i j (k + 1) - Ey i j k) := by
    funext i j k; simp only [cEx]; ring
  have e2 : (fun i j k => Hy i j k * cEy Ex Ez i j k) = fun i j k =>
      Hy i j k * (Ex i j (k + 1) - Ex i j k) - Hy i j k * (Ez (i + 1) j k - Ez i j k) := by
    funext i j k; simp only [cEy]; ring
  have e3 : (fun i j k => Hz i j k * cEz Ex Ey i j k) = fun i j k =>
      Hz i j k * (Ey (i + 1) j k - Ey i j k) - Hz i j k * (Ex i (j + 1) k - Ex i j k) := by
    funext i j k; simp only [cEz]; ring
  have f1 : (fun i j k => Ex i j k * cHx ny nz Hy Hz i j k) = fun i j k =>
      Ex i j k * dpad ny (fun j => Hz i j k) j - Ex i j k * dpad nz (fun k => Hy i j k) k := by
    funext i j k; simp only [cHx]; ring
  have f2 : (fun i j k => Ey i j k * cHy nx nz Hx Hz i j k) = fun i j k =>
      Ey i j k * dpad nz (fun k => Hx i j k) k - Ey i j k * dpad nx (fun i => Hz i j k) i := by
    funext i j k; simp only [cHy]; ring
  have f3 : (fun i j k => Ez i j k * cHz nx ny Hx Hy i j k) = fun i j k =>
      Ez i j k * dpad nx (fun i => Hy i j k) i - Ez i j k * dpad ny (fun j => Hx i j k) j := by
    funext i j k; simp only [cHz]; ring
  simp only [innerH, innerE]
  rw [e1, e2, e3, f1, f2, f3, box_sub, box_sub, box_sub, box_sub, box_sub, box_sub,
    sbp_y (nx + 1) ny nz Ez Hx, sbp_z (nx + 1) ny nz Ey Hx, sbp_z nx (ny + 1) nz Ex Hy,
    sbp_x nx (ny + 1) nz Ez Hy, sbp_x nx ny (nz + 1) Ey Hz, sbp_y nx ny (nz + 1) Ex Hz]
  ring



open Matrix Filter Topology

section Recip
variable {n : Type*} [Fintype n] [DecidableEq n]

theorem inv_symm_of_symm {K : Type*} [Field K] (A : Matrix n n K) (h : Aᵀ = A) : (A⁻¹)ᵀ = A⁻¹ := by
  rw [transpose_nonsing_inv, h]

omit [Fintype n] in
/-- The z-domain operator `s·1 + c·diag σ + k·CᵀC` is (complex) symmetric. -/
theorem fdfd_symm {K : Type*} [CommRing K] {m : Type*} [Fintype m] (s c k : K) (σ : n → K)
    (C : Matrix m n K) : (s • (1 : Matrix n n K) + c • diagonal σ + k • (Cᵀ * C))ᵀ =
      s • (1 : Matrix n n K) + c • diagonal σ + k • (Cᵀ * C) := by
  simp [transpose_add, transpose_smul, transpose_mul]

lemma mul_single_mul_apply {K : Type*} [Field K] (X Y : Matrix n n K) (e i j : n) (c : K) :
    (X * single e e c * Y) i j = X i e * c * Y e j := by
  rw [Matrix.mul_apply, Finset.sum_eq_single e]
  · rw [mul_single_apply_same]
  · intro b _ hb; rw [mul_single_apply_of_ne _ _ _ _ _ hb, zero_mul]
  · intro h; exact absurd (Finset.mem_univ e) h

/-- **Resolvent (secant) identity**: `B⁻¹ − A⁻¹ = −B⁻¹ (B − A) A⁻¹` for invertible `A`, `B`. -/
theorem resolvent {K : Type*} [Field K] (A B : Matrix n n K) (hA : IsUnit A.det) (hB : IsUnit B.det) :
    B⁻¹ - A⁻¹ = -(B⁻¹ * (B - A) * A⁻¹) := by
  rw [Matrix.mul_sub, Matrix.sub_mul, nonsing_inv_mul _ hB, Matrix.one_mul, Matrix.mul_assoc,
    mul_nonsing_inv _ hA, Matrix.mul_one]
  abel

/-- Entry form for a one-edge change `δσ` of the conductivity (`∂M/∂σₑ = c·Eₑₑ`): exact, no linearisation. -/
theorem resolvent_entry {K : Type*} [Field K] (A : Matrix n n K) (e i j : n) (c t : K)
    (hA : IsUnit A.det) (hB : IsUnit (A + t • single e e c).det) :
    (A + t • single e e c)⁻¹ i j - A⁻¹ i j = -(t * ((A + t • single e e c)⁻¹ i e * c * A⁻¹ e j)) := by
  set B := A + t • single e e c with hBdef
  have hBA : B - A = t • single e e c := by rw [hBdef]; abel
  have h := resolvent A B hA hB
  rw [hBA, Matrix.mul_smul, Matrix.smul_mul] at h
  have h2 := congrFun (congrFun h i) j
  simp only [Matrix.sub_apply, Matrix.neg_apply, Matrix.smul_apply, smul_eq_mul] at h2
  rw [h2, mul_single_mul_apply]

/-- **Reciprocity gradient.** For the symmetric z-domain operator `M`, the derivative of the port-to-port
transfer impedance `(M⁻¹)ᵢⱼ` with respect to the conductivity of edge `e` is `−c (M⁻¹)ₑᵢ (M⁻¹)ₑⱼ`: the
product of the fields excited at ports `i` and `j` (no separate adjoint solve). -/
theorem inv_entry_hasDerivAt (A : Matrix n n ℂ) (hA : IsUnit A.det) (hsym : Aᵀ = A) (e i j : n) (c : ℂ) :
    HasDerivAt (fun t : ℂ => (A + t • single e e c)⁻¹ i j) (-(c * (A⁻¹ e i * A⁻¹ e j))) 0 := by
  obtain ⟨a, ha⟩ : ∃ a, a = A⁻¹ := ⟨_, rfl⟩
  rw [← ha]
  -- explicit Sherman-Morrison form near t = 0
  let g : ℂ → ℂ := fun t => a i j - t * (a i e * c * a e j) / (1 + t * (c * a e e))
  have hden : ∀ᶠ t in 𝓝 (0 : ℂ), 1 + t * (c * a e e) ≠ 0 := by
    have hc : Continuous fun t : ℂ => 1 + t * (c * a e e) := continuous_const.add (continuous_id.mul continuous_const)
    exact hc.continuousAt.eventually_ne (by simp)
  have hdet : ∀ᶠ t in 𝓝 (0 : ℂ), (A + t • single e e c).det ≠ 0 := by
    have hc : Continuous fun t : ℂ => (A + t • single e e c).det :=
      Continuous.matrix_det (continuous_const.add (continuous_id.smul continuous_const))
    exact hc.continuousAt.eventually_ne (by simpa using hA.ne_zero)
  have heq : (fun t : ℂ => (A + t • single e e c)⁻¹ i j) =ᶠ[𝓝 0] g := by
    filter_upwards [hden, hdet] with t h1 h2
    have hB : IsUnit (A + t • single e e c).det := isUnit_iff_ne_zero.mpr h2
    have r1 := resolvent_entry A e i j c t hA hB
    have r2 := resolvent_entry A e i e c t hA hB
    rw [← ha] at r1 r2
    set b := (A + t • single e e c)⁻¹
    have hbe : b i e = a i e / (1 + t * (c * a e e)) := by
      rw [eq_div_iff h1]; linear_combination r2
    have hbj : b i j = a i j - t * (b i e * c * a e j) := by linear_combination r1
    simp only [g]
    rw [hbj, hbe]
    field_simp
  have hg : HasDerivAt g (-(a i e * c * a e j)) 0 := by
    have h1 : HasDerivAt (fun t : ℂ => t * (a i e * c * a e j)) (1 * (a i e * c * a e j)) 0 :=
      (hasDerivAt_id 0).mul_const _
    have h2 : HasDerivAt (fun t : ℂ => 1 + t * (c * a e e)) (1 * (c * a e e)) 0 :=
      ((hasDerivAt_id 0).mul_const _).const_add 1
    have h3 := (h1.div h2 (by simp)).const_sub (a i j)
    convert h3 using 1
    simp
  have hsa : a i e = a e i := by
    have := congrFun (congrFun (inv_symm_of_symm A hsym) e) i
    rw [ha]; simpa using this
  rw [hsa] at hg
  convert hg.congr_of_eventuallyEq heq using 1
  ring
end Recip

section Energy
variable {VE VH : Type*} [NormedAddCommGroup VE] [InnerProductSpace ℝ VE]
  [NormedAddCommGroup VH] [InnerProductSpace ℝ VH]

local notation "⟪" x ", " y "⟫" => @inner ℝ _ _ x y

/-- Discrete electromagnetic energy at step `n`: `½‖Eⁿ‖² + ½⟨H^{n−½}, H^{n+½}⟩`. -/
noncomputable def energy (E : VE) (Hm Hp : VH) : ℝ := (1 / 2) * ‖E‖ ^ 2 + (1 / 2) * ⟪Hm, Hp⟫

/-- **Discrete Poynting theorem.** For the leapfrog H update and the Crank–Nicolson E update
`E¹ − E⁰ = dt (CH H^{½} − S Ē − J)`, `Ē = (E⁰ + E¹)/2`, with `CH = CEᵀ`, the energy changes exactly by the
Joule loss and the source work: `W¹ − W⁰ = −dt (⟨SĒ, Ē⟩ + ⟨J, Ē⟩)`. -/
theorem energy_identity (CE : VE →ₗ[ℝ] VH) (CH : VH →ₗ[ℝ] VE) (hadj : ∀ e h, ⟪CE e, h⟫ = ⟪e, CH h⟫)
    (S : VE →ₗ[ℝ] VE) (dt : ℝ) (E0 E1 J : VE) (H0 H1 H2 : VH)
    (hH1 : H1 = H0 - dt • CE E0) (hH2 : H2 = H1 - dt • CE E1)
    (hE : E1 - E0 = dt • (CH H1 - S ((1 / 2 : ℝ) • (E0 + E1)) - J)) :
    energy E1 H1 H2 - energy E0 H0 H1 =
      -dt * (⟪S ((1 / 2 : ℝ) • (E0 + E1)), (1 / 2 : ℝ) • (E0 + E1)⟫ + ⟪J, (1 / 2 : ℝ) • (E0 + E1)⟫) := by
  set Eb := (1 / 2 : ℝ) • (E0 + E1)
  have hn : ‖E1‖ ^ 2 - ‖E0‖ ^ 2 = 2 * ⟪E1 - E0, Eb⟫ := by
    simp only [Eb, inner_smul_right, inner_sub_left, inner_add_right, real_inner_self_eq_norm_sq,
      real_inner_comm E0 E1]
    ring
  have hc : 2 * dt * ⟪CH H1, Eb⟫ = ⟪H0 - H2, H1⟫ := by
    have : H0 - H2 = dt • CE E0 + dt • CE E1 := by rw [hH2, hH1]; abel
    rw [this, real_inner_comm, ← hadj]
    simp only [Eb, map_smul, map_add, inner_smul_left, inner_add_left, inner_smul_left, RCLike.conj_to_real]
    ring
  have hE' : ⟪E1 - E0, Eb⟫ = dt * (⟪CH H1, Eb⟫ - ⟪S Eb, Eb⟫ - ⟪J, Eb⟫) := by
    rw [hE, inner_smul_left, inner_sub_left, inner_sub_left, RCLike.conj_to_real]
  have hsym : ⟪H0 - H2, H1⟫ = ⟪H0, H1⟫ - ⟪H1, H2⟫ := by
    rw [inner_sub_left, real_inner_comm H2 H1]
  simp only [energy]
  nlinarith [hn, hc, hE', hsym]

/-- Under the CFL condition `dt ‖CE‖ < 2` the discrete energy controls the fields:
`W ≥ ½ (1 − dt L/2) (‖E‖² + ‖H^{n−½}‖²)` whenever `‖CE e‖ ≤ L ‖e‖`. -/
theorem energy_lower_bound (CE : VE →ₗ[ℝ] VH) (L dt : ℝ) (hL : ∀ e, ‖CE e‖ ≤ L * ‖e‖) (hdt : 0 ≤ dt)
    (hL0 : 0 ≤ L) (E : VE) (Hm : VH) :
    (1 / 2) * (1 - dt * L / 2) * (‖E‖ ^ 2 + ‖Hm‖ ^ 2) ≤ energy E Hm (Hm - dt • CE E) := by
  have hcs : ⟪Hm, CE E⟫ ≤ ‖Hm‖ * (L * ‖E‖) :=
    (real_inner_le_norm Hm (CE E)).trans (mul_le_mul_of_nonneg_left (hL E) (norm_nonneg _))
  have hi : ⟪Hm, Hm - dt • CE E⟫ = ‖Hm‖ ^ 2 - dt * ⟪Hm, CE E⟫ := by
    rw [inner_sub_right, inner_smul_right, real_inner_self_eq_norm_sq]
  have amgm : ‖Hm‖ * ‖E‖ ≤ (‖Hm‖ ^ 2 + ‖E‖ ^ 2) / 2 := by nlinarith [sq_nonneg (‖Hm‖ - ‖E‖)]
  simp only [energy, hi]
  have h1 : dt * ⟪Hm, CE E⟫ ≤ dt * L * (‖Hm‖ * ‖E‖) := by nlinarith [mul_le_mul_of_nonneg_left hcs hdt]
  have h2 : dt * L * (‖Hm‖ * ‖E‖) ≤ dt * L * ((‖Hm‖ ^ 2 + ‖E‖ ^ 2) / 2) :=
    mul_le_mul_of_nonneg_left amgm (mul_nonneg hdt hL0)
  nlinarith [h1, h2]

/-- **Stability.** Without sources and with non-negative conductivity (`⟨S e, e⟩ ≥ 0`), every state of the
time loop stays bounded by the initial energy when `dt L < 2`. -/
theorem energy_bounded (CE : VE →ₗ[ℝ] VH) (CH : VH →ₗ[ℝ] VE) (hadj : ∀ e h, ⟪CE e, h⟫ = ⟪e, CH h⟫)
    (S : VE →ₗ[ℝ] VE) (hS : ∀ e, 0 ≤ ⟪S e, e⟫) (L dt : ℝ) (hL : ∀ e, ‖CE e‖ ≤ L * ‖e‖) (hdt : 0 ≤ dt)
    (hL0 : 0 ≤ L) (E : ℕ → VE) (H : ℕ → VH)
    (hH : ∀ n, H (n + 1) = H n - dt • CE (E n))
    (hE : ∀ n, E (n + 1) - E n = dt • (CH (H (n + 1)) - S ((1 / 2 : ℝ) • (E n + E (n + 1))))) :
    ∀ n, (1 / 2) * (1 - dt * L / 2) * (‖E n‖ ^ 2 + ‖H n‖ ^ 2) ≤ energy (E 0) (H 0) (H 1) := by
  have mono : ∀ n, energy (E (n + 1)) (H (n + 1)) (H (n + 2)) ≤ energy (E n) (H n) (H (n + 1)) := by
    intro n
    have h := energy_identity CE CH hadj S dt (E n) (E (n + 1)) 0 (H n) (H (n + 1)) (H (n + 2))
      (hH n) (hH (n + 1)) (by rw [hE n, sub_zero])
    have := hS ((1 / 2 : ℝ) • (E n + E (n + 1)))
    simp only [inner_zero_left, add_zero] at h
    nlinarith
  have dec : ∀ n, energy (E n) (H n) (H (n + 1)) ≤ energy (E 0) (H 0) (H 1) := by
    intro n; induction n with
    | zero => exact le_rfl
    | succ k ih => exact (mono k).trans ih
  intro n
  have lb := energy_lower_bound CE L dt hL hdt hL0 (E n) (H n)
  rw [← hH n] at lb
  exact lb.trans (dec n)
/-- Energy with material operators (dielectrics `Mε`, non-cubic cells `Mε`, `Mμ`): `½⟨MεE, E⟩ + ½⟨MμH⁻, H⁺⟩`. -/
noncomputable def energyM (Me : VE →ₗ[ℝ] VE) (Mm : VH →ₗ[ℝ] VH) (E : VE) (Hm Hp : VH) : ℝ :=
  (1 / 2) * ⟪Me E, E⟫ + (1 / 2) * ⟪Mm Hm, Hp⟫

/-- **Discrete Poynting theorem with permittivity and non-cubic cells.** For symmetric material operators
`Mε` (edge permittivities `ε̃ = ε A/L`) and `Mμ` (face factors), the update `Mμ (H¹ − H⁰) = −dt CE E⁰`,
`Mε (E¹ − E⁰) = dt (CH H¹ − S Ē − J)` changes the energy exactly by the Joule loss and the source work. -/
theorem energy_identity_eps (CE : VE →ₗ[ℝ] VH) (CH : VH →ₗ[ℝ] VE) (hadj : ∀ e h, ⟪CE e, h⟫ = ⟪e, CH h⟫)
    (Me : VE →ₗ[ℝ] VE) (Mm : VH →ₗ[ℝ] VH) (hMe : ∀ x y, ⟪Me x, y⟫ = ⟪x, Me y⟫)
    (hMm : ∀ x y, ⟪Mm x, y⟫ = ⟪x, Mm y⟫)
    (S : VE →ₗ[ℝ] VE) (dt : ℝ) (E0 E1 J : VE) (H0 H1 H2 : VH)
    (hH1 : Mm (H1 - H0) = -(dt • CE E0)) (hH2 : Mm (H2 - H1) = -(dt • CE E1))
    (hE : Me (E1 - E0) = dt • (CH H1 - S ((1 / 2 : ℝ) • (E0 + E1)) - J)) :
    energyM Me Mm E1 H1 H2 - energyM Me Mm E0 H0 H1 =
      -dt * (⟪S ((1 / 2 : ℝ) • (E0 + E1)), (1 / 2 : ℝ) • (E0 + E1)⟫ + ⟪J, (1 / 2 : ℝ) • (E0 + E1)⟫) := by
  set Eb := (1 / 2 : ℝ) • (E0 + E1)
  have hn : ⟪Me E1, E1⟫ - ⟪Me E0, E0⟫ = 2 * ⟪Me (E1 - E0), Eb⟫ := by
    have h01 : ⟪Me E1, E0⟫ = ⟪Me E0, E1⟫ := by rw [hMe, real_inner_comm]
    simp only [Eb, map_sub, inner_smul_right, inner_sub_left, inner_add_right]
    rw [h01]; ring
  have hc : ⟪Mm H0, H1⟫ - ⟪Mm H1, H2⟫ = 2 * dt * ⟪CH H1, Eb⟫ := by
    have e1 : ⟪Mm H0, H1⟫ - ⟪Mm H1, H2⟫ = ⟪Mm (H0 - H1), H1⟫ - ⟪Mm (H2 - H1), H1⟫ := by
      have : ⟪Mm H1, H2⟫ = ⟪Mm H2, H1⟫ := by rw [hMm, real_inner_comm]
      simp only [map_sub, inner_sub_left]; rw [this]; ring
    have hH1' : Mm (H0 - H1) = dt • CE E0 := by
      rw [← neg_sub, map_neg, hH1, neg_neg]
    rw [e1, hH1', hH2, inner_neg_left, inner_smul_left, inner_smul_left, hadj, hadj]
    simp only [Eb, inner_smul_right, RCLike.conj_to_real, real_inner_comm (CH H1), inner_add_right]
    ring
  have hE' : ⟪Me (E1 - E0), Eb⟫ = dt * (⟪CH H1, Eb⟫ - ⟪S Eb, Eb⟫ - ⟪J, Eb⟫) := by
    rw [hE, inner_smul_left, inner_sub_left, inner_sub_left, RCLike.conj_to_real]
  simp only [energyM]
  nlinarith [hn, hc, hE']
end Energy

section DFT
variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

/-- Running DFT `X_N = Σ_{n ≤ N} wⁿ xₙ`. -/
def dftSum (x : ℕ → M) (w : R) (N : ℕ) : M := ∑ n ∈ range (N + 1), w ^ n • x n

/-- **The running DFT solves the z-domain equations up to the final state.** For any linear time-invariant
recurrence `x_{n+1} = A xₙ + bₙ` from `x₀ = 0` (the whole FDTD state, `A` the step operator),
`Σ_{n<N} w^{n+1} bₙ = X_N − w A X_N + w^{N+1} A x_N`: the truncated DFT `X_N` satisfies
`(1 − wA) X = B` exactly up to a term proportional to the last state (→ 0 as the run decays). -/
theorem dft_recurrence (A : M →ₗ[R] M) (x b : ℕ → M) (w : R) (h0 : x 0 = 0)
    (hrec : ∀ n, x (n + 1) = A (x n) + b n) (N : ℕ) :
    ∑ n ∈ range N, w ^ (n + 1) • b n = dftSum x w N - w • A (dftSum x w N) + w ^ (N + 1) • A (x N) := by
  induction N with
  | zero => simp [dftSum, h0]
  | succ N ih =>
    rw [sum_range_succ, ih]
    have hb : b N = x (N + 1) - A (x N) := by rw [hrec N]; abel
    simp only [dftSum, sum_range_succ (n := N + 1), hb, map_add, map_smul, smul_sub, smul_add, smul_smul,
      ← pow_succ']
    abel
end DFT


/-! ## Discrete Gauss law -/

lemma pad_of {n m : ℕ} (g : ℕ → ℝ) (h1 : 1 ≤ m) (h2 : m ≤ n) : pad n g m = g (m - 1) := by
  simp [pad, show m ≠ 0 by omega, show ¬ n < m by omega]

/-- **`div (CH H) = 0`** at every interior node: the E update never creates charge in air
(`σ = 0`, no source), so Gauss's law is preserved exactly by the time stepping. -/
theorem div_curlH (nx ny nz : ℕ) (Hx Hy Hz : ℕ → ℕ → ℕ → ℝ) (i j k : ℕ)
    (hi : 1 ≤ i) (hi' : i < nx) (hj : 1 ≤ j) (hj' : j < ny) (hk : 1 ≤ k) (hk' : k < nz) :
    (cHx ny nz Hy Hz i j k - cHx ny nz Hy Hz (i - 1) j k) +
    (cHy nx nz Hx Hz i j k - cHy nx nz Hx Hz i (j - 1) k) +
    (cHz nx ny Hx Hy i j k - cHz nx ny Hx Hy i j (k - 1)) = 0 := by
  simp only [cHx, cHy, cHz, dpad]
  simp (disch := omega) only [pad_of, Nat.add_sub_cancel]
  ring

/-! ## Edge conductivity -/

theorem edgeSigma_nonneg (n1 n2 : ℕ) (s : ℕ → ℕ → ℝ) (hs : ∀ a b, 0 ≤ s a b) (a b : ℕ) :
    0 ≤ mean4 (pad2 n1 n2 s) a b := by
  have hp : ∀ a b, 0 ≤ pad2 n1 n2 s a b := by
    intro a b; unfold pad2; split_ifs <;> simp [hs]
  unfold mean4
  have := hp a b; have := hp (a + 1) b; have := hp a (b + 1); have := hp (a + 1) (b + 1)
  positivity

theorem edgeSigma_const (n1 n2 : ℕ) (σ : ℝ) (a b : ℕ) (ha : 1 ≤ a) (ha' : a < n1) (hb : 1 ≤ b)
    (hb' : b < n2) : mean4 (pad2 n1 n2 (fun _ _ => σ)) a b = σ := by
  simp only [mean4, pad2]
  simp [show a ≠ 0 by omega, show ¬ n1 < a by omega, show b ≠ 0 by omega, show ¬ n2 < b by omega,
    show ¬ n1 < a + 1 by omega, show ¬ n2 < b + 1 by omega]
  ring

/-! ## Design parameterisation -/

theorem tanhE_neg (x : ℝ) : tanhE (-x) = -tanhE x := by
  simp only [tanhE, HasExp.exp_real, mul_neg, Real.exp_neg]
  have h : 0 < Real.exp (2 * x) := Real.exp_pos _
  field_simp
  ring

theorem tanhE_pos (x : ℝ) (hx : 0 < x) : 0 < tanhE x := by
  simp only [tanhE, HasExp.exp_real]
  have h : 1 < Real.exp (2 * x) := by have := Real.add_one_lt_exp (x := 2 * x) (by linarith); linarith
  exact div_pos (by linarith) (by linarith)

/-- Void stays void: `proj β η 0 = 0`. -/
theorem proj_zero (β η : ℝ) : proj β η 0 = 0 := by
  simp only [proj, zero_sub, mul_neg, tanhE_neg, add_neg_cancel, zero_div]

/-- Solid stays solid: `proj β η 1 = 1` for `β > 0`, `0 < η < 1`. -/
theorem proj_one (β η : ℝ) (hβ : 0 < β) (hη : 0 < η) (hη' : η < 1) : proj β η 1 = 1 := by
  have h1 := tanhE_pos (β * η) (mul_pos hβ hη)
  have h2 := tanhE_pos (β * (1 - η)) (mul_pos hβ (by linarith))
  simp only [proj]
  exact div_self (by linarith)

theorem interp_void (svoid sfloor L : ℝ) : interp svoid sfloor L 0 = svoid := by
  simp [interp]

theorem interp_metal (svoid sfloor smax : ℝ) (hf : 0 < sfloor) (hm : 0 < smax) :
    interp svoid sfloor (Real.log (smax / sfloor)) 1 = smax := by
  simp only [interp, HasExp.exp_real, one_mul, Real.exp_log (div_pos hm hf)]
  field_simp
  ring

/-- The normalised filter reproduces a uniform design exactly. -/
theorem filter_const (w : ℕ → ℝ) (n : ℕ) (c : ℝ) (hw : sumN w n ≠ 0) : wavg w (fun _ => c) n = c := by
  simp only [wavg, sumN_eq_sum] at *
  rw [← Finset.sum_mul]
  field_simp

/-! ## Two-port network (`network`) -/

/-- Complex number of a pair. -/
def toC (a : Cx ℝ) : ℂ := ⟨a.1, a.2⟩

lemma toC_mul (a b : Cx ℝ) : toC (cmul a b) = toC a * toC b := by
  apply Complex.ext <;> simp [toC, cmul, Complex.mul_re, Complex.mul_im]

lemma toC_sub (a b : Cx ℝ) : toC (csub a b) = toC a - toC b := by
  apply Complex.ext <;> simp [toC, csub]

lemma toC_neg (a : Cx ℝ) : toC (cneg a) = -toC a := by
  apply Complex.ext <;> simp [toC, cneg]

lemma toC_div (a b : Cx ℝ) : toC (cdiv a b) = toC a / toC b := by
  apply Complex.ext <;> simp [toC, cdiv, Complex.div_re, Complex.div_im, Complex.normSq_apply] <;> ring

/-- The executed 2×2 inverse is the adjugate formula of the complex matrix. -/
theorem cinv2_eq (a b c d : Cx ℝ) :
    let D := toC a * toC d - toC b * toC c
    toC (cinv2 a b c d).1 = toC d / D ∧ toC (cinv2 a b c d).2.1 = -toC b / D ∧
      toC (cinv2 a b c d).2.2.1 = -toC c / D ∧ toC (cinv2 a b c d).2.2.2 = toC a / D := by
  simp [cinv2, toC_div, toC_sub, toC_mul, toC_neg]

/-- …and it is the inverse: `[[d, −b], [−c, a]]/D · [[a, b], [c, d]] = I` when `D ≠ 0`. -/
theorem inv2_mul (a b c d D : ℂ) (hDdef : D = a * d - b * c) (hD : D ≠ 0) :
    d / D * a + -b / D * c = 1 ∧ d / D * b + -b / D * d = 0 ∧
    -c / D * a + a / D * c = 0 ∧ -c / D * b + a / D * d = 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> field_simp <;> rw [hDdef] <;> ring

/-! ## Exact discrete adjoint of the time loop -/

/-- One edge update `(e, g, σ) ↦ Ca(σ) e + Cb(σ) g` is differentiable in all its inputs (state and
conductivity) wherever `1 + σ dt/2 ≠ 0`, so the time-step map is C¹ and reverse mode applies. -/
theorem edge_update_hasDerivAt_sigma (dt e g σ : ℝ) (hb : 1 + σ * ((1 / 2) * dt) ≠ 0) :
    HasDerivAt (fun s => caOf 1 s dt * e + cbOf 1 s dt * g)
      (-dt / (1 + σ * ((1 / 2) * dt)) ^ 2 * e + -(dt * ((1 / 2) * dt)) / (1 + σ * ((1 / 2) * dt)) ^ 2 * g) σ :=
  ((ca_hasDerivAt σ dt hb).mul_const e).add ((cb_hasDerivAt σ dt hb).mul_const g)

/-- **Exact discrete adjoint of the FDTD run** (`Capacitor.grad_exact`). With the conductivities carried in
the state (`φ_k(fields, σ) = (step_k(fields, σ), σ)`), `A_k` the Jacobian of step `k` at the state the
forward run visits, and `g` the derivative of the objective (DFT → `Z_L` → `Y` → `C`) at the final state,
the backward sweep `λ_{k−1} = λ_k ∘ A_k` from `g` is the exact derivative of the objective of the whole
truncated run, whatever the number of steps and wherever checkpoints are recomputed. -/
theorem fdtd_exact_adjoint {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (L : List (E → E)) (M : List (E →L[ℝ] E)) (x : E) (J : E → ℝ) (g : E →L[ℝ] ℝ)
    (hJ : HasFDerivAt J g (runSteps L x)) (hM : HasStepDerivs L M x) :
    HasFDerivAt (fun y => J (runSteps L y)) (reverseSweep g M) x :=
  unsteady_adjoint L M x J g hJ hM


/-! ## Non-cubic cells, PEC sheets and the CPML -/

/-- Cubic cells: every FIT factor is 1, so the general update reduces to the original one. -/
theorem fitFactor_cubic : fitFactor (1 : ℝ) 1 1 = 1 := by norm_num [fitFactor]

/-- `stableDt f 1 1 1 = f/√3`: the cubic-cell time step of the capacitor runs (`courant = 0.99/√3`). -/
theorem stableDt_cubic (f : ℝ) : stableDt f 1 1 1 = f / Real.sqrt 3 := by
  norm_num [stableDt]

/-- Under the time step `stableDt f` with `0 < f ≤ 1`, `dt² (1/dx² + 1/dy² + 1/dz²) = f² ≤ 1`: the 3-D Yee CFL
condition for non-cubic cells. -/
theorem stableDt_cfl (f sx sy sz : ℝ) (hf : 0 < f) (hf1 : f ≤ 1) (hx : sx ≠ 0) (hy : sy ≠ 0) (hz : sz ≠ 0) :
    stableDt f sx sy sz ^ 2 * (1 / (sx * sx) + 1 / (sy * sy) + 1 / (sz * sz)) ≤ 1 := by
  have hs : 0 < 1 / (sx * sx) + 1 / (sy * sy) + 1 / (sz * sz) := by
    have := mul_self_pos.mpr hx; have := mul_self_pos.mpr hy; have := mul_self_pos.mpr hz; positivity
  simp only [stableDt, Transc.sqrt_real, zero_add]
  rw [div_pow, Real.sq_sqrt hs.le, div_mul_cancel₀ _ hs.ne']
  nlinarith

/-- A PEC edge (mask 0: the box walls and the zero-thickness PEC sheets of `pec_sheet`) keeps `E = 0`:
both update coefficients vanish for any material. -/
theorem pec_edge (σ dt ε : ℝ) : caOfE 0 σ dt ε = 0 ∧ cbOfE 0 σ dt ε = 0 := by simp [caOfE, cbOfE]

/-- FIT scaling: an edge with material factor `f > 0` (`ε̃ = ε f`, `σ̃ = σ f`) is the Crank–Nicolson update of
`ε f ∂ₜE = g − σ f E`; with `f = 1` it is the cubic-cell update. -/
theorem cn_update_fit (σ dt ε f e0 g : ℝ) (hb : ε * f + σ * f * ((1 / 2) * dt) ≠ 0) :
    let e1 := caOfE 1 (σ * f) dt (ε * f) * e0 + cbOfE 1 (σ * f) dt (ε * f) * g
    ε * f * (e1 - e0) = dt * (g - σ * f * ((e0 + e1) / 2)) :=
  cn_update_eps (σ * f) dt (ε * f) e0 g hb

/-- `b ∈ (0, 1]`: the CPML memory decays (σ, α ≥ 0). -/
theorem cpmlB_pos (σ a dt : ℝ) : 0 < cpmlB σ a dt := by simp [cpmlB, Real.exp_pos]

theorem cpmlB_le_one (σ a dt : ℝ) (h : 0 ≤ σ + a) (hdt : 0 ≤ dt) : cpmlB σ a dt ≤ 1 := by
  simp only [cpmlB, HasExp.exp_real]
  apply Real.exp_le_one_iff.mpr
  nlinarith

/-- `|c| ≤ 1 − b`: the memory gain never exceeds the decay (σ, α ≥ 0, σ + α > 0, b ≤ 1). -/
theorem cpmlC_abs_le (σ a b : ℝ) (hσ : 0 ≤ σ) (ha : 0 ≤ a) (hs : 0 < σ + a) (hb : b ≤ 1) :
    |cpmlC σ a b| ≤ 1 - b := by
  have hk0 : 0 ≤ σ / (σ + a) := div_nonneg hσ hs.le
  have hk1 : σ / (σ + a) ≤ 1 := (div_le_one hs).mpr (by linarith)
  simp only [cpmlC]
  rw [abs_mul, abs_of_nonneg hk0, abs_of_nonpos (by linarith : b - 1 ≤ 0)]
  nlinarith

/-- The profile is non-negative inside the PML (`0 ≤ d ≤ 1`, σ_max, α_max ≥ 0) and the CFS shift vanishes at
the outer wall (`d = 1`). -/
theorem pml_profile_nonneg (smax amax d : ℝ) (m : ℕ) (hs : 0 ≤ smax) (ha : 0 ≤ amax) (hd : 0 ≤ d)
    (hd1 : d ≤ 1) : 0 ≤ pmlSigma smax d m ∧ 0 ≤ pmlAlpha amax d ∧ pmlAlpha amax 1 = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [pmlSigma, npow_real]; positivity
  · simp only [pmlAlpha]; nlinarith
  · simp [pmlAlpha]

/-- **The CPML recursion is the exact discrete convolution** `ψⁿ = Σ_{m<n} b^{n−1−m} c Dᵐ` (from `ψ⁰ = 0`):
the recursive-convolution form of the stretched-coordinate kernel, with no truncation. -/
theorem psi_conv (b c : ℝ) (D psi : ℕ → ℝ) (h0 : psi 0 = 0)
    (hrec : ∀ n, psi (n + 1) = psiUpd b c (psi n) (D n)) (n : ℕ) :
    psi n = ∑ m ∈ range n, b ^ (n - 1 - m) * c * D m := by
  induction n with
  | zero => simp [h0]
  | succ n ih =>
    rw [hrec n, psiUpd, ih, sum_range_succ, mul_sum]
    congr 1
    · refine sum_congr rfl fun m hm => ?_
      have : n + 1 - 1 - m = (n - 1 - m) + 1 := by simp at hm; omega
      rw [this, pow_succ]; ring
    · simp

/-- **The CPML memory is bounded by the differences it filters**: if `|Dᵐ| ≤ M` for all `m`, `0 ≤ b` and
`|c| ≤ 1 − b` (`cpmlB_pos`, `cpmlC_abs_le`), then `|ψⁿ| ≤ M` for every `n`. -/
theorem psi_bounded (b c M : ℝ) (D psi : ℕ → ℝ) (h0 : psi 0 = 0) (hb : 0 ≤ b) (hc : |c| ≤ 1 - b)
    (hD : ∀ m, |D m| ≤ M) (hrec : ∀ n, psi (n + 1) = psiUpd b c (psi n) (D n)) (n : ℕ) : |psi n| ≤ M := by
  have hM : 0 ≤ M := (abs_nonneg _).trans (hD 0)
  induction n with
  | zero => simp [h0, hM]
  | succ n ih =>
    rw [hrec n, psiUpd]
    calc |b * psi n + c * D n| ≤ |b * psi n| + |c * D n| := abs_add_le _ _
      _ = b * |psi n| + |c| * |D n| := by rw [abs_mul, abs_mul, abs_of_nonneg hb]
      _ ≤ b * M + (1 - b) * M := by
          have h1 : b * |psi n| ≤ b * M := mul_le_mul_of_nonneg_left ih hb
          have h2 : |c| * |D n| ≤ (1 - b) * M :=
            mul_le_mul hc (hD n) (abs_nonneg _) ((abs_nonneg _).trans hc)
          linarith
      _ = M := by ring

/-- **Consistency of the general step.** With unit H coefficients `D = dt` and no PML (all `b = c = 0`,
`ψ = 0`), `stepG` is exactly the original Yee step `step`. -/
theorem stepG_noPml (K : Coeffs ℝ) (S : Fields ℝ) :
    (stepG K K.dt K.dt K.dt ⟨fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0,
      fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0⟩ S
      ⟨fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0,
       fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0⟩).1 =
      step K S := by
  simp only [stepG, step, psiUpd, cEx, cEy, cEz, cHx, cHy, cHz, zero_mul, add_zero]

/-- With PML coefficients `b = c = 0` the memory variables stay 0, whatever the fields: outside the PML the
general step adds nothing. -/
theorem stepG_psi_zero (K : Coeffs ℝ) (Dx Dy Dz : ℝ) (S : Fields ℝ) (Q : Psi ℝ) :
    let B : Prof ℝ := ⟨fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0,
      fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0⟩
    (stepG K Dx Dy Dz B S Q).2 =
      ⟨fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0,
       fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0⟩ := by
  simp [stepG, psiUpd]

/-! ## Differential-test server (the generic definitions above, run on `Float`) -/

section Exec
open Simulate.Exec

/-- Read a 3-D array of shape `(a, b, c)` (C order) starting at offset `o`. -/
def arr3 (x : Array Float) (o b c : ℕ) : ℕ → ℕ → ℕ → Float := fun i j k => arg x (o + (i * b + j) * c + k)

/-- Flatten `f` over the box `(a, b, c)` in C order. -/
def flat3 (a b c : ℕ) (f : ℕ → ℕ → ℕ → Float) : List Float :=
  (List.range a).flatMap fun i => (List.range b).flatMap fun j => (List.range c).map fun k => f i j k

/-- `coeffs`: `mask σ dt` ↦ `Ca Cb`. -/
def runCoeffs (x : Array Float) : Array Float :=
  #[caOf (arg x 0) (arg x 1) (arg x 2), cbOf (arg x 0) (arg x 1) (arg x 2)]

/-- `coeffseps`: `mask σ dt ε` ↦ `Ca Cb` with permittivity. -/
def runCoeffsEps (x : Array Float) : Array Float :=
  #[caOfE (arg x 0) (arg x 1) (arg x 2) (arg x 3), cbOfE (arg x 0) (arg x 1) (arg x 2) (arg x 3)]

/-- `edgesig`: `nx ny nz np (i j k sp)×np s[nx·ny·nz]` ↦ `Sx Sy Sz` (Sz incl. the port resistors). -/
def runEdgeSig (x : Array Float) : Array Float :=
  let nx := argN x 0
  let ny := argN x 1
  let nz := argN x 2
  let np := argN x 3
  let o := 4 + 4 * np
  let s := arr3 x o ny nz
  let ports := (List.range np).map fun p => (argN x (4 + 4 * p), argN x (5 + 4 * p), argN x (6 + 4 * p), arg x (7 + 4 * p))
  let sz := fun i j k => ports.foldl (fun acc (p0, p1, p2, sp) =>
    if p0 = i ∧ p1 = j ∧ p2 = k then acc + sp else acc) (sigZ nx ny s i j k)
  (flat3 nx (ny + 1) (nz + 1) (sigX ny nz s) ++ flat3 (nx + 1) ny (nz + 1) (sigY nx nz s) ++
    flat3 (nx + 1) (ny + 1) nz sz).toArray

/-- `step`: `nx ny nz dt vs Ca(x,y,z) Cb(x,y,z) src E(x,y,z) H(x,y,z)` ↦ `E' H'` (one Yee step). -/
def runStep (x : Array Float) : Array Float :=
  let nx := argN x 0
  let ny := argN x 1
  let nz := argN x 2
  let nEx := nx * (ny + 1) * (nz + 1)
  let nEy := (nx + 1) * ny * (nz + 1)
  let nEz := (nx + 1) * (ny + 1) * nz
  let nHx := (nx + 1) * ny * nz
  let nHy := nx * (ny + 1) * nz
  let o0 := 5
  let oCbx := o0 + nEx + nEy + nEz
  let oSrc := oCbx + nEx + nEy + nEz
  let oE := oSrc + nEz
  let oH := oE + nEx + nEy + nEz
  let K : Coeffs Float :=
    { nx, ny, nz, dt := arg x 3, vs := arg x 4
      CaX := arr3 x o0 (ny + 1) (nz + 1), CaY := arr3 x (o0 + nEx) ny (nz + 1)
      CaZ := arr3 x (o0 + nEx + nEy) (ny + 1) nz
      CbX := arr3 x oCbx (ny + 1) (nz + 1), CbY := arr3 x (oCbx + nEx) ny (nz + 1)
      CbZ := arr3 x (oCbx + nEx + nEy) (ny + 1) nz
      src := arr3 x oSrc (ny + 1) nz }
  let S : Fields Float :=
    { Ex := arr3 x oE (ny + 1) (nz + 1), Ey := arr3 x (oE + nEx) ny (nz + 1)
      Ez := arr3 x (oE + nEx + nEy) (ny + 1) nz
      Hx := arr3 x oH ny nz, Hy := arr3 x (oH + nHx) (ny + 1) nz, Hz := arr3 x (oH + nHx + nHy) ny (nz + 1) }
  let T := step K S
  (flat3 nx (ny + 1) (nz + 1) T.Ex ++ flat3 (nx + 1) ny (nz + 1) T.Ey ++ flat3 (nx + 1) (ny + 1) nz T.Ez ++
    flat3 (nx + 1) ny nz T.Hx ++ flat3 nx (ny + 1) nz T.Hy ++ flat3 nx ny (nz + 1) T.Hz).toArray

/-- `dft`: `N w dt sp V[0..N] Vs[0..N-1]` ↦ `Re V̂, Im V̂, Re Î, Im Î`. -/
def runDft (x : Array Float) : Array Float :=
  let N := argN x 0
  let w := arg x 1
  let dt := arg x 2
  let sp := arg x 3
  let V := fun n => arg x (4 + n)
  let Vs := fun m => arg x (5 + N + m)
  #[dftRe V w dt N, dftIm V w dt N, dftHalfRe Vs w dt N * sp, dftHalfIm Vs w dt N * sp]

/-- `network`: `w dt sp1 sp2 V̂[2×2 complex, row = measured port] Î[2 complex]` ↦ `Y (4 complex) Cn`. -/
def runNetwork (x : Array Float) : Array Float :=
  let w := arg x 0
  let dt := arg x 1
  let v := fun (i b : ℕ) => ((arg x (4 + 4 * i + 2 * b), arg x (5 + 4 * i + 2 * b)) : Cx Float)
  let I := fun (b : ℕ) => ((arg x (12 + 2 * b), arg x (13 + 2 * b)) : Cx Float)
  let z := fun (i b : ℕ) => cdiv (v i b) (I b)
  let c := Transc.cos ((1 / 2) * w * dt)
  let Y := deviceY (z 0 0) (z 0 1) (z 1 0) (z 1 1) c (arg x 2) (arg x 3)
  #[Y.1.1, Y.1.2, Y.2.1.1, Y.2.1.2, Y.2.2.1.1, Y.2.2.1.2, Y.2.2.2.1, Y.2.2.2.2, capN Y.2.2.1 w dt]

/-- `project`: `β η x` ↦ projected density. -/
def runProj (x : Array Float) : Array Float := #[proj (arg x 0) (arg x 1) (arg x 2)]

/-- `interp`: `σ_void σ_floor L ρ` ↦ `σ(ρ)`. -/
def runInterp (x : Array Float) : Array Float := #[interp (arg x 0) (arg x 1) (arg x 2) (arg x 3)]

/-- `filter`: `nx ny nz r R x[nx·ny·nz]` ↦ cone-filtered densities (truncated, renormalised at walls). -/
def runFilter (x : Array Float) : Array Float :=
  let nx := argN x 0
  let ny := argN x 1
  let nz := argN x 2
  let r := arg x 3
  let R := argN x 4
  let d := arr3 x 5 ny nz
  let m := 2 * R + 1
  let one : Float := 1
  let f := fun (i j k : ℕ) =>
    -- offsets (a, b, c) ∈ [0, m)³ stand for (a − R, b − R, c − R)
    let inside := fun (q : ℕ) =>
      let a := q / (m * m)
      let b := (q / m) % m
      let c := q % m
      decide (R ≤ i + a ∧ i + a < nx + R ∧ R ≤ j + b ∧ j + b < ny + R ∧ R ≤ k + c ∧ k + c < nz + R)
    let wq := fun (q : ℕ) =>
      let a := q / (m * m)
      let b := (q / m) % m
      let c := q % m
      let da := Float.ofNat a - Float.ofNat R
      let db := Float.ofNat b - Float.ofNat R
      let dc := Float.ofNat c - Float.ofNat R
      let w := coneW r (da * da + db * db + dc * dc)
      if inside q && 0 < w then w else 0
    let xq := fun (q : ℕ) =>
      let a := q / (m * m)
      let b := (q / m) % m
      let c := q % m
      if inside q then d (i + a - R) (j + b - R) (k + c - R) else one * 0
    wavg wq xq (m * m * m)
  (flat3 nx ny nz f).toArray

/-- `geom`: `f sx sy sz` ↦ `stableDt, fitFactor x, y, z`. -/
def runGeom (x : Array Float) : Array Float :=
  let f := arg x 0
  let sx := arg x 1
  let sy := arg x 2
  let sz := arg x 3
  #[stableDt f sx sy sz, fitFactor sx sy sz, fitFactor sy sx sz, fitFactor sz sx sy]

/-- `coeffsfit`: `mask σ ε f dt` ↦ `Ca Cb` of an edge with FIT factor `f` (`ε̃ = ε f`, `σ̃ = σ f`). -/
def runCoeffsFit (x : Array Float) : Array Float :=
  let f := arg x 3
  #[caOfE (arg x 0) (arg x 1 * f) (arg x 4) (arg x 2 * f), cbOfE (arg x 0) (arg x 1 * f) (arg x 4) (arg x 2 * f)]

/-- `cpml`: `σ_max α_max m d dt` ↦ `σ α b c` (graded profile + recursion coefficients). -/
def runCpml (x : Array Float) : Array Float :=
  let σ := pmlSigma (arg x 0) (arg x 3) (argN x 2)
  let a := pmlAlpha (arg x 1) (arg x 3)
  let b := cpmlB σ a (arg x 4)
  #[σ, a, b, cpmlC σ a b]

/-- `stepg`: `nx ny nz dt vs Dx Dy Dz Ca Cb src E H prof(12 × 1-D) ψ(12)` ↦ `E' H' ψ'` (`step_cpml`). -/
def runStepG (x : Array Float) : Array Float :=
  let nx := argN x 0
  let ny := argN x 1
  let nz := argN x 2
  let nEx := nx * (ny + 1) * (nz + 1)
  let nEy := (nx + 1) * ny * (nz + 1)
  let nEz := (nx + 1) * (ny + 1) * nz
  let nHx := (nx + 1) * ny * nz
  let nHy := nx * (ny + 1) * nz
  let nHz := nx * ny * (nz + 1)
  let o0 := 8
  let oCbx := o0 + nEx + nEy + nEz
  let oSrc := oCbx + nEx + nEy + nEz
  let oE := oSrc + nEz
  let oH := oE + nEx + nEy + nEz
  let oP := oH + nHx + nHy + nHz
  -- profiles: bh(x,y,z) [nx, ny, nz], ch(x,y,z), be(x,y,z) [nx+1, ny+1, nz+1], ce(x,y,z)
  let nh := nx + ny + nz
  let ne := nh + 3
  let v1 := fun (o : ℕ) => fun (i : ℕ) => arg x (o + i)
  let B : Prof Float :=
    { bhx := v1 oP, bhy := v1 (oP + nx), bhz := v1 (oP + nx + ny)
      chx := v1 (oP + nh), chy := v1 (oP + nh + nx), chz := v1 (oP + nh + nx + ny)
      bex := v1 (oP + 2 * nh), bey := v1 (oP + 2 * nh + nx + 1), bez := v1 (oP + 2 * nh + nx + ny + 2)
      cex := v1 (oP + 2 * nh + ne), cey := v1 (oP + 2 * nh + ne + nx + 1)
      cez := v1 (oP + 2 * nh + ne + nx + ny + 2) }
  let oQ := oP + 2 * nh + 2 * ne
  let K : Coeffs Float :=
    { nx, ny, nz, dt := arg x 3, vs := arg x 4
      CaX := arr3 x o0 (ny + 1) (nz + 1), CaY := arr3 x (o0 + nEx) ny (nz + 1)
      CaZ := arr3 x (o0 + nEx + nEy) (ny + 1) nz
      CbX := arr3 x oCbx (ny + 1) (nz + 1), CbY := arr3 x (oCbx + nEx) ny (nz + 1)
      CbZ := arr3 x (oCbx + nEx + nEy) (ny + 1) nz
      src := arr3 x oSrc (ny + 1) nz }
  let S : Fields Float :=
    { Ex := arr3 x oE (ny + 1) (nz + 1), Ey := arr3 x (oE + nEx) ny (nz + 1)
      Ez := arr3 x (oE + nEx + nEy) (ny + 1) nz
      Hx := arr3 x oH ny nz, Hy := arr3 x (oH + nHx) (ny + 1) nz, Hz := arr3 x (oH + nHx + nHy) ny (nz + 1) }
  -- psi in the order hxy hxz hyz hyx hzx hzy (H shapes) exy exz eyz eyx ezx ezy (E shapes)
  let q1 := oQ
  let Q : Psi Float :=
    { hxy := arr3 x q1 ny nz, hxz := arr3 x (q1 + nHx) ny nz
      hyz := arr3 x (q1 + 2 * nHx) (ny + 1) nz, hyx := arr3 x (q1 + 2 * nHx + nHy) (ny + 1) nz
      hzx := arr3 x (q1 + 2 * nHx + 2 * nHy) ny (nz + 1)
      hzy := arr3 x (q1 + 2 * nHx + 2 * nHy + nHz) ny (nz + 1)
      exy := arr3 x (q1 + 2 * (nHx + nHy + nHz)) (ny + 1) (nz + 1)
      exz := arr3 x (q1 + 2 * (nHx + nHy + nHz) + nEx) (ny + 1) (nz + 1)
      eyz := arr3 x (q1 + 2 * (nHx + nHy + nHz) + 2 * nEx) ny (nz + 1)
      eyx := arr3 x (q1 + 2 * (nHx + nHy + nHz) + 2 * nEx + nEy) ny (nz + 1)
      ezx := arr3 x (q1 + 2 * (nHx + nHy + nHz) + 2 * nEx + 2 * nEy) (ny + 1) nz
      ezy := arr3 x (q1 + 2 * (nHx + nHy + nHz) + 2 * nEx + 2 * nEy + nEz) (ny + 1) nz }
  let (T, P) := stepG K (arg x 5) (arg x 6) (arg x 7) B S Q
  let fE := fun (f : ℕ → ℕ → ℕ → Float) => flat3 nx (ny + 1) (nz + 1) f
  let fEy := fun (f : ℕ → ℕ → ℕ → Float) => flat3 (nx + 1) ny (nz + 1) f
  let fEz := fun (f : ℕ → ℕ → ℕ → Float) => flat3 (nx + 1) (ny + 1) nz f
  let fHx := fun (f : ℕ → ℕ → ℕ → Float) => flat3 (nx + 1) ny nz f
  let fHy := fun (f : ℕ → ℕ → ℕ → Float) => flat3 nx (ny + 1) nz f
  let fHz := fun (f : ℕ → ℕ → ℕ → Float) => flat3 nx ny (nz + 1) f
  (fE T.Ex ++ fEy T.Ey ++ fEz T.Ez ++ fHx T.Hx ++ fHy T.Hy ++ fHz T.Hz ++
    fHx P.hxy ++ fHx P.hxz ++ fHy P.hyz ++ fHy P.hyx ++ fHz P.hzx ++ fHz P.hzy ++
    fE P.exy ++ fE P.exz ++ fEy P.eyz ++ fEy P.eyx ++ fEz P.ezx ++ fEz P.ezy).toArray

end Exec

end FDTD

def main : IO Unit :=
  Simulate.Exec.serve [("coeffs", FDTD.runCoeffs), ("coeffseps", FDTD.runCoeffsEps), ("edgesig", FDTD.runEdgeSig), ("step", FDTD.runStep),
    ("dft", FDTD.runDft), ("network", FDTD.runNetwork), ("project", FDTD.runProj),
    ("interp", FDTD.runInterp), ("filter", FDTD.runFilter),
    ("geom", FDTD.runGeom), ("coeffsfit", FDTD.runCoeffsFit), ("cpml", FDTD.runCpml), ("stepg", FDTD.runStepG)]
