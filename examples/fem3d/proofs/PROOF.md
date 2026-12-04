# What the Lean proof of the 3-D FEM solver says, and why it matters

`FEM3D.lean` holds the theorems and helper lemmas below about the frequency-domain finite-element solver in
`../fem.py`, `../basis.py` and `../problem.py`. It builds on the simulate core library and Mathlib. Lean's kernel
checks every step, and `simulate check` confirms that every theorem depends only on Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`): nothing is assumed with `sorry` or `axiom`.

You do not need to read Lean to follow this document. Each section gives the claim, why it matters for the
simulation, and the idea of the proof.

---

## 0. What is and is not proved

```
 Maxwell (curl-curl E, frequency domain) ──► discrete scheme (edge elements, element matrices, port terms,
                                             S-matrix, adjoint) ──► solver code (Python / torch / PARDISO)
                                              ▲ written ONCE in Lean, generic over the number type
                                              ├─ at ℝ (or any field, e.g. ℂ): the theorems below are PROVED
                                              └─ at Float: the same definitions are RUN and compared with the
                                                 solver's own functions (differential test, §9)
```

- **Proved:** the properties of the discrete scheme that make it correct: the barycentric gradients are exact,
  the edge unknowns are tangential line integrals of E, discrete gradients lie in the edge space and have zero
  discrete curl (no spurious modes, at both element orders), the element matrices are symmetric (also for
  complex and anisotropic materials and the PML) and positive semi-definite for real non-negative materials
  (energy), the second-order element reproduces the proved first-order one on the Whitney functions, the
  S-matrix of a symmetric system is symmetric (reciprocity), the wave-port term is the exact modal boundary
  condition, the lumped-port wave formulas, and the adjoint identity behind the gradients.
- **Checked by the differential test, not proved:** that the Python code computes those definitions.
  `simulate check` evaluates the Lean definitions on floating-point numbers and compares them with the solver's
  own functions on ~2,800 cases (random, badly shaped and real-mesh simplices): the order-1 and order-2 element
  matrices are bit-identical in every output; the triangle routines agree to ≤ 2e-16. Eight planted
  transcription bugs are all caught (`tests/test_difftest_mutations.py`).
- **Not proved:** mesh generation (gmsh), the sparse direct solve (PARDISO; residuals and reciprocity are
  measured), the port eigen-solve (ARPACK; checked against the analytic TE10 mode), round-off, and convergence
  of the discrete solution to Maxwell's equations (measured: waveguide phase error, mesh convergence studies,
  benchmark validation).

The Lean model works with vectors `V3 α = (x, y, z)`, `cross`, `dot`, and the solver's own formulas:

```lean
def baryG (X : Fin 4 → V3 α) : Fin 4 → V3 α := …   -- G₁ = (e₂×e₃)/D, G₂ = (e₃×e₁)/D, G₃ = (e₁×e₂)/D, G₀ = −ΣGₖ
def tetCurl (G) (a : Fin 6) : V3 α := vscale 2 (cross (G i) (G j))                  -- curl of w_ij
def stiffness (G) (V) (nu) (a b) : α := V * Σ_c (curl w_a)_c ν_c (curl w_b)_c
def whitneyMass (G) (meas) (eps) (E) (denom) (a b) : α := L_ik D_jl − L_il D_jk − L_jk D_il + L_jl D_ik
def mass2 / stiff2 / moment2 : second-order elements built from terms c·λ^α·∇λ_m (basis.py)
```

---

## 1. Vector algebra (`dot_vdiv`, `dot_vneg3`, `dot_vsub_self`, `dot_comm'`, `triple`, `dot_vdiv_vsub_vscale`)

Small identities used everywhere below: dot products with a scaled or negated sum, the zero vector, symmetry of the
dot product, and the nine triple-product identities `(e₂×e₃)·e₁ = D`, `(e₂×e₃)·e₂ = 0`, … Proved by `ring`.

## 2. Barycentric coordinates (`baryG0`–`baryG3`, `bary_sum`, `bary_dual`, `bary_diff`, `baryG_form`)

**Claim.** The gradients computed by `fem.bary_grads` sum to zero (`bary_sum`), and the affine functions
`λₖ(p) = δₖ₀ + Gₖ·(p − X₀)` built from them take the value `δₖₘ` at vertex `Xₘ` (`bary_dual`), so
`Gₖ·(X_q − X_p) = δ_kq − δ_kp` (`bary_diff`). `baryG0`–`baryG3` unfold the definition; `baryG_form` states that
`baryG` has the form `G₀ = −(G₁ + G₂ + G₃)` used in §3.

**Why it matters.** Every basis function is built from these gradients; if they were wrong, every element matrix
would be wrong in a way no symmetry or energy test would notice.

**Proof idea.** The dual-basis property is the triple-product identities divided by `D ≠ 0`; the sixteen vertex
cases are dispatched with the rewriting lemmas of §1.

## 3. Whitney edge functions (`segment_avg`, `whitney_moment`, `whitney_affine`, `whitney_curl`, `whitney_grad`, `curl_grad_zero`, `local_edge_increasing`)

**Claims.**
- `whitney_moment`: the tangential moment of `w_a = λᵢGⱼ − λⱼGᵢ` along edge `b` is `δ_ab`: the unknown of an edge
  is the line integral of the tangential field along it. The line integral of the linear `λ` is the mean of its end
  values (`segment_avg`, a real integral in Mathlib).
- `whitney_affine`, `whitney_curl`: `w` is affine, its Jacobian is `v ↦ (Gᵢ·v)Gⱼ − (Gⱼ·v)Gᵢ`, and its curl is the
  constant `2 Gᵢ × Gⱼ` that `fem.tet_curl` uses.
- `whitney_grad`: for any nodal values `φ`, `Σ_a (φ_q − φ_p) w_a = Σₖ φₖ Gₖ`: discrete gradients lie exactly in the
  edge space (used by the port eigen-solver, `modes.py`, where `h = jβ(e + Dφ)`).
- `curl_grad_zero`: the discrete curl of a discrete gradient is zero.
- `local_edge_increasing`: with the nodes of every tetrahedron sorted by global index (as `fem.Mesh` does), every
  local edge runs from the lower to the higher global node, so two tetrahedra sharing an edge orient it the same
  way: the tangential component is continuous without sign bookkeeping.

**Why it matters.** `curl_grad_zero` is the discrete de Rham property. Without it the curl-curl operator has a
null space that is not exactly the gradients, and the solver shows spurious modes and pollution at every
frequency (the classical failure of nodal elements for Maxwell). The moment property makes the edge unknowns
physically meaningful (used for the port polarity) and makes the basis interpolate correctly.

**Proof idea.** Algebra once the barycentric facts of §2 are in place: `fin_cases` over the 36 edge pairs, then
`simp`/`norm_num`; the gradient identities are polynomial identities after eliminating `λ₀ = 1 − λ₁ − λ₂ − λ₃` and
`G₀ = −(G₁ + G₂ + G₃)` (`ring`).

## 4. Element matrices, first order (`stiffness_symm`, `lmat_symm`, `gramD_symm`, `mass_symm`, `stiffness_psd`, `mass_gram`, `mass_psd`, `trimass_psd`)

**Claims.** Over any field (so also for the complex permittivities of lossy dielectrics and the complex
anisotropic tensors of the PML) the curl-curl and mass matrices are symmetric (`stiffness_symm`, `mass_symm`, with
the symmetric integral and Gram tables `lmat_symm`, `gramD_symm`). For real non-negative materials they are
positive semi-definite: `xᵀSx = V Σ_c ν_c (Σ_a x_a curl w_a)_c² ≥ 0` (`stiffness_psd`), and the mass form equals
`meas/denom · (‖Σ_p U_p‖²_ε + Σ_p ‖U_p‖²_ε)` (`mass_gram`) — exactly the integral of `|Σ_p λ_p U_p|²_ε` with
`∫λ_pλ_q = meas(1 + δ_pq)/denom` — hence `≥ 0` (`mass_psd`; the triangle surface mass `trimass_psd`).

**Why it matters.** Symmetry of every block makes the global system complex symmetric, which is what lets the
adjoint solve reuse the forward factorisation (§8) and what gives reciprocity (§7). Positivity is the discrete
energy: the magnetic and electric energies of any discrete field are non-negative, so a lossless cavity has real
resonances and a lossy material only dissipates.

## 5. Triangles (`tri_sum`, `tri_dual`)

The in-plane gradients of a boundary triangle (`fem.tri_grads`) sum to zero and are the dual basis of its edge
vectors. They define the tangential surface terms: impedance and absorbing boundaries, lumped and wave ports.

## 6. Second-order elements (`addα_comm`, `subα_ev_self`, `icast_real`, `sumF_four`, `stiff2_eq`, `crossDot_symm`, `sTerm_symm`, `stiff2_symm`, `mTerm_symm`, `mass2_symm`, `stiff2_grad_row_zero`, `intMono_pair`, `intMono_zero`, `mass2_whitney`, `stiff2_whitney`)

The solver's default element (`order=2`, as in HFSS) has 20 unknowns per tetrahedron: the 6 Whitney functions, 6
edge gradients `∇(λᵢλⱼ)` and 2 functions per face (`λᵢw_jk`, `λⱼw_ik`). Lean defines the same basis table
(`tetBasis2`, `triBasis2`), the exact monomial integral `∫λ^α = dim!·meas·α!/(|α|+dim)!` (`intMono`), and the
element matrices `mass2`, `stiff2`, `moment2` term by term, in the solver's operation order.

**Claims.**
- `mass2_symm`, `stiff2_symm`: symmetric over any field (any basis table of two-term functions). Helpers: exponent
  sums commute (`addα_comm`), the per-term symmetry of mass and curl-curl contributions (`mTerm_symm`,
  `sTerm_symm`, `crossDot_symm`), the curl-curl entry as a double sum over (term, index) pairs (`stiff2_eq`,
  `sumF_four`), integer casts (`icast_real`).
- `stiff2_grad_row_zero`: every edge-gradient function has zero curl — its row of the curl-curl matrix vanishes
  against every basis function. This is the de Rham property of §3 for the second-order space (`subα_ev_self`).
- `mass2_whitney`, `stiff2_whitney`: on the Whitney functions the second-order engine reproduces the first-order
  matrices of §4 exactly (using the integral values `intMono_pair`, `intMono_zero`), so it inherits their proved
  properties on that subspace.

**Why it matters.** Second-order elements cut the phase error of a waveguide by 100–1000× at the same mesh
(`tests/test_ports.py`); the 300 GHz iris filter and the patch antenna need them. These theorems make sure the
higher-order engine is consistent with the proved first-order one and keeps the no-spurious-mode property.

## 7. Ports and reciprocity (`inv_symm`, `port_reciprocity`, `smatrix_symm`, `wave_port_exact`, `lumped_waves`)

- `inv_symm`, `port_reciprocity`: a symmetric invertible system matrix has a symmetric inverse, so the port
  response `cᵢᵀA⁻¹cⱼ` is symmetric in the ports.
- `smatrix_symm`: with the solver's excitation (`2cⱼ`), extraction (`pᵢ = cᵢ·x/Nᵢ`) and power normalisation
  (`wᵢ² = Nᵢ`), the S-matrix is symmetric: the solver is reciprocal by construction (measured: `|S12 − S21|` ≤ 1e-13).
- `wave_port_exact`: if the field at a wave port is exactly the port mode, the extracted amplitude is `a + b` and
  the port term `p·c − 2a·c` equals the exact modal boundary term `−(a − b)·c` (`= ∫ v·(n × curl E)`): the port
  neither reflects nor absorbs anything that the mode would not.
- `lumped_waves`: for a Norton source behind the port resistance, the power waves are `V_s/(2√R)` and
  `(2V − V_s)/(2√R)`, which is how `Problem.sparams` turns port voltages into S-parameters.

## 8. Gradients (`adjoint_eq_tangent_field`)

**Claim.** Over any commutative ring (so for the complex FEM system): if `Aᵀλ = g` and `Aw = r`, then
`λ·r = g·w`. The gradient of an output computed with one adjoint solve equals the one computed with one tangent
solve per parameter.

**How the code meets the hypotheses.** The system matrix is complex symmetric (§4, §6), so `Aᵀλ = g` is solved with
the forward factorisation (`fem._Solve.backward`, PyTorch's conjugate-Wirtinger convention:
`gb = conj(A⁻¹ conj(g))`). The derivatives of `A` and `b` with respect to node coordinates and materials come from
automatic differentiation of the element formulas proved above; shape parameters move the nodes through the
piecewise-linear knot morphing (`cases.morph`). The Taylor test of `simulate check` and `tests/test_gradients.py`
compare the adjoint gradients with central finite differences (agreement 1e-9 – 1e-11).

## 9. The differential test

`../difftest.py` calls the solver's own functions — `fem.bary_grads`, `fem.tet_curl`, `fem.tet_stiffness`,
`fem.tet_mass`, `fem.tri_grads`, `fem.tri_mass`, `fem.lumped_q`, `basis.mass`, `basis.stiffness`,
`basis.moments` — on random, badly shaped and real-mesh simplices with random diagonal materials, and prints the
inputs and outputs as IEEE-754 bit patterns. `simulate check` runs the Lean definitions (`runBary`, `runCurl`,
`runStiff`, `runMass`, `runTri`, `runTriMass`, `runLumpQ`, `runMass2`, `runStiff2`, `runTriMass2`, `runMoment2`)
on the same inputs and compares.

## 10. Theorem ↔ code ↔ test

| theorem | code | executed by |
|---|---|---|
| `bary_sum`, `bary_dual`, `bary_diff` | `fem.bary_grads` | difftest `bary`; `tests/test_elements.py::test_bary_dual_and_sum` |
| `whitney_moment`, `segment_avg` | Whitney basis, `RectMode.solve`, `EigenMode._phase` | `test_whitney_tangential_moments` |
| `whitney_affine`, `whitney_curl` | `fem.tet_curl` | difftest `curl` |
| `whitney_grad`, `curl_grad_zero`, `stiff2_grad_row_zero` | `basis.grad_scalar_as_vector`, `modes.EigenMode` | `test_curl_of_gradients_is_zero` |
| `stiffness_symm`, `mass_symm`, `stiff2_symm`, `mass2_symm` | `fem.tet_*`, `basis.mass/stiffness` | difftest `stiff`, `mass`, `stiff2`, `mass2`; `test_mass_spd_and_symmetric` |
| `stiffness_psd`, `mass_gram`, `mass_psd`, `trimass_psd` | element matrices | `test_mass_spd_and_symmetric`, `test_mass_against_quadrature` |
| `mass2_whitney`, `stiff2_whitney` | `basis.mass/stiffness` (order 2) | `test_order2_contains_whitney` |
| `tri_sum`, `tri_dual` | `fem.tri_grads` | difftest `tri`, `trimass`, `trimass2` |
| `local_edge_increasing` | `fem.Mesh` (sorted tetrahedra) | proved only (all port and waveguide tests depend on it) |
| `inv_symm`, `port_reciprocity`, `smatrix_symm` | `Problem.sparams` | `tests/test_ports.py` (`S12 = S21` to 1e-12) |
| `wave_port_exact` | `Problem.system` (bordered port unknowns) | `test_empty_waveguide` (S11 ≈ 0, `S21 = e^{−jβL}`) |
| `lumped_waves` | `Problem.sparams` (lumped ports) | `test_lumped_port_tem_line` |
| `adjoint_eq_tangent_field` | `fem._Solve.backward` | `tests/test_gradients.py`, Taylor test |
| helpers (`dot_*`, `triple`, `baryG*`, `lmat_symm`, `gramD_symm`, `addα_comm`, `subα_ev_self`, `icast_real`, `sumF_four`, `stiff2_eq`, `crossDot_symm`, `sTerm_symm`, `mTerm_symm`, `intMono_pair`, `intMono_zero`, `baryG_form`, `dot_vdiv_vsub_vscale`) | — | proved only |

## 11. How to check it

```bash
simulate lean examples/fem3d/proofs/FEM3D.lean     # compile + axiom audit
simulate check examples/fem3d                       # Lean, PROOF.md, differential test, tests, validation, Taylor test
```
