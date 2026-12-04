# rans3d: results and verification

**Gate status (`simulate check`): NOT VERIFIED.** Lean, PROOF.md, the differential test, the 27 tests and the
Taylor test pass; validation passes 10 of 11 cases. The miss is the measured Cp at η = 0.90 (§1).

**Solver.** Steady 3-D compressible RANS with Menter SST-2003 k-ω on structured hexahedral blocks: cell-centred
finite volumes (Roe + MUSCL/van Albada, Green–Gauss viscous gradients), GPU pseudo-transient Newton–Krylov in
PyTorch fp64, and exact discrete-adjoint gradients.

**Example application.** The ONERA M6 wing at M = 0.8395, α = 3.06°, Re_MAC = 11.72 × 10⁶, T∞ = 255.6 K (Schmitt &
Charpin, AGARD AR-138, test 2308), fully turbulent. The wing surface is a NURBS (24 × 5 control points,
cubic × cubic, rational weights), fitted to the ONERA D section with a maximum deviation of 1.2e-4 chord.
Reference values: S_ref = 0.7532 m², c_ref = MAC = 0.64607 m, moment about the MAC quarter chord
(x = 0.4746 m).

Every number below is taken from a file in this folder. The large solution files (`*_solution.pt`, 54 MB for
the default grid) are not version controlled. `postprocess.py <tag> <solution.pt> --csv` extracted the compact
data that `validate.py` uses from them.

## 1. Flow results

| grid | cells | sequencing levels | Newton steps (finest level) | final residual | wall time | CL | CD | CD_p | CD_f | CM |
|---|---|---|---|---|---|---|---|---|---|---|
| check (M 0.5, Re_MAC 1e6, first cell 3 mm) | 8,960 (28×20×16) | 1 | 34 | 1.4e-16 | 128 s | 0.20974 | 0.06344 | 0.06172 | 0.00173 | −0.00471 |
| coarse | 120,960 (84×40×36) | 2 | 38 | 1.6e-11 | 466 s | 0.27842 | 0.02281 | 0.01822 | 0.00459 | 0.00217 |
| default | 967,680 (168×80×72) | 3 | 275 | 9.8e-11 | 26,554 s (7.4 h) | 0.27810 | 0.01896 | 0.01381 | 0.00514 | 0.00435 |

Sources: `check.log`, `coarse.log`, `default.log` (`RESULT` lines), `*_coefficients.json`. CM is about the
MAC quarter chord, so it is close to zero by construction. The coarse and default rows are for the revolved tip
cap (§5, "Geometry"); with the earlier parabolic cap the default grid gave CL 0.28562, CD 0.01956.

![Cp](cp_stations.png)

Computed Cp at the 7 measurement stations (`*_cp_stations.csv`: wall Cp along the O-grid lines, interpolated
linearly in span; x/c from the wall nodes) against the measurements. The λ-shock (a forward and a rear shock
that merge outboard) is captured at the right chordwise positions. Coarse and default grids give nearly the same
surface pressures, but CD changes by 17 % between them (below). The upper-surface plateau ahead of the rear shock at
η = 0.20 is too low (too much suction), which is consistent with CL being 2.6 % above the SA reference.

### Validation against public data (`validate.py` → `VALIDATION.json`)

The tolerances were fixed before the comparison, from the measurement uncertainty and the known grid and model
limitations. The reasoning is in the `validate.py` docstring:
- **Cp:** about 0.01–0.02 measurement uncertainty, plus shock smearing over 2–3 cells. Tolerance 0.08 for η ≤ 0.90, 0.12 at the
  tip stations.
- **Forces:** GCI of the default grid (p = 1), plus 5 % for SA vs SST, plus 1 % for the geometry.
- **Flat plate:** 3 % at x = 0.97, 5 % RMS for the distribution.

| case | kind | metric | error | tolerance | result |
|---|---|---|---|---|---|
| Cp, η = 0.20 | experiment | RMS ΔCp (34 taps) | 0.075 | 0.08 | pass |
| Cp, η = 0.44 | experiment | RMS ΔCp (34 taps) | 0.064 | 0.08 | pass |
| Cp, η = 0.65 | experiment | RMS ΔCp (34 taps) | 0.054 | 0.08 | pass |
| Cp, η = 0.80 | experiment | RMS ΔCp (34 taps) | 0.069 | 0.08 | pass |
| **Cp, η = 0.90** | experiment | RMS ΔCp (45 taps) | **0.103** | 0.08 | **outside** |
| Cp, η = 0.96 | experiment | RMS ΔCp (45 taps) | 0.037 | 0.12 | pass |
| Cp, η = 0.99 | experiment | RMS ΔCp (45 taps) | 0.080 | 0.12 | pass |
| CL vs TMR SA-neg (FUN3D, 60.8M pts): 0.2711 | reference | relative | +2.6 % (0.2781) | 6.1 % | pass |
| CD vs TMR SA-neg (FUN3D, 60.8M pts): 0.01704 | reference | relative | +11.2 % (0.01896) | 31 % | pass |
| flat plate Cf(x = 0.97) vs TMR SST: 0.002691 | reference | relative | −1.6 % (0.002647) | 3 % | pass |
| flat plate Cf(x), 0.1 ≤ x ≤ 2 | reference | RMS relative | 1.8 % (max 2.2 %) | 5 % | pass |

**The miss: Cp at η = 0.90.** One tap dominates. At x/c = 0.00184 (upper surface) the measured Cp is −0.182; the
computed value there, interpolated between the face centres at x/c = 0.0006 and 0.0028, is +0.44. This tap carries
82 % of the station's squared error: without it the RMS over the other 44 taps is 0.044. The shock taps
(x/c 0.26–0.34) add errors of about 0.1–0.2 each. The measured value is unusual: it equals the station's next tap
(x/c = 0.0063, Cp = −0.181), while the adjacent stations measure +0.30 (η = 0.80, x/c = 0.0021) and +0.23
(η = 0.96, x/c = 0.0019) at nearly the same chord position, where the computation gives +0.41 and +0.41. Both
public sources of the data (TMR `case_2308.dat` and NPARC `ONERAb114.tec`, `data/raw/`) give the same value, so
it is not a transcription error on our side. Two grid changes were tried (`NOTES.md`, "Tip cap" and "Validation grid
`fine_le`"):
* Replacing the parabolic tip cap, whose warped wall cells had y+ 30–600, by the revolved tip section (cap y+
  median 0.6) moved this station only from 0.104 to 0.103; stations 6 and 7 and CL improved.
* A 1.07M-cell grid with the first upper wall node at x/c 4.2e-4 instead of 1.25e-3 (2 node intervals below
  0.3 % chord instead of 1) does not converge (residual ~1e-3, held by a few slit cells beyond the tip, far
  from the wing). On its almost settled surface solution the tap moves from +0.44 to +0.37 and the station RMS
  to 0.091, still outside; η = 0.20 rises to 0.080. Being unconverged it is not used for validation, but it
  suggests that leading-edge resolution is not what separates the computation from this tap.

Whether the tap is faulty was not established, so the case stays failing with its pre-registered tolerance. Checks made on the comparison itself: x/c of the computed station comes from the wall
nodes (an earlier version used face centres, which shortened the chord by half a cell; fixing that moved this
station from 0.092 to 0.104), the station is at η = 0.90 exactly, Cp uses q∞ = ½ρ∞U∞², and the interpolation
is linear in x/c on the same surface (interpolating in arc length instead would lower the value at this tap by
about 0.04, estimated from the √x shape of the leading edge: not enough to matter).

**Fixed: the flat-plate Cf distribution.** The last gate failed it (RMS 14.4 %): the plate block ended at x = 2 with
the free-stream far-field boundary, whose ghost state cuts through the boundary layer, and Cf rose by up to
130 % over the last 3 cells (and was already 0.7 % high at x = 1.5). TMR uses a pressure outlet there. A subsonic
pressure-outlet boundary type (`rans.OUT`: p = p∞, other primitives extrapolated) was added and used at x = 2.
The error is now −1.3 % to −2.2 % everywhere on 0.1 ≤ x ≤ 2 (RMS 1.8 % on the 224×128 grid, 3.7 % on 112×64),
and Cf(0.97) changed from 0.002653 to 0.002647. Neither tolerance was changed.

**On the force comparison.** No measured forces exist for test 2308; AGARD AR-138 gives only Cp. TMR has no SST
results for the M6, so the reference is SA-neg on the sharp-TE geometry at M = 0.84, converted to this solver's
reference area (×1.0057). CL is grid-insensitive here (0.2784 coarse, 0.2781 default). Its 2.6 % excess is
therefore a model or geometry difference, not a resolution one. CD changes by 17 % from the coarse to the
default grid, so the default grid is far from grid-converged for drag. TMR's own grid families need 60–360M
points to converge CD.

## 2. Gradients

Exact discrete adjoint: one GMRES solve on the transposed Jacobian per output (reverse-mode AD for Jᵀv, the
transposed multigrid hierarchy as preconditioner), then one backward pass through NURBS → mesh → metrics / wall
distance → residual. This gives CL, CD and CM with respect to all 360 control-point coordinates and 120 weights.
Values from `check_gradient_verification.json` and `check_grad.log` (check configuration):

| quantity | CL | CD | CM |
|---|---|---|---|
| adjoint GMRES iterations | 209 | 200 | 214 |
| true adjoint residual ‖Aᵀλ − g‖/‖g‖ | 4.6e-11 | 8.3e-11 | 5.1e-11 |
| adjoint vs tangent (forward mode), direction 0 | 4.1e-11 | 9.8e-11 | 6.5e-11 |
| adjoint vs tangent, direction 1 | 9.1e-11 | 1.4e-10 | 4.3e-9 |
| adjoint vs one central FD (0.1 mm / 1e-3 steps), direction 0 | 3.5e-3 | 8.7e-4 | 2.0e-3 |
| adjoint vs one central FD, direction 1 | 1.7e-4 | 5.5e-4 | 3.8e-2 |

The adjoint for all three outputs took 34 s (adjoint tolerance 1e-13). Adjoint and tangent agree to 1e-10
(4e-9 for the small CM of direction 1), and `adjoint_inexact_error` in the Lean proof states the size of this
error exactly. A single central FD step cannot tell truncation from noise; the Taylor test of `simulate check`
sweeps the step size (§3). The check grid now has a 3 mm first cell (it was 0.3 mm, where the same single-step
comparison gave 7–37 % and the Taylor test failed; see `NOTES.md`, "Gradient verification").

## 3. Verification

| check | result |
|---|---|
| Lean 4 (`proofs/RANS3D.lean`, Mathlib + Simulate) | 87 theorems and 6 helper lemmas (96 audited declarations), standard axioms only; explained in `proofs/PROOF.md` |
| Lean ↔ solver differential test (`difftest.py`) | 14 functions, 4,181 cases (Cox–de Boor, NURBS, wing surface, quad vectors, whole-block metrics, prim/cons, Sutherland, Roe, MUSCL, viscous flux, smooth switches, SST cell, CL/CD/CM). All agree within 1e-12 of scale (max 4.1e-16); 21,816 of 24,133 outputs bit-identical |
| difftest has teeth (`tests/test_difftest_mutations.py`) | 8 planted transcription bugs (Roe entropy fix, van Albada, stress trace, SST F1 and cross diffusion, face centre, moment arm, TE basis) are all caught; `test_discretisation.py` catches only 1 of them |
| free-stream preservation on the curved wing mesh | mean-flow residual ≤ 1e-12 × face area; k/ω residuals = analytic decay to 1e-5 |
| hexahedral GCL | Σ face vectors per cell ≤ 1e-13 relative |
| discrete conservation | Σ cell residuals = boundary fluxes − Σ V·src to 1e-12 (slit fluxes cancel pairwise) |
| Roe flux | consistent and antisymmetric to 1e-12 on random states |
| NURBS | partition of unity 1e-13; ∂S/∂P and ∂S/∂w from AD = closed forms to 1e-13 |
| MMS truncation error (8³ / 16³ / 32³ curved boxes) | order 2.1–2.6 (mean flow), 1.0 (k, ω: first-order convection) |
| MMS solution error (Newton-solved, 8³ → 16³) | order > 1.6 (mean flow), > 0.8 (k, ω) |
| preconditioner | colour-probed blocks = JVP of R1 to 1e-16; Galerkin coarse operators exact; transposed hierarchy = exact Aᵀ |
| turbulent flat plate (TMR 2DZP, M 0.2, Re 5e6, pressure outlet at x = 2) | Cf(x = 0.97) = 0.002598 (112×64, `flatplate_s1.json`) and 0.002647 (224×128, `flatplate_s2.json`) vs 0.00269: −3.4 % → −1.6 % under refinement; both converged to residual ≤ 2e-14 |
| adjoint = tangent | 1e-10 (§2) |
| Taylor test (`simulate check`, check configuration) | min relative error 4.9e-06 (CL), 1.5e-06 (CD) < 1e-5, pass; errors at h = 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5: CL 2.2e-01, 2.9e-02, 5.5e-03, 1.5e-03, 4.4e-04, 1.2e-05, 4.9e-06; CD 2.3e-01, 3.0e-02, 9.5e-04, 1.3e-03, 4.9e-04, 7.7e-06, 1.5e-06. h² down to 3e-3, then a plateau between 1e-3 and 1e-4 that was not there with the parabolic tip cap (CL 4.7e-03, 8.1e-04, 1.0e-04 at h = 1e-3 … 1e-4); its cause was not investigated (the test passes on the small-h end). Direction: all 360 coordinates and 120 weights |

The free-stream, GCL, conservation, Roe, NURBS, MMS and preconditioner rows are executed by
`tests/test_discretisation.py`. The Newton, adjoint = tangent and MMS solution-order rows are executed by
`tests/test_solver.py`.

## 4. Solver performance (RTX 4070 Ti, fp64 state, fp32 preconditioner)

| run | grid sequencing | finest level | total |
|---|---|---|---|
| coarse (121k cells) | 42×20×18: 43 Newton steps, 121 s | 84×40×36: 38 steps, residual 3.0 → 1.6e-11, 344 s | 466 s |
| default (968k cells) | 42×20×18: 43 steps, 120 s; 84×40×36: 23 steps, 175 s | 168×80×72: 275 steps, residual 14 → 9.8e-11, 26,256 s | 26,554 s |
| check (9k cells, M 0.5) | none | 34 steps to 1.4e-16 | 128 s |
| flat plate 224×128 | none | 87 steps to 4.8e-16 | 442 s |

On the default grid, 228 of the 275 finest-level Newton steps hit the 120-iteration GMRES cap (linear residual
5e-4 to 1e-2), so CFL stays near 1e3 and convergence is linear at about one decade per 1,700 s; the last steps
take ~107 s each. With the earlier parabolic tip cap the same solve took 107 steps (9,568 s): the revolved
cap's thin wall cells make the linear systems harder for the preconditioner. Measured per operation at
1M cells: residual 0.17 s, JVP 0.45 s, V-cycle 0.07 s. Memory: preconditioner 3.5 GB (fp32 blocks), GMRES
peak 9.7 GB (`NOTES.md`). On small grids eager PyTorch is kernel-launch bound (~0.1 s per GMRES iteration).

## 5. Limitations

* **Grid convergence.** The default 0.97M-cell grid is far from grid-converged for drag: CD changes by 17 % from
  the coarse grid. TMR's grid-converged SA results use 60–360M points. The leading edge and the outboard shock
  are under-resolved (2 cells in the first 0.3 % chord). Stronger LE clustering stalls the Newton solve in
  the slit beyond the tip (§1).
* **Geometry and topology.** The O-H topology has no wake cut, so the wake is resolved only by the O-grid.
  The tip cap is the tip section revolved about its chord line (a half body of revolution, as on the M6
  model; `MeshConfig.cap_shape`).
  The slit beyond the tip is a zero-thickness interface.
* **Mesh quality.** j-lines leave the wall along in-plane normals. The swept LE therefore has up to 30° wall
  non-orthogonality, and the two cells at the sharp TE about 41°. The k/ω diffusion uses a limited
  non-orthogonal correction, which is not fully consistent on skewed cells. The mean flow is unlimited.
* **Model.** k and ω convection is first order (MMS order 1 for k and ω). max/min/|·| are smoothed, which
  changes the model by at most 0.5 % of the smaller argument. There is no transition model, and the flow
  is assumed steady.
* **Boundaries.** Far field (free-stream ghost), symmetry, no-slip wall, slit and subsonic pressure outlet; no
  characteristic (Riemann-invariant) far field.
* **Design space.** Shape perturbations larger than about 1 mm near the sharp TE can make the surfaces cross,
  giving self-intersecting designs. An optimiser should constrain TE thickness.
* **Runtime.** The solver runs in eager PyTorch. A 1M-cell solve takes hours on a 12 GB consumer GPU, and fp64
  throughput is 1/64 of fp32.
