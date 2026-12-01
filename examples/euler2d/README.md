# Example: incompressible Euler flow around a Bézier hydrofoil, with adjoint gradients and a Lean proof

Water (ρ = 1, inviscid, incompressible) flows at U∞ = 1 past a hydrofoil of unit chord at α = 4°. The section is
NACA 4412, fitted by least squares with two degree-6 **Bézier** curves. The solver returns **lift, drag and
pitching-moment coefficients** and their **exact gradients with respect to every shape control point and the
angle of attack**. `simulate check` reports **VERIFIED**: 21 Lean theorems (plus 7 lemmas), a
Lean↔solver differential test (708 cases; 10,113 of 10,230 outputs bit-identical, the rest within 2e-16),
17 tests, a Taylor test with relative error about 1e-11, and validation against measured NACA 4412 data
(7 cases from NACA Reports 563 and 824, all within pre-registered tolerances; see [Validation](#validation-against-measured-naca-4412-data-validatepy--resultsvalidationjson)).

| | |
|---|---|
| ![geometry](results/geometry.png) | ![mesh](results/mesh.png) |
| ![Cp](results/cp.png) | ![pressure](results/pressure_field.png) |

## Results (160 × 48 O-grid, 23,041 unknowns)

| CL | CD | CM (c/4) | Γ | Newton | adjoint, 3 outputs × 11 parameters |
|---|---|---|---|---|---|
| **1.0261** | **0.00161** (numerical, see below) | −0.1292 | 0.5130 | 13 steps, \|R\| = 2e-14, 12 s | **1.0 s** |

Panel method on the identical Bézier geometry: CL = 1.0043. dCL/dα = 7.02 per radian (thin-airfoil theory
for a 12% section: 2π(1 + 0.77·0.12) ≈ 6.86).

### Gradients (`results/gradients.csv`; `y_upper[k]`, `y_lower[k]` are the ordinates of free control points P1..P5)

| parameter | value | dCL/dp | dCD/dp | dCM/dp |
|---|---|---|---|---|
| y_upper[0] (x=0) | 0.037593 | 0.62903 | −0.0056858 | 0.26348 |
| y_upper[1] (x=0.12) | 0.1008 | 0.81099 | 0.00041737 | 0.091702 |
| y_upper[2] (x=0.35) | 0.15288 | 1.063 | 0.0036441 | −0.15655 |
| y_upper[3] (x=0.6) | 0.079079 | 1.6866 | 0.0087131 | −0.50862 |
| y_upper[4] (x=0.82) | 0.054147 | 4.8617 | 0.015883 | −1.4758 |
| y_lower[0] (x=0) | −0.0402 | 0.36868 | 0.0054072 | 0.12042 |
| y_lower[1] (x=0.12) | −0.047101 | 0.49049 | 0.0011488 | 0.046995 |
| y_lower[2] (x=0.35) | −0.0033866 | 0.73057 | 0.00085586 | −0.095258 |
| y_lower[3] (x=0.6) | −0.015158 | 1.3295 | 0.0029796 | −0.34815 |
| y_lower[4] (x=0.82) | 0.00016917 | 4.6451 | 0.022668 | −1.3091 |
| alpha_deg | 4 | 0.1225 /deg | 0.00026557 /deg | −0.0026152 /deg |

![gradients](results/gradients.png)

As expected, lift is most sensitive to the aft control points: raising either surface near the trailing edge
adds camber there, which moves the Kutta condition.

### Gradient verification (`results/gradient_verification.csv`, all 33 components)

| check | max relative difference |
|---|---|
| adjoint vs. tangent (forward mode, an independent linear solve per parameter) | 2e-12 |
| adjoint vs. central finite differences (h = 1e-4, \|R\| < 1e-13), CL / CD / CM | 1e-6 / 4e-5 / 2e-7 |
| adjoint-system residual ‖Jᵀλ − ∂f/∂u‖ / ‖∂f/∂u‖ | 1e-13 |
| `simulate check` Taylor test (random direction, 40×16 grid), CL / CD | 3.5e-11 / 2.3e-11 |

### Grid convergence (`results/grid_convergence.csv`)

| grid | unknowns | CL | CD | Newton | solve | adjoint |
|---|---|---|---|---|---|---|
| 80 × 24 | 5,761 | 1.0363 | 0.00164 | 11 | 1.3 s | 0.12 s |
| 160 × 48 | 23,041 | 1.0261 | 0.00161 | 13 | 12 s | 0.9 s |
| 320 × 96 | 92,161 | 1.0195 | 0.00174 | 16 | 132 s | 8.9 s |
| panel method | — | 1.0043 | 0 (exact) | | | |

![convergence](results/convergence.png)

### About the drag

**Inviscid flow produces no drag.** This is d'Alembert's paradox: the exact Euler drag of any 2-D body in
steady flow is zero. The CD above is the **discretisation error** of the scheme. It is the small difference
between large leading-edge suction and pressure-side contributions (each about ±0.025 here), and it stays at
about 0.16% of the lift (L/D ≈ 600) on all three grids. That plateau points to the sharp trailing edge rather
than field resolution (see `LEARNINGS.md`). Its gradient is exact for the discrete model, but physically it is
the gradient of a numerical error.

A plain free-stream far field gave three times this drag (CD ∝ CL²). The vortex correction was the fix that
mattered, and the knowledge base now records it as a refuted/working pair. **For a real drag number, ask simulate
for a viscous model:** e.g. `simulate resume euler2d --prompt "couple an integral boundary layer
(Thwaites/Head + Squire–Young) at Re = 1e6 and give me viscous CD and its adjoint gradients"`.

## Validation against measured NACA 4412 data (`validate.py` → `results/VALIDATION.json`)

The model is inviscid, so it is validated on what potential flow sets: the zero-lift angle, the lift-curve slope
(which must lie *above* the measured one by the viscous reduction) and the pressure distribution at a given lift.
Tolerances were fixed in `validate.py` from the stated measurement uncertainty and the known inviscid-vs-viscous
differences before the comparison was run. (The inviscid slope at α = 4° was already known from the gradient
results above; the slope band comes from the expected viscous reduction, not from that number.) Data, citations and how the numbers were obtained: `data/SOURCES.md`.

| case | measured | Euler 160×48 | error | tolerance | |
|---|---|---|---|---|---|
| zero-lift angle, NACA R-563 (Pinkerton 1936, Table II) | −3.73° | −4.29° | 0.55° | 0.65° | pass |
| zero-lift angle, NACA R-824 (Abbott et al. 1945, p. 141, digitised) | −3.87° | −4.29° | 0.41° | 0.65° | pass |
| lift-curve slope, R-563, α₀ −4…6.4° | 0.1014 /° | 0.1234 /° | +21.7 % | 0 … +25 % | pass |
| lift-curve slope, R-824, α −2.2…2.9° (digitised) | 0.1097 /° | 0.1237 /° | +12.8 % | 0 … +25 % | pass |
| Cp at equal lift, c_l = 0.338 (R-563 Table I, 31 orifices, 0.02 ≤ x/c ≤ 0.6) | | | RMS 0.076 | 0.10 | pass |
| Cp at equal lift, c_l = 0.501 | | | RMS 0.083 | 0.10 | pass |
| Cp at equal lift, c_l = 0.677 | | | RMS 0.087 | 0.10 | pass |

![Cp validation](results/validation_cp.png)

![lift validation](results/validation_lift.png)

As expected of an inviscid model, the zero-lift angle is 0.4–0.55° too negative and the slope is 13–22 % too high:
the boundary layer decambers the section. Both are inside the tolerances, but the R-563 cases use most of them
(0.55 of 0.65°, +21.7 of +25 %). The variable-density-tunnel data of R-563 carry an induced-angle correction for an
aspect-ratio-6 wing that the author calls uncertain; R-824 notes that its two-dimensional slopes are higher. At equal
lift the forward pressure distribution matches to RMS 0.08 (max 0.25, at the nose, where the Bézier fit departs most
from NACA 4412).

**Informational, not validation cases** (outside an inviscid model; in `VALIDATION.json` → `informational`): at the
same angle the inviscid lift is 1.3–1.4× the measured lift and the Cp RMS error rises to 0.11–0.16. At α = 13.87°
(Coles & Wadcock 1979, trailing-edge separation, measured c_l = 1.67 from the TMR surface Cp) the Euler solver has no
steady state on this grid (Newton converges up to ~11°), and the panel method gives 2.17 on the same geometry. CD is
not compared: inviscid drag is zero. Grid sensitivity (160×48 → 320×96): slope 0.1234 → 0.1227 /°, zero-lift angle
unchanged (−4.289°).

`python validate.py` reads the cached solver runs in `results/validation_runs.json` (2 s). `python validate.py --rerun`
recomputes them (~6 min on CPU, half of it the fine grid). `simulate check` runs the cached version.

## The method

| | |
|---|---|
| equations | steady incompressible Euler as the steady state of Chorin's artificial compressibility: (1/β) p_t + ∇·u = 0, u_t + ∇·(u⊗u + pI) = 0 |
| discretisation | cell-centred finite volumes; central flux + scalar JST 4th-difference dissipation (smooth spectral radius) |
| wall | slip (pressure flux only), linear pressure extrapolation |
| far field | R = 30 c, Rusanov flux to free stream + point vortex at c/4 with **Γ = CL/2** (Kutta–Joukowski) and Bernoulli pressure; Γ is a global unknown solved together with the flow |
| mesh | O-grid: Bézier surface nodes (trailing-edge clustering), lines leave the wall normally and blend into radial lines; geometric radial stretching; **a differentiable function of the control points** |
| nonlinear solve | pseudo-transient continuation → Newton. Exact Jacobian: 75 coloured forward-mode JVPs (radius-2 cross stencil) + one dense row/column for Γ, sparse LU |
| gradients | exact **discrete adjoint**: one LU of the transposed Jacobian, one solve per output, one reverse sweep for λᵀ∂R/∂p. Mesh sensitivities are included automatically because the mesh is built inside the residual |

## What is proved in Lean (`proofs/Euler2D.lean`, plus the core library)

| theorem | statement |
|---|---|
| `flux_linear`, `numFlux_consistent`, `numFlux_conservative` | the flux is linear in the face normal; the central + JST flux of a uniform state is the physical flux; what leaves one cell enters its neighbour |
| `freestream_exact` | uniform flow is an exact discrete solution in every interior cell (via the GCL `closed_normals_sum_zero`) |
| `residual_conservation` | Σ residuals = far-field flux − wall flux (telescoping on the periodic O-grid) |
| `wall_no_penetration`, `uniform_pressure_zero_force`, `coeffs_rotation` | slip wall, force functional independent of the pressure level, (CL, CD) is a rotation of the force |
| `smoothAbs_hasDerivAt`, `lam_pos` | the residual is differentiable (hypothesis of the adjoint theorem); the dissipation coefficient is positive |
| `jst_dissipative` | the 4th-difference dissipation removes discrete energy: Σ w·δ⁴w = Σ (δ²w)² ≥ 0 |
| `farfield_divergence_free`, `farfield_irrotational` | the imposed far field (free stream + vortex) is an exact incompressible, irrotational flow |
| `foil_edges_fixed`, `foil_shape_derivative` | LE/TE never move; ∂(surface point)/∂(control point j) = Bernstein b_{6,j}(t) |
| `hydrofoil_adjoint` (← `Simulate.adjoint_gradient`) | the computed `f_p − λᵀR_p` with `R_uᵀλ = f_u` **is** the derivative of p ↦ f(u(p), p) for f = CL, CD, CM |

The Lean definitions are generic over the number type: they are proved over ℝ and also run on floats. The
**differential test** (`difftest.py` → `simulate check`) compares them with the solver's own `_flux`,
`farfield_state`, `residual` (whole grids), `outputs` and `surface` on 708 inputs, so the code that runs is
checked against the code that is proved. It caught all 7 planted transcription bugs, 5 of which passed every
numerical test (`proofs/PROOF.md` §11). Round-off and Newton convergence are checked numerically, not proved.

## Files and how to run

```
solver.py        the solver (torch float64), mesh, outputs, adjoint/tangent drivers
sim.py, sim.yaml simulate contract (CONFIGS: check 40x16, coarse 80x24, default 160x48, fine 320x96)
panel.py         Hess–Smith panel method (independent lift reference)
proofs/          Euler2D.lean (definitions generic over ℝ/Float + proofs + differential-test server), PROOF.md
difftest.py      case producer for the Lean↔solver differential test
tests/           12 verification tests + 5 differential-test/mutation tests (~40 s)
run_example.py   regenerates results/ (~6 min)
validate.py      validation against measured NACA 4412 data (data/, results/VALIDATION.json, validation_*.png)
data/            measured data + SOURCES.md (NACA R-563 tables, NACA R-824 digitised lift curve, Coles & Wadcock Cp)
results/         summary.json, gradients.csv, gradient_verification.csv, grid_convergence.csv, *.png
LEARNINGS.md     what building it taught (ingested into simulate's knowledge base)
```

```bash
simulate check examples/euler2d
simulate run  examples/euler2d --set alpha_deg=6 --config coarse
simulate grad examples/euler2d --of CL,CD --wrt y_upper,alpha_deg
.venv/bin/python examples/euler2d/run_example.py
```

```python
import sys; sys.path.insert(0, "examples/euler2d")
from solver import Config, Hydrofoil, baseline_params
h = Hydrofoil(Config(ni=160, nj=48)); p = baseline_params(h.cfg, alpha_deg=4.0)
Q, z, info = h.solve(p)
values, grads, _ = h.gradients(Q, z, p, ("CL", "CD"))   # grads["CL"]["y_upper"] -> tensor(5)
```
