# rans3d: GPU RANS-SST solver with exact discrete-adjoint gradients

> **Status: NOT VERIFIED. Validation passes 10 of 11 cases; every other gate step passes.** The one miss is
> the measured Cp at η = 0.90 on the ONERA M6 (RMS error 0.103 against a pre-registered 0.08), and 82 % of it
> comes from a single leading-edge pressure tap. A grid with 3× finer leading-edge spacing did not remove it.
> The tolerance stays as it was set. See
> [What it would take to pass](#what-it-would-take-to-pass).

A steady, compressible **3-D RANS** solver with the **Menter SST-2003 k-ω** model on structured hexahedral
blocks. It uses cell-centred finite volumes (Roe + MUSCL/van Albada, Green–Gauss viscous terms) and a
pseudo-transient Newton–Krylov method with exact AD Jacobian-vector products and a multigrid / line-implicit
preconditioner. Everything runs on the GPU in PyTorch float64. Gradients of the outputs are **exact discrete
adjoints**, taken through the residual, the mesh and the geometry parameterisation.

**Example application:** the ONERA M6 wing (M = 0.8395, α = 3.06°, Re_MAC = 11.72 × 10⁶, AGARD AR-138 test 2308).
The wing surface is a NURBS with 24 × 5 control points and rational weights, and a differentiable O-H mesh is
built from it. The solver returns CL, CD (pressure + friction) and CM, plus their gradients with respect to all
360 control-point coordinates and 120 weights.

| | |
|---|---|
| ![Cp vs experiment](results/cp_stations.png) | ![NURBS control net and mesh](results/coarse_geometry_mesh.png) |

## Run it

From the repository root (an NVIDIA GPU is needed for the wing cases; the Lean and differential tests run on CPU):

```bash
simulate check examples/rans3d          # Lean + PROOF.md + differential test + tests + validation + Taylor test

cd examples/rans3d
python run_case.py check                # 9k cells, M 0.5 (first cell 3 mm): ~2 min
python run_case.py coarse               # 121k cells, M6 conditions: ~13 min
python run_case.py default              # 0.97M cells, y+ ~ 1: ~7 h on an RTX 4070 Ti (12 GB)
python run_grad.py coarse 2             # adjoint gradients + tangent and FD checks along 2 random directions
python postprocess.py coarse --csv      # compact Cp / coefficient data from results/coarse_solution.pt
python validate.py                      # compare cached results with data/ -> results/VALIDATION.json
python flatplate.py 2                   # NASA TMR turbulent flat plate (224 x 128), ~8 min
python difftest.py | head               # differential-test cases (bit patterns) sent to Lean
```

From Python (the simulate solver contract):

```python
import sim
p = sim.default_params()                                   # {"cp": (24, 5, 3), "weights": (24, 5)}
out = sim.simulate(p, sim.CONFIGS["coarse"])               # {"CL", "CD", "CM", "CD_p", "CD_f", ...}
g = sim.gradients(p, ["CL", "CD"], config=sim.CONFIGS["coarse"])   # g["CD"]["cp"]: (24, 5, 3)
```

## Validation (`results/VALIDATION.json`)

Default grid (0.97M cells). The tolerances were fixed before the comparison; the reasoning is in `validate.py`
and `results/REPORT.md`.

| case | data | error | tolerance | |
|---|---|---|---|---|
| Cp, η = 0.20 / 0.44 / 0.65 / 0.80 | AGARD AR-138 test 2308 (measured) | RMS ΔCp 0.075 / 0.064 / 0.054 / 0.069 | 0.08 | pass |
| Cp, η = 0.90 | AGARD AR-138 (measured) | RMS ΔCp 0.103 | 0.08 | **outside** |
| Cp, η = 0.96 / 0.99 | AGARD AR-138 (measured) | RMS ΔCp 0.037 / 0.080 | 0.12 | pass |
| CL = 0.2781 | NASA TMR, SA-neg, FUN3D 60.8M points: 0.2711 | +2.6 % | 6.1 % | pass |
| CD = 0.01896 | NASA TMR, SA-neg, FUN3D 60.8M points: 0.01704 | +11.2 % | 31 % | pass |
| flat plate Cf(x = 0.97) | NASA TMR SST, CFL3D 545×385 | −1.6 % | 3 % | pass |
| flat plate Cf(x), 0.1 ≤ x ≤ 2 | NASA TMR SST, CFL3D 545×385 | 1.8 % RMS | 5 % | pass |

The force references are a different turbulence model (no SST data exist for this wing), and CD is not
grid-converged (−17 % from the coarse to the default grid).

**The flat-plate distribution was a setup error, now fixed.** The previous gate failed it (14.4 % RMS): the plate
block ended at x = 2 with the free-stream far-field boundary, whose ghost state cut through the boundary layer.
TMR uses a pressure outlet there; with the new subsonic pressure-outlet boundary type (`rans.OUT`) the error is
−1.3 % to −2.2 % along the whole plate. The tolerance did not change.

### What it would take to pass
At η = 0.90 the upper-surface tap at x/c = 0.00184 measures Cp = −0.18; the solver gives +0.44 there. Without
that tap the station's RMS error would be 0.044. The tap reads the same as the station's next tap
(x/c = 0.0063), while the neighbouring stations measure +0.30 (η = 0.80) and +0.23 (η = 0.96) at nearly the same
chord position, close to what the solver computes there (+0.41, +0.41). Both public copies of the data agree, and
the comparison itself was audited (chord from the wall nodes, station position, Cp normalisation,
interpolation; `results/REPORT.md`). What has been tried:
* **The tip cap.** The old parabolic cap had warped wall cells with y+ of 30–600. It was replaced by the tip section
  revolved about its chord line (cap y+ median 0.6). Stations 6 and 7 and CL improved; η = 0.90 moved only from
  0.104 to 0.103.
* **The leading edge.** A 1.07M-cell grid (`fine_le`) moves the first upper wall node from x/c 1.25e-3 to 4.2e-4
  (2 node intervals instead of 1 below 0.3 % chord). It does not converge: the residual stalls at ~1e-3, held by
  a few cells at the leading edge of the zero-thickness slit beyond the tip (`NOTES.md`). Its surface solution is
  nevertheless almost settled, and there the tap moves only from +0.44 to +0.37 (measured −0.18). The station RMS
  becomes 0.091, still outside, while η = 0.20 rises to 0.080. It is not used for validation.

The next steps:
1. **A converging leading-edge grid.** A C-H topology (or a slit that does not inherit the wing's LE clustering)
   would remove the stall, and would also sharpen the outboard shock (taps at x/c 0.30–0.34 have errors of
   about 0.1). The `fine_le` result suggests it would not by itself bring the tap within reach.
2. **Check the tap against the original record.** The AGARD AR-138 tables (scanned pages at NPARC) and other
   runs of the same model at nearby conditions would show whether tap 45 of section 5 behaves like its
   neighbours. Only documented evidence of a faulty tap would justify a superseded case; the tolerance is not
   the thing to change.

## Verification

| check | result |
|---|---|
| Lean proof (`proofs/RANS3D.lean`, explained in `proofs/PROOF.md`) | 87 theorems and 6 helper lemmas (96 audited declarations), no sorry/axiom: NURBS and Cox–de Boor, hexahedral GCL, Roe consistency and conservation, viscous dissipation, smooth switches, SST bounds, CL/CD/CM, adjoint gradient |
| Lean ↔ solver differential test (`difftest.py`) | 14 functions, 4,181 cases on the solver's own functions; all agree to ≤ 4.1e-16 (scaled), 21,816 of 24,133 outputs bit-identical |
| the differential test has teeth | 8 planted transcription bugs all caught (`tests/test_difftest_mutations.py`) |
| MMS (full RANS + SST) | truncation order 2.1–2.6 (mean flow), 1.0 (k, ω) |
| free stream, GCL, conservation | residual of uniform flow ≤ 1e-12 × area; Σ R = boundary fluxes to 1e-12 |
| Newton convergence | residual 1.6e-11 (coarse), 9.8e-11 (default) |
| gate (`simulate check`, last run) | Lean, PROOF.md, differential test, 27 tests, Taylor test: pass. Validation: 10 of 11 cases (η = 0.90 Cp outside) |
| adjoint gradients | adjoint = tangent (forward mode) to 1e-10; Taylor test (`simulate check`, all 480 parameters, check grid): min relative error vs central FD 4.9e-6 (CL), 1.5e-6 (CD); with the revolved tip cap the errors fall like h² down to h = 3e-3, plateau near 1e-3 to 5e-4 between h = 1e-3 and 1e-4, then drop |

## Files

| file | content |
|---|---|
| `rans.py` | finite-volume residual: Roe + MUSCL (log ρ, log p), viscous terms, SST-2003, boundary ghosts |
| `solver.py` | Newton–Krylov, colour-probed multigrid preconditioner, GMRES, adjoint and tangent solves |
| `nurbs.py`, `mesh.py` | Cox–de Boor / NURBS; ONERA D section fit, M6 planform, O-H mesh, wall distance |
| `wing.py`, `sim.py` | design → mesh → flow → CL/CD/CM and adjoint gradients; the simulate solver contract |
| `mms.py`, `flatplate.py` | manufactured solution; NASA TMR flat plate |
| `difftest.py`, `validate.py` | Lean differential-test cases; validation against `data/` |
| `proofs/`, `tests/`, `data/`, `results/` | Lean proof, pytest suite, benchmark data (`data/SOURCES.md`), results (`results/REPORT.md`) |

## Limitations

- The default 0.97M-cell grid is not grid-converged for drag, and it under-resolves the leading edge and the
  outboard shock.
- The O-H topology has no wake cut. The tip is modelled as the tip section revolved about its chord line, and
  the wing mesh has skewed cells at the swept LE and the sharp TE. Strong LE clustering stalls the solver in the
  slit beyond the tip.
- k and ω are convected at first order, and max/min/|·| are smoothed (≤ 0.5 % model change). There is no
  transition model, and the flow is assumed steady.
- Boundaries: free-stream far field (ghost state, no characteristic treatment), symmetry, wall, slit, subsonic
  pressure outlet.
- Shape changes above about 1 mm near the sharp TE can produce self-intersecting designs.
- The solver runs in eager PyTorch fp64: a 1M-cell solve takes hours on a 12 GB consumer GPU.

See `NOTES.md` for design decisions and `LEARNINGS.md` for what worked and what did not.
