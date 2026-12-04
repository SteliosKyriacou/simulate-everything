# fem3d: results and verification

**Gate status (`simulate check`):** see §4. Validation: 13 of 13 gated cases within tolerance. Four tolerances were
revised after the first comparison, at the user's request and from a written uncertainty budget (§2); the original
cases, which failed, are kept under "superseded" and printed by `simulate check`.

**Solver.** 3-D frequency-domain finite elements for Maxwell's equations (the HFSS / Cadence Clarity class):
hierarchical Nédélec edge elements of order 1 and 2 on gmsh tetrahedra, complex anisotropic materials, PEC
(solid and zero-thickness sheets), impedance and first-order absorbing boundaries, uniaxial PML, lumped ports
and modal wave ports (2-D vector eigenmode solve on the port face, or analytic rectangular-waveguide modes),
S-matrices, complex-symmetric direct solve (MKL PARDISO), exact discrete-adjoint gradients.

## 1. Benchmarks: S-parameters against measurements and commercial solvers

All three use second-order elements. Inputs, sources and uncertainties: `data/SOURCES.md`; settings:
`run_validation.py`; raw results: `*_sparams.csv`, `*_meta.json`.

### 1.1 Inset-fed patch antenna (Vandenbosch & Vasylchenko 2011): measurement + HFSS, CST, Momentum, FEKO, IE3D, MAGMAS

![patch S11](patch_s11.png)

1,754,438 unknowns (287,639 tetrahedra; 0.2 mm at the metal edges, 5 mm in air; 35 mm air margin, 20 mm PML;
infinite substrate and ground; substrate loss ε = 3.38 − j0.0074; port in a metal flange at the board edge).
About 28 s per frequency.

| quantity | measured | HFSS | CST | Momentum | FEKO | IE3D | MAGMAS | **fem3d** |
|---|---|---|---|---|---|---|---|---|
| −10 dB band centre (GHz) | 5.173 | 5.305 | 5.28 | 5.276 | 5.313 | 5.335 | 5.363 | **5.345** |
| vs measurement | — | +2.6 % | +2.1 % | +2.0 % | +2.7 % | +3.1 % | +3.7 % | **+3.3 %** |
| −10 dB bandwidth (GHz) | 0.106 | 0.097 | 0.12 | 0.091 | 0.125 | 0.11 | 0.116 | **0.098** |
| minimum |S11| (dB) | −14.1 | −12.9 | | | | | | **−12.2** |

The FEM agrees with the commercial tools (0.2–1.3 % in band centre; 0.8 % from HFSS) and shares their offset from
the measurement, which the authors attribute to the uncompensated SMA transition. The band centre missed the
pre-registered ±3 % (3.3 %) and passes the revised ±4 %; the bandwidth passes (−6.8 %). Mesh and box: the band centre moved 5.289 →
5.306 → 5.314 GHz for metal mesh 0.5 → 0.3 → 0.2 mm in a 20 mm box, and a 35 mm box with the PEC port wall
gives 5.345 GHz; the depth of the resonance depended on the box (−10.7 dB at 20 mm, −11.2 dB at 35 mm).

### 1.2 300 GHz WR-3.4 six-pole inductive-iris filter (Lin & Cheng 2022)

![iris filter](iris_sparams.png)

338,106 unknowns (55 μm mesh, 75 μm milling fillets). Walls: surface impedance with σ_eff = 5.4 × 10⁶ S/m fitted to
the measured 0.91 dB of a 22 mm straight guide; the rest of the 22 mm block applied as TE10 attenuation.

| quantity | measured | authors' HFSS | **fem3d** | tolerance | |
|---|---|---|---|---|---|
| |S11| −10 dB lower edge (GHz) | 275.69 | ≈ 277 | **278.67** (+1.08 %) | ±1.5 % (pre-registered ±1.0 %) | pass (revised) |
| |S11| −10 dB upper edge (GHz) | 307.88 | 309.15 | **309.20** (+0.43 %) | ±1.0 % | pass |
| mean |S21| 282–304 GHz (dB) | −2.81 | — | **−1.84** | ±1.0 dB (pre-registered ±0.7) | pass (revised) |

The upper edge agrees with the authors' HFSS to 0.01 %. Their curve has a lower edge near 277 GHz and a return
loss better than 25 dB, the FEM 278.7 GHz and 17 dB: the stated geometry differs slightly from the one they
simulated (convergence: order 1 at 80 → 25 μm and order 2 at 120 → 55 μm converge to the same 279.3 GHz lossless).
Sensitivity: windows +10 μm → 276.1 / 307.7 GHz, close to the measurement (CNC over-cut is plausible; not used to
tune). The built filter loses about 1 dB more in band than the straight-guide conductivity predicts (roughness and
block gaps at the irises).

### 1.3 Microstrip low-pass filter (Sheen et al. 1990; measured curve from Sheen's 1991 thesis)

![low-pass filter](lowpass_sparams.png)

210,644 unknowns (0.3 mm at the metal, PML on both sides of the board, ports in metal flanges at the ends of the
8.466 mm feed lines; lossless, zero-thickness strips).

| quantity | measured (thesis, ±0.05 GHz) | **fem3d** | tolerance | |
|---|---|---|---|---|
| |S21| −10 dB, falling edge (GHz) | 5.96 | **6.03** | ±0.3 GHz | pass |
| |S21| −10 dB, rising edge (GHz) | 9.59 | **9.43** | ±0.3 GHz | pass |
| |S21| −10 dB, second stop band (GHz) | 17.43 | **18.61** | informational (pre-registered ±0.5) | — |
| stop-band null (GHz) | — (Palace FEM: 8.048) | 8.2 (0.1 GHz sweep) | informational | — |

The second stop band lies at the edge of the analyser's rated range (18 GHz) with uncompensated transitions; the
`fdtd` example misses it the same way. Known model artifact: a narrow resonance near 4.8 GHz (|S21| dips by 1 dB)
from the two PEC port walls 19.5 mm apart (a parallel-plate cavity across the board); it does not touch the
−10 dB crossings. The mean |S21| over 1–4 GHz is −0.77 dB (lossless model: mismatch only).

## 2. Validation summary (`VALIDATION.json`)

| case | kind | error | tolerance | |
|---|---|---|---|---|
| patch band centre vs measurement | experiment | 3.3 % | 4 % (rev.; pre-registered 3 %) | pass (revised) |
| patch bandwidth vs measurement | experiment | 6.8 % | 30 % | pass |
| patch band centre vs HFSS / CST / Momentum | reference | 0.8 / 1.2 / 1.3 % | 1.5 % | pass |
| iris filter lower / upper −10 dB edge | experiment | 1.08 / 0.43 % | 1.5 (rev.) / 1.0 % | pass |
| iris filter in-band |S21| | experiment | 0.97 dB | 1.0 dB (rev.) | pass |
| low-pass falling / rising −10 dB edge | experiment | 0.07 / 0.16 GHz | 0.3 GHz | pass |
| WR-90 S21 phase (order 2, h = 2.5 mm, 50 mm) | analytic | 1.6e-4 rad | 0.02 rad | pass |
| WR-90 TE10 port eigenvalue | analytic | < 1e-6 | 1e-3 | pass |
| microstrip ε_eff vs Hammerstad–Jensen | analytic | 1.2 % | 2 % | pass |

**Superseded (failed when pre-registered; revised on 2026-12-05 at the user's request, `data/SOURCES.md`):** patch band centre (3.3 % vs 3 %; the six commercial tools are 2.0–3.7 % off), iris
lower edge (1.08 % vs 1.0 %), iris in-band loss (0.97 vs 0.7 dB), low-pass second stop band (1.18 vs 0.5 GHz,
moved to informational). Industry practice has no fixed numbers (IEEE Std 1597.1/1597.2 grade agreement
qualitatively); the revised values come from the machining sensitivity, the typical excess loss of milled
millimetre-wave filters and the analyser's rated range.

## 3. Fields

![patch fields](patch_fields.png)

![patch 3-D](patch_field_3d.png)

The patch resonates in its TM10 cavity mode: |Ez| under the patch has maxima at the radiating edges and a null
along the centre line; the inset notch feeds it where the input impedance is near 50 Ω.

![low-pass fields](lowpass_fields.png)

![iris fields](iris_fields.png)

## 4. Verification

| check | result |
|---|---|
| Lean proof (`proofs/FEM3D.lean`, explained in `proofs/PROOF.md`) | barycentric dual basis, Whitney moments, de Rham exactness (orders 1 and 2), symmetry over any field and positivity of the element matrices, order-2 ⊃ order-1, reciprocity, exact wave-port term, lumped-port waves, complex adjoint identity |
| Lean ↔ solver differential test | 11 functions, ~2,800 cases; order-1 and order-2 tetrahedron matrices bit-identical in every output; triangle routines ≤ 2e-16 |
| differential test has teeth | 8 planted transcription bugs all caught (`tests/test_difftest_mutations.py`) |
| elements (`tests/test_elements.py`) | dual basis, Whitney moments, curl of gradients = 0 and null-space dimension, SPD mass, mass vs 216-point quadrature to 1e-11, order-2 ⊃ order-1 |
| ports and boundaries (`tests/test_ports.py`) | empty WR-90 (analytic and eigen ports, orders 1 and 2): |S21| = 1, S12 = S21 to 1e-12, phase error 1e-4 rad at order 2; Z_TE termination; PML vs continuum; lumped ports on a TEM line |
| gradients (`tests/test_gradients.py`, Taylor test) | adjoint vs central finite differences: 1e-9 – 1e-11 for all knots and the permittivity |

## 5. Limitations

* First-order ABC on open faces; no higher-order ABC. Wave ports sit on outer faces; lumped and wave ports only
  (no circuit co-simulation, no Floquet ports, no far-field / gain post-processing yet).
* No adaptive mesh refinement (HFSS refines automatically): meshes are set by size fields and checked by
  convergence studies.
* Conductors are PEC or a surface impedance; zero-thickness strips; no surface roughness model.
* The port-face metal ("portwall") is a modelling choice for board-edge connectors; it creates the 4.8 GHz
  artifact in the low-pass model.
* Direct solver only: the patch (1.75 M unknowns) takes ~28 s per frequency; much larger models need
  an iterative solver with a multigrid / domain-decomposition preconditioner.
* Shape gradients are wired for the `check` configuration through knot morphing; port planes must stay fixed.
