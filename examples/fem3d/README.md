# fem3d: 3-D frequency-domain finite-element EM solver (HFSS / Cadence Clarity class)

A full-wave Maxwell solver on unstructured tetrahedral meshes (gmsh) in PyTorch float64 / complex128, with an
Intel MKL PARDISO direct solve. It computes S-parameters of 3-D structures — waveguide components, planar circuits,
antennas — and their **exact discrete-adjoint gradients** with respect to geometry and materials.

- **Elements:** hierarchical Nédélec edge elements, first order (Whitney) and second order (20 per tetrahedron, the
  HFSS default kind); exact element matrices.
- **Materials and boundaries:** complex anisotropic εr, μr (lossy dielectrics); PEC, including zero-thickness
  metal; surface impedance (good conductors) and first-order absorbing boundaries; uniaxial PML.
- **Ports:** modal wave ports (2-D vector eigenmode solve on the port face, or analytic waveguide modes), lumped
  ports, de-embedding.
- **Verification:** a Lean 4 proof of the element and port formulas, tied to the code by a bit-level differential
  test; validation against three measured benchmarks and six commercial solvers.

| measured patch antenna vs HFSS, CST, Momentum, FEKO, IE3D, MAGMAS | 300 GHz waveguide iris filter |
|---|---|
| ![patch](results/patch_s11.png) | ![iris](results/iris_sparams.png) |
| ![low-pass](results/lowpass_sparams.png) | ![patch field](results/patch_field_3d.png) |

## Results (`results/REPORT.md`)

| benchmark (measured data) | quantity | measured | fem3d | commercial tools | tolerance |
|---|---|---|---|---|---|
| inset-fed patch, RO4003 (Vandenbosch & Vasylchenko 2011) | −10 dB band centre | 5.173 GHz | 5.345 GHz (+3.3 %) | HFSS 5.305, CST 5.28, Momentum 5.276 (+2.0 … +3.7 %) | 3 % — **outside** |
| | bandwidth | 0.106 GHz | 0.098 GHz | 0.091 – 0.125 | 30 % — pass |
| | band centre vs HFSS / CST / Momentum | | 0.8 / 1.2 / 1.3 % | | 1.5 % — pass |
| 300 GHz WR-3.4 iris filter (Lin & Cheng 2022) | |S11| −10 dB edges | 275.7 / 307.9 GHz | 278.7 / 309.2 GHz | HFSS upper edge 309.15 | 1.5 %* / 1 % — pass |
| | in-band |S21| | −2.81 dB | −1.84 dB | | 1.0 dB* — pass |
| microstrip low-pass filter (Sheen 1990/1991) | |S21| −10 dB edges | 5.96 / 9.59 GHz | 6.03 / 9.43 GHz | | 0.3 GHz — pass |

\* Revised after the first comparison at the user's request, from a written uncertainty budget; the original
pre-registered cases (iris lower edge ±1 %, in-band loss ±0.7 dB, low-pass second stop band ±0.5 GHz) failed and are
kept as "superseded" in `results/VALIDATION.json` (see `data/SOURCES.md`).

Field plots: `results/patch_fields.png`, `results/lowpass_fields.png`, `results/iris_fields.png`.

## Run it

```bash
simulate check examples/fem3d          # Lean + PROOF.md + differential test + tests + validation + Taylor test

cd examples/fem3d
python run_validation.py iris          # 300 GHz iris filter, 338k unknowns, ~12 min
python run_validation.py lowpass       # microstrip low-pass, 211k unknowns, ~15 min
python run_validation.py patch         # patch antenna, 1.75M unknowns, ~25 min
python validate.py                     # compare with data/ -> results/VALIDATION.json
python make_figures.py                 # S-parameter and field figures
```

From Python (the simulate contract; the `check` structure is a WR-90 iris + dielectric slab):

```python
import sim
p = sim.default_params()                            # {"knots": iris / slab plane coordinates, "eps": slab eps_r}
out = sim.simulate(p)                               # {"S11_dB", "S21_dB", "S11_re", ...} at 10 GHz
g = sim.gradients(p, ["S21_dB"], ["knots", "eps"])  # exact adjoint, one backward solve per output
```

Building your own structure: `geometry.py` (gmsh builders: waveguide filters, open planar circuits with PML and
wave ports), `problem.Problem(mesh, materials, pec=..., impedance=..., ports=[WavePort | LumpedPort], pml=...,
order=2).sparams(freq)`.

## Verification

| check | result |
|---|---|
| Lean proof (`proofs/FEM3D.lean`, explained in `proofs/PROOF.md`) | dual barycentric basis, Whitney moments, de Rham exactness (no spurious modes) at orders 1 and 2, symmetric (any field) and positive semi-definite element matrices, order 2 ⊃ order 1, S-matrix reciprocity, exact modal port term, lumped-port waves, complex adjoint identity |
| Lean ↔ solver differential test | 11 functions, ~2,800 cases; every order-1 and order-2 tetrahedron matrix entry bit-identical |
| the differential test has teeth | 8 planted transcription bugs all caught |
| analytic cases | empty WR-90: phase error 1.6e-4 rad over 50 mm (order 2), S12 = S21 to 1e-13; TE10 port β exact to 1e-6; ε_eff vs Hammerstad–Jensen 1.2 %; PML reflection vs continuum theory; lumped ports on a TEM line |
| gradients | adjoint vs central finite differences 1e-9 – 1e-11 (Taylor test in `simulate check`) |

## Limitations

First-order ABC only; no adaptive mesh refinement, Floquet ports, far-field post-processing or circuit
co-simulation yet; direct solver only (largest run here: 1.75M unknowns on a 62 GB, 32-core workstation, ~28 s per frequency); conductors are PEC or surface
impedance with zero-thickness strips. Details: `results/REPORT.md` §5 and `NOTES.md`.
