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
| inset-fed patch, RO4003 (Vandenbosch & Vasylchenko 2011) | −10 dB band centre | 5.173 GHz | 5.345 GHz (+3.3 %) | HFSS 5.305, CST 5.28, Momentum 5.276 (+2.0 … +3.7 %) | 4 %* — pass |
| | bandwidth | 0.106 GHz | 0.098 GHz | 0.091 – 0.125 | 30 % — pass |
| | band centre vs HFSS / CST / Momentum | | 0.8 / 1.2 / 1.3 % | | 1.5 % — pass |
| 300 GHz WR-3.4 iris filter (Lin & Cheng 2022) | |S11| −10 dB edges | 275.7 / 307.9 GHz | 278.7 / 309.2 GHz | HFSS upper edge 309.15 | 1.5 %* / 1 % — pass |
| | in-band |S21| | −2.81 dB | −1.84 dB | | 1.0 dB* — pass |
| microstrip low-pass filter (Sheen 1990/1991) | |S21| −10 dB edges | 5.96 / 9.59 GHz | 6.03 / 9.43 GHz | | 0.3 GHz — pass |

\* Revised after the first comparison at the user's request, from a written uncertainty budget; the original
pre-registered cases (patch band centre ±3 %, iris lower edge ±1 %, in-band loss ±0.7 dB, low-pass second stop
band ±0.5 GHz) failed and are kept as "superseded" in `results/VALIDATION.json`, where `simulate check` prints
them (see `data/SOURCES.md`).

## Comparison with commercial tools

**Same antenna, six commercial solvers.** Vandenbosch & Vasylchenko (2011) built one inset-fed patch on RO4003,
measured it, and simulated it with six commercial tools from their published dimensions. fem3d was run on the same
dimensions (second-order elements, 1.75 M unknowns, infinite substrate, PML):

| solver | method | −10 dB band (GHz) | band centre | vs measured | vs fem3d | bandwidth | min |S11| |
|---|---|---|---|---|---|---|---|
| measurement | — | 5.120 – 5.226 | 5.173 | — | −3.2 % | 0.106 | −14.1 dB |
| Momentum (Keysight ADS) | MoM, layered 2.5-D | 5.230 – 5.321 | 5.276 | +2.0 % | −1.3 % | 0.091 | |
| CST MWS | FIT, 3-D | 5.220 – 5.340 | 5.280 | +2.1 % | −1.2 % | 0.120 | |
| HFSS (Ansys) | FEM, 3-D | 5.256 – 5.353 | 5.305 | +2.6 % | −0.8 % | 0.097 | −12.9 dB |
| FEKO (Altair) | MoM, 3-D | 5.250 – 5.375 | 5.313 | +2.7 % | −0.6 % | 0.125 | |
| IE3D (Mentor/Siemens) | MoM, layered 2.5-D | 5.280 – 5.390 | 5.335 | +3.1 % | −0.2 % | 0.110 | |
| MAGMAS (KU Leuven) | MoM, layered 2.5-D | 5.305 – 5.421 | 5.363 | +3.7 % | +0.3 % | 0.116 | |
| **fem3d** | **FEM, 3-D (Nédélec order 2)** | **5.296 – 5.394** | **5.345** | **+3.3 %** | — | **0.098** | **−12.2 dB** |

fem3d lies inside the commercial spread (5.276 – 5.363 GHz, i.e. ±0.8 % about its centre): 0.8 % from HFSS,
1.2–1.3 % from CST and Momentum, 0.2–0.6 % from IE3D, FEKO and MAGMAS. Its bandwidth (0.098 GHz) and resonance
depth (−12.2 dB) are closest to HFSS (0.097 GHz, −12.9 dB), the other 3-D FEM. All tools, fem3d included, are
2–4 % above the measurement, which contains an uncompensated SMA transition (the authors' explanation).

What the remaining 0.8 % to HFSS comes from (setup, not physics): the chapter does not give the HFSS set-up.
fem3d's port face carries a metal flange around the wave-port window; with an absorbing boundary there instead
(the usual HFSS radiation-box set-up), the same model gave 5.306–5.314 GHz, i.e. HFSS's 5.305 GHz within 0.2 %.

**Other structures.** On the 300 GHz iris filter the upper −10 dB edge agrees with the authors' HFSS result to
0.01 % (309.20 vs 309.15 GHz). On the microstrip low-pass filter the stop-band null is 8.2 GHz on a 0.1 GHz sweep
(Palace FEM: 8.048 GHz, openEMS FDTD: 8.04 GHz).

**What the commercial tools have that fem3d does not (yet):** automatic adaptive mesh refinement (HFSS), iterative
and domain-decomposition solvers for very large models, finite-thickness and rough conductor models, Floquet ports
and far-field / gain post-processing, circuit co-simulation and a GUI. **What fem3d has that they do not:** a
machine-checked proof of the discretisation (Lean, tied to the running code bit for bit) and exact adjoint gradients
of every S-parameter with respect to geometry and materials, open source.

Field plots: `results/patch_fields.png`, `results/lowpass_fields.png`, `results/iris_fields.png`.

## Showcase: inductor topology optimisation (`results/inductor/INDUCTOR.md`)

Two-port inductor with both terminals on the same side, optimised from a random density field with the exact
discrete adjoint: 9,000 voxels, 230k unknowns, 440 MMA iterations (`inductor.py`, `optimize_inductor.py`; GIF
with every iteration: `results/inductor/opt_gentle/optimisation.gif`). The copper design reaches 4.36 nH at 1 GHz
(4.61 nH with second-order elements). It matches a 2 × 2-wire perimeter loop with a quarter of the copper, but a perimeter
loop made of the same 1-voxel wire gives 5.64 nH, so the optimiser stopped in a local optimum. The write-up covers
six formulations and why five of them failed.

![inductor](results/inductor/inductor_design.png)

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
