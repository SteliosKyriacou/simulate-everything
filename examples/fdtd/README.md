# Example: a general 3-D FDTD Maxwell solver, verified in Lean and validated on a measured microstrip filter

> **Status: NOT VERIFIED. Validation passes 7 of 11 cases; every other gate step passes.** This example is
> kept on purpose. It shows what the harness does when a simulator misses part of its experimental benchmark:
> the gate reports the misses, the tolerances stay as they were set, and the audit is published with the result.
> See [What it would take to pass](#what-it-would-take-to-pass).

A full-wave Yee FDTD solver in PyTorch float64 that runs on the GPU or CPU (`fdtd.py`). It handles conductors
with a Crank–Nicolson loss term, dielectrics, non-cubic cells (finite-integration form), PEC walls and
zero-thickness PEC sheets, lumped ports, a convolutional PML, on-the-fly DFTs, and exact z-domain network
extraction. Gradients are exact: reverse mode through the checkpointed time loop, or the frequency-domain
reciprocity adjoint. The Lean file `proofs/FDTD.lean` (58 theorems and lemmas) proves the update rules, and a
differential test bit-checks them against the running code. `validate.py` compares the solver with Sheen et
al.'s measured microstrip filter (1990).

**Showcase application:** topology optimisation of a two-port capacitor. Every cell of a 2 × 2 × 0.5 mm box
is air or copper, and the optimiser has 16,000 design variables (`capacitor.py`, `optimize.py`).

| validation: Sheen et al. (1990) low-pass filter | showcase: optimised capacitor (175 fF at 5 GHz) |
|---|---|
| ![filter](results/validation_lowpass.png) | ![capacitor](results/best_design.png) |

## Run (from the repository root)

```bash
simulate check examples/fdtd                    # Lean + PROOF.md + difftest + tests + validation + Taylor test
cd examples/fdtd
python validate.py                              # Sheen filter, line, cavity -> results/VALIDATION.json (~10 s GPU)
simulate run . ; simulate grad .                # the capacitor contract (sim.py): C, G, Q and dC/drho
python optimize.py --iters 400 --rmin 3 --move 0.2 --beta "0:1,100:2,160:4,220:8,280:16,340:32" --out results/opt_slow
python render.py results/opt_slow ; python analysis.py results/opt_slow
```
`FDTD_DEVICE=cpu` forces the CPU.

```python
import microstrip as ms                          # planar circuits on fdtd.py
r = ms.lowpass_sparams([5e9, 7e9], nsteps=6000)  # complex S11, S21 of the Sheen filter
```

## Validation (`results/VALIDATION.json`, sources in `data/SOURCES.md`)

The tolerances were fixed from the measurement and trace uncertainties before the errors were computed.

| case | kind | measured / reference | computed | error | tolerance | |
|---|---|---|---|---|---|---|
| filter, lower stop band −10 dB edge (falling) | experiment | 5.41 GHz | 5.91 GHz | 0.50 GHz | 0.3 GHz | **fail** |
| filter, lower stop band −10 dB edge (rising) | experiment | 9.21 GHz | 9.28 GHz | 0.07 GHz | 0.3 GHz | ok |
| filter, upper stop band −10 dB edge | experiment | 16.63 GHz | 17.83 GHz | 1.20 GHz | 0.5 GHz | **fail** |
| filter, mean \|S21\| 0.5–4.5 GHz | experiment | −0.27 dB | −0.67 dB | 0.40 dB | 1 dB | ok |
| filter, mean \|S21\| 10.5–14.5 GHz | experiment | −1.11 dB | −1.03 dB | 0.08 dB | 1 dB | ok |
| filter, mean \|S21\| in the stop band 6.5–8 GHz | experiment | −33.7 dB | −33.3 dB | 0.4 dB | 6 dB | ok |
| filter edges vs Sheen's own FDTD (falling / rising) | reference | 5.21 / 8.66 GHz | 5.91 / 9.28 GHz | 0.70 / 0.62 GHz | 0.3 GHz | **fail** |
| feed-line εeff at 2 GHz vs Hammerstad–Jensen | reference | 1.881 | 1.909 | 1.5 % | 2 % | ok |
| εr = 2.2 cavity TE101, non-cubic cells, vs continuum | analytic | | | 0.29 % | 1 % | ok |
| same, vs the exact Yee dispersion relation | analytic | | | 2e-15 | 1e-9 | ok |

**7 of 11 cases pass. The four failures are reported as they came out, and the tolerances were not
re-tuned.** A set-up audit found no error (`results/REPORT.md` §8). It covered four things:
- the dimensions, checked against three independent sources;
- the reference planes and source, whose position, pulse width and probe planes change the edges by
  ≤ 0.01 GHz;
- grid convergence (×2);
- the boundaries.

On the same geometry the solver agrees with openEMS within 0.5 % on the stop-band null (8.00 vs 8.04 GHz),
1.7 % on the −3 dB corner and 0.01 dB in the pass band. Palace (FEM) puts the null at 8.05 GHz. The
disagreement is with the 1990 curves as publicly available: a coarse 9-vertex re-trace of the measurement,
and Sheen's own FDTD, which is itself 0.2–0.9 GHz from his measurement.

### What it would take to pass
The set-up audit points to the benchmark data, not the solver. The next steps, in order:
1. **Get Sheen's original measured curve** (IEEE Trans. MTT 38(7), 1990, Fig. 9, or Sheen's MIT thesis) and
   digitise it densely with a stated uncertainty. The 9- to 11-vertex re-trace used now cannot place a −10 dB
   edge to 0.3 GHz. If the failures persist against the original curve, check the remaining set-up details
   against Sheen's text: strip thickness and placement, and the source model.
2. **Or add a second measured planar benchmark** with machine-readable data. Good candidates are published
   S-parameter measurements of a microstrip stub or patch circuit with the board stack-up fully specified.
3. **Keep the openEMS and Palace agreement** (now informational) as gated `reference` cases once a sound
   experiment is in place. It already shows that the discretisation is right to about 1 %.

## Verification

| check | result |
|---|---|
| Lean: Yee curls are exact transposes, Gauss law, Poynting identity (also with ε and non-cubic cells), CFL stability, CN update, CPML algebra, DFT, reciprocity, adjoint | 58 theorems and lemmas, standard axioms only |
| Lean ↔ solver differential test, 944 cases | Yee step, CPML step (6840 outputs) and edge assembly bit-identical; all within 3e-15 |
| planted transcription bugs caught by the differential test | 9/9 (2 of them pass every numerical test) |
| discrete Poynting identity on the solver's step: lossy metal / lossy dielectric on non-cubic cells | < 1e-12 |
| FDTD-DFT vs an independent sparse-LU FDFD solve | 8.5e-9 (16000 steps) |
| cavity frequency vs the discrete dispersion relation | 2e-15 |
| exact discrete adjoint vs finite differences (Taylor test) | 4e-10 |

## The showcase result (`results/REPORT.md` §1–7)
- The best design gives **175 fF at 5 GHz** (140 fF electrostatic) with 34 % metal, gaps of 100–150 µm and no
  short. Refining the grid to h/2 gives 161 fF. Animation: `results/opt_slow/optimisation.gif`.
- On gradients: the reciprocity adjoint costs 1.1× a forward run with < 1 % error. The exact discrete adjoint
  costs 6.3× with 2e-8 error. Optimise with the first, certify with the second.
- An honest negative result: an equal-volume interdigitated comb beats the optimised design (188 vs 153 fF on
  the robust objective). Starting from noise reaches local optima.

## Files
`fdtd.py` is the solver. `microstrip.py` builds planar circuits and S-parameters (validation). `capacitor.py`,
`optimize.py`, `mma.py`, `analysis.py`, `render.py`, `verify_design.py`, `dcsolve.py` and `analysis_cube.py`
make up the capacitor application. `reference.py` holds independent FDFD and electrostatic solvers for the
tests. `sim.py` and `sim.yaml` implement the simulate contract (the capacitor). `difftest.py` is the Lean case
producer. `validate.py` and `data/` hold the benchmark. `proofs/` holds `FDTD.lean` and `PROOF.md`.
`NOTES.md` records the design decisions and `LEARNINGS.md` the lessons learned.

## Limitations
- The measured benchmark agrees on levels and on the upper edge of the first stop band. It disagrees by
  0.5 GHz (lower edge) and 1.2 GHz (second stop band), beyond the stated tolerances; see above.
- No conductor or dielectric loss in the microstrip model. Strips have zero thickness, and the stair-cased
  geometry sits on Sheen's 3-cell substrate grid.
- The CPML is verified by measurement (line, enlarged-boundary test), not by proof. Energy stability with
  dielectrics, non-cubic cells or the PML is not proved; only the energy *identity* is (`proofs/PROOF.md` §0).
- Capacitor: the skin effect is unresolved (50 µm cells), so Q is not a conductor-loss prediction. The
  minimum gap holds only in the robust (eroded/dilated) sense.
