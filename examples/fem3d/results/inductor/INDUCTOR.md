# Inductor topology optimisation with fem3d (adjoint, random start)

**Task.** Topology-optimise a two-port inductor whose two terminals are on the **same side**, using the exact
discrete adjoint of the fem3d FEM solver, starting from a **random density field** (as the fdtd capacitor did).

**Short answer.**

| design (all at 1 GHz) | copper | L, FEM order 1 | L, FEM order 2 | L, FEM half voxel | L, FDTD | Q (FEM) | self-resonance |
|---|---|---|---|---|---|---|---|
| **topology-optimised, random start** | 104 voxels (1.2 %) | **4.36 nH** | **4.61 nH** | **4.59 nH** | **4.29 nH** | 667 | 14.1 GHz |
| perimeter loop, 2 × 2 voxel wire | 400 voxels (4.4 %) | 4.30 nH | 4.44 nH | 4.45 nH | 4.28 nH | 1286 | 13.0 GHz |
| perimeter loop, 1 × 1 voxel wire (same copper) | 104 voxels (1.2 %) | **5.64 nH** | **5.92 nH** | **5.89 nH** | **5.56 nH** | 827 | 11.8 GHz |

- The optimised design matches or slightly beats the 2 × 2-wire perimeter loop (+0.3 % in FDTD to +3.7 % in
  second-order FEM) **with a quarter of the copper**.
- It does **not** beat the obvious design at equal copper. A perimeter loop made from the same 1-voxel wire has
  **29 % more inductance** (the optimised design reaches 77–78 % of it in every solver and discretisation).
  The optimiser found a local optimum: a single turn that encloses less area than the box allows.
- Every number is from the binary (copper/air) design: thresholded, made face-connected, floating metal removed.
- Two independent solvers (FEM, and the FDTD solver of `examples/fdtd`) and three discretisations agree to
  1–7 %, and the ranking of the three designs is the same in all of them.

The runs that got here failed in instructive ways, recorded in §4.

## 1. Problem

![final design vs references](inductor_design.png)

*Rows: optimised design; perimeter loop with a 2 × 2 wire; perimeter loop with a 1 × 1 wire (same copper as the
optimised design). Colour: current density under differential drive (log scale). The two copper columns at the
left are the terminals, both on the −x face; each is fed from the ground plane by a 50 Ω lumped port.*

| | |
|---|---|
| shield | PEC box, bottom wall = ground plane; air inside |
| design box | 3 × 3 × 1 mm, 30 × 30 × 10 voxels of 100 µm = **9,000 design variables**; 0.3 mm above ground, 0.6 mm from the side walls |
| terminals | two fixed copper columns, 0.2 mm wide, 0.8 mm apart, on the same face of the design box |
| ports | 50 Ω lumped ports, ground → terminal, 0.3 mm tall |
| mesh | every voxel cut into 6 tetrahedra (Kuhn split, conforming); 43 × 42 × 19 voxels and 205,884 tets in the whole box, 230,039 unknowns (Nédélec order 1) |
| material per voxel | density ρ → cone filter (r = 2 voxels) → tanh projection (β, η) → σ(ρ) = ρ · σ_floor · (σ_Cu/σ_floor)^ρ, σ_Cu = 5.8e7 S/m → ε_r = 1 − jσ/(ωε₀) |
| objective | maximise L = Im(Z_d)/ω at 1 GHz, Z_d = Z11 + Z22 − Z12 − Z21 (impedance between the two terminals) |
| robust formulation | KS soft-min of L for the eroded (η = 0.55) and dilated (η = 0.45) designs |
| constraint | metal volume ≤ 25 % (never active: L does not want more copper) |
| optimiser | MMA (Svanberg), move limit 0.15 |
| gradient | exact discrete adjoint through the solve (reuses the PARDISO factorisation), filter, projection and interpolation |
| initial field | uniform random ρ ∈ [0, 1], seed 0 |
| cost | about 7.5 s per iteration (two forward + two adjoint solves), 440 iterations ≈ 55 min |

**Why Z_d and not the textbook −1/Y21.** The first objective, the series element of the π model
Im(−1/Y21)/ω, is a transfer quantity. In the first iterations a grey, lossy medium made it jump to tens of nH,
positive and negative, with Q ≈ 0.1. Z_d is a driving-point impedance. By the complex Poynting theorem in the
closed box, Im(Z_d)·|I|² = 2ω(W_m − W_e). Lossy material therefore cannot fake inductance, and an open design is
capacitive (L < 0), so no explicit "no open" constraint is needed.

**Why 1 GHz.** The structures are a few millimetres and self-resonate between 12 and 14 GHz. At 1 GHz, L is
within 0.3 % of its 100 MHz value for every design (sweep below), so the optimiser cannot inflate L by pushing
the self-resonance down.

## 2. The optimisation (every iteration)

![optimisation GIF](opt_gentle/optimisation.gif)

`opt_gentle/optimisation.gif`, one frame per iteration. 3-D view of the design: green means joined to both
terminals, blue or orange means attached to one terminal only, grey means floating. The plot shows the robust
copies, the blueprint, the **binary copper design** (black squares, evaluated every 10 iterations) and the
2 × 2-wire reference.

![history](inductor_history.png)

The steps of the run:
- **Iterations 0–150 (β = 1).** The random sponge of conductive grey material is carved into a loop. L rises
  from 0.45 to 4.2 nH.
- **Iterations 150–440.** β rises gently (1.25, 1.5, 2, … 32, about 25 % per 20 iterations). The loop becomes
  solid copper, and Q of the blueprint goes from 3 to 260.
- **Binary design.** Its L follows the blueprint from iteration 170 on and ends at 4.49 nH (4.36 nH after the
  clean-up described in §3).

## 3. Verification of the final design

| check | result |
|---|---|
| adjoint gradient vs central finite differences | agreement to 1e-7 (the finite-difference noise floor), `tests/test_inductor.py` |
| FEM vs FDTD on a hand-made hairpin | 2.270 vs 2.263 nH (0.3 %) |
| FEM vs FDTD, final designs | optimised 4.36 / 4.29 nH (1.7 %); 2 × 2 loop 4.30 / 4.28 nH (0.7 %); 1 × 1 loop 5.64 / 5.56 nH (1.5 %) |
| discretisation (order 1 → order 2 → half voxel) | optimised 4.36 → 4.61 → 4.59 nH; references move the same way (+3 to +5 %) |
| frequency | 100 MHz → 1 GHz: 4.347 → 4.358 nH; self-resonance 14.1 GHz |
| binarisation | binary design (ρ > 0.5 → copper) 4.49 nH, blueprint 4.50 nH |
| connectivity | see below: 18 voxels added, 242 floating voxels removed → 4.36 nH |

The FDTD rows use 1 × 1 voxel ports, the only kind the FDTD solver has, with a short copper via above each port.
FEM is run on that same geometry for the comparison, so these FEM numbers differ slightly from the main table.

**Corner contacts, and what was done about them.** In an edge-element FEM, two metal voxels that touch only
along an edge or at a corner share edges whose tangential field is zero. They sit at the same potential, so the
solver treats them as connected. A real part built that way would have a zero-area joint.

The thresholded design used such contacts at 18 places, including where the loop meets the terminals.
`analyze_inductor.bridge_corner_contacts` fills the voxels that make each of them a face contact, which lowers L
from 4.49 to 4.355 nH (−3 %). Then 242 voxels of floating metal (pieces touching neither terminal, among them a
block near the centre) are removed, which changes L by +0.003 nH.

**Q** is indicative only. The skin depth of copper at 1 GHz (2 µm) is 50 times smaller than a voxel, so both
solvers underestimate the conductor loss. They disagree on R by 2×, while agreeing on L to 2 %.

![frequency sweep](inductor_sweep.png)

## 4. How we got here: six formulations

![all runs](inductor_runs.png)

All runs start from the same random field (seed 0) and differ only in the formulation. Solid lines show the
blueprint, squares the binary copper design (recorded from run F on), and the dashed lines the two references.

| run | formulation | what happened | why |
|---|---|---|---|
| A `opt` | σ_floor = 0.01 S/m (grey ≈ insulator), β doubling | stuck at 1.3–1.5 nH: a small loop right at the terminals | grey material carries no current, so the gradient cannot see that a larger loop is better: the far field of the box is invisible |
| B `opt_cont` | σ_floor = 10³ S/m (grey ≈ metal); from iteration 100, σ_floor lowered 10³ → 10 → 0.1 → 0.01 | ring at 2.7–3.0 nH in grey, 2.63 nH (Q 157) at the end; the loop touched the terminals only at corners | conductive grey lets current reach the whole box, but thin grey wires are as good as copper, so nothing pushes ρ to 1; the eroded copy broke at the corner joints and its gradient vanished at high β |
| C `opt_long` | as B with a 320-iteration grey phase | 7.1 nH in grey, then 3.8 nH and finally a short (1.2 nH) when grey became insulating | the 7 nH was a lossy grey network with no copper equivalent |
| D `opt_sf300` | fixed σ_floor = 300 S/m, β doubling | 5.7 nH in grey, 2.9 nH when β rose (stopped at 260) | same as C, milder |
| E `opt_final` | fixed σ_floor = 40 S/m, β doubling; from iteration 260, blueprint only (no robust copies) | 4.27 nH at β = 4; the polish reached 4.38 nH with Q = 1.4, and **the binary design was open (−711 nH)** | without robust copies, the optimiser joined pieces through density-0.5 voxels; the low Q gave it away |
| **F `opt_gentle`** | **σ_floor = 40 S/m, β = 1 for 150 iterations, then β up by ~25 % per 20 iterations, robust copies at η = 0.45 / 0.55, binary design checked every 10 iterations** | **binary design 4.49 nH → 4.36 nH after clean-up** | see the lessons below |

**Lessons.**

1. **Put the conductor threshold at ρ = 0.5.** A voxel conducts like metal when its skin depth is below the voxel
   size, at σ ≈ 2/(ωμ₀h²) ≈ 2.5e4 S/m at 1 GHz and 100 µm. With σ_floor = 40 S/m the interpolation crosses that
   value at ρ = 0.5, exactly where the projection splits copper from air. Grey material still carries some
   current, so the gradient reaches the whole box (unlike A), but it cannot pass for copper (unlike B, C, D).
2. **Use a driving-point objective.** Im(Z_d) is energy-based. The transfer quantity −1/Y21 was gamed by lossy
   grey material in the first test.
3. **Increase β gently.** Each doubling of β moved densities abruptly. The eroded copy broke, and once broken its
   gradient sat in the flat tail of the projection and could not recover (B, D, E). Increasing β by about 25 %
   per step kept every copy connected.
4. **Check the binary design during the run.** The blueprint L can be real (F) or not (E: 4.38 nH blueprint, open
   when binarised). Evaluating the thresholded design every 10 iterations costs about 3 % of the run time and shows which.
5. **Watch for corner contacts in edge-element FEM.** Metal touching only at an edge counts as connected. The
   analysis turns those touches into face contacts and reports how many it needed.

## 5. Why the optimiser stops short of the perimeter loop

The final design is a single turn in the top two layers of the box (the top layer holds 100 of its 104 voxels).
It hugs the far wall like the perimeter loop, but cuts a diagonal across the box instead of following the walls
near the terminals (top view in the design figure). The enclosed flux is therefore smaller.

Moving a whole leg of a binary wire outward needs the density gradient to move a boundary several voxels in one
direction. At high β the gradient is non-zero only in a one-voxel band at the boundary, so a nearly binary loop
can only creep. The shape was effectively settled during the grey phase, which found this loop and not the
perimeter. One random start finds one local optimum. Multi-start, or a longer grey phase with a smaller move
limit, would likely move it outward.

Multi-turn coils, which would beat any single turn, need a crossover in 3-D. None of the runs found one from a
random start.

The fdtd capacitor (`examples/fdtd/results/REPORT.md` §4) showed the same pattern: the topology-optimised
capacitor was beaten by an equal-volume comb.

## 6. Reproduce

```bash
cd examples/fem3d
python optimize_inductor.py --out results/inductor/opt_gentle --iters 440 --move 0.15 --sigma_floor 40 \
    --robust 0.05 --beta "0:1,150:1.25,170:1.5,190:2,210:2.5,230:3,250:4,270:5,290:6,310:8,330:10,350:12,370:16,390:20,410:26,425:32"
python render_inductor.py results/inductor/opt_gentle --live      # GIF, one frame per iteration, while it runs
python analyze_inductor.py results/inductor/opt_gentle            # binary design, bridging, sweep, order 2, half voxel, references
python crosscheck_fdtd.py results/inductor/opt_gentle/rho_binary.npy --out results/inductor/opt_gentle/crosscheck_binary.json
python make_inductor_figures.py results/inductor/opt_gentle
```

Files in `results/inductor/`:
- `opt_gentle/`, the final run:
  - `x_final.npy` (design variables) and `rho_binary.npy` (the verified copper design)
  - `history.npz` (density at every iteration) and `optimisation.gif`
  - `analysis.json`, `reference_1x1.json` and `crosscheck_*.json`
- the other runs: `config.json`, `metrics.npz` (per-iteration L, β, volume), `final_frame.png` and their logs.

Code:
- `inductor.py`: geometry, parameterisation, network quantities
- `optimize_inductor.py`: the optimiser driver
- `analyze_inductor.py`: binarisation, bridging, convergence checks, references
- `crosscheck_fdtd.py`: FEM vs FDTD
- `render_inductor.py` and `make_inductor_figures.py`: GIF and figures
