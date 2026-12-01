# md-lj: report

Lennard-Jones molecular dynamics of liquid argon, with verified gradients with respect to ε and σ. All numbers
below are produced by the scripts named in each section. They ran on the CPU (8 threads), and their outputs are
cached in this folder.

## 1. Verification (`simulate check examples/md` → VERIFIED)

| step | result |
|---|---|
| Lean | `proofs/MD.lean`: 32 theorems + 7 lemmas, standard axioms only; `proofs/PROOF.md` explains each one |
| differential test | 1,334 cases over 10 functions (`minimg`, `pair`, `forces`, `verlet`, `tail`, `pressure`, `rdf`, `rdfnorm`, `sk`, `fluct`). 8,409 of 8,521 outputs are bit-identical; the rest are reductions summed in a different order (max scaled difference 4e-16) |
| mutation tests | 5 planted bugs, all caught by the differential test; 4 of them pass every numerical test |
| tests | 23 passed (momentum to 1e-11, reversibility to 1e-9, energy fluctuation ∝ dt², virial = −dU/dλ to 1e-10, tail = quadrature to 1e-9, adjoint = autograd to 1e-10, …) |
| validation | 9/9 cases pass (4 experimental). One pre-registered case failed and was superseded (§2) |
| Taylor test (`check` config, 108 atoms, 1 ps NVE, C² cutoff) | min rel. error vs central FD: U_avg 8.4e-10, P_avg 2.8e-11, msd_final 3.3e-9 (error falls as h² until round-off) |

Energy conservation in the 100 ps NVE production runs (2048 atoms, dt = 5 fs, shifted cutoff): total-energy
drift 5e-6 kJ/mol per atom, fluctuation 9e-6 kJ/mol per atom (the potential energy is −6 kJ/mol per atom).

## 2. Validation (`validation_runs.py`, then `validate.py`)

Model fixed in advance: LJ with Rahman's argon parameters (ε/k = 120 K, σ = 3.4 Å), truncated and shifted at
3σ, with tail corrections. Tolerances were set before the runs (NOTES.md, "Validation plan").

| case | kind | measured / reference | computed | error | tol. | |
|---|---|---|---|---|---|---|
| S(Q), 85 K, RMS over Q = 1–10 Å⁻¹ | experiment | Yarnell et al. 1973 | 2048 atoms, 200 ps | 0.019 | 0.05 | ✓ |
| S(Q) main-peak position | experiment | 1.997 Å⁻¹ | 1.975 Å⁻¹ | 0.022 | 0.05 | ✓ |
| S(Q) main-peak height | experiment | 2.701 | 2.617 | 0.084 | 0.15 | ✓ |
| self-diffusion, 84.4 K, N → ∞ | experiment | 1.53 and 2.07 (×1e-5 cm²/s), two labs | 1.80e-5 | inside the span | 15 % | ✓ |
| configurational energy, 85 K | reference (NIST EOS) | −5.860 kJ/mol | −6.025 | 2.8 % | 5 % | ✓ |
| pressure at ρ_sat(85 K) | reference (NIST EOS) | 0.079 MPa | −2.6 ± 0.3 MPa | 0.5 % (density equiv.) | 3 % | ✓ |
| LJ U*, T* = 0.85, ρ* = 0.776/0.84/0.90 | reference (NIST SRS MD) | −5.517 / −5.909 / −6.234 | −5.511 / −5.917 / −6.234 | 0.008 | 0.01 | ✓ |
| LJ D*, same | reference (NIST SRS MD) | 0.061 / 0.042 / 0.027 | 0.0615 / 0.0407 / 0.0264 | 0.0013 | 0.005 | ✓ |
| LJ p*, same | reference (NIST SRS **MC**) | 0.0068 / 0.884 / 2.231 | −0.002 / 0.874 / 2.251 | 0.020 | 0.03 | ✓ |
| *LJ p\* vs NIST SRS **MD** table (pre-registered)* | reference | 0.030 / 0.910 / 2.544 | same | **0.29** | 0.03 | **✗, superseded** |

Figure: `overview.png` (S(Q), g(r), D vs 1/L).

**Notes.**
- **S(Q).** Agreement is within 0.02 RMS over the whole Q range. The LJ main peak sits 0.02 Å⁻¹ low and is 3 %
  too low. The g(r) panel compares MD with the Fourier transform of the tabulated S(Q) (Q ≤ 11.75 Å⁻¹, no
  window, so the small ripples below 3.3 Å are truncation artefacts of the transform, not data).
- **Diffusion.** The two measurements (capillary method, 1956 and 1960) disagree by 30 %, far beyond their
  stated errors. MD lies between them. D for N = 864, 2048 and 4000 is 1.79, 1.78 and 1.80 (×1e-5 cm²/s). The
  expected Yeh–Hummer 1/L trend (about 4 % over this range) is **not resolved**: it is buried in the run-to-run
  noise and in the 0.7 K spread of NVE temperatures. So the "extrapolated" value is effectively the mean. The
  Yeh–Hummer correction with the NIST viscosity gives 1.91e-5 for the largest box, also inside the
  experimental span.
- **The failed pressure case.** The pre-registered comparison was with NIST's MD table for p*, and it failed
  (errors 0.032, 0.036, 0.29). NIST's own NVT Monte Carlo table for the same model (N = 500, r_c = 3σ, tail
  corrections) differs from that MD table by 0.023 at ρ* = 0.776, by 0.016 at 0.86 and by **0.31 at 0.90**. Our
  MD agrees with the MC table within 0.02 at all three densities, and with the MD table's U* and D* within
  their tolerances. We have not found a mistake in our pressure (virial = −dU/dλ is proved and tested; the tail
  term is proved and tested against quadrature). We conclude that the NIST MD p* at ρ* = 0.9 is inconsistent with
  the rest of the NIST data. After seeing the result, the gating pressure comparison was switched to the MC
  table with the **same** tolerance. This is a post-hoc change, and it is recorded here, in NOTES.md, and in
  `VALIDATION.json["superseded"]`.

## 3. Gradients

### 3a. Trajectory adjoint (exact discrete adjoint of velocity Verlet)
`engine.nve_adjoint` runs one VJP per step in reverse, through the augmented state (x, v, F, θ), with
checkpointing. It equals plain autograd through the loop to 1e-10 (tests, both cutoff schemes). In the `check`
config it passes the Taylor test to 1e-9..1e-11.

### 3b. Fluctuation formula (canonical ensemble), `gradient_study.py`
256 atoms at 85 K. For each derivative: one 200 ps Langevin run at θ₀, compared with finite differences of
independent 200 ps runs at θ₀ ± Δ (Δε = 2 K, Δσ = 0.02 Å). Errors are standard errors from block averages.

| derivative | fluctuation formula | FD of NVT averages |
|---|---|---|
| d⟨E_conf⟩/dε (kJ/mol/K) | −0.0566 ± 0.0003 | −0.0556 ± 0.0011 |
| d⟨E_conf⟩/dσ (kJ/mol/Å) | −4.61 ± 0.20 | −4.63 ± 0.13 |
| d⟨P⟩/dε (MPa/K) | −1.54 ± 0.07 | −1.36 ± 0.27 |
| d⟨P⟩/dσ (MPa/Å) | 472 ± 46 | 454 ± 29 |

All four agree within one standard error. The fluctuation formula needs one run instead of five, and its
statistical error is 2–4 times smaller.

## 4. The chaos limit of trajectory adjoints (`gradients.png`)

Take the objective Ū = (1/T)∫₀ᵀ U/N dt along one NVE trajectory (256 atoms, 85 K, C² cutoff). Its adjoint
gradient dŪ/dε was compared with central differences at three step sizes:

| horizon T | adjoint dŪ/dε | rel. diff., FD h = 0.01 K | h = 1e-4 K | h = 1e-6 K |
|---|---|---|---|---|
| 0.25 ps | −0.05059 | 5e-11 | 9e-11 | 2e-8 |
| 1 ps | −0.05133 | 2e-10 | 3e-10 | 2e-9 |
| 4 ps | −0.05070 | 1.5e-5 | 7e-10 | 1e-7 |
| 8 ps | **+0.3405** | 0.89 | 0.04 | 9e-6 |
| 16 ps | **1.4e5** | 1.0 | 1.0 | 0.99 |
| 32 ps | **−5.0e16** | 1.0 | 1.0 | 1.0 |

- The largest Lyapunov exponent (Benettin method, two trajectories renormalised every 0.1 ps over 20 ps) is
  **λ = 1.63 ps⁻¹**: perturbations grow 10-fold every 1.4 ps.
- The adjoint is the exact derivative of the discrete trajectory at every horizon. FD confirms it wherever the
  map is still smooth on the scale h, and the agreement window shrinks like h·e^{λT}. Beyond about 10 ps, no
  floating-point FD can confirm it, and the number (up to 5e16) says nothing about how ⟨U⟩ depends on ε.
- Over 6 independent starting states, the spread of dŪ/dε is ±0.0003 at 1 ps, ±0.003 at 4 ps and ±5e5 at
  16 ps. The ensemble derivative (fluctuation formula) is −0.0566. The short-horizon trajectory gradient
  (−0.051) is not equal to it: it misses the slow structural relaxation of the liquid. Long horizons are
  dominated by chaos.
- **Practical rule:** use trajectory adjoints for finite-horizon, non-equilibrium objectives of a few ps (one
  to three Lyapunov times: transient responses, short-time dynamics). Use the fluctuation formula for
  equilibrium averages. Shadowing methods are an untested idea, recorded in LEARNINGS.md.

## 5. Showcase: fitting ε and σ to argon (`fit.py`, `fit.png`)

Targets are the NIST configurational energy and pressure of saturated liquid argon at 85 K, at the NIST density.
Each Newton step is one 100 ps NVT run of 500 atoms. That run gives ⟨E⟩, ⟨P⟩ and their 2×2 Jacobian with
respect to (ε, σ) from the fluctuation formula.

| | ε/k (K) | σ (Å) | E_conf (kJ/mol) | P (MPa) |
|---|---|---|---|---|
| start (Rahman 1964) | 120.0 | 3.400 | −6.025 ± 0.003 | −2.3 ± 0.5 |
| after 1 Newton step | **117.32** | **3.3970** | −5.859 ± 0.003 | +0.10 ± 0.7 |
| NIST target | | | −5.860 | 0.079 |

The fit converged in **one** Newton step: both residuals are within their statistical errors. The fitted ε/k is
2 % below Rahman's 120 K; σ is essentially unchanged. A check with 2048 atoms (`validation_runs_fitted.json`)
gives E_conf −5.8597 (NIST −5.8596) and P 0.04 ± 0.4 MPa. The fitted model was then checked, without further
adjustment, against data that were **not** used in the fit:
- S(Q): RMS 0.0187 (Rahman parameters: 0.0194); peak height 2.654 (Rahman: 2.617; experiment 2.701).
- D at 84.4 K: 1.80 / 1.84 / 1.90 (×1e-5 cm²/s) for N = 864 / 2048 / 4000, and 2.0e-5 extrapolated (Yeh–Hummer
  2.01e-5). This is higher than with Rahman's parameters and still inside the span of the two measurements,
  close to Corbett & Wang's 2.07.

Note: in the fit the cutoff was 10.2 Å; the 2048-atom check used 3σ_fit = 10.19 Å.

## 6. Limitations
- The model is a pair potential: no three-body (Axilrod–Teller) terms and no quantum corrections. Fitting ε and σ
  absorbs them only at the fitted state point.
- The 85 K density for Yarnell's sample is assumed (NIST saturated liquid); the abstract does not state it.
- The diffusion data are mutually inconsistent, and the finite-size trend is not resolved (§2).
- The fluctuation-formula theorem is proved for finite ensembles. The MD estimator relies on sampling
  (Langevin), whose canonical correctness is not proved here; it is checked statistically (§3b).
- The trajectory adjoint is exact but, for chaotic MD, only informative over a few ps (§4).
- Everything ran on the CPU. The code is device-agnostic (tensors follow their inputs), but the GPU path was
  not tested here. `index_add` on the GPU is not bit-reproducible, and the checkpointed adjoint relies on
  bit-identical recomputation.

## Reproduce
```bash
PY=.venv/bin/python; cd examples/md
$PY validation_runs.py     # ~15 min on 8 cores: cases A (S(Q), E, P), D (diffusion), B (NIST SRS)
$PY validate.py            # -> results/VALIDATION.json
$PY gradient_study.py      # ~1 h on 8 cores: chaos horizon, Lyapunov, fluctuation vs FD
$PY fit.py                 # ~3 min: Newton fit of eps, sigma
$PY validation_runs.py --eps 117.316479119101 --sigma 3.396961600077153 --only A,D --out validation_runs_fitted.json --tag _fitted
$PY make_figures.py
```
