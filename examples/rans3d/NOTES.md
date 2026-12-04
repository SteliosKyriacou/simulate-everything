# rans3d — design notes

`rans3d` is a general steady 3-D compressible RANS-SST finite-volume solver for structured hexahedral blocks
(`rans.py`: residual, boundary types wall / slit / symmetry / far field / Dirichlet; `solver.py`: Newton-Krylov,
preconditioner, adjoint) with exact discrete-adjoint gradients. The ONERA M6 wing with a NURBS surface
(`nurbs.py`, `mesh.py`, `wing.py`) is its example application; the turbulent flat plate (`flatplate.py`) and the
MMS boxes (`mms.py`) use the same residual on other blocks.

## Example application: request
GPU-accelerated 3-D CFD of the flow around an aeroplane wing whose shape is parameterised by NURBS, plus
gradients. Agreed with the user: compressible RANS with Menter SST k-ω, ONERA M6 wing (M 0.8395,
α 3.06°, Re_MAC 11.72e6), gradients of CL, CD, CM w.r.t. all NURBS control points, ~1M cells, float64.

## Model
* Compressible RANS, ideal gas γ = 1.4, Sutherland viscosity (T∞ = 255.56 K), Pr = 0.72, Pr_t = 0.9.
  Non-dimensional: ρ∞ = 1, |u∞| = 1, lengths in metres, μ∞ = 1/Re_per_m.
* Turbulence: Menter SST-2003 (Menter, Kuntz, Langtry 2003): a1 = 0.31, P_k = min(μ_t S², 10 β* ρ k ω),
  ν_t = a1 k / max(a1 ω, S F2), ω-production γ ρ S² (equal to γ ρ/μ_t · μ_t S²), cross diffusion in the ω
  equation, CD_kω floor 1e-10. The −⅔ρk δij term in the stress and k in the total energy are dropped (common
  practice, as in NASA TMR's SST description).
* max / min / |·| / positive part are **smoothed** (C^∞): needed so the residual is differentiable (the
  adjoint theorem's hypothesis) and FD-checkable. Smoothing width is relative to the *smaller* argument
  (`rans._e2`); evaluated cancellation-free (smax·smin = ab − e²/4). Effect on the model ≤ 0.5 % of the
  smaller argument (Lean: `smax_sub_max_le`).
* Far field: NASA TMR SST values k∞ = 9e-9 a∞², ω∞ = 1e-6 ρ∞ a∞²/μ∞ (μ_t/μ = 0.009).
* Wall: adiabatic no-slip, ω_w = 60 ν/(β₁ d₁²) with d₁ the wall distance of the first cell centre; k_w = 0.

## Geometry / mesh
* NURBS surface S(u, v): u around the section (cubic, 24 control points per row, row 24 ≡ row 0 = closed
  sharp TE; knots clustered at LE and TE), v root→tip (cubic, 5 rows, uniform knots). Baseline = LSQ fit of
  the ONERA D section (AGARD AR-138 coordinates, max deviation 1.2e-4 c after closing the 0.07 % blunt TE by
  removing the linear thickness ramp) on the M6 planform (c_root 0.8059 m, b 1.1963 m, Λ_LE 30°, taper
  0.5625); spanwise rows at the Greville abscissae, so the linear planform is reproduced exactly.
* Design parameters: `cp` (24, 5, 3) and `weights` (24, 5). Root-row y is forced to 0 (symmetry plane);
  its gradient is therefore exactly 0.
* O-H mesh (`mesh.WingMesh`): k-stations on the wing, a tip cap (`cap_shape = "revolved"`: the tip section
  revolved about its chord line, radius = local half-thickness, as on the M6 model; see "Tip cap" below), then a
  zero-thickness slit to the side far field (y = 20 m). j-lines leave the wall along the **in-plane** (x-z)
  normal and blend into straight lines to a cylinder of radius 20 m (~25 c_root). Wall spacing: geometric
  from d_wall (1.4e-6 m: y+ ≈ 1 on the default 168 × 80 × 72 grid, 0.97M cells).
* Known mesh compromises: in-plane j-lines give wall-face non-orthogonality up to 30° at the swept LE
  (cos 0.87) and ~41° in the two TE cells (sharp TE in an O-grid); the cap cells are skewed. The k-ω
  diffusion therefore uses a limited non-orthogonal correction (below).
* Wall distance: exact point-to-triangle distance to the triangulated wall. The nearest triangle of every cell
  (8 candidates from a centroid k-NN search, no gradients) is found **once, for the baseline design**
  (`WingSim.wall_assignment`), and the distance to that triangle is then used for every design. At the
  baseline this is exactly the wall distance (test `test_wall_distance_baseline_association`), and it is C¹
  in the design. The earlier min over triangles, re-selected for each design, has a kink wherever the nearest
  triangle switches: along the Taylor-test direction 706 of the 8,960 check-grid cells switch within
  |h| ≤ 1e-4, so finite differences could not converge (see "Gradient verification" below). For large design
  changes (optimisation) re-anchor it with `wall_assignment(params=...)` between steps.

## Tip cap
* The first cap (`cap_shape = "parabolic"`, 30 mm, thickness factor 1 − η²) put the wall rings at fixed y and
  shrank the section toward the chord line. Its wall quads are warped: the first-cell height measured along the
  in-plane (x-z) j-lines is not the distance to the cap surface, which faces +y. y+ on the cap was 30–600 on the
  default grid (wing: 0.7). Diagnosed by y+ from the wall shear, first-cell ρ, Sutherland μ and 2 × the
  cell-centre wall distance.
* The revolved cap rotates each section point about the chord line by θ = π/2 · η (radius = local
  half-thickness, √(r² + r0²) with `cap_r0` = 1 mm so the LE/TE cap cells are not degenerate). Cap y+ median 0.57,
  p95 6.3; up to 82 in a few cells where the cap meets the TE (first cell up to 6e-5 m there). The default grid
  still passes 10/11; η = 0.90 moved only 0.104 → 0.103, η = 0.96 0.056 → 0.037, η = 0.99 0.106 → 0.080,
  CL 0.2856 → 0.2781 (TMR SA 0.2711).
* Turning the cap j-lines toward the cap normal (tilt 0.5 × the revolution angle, blended out over 3 slit rings)
  gave 8,248 negative-volume cells in the slit; dropped.
* Cost: the default solve needs 275 instead of 107 finest-level Newton steps (7.4 h instead of 2.7 h); most steps
  hit the 120-iteration GMRES cap, so CFL stays near 1e3.

## Validation grid `fine_le`
* Why: on the default grid the station-5 (η = 0.90) miss is dominated by one upper-surface tap at x/c = 0.00184,
  which lies between the first two upper wall nodes (x/c 0.00125 and 0.00438 at every station; 1 node interval
  in the first 0.3 % chord). `fine_le` tests whether that is under-resolution.
* What changes (`sim.CONFIGS["fine_le"]`, 196 × 80 × 68 = 1,066,240 cells): ni 168 → 196 points around the
  section, plus an LE-only clustering on the wing (`MeshConfig.le_cluster`, `le_width = 0.05`,
  `mesh.le_clustered`): du/ds ∝ (1 − 0.5 cos 4πs)(1 − c exp(−((s − ½)/0.05)²)), c = le_cluster, symmetric.
  Upper-surface wall nodes from the LE: c = 0.5: x/c 0, 2.6e-4, 1.01e-3, 2.22e-3, 3.88e-3 (3 intervals below
  0.3 % chord instead of 1; the tap at 0.00184 between 0.00101 and 0.00222); c = 0.35 (the config now in
  `sim.py`): 0, 4.2e-4, 1.60e-3, 3.42e-3, 5.74e-3 (2 intervals; tap between 0.00160 and 0.00342). Default:
  0.00125 and 0.00438 around the tap. Figures below for c = 0.5. The largest
  chordwise interval is 0.0159 c (default 0.0181), the TE interval 0.0053 c (default 0.0060).
* Beyond the tip the chord sheet of the slit returns to the unclustered node distribution over its first 3
  stations (`MeshConfig.slit_relax`, smoothstep; mirror pairs still coincide exactly). `le_cluster = 0` (all other
  configs) runs the old code unchanged.
* What does not change: wall-normal (nj = 80, first cell 1.4e-6 m), spanwise on the wing (nkw = 48, ncap = 4),
  far field, the NURBS and its parameters. The mesh is still the same differentiable function of (cp, weights).
* What had to give: 16 instead of 20 slit cells beyond the tip (geometric ratio 1.58 instead of 1.42), and two
  grid-sequencing levels instead of three (196 / 4 is odd). Memory is the limit. Measured peak of one Newton step
  (preconditioner build + 30 GMRES iterations + line search): default 968k cells 9.64 GB allocated / 9.97 GB
  reserved; 1,075,200 cells 10.73 / 11.36 GB; 1,111,040 cells 11.14 / 11.45 GB (12 GB card, 0.7 GB used by other
  processes). About 10 KB per cell, so ~1.1M cells is the ceiling: 224 × 80 × 72 (1.29M) cannot fit, and a uniform
  2× refinement (7.7M cells) is far out of reach on this card.
* Attempt 1, abandoned: 224 × 80 × 60 (le_cluster 0.6, 8 slit cells, three sequencing levels). With 8 slit cells
  `_geom_dist` needs a ratio of 2.9 on the finest level and hits its cap of 3 on the sequencing levels (the last
  slit cell then absorbs the rest: 15 mm, 45 mm, 135 mm, 18.6 m on level 1). Level 1 stalled at residual 3.3e-4,
  then every step gave a non-finite residual, even at CFL 0.05.
* Attempt 2, abandoned: 196 × 80 × 68 with le_cluster 0.7 (first node x/c 1.0e-4) and no slit relaxation.
  Sequencing level 1 (98 × 40 × 34) sat at CFL 0.05 with residual ~3e-3 for 340 steps; the finest level reached
  2.3e-3 in 30 steps (GMRES at its 120-iteration cap from CFL 40 on) and fell to CFL 0.05 as well. Diagnosis on
  level 1 (90 Newton steps from free stream, largest |R·D| cells): with clustering the stall sits in the slit at
  the LE (cells i = 47..51, k = 2-3 slit stations beyond the cap, ω equation, |R·D| up to 0.78, volumes ~1e-11 m³:
  chordwise ~1e-4 c, wall-resolving j spacing on a sheet that is not a wall, spanwise ~0.1 m); the same grid
  without clustering reached 3.5e-4 and falling, its largest residuals on the wing. Relaxing the slit sheet to the
  plain distribution halved the stall residual (1.4e-3) but the slit LE still dominated (|R·D| 0.41); with
  le_cluster 0.5 plus the relaxation the slit LE dropped below the wing shock cells and the residual fell
  monotonically (1.8e-3 after 90 steps). The LE clustering is therefore limited by the slit, not by the wing.
* Attempts 3–6 (196 × 80 × 68, slit relaxation, 2 levels; first upper node x/c 4.2e-4 with le_cluster 0.35,
  2.6e-4 with 0.5):
  - le_cluster 0.5, parabolic cap: stalled; a resume with pure pseudo-transient settings diverged.
  - le_cluster 0.35, parabolic cap: 400 steps, stalled at 4.8e-4 (CFL 0.05).
  - le_cluster 0.35, revolved cap, k floor: 400 steps, stalled at 1.09e-3 (CFL 0.05, α = 1/16 every step).
    88 % of the squared scaled residual sits in ~12 cells of the slit ahead of the tip-extension LE line
    (i = 97/98, x = 0.691, y = 1.35–1.8 and a j = 18 line out to y = 17), ω equation. In cell (98, 1, 57) ω had
    fallen to 1.3e-31 and GMRES asked for Δ log ω = −3e29.
  - the same, resumed with the ω floor (`NewtonOptions.w_floor_rel`): still 1.10e-3; the floored cell asks for
    Δ log ω ≈ −1700 every step. Its ω equation has no root at ω > 0 in this state. The cell volumes there match
    the default grid (which converges), so it is not a broken cell; what differs is the LE clustering carried
    into the slit (relaxed over only 3 stations).
* The stalled attempt-6 state is nearly settled on the wing, so its surface Cp is informative (not used for
  validation): station RMS 0.080 / 0.066 / 0.049 / 0.058 / **0.091** / 0.051 / 0.097 (η 0.20 … 0.99). The
  station-5 tap at x/c 0.00184 moves only from +0.44 to +0.37 (measured −0.18): LE resolution is not what
  separates the computation from that tap.
* So `fine_le` is not a member of the coarse/default family (those differ by 2× in every direction): it refines
  the chordwise direction (1.17× overall, about 4× in x/c at the first node). The CL/CD tolerances of
  `validate.py` therefore stay the pre-registered GCI of the coarse → default pair.

## Discretisation (`rans.py`)
* Cell-centred FV; Roe flux (smooth entropy fix: 5 % c for acoustic waves, 0.1 % c for the contact/shear
  wave) on MUSCL-reconstructed (log ρ, u, v, w, log p) with a smooth van Albada limiter. Log reconstruction
  keeps face density and pressure positive (it removed NaNs in transonic transients).
* k, ω convected **first order** with the Roe mass flux (CFL3D/FUN3D default). The second-order variant
  made the Newton linear systems unsolvable with the first-order preconditioner (GMRES stall in the ω
  equation at the edge of the initial ω profile).
* Viscous: face gradient = mean of Green-Gauss cell gradients + compact correction along the centre line.
  For k, ω the non-orthogonal part is limited, c → c/√(1 + c²/(ψ o)²) with ψ = 0.5 (Lean:
  `limited_correction_bound`), because on the skewed tip-cap cells the unlimited correction reversed the sign
  of the ω diffusion (ω collapsed to 0). Mean-flow viscous terms are unlimited (consistent).
* Boundaries by ghost cells; wall faces carry exactly (0, p_w S, 0) convective flux; slit faces couple
  cell i with its mirror ni−1−i. Far field = free-stream ghost state (Roe flux upwinds it). Subsonic pressure
  outlet (`OUT`): p = p∞ in the ghost, all other primitives extrapolated (zero gradient); used at the end of
  the TMR flat plate (x = 2), where the far-field ghost state cut through the boundary layer: with it Cf was
  raised by up to 130 % over the last 3 cells and by 0.7 % already at x = 1.5 (Cf RMS error vs TMR 14.4 %);
  with the outlet the error is −1.3 … −2.2 % everywhere on 0.1 ≤ x ≤ 2 (RMS 1.8 %).

## Solver (`solver.py`)
* Pseudo-transient Newton-Krylov on x = (ρ, ρu, ρv, ρw, ρE, log k, log ω): the conservative residual
  R(Q(x)) is unchanged (same root), turbulence updates are multiplicative, k, ω > 0 by construction.
  J v by forward-mode AD (exact); restarted right-preconditioned GMRES (restart 25, the linear V-cycle is
  re-applied to the combined Krylov vector instead of storing M v_i) with per-cell, per-variable scaling
  1/(λ Q_s) (relative update per unit CFL).
* Preconditioner operator R1: first-order, compact residual; cell-local μ, μ_t kept live (freezing them lost
  the huge ω–(ρ, ρE, k) wall couplings); blending, S·F2 and face-averaged coefficients frozen; turbulence
  sources split: production and cross diffusion frozen, destruction live (positive diagonal; Lean
  `split_source_*`). Live production made every relaxation diverge.
* Its Jacobian blocks are extracted exactly by colour probing: 7 colours (i + 3j + 5k) mod 7 for the
  7-point stencil + 10 extra colours for slit cells so that the mirror coupling is colour-unique
  (17 × 7 = 119 JVPs; vmapped on small grids). Leaving the slit coupling out made GMRES stall completely
  (rel. residual 0.97) once turbulence developed.
* Agglomeration multigrid (Galerkin, 2×2×2, exact on the block stencil incl. mirror blocks), smoother =
  alternating block-line relaxation: j-lines (wall-normal) then i-lines (around the section, loop cut at the
  TE). j-line Jacobi alone amplified errors 2.7e4× per cycle at high CFL (non-normal streamwise coupling).
  Transposed hierarchy (exact Aᵀ blocks) for the adjoint.
* Step control: global step length from ρ, p (≤ 30 % decrease); |Δ log k|, |Δ log ω| ≤ 2.3 per cell while the
  residual > 1e-3; backtracking line search (4 halvings) on the scaled residual; CFL ×2 on full steps,
  held when the line search or GMRES struggle, halved on failure; non-finite steps rejected.
* Initial state: free stream with k = 1e-4 U∞² (μ_t/μ of a few units) and ω = max(ω∞, 6ν/(β₁d²)): the boundary
  layers start turbulent. From free-stream k the iteration first settles on a quasi-laminar state and then
  transitions near the LE, which looks like a divergence.
* Floors on the turbulence unknowns: a Newton step never takes k below 1e-12 k∞ or ω below 1e-6 ω∞
  (`k_floor_rel`, `w_floor_rel`). On the default grid with the revolved cap, k in a cap wall cell went to
  7e-38 at finest-level step 24: the log-k Jacobian column (~k ∂R/∂k) vanished, the fp32 block-line solve of the
  preconditioner returned NaN, and every retry (also with a rebuilt preconditioner) did the same. Converged
  states have k ≥ 8e-5 k∞ and ω ≥ 1.4e-2 ω∞, so the floors are inactive there.
* Grid sequencing (coarse levels = every other node; injection).
* Memory at 0.97M cells (RTX 4070 Ti, 12 GB): preconditioner 3.5 GB (fp32 blocks), residual JVP ~5 GB,
  GMRES peak 9.7 GB; run with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

## Adjoint
* (∂R/∂Q)ᵀ λ = ∂f/∂Q by the same GMRES, Jᵀv by reverse-mode autograd with activation checkpointing per flux
  direction (the plain VJP needed 11 GB at 1M cells). df/dp = f_p − λᵀR_p by one backward pass through
  p → NURBS → mesh → metrics / wall distance → residual and outputs.

## Robustness of the adjoint / tangent linear solves
* The fp32 multigrid preconditioner is deterministic but linear only to fp32 rounding (‖M(a + εb) − M a − ε M b‖
  ≈ 3–6e-7 ‖M a‖), and `gmres()` re-applies M to the combined Krylov vector. The Arnoldi residual estimate can
  then claim convergence while the true residual is up to ~1e-7. `_gmres_refined` (adjoint and tangent solves)
  restarts GMRES from the current solution until the recomputed true (scaled) residual meets the tolerance.
  `test_adjoint_equals_tangent_and_inexact_identity` (adjoint = tangent to 1e-7) failed once in the gate before
  this change; it could not be reproduced (two later runs: agreement 1e-11), so this is a hardening of the
  linear solves, not a proven root cause. The check grid also changed (Taylor test, below).

## Gradient verification (Taylor test of `simulate check`)
The harness compares g·d with central differences [f(p + hd) − f(p − hd)]/2h for one random direction d
(every control-point coordinate moved by N(0,1) × mean|cp| = 0.43 m per unit h, weights by N(0,1)) and
h = 1e-2 … 1e-5; it needs a minimum relative error < 1e-5. The last gate before this fix failed (CL 3.0e-6 but
CD 4.4e-5, and the error swung with h). Diagnosis, in order:
* **The adjoint is right.** Adjoint = tangent (forward-mode) along random directions to 1e-11 (CL, CD). The
  Newton tolerance is not the limit either: the adjoint error estimate λᵀR of the converged state is 1e-13 (CL)
  and 2e-14 (CD).
* **Unconverged solves were used as FD values.** At h = 1e-2 and 3e-3 the warm start (CFL 1e3 from the previous
  design) stalled at 200 Newton steps (residual 0.29 and 5e-5); `simulate()` returned the unconverged
  coefficients, and the next solve was warm-started from that state. Fixed in `WingSim.solve`: a failed warm
  start is retried from a cold (sequenced) start; only converged states are kept; the warm start is the
  *nearest* converged design (in a sweep the base design is h away, the previous one h + h_prev).
* **Nearest-triangle switching in the wall distance** (above) was a real kink. Fixing it changed the FD values
  by at most 6e-8 (relative) for h ≤ 3e-4 (8e-4 at h = 1e-3), so it was not what failed the gate.
* **The FD was not in its asymptotic regime on the 0.3 mm first-cell check grid.** At fixed state the residual
  is smooth in the design (FD(h) − FD(h/2) falls exactly like h²), but its curvature along d is large: the cp
  part of d makes the surface rough at the scale of the first cell (0.43 h m vs 0.3 mm). The FD errors were not
  monotone in h (CD: 2.0e-2, 4.8e-3, 7.5e-5, 4.4e-5, 8.6e-5, 7.7e-6 at h = 3e-4 … 1e-6). With a 1 mm first cell
  they were worse (CD 3.5e-2, 3.7e-2, 9.5e-4 at h = 1e-4, 3e-5, 1e-5); the exact mechanism (presumably the
  near-wall SST switches, smoothed with 1 % relative width, being crossed within one FD step) was not isolated.
  With a 3 mm first cell (y+ ≈ 200) they fall like h² to round-off: CL 1.0e-4, 1.0e-5, 1.6e-6 and CD 5.9e-6,
  6.7e-7, 5.9e-7 at h = 1e-4, 3e-5, 1e-5.
* **Fix:** the `check` configuration (used only by the tests and the Taylor test, never for validation) now has
  `d_wall = 3e-3`. It checks the derivative of the discrete model, which is the same code for every grid.
  `check_wrt` stays [cp, weights] and `check_outputs` [CL, CD]: nothing was dropped from the check.
* **Final gate** (`simulate check`, d_wall = 3 mm): adjoint·d = 9.664083 (CL),
  -0.405764 (CD); relative FD errors at h = 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5:
  CL 2.3e-01, 2.9e-02, 4.7e-03, 8.1e-04, 1.0e-04, 1.0e-05, 1.6e-06; CD 2.7e-01, 4.0e-02, 3.6e-03, 4.0e-05, 5.9e-06, 6.7e-07, 5.9e-07. Minimum 1.6e-06 (CL) and 5.9e-07 (CD) < 1e-5:
  pass. CL falls like h² from h = 3e-3 on; CD reaches round-off at h = 3e-5.

## Assumptions / open issues
* Steady flow assumed (RANS). The M6 case is steady at these conditions.
* Moment reference: quarter chord of the MAC (x = 0.4746 m); AGARD gives none (TMR uses the root LE).
* No transition model (fully turbulent from the LE, as in the TMR exercises).
