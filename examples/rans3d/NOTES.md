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
* O-H mesh (`mesh.WingMesh`): k-stations on the wing, a short tip cap (30 mm, thickness factor 1 − η²,
  i.e. a rounded tip of finite end slope; real M6 tip is a half body of revolution of ~22 mm), then a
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
