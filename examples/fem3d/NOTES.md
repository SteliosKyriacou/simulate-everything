# fem3d: design notes

## Request
"Create a 3D EM solver (frequency domain) similar to HFSS and ADS and whatever Cadence has." Choices made with the
user: 3-D FEM with Nédélec elements first (HFSS / Cadence Clarity class), a planar method-of-moments solver
(ADS Momentum / Cadence AXIEM class) later as a cross-check; gmsh unstructured tetrahedra; validation on all three
classes of measured benchmark (microstrip circuit, rectangular-waveguide filter, patch antenna).

## Formulation
* E-field, time factor e^{jωt}: `curl(μr⁻¹ curl E) − k0² εr E = −j k0 Z0 J`. Weak form with edge elements; the
  system `S − k0² M + boundary/port terms` is complex symmetric.
* Elements: hierarchical Nédélec (first kind) of order 1 (Whitney, 6/tet) and 2 (20/tet: + edge gradients
  ∇(λᵢλⱼ), + 2 face functions λᵢw_jk, λⱼw_ik). Exact element matrices from `∫λ^α = dim!·meas·α!/(|α|+dim)!`
  (`basis.py`). Global orientation: tetrahedra are stored with sorted node indices, so edge and face functions are
  defined from global node order only (Lean `local_edge_increasing`).
* Order 2 is the default for validation (as in HFSS): on an empty WR-90 guide at h = 4 mm the phase error of S21
  over 40-50 mm is 0.15 rad at order 1 and 3e-4 rad at order 2; at h = 1.6 mm 0.014 vs 3e-5 rad.
* Materials: diagonal complex tensors per tetrahedron (εr, μr): isotropic dielectrics with loss
  (`ε = ε' − jε''`), and the uniaxial PML `Λ = diag(s_y s_z/s_x, s_x s_z/s_y, s_x s_y/s_z)`,
  `s_i = 1 − j s_max (d_i/t)²`. Reflection of a TE10 wave from a 15 mm PML with s_max = 2: 0.0416 computed vs
  0.0422 continuum theory.
* Boundary terms: PEC (dofs removed, also zero-thickness metal sheets embedded in the volume mesh), surface
  impedance `+ j k0 Z0/Zs Mt` (first-order ABC: Zs = Z0; good conductor: Zs = (1+j)√(ωμ0/2σ)); resistive sheets.

## Wave ports
At a port plane (outward normal n), the tangential field is expanded in port modes, `E_t = Σ (a_m + b_m) e_m`.
For a mode with propagation constant β and longitudinal field e_z, `n × curl E = −(a − b) h` with
`h = jβ e_t + ∇_t e_z` (for TE modes h = jβe). Projecting with the biorthogonality `∫ e_m · h_n ∝ δ_mn` gives
`p_m = ∫E·h_m / ∫e_m·h_m = a_m + b_m`, and the boundary term `∫ v·(n × curl E) = Σ_m (p_m − 2a_m) ∫ v·h_m`. In the
discrete space: `c = Mt h`, `N = eᵀ Mt h`, the port adds the symmetric rank-1 block `c cᵀ / N` and the right-hand
side `2a c` (Lean `wave_port_exact`). The rank-1 block is kept sparse by **bordering**: one extra unknown p per
mode, `[K c; cᵀ −N][x; p] = [f; 0]`, which also returns the modal amplitude directly. Mode power
`P = N/(j k0 Z0)` (= N/Z_TE for TE modes) normalises the S-matrix. `deembed` shifts the reference plane.

Port modes:
* `RectMode`: analytic TE_mn of a rectangular guide, L2-projected onto the port's edge space (6-point degree-4
  triangle rule).
* `EigenMode`: the 2-D vector eigenproblem on the port triangles in the same edge basis plus hierarchical Lagrange
  elements for e_z (Lee, Sun & Cendes 1991; Jin ch. 8), with `e_z = jβφ`:
  `[S − k0²Tε, 0; 0, 0] u = −β² [Tν, Gν; Gνᵀ, Lν − k0²Pε] u`. Because ∇φ lies exactly in the edge space
  (Lean `whitney_grad`; order 2: `∇(λᵢλⱼ)` is a basis function), `h = jβ(e + Dφ)` is exact.
  - The right-hand matrix is indefinite, which ARPACK's generalised shift-invert mode does not accept: the
    shift-invert is done by hand (eigenvalues of `(A − σB)⁻¹B`, σ = −k0² max(εμ)). With the default ARPACK
    subspace the quasi-TEM mode of a microstrip was missed or ARPACK failed ("no shifts could be applied"):
    ncv ≥ 40 and a fixed start vector.
  - β ≈ 0 static solutions (pure gradients) are discarded.
  - Polarity from an integration line (as in HFSS): the sign of the mode is fixed so that the edge moments near
    the segment p0→p1 integrate positively; without it the two ports of a line got random relative signs.
* Port mode data are computed on the detached (fixed) port mesh. Shape parameters therefore must not move port
  nodes: the knot morphing has per-axis tapers (`cases.morph`); without the taper the x-knot gradient of the
  check case was 1.3 % off finite differences (port remeshing missing from the adjoint), with it 1e-10.

## Lumped ports
Resistive sheet `Zs = R w/l` on the port rectangle plus an impressed current (Norton source); voltage
`V = −(1/w) ∫ E·u dS`; `S_jj = 2V_j/V_s − 1`, `S_ij = 2V_i/V_s` (Lean `lumped_waves`). Parallel-plate TEM line with
both ends loaded by Z_TEM: |S11| < 1e-3, S21 = e^{−jk0L} to 1e-3 (order 2).

## Linear algebra
Intel MKL PARDISO for complex symmetric matrices (mtype 6) through ctypes (`pardiso.py`); pypardiso ships
libmkl_rt but wraps real matrices only, and no MUMPS wheel was installable. On a 125k-unknown indefinite complex
system: 1.1 s vs 99 s with scipy's SuperLU. One factorisation serves the forward and the adjoint solve.

## Gradients
`fem._Solve` is a torch autograd function: backward = adjoint solve with the same factorisation
(`gb = conj(A⁻¹ conj(gx))`, `gA_rc = −gb_r conj(x_c)`). The element formulas, port terms, materials and the knot
morphing are all torch, so `simulate`'s outputs are differentiated exactly. Check case: knots (iris tip, iris
faces, slab faces) and slab εr; adjoint vs central FD 1e-9 – 1e-11.

## Differential test and floating-point order
The first order-2 implementation contracted precomputed weight tensors with einsum. Lean evaluates the same sums
term by term; on a sliver tetrahedron (flatness 1e-6) the two orders differed by 1.4e-10 of scale (cancellation),
above the 1e-12 gate. `basis.mass/stiffness` were rewritten to evaluate in exactly Lean's order (same grouping,
exact zeros kept, chunked over elements; element matrices cached across frequencies): now 208,800 / 208,800
order-2 outputs are bit-identical. The harness's difftest parser also crashed when Lean printed a linter warning
before the results; it now skips non-numeric lines.

## Open structures: what went wrong first
* Microstrip metal classification by the centre of mass of fragmented faces put the whole substrate top plane
  into the metal set (its centre lay inside the strip rectangle): no microstrip, ε_eff 0.37. Metal faces are now
  taken from gmsh's fragment map of the metal sheet.
* Volume classification by centre of mass failed for the PML substrate block wrapping around three sides; by
  bounding box instead.
* A first-order ABC on the port face right next to a small wave-port window absorbed the line's fringing field:
  a matched through-line lost 13 % of the power at 2 GHz (window ±4 × 4 mm), 6.5 % (±12 × 8 mm). With the rest of
  the port face metal ("portwall" = PEC, as the flange of an edge-mounted connector): 0.3 % (PML distance), and
  |S11|²+|S21|² = 1.0000 when the PML is replaced by PEC. Used for both planar benchmarks.
* A box of 20 mm margins and 18 mm air around the patch made the resonance 0.4 dB shallower than a 35 mm box.

## Iris filter (validation): geometry and convergence
WR-3.4, full-height irises on alternating side walls, 100 μm thick, Table 1 "optimized" values, 75 μm milling
fillets at the concave metal corners where an iris meets its wall. First-order elements converged slowly (lower
−10 dB edge 281.8 → 281.0 → 280.2 → 279.8 GHz for h = 80 → 25 μm); order 2: 280.0 / 279.5 / 279.3 GHz at
h = 120 / 80 / 55 μm. The authors' HFSS curve has its upper edge at 309.1 GHz (FEM 309.2) but a lower edge near
277 GHz and an in-band return loss > 25 dB, where the FEM gives 279.3 GHz and 16.8 dB: the geometry as stated
(possibly the fillets or the reference of the lengths) differs from theirs. Sensitivities (order 2):
+10 μm on all lengths → edges −2.3 / −3.2 GHz; +10 μm on all windows → −3.5 / −1.6 GHz (276.1 / 307.7 GHz,
close to the measured 275.65 / 307.95: consistent with ~10 μm wider windows as built). Not used to tune the
model.

## Assumptions
* Patch: L1 = feed length from the port to the patch edge (only the reference phase depends on it); inset gap
  0.63 mm derived from W, H, Ws; infinite substrate and ground (as the MoM tools); copper as zero-thickness PEC;
  substrate loss ε = 3.38 − j0.0074; port in a metal flange at the board edge.
* Low-pass filter: dimensions from the thesis figure labels (20.32 × 2.54 mm section, 2.413 mm feeds 5.65 mm from
  the section ends, h = 0.794 mm); infinite substrate across the filter (PML on ±x), ports at the ends of
  8.466 mm feed lines in a metal flange; lossless; zero-thickness strips.
* Iris filter: wall loss as a surface impedance with σ_eff fitted to the separately measured straight guide; the
  feed guide of the 22 mm block outside the meshed 0.3 mm stubs is applied as TE10 attenuation.
