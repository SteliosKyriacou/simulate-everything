# Proof of the toy solver

The toy "solver" finds u with R(u, p) = u³ + u − p = 0 by Newton's method and reports J = u².

- `jacobian_pos`: the state Jacobian ∂R/∂u = 3u² + 1 is strictly positive for every u. So Newton steps are always
  defined, and the implicit function theorem makes u(p) differentiable. This is the hypothesis the adjoint
  gradient dJ/dp = λ with λ = 2u/(3u²+1) relies on. Proof: `positivity`.
- `residual_strictMono`: u ↦ u³ + u is strictly increasing, so for every p there is at most one solution (the
  solver cannot converge to a "wrong" root). Proof: factor b³ + b − a³ − a = (b − a)(a² + ab + b² + 1), which is
  positive for b > a (`nlinarith`).

Theorem ↔ test: `jacobian_pos`, proved only; `residual_strictMono` ↔ `tests/test_toy.py::test_residual_zero`.
Check: `simulate check .`

Differential test: `resid` is written once for any scalar type; `main` runs it on Float and `simulate check`
compares it with `sim.residual` on 200 random inputs (`difftest.py`).
