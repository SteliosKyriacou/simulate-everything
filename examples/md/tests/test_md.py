"""Verification of the MD solver: each test executes, on real arrays, a statement proved in proofs/MD.lean
(theorem names in brackets), or checks a numerical property the proofs do not cover (convergence, energy
conservation, gradients against finite differences)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.integrate import quad

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from engine import Objective, build_system, initial_state, nve_adjoint, nve_autograd, run  # noqa: E402
from md import (ACC, DT, KB, M_AR, NeighbourList, boltzmann_average_grad, build_pairs, kinetic2,  # noqa: E402
                lj_forces, min_image, pair_lj, pair_lj_switched, rdf_counts, rdf_normalize, structure_factor,
                tail_corrections, verlet_step)

torch.set_num_threads(4)
EPS, SIG = 120 * KB, 3.4


@pytest.fixture(scope="module")
def liquid():
    """108 atoms of LJ argon equilibrated at 85 K (Langevin), C² switched cutoff 7-8 Å."""
    sysm = build_system(3, 0.02125, M_AR)
    x, v, gen = initial_state(sysm, 3, 85.0, 3)
    x, v, _, _ = run(sysm, x, v, torch.tensor(EPS, dtype=DT), torch.tensor(SIG, dtype=DT), 8.0, 600, 0.005,
                     mode="langevin", T=85.0, gamma=5.0, gen=gen, rs=7.0)
    return sysm, x, v


def test_min_image():  # [minImg_bounds, minImg_nearest, minImg_image]
    rng = np.random.default_rng(0)
    L = 17.3
    d = torch.as_tensor(rng.uniform(-5 * L, 5 * L, 10000), dtype=DT)
    m = min_image(d, L)
    assert torch.all(m >= -L / 2) and torch.all(m < L / 2)
    k = torch.round((d - m) / L)
    assert torch.allclose(d - m, k * L, atol=1e-12)
    for j in (-2, -1, 1, 2):
        assert torch.all(m.abs() <= (m + j * L).abs() + 1e-12)


@pytest.mark.parametrize("rs", [None, 6.5])
def test_force_is_energy_gradient(rs):  # [pairLJ_force, pairSw_force]
    r2 = torch.linspace(3.0 ** 2, 7.9 ** 2, 500, dtype=DT).requires_grad_(True)
    u, fr, w, _ = pair_lj(r2, EPS, SIG, 8.0) if rs is None else pair_lj_switched(r2, EPS, SIG, 8.0, rs)
    (du,) = torch.autograd.grad(u.sum(), r2)
    assert torch.allclose(-2 * du, fr, rtol=1e-12, atol=1e-14)
    assert torch.allclose(w, fr * r2, rtol=1e-15)


def test_cutoff_continuity():  # [pairLJ_continuousAt_cutoff, switch_values]
    rc = 8.0
    r2 = torch.tensor([rc * rc * (1 - 1e-12), rc * rc], dtype=DT)
    u = pair_lj(r2, EPS, SIG, rc)[0]
    assert abs(float(u[0])) < 1e-12 and float(u[1]) == 0.0
    us, fs, _, _ = pair_lj_switched(r2, EPS, SIG, rc, 6.5)
    assert abs(float(us[0])) < 1e-12 and abs(float(fs[0])) < 1e-12


def test_neighbour_list_matches_brute_force():
    sysm = build_system(6, 0.02125, M_AR)
    rng = np.random.default_rng(1)
    x = torch.as_tensor(rng.uniform(-0.3, 1.3, size=(sysm.n, 3)) * sysm.box, dtype=DT)
    i, j = build_pairs(x, sysm.box, 9.2)                       # cell list (box / 9.2 >= 3)
    ii, jj = torch.triu_indices(sysm.n, sysm.n, 1)
    d = min_image(x[ii] - x[jj], sysm.box)
    keep = (d * d).sum(1) < 9.2 ** 2
    assert set(zip(i.tolist(), j.tolist())) == set(zip(ii[keep].tolist(), jj[keep].tolist()))


def test_momentum_conservation(liquid):  # [force_sum_zero, verlet_momentum]
    sysm, x, v = liquid
    nl = NeighbourList(sysm.box, 8.0)
    ff = lambda y: (nl.update(y), lj_forces(y, sysm.box, EPS, SIG, 8.0, nl.pairs, 7.0))[1]  # noqa: E731
    F = ff(x)[0]
    assert float(F.sum(0).abs().max()) < 1e-11 * float(F.abs().max())
    p0 = v.sum(0)
    for _ in range(200):
        x, v, F, *_ = verlet_step(x, v, F, 0.005, ACC / M_AR, ff)
    assert float((v.sum(0) - p0).abs().max()) < 1e-11


def test_time_reversibility(liquid):  # [verlet_reversible]
    sysm, x0, v0 = liquid
    nl = NeighbourList(sysm.box, 8.0)
    ff = lambda y: (nl.update(y), lj_forces(y, sysm.box, EPS, SIG, 8.0, nl.pairs, 7.0))[1]  # noqa: E731
    x, v, F = x0, v0, ff(x0)[0]
    for _ in range(50):
        x, v, F, *_ = verlet_step(x, v, F, 0.005, ACC / M_AR, ff)
    v = -v
    for _ in range(50):
        x, v, F, *_ = verlet_step(x, v, F, 0.005, ACC / M_AR, ff)
    assert float((x - x0).abs().max()) < 1e-9 and float((v + v0).abs().max()) < 1e-9


def test_energy_conservation_second_order(liquid):
    """Velocity Verlet: energy fluctuation ~ dt² (the scheme is 2nd order), no drift over 2 ps."""
    sysm, x0, v0 = liquid
    fl = []
    for dt in (0.004, 0.002):
        _, _, _, tr = run(sysm, x0, v0, torch.tensor(EPS, dtype=DT), torch.tensor(SIG, dtype=DT), 8.0,
                          int(2.0 / dt), dt, rs=7.0)
        E = (np.array(tr.U) + 0.5 * np.array(tr.K2)) / sysm.n
        fl.append(E.std())
        assert abs(E[-1] - E[0]) < 5e-3 * abs(np.mean(tr.U) / sysm.n)
    assert 3.3 < fl[0] / fl[1] < 4.7


def test_virial_is_scaling_derivative(liquid):  # [virial_scaling]
    sysm, x, _ = liquid
    lam = torch.tensor(1.0, dtype=DT, requires_grad=True)
    pairs = build_pairs(x, sysm.box, 9.0)
    _, U, W, _ = lj_forces(lam * x, lam * sysm.box, EPS, SIG, 8.0, pairs, 7.0)
    (dU,) = torch.autograd.grad(U, lam)
    assert abs(float(dU) + float(W.detach())) < 1e-10 * abs(float(W.detach()))


def test_tail_corrections_are_integrals():  # [tail_energy_integral, tail_virial_integral]
    rho, rc = 0.0212, 10.2
    u = lambda r: 4 * EPS * ((SIG / r) ** 12 - (SIG / r) ** 6)  # noqa: E731
    du = lambda r: 4 * EPS * (-12 * SIG ** 12 / r ** 13 + 6 * SIG ** 6 / r ** 7)  # noqa: E731
    ut, pt = tail_corrections(EPS, SIG, rc, rho)
    assert math.isclose(ut, rho / 2 * quad(lambda r: 4 * math.pi * r * r * u(r), rc, np.inf)[0], rel_tol=1e-9)
    assert math.isclose(pt, -2 * math.pi / 3 * rho ** 2 * quad(lambda r: r ** 3 * du(r), rc, np.inf)[0], rel_tol=1e-9)


def test_rdf_ideal_gas_and_counts():  # [rdf_total, shell_sum, rdf_ideal]
    rng = np.random.default_rng(2)
    n, L, nb, rmax = 400, 20.0, 20, 10.0
    tot = torch.zeros(nb, dtype=DT)
    nf = 30
    for _ in range(nf):
        x = torch.as_tensor(rng.uniform(0, L, (n, 3)), dtype=DT)
        c = rdf_counts(x, L, nb, rmax)
        d = min_image(x[:, None] - x[None], L)
        r = torch.sqrt((d * d).sum(-1))
        assert float(c.sum()) == float(((r < rmax).sum() - n) / 2)
        tot += c
    g = rdf_normalize(tot, n, L ** 3, nb, rmax, nf)
    assert abs(float(g[5:].mean()) - 1) < 0.02


def test_structure_factor():  # [structureFactor_zero, structureFactor_nonneg]
    rng = np.random.default_rng(3)
    x = torch.as_tensor(rng.uniform(0, 20, (500, 3)), dtype=DT)
    assert math.isclose(float(structure_factor(x, torch.zeros(1, 3, dtype=DT))[0]), 500, rel_tol=1e-12)
    kv = 2 * math.pi / 20 * torch.as_tensor(rng.integers(-6, 7, (400, 3)), dtype=DT)
    kv = kv[(kv * kv).sum(1) > 0]
    s = structure_factor(x, kv)
    assert float(s.min()) >= 0 and abs(float(s.mean()) - 1) < 0.15


def test_fluctuation_formula_finite_ensemble():  # [fluct_formula, fluctGrad_correct, boltz_shift]
    rng = np.random.default_rng(4)
    a0, b0, c0 = (torch.as_tensor(rng.normal(size=12), dtype=DT) for _ in range(3))
    beta = 0.7
    U = lambda t: a0 + t * b0 + t * t * c0  # noqa: E731
    A = lambda t: torch.sin(t * a0) + c0  # noqa: E731
    t0, h = 0.3, 1e-6
    a, g = boltzmann_average_grad(U(t0), b0 + 2 * t0 * c0, A(t0), a0 * torch.cos(t0 * a0), beta)
    fd = (boltzmann_average_grad(U(t0 + h), b0, A(t0 + h), b0, beta)[0]
          - boltzmann_average_grad(U(t0 - h), b0, A(t0 - h), b0, beta)[0]) / (2 * h)
    assert abs(float(g - fd)) < 1e-8 * max(1, abs(float(g)))


@pytest.mark.parametrize("rs", [7.0, None])
def test_trajectory_adjoint_equals_autograd(liquid, rs):  # [trajectory_adjoint]
    """The checkpointed reverse sweep equals plain reverse-mode AD through the loop, for both cutoffs."""
    sysm, x, v = liquid
    obs = {"U": Objective(aU=1 / sysm.n / 100), "P": Objective(aW=1e-3, aK=1e-3), "M": Objective(aM=1 / sysm.n)}
    vals, g = nve_adjoint(sysm, x, v, torch.tensor(EPS, dtype=DT), torch.tensor(SIG, dtype=DT), 8.0, 0.005, 100,
                          obs, ckpt=17, rs=rs)
    for name, ob in obs.items():
        e, s = torch.tensor(EPS, dtype=DT, requires_grad=True), torch.tensor(SIG, dtype=DT, requires_grad=True)
        J = nve_autograd(sysm, x, v, e, s, 8.0, 0.005, 100, ob, rs=rs)
        ref = torch.stack(torch.autograd.grad(J, [e, s]))
        assert abs(vals[name] - float(J.detach())) < 1e-12 * max(1, abs(float(J.detach())))
        assert torch.allclose(g[name], ref, rtol=1e-10, atol=1e-12), (name, g[name], ref)


def test_trajectory_adjoint_vs_finite_differences(liquid):
    """Shifted cutoff (physical model): FD needs tiny steps because pairs crossing r_c make the trajectory only
    piecewise smooth in θ; with h = 1e-8 the adjoint matches."""
    sysm, x, v = liquid
    ob = {"U": Objective(aU=1 / sysm.n / 100)}
    _, g = nve_adjoint(sysm, x, v, torch.tensor(EPS, dtype=DT), torch.tensor(SIG, dtype=DT), 8.0, 0.005, 100, ob)
    h = 1e-8
    f = lambda e, s: nve_adjoint(sysm, x, v, torch.tensor(e, dtype=DT), torch.tensor(s, dtype=DT), 8.0, 0.005, 100, ob)[0]["U"]  # noqa: E731
    fd = [(f(EPS + h, SIG) - f(EPS - h, SIG)) / (2 * h), (f(EPS, SIG + h) - f(EPS, SIG - h)) / (2 * h)]
    assert np.allclose(g["U"].numpy(), fd, rtol=2e-6)


def test_kinetic_temperature_after_equilibration(liquid):
    sysm, _, v = liquid
    T = float(kinetic2(v, sysm.mass)) / ((3 * sysm.n - 3) * KB)
    assert 60 < T < 110
