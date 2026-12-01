"""Verification of the dielectric / non-cubic-cell / CPML extensions (fdtd.step_cpml, microstrip.py): the Lean
statements of proofs/FDTD.lean executed on the solver's own arrays, plus analytic and closed-form benchmarks."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import microstrip as ms  # noqa: E402
from fdtd import (CPML, DT, FDTD, Grid, cpml_b, cpml_c, cpml_coeffs, curl_E, fit_factors, pml_profile,  # noqa: E402
                  psi_zeros, sigma_edges, stable_dt, step, step_cpml)

rng = np.random.default_rng(11)


def rnd(shape, dev):
    return torch.as_tensor(rng.normal(size=shape), dtype=DT, device=dev)


def test_stepG_noPml_equals_step():
    """Lean `stepG_noPml`, `stepG_psi_zero`: without PML and with D = dt the general step is the Yee step."""
    g = Grid(4, 3, 5)
    fd = FDTD(g)
    dev = fd.device
    sh = g.shapes()
    Ca = tuple(rnd(sh[k], dev) for k in ("Ex", "Ey", "Ez"))
    Cb = tuple(rnd(sh[k], dev) for k in ("Ex", "Ey", "Ez"))
    E = tuple(rnd((1,) + sh[k], dev) for k in ("Ex", "Ey", "Ez"))
    H = tuple(rnd((1,) + sh[k], dev) for k in ("Hx", "Hy", "Hz"))
    J = rnd((1,) + sh["Ez"], dev)
    pc = cpml_coeffs(g, CPML({}), dev)
    E1, H1 = step(E, H, Ca, Cb, g.dt, J)
    E2, H2, P = step_cpml(E, H, Ca, Cb, (g.dt,) * 3, J, psi_zeros(g, dev, (1,)), pc)
    for a, b in zip(E1 + H1, E2 + H2):
        assert torch.equal(a, b)
    assert all(float(p.abs().max()) == 0 for p in P.values())


def test_energy_identity_eps_noncubic():
    """Lean `energy_identity_eps` on the solver's step: dielectric + conductor on non-cubic cells,
    W = 1/2 <eps~ E, E> + 1/2 <mu~ H^-, H^+> changes by exactly -dt (<sigma~ Eb, Eb> + <J, Eb>)."""
    sp = (0.41, 0.42, 0.27)
    g = Grid(6, 5, 4, spacing=sp, courant=stable_dt(sp))
    fd = FDTD(g)
    dev = fd.device
    n = (6, 5, 4)
    sig = torch.as_tensor(rng.uniform(0, 2, n), dtype=DT, device=dev)
    eps = torch.as_tensor(rng.uniform(1, 5, n), dtype=DT, device=dev)
    Ca, Cb = fd.coeffs(sig, eps)
    Db = fd.h_coeffs()
    f = fit_factors(sp)
    from fdtd import edge_sigma
    S = sigma_edges(g, sig)
    Me = [e * fc for e, fc in zip(edge_sigma(eps), f)]
    sh = g.shapes()
    E = tuple(rnd((1,) + sh[k], dev) * m for k, m in zip(("Ex", "Ey", "Ez"), fd.masks))
    Hm = tuple(rnd((1,) + sh[k], dev) for k in ("Hx", "Hy", "Hz"))
    src = torch.zeros(sh["Ez"], dtype=DT, device=dev)
    src[3, 2, 1] = 1.0
    pc = cpml_coeffs(g, CPML({}), dev)
    psi = psi_zeros(g, dev, (1,))
    errs, scale = [], 0.0
    for k in range(200):
        vs = math.sin(0.1 * k)
        E1, H1, psi = step_cpml(E, Hm, Ca, Cb, Db, (src * vs).unsqueeze(0), psi, pc)
        Hp = tuple(h - d * c for h, d, c in zip(H1, Db, curl_E(*E1)))
        W0 = 0.5 * sum(float((m * e * e).sum()) for m, e in zip(Me, E)) + \
            0.5 * sum(float((a * b).sum()) * fc for a, b, fc in zip(Hm, H1, f))
        W1 = 0.5 * sum(float((m * e * e).sum()) for m, e in zip(Me, E1)) + \
            0.5 * sum(float((a * b).sum()) * fc for a, b, fc in zip(H1, Hp, f))
        Eb = tuple(0.5 * (a + b) for a, b in zip(E, E1))
        rhs = -g.dt * (sum(float((s * m * e * e).sum()) for s, m, e in zip(S, fd.masks, Eb)) +
                       float((src * vs * Eb[2]).sum()))
        errs.append(abs((W1 - W0) - rhs))
        scale = max(scale, abs(W0))
        E, Hm = E1, H1
    assert max(errs) < 1e-12 * scale


def test_cpml_coefficients_and_memory():
    """Lean `cpmlB_pos`, `cpmlB_le_one`, `cpmlC_abs_le`, `psi_conv`, `psi_bounded` on the solver's profiles."""
    g = Grid(30, 20, 20, spacing=(0.4, 0.42, 0.27), courant=stable_dt((0.4, 0.42, 0.27)))
    pc = cpml_coeffs(g, CPML({"x": (10, 10), "y": (8, 8), "z": (0, 10)}), torch.device("cpu"))
    for (kind, ax), (b, c) in pc.items():
        inside = b > 0
        assert bool(((b > 0) & (b <= 1))[inside].all())
        assert bool((c.abs() <= 1 - b + 1e-15)[inside].all())
        assert bool((c[~inside] == 0).all())
    s, a = pml_profile(5.0, 0.05, 3, torch.tensor([0.3], dtype=DT))
    b = cpml_b(s, a, 0.2)
    c = cpml_c(s, a, b)
    D = rng.normal(size=60)
    psi, hist = 0.0, [0.0]
    for d in D:
        psi = float(b) * psi + float(c) * d
        hist.append(psi)
    n = 60
    conv = sum(float(b) ** (n - 1 - m) * float(c) * D[m] for m in range(n))
    assert abs(hist[-1] - conv) < 1e-12
    assert max(abs(h) for h in hist) <= np.abs(D).max()


def test_cavity_discrete_dispersion():
    """Analytic: the TE101 mode of a dielectric PEC cavity on non-cubic cells oscillates at exactly the Yee
    discrete-dispersion frequency (tests eps~, mu~ and the FIT factors), within 0.5 % of the continuum value."""
    f_fdtd, f_disc, f_cont = ms.cavity_te101()
    assert abs(f_fdtd / f_disc - 1) < 1e-9
    assert abs(f_fdtd / f_cont - 1) < 5e-3


def test_microstrip_line_cpml_and_eps_eff():
    """A matched line through the CPML: no attenuation between probes (|Vb/Va| = 1 to 1e-3, the CPML does not
    reflect back into the line), and eps_eff within 2 % of Hammerstad-Jensen."""
    ee, amp = ms.line_eps_eff([2e9, 4e9], nsteps=2000)
    ee_hj, _ = ms.hammerstad_jensen(6 * 0.4064 / 0.795, 2.2)
    assert abs(amp - 1) < 1e-3
    assert abs(float(ee[0]) / ee_hj - 1) < 0.02
    assert float(ee[1]) > float(ee[0])          # dispersion: eps_eff rises with frequency


def test_lowpass_power_balance_low_frequency():
    """Below the first stop band the filter radiates little: |S11|^2 + |S21|^2 = 1 within 1 % (0.5-4 GHz)."""
    f = np.arange(0.5, 4.01, 0.5) * 1e9
    r = ms.lowpass_sparams(f, nsteps=6000)
    P = r["S11"].abs() ** 2 + r["S21"].abs() ** 2
    assert float((P - 1).abs().max()) < 0.01
