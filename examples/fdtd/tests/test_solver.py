"""Verification of the FDTD solver on the capacitor application: discrete identities proved in
proofs/FDTD.lean executed on the solver's arrays, independent reference solvers (sparse FDFD, electrostatics), physics benchmarks."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from capacitor import CapConfig, Capacitor  # noqa: E402
from fdtd import (DT, EPS0, ETA0, FDTD, Grid, curl_E, curl_H, network, sigma_edges, step,  # noqa: E402
                  update_coeffs)
from reference import electrostatic_C, fdfd_ZL  # noqa: E402

rng = np.random.default_rng(1)
SMALL = dict(nxd=8, nyd=8, nzd=4, mx=2, my=2, zb=3, mt=2, rmin=1.5)


def rnd(shape, dev):
    return torch.as_tensor(rng.normal(size=shape), dtype=DT, device=dev)


@pytest.fixture(scope="module")
def dev():
    return FDTD(Grid(2, 2, 2)).device


def test_curl_adjoint(dev):
    """Lean `curl_adjoint`: <CE E, H> = <E, CH H> on the whole grid (CH = CE^T)."""
    for nx, ny, nz in ((3, 4, 5), (7, 2, 3), (1, 1, 1)):
        g = Grid(nx, ny, nz)
        sh = g.shapes()
        E = [rnd(sh[k], dev) for k in ("Ex", "Ey", "Ez")]
        H = [rnd(sh[k], dev) for k in ("Hx", "Hy", "Hz")]
        lhs = sum((a * b).sum() for a, b in zip(curl_E(*E), H))
        rhs = sum((a * b).sum() for a, b in zip(E, curl_H(*H)))
        assert abs(float(lhs - rhs)) < 1e-12 * max(1.0, float(abs(lhs)))


def test_div_curlH(dev):
    """Lean `div_curlH`: the node divergence of CH H vanishes at every interior node."""
    g = Grid(5, 4, 6)
    sh = g.shapes()
    gx, gy, gz = curl_H(*[rnd(sh[k], dev) for k in ("Hx", "Hy", "Hz")])
    div = ((gx[1:, 1:-1, 1:-1] - gx[:-1, 1:-1, 1:-1]) + (gy[1:-1, 1:, 1:-1] - gy[1:-1, :-1, 1:-1]) +
           (gz[1:-1, 1:-1, 1:] - gz[1:-1, 1:-1, :-1]))
    assert float(div.abs().max()) < 1e-12


def test_curl_norm_cfl(dev):
    """Hypothesis of Lean `energy_bounded`: ||CE|| <= L with dt L < 2 (power iteration on CH CE)."""
    g = Grid(6, 5, 4)
    mx, my, mz = FDTD(g, dev).masks
    sh = g.shapes()
    E = [rnd(sh[k], dev) * m for k, m in zip(("Ex", "Ey", "Ez"), (mx, my, mz))]
    for _ in range(300):
        E = [a * m for a, m in zip(curl_H(*curl_E(*E)), (mx, my, mz))]
        nrm = math.sqrt(sum(float((a * a).sum()) for a in E))
        E = [a / nrm for a in E]
    L = math.sqrt(nrm)
    assert L <= 2 * math.sqrt(3) + 1e-9
    assert g.dt * L < 2.0


def _energy_run(dev, lossy, source, n=300):
    g = Grid(6, 5, 4, ports=[])
    fd = FDTD(g, dev)
    sig = torch.as_tensor(rng.uniform(0, 2, (6, 5, 4)) if lossy else np.zeros((6, 5, 4)), dtype=DT, device=dev)
    S = sigma_edges(g, sig)
    Ca, Cb = fd.coeffs(sig)
    sh = g.shapes()
    E = tuple(rnd((1,) + sh[k], dev) * m for k, m in zip(("Ex", "Ey", "Ez"), fd.masks))
    H = tuple(rnd((1,) + sh[k], dev) for k in ("Hx", "Hy", "Hz"))
    src = torch.zeros(sh["Ez"], dtype=DT, device=dev)
    if source:
        src[3, 2, 1] = 1.0
    dt = g.dt
    W, rhs = [], []
    Hm = H
    for k in range(n):
        vs = math.sin(0.1 * k) if source else 0.0
        E1, H1 = step(E, Hm, Ca, Cb, dt, (src * vs).unsqueeze(0))
        Hp = tuple(h - dt * c for h, c in zip(H1, curl_E(*E1)))        # H^{n+3/2}
        W.append(0.5 * sum(float((e * e).sum()) for e in E) + 0.5 * sum(float((a * b).sum()) for a, b in zip(Hm, H1)))
        Eb = tuple(0.5 * (a + b) for a, b in zip(E, E1))
        loss = sum(float((s * eb * eb).sum()) for s, eb in zip(S, Eb))
        work = float((src * vs * Eb[2]).sum())
        rhs.append(-dt * (loss + work))
        E, Hm = E1, H1
    return np.array(W), np.array(rhs)


def test_energy_identity(dev):
    """Lean `energy_identity` on the solver's own step: W^{n+1} - W^n = -dt (<sigma Eb, Eb> + <J, Eb>)."""
    W, rhs = _energy_run(dev, lossy=True, source=True)
    dW = np.diff(W)
    assert np.max(np.abs(dW - rhs[:-1])) < 1e-12 * max(1.0, np.abs(W).max())


def test_energy_bounded(dev):
    """Lean `energy_bounded`: no source, sigma >= 0 -> the discrete energy never increases."""
    W, _ = _energy_run(dev, lossy=True, source=False, n=500)
    assert np.all(np.diff(W) <= 1e-12 * W[0])
    W0, _ = _energy_run(dev, lossy=False, source=False, n=500)
    assert np.max(np.abs(W0 - W0[0])) < 1e-11 * W0[0]          # lossless: exactly conserved


def test_coefficients(dev):
    """Lean `ca_abs_le_one`, `cb_pos`, `cn_update`."""
    s = torch.as_tensor(np.concatenate([[0.0], 10 ** rng.uniform(-4, 7, 200)]), dtype=DT)
    dt = 0.99 / math.sqrt(3)
    Ca, Cb = update_coeffs(s, dt, torch.ones_like(s))
    assert float(Ca.abs().max()) <= 1.0 and float(Cb.min()) > 0
    e0, gg = torch.randn(201, dtype=DT), torch.randn(201, dtype=DT)
    e1 = Ca * e0 + Cb * gg
    err = (e1 - e0) - dt * (gg - s * (e0 + e1) / 2)
    assert float((err.abs() / (1 + s * dt)).max()) < 1e-12


@pytest.fixture(scope="module")
def small_case():
    cap = Capacitor(CapConfig(**SMALL, nsteps=12000))
    x = torch.as_tensor(rng.uniform(0, 1, (8, 8, 4)), dtype=DT, device=cap.device)
    with torch.no_grad():
        o, run, sig = cap.evaluate(x)
    return cap, x, o, run, sig


def test_frequency_response_equals_fdfd(small_case):
    """Lean `dft_recurrence`: once the run has decayed, the DFT of the FDTD run is the solution of the z-domain
    FDFD system, assembled independently with sparse Kronecker products and solved by sparse LU."""
    cap, x, o, run, sig = small_case
    ZL_td = (run["Vhat"] / run["Ihat"].unsqueeze(0)).cpu().numpy()
    S = sigma_edges(cap.grid, sig)
    ZL_fd = fdfd_ZL(cap.grid, [s.cpu().numpy() for s in S], [m.cpu().numpy() for m in cap.fd.masks], cap.rs.omega)
    assert np.abs(ZL_td - ZL_fd).max() / np.abs(ZL_fd).max() < 1e-6


def test_deembedding_woodbury(small_case):
    """Y_dev = Z_L^-1 - c diag(sp) equals the inverse of the port block of the UNLOADED operator."""
    cap, x, o, run, sig = small_case
    g = cap.grid
    S = [s.cpu().numpy() for s in sigma_edges(g, sig)]
    for p in g.ports:
        S[2][p.i, p.j, p.k] -= ETA0 / p.R
    Zdev = fdfd_ZL(g, S, [m.cpu().numpy() for m in cap.fd.masks], cap.rs.omega)
    _, Y, _ = network(run["Vhat"], run["Ihat"], cap.rs.omega, g.dt, [ETA0 / p.R for p in g.ports])
    Yref = np.linalg.inv(Zdev)
    assert np.abs(Y.cpu().numpy() - Yref).max() / np.abs(Yref).max() < 1e-5


def test_reciprocity(small_case):
    """Lean `fdfd_symm`, `inv_symm_of_symm`: Y12 = Y21 (here to round-off: the time-domain system itself is
    reciprocal)."""
    cap, x, o, run, sig = small_case
    assert float(o["recip"]) < 1e-12


def _gap_design(g):
    x = torch.ones(40, 40, 10, dtype=DT)
    a = 20 - g // 2
    x[a:a + g] = 0
    return x


@pytest.mark.parametrize("gap", [2, 4])
def test_electrostatic_limit(gap):
    """At low frequency the full-wave two-port capacitance equals the electrostatic mutual capacitance
    (independent Laplace solver on the same voxels) within 1 %."""
    cap = Capacitor(CapConfig(rmin=1.0, beta=0.0, f0=1e9, nsteps=6000))
    x = _gap_design(gap).to(cap.device)
    with torch.no_grad():
        o, run, sig = cap.evaluate(x)
    metal = (sig > 1e3).cpu().numpy()
    lab, _ = ndimage.label(metal)
    l1, l2 = lab[cap.xt[0], cap.y0, cap.z0], lab[cap.xt[1], cap.y0, cap.z0]
    labels = np.zeros_like(lab)
    labels[lab == l1] = 1
    labels[lab == l2] = 2
    Cs = -electrostatic_C(metal, labels)[0, 1] * EPS0 * cap.cfg.h * 1e15
    assert abs(float(o["C_fF"]) - Cs) / Cs < 0.01
    # parallel-plate asymptote: the static value exceeds eps0 A / g only by fringing (< 30 %)
    pp = EPS0 * (40 * 10 * cap.cfg.h ** 2) / (gap * cap.cfg.h) * 1e15
    assert pp < Cs < 1.3 * pp


def test_frequency_dependence_is_series_resonance():
    """C(f) = C0 / (1 - (f/fr)^2): the excess over the static value scales like f^2 (lead/via inductance),
    i.e. the 5 GHz answer contains real full-wave physics, not a numerical artefact."""
    vals = {}
    for f0 in (1e9, 2.5e9, 5e9):
        cap = Capacitor(CapConfig(rmin=1.0, beta=0.0, f0=f0, nsteps=6000))
        with torch.no_grad():
            vals[f0] = float(cap.evaluate(_gap_design(2).to(cap.device))[0]["C_fF"])
    # 1/C = (1/C0) (1 - (f/fr)^2) is linear in f^2
    f2 = np.array([1, 2.5 ** 2, 25.0])
    invC = np.array([1 / vals[1e9], 1 / vals[2.5e9], 1 / vals[5e9]])
    coef = np.polyfit(f2, invC, 1)
    resid = invC - np.polyval(coef, f2)
    assert np.abs(resid).max() < 2e-3 * invC.max()
    assert coef[0] < 0


def test_short_is_inductive():
    """A design that connects the two terminals has Im(-Y21) < 0 (inductive), so maximising C never shorts."""
    cap = Capacitor(CapConfig(rmin=1.0, beta=0.0, nsteps=3000))
    with torch.no_grad():
        o = cap.evaluate(torch.ones(40, 40, 10, dtype=DT, device=cap.device))[0]
    assert float(o["C_fF"]) < 0


def test_parameterisation_lemmas():
    """Lean `proj_zero`, `proj_one`, `interp_void`, `interp_metal`, `filter_const`."""
    cap = Capacitor(CapConfig(**SMALL))
    for b in (1.0, 8.0, 32.0):
        cap.cfg.beta = b
        y = cap.project(torch.tensor([0.0, 1.0], dtype=DT))
        assert abs(float(y[0])) < 1e-15 and abs(float(y[1]) - 1) < 1e-14
    s = cap.interp(torch.tensor([0.0, 1.0], dtype=DT))
    assert float(s[0]) == cap.svoid and abs(float(s[1]) / cap.smax - 1) < 1e-12
    c = torch.full((8, 8, 4), 0.37, dtype=DT, device=cap.device)
    assert float((cap.filt(c) - 0.37).abs().max()) < 1e-15


def test_edge_sigma_lemmas(dev):
    """Lean `edgeSigma_nonneg`, `edgeSigma_const`."""
    g = Grid(4, 3, 5)
    s = torch.as_tensor(rng.uniform(0, 5, (4, 3, 5)), dtype=DT, device=dev)
    for S in sigma_edges(g, s):
        assert float(S.min()) >= 0
    Sx, Sy, Sz = sigma_edges(g, torch.full((4, 3, 5), 2.5, dtype=DT, device=dev))
    assert float((Sx[:, 1:-1, 1:-1] - 2.5).abs().max()) == 0
    assert float((Sz[1:-1, 1:-1, :] - 2.5).abs().max()) == 0


def test_run_length_converged():
    """The default 4000-step run gives C converged to < 5e-4 relative (vs 16000 steps) on the optimised design;
    the port-voltage tail is ~1e-3 of its peak (slow metal/RC modes), which only affects G and Q at the 1 % level."""
    f = HERE / "results/opt_slow/x_final.npy"
    x = torch.as_tensor(np.load(f), dtype=DT) if f.exists() else torch.rand(40, 40, 10, dtype=DT)
    vals = {}
    for ns in (4000, 16000):
        cap = Capacitor(CapConfig(nsteps=ns, rmin=3.0, beta=32.0, sigma_floor=1e-4))
        with torch.no_grad():
            vals[ns] = cap.evaluate(x.to(cap.device))[0]
    assert abs(float(vals[4000]["C_fF"]) / float(vals[16000]["C_fF"]) - 1) < 5e-4
    assert abs(float(vals[4000]["Q"]) / float(vals[16000]["Q"]) - 1) < 0.03
