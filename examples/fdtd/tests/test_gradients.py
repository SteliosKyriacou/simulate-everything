"""Gradient verification: exact discrete adjoint vs central finite differences vs the reciprocity
(frequency-domain / continuous) adjoint."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from capacitor import CapConfig, Capacitor  # noqa: E402
from fdtd import DT  # noqa: E402

SMALL = dict(nxd=8, nyd=8, nzd=4, mx=2, my=2, zb=3, mt=2, rmin=1.5, beta=1.0, sigma_floor=1e-4)


def _design(kind, dev):
    rng = np.random.default_rng(3)
    if kind == "grey":
        x = 0.3 + 0.4 * rng.uniform(size=(8, 8, 4))
    else:  # a capacitor: two blocks with a 2-cell gap, slightly perturbed
        x = np.ones((8, 8, 4))
        x[3:5] = 0.0
        x = np.clip(x + 0.1 * rng.normal(size=x.shape), 0, 1)
    return torch.as_tensor(x, dtype=DT, device=dev)


@pytest.mark.parametrize("kind", ["grey", "capacitor"])
def test_exact_adjoint_vs_fd(kind):
    cap = Capacitor(CapConfig(**SMALL, nsteps=3000))
    x = _design(kind, cap.device)
    C, g = cap.grad_exact(x)
    d = torch.as_tensor(np.random.default_rng(5).normal(size=x.shape), dtype=DT, device=cap.device)
    ad = float((g * d).sum())
    errs = []
    for h in (1e-3, 1e-4, 1e-5):
        with torch.no_grad():
            fp = float(cap.evaluate(x + h * d)[0]["C_fF"])
            fm = float(cap.evaluate(x - h * d)[0]["C_fF"])
        errs.append(abs((fp - fm) / (2 * h) - ad) / abs(ad))
    assert min(errs) < 1e-6, errs
    if kind == "capacitor":
        assert C > 0


@pytest.mark.parametrize("kind", ["grey", "capacitor"])
def test_reciprocity_adjoint_matches_exact(kind):
    """Lean `inv_entry_hasDerivAt` + `dft_recurrence`: once the run has decayed, the gradient from the
    product of the two forward port fields equals the exact discrete gradient. For grey designs this holds to
    1e-10; with near-copper cells the Crank-Nicolson metal modes (|Ca| ~ 1 - 4/(sigma dt)) decay over ~1e5
    steps, the DFT residual of `dft_recurrence` does not vanish, and the agreement saturates at ~1e-3."""
    cap = Capacitor(CapConfig(**SMALL, nsteps=8000))
    x = _design(kind, cap.device)
    _, ge = cap.grad_exact(x)
    _, gr = cap.grad_reciprocity(x)
    tol = 1e-5 if kind == "grey" else 3e-3
    assert float((ge - gr).abs().max() / ge.abs().max()) < tol


def test_eps_gradient():
    """Grey-cell dielectric bump: binary designs unchanged; near an all-air design the capacitance gradient is
    first order (reciprocity = exact = FD), whereas without the bump it vanishes."""
    import numpy as np
    import torch
    from capacitor import CapConfig, Capacitor
    kw = dict(nxd=8, nyd=8, nzd=4, mx=2, my=2, zb=3, mt=2, nsteps=8000, rmin=1.5, beta=1.0, sigma_floor=1e-4)
    cap = Capacitor(CapConfig(**kw, eps_max=10.0))
    xb = torch.as_tensor((np.random.default_rng(0).uniform(size=(8, 8, 4)) > 0.5).astype(float), device=cap.device)
    capb = Capacitor(CapConfig(**{**kw, "rmin": 1.0, "beta": 0.0}, eps_max=10.0))     # no filter, no projection
    e = capb.eps_cells(xb.to(capb.device))
    assert float((e - 1).abs().max()) < 1e-12
    x = torch.as_tensor(0.01 * np.random.default_rng(5).uniform(size=(8, 8, 4)), device=cap.device)
    _, gr = cap.grad_reciprocity(x)
    _, ge = cap.grad_exact(x)
    d = torch.as_tensor(np.random.default_rng(4).normal(size=x.shape), device=cap.device)
    h = 1e-5
    with torch.no_grad():
        fd = (float(cap.evaluate(x + h * d)[0]["C_fF"]) - float(cap.evaluate(x - h * d)[0]["C_fF"])) / (2 * h)
    assert float((ge * d).sum()) == pytest.approx(fd, rel=1e-6)
    assert float((gr * d).sum()) == pytest.approx(fd, rel=1e-3)
    cap0 = Capacitor(CapConfig(**kw))
    _, g0 = cap0.grad_reciprocity(x)
    assert float(g0.abs().max()) < 1e-6 * float(gr.abs().max())
