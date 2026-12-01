"""Case producer for the Lean <-> solver differential test (`simulate check` runs it).

Every expected value is computed by the solver's OWN functions (fdtd.py / capacitor.py): nothing here
re-implements a formula. Lean recomputes the outputs with the definitions proved in proofs/FDTD.lean and
`simulate check` compares them (IEEE-754 bit patterns, tolerance 1e-12 relative).
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_everything.difftest import emit  # noqa: E402
from fdtd import (DT, ETA0, FDTD, PSI_KEYS, Grid, Port, cpml_b, cpml_c, dft, edge_sigma, fit_factors,  # noqa: E402
                  network, pml_profile, sigma_edges, stable_dt, step, step_cpml, update_coeffs)
from capacitor import CapConfig, Capacitor  # noqa: E402

rng = np.random.default_rng(20261127)
dev = torch.device("cpu")
T = lambda x: torch.as_tensor(np.asarray(x, dtype=float), dtype=DT)  # noqa: E731
fl = lambda t: t.detach().reshape(-1).tolist()  # noqa: E731

# 1. conduction update coefficients: void, gray, copper-like, masked
for _ in range(200):
    s = float(rng.choice([0.0, 10 ** rng.uniform(-4, 7), rng.uniform(0, 5)]))
    dt = float(rng.choice([0.99 / math.sqrt(3), rng.uniform(0.05, 0.6)]))
    mask = float(rng.choice([0.0, 1.0]))
    Ca, Cb = update_coeffs(T([s]), dt, T([mask]))
    emit("coeffs", [mask, s, dt], [float(Ca[0]), float(Cb[0])])

# 1b. conduction update with a grey-cell permittivity (eps >= 1)
for _ in range(120):
    s = float(rng.choice([0.0, 10 ** rng.uniform(-4, 7), rng.uniform(0, 5)]))
    dt = float(rng.choice([0.99 / math.sqrt(3), rng.uniform(0.05, 0.6)]))
    mask = float(rng.choice([0.0, 1.0]))
    e = float(rng.choice([1.0, rng.uniform(1.0, 10.0)]))
    Ca, Cb = update_coeffs(T([s]), dt, T([mask]), T([e]))
    emit("coeffseps", [mask, s, dt, e], [float(Ca[0]), float(Cb[0])])

# 2. edge conductivities incl. port resistors, several small grids
for nx, ny, nz in ((1, 1, 1), (2, 3, 2), (3, 2, 4), (4, 4, 3)):
    for _ in range(4):
        ports = [Port(int(rng.integers(1, nx + 1)) % (nx + 1), int(rng.integers(0, ny + 1)), int(rng.integers(0, nz)),
                      float(rng.uniform(10, 100))) for _ in range(int(rng.integers(0, 3)))]
        g = Grid(nx, ny, nz, ports=ports)
        sc = T(rng.uniform(0, 1, (nx, ny, nz)) * rng.choice([1.0, 1e6], (nx, ny, nz)))
        S = sigma_edges(g, sc)
        args = [nx, ny, nz, len(ports)]
        for p in ports:
            args += [p.i, p.j, p.k, ETA0 / p.R]
        emit("edgesig", args + fl(sc), fl(S[0]) + fl(S[1]) + fl(S[2]))

# 3. one Yee step (H then E, padded curls, port source) on random states and coefficients
for nx, ny, nz in ((1, 1, 1), (2, 2, 2), (3, 2, 4), (2, 4, 3)):
    for _ in range(5):
        g = Grid(nx, ny, nz)
        sh = g.shapes()
        dt = float(rng.uniform(0.1, 0.58))
        Ca = tuple(T(rng.uniform(-1, 1, sh[k])) for k in ("Ex", "Ey", "Ez"))
        Cb = tuple(T(rng.uniform(0, 0.6, sh[k])) for k in ("Ex", "Ey", "Ez"))
        src = T(np.where(rng.uniform(size=sh["Ez"]) < 0.2, rng.uniform(0.01, 1, sh["Ez"]), 0.0))
        vs = float(rng.normal())
        E = tuple(T(rng.normal(size=(1,) + sh[k])) for k in ("Ex", "Ey", "Ez"))
        H = tuple(T(rng.normal(size=(1,) + sh[k])) for k in ("Hx", "Hy", "Hz"))
        E2, H2 = step(E, H, Ca, Cb, dt, (src * vs).unsqueeze(0))
        args = [nx, ny, nz, dt, vs] + sum((fl(c) for c in Ca), []) + sum((fl(c) for c in Cb), []) + fl(src)
        args += sum((fl(e) for e in E), []) + sum((fl(h) for h in H), [])
        emit("step", args, sum((fl(e) for e in E2), []) + sum((fl(h) for h in H2), []))

# 4. running DFT of a port voltage and of the Norton source current
for _ in range(30):
    N = int(rng.integers(1, 60))
    w, dt, sp = float(rng.uniform(1e-3, 0.5)), float(rng.uniform(0.1, 0.58)), float(rng.uniform(0.5, 10))
    V = T(rng.normal(size=(1, 1, N + 1)))
    Vs = T(rng.normal(size=N))
    o = dft(V, Vs, w, dt, [sp], dev)
    emit("dft", [N, w, dt, sp] + fl(V) + fl(Vs),
         [float(o["Vhat"][0, 0].real), float(o["Vhat"][0, 0].imag), float(o["Ihat"][0].real), float(o["Ihat"][0].imag)])

# 5. two-port network: de-embedding of the port resistors and the series capacitance (Capacitor.outputs)
cap = Capacitor(CapConfig(nxd=4, nyd=4, nzd=2, mx=1, my=1, zb=2, mt=1), device=dev)
sp = [ETA0 / p.R for p in cap.grid.ports]
for _ in range(60):
    Vhat = torch.complex(T(rng.normal(size=(2, 2))), T(rng.normal(size=(2, 2))))
    Ihat = torch.complex(T(rng.normal(size=2)), T(rng.normal(size=2)))
    out = cap.outputs({"Vhat": Vhat, "Ihat": Ihat})
    _, Y, _ = network(Vhat, Ihat, cap.rs.omega, cap.grid.dt, sp)
    args = [cap.rs.omega, cap.grid.dt, sp[0], sp[1]]
    for i in range(2):
        for b in range(2):
            args += [float(Vhat[i, b].real), float(Vhat[i, b].imag)]
    args += [float(Ihat[0].real), float(Ihat[0].imag), float(Ihat[1].real), float(Ihat[1].imag)]
    exp = []
    for i in range(2):
        for b in range(2):
            exp += [float(Y[i, b].real), float(Y[i, b].imag)]
    emit("network", args, exp + [float(out["Cn"])])

# 6. projection and conductivity interpolation (Capacitor.project / Capacitor.interp)
for beta in (1.0, 4.0, 32.0):
    for eta in (0.3, 0.5, 0.7):
        cap.cfg.beta, cap.cfg.eta = beta, eta
        x = T(np.concatenate([[0.0, 1.0, eta], rng.uniform(0, 1, 12)]))
        y = cap.project(x)
        for a, b in zip(x.tolist(), y.tolist()):
            emit("project", [beta, eta, a], [b])
cap.cfg.beta, cap.cfg.eta = 1.0, 0.5
L = math.log(cap.smax / cap.sfloor)
rho = T(np.concatenate([[0.0, 1.0], rng.uniform(0, 1, 30)]))
sig = cap.interp(rho)
for a, b in zip(rho.tolist(), sig.tolist()):
    emit("interp", [cap.svoid, cap.sfloor, L, a], [b])

# 7. density filter (cone kernel, renormalised at the design-box walls) on small designs
for (nx, ny, nz), r in (((3, 3, 2), 1.5), ((5, 4, 3), 2.0), ((6, 5, 4), 3.0), ((4, 4, 4), 2.6), ((3, 2, 2), 1.0)):
    c = Capacitor(CapConfig(nxd=nx, nyd=ny, nzd=nz, mx=1, my=1, zb=2, mt=1, rmin=r), device=dev)
    for _ in range(3):
        x = T(rng.uniform(0, 1, (nx, ny, nz)))
        R = (c._kernel.shape[-1] - 1) // 2
        emit("filter", [nx, ny, nz, r, R] + fl(x), fl(c.filt(x)))

# 8. non-cubic cells: CFL time step and FIT material factors
for _ in range(40):
    sp = tuple(float(v) for v in rng.uniform(0.2, 2.0, 3))
    f = float(rng.choice([0.99, rng.uniform(0.3, 1.0)]))
    emit("geom", [f, *sp], [stable_dt(sp, f), *fit_factors(sp)])

# 9. edge coefficients on a non-cubic grid with dielectric and conductor (FDTD.coeffs, interior x-edge)
for _ in range(60):
    sp = tuple(float(v) for v in rng.uniform(0.2, 2.0, 3))
    g = Grid(2, 2, 2, spacing=sp, courant=stable_dt(sp))
    fd = FDTD(g, dev)
    s = float(rng.choice([0.0, 10 ** rng.uniform(-3, 5)]))
    e = float(rng.choice([1.0, 2.2, rng.uniform(1.0, 12.0)]))
    sc, ec = torch.full((2, 2, 2), s, dtype=DT), torch.full((2, 2, 2), e, dtype=DT)
    Ca, Cb = fd.coeffs(sc, ec)
    Se, Ee = edge_sigma(sc), edge_sigma(ec)        # the 4-cell means (checked by `edgesig`)
    for c, (i, j, k) in enumerate(((0, 1, 1), (1, 0, 1), (1, 1, 0))):
        f = fit_factors(sp)[c]
        emit("coeffsfit", [1.0, float(Se[c][i, j, k]), float(Ee[c][i, j, k]), f, g.dt],
             [float(Ca[c][i, j, k]), float(Cb[c][i, j, k])])

# 10. CPML profile and recursion coefficients
for _ in range(80):
    smax, amax, m = float(rng.uniform(0.5, 20)), float(rng.choice([0.0, rng.uniform(0, 0.2)])), int(rng.integers(1, 5))
    d = T([rng.uniform(1e-3, 1.0)])
    dt = float(rng.uniform(0.1, 0.58))
    sg, a = pml_profile(smax, amax, m, d)
    b = cpml_b(sg, a, dt)
    emit("cpml", [smax, amax, m, float(d[0]), dt], [float(sg[0]), float(a[0]), float(b[0]), float(cpml_c(sg, a, b)[0])])

# 11. one general Yee step: per-component H coefficients + CPML memory (step_cpml), random everything
for nx, ny, nz in ((1, 1, 1), (2, 2, 2), (3, 2, 4), (2, 4, 3)):
    for _ in range(4):
        g = Grid(nx, ny, nz)
        sh = g.shapes()
        n = (nx, ny, nz)
        dt = float(rng.uniform(0.1, 0.58))
        Db = [float(v) for v in rng.uniform(0.05, 1.0, 3)]
        Ca = tuple(T(rng.uniform(-1, 1, sh[k])) for k in ("Ex", "Ey", "Ez"))
        Cb = tuple(T(rng.uniform(0, 0.6, sh[k])) for k in ("Ex", "Ey", "Ez"))
        src = T(np.where(rng.uniform(size=sh["Ez"]) < 0.2, rng.uniform(0.01, 1, sh["Ez"]), 0.0))
        vs = float(rng.normal())
        E = tuple(T(rng.normal(size=(1,) + sh[k])) for k in ("Ex", "Ey", "Ez"))
        H = tuple(T(rng.normal(size=(1,) + sh[k])) for k in ("Hx", "Hy", "Hz"))
        prof = {}
        for kind, extra in (("h", 0), ("e", 1)):
            for part in ("b", "c"):
                for ax, name in enumerate("xyz"):
                    v = rng.uniform(0, 1, n[ax] + extra) if part == "b" else -rng.uniform(0, 1, n[ax] + extra)
                    v[rng.uniform(size=v.size) < 0.3] = 0.0
                    prof[(kind, part, name)] = T(v)
        pc = {}
        for kind in ("h", "e"):
            for ax, name in enumerate("xyz"):
                shp = [1, 1, 1]
                shp[ax] = -1
                pc[(kind, name)] = (prof[(kind, "b", name)].view(shp), prof[(kind, "c", name)].view(shp))
        psi = {k: T(rng.normal(size=(1,) + sh[v])) for k, v in PSI_KEYS.items()}
        E2, H2, P2 = step_cpml(E, H, Ca, Cb, Db, (src * vs).unsqueeze(0), psi, pc)
        args = [nx, ny, nz, dt, vs] + Db + sum((fl(c) for c in Ca), []) + sum((fl(c) for c in Cb), []) + fl(src)
        args += sum((fl(e) for e in E), []) + sum((fl(h) for h in H), [])
        for kind in ("h", "e"):
            for part in ("b", "c"):
                for name in "xyz":
                    args += fl(prof[(kind, part, name)])
        args += sum((fl(psi[k]) for k in PSI_KEYS), [])
        emit("stepg", args, sum((fl(e) for e in E2), []) + sum((fl(h) for h in H2), []) +
             sum((fl(P2[k]) for k in PSI_KEYS), []))
