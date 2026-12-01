"""Planar microstrip circuits on fdtd.py: dielectric substrate on a PEC ground plane, zero-thickness PEC strips,
CPML on the other five faces, soft current-sheet source, voltage/current probes, S-parameters.

Used by validate.py for the Sheen et al. (1990) low-pass filter benchmark, and by the tests.

Coordinates: cells (i, j, k) along (x, y, z); the ground plane is the bottom wall z = 0; the substrate fills
cells k < nsub everywhere (also inside the PML, so the lines run into it and are absorbed); strips lie in the
node plane k = nsub. Feed lines run along y.

S-parameter extraction (the classic two-run method of Sheen et al. 1990): run the circuit and, in the same
batch, a straight reference line with the same source. The reference gives the incident voltage V_inc at the
port-1 plane; S11 = (V1 - V_inc) / V_inc and |S21| = |V2| / |V_inc| (lossless, equal-width lines, so the
magnitudes need no de-embedding).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from fdtd import (C0, DT, FDTD, CPML, Grid, cpml_coeffs, fit_factors, gauss_deriv, psi_zeros, stable_dt,
                  step_cpml)


@dataclass
class Strip:
    """PEC rectangle covering cells [i0, i1) x [j0, j1) in the plane k = nsub."""
    i0: int
    i1: int
    j0: int
    j1: int


@dataclass
class Layout:
    nx: int
    ny: int
    nz: int
    spacing_mm: tuple             # (dx, dy, dz) [mm]
    eps_r: float
    nsub: int                     # substrate thickness [cells]
    strips: list                  # list[Strip]
    source: tuple                 # (j, i0, i1): soft current sheet on the z-edges under nodes i0..i1 at node row j
    probes: dict = field(default_factory=dict)   # name -> (i, j): voltage under node (i, j), ground to strip
    pml: int = 10                 # CPML layers on x-lo, x-hi, y-lo, y-hi, z-hi (z-lo is the ground plane)


class Planar:
    """Batched planar-circuit FDTD: batch b uses strip set b (all share the source and the probes)."""

    def __init__(self, lay: Layout, strip_sets: list, device=None, courant=0.99):
        self.lay = lay
        sp = tuple(s / 1.0 for s in lay.spacing_mm)               # length unit h = 1 mm
        self.g = g = Grid(lay.nx, lay.ny, lay.nz, h=1e-3, spacing=sp, courant=stable_dt(sp, courant))
        self.fd = FDTD(g, device)
        dev = self.device = self.fd.device
        base = tuple(m.clone() for m in self.fd.masks)
        eps = torch.ones((lay.nx, lay.ny, lay.nz), dtype=DT, device=dev)
        eps[:, :, :lay.nsub] = lay.eps_r
        sig = torch.zeros_like(eps)
        Ca, Cb = [], []
        for strips in strip_sets:
            self.fd.masks = tuple(m.clone() for m in base)
            for s in strips:
                self.fd.pec_sheet("z", lay.nsub, s.i0, s.i1, s.j0, s.j1)
            a, b = self.fd.coeffs(sig, eps)
            Ca.append(a)
            Cb.append(b)
        self.fd.masks = base
        self.B = len(strip_sets)
        self.Ca = tuple(torch.stack([c[k] for c in Ca]) for k in range(3))
        self.Cb = tuple(torch.stack([c[k] for c in Cb]) for k in range(3))
        self.Db = self.fd.h_coeffs()
        n = lay.pml
        self.pc = cpml_coeffs(g, CPML({"x": (n, n), "y": (n, n), "z": (0, n)}), dev)
        js, i0, i1 = lay.source
        src = torch.zeros(g.shapes()["Ez"], dtype=DT, device=dev)
        src[i0:i1 + 1, js, :lay.nsub] = 1.0 / ((i1 - i0 + 1) * lay.nsub)   # unit total current, uniform sheet
        self.src = src

    def dt_seconds(self):
        return self.g.dt * self.g.h / C0

    def run(self, nsteps: int, tau_ps: float = 15.0, t0_factor: float = 4.0):
        """Returns time series {probe: [B, nsteps + 1]} of the voltage V = -sum_k e_z (strip potential) and
        the source waveform."""
        g, lay = self.g, self.lay
        tau = tau_ps * 1e-12 * C0 / g.h
        Js = gauss_deriv(nsteps, g.dt, tau, t0_factor * tau).to(self.device)
        sh = g.shapes()
        E = tuple(torch.zeros((self.B,) + sh[k], dtype=DT, device=self.device) for k in ("Ex", "Ey", "Ez"))
        H = tuple(torch.zeros((self.B,) + sh[k], dtype=DT, device=self.device) for k in ("Hx", "Hy", "Hz"))
        psi = psi_zeros(g, self.device, (self.B,))
        names = list(lay.probes)
        pi = torch.tensor([lay.probes[p][0] for p in names], device=self.device)
        pj = torch.tensor([lay.probes[p][1] for p in names], device=self.device)
        rec = [torch.zeros((self.B, len(names)), dtype=DT, device=self.device)]
        with torch.no_grad():
            for n in range(nsteps):
                E, H, psi = step_cpml(E, H, self.Ca, self.Cb, self.Db, self.src * Js[n], psi, self.pc)
                rec.append(-E[2][:, pi, pj, :lay.nsub].sum(-1))
        V = torch.stack(rec, -1)                                    # [B, probes, nsteps + 1]
        return {p: V[:, q].cpu() for q, p in enumerate(names)}, Js.cpu()

    def spectrum(self, v, f_hz):
        """DFT sum_n v^n exp(-j w n dt) at the frequencies f_hz (numpy or list), complex [..., F]."""
        f = torch.as_tensor(f_hz, dtype=DT)
        n = torch.arange(v.shape[-1], dtype=DT)
        ph = 2 * math.pi * f[:, None] * self.dt_seconds() * n[None, :]
        return torch.complex(v @ torch.cos(ph).T, -(v @ torch.sin(ph).T))


# ---------------------------------------------------------------------------------- Sheen et al. (1990) filter
def sheen_lowpass(pml=10, margin_x=10, ext_y=15, air_z=12, source_offset=10, refine=1):
    """The microstrip low-pass filter of Sheen, Ali, Abouzahra & Kong (1990), on their grid
    (dx, dy, dz) = (0.4064, 0.4233, 0.265) mm, eps_r = 2.2, substrate 3 cells (0.795 mm).
    Circuit (cells, from the coordinates in data/SOURCES.md): low-impedance section 50 x 6 cells
    (20.32 x 2.54 mm) at y = 20..26; port-2 line x = 14..20, y = 0..20; port-1 line x = 30..36, y = 26..46
    (width 6 cells = 2.438 mm). The feed lines continue straight into the CPML (matched lines); the ports are
    the circuit edges y = 0 (port 2) and y = 46 (port 1). `refine` divides every cell by that factor (grid
    convergence study). Returns (layout, [filter strips, reference-line strips])."""
    r = int(refine)
    x0 = pml + r * margin_x
    y0 = pml + r * ext_y
    nx = x0 + r * (50 + margin_x) + pml
    ny = y0 + r * (46 + ext_y) + pml
    nz = r * (3 + air_z) + pml
    X = lambda c: x0 + r * c   # noqa: E731
    Y = lambda c: y0 + r * c   # noqa: E731
    stub = Strip(X(0), X(50), Y(20), Y(26))
    line2 = Strip(X(14), X(20), 0, Y(20))
    line1 = Strip(X(30), X(36), Y(26), ny)
    ref = Strip(X(30), X(36), 0, ny)
    sp = (0.4064 / r, 0.4233 / r, 0.265 / r)
    lay = Layout(nx, ny, nz, sp, 2.2, 3 * r, [stub, line2, line1],
                 source=(Y(46 + source_offset), X(30), X(36)),
                 probes={"port1": (X(33), Y(46)), "port2": (X(17), Y(0))}, pml=pml)
    return lay, [[stub, line2, line1], [ref]]


def lowpass_sparams(f_hz, nsteps=6000, device=None, **kw):
    """|S11|, |S21| (complex S11, S21 magnitudes) of the Sheen filter at f_hz."""
    lay, sets = sheen_lowpass(**kw)
    pl = Planar(lay, sets, device)
    V, _ = pl.run(nsteps)
    V1 = pl.spectrum(V["port1"], f_hz)          # [B, F]
    V2 = pl.spectrum(V["port2"], f_hz)
    Vinc = V1[1]
    S11 = (V1[0] - Vinc) / Vinc
    S21 = V2[0] / Vinc
    tail = float(V["port1"][0, -200:].abs().max() / V["port1"][0].abs().max())
    return {"S11": S11, "S21": S21, "tail": tail, "dt_s": pl.dt_seconds(), "nsteps": nsteps,
            "cells": lay.nx * lay.ny * lay.nz}


# ------------------------------------------------------------------------------------- straight line (Z0, eps_eff)
def line_layout(width_cells=6, pml=10, margin=12, length=80, air_z=12):
    """A straight 50-ohm-class line on the Sheen substrate (feed width 6 dx = 2.438 mm), running through the
    CPML at both ends: probes 'a', 'b' 30 cells apart for the propagation constant."""
    nx = 2 * (pml + margin) + width_cells
    ny = 2 * pml + length
    nz = 3 + air_z + pml
    x0 = pml + margin
    s = Strip(x0, x0 + width_cells, 0, ny)
    ic = x0 + width_cells // 2
    lay = Layout(nx, ny, nz, (0.4064, 0.4233, 0.265), 2.2, 3, [s], source=(pml + 10, x0, x0 + width_cells),
                 probes={"a": (ic, pml + 30), "b": (ic, pml + 60)}, pml=pml)
    return lay, [[s]]


def line_eps_eff(f_hz, nsteps=3000, device=None, **kw):
    """Effective permittivity from the phase delay between probes a and b: eps_eff = (beta c / w)^2."""
    lay, sets = line_layout(**kw)
    pl = Planar(lay, sets, device)
    V, _ = pl.run(nsteps)
    Va = pl.spectrum(V["a"], f_hz)[0]
    Vb = pl.spectrum(V["b"], f_hz)[0]
    dphi = -torch.angle(Vb / Va)                                  # beta * L (wrapped; L short enough)
    dphi = torch.where(dphi < 0, dphi + 2 * math.pi, dphi)
    L = (lay.probes["b"][1] - lay.probes["a"][1]) * lay.spacing_mm[1] * 1e-3
    w = 2 * math.pi * torch.as_tensor(f_hz, dtype=DT)
    return (dphi / L * C0 / w) ** 2, float((Vb.abs() / Va.abs()).min())


def hammerstad_jensen(w_over_h: float, eps_r: float):
    """Quasi-static eps_eff and Z0 of a zero-thickness microstrip (Hammerstad & Jensen 1980)."""
    u = w_over_h
    a = 1 + math.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49 + math.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3)) ** 0.053
    ee = (eps_r + 1) / 2 + (eps_r - 1) / 2 * (1 + 10 / u) ** (-a * b)
    fu = 6 + (2 * math.pi - 6) * math.exp(-(30.666 / u) ** 0.7528)
    z01 = 60 * math.log(fu / u + math.sqrt(1 + (2 / u) ** 2))
    return ee, z01 / math.sqrt(ee)


# --------------------------------------------------------------------------------- dielectric PEC cavity (analytic)
def cavity_te101(n=(12, 6, 10), spacing=(0.5, 0.4, 0.3), eps_r=2.2, nsteps=400, device=None):
    """Closed PEC box filled with dielectric, non-cubic cells. Initial E_y = sin(pi x/a) sin(pi z/c) on the
    edges (the TE101 mode, an exact eigenvector of the discrete curl-curl): the field then oscillates as
    cos(w n dt), and the recurrence e^{n+1} + e^{n-1} = 2 cos(w dt) e^n gives the discrete frequency exactly.
    Returns (f_fdtd, f_discrete_dispersion, f_continuum) in units of c/h (h = 1 length unit)."""
    sp = tuple(float(s) for s in spacing)
    g = Grid(*n, spacing=sp, courant=stable_dt(sp, 0.9))
    fd = FDTD(g, device)
    dev = fd.device
    eps = torch.full(n, eps_r, dtype=DT, device=dev)
    Ca, Cb = fd.coeffs(torch.zeros(n, dtype=DT, device=dev), eps)
    Db = fd.h_coeffs()
    sh = g.shapes()
    E = [torch.zeros((1,) + sh[k], dtype=DT, device=dev) for k in ("Ex", "Ey", "Ez")]
    H = [torch.zeros((1,) + sh[k], dtype=DT, device=dev) for k in ("Hx", "Hy", "Hz")]
    xi = torch.arange(n[0] + 1, dtype=DT, device=dev)
    zk = torch.arange(n[2] + 1, dtype=DT, device=dev)
    mode = torch.sin(math.pi * xi / n[0])[:, None, None] * torch.sin(math.pi * zk / n[2])[None, None, :]
    E[1] = (mode.expand(sh["Ey"]) * sp[1]).unsqueeze(0).clone()      # edge voltage = E_y * dy
    pc = cpml_coeffs(g, CPML({}), dev)
    psi = psi_zeros(g, dev, (1,))
    # H must start at the half step: H^{-1/2} = H^0 + (dt/2) mu~^-1 CE E^0  (leapfrog start of a standing wave)
    # Simpler and exact for the recurrence: record E_y at the centre for all n and use the 3-term recurrence.
    ic, kc = n[0] // 2, n[2] // 2
    rec = [float(E[1][0, ic, 0, kc])]
    E, H = tuple(E), tuple(H)
    with torch.no_grad():
        for _ in range(nsteps):
            E, H, psi = step_cpml(E, H, Ca, Cb, Db, None, psi, pc)
            rec.append(float(E[1][0, ic, 0, kc]))
    import numpy as np
    r = np.array(rec)
    cosw = (r[2:] + r[:-2]) / (2 * r[1:-1])
    good = np.abs(r[1:-1]) > 0.2 * np.abs(r).max()
    w_dt = math.acos(float(np.median(cosw[good])))
    f_fdtd = w_dt / g.dt / (2 * math.pi)
    # discrete dispersion: (2/dt)^2 sin^2(w dt/2) = (1/eps) sum_i (2/d_i)^2 sin^2(k_i d_i/2), k = (pi/a, 0, pi/c)
    a, c = n[0] * sp[0], n[2] * sp[2]
    rhs = ((2 / sp[0]) ** 2 * math.sin(math.pi / a * sp[0] / 2) ** 2 +
           (2 / sp[2]) ** 2 * math.sin(math.pi / c * sp[2] / 2) ** 2) / eps_r
    f_disc = 2 / g.dt * math.asin(g.dt * math.sqrt(rhs) / 2) / (2 * math.pi)
    f_cont = 0.5 / math.sqrt(eps_r) * math.sqrt(1 / a ** 2 + 1 / c ** 2)
    return f_fdtd, f_disc, f_cont
