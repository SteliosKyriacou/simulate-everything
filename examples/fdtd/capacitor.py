"""Two-port capacitor topology-optimisation problem on top of fdtd.py.

Geometry (cells of size h, PEC shield box = ground):
    x: [mx air][terminal-1 plate (1 cell)][design nxd][terminal-2 plate (1 cell)][mx air]
    y: [my air][design nyd][my air]
    z: [zb: port edge (z 0..1) + via (z 1..zb)][design nzd][mt air]
Terminal plates cover the full y-z face of the design box. Each terminal is fed by a 1-cell via from the
ground plane (bottom wall); the lumped port (50 ohm) is the z-edge between the ground and the via.
Design: one density per design cell, x in [0,1]  ->  density filter (cone, radius rmin)  ->  tanh projection
(beta, eta)  ->  conductivity sigma(rho) (interpolation, see `interp`)  ->  edge conductivities (mean of 4 cells).
Outputs at f0: the 2-port device admittance Y (ports de-embedded, z-domain exact), series capacitance
C = Im(-Y21)/w~, series conductance G = Re(-Y21), Q = w~ C / G.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn.functional as F

from fdtd import C0, CDT, DT, EPS0, ETA0, FDTD, Grid, Port, RunSpec, default_runspec, network

SIGMA_CU = 5.8e7  # S/m


@dataclass
class CapConfig:
    nxd: int = 40
    nyd: int = 40
    nzd: int = 10
    mx: int = 5
    my: int = 5
    zb: int = 4
    mt: int = 5
    h: float = 50e-6
    f0: float = 5e9
    nsteps: int = 4000
    tau_ps: float = 15.0
    sigma_metal: float = SIGMA_CU      # S/m (fixed terminals/vias and rho = 1)
    sigma_void: float = 0.0            # S/m (rho = 0)
    interp: str = "log"                # 'log' | 'power'
    sigma_floor: float = 1.0           # S/m: lower end of the log interpolation (void = sigma_void exactly)
    p: float = 3.0                     # exponent for 'power'
    rmin: float = 2.0                  # filter radius [cells]
    beta: float = 1.0                  # projection sharpness
    eta: float = 0.5                   # projection threshold
    checkpoint: int = 200              # steps per checkpoint segment for the exact adjoint
    eps_max: float = 1.0               # grey-cell dielectric bump eps = 1 + 4 (eps_max - 1) rho (1 - rho); 1 = off
    R: float = 50.0


class Capacitor:
    def __init__(self, cfg: CapConfig = CapConfig(), device=None):
        self.cfg = c = cfg
        nx = c.mx + 1 + c.nxd + 1 + c.mx
        ny = c.my + c.nyd + c.my
        nz = c.zb + c.nzd + c.mt
        self.x0, self.y0, self.z0 = c.mx + 1, c.my, c.zb             # design box origin (cells)
        xt1, xt2 = c.mx, c.mx + 1 + c.nxd                              # terminal plate x-cells
        yc = c.my + c.nyd // 2
        self.xt = (xt1, xt2)
        # ports: z-edge at node (xt, yc) from z=0 to z=1, the corner of the via cell (xt, yc, 1)
        ports = [Port(xt1, yc, 0, c.R), Port(xt2, yc, 0, c.R)]
        self.grid = Grid(nx, ny, nz, h=c.h, ports=ports)
        self.fd = FDTD(self.grid, device)
        self.device = self.fd.device
        dev = self.device
        smax = c.sigma_metal * c.h * ETA0                               # normalised conductivities
        self.smax, self.svoid, self.sfloor = smax, c.sigma_void * c.h * ETA0, c.sigma_floor * c.h * ETA0
        fixed = torch.zeros((nx, ny, nz), dtype=DT, device=dev)
        for xt in self.xt:
            fixed[xt, c.my:c.my + c.nyd, c.zb:c.zb + c.nzd] = 1.0      # terminal plates
            fixed[xt, yc, 1:c.zb] = 1.0                                 # vias
        self.fixed = fixed
        self.design_mask = torch.zeros_like(fixed)
        self.design_mask[self.x0:self.x0 + c.nxd, self.y0:self.y0 + c.nyd, self.z0:self.z0 + c.nzd] = 1.0
        self.rs: RunSpec = default_runspec(self.grid, c.f0, c.nsteps, tau_si=c.tau_ps * 1e-12)
        self._kernel, self._wsum = self._filter_setup(c.rmin)

    # --------------------------------------------------------------------------- parameterisation
    def _filter_setup(self, r):
        R = int(math.ceil(r)) - 1 if r > 1 else 0
        ax = torch.arange(-R, R + 1, dtype=DT)
        X, Y, Z = torch.meshgrid(ax, ax, ax, indexing="ij")
        w = torch.clamp(r - torch.sqrt(X * X + Y * Y + Z * Z), min=0.0)
        k = w.to(self.device).view(1, 1, *w.shape)
        c = self.cfg
        ones = torch.ones((1, 1, c.nxd, c.nyd, c.nzd), dtype=DT, device=self.device)
        wsum = F.conv3d(ones, k, padding=R)
        return k, wsum

    def filt(self, x):
        R = (self._kernel.shape[-1] - 1) // 2
        return (F.conv3d(x.view(1, 1, *x.shape), self._kernel, padding=R) / self._wsum).view(x.shape)

    def project(self, xt, eta=None):
        b, e = self.cfg.beta, (self.cfg.eta if eta is None else eta)
        if b <= 0:
            return xt
        return (math.tanh(b * e) + torch.tanh(b * (xt - e))) / (math.tanh(b * e) + math.tanh(b * (1 - e)))

    def interp(self, rho):
        c = self.cfg
        if c.interp == "log":
            # sigma = s_floor (s_max/s_floor)^rho, blended to s_void at rho -> 0 so that void is exact
            lg = self.sfloor * torch.exp(rho * math.log(self.smax / self.sfloor))
            return self.svoid + rho * (lg - self.svoid)
        if c.interp == "power":
            return self.svoid + (self.smax - self.svoid) * rho ** c.p
        raise ValueError(c.interp)

    def physical(self, x, eta=None):
        return self.project(self.filt(x), eta)

    def sigma_cells(self, x, eta=None):
        c = self.cfg
        rho = self.physical(x, eta)
        s = self.fixed * self.smax
        s = s + (1 - self.fixed) * self.svoid
        sd = self.interp(rho)
        s = s.clone()
        s[self.x0:self.x0 + c.nxd, self.y0:self.y0 + c.nyd, self.z0:self.z0 + c.nzd] = sd
        return s

    # --------------------------------------------------------------------------- outputs
    def outputs(self, run):
        g, rs = self.grid, self.rs
        sp = [ETA0 / p.R for p in g.ports]
        ZL, Y, wt = network(run["Vhat"], run["Ihat"], rs.omega, g.dt, sp)
        y21 = -Y[1, 0]
        Cn = y21.imag / wt                       # normalised capacitance
        C = Cn * EPS0 * g.h                      # farad
        G = y21.real / ETA0                      # siemens
        w_si = wt * C0 / g.h
        Ys = Y / ETA0
        return dict(C_fF=C * 1e15, G_uS=G * 1e6, Q=w_si * C / G, Y=Ys, ZL=ZL * ETA0, Cn=Cn,
                    C11_fF=(Y[0, 0] + Y[0, 1]).imag / wt * EPS0 * g.h * 1e15,
                    C22_fF=(Y[1, 1] + Y[1, 0]).imag / wt * EPS0 * g.h * 1e15,
                    recip=(Y[0, 1] - Y[1, 0]).abs() / Y[1, 0].abs())

    def eps_cells(self, x, eta=None):
        """Relative permittivity per cell: 1 everywhere except grey design cells (bump, exactly 1 at rho = 0
        and rho = 1, so binary designs are air/copper). None when eps_max = 1 (vacuum, original update)."""
        c = self.cfg
        if c.eps_max == 1.0:
            return None
        rho = self.physical(x, eta)
        e = torch.ones_like(self.fixed)
        e = e.clone()
        e[self.x0:self.x0 + c.nxd, self.y0:self.y0 + c.nyd, self.z0:self.z0 + c.nzd] = \
            1.0 + 4.0 * (c.eps_max - 1.0) * rho * (1.0 - rho)
        return e

    def evaluate(self, x, grad=False, field_dft=False, eta=None):
        sig = self.sigma_cells(x, eta)
        run = self.fd.run(sig, self.rs, field_dft=field_dft,
                          checkpoint_every=self.cfg.checkpoint if grad else None, eps_cell=self.eps_cells(x, eta))
        return self.outputs(run), run, sig

    def volume(self, x):
        return self.physical(x).mean()

    def dc_conductance(self, x, sigma_bg=1e-4, eta=None):
        """DC conductance [S] between the two terminal plates through the design box (log interpolation in
        SI plus a background sigma_bg so that perfect gaps have a finite, smooth log G). Exact gradient
        (Thomson's principle; dcsolve.py). Not covered by proofs/FDTD.lean."""
        from dcsolve import dc_conductance
        c = self.cfg
        sig = self.interp(self.physical(x, eta)) / (c.h * ETA0) + sigma_bg
        plates = [(j, k) for j in range(c.nyd) for k in range(c.nzd)]
        return dc_conductance(sig, c.sigma_metal, plates, c.h)

    def length_scale(self, x, eta_e=0.75, eta_d=0.25):
        """Geometric minimum-width / minimum-gap constraints (Zhou et al. 2015): non-negative, zero on thick
        solid / wide void (not covered by proofs/FDTD.lean)."""
        xt = self.filt(x)
        rho = self.project(xt)
        gx = torch.zeros_like(xt)
        for d in range(3):
            df = torch.diff(xt, dim=d)
            k = 2 * (xt.dim() - 1 - d)
            lo, hi = [0] * 6, [0] * 6
            lo[k], hi[k + 1] = 1, 1
            bw, fw = F.pad(df, lo), F.pad(df, hi)
            gx = gx + 0.5 * (bw * bw + fw * fw)
        ind = torch.exp((-self.cfg.rmin ** 4) * gx)
        ts = torch.clamp(xt - eta_e, max=0.0)
        tv = torch.clamp(eta_d - xt, max=0.0)
        return (rho * ind * ts * ts).mean(), ((1 - rho) * ind * tv * tv).mean()

    # --------------------------------------------------------------------------- gradients
    def grad_exact(self, x, out_key="C_fF", eta=None):
        """Exact discrete adjoint: reverse mode through the whole time loop (checkpointed)."""
        xg = x.detach().clone().requires_grad_(True)
        o, _, _ = self.evaluate(xg, grad=True, eta=eta)
        val = o[out_key]
        (g,) = torch.autograd.grad(val, xg)
        return float(val.detach()), g

    def grad_reciprocity(self, x, out_key="C_fF", eta=None):
        """Frequency-domain ('continuous') adjoint by reciprocity: the adjoint field of Z_L,ij is the forward
        field of excitation i, so dZ_L,ij/dsigma_e = -cos(w dt/2) Ehat_i[e] Ehat_j[e] / (Ihat_i Ihat_j).
        Exact for the infinite-time z-transform; differs from the exact discrete gradient of the truncated
        run by the truncation error only. Costs one forward run with field DFTs (no reverse sweep)."""
        g, rs = self.grid, self.rs
        with torch.no_grad():
            sig = self.sigma_cells(x, eta)
            run = self.fd.run(sig, rs, field_dft=True, eps_cell=self.eps_cells(x, eta))
        Vhat, Ihat = run["Vhat"].detach(), run["Ihat"].detach()
        # objective as a function of Z_L (autograd on 2x2 complex)
        ZL0 = (Vhat / Ihat.unsqueeze(0)).clone().requires_grad_(True)
        sp = [ETA0 / p.R for p in g.ports]
        c = math.cos(0.5 * rs.omega * g.dt)
        Y = torch.linalg.inv(ZL0) - c * torch.diag(torch.tensor(sp, dtype=CDT, device=self.device))
        wt = 2.0 * math.sin(0.5 * rs.omega * g.dt) / g.dt
        y21 = -Y[1, 0]
        vals = {"C_fF": y21.imag / wt * EPS0 * g.h * 1e15, "G_uS": y21.real / ETA0 * 1e6}
        keys = [out_key] if isinstance(out_key, str) else list(out_key)
        Eh = run["Ehat"]
        P = len(g.ports)
        xg = x.detach().clone().requires_grad_(True)
        from fdtd import edge_sigma
        S = edge_sigma(self.sigma_cells(xg, eta))
        ec = self.eps_cells(xg, eta)
        Ep = edge_sigma(ec) if ec is not None else None
        res = {}
        for key in keys:
            (gZ,) = torch.autograd.grad(vals[key], ZL0, retain_graph=True)   # conj(d val / d Z) (torch convention)
            dZ = gZ.conj()
            # d val / d sigma_e = Re( sum_ij dval/dZ_ij * dZ_ij/dsigma_e )
            dsig, deps = [], []
            for comp in range(3):
                acc = torch.zeros(Eh[comp].shape[1:], dtype=CDT, device=self.device)
                for i in range(P):
                    for j in range(P):
                        acc = acc + dZ[i, j] * Eh[comp][i] * Eh[comp][j] / (Ihat[i] * Ihat[j])
                # z-domain operator entry per edge ~ (j w~ eps + cos(w dt/2) sigma): same fields, swapped factor
                dsig.append((acc * (-c)).real * self.fd.masks[comp])
                deps.append((acc * (-1j * wt)).real * self.fd.masks[comp])
            # chain: sigma_edge, eps_edge -> cells -> x (autograd through the cheap parameterisation only)
            tot = sum((S[k] * dsig[k]).sum() for k in range(3))
            if Ep is not None:
                tot = tot + sum((Ep[k] * deps[k]).sum() for k in range(3))
            (gx,) = torch.autograd.grad(tot, xg, retain_graph=True)
            res[key] = (float(vals[key].detach()), gx)
        if isinstance(out_key, str):
            return res[out_key]
        return res
