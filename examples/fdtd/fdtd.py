"""General 3-D Yee FDTD (full-wave Maxwell) in PyTorch float64 (GPU or CPU): conductors (Crank-Nicolson
conduction term), dielectrics, PEC walls and PEC sheets, lumped ports, convolutional PML (CPML), on-the-fly DFT,
z-domain network extraction. Every update rule here is defined once more in proofs/FDTD.lean (proved over R,
executed over Float by the differential test, difftest.py).

Normalised units: length unit h, c = 1, eps0 = mu0 = 1 (so eta0 = 1). SI conversion:
    t = t^ * h / c,   sigma = sigma^ / (h * eta0),   Z = Z^ * eta0,   C = C^ * eps0 * h.
Cells may be non-cubic: Grid.spacing = (dx, dy, dz) in units of h. The state is then the finite-integration
(FIT) one: E holds edge voltages (E * edge length) and H dual-edge magnetic voltages (H * dual-edge length),
so the curls stay the unit-incidence operators below and the geometry enters only as material factors
A/L (dual area over edge length, `fit_factors`): eps~ = eps A/L on edges, mu~ = A/L on faces. For cubic cells
(the default) all factors are 1 and E, H are the plain field values.

Grid: nx * ny * nz cells inside a perfectly conducting (PEC) box (the shield / ground).
Field layout (standard Yee):
    Ex (nx, ny+1, nz+1)  Ey (nx+1, ny, nz+1)  Ez (nx+1, ny+1, nz)     [edges]
    Hx (nx+1, ny, nz)    Hy (nx, ny+1, nz)    Hz (nx, ny, nz+1)       [faces]
Update (leapfrog, Crank-Nicolson conduction term, Taflove eq. 3.31):
    H^{n+1/2} = H^{n-1/2} - dt * CE E^n
    E^{n+1}   = Ca E^n + Cb (CH H^{n+1/2} - Js^{n+1/2}),   Ca = (1 - s dt/2)/(1 + s dt/2),  Cb = dt/(1 + s dt/2)
with CH = CE^T (zero padding of H outside the box; proved in proofs/FDTD.lean) and tangential E = 0 on the
box walls (Ca = Cb = 0 there; `pec_sheet` adds zero-thickness PEC strips the same way). Lumped port p on a z-edge: resistor R (conductivity sp = 1/R^ on that edge)
in parallel with a Norton current source Js = sp * Vs(t) (a Thevenin source Vs behind R).
Port voltage V = -Ez (potential of the top node relative to the bottom one).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

DT = torch.float64
CDT = torch.complex128
C0 = 299792458.0
MU0 = 4e-7 * math.pi
EPS0 = 1.0 / (MU0 * C0 * C0)
ETA0 = MU0 * C0


def default_device():
    """GPU if available; override with FDTD_DEVICE=cpu|cuda."""
    import os
    d = os.environ.get("FDTD_DEVICE")
    if d:
        return torch.device(d)
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@dataclass
class Port:
    i: int          # node indices of the bottom end of a z-edge: edge Ez[i, j, k]
    j: int
    k: int
    R: float = 50.0  # ohm


@dataclass
class Grid:
    nx: int
    ny: int
    nz: int
    h: float = 50e-6             # cell size [m]
    courant: float = 0.99 / math.sqrt(3.0)     # the normalised time step dt (cubic cells: 0.99 x CFL limit)
    ports: list = field(default_factory=list)
    spacing: tuple = (1.0, 1.0, 1.0)           # cell edge lengths (dx, dy, dz) in units of h

    @property
    def dt(self) -> float:       # normalised time step (h = c = 1)
        return self.courant

    @property
    def cubic(self) -> bool:
        return tuple(self.spacing) == (1.0, 1.0, 1.0)

    def shapes(self):
        nx, ny, nz = self.nx, self.ny, self.nz
        return dict(Ex=(nx, ny + 1, nz + 1), Ey=(nx + 1, ny, nz + 1), Ez=(nx + 1, ny + 1, nz),
                    Hx=(nx + 1, ny, nz), Hy=(nx, ny + 1, nz), Hz=(nx, ny, nz + 1))


def stable_dt(spacing, factor=0.99) -> float:
    """`factor` times the 3-D Yee CFL limit 1/sqrt(1/dx^2 + 1/dy^2 + 1/dz^2) (normalised, c = 1)."""
    return factor / math.sqrt(sum(1.0 / s ** 2 for s in spacing))


def fit_factors(spacing):
    """FIT material factors A/L per component: (dy dz/dx, dx dz/dy, dx dy/dz). x-edges and x-faces share the
    same factor (dual area over edge length = face area over dual-edge length on a uniform grid)."""
    sx, sy, sz = spacing
    return (sy * sz / sx, sx * sz / sy, sx * sy / sz)


# ----------------------------------------------------------------------------------------------- operators
def curl_E(Ex, Ey, Ez):
    """CE: edge field -> face field (forward differences). Arrays may carry leading batch dims."""
    Cx = (Ez[..., :, 1:, :] - Ez[..., :, :-1, :]) - (Ey[..., :, :, 1:] - Ey[..., :, :, :-1])
    Cy = (Ex[..., :, :, 1:] - Ex[..., :, :, :-1]) - (Ez[..., 1:, :, :] - Ez[..., :-1, :, :])
    Cz = (Ey[..., 1:, :, :] - Ey[..., :-1, :, :]) - (Ex[..., :, 1:, :] - Ex[..., :, :-1, :])
    return Cx, Cy, Cz


def _dpad(a, dim):
    """Difference along `dim` after padding one zero on both sides: (a_k - a_{k-1}), k = 0..n."""
    pad = [0, 0] * (a.dim() - (dim % a.dim()) - 1) + [1, 1]
    ap = F.pad(a, pad)
    n = ap.shape[dim]
    return ap.narrow(dim, 1, n - 1) - ap.narrow(dim, 0, n - 1)


def curl_H(Hx, Hy, Hz):
    """CH = CE^T: face field -> edge field (backward differences with zero H outside the box)."""
    Cx = _dpad(Hz, -2) - _dpad(Hy, -1)
    Cy = _dpad(Hx, -1) - _dpad(Hz, -3)
    Cz = _dpad(Hy, -3) - _dpad(Hx, -2)
    return Cx, Cy, Cz


def edge_sigma(sig_cell):
    """Edge conductivity = arithmetic mean of the 4 cells sharing the edge (cells outside the box count as 0).
    Arithmetic averaging is the exact effective conductivity for current flowing along the edge (parallel
    sub-faces of its dual face), the standard finite-integration-technique choice."""
    s = sig_cell
    sx = F.pad(s, (1, 1, 1, 1))                      # pad y, z
    Sx = 0.25 * (sx[:, :-1, :-1] + sx[:, 1:, :-1] + sx[:, :-1, 1:] + sx[:, 1:, 1:])
    sy = F.pad(s.unsqueeze(0), (1, 1, 0, 0, 1, 1)).squeeze(0)   # pad x, z
    Sy = 0.25 * (sy[:-1, :, :-1] + sy[1:, :, :-1] + sy[:-1, :, 1:] + sy[1:, :, 1:])
    sz = F.pad(s.unsqueeze(0), (0, 0, 1, 1, 1, 1)).squeeze(0)   # pad x, y
    Sz = 0.25 * (sz[:-1, :-1, :] + sz[1:, :-1, :] + sz[:-1, 1:, :] + sz[1:, 1:, :])
    return Sx, Sy, Sz


def pec_masks(g: Grid, device):
    """1 on interior edges, 0 on edges lying in the PEC walls (tangential E = 0)."""
    sh = g.shapes()
    mx = torch.ones(sh["Ex"], dtype=DT, device=device)
    mx[:, 0, :] = mx[:, -1, :] = 0
    mx[:, :, 0] = mx[:, :, -1] = 0
    my = torch.ones(sh["Ey"], dtype=DT, device=device)
    my[0, :, :] = my[-1, :, :] = 0
    my[:, :, 0] = my[:, :, -1] = 0
    mz = torch.ones(sh["Ez"], dtype=DT, device=device)
    mz[0, :, :] = mz[-1, :, :] = 0
    mz[:, 0, :] = mz[:, -1, :] = 0
    return mx, my, mz


def update_coeffs(sig, dt, mask, eps=None):
    """Crank-Nicolson lossy update coefficients; zero on PEC edges. With a relative permittivity eps per edge
    (eps (E' - E)/dt = CH H - sig (E' + E)/2): Ca = (eps - b)/(eps + b), Cb = dt/(eps + b); eps = None is
    vacuum (eps = 1, the original operation order)."""
    b = sig * (0.5 * dt)
    if eps is None:
        den = 1.0 + b
        return mask * ((1.0 - b) / den), mask * (dt / den)
    den = eps + b
    return mask * ((eps - b) / den), mask * (dt / den)


def sigma_edges(g: Grid, sig_cell):
    """Edge conductivities incl. the port resistors (normalised: sp = eta0 / R). Non-cubic cells: the cell
    conductivity is scaled by the FIT factor A/L; a lumped resistor is an edge conductance and is not."""
    Sx, Sy, Sz = edge_sigma(sig_cell)
    if not g.cubic:
        f = fit_factors(g.spacing)
        Sx, Sy, Sz = Sx * f[0], Sy * f[1], Sz * f[2]
    if g.ports:
        Sz = Sz.clone()
        for p in g.ports:
            Sz[p.i, p.j, p.k] = Sz[p.i, p.j, p.k] + ETA0 / p.R
    return Sx, Sy, Sz


# ------------------------------------------------------------------------------------------------ sources
def gauss_deriv(n_half, dt, tau, t0):
    """Excitation Vs at times t_{n+1/2}: derivative of a Gaussian (zero DC content), unit peak-ish."""
    t = (torch.arange(n_half, dtype=DT) + 0.5) * dt
    u = (t - t0) / tau
    return -2.0 * u * torch.exp(-u * u) / math.sqrt(2.0 / math.e)


@dataclass
class RunSpec:
    nsteps: int
    omega: float                 # normalised angular frequency (omega * h / c)
    tau: float                   # normalised pulse width
    t0: float


def default_runspec(g: Grid, f0: float, nsteps: int, tau_si=15e-12, t0_factor=4.0) -> RunSpec:
    tau = tau_si * C0 / g.h
    return RunSpec(nsteps=nsteps, omega=2 * math.pi * f0 * g.h / C0, tau=tau, t0=t0_factor * tau)


# ----------------------------------------------------------------------------------------------- stepping
def step(E, H, Ca, Cb, dt, port_src):
    """One Yee step. E, H: tuples of 3 tensors (batch leading). port_src: list of (i,j,k, Js[batch]) for this
    half step. Returns new (E, H)."""
    Ex, Ey, Ez = E
    Hx, Hy, Hz = H
    cx, cy, cz = curl_E(Ex, Ey, Ez)
    Hx = Hx - dt * cx
    Hy = Hy - dt * cy
    Hz = Hz - dt * cz
    gx, gy, gz = curl_H(Hx, Hy, Hz)
    if port_src is not None:
        gz = gz - port_src
    Ex = Ca[0] * Ex + Cb[0] * gx
    Ey = Ca[1] * Ey + Cb[1] * gy
    Ez = Ca[2] * Ez + Cb[2] * gz
    return (Ex, Ey, Ez), (Hx, Hy, Hz)


# --------------------------------------------------------------------------------------- CPML (open boundaries)
def cpml_b(s, a, dt):
    """CPML recursion coefficient b = exp(-(sigma + alpha) dt) (kappa = 1; normalised, eps0 = 1)."""
    return torch.exp(-(s + a) * dt)


def cpml_c(s, a, b):
    """CPML coefficient c = sigma / (sigma + alpha) (b - 1); needs sigma + alpha > 0."""
    return s / (s + a) * (b - 1.0)


def pml_profile(smax, amax, m, d):
    """Graded profile at relative depth d in (0, 1]: sigma = smax d^m, alpha = amax (1 - d) (CFS-PML)."""
    return smax * d ** m, amax * (1.0 - d)


@dataclass
class CPML:
    """Convolutional PML (Roden & Gedney 2000; kappa = 1, complex-frequency-shifted alpha) of `layers` cells on
    each face: {axis: (low, high)}, axis in 'xyz'. The PEC box wall stays behind it (a face with 0 layers is a
    plain PEC wall, e.g. the ground plane of a microstrip circuit)."""
    layers: dict
    m: int = 3
    sigma_factor: float = 0.8       # sigma_max = sigma_factor (m + 1) / dx  (the usual polynomial-grading choice)
    alpha_max: float = 0.05         # normalised CFS alpha at the PML interface


def cpml_coeffs(g: Grid, pml: CPML, device):
    """1-D coefficient profiles per axis: ('h', axis) at cell centres (derivatives of E, used by H) and
    ('e', axis) at nodes (derivatives of H, used by E). b = c = 0 outside the PML (psi stays 0 there)."""
    out = {}
    n = (g.nx, g.ny, g.nz)
    for ax, name in enumerate("xyz"):
        lo, hi = pml.layers.get(name, (0, 0))
        smax = pml.sigma_factor * (pml.m + 1) / g.spacing[ax]
        for kind, pos in (("h", torch.arange(n[ax], dtype=DT) + 0.5), ("e", torch.arange(n[ax] + 1, dtype=DT))):
            d = torch.zeros_like(pos)
            if lo > 0:
                d = torch.maximum(d, (lo - pos) / lo)
            if hi > 0:
                d = torch.maximum(d, (pos - (n[ax] - hi)) / hi)
            inside = d > 0
            s, a = pml_profile(smax, pml.alpha_max, pml.m, d.clamp(max=1.0))
            b = torch.where(inside, cpml_b(s, a, g.dt), torch.zeros_like(d))
            c = torch.where(inside, cpml_c(s, a, b), torch.zeros_like(d))
            shp = [1, 1, 1]
            shp[ax] = -1
            out[(kind, name)] = (b.view(shp).to(device), c.view(shp).to(device))
    return out


def _dfwd(a, dim):
    """Forward difference a[k+1] - a[k] along `dim` (the differences inside curl_E)."""
    n = a.shape[dim]
    return a.narrow(dim, 1, n - 1) - a.narrow(dim, 0, n - 1)


def step_cpml(E, H, Ca, Cb, Db, J, psi, pc):
    """One Yee step with per-component H coefficients Db (= dt/mu~) and CPML memory variables.
    Each spatial difference D in the curls becomes D + psi, psi' = b psi + c D (b, c from `cpml_coeffs`,
    zero outside the PML). psi: dict of 12 arrays, updated in place of a new dict. J: source on Ez (or None).
    Same operation order as `step` with psi added to each difference."""
    Ex, Ey, Ez = E
    Hx, Hy, Hz = H
    P = {}

    def mem(key, D, kind, axis):
        b, c = pc[(kind, axis)]
        P[key] = b * psi[key] + c * D
        return D + P[key]

    Hx = Hx - Db[0] * (mem("hxy", _dfwd(Ez, -2), "h", "y") - mem("hxz", _dfwd(Ey, -1), "h", "z"))
    Hy = Hy - Db[1] * (mem("hyz", _dfwd(Ex, -1), "h", "z") - mem("hyx", _dfwd(Ez, -3), "h", "x"))
    Hz = Hz - Db[2] * (mem("hzx", _dfwd(Ey, -3), "h", "x") - mem("hzy", _dfwd(Ex, -2), "h", "y"))
    gx = mem("exy", _dpad(Hz, -2), "e", "y") - mem("exz", _dpad(Hy, -1), "e", "z")
    gy = mem("eyz", _dpad(Hx, -1), "e", "z") - mem("eyx", _dpad(Hz, -3), "e", "x")
    gz = mem("ezx", _dpad(Hy, -3), "e", "x") - mem("ezy", _dpad(Hx, -2), "e", "y")
    if J is not None:
        gz = gz - J
    Ex = Ca[0] * Ex + Cb[0] * gx
    Ey = Ca[1] * Ey + Cb[1] * gy
    Ez = Ca[2] * Ez + Cb[2] * gz
    return (Ex, Ey, Ez), (Hx, Hy, Hz), P


PSI_KEYS = {"hxy": "Hx", "hxz": "Hx", "hyz": "Hy", "hyx": "Hy", "hzx": "Hz", "hzy": "Hz",
            "exy": "Ex", "exz": "Ex", "eyz": "Ey", "eyx": "Ey", "ezx": "Ez", "ezy": "Ez"}


def psi_zeros(g: Grid, device, batch=()):
    sh = g.shapes()
    return {k: torch.zeros(tuple(batch) + sh[v], dtype=DT, device=device) for k, v in PSI_KEYS.items()}


class FDTD:
    """Batched FDTD: batch b excites port b (all other ports passive resistors)."""

    def __init__(self, g: Grid, device=None):
        self.g = g
        self.device = device or default_device()
        self.masks = pec_masks(g, self.device)
        sh = g.shapes()
        P = len(g.ports)
        # source pattern: (P_batch, Ez shape) with sp at the excited port edge
        src = torch.zeros((P,) + sh["Ez"], dtype=DT, device=self.device)
        for b, p in enumerate(g.ports):
            src[b, p.i, p.j, p.k] = ETA0 / p.R
        self.src = src
        self.pi = torch.tensor([p.i for p in g.ports], device=self.device)
        self.pj = torch.tensor([p.j for p in g.ports], device=self.device)
        self.pk = torch.tensor([p.k for p in g.ports], device=self.device)

    def coeffs(self, sig_cell, eps_cell=None):
        S = sigma_edges(self.g, sig_cell)
        Ep = edge_sigma(eps_cell) if eps_cell is not None else (None, None, None)   # 4-cell mean, as for sigma
        if not self.g.cubic:                     # FIT: eps~ = eps A/L (vacuum: eps = 1)
            f = fit_factors(self.g.spacing)
            Ep = tuple(f[c] if Ep[c] is None else Ep[c] * f[c] for c in range(3))
        out = [update_coeffs(S[c], self.g.dt, self.masks[c], Ep[c]) for c in range(3)]
        return tuple(o[0] for o in out), tuple(o[1] for o in out)

    def h_coeffs(self):
        """H update coefficients dt/mu~ per component (cubic cells: dt)."""
        if self.g.cubic:
            return (self.g.dt,) * 3
        f = fit_factors(self.g.spacing)
        return tuple(self.g.dt / fc for fc in f)

    def pec_sheet(self, axis: str, k: int, i0: int, i1: int, j0: int, j1: int):
        """Zero-thickness PEC rectangle in the plane z = k (axis 'z'; nodes), covering cells [i0, i1) x [j0, j1):
        tangential E = 0 on its Ex and Ey edges (all edges on and inside the rectangle boundary)."""
        assert axis == "z", "PEC sheets are implemented in z-planes (planar circuits)"
        mx, my, mz = self.masks
        mx[i0:i1, j0:j1 + 1, k] = 0
        my[i0:i1 + 1, j0:j1, k] = 0

    def zeros(self, B):
        sh = self.g.shapes()
        E = tuple(torch.zeros((B,) + sh[k], dtype=DT, device=self.device) for k in ("Ex", "Ey", "Ez"))
        H = tuple(torch.zeros((B,) + sh[k], dtype=DT, device=self.device) for k in ("Hx", "Hy", "Hz"))
        return E, H

    def run(self, sig_cell, rs: RunSpec, field_dft=False, checkpoint_every: int | None = None,
            record=None, eps_cell=None):
        """Run all port excitations at once. Returns dict with
        V [P_meas, P_exc, n+1] port voltage history (n = 0..nsteps), Vs [nsteps] source waveform,
        Vhat [P_meas, P_exc] complex DFT at rs.omega, Ihat [P_exc] Norton-current DFT,
        Ehat (optional) complex DFT of E at every edge, per excitation."""
        g, dt = self.g, self.g.dt
        Ca, Cb = self.coeffs(sig_cell, eps_cell)
        P = len(g.ports)
        E, H = self.zeros(P)
        Vs = gauss_deriv(rs.nsteps, dt, rs.tau, rs.t0).to(self.device)
        volts = [torch.zeros((P, P), dtype=DT, device=self.device)]
        Ehat = None
        if field_dft:
            Ehat = [torch.zeros_like(e, dtype=CDT) for e in E]
        w = rs.omega

        def seg(n0, n1, E, H):
            vs_ = []
            for n in range(n0, n1):
                Js = self.src * Vs[n].view(1, 1, 1, 1)
                E, H = step(E, H, Ca, Cb, dt, Js)
                vs_.append(-E[2][:, self.pi, self.pj, self.pk].T)   # [meas, exc]
            return E, H, torch.stack(vs_, 0)

        n = 0
        chunks = []
        seglen = checkpoint_every or rs.nsteps
        while n < rs.nsteps:
            n1 = min(rs.nsteps, n + seglen)
            if checkpoint_every and torch.is_grad_enabled():
                def f(*state, n0=n, n1=n1):
                    E_, H_, v_ = seg(n0, n1, state[:3], state[3:])
                    return (*E_, *H_, v_)
                out = torch.utils.checkpoint.checkpoint(f, *E, *H, use_reentrant=False)
                E, H, v = out[:3], out[3:6], out[6]
            elif field_dft:
                vs_ = []
                for m in range(n, n1):
                    Js = self.src * Vs[m].view(1, 1, 1, 1)
                    E, H = step(E, H, Ca, Cb, dt, Js)
                    zf = complex(math.cos(w * (m + 1) * dt), -math.sin(w * (m + 1) * dt))
                    for c in range(3):
                        Ehat[c].add_(E[c] * zf)
                    vs_.append(-E[2][:, self.pi, self.pj, self.pk].T)
                v = torch.stack(vs_, 0)
            else:
                E, H, v = seg(n, n1, E, H)
            chunks.append(v)
            if record is not None:
                record(n1, E, H)
            n = n1
        V = torch.cat([volts[0].unsqueeze(0)] + chunks, 0).permute(1, 2, 0)   # [meas, exc, nsteps+1]
        out = dict(V=V, Vs=Vs, E=E, H=H)
        out.update(dft(V, Vs, w, dt, [ETA0 / p.R for p in g.ports], self.device))
        if field_dft:
            out["Ehat"] = Ehat
        return out


def dft(V, Vs, w, dt, sp, device):
    """Vhat_i,b = sum_n V_i,b^n z^{-n};  Ihat_b = sum_n sp_b Vs^{n+1/2} z^{-(n+1/2)},  z = exp(j w dt)."""
    N1 = V.shape[-1]
    n = torch.arange(N1, dtype=DT, device=device)
    zr, zi = torch.cos(w * n * dt), -torch.sin(w * n * dt)
    Vr = (V * zr).sum(-1)
    Vi = (V * zi).sum(-1)
    m = torch.arange(Vs.shape[0], dtype=DT, device=device) + 0.5
    ir, ii = torch.cos(w * m * dt), -torch.sin(w * m * dt)
    sr = (Vs * ir).sum()
    si = (Vs * ii).sum()
    spt = torch.tensor(sp, dtype=DT, device=device)
    return dict(Vhat=torch.complex(Vr, Vi), Ihat=torch.complex(sr * spt, si * spt))


def network(Vhat, Ihat, w, dt, sp):
    """Device admittance matrix (normalised) from the loaded transfer impedances.
    Z_L[i,b] = Vhat[i,b] / Ihat[b]  (= (M^-1)_{p_i p_b}, M the z-domain FDFD operator incl. port resistors);
    Y_dev = Z_L^{-1} - cos(w dt/2) diag(sp)   (Woodbury: removes the port resistors exactly in the z-domain).
    Also returns the consistent discrete angular frequency w~ = 2 sin(w dt/2)/dt."""
    ZL = Vhat / Ihat.unsqueeze(0)
    c = math.cos(0.5 * w * dt)
    Y = torch.linalg.inv(ZL) - c * torch.diag(torch.tensor(sp, dtype=CDT, device=Vhat.device))
    wt = 2.0 * math.sin(0.5 * w * dt) / dt
    return ZL, Y, wt
