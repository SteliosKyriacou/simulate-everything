"""Differentiable classical molecular dynamics of a Lennard-Jones fluid (PyTorch float64).

Units: length Å, time ps, mass g/mol (amu), energy kJ/mol, temperature K.
A force in kJ/mol/Å divided by a mass in amu is an acceleration of ACC = 100 Å/ps².

Model (mirrored in proofs/MD.lean, definitions generic over the scalar type, see difftest.py):
  pair potential  u(r) = 4ε[(σ/r)¹² − (σ/r)⁶] − u_c   for r < r_c, 0 otherwise   (truncated and shifted;
                  u_c = 4ε[(σ/r_c)¹² − (σ/r_c)⁶]; the forces are the truncated LJ forces)
  minimum image   d = (x_i − x_j) − L ⌊(x_i − x_j)/L + 1/2⌋   (positions are kept unwrapped)
  forces          F_i += f_ij, F_j −= f_ij with f_ij = 24ε(2(σ/r)¹² − (σ/r)⁶)/r² · d   (each pair once)
  integrator      velocity Verlet (NVE); BAOAB Langevin (NVT) for equilibration / canonical sampling
  observables     potential energy, kinetic temperature, virial pressure (+ standard tail corrections),
                  g(r) histogram, S(k) = |Σ exp(ik·x)|²/N, mean-square displacement.

Each formula that Lean mirrors is written as a sequence of scalar operations in the order Lean uses, so the
differential test can compare bit patterns.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

DT = torch.float64
KB = 8.31446261815324e-3          # Boltzmann (molar gas) constant, kJ/mol/K (exact SI)
NA = 6.02214076e23                # 1/mol (exact SI)
ACC = 100.0                       # (kJ/mol/Å)/amu -> Å/ps²
MPA = 1e3 / NA / 1e-30 / 1e6      # kJ/mol/Å³ -> MPa (= 1660.54)
M_AR = 39.948                     # g/mol, argon (IUPAC conventional value)


# ----------------------------------------------------------------------------------------------------------
# Pair terms (Lean: `minImg`, `pairLJ`)
# ----------------------------------------------------------------------------------------------------------

def _rdiv(a, b):
    """a / b for a Python or 0-d numerator and a tensor b, as a true IEEE division. (torch evaluates
    `float / tensor` as `reciprocal(tensor) * float`, which differs in the last bit.)"""
    return torch.as_tensor(a, dtype=b.dtype, device=b.device) / b


def min_image(d, box):
    """Nearest periodic image of a separation component: d − L⌊d/L + 1/2⌋  (Lean `minImg`)."""
    return d - box * torch.floor(d / box + 0.5)


def pair_lj(r2, eps, sig, rc):
    """Truncated-and-shifted LJ in terms of r² (Lean `pairLJ`).

    Returns (u, fr, w, inside): pair energy, force factor fr (force on i = fr·d, d = x_i − x_j),
    pair virial w = fr·r² = −r u'(r), and the mask r < r_c."""
    sig2 = sig * sig
    rc2 = rc * rc
    s2 = _rdiv(sig2, r2)
    s6 = s2 * s2 * s2
    s12 = s6 * s6
    c2 = sig2 / rc2
    c6 = c2 * c2 * c2
    c12 = c6 * c6
    u = 4 * eps * (s12 - s6) - 4 * eps * (c12 - c6)
    fr = 24 * eps * (2 * s12 - s6) / r2
    w = fr * r2
    inside = r2 < rc2
    zero = torch.zeros_like(r2)
    return torch.where(inside, u, zero), torch.where(inside, fr, zero), torch.where(inside, w, zero), inside


def pair_lj_switched(r2, eps, sig, rc, rs):
    """LJ times a C² quintic switch in r² between r_s and r_c (Lean `pairSw`): u = u_LJ·S(t),
    t = (r² − r_s²)/(r_c² − r_s²), S = 1 − t³(10 − 15t + 6t²). Energy, force and force derivative are
    continuous everywhere, so trajectories are C² in the parameters (finite differences converge).
    Returns (u, fr, w, inside) like `pair_lj`."""
    sig2 = sig * sig
    rc2 = rc * rc
    rs2 = rs * rs
    s2 = _rdiv(sig2, r2)
    s6 = s2 * s2 * s2
    s12 = s6 * s6
    ulj = 4 * eps * (s12 - s6)
    flj = 24 * eps * (2 * s12 - s6) / r2
    dd = rc2 - rs2
    t = (r2 - rs2) / dd
    sw = 1 - t * t * t * (10 - 15 * t + 6 * t * t)
    dsw = -30 * t * t * (1 - t) * (1 - t) / dd
    mid = r2 > rs2
    one, zero = torch.ones_like(r2), torch.zeros_like(r2)
    S = torch.where(mid, sw, one)
    dS = torch.where(mid, dsw, zero)
    u = ulj * S
    fr = flj * S - 2 * ulj * dS
    w = fr * r2
    inside = r2 < rc2
    return torch.where(inside, u, zero), torch.where(inside, fr, zero), torch.where(inside, w, zero), inside


def pair_vectors(x, box, i, j):
    """Minimum-image separations d = x_i − x_j and r² = dx² + dy² + dz² (fixed summation order)."""
    d = min_image(x[i] - x[j], box)
    r2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]
    return d, r2


# ----------------------------------------------------------------------------------------------------------
# Neighbour list (cell list build, Verlet skin)
# ----------------------------------------------------------------------------------------------------------

_OFFSETS = torch.tensor([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])


def build_pairs(x: torch.Tensor, box: float, rlist: float) -> tuple[torch.Tensor, torch.Tensor]:
    """All pairs i < j with minimum-image distance < rlist, sorted by (i, j) (deterministic).

    Cell list when the box holds >= 3 cells of side >= rlist per direction, brute force otherwise."""
    with torch.no_grad():
        x = x.detach()
        n = x.shape[0]
        nc = int(box // rlist)
        if nc < 3:
            i, j = torch.triu_indices(n, n, 1, device=x.device)
        else:
            xw = x - box * torch.floor(x / box)
            c = torch.clamp(torch.floor(xw / (box / nc)).long(), 0, nc - 1)
            cid = (c[:, 0] * nc + c[:, 1]) * nc + c[:, 2]
            order = torch.argsort(cid, stable=True)
            counts = torch.bincount(cid, minlength=nc ** 3)
            start = torch.cumsum(counts, 0) - counts
            m = int(counts.max())
            slot = torch.arange(n, device=x.device) - start[cid[order]]
            table = torch.full((nc ** 3, m), -1, dtype=torch.long, device=x.device)
            table[cid[order], slot] = order
            cc = torch.stack(torch.meshgrid(*(torch.arange(nc),) * 3, indexing="ij"), -1).reshape(-1, 3).to(x.device)
            I, J = [], []
            for off in _OFFSETS.to(x.device):
                nb = (cc + off) % nc
                nid = (nb[:, 0] * nc + nb[:, 1]) * nc + nb[:, 2]
                a = table[:, :, None].expand(-1, m, m)
                b = table[nid][:, None, :].expand(-1, m, m)
                ok = (a >= 0) & (b >= 0) & (a < b)
                I.append(a[ok])
                J.append(b[ok])
            i, j = torch.cat(I), torch.cat(J)
        _, r2 = pair_vectors(x, box, i, j)
        keep = r2 < rlist * rlist
        i, j = i[keep], j[keep]
        key = i * n + j
        key = torch.unique(key)          # sorted, and removes duplicates when nc == 3 wraps
        return key // n, key % n


class NeighbourList:
    """Verlet list with skin: rebuilt when an atom moved more than skin/2 since the last build."""

    def __init__(self, box: float, rc: float, skin: float = 1.0):
        self.box, self.rc, self.skin = box, rc, skin
        self.x_ref = None
        self.pairs = None
        self.builds = 0

    def build(self, x):
        self.pairs = build_pairs(x, self.box, self.rc + self.skin)
        self.x_ref = x.detach().clone()
        self.builds += 1

    def update(self, x, force: bool = False):
        if force or self.x_ref is None:
            self.build(x)
            return
        dx = (x.detach() - self.x_ref)
        if float((dx * dx).sum(1).max()) > (0.5 * self.skin) ** 2:
            self.build(x)


# ----------------------------------------------------------------------------------------------------------
# Forces, energy, virial (Lean: `totalForce`, `potEnergy`, `virial`)
# ----------------------------------------------------------------------------------------------------------

def lj_forces(x, box, eps, sig, rc, pairs, rs=None):
    """Forces (N,3), potential energy U, virial W = Σ r·F, number of pairs inside r_c.
    rs = None: truncated-and-shifted LJ; rs < rc: C² switched LJ (switch on between rs and rc)."""
    i, j = pairs
    d, r2 = pair_vectors(x, box, i, j)
    u, fr, w, inside = pair_lj(r2, eps, sig, rc) if rs is None else pair_lj_switched(r2, eps, sig, rc, rs)
    f = fr[:, None] * d
    F = torch.zeros_like(x).index_add(0, i, f).index_add(0, j, -f)
    return F, u.sum(), w.sum(), inside.sum()


def tail_corrections(eps, sig, rc, rho):
    """Standard long-range corrections for the LJ potential beyond r_c (g = 1 there), per atom and pressure.

    u_tail = (ρ/2)∫_rc^∞ 4πr² u(r) dr,  p_tail = −(2π/3)ρ²∫_rc^∞ r³ u'(r) dr   (Lean `tailU`, `tailP`)."""
    s = sig / rc
    s3 = s * s * s
    s9 = s3 * s3 * s3
    sig3 = sig * sig * sig
    u_tail = 8 / 3 * math.pi * rho * eps * sig3 * (1 / 3 * s9 - s3)
    p_tail = 16 / 3 * math.pi * rho * rho * eps * sig3 * (2 / 3 * s9 - s3)
    return u_tail, p_tail


def pressure(k2, w, vol):
    """Virial pressure (2K + W)/(3V) with 2K = Σ m v² (Lean `pressure`), in kJ/mol/Å³."""
    return (k2 + w) / (3 * vol)


def kinetic2(v, mass):
    """2K = Σ m v² in kJ/mol (m in amu, v in Å/ps)."""
    return mass * (v * v).sum() / ACC


# ----------------------------------------------------------------------------------------------------------
# Integrators (Lean: `verletStep`)
# ----------------------------------------------------------------------------------------------------------

def verlet_step(x, v, F, dt, cm, force_fn):
    """One velocity-Verlet step (Lean `verletStep`). cm = ACC/m converts force to acceleration.
    force_fn(x) -> (F, U, W, n_in)."""
    h = 0.5 * dt
    vh = v + h * (cm * F)
    x1 = x + dt * vh
    F1, U1, W1, n1 = force_fn(x1)
    v1 = vh + h * (cm * F1)
    return x1, v1, F1, U1, W1, n1


def baoab_step(x, v, F, dt, cm, force_fn, c1, c2, noise):
    """One BAOAB Langevin step: B (half kick), A (half drift), O (Ornstein-Uhlenbeck), A, B."""
    h = 0.5 * dt
    vh = v + h * (cm * F)
    xh = x + h * vh
    vo = c1 * vh + c2 * noise
    x1 = xh + h * vo
    F1, U1, W1, n1 = force_fn(x1)
    v1 = vo + h * (cm * F1)
    return x1, v1, F1, U1, W1, n1


# ----------------------------------------------------------------------------------------------------------
# Structure (Lean: `rdfCounts`, `rdfNorm`, `structureFactor`)
# ----------------------------------------------------------------------------------------------------------

def rdf_counts(x, box, nbins, rmax, chunk=4096):
    """Histogram of minimum-image pair distances, bin k = ⌊r/Δ⌋, Δ = r_max/n_bins, over all pairs i < j."""
    n = x.shape[0]
    dr = rmax / nbins
    counts = torch.zeros(nbins, dtype=DT, device=x.device)
    for a in range(0, n, chunk):
        i = torch.arange(a, min(a + chunk, n), device=x.device)
        ii, jj = torch.meshgrid(i, torch.arange(n, device=x.device), indexing="ij")
        keep = ii < jj
        _, r2 = pair_vectors(x, box, ii[keep], jj[keep])
        r = torch.sqrt(r2)
        k = torch.floor(r / dr)
        ok = k < nbins
        counts += torch.bincount(k[ok].long(), minlength=nbins).to(DT)
    return counts


def rdf_normalize(counts, n, vol, nbins, rmax, nframes):
    """g_k = counts_k / (n_frames · N(N−1)/2 · V_shell,k / V),  V_shell,k = 4π/3 (r_{k+1}³ − r_k³)."""
    dr = rmax / nbins
    k = torch.arange(nbins, dtype=DT, device=counts.device)
    lo = k * dr
    hi = (k + 1) * dr
    shell = 4 / 3 * math.pi * (hi * hi * hi - lo * lo * lo)
    ideal = nframes * (n * (n - 1) / 2) * shell / vol
    return counts / ideal


def structure_factor(x, kv):
    """S(k) = (|Σ_j cos k·x_j|² + |Σ_j sin k·x_j|²)/N for each k vector (rows of kv)."""
    ph = x[:, 0:1] * kv[None, :, 0] + x[:, 1:2] * kv[None, :, 1] + x[:, 2:3] * kv[None, :, 2]
    c = torch.cos(ph).sum(0)
    s = torch.sin(ph).sum(0)
    return (c * c + s * s) / x.shape[0]


def k_shells(box, qmin, qmax, dq, per_shell, seed=0):
    """k = 2πn/L vectors grouped in shells of width dq; at most `per_shell` (random, fixed seed) per shell."""
    nmax = int(math.ceil(qmax * box / (2 * math.pi)))
    g = np.arange(-nmax, nmax + 1)
    n = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    q = 2 * math.pi / box * np.sqrt((n * n).sum(1))
    sel = (q >= qmin) & (q < qmax)
    n, q = n[sel], q[sel]
    shell = np.floor((q - qmin) / dq).astype(int)
    rng = np.random.default_rng(seed)
    keep = []
    for s in np.unique(shell):
        idx = np.nonzero(shell == s)[0]
        keep.append(idx if len(idx) <= per_shell else rng.choice(idx, per_shell, replace=False))
    keep = np.concatenate(keep)
    return torch.as_tensor(2 * math.pi / box * n[keep], dtype=DT), shell[keep], qmin + (np.unique(shell) + 0.5) * dq


# ----------------------------------------------------------------------------------------------------------
# Fluctuation formula (Lean: `boltzAvg`, `fluctGrad`)
# ----------------------------------------------------------------------------------------------------------

def boltzmann_average_grad(U, dU, A, dA, beta):
    """Exact canonical average ⟨A⟩ and d⟨A⟩/dθ for a FINITE set of states with energies U_s(θ):
    weights w_s = exp(−β(U_s − U_0)), d⟨A⟩/dθ = −β(⟨A U'⟩ − ⟨A⟩⟨U'⟩) + ⟨A'⟩ (Lean `fluctGrad`).
    Inputs are 1-D tensors over states (U' = dU, A' = dA)."""
    w = torch.exp(-beta * (U - U[0]))
    z = w.sum()
    a = (w * A).sum() / z
    adu = (w * (A * dU)).sum() / z
    du = (w * dU).sum() / z
    da = (w * dA).sum() / z
    return a, -beta * (adu - a * du) + da


def fluctuation_gradient(A, dA, dU, beta):
    """Sample estimator of the same formula from canonical samples (uniform weights):
    d⟨A⟩/dθ ≈ −β(mean(A·U') − mean(A)·mean(U')) + mean(A'). A: (S,), dA, dU: (S, P)."""
    A = A[:, None]
    return -beta * ((A * dU).mean(0) - A.mean(0) * dU.mean(0)) + dA.mean(0)


def block_error(a, nblocks=10):
    """Standard error of the mean of a time series from block averages."""
    a = np.asarray(a, dtype=float)
    m = len(a) // nblocks
    if m == 0:
        return float("nan")
    b = a[: m * nblocks].reshape(nblocks, m).mean(1)
    return float(b.std(ddof=1) / math.sqrt(nblocks))


# ----------------------------------------------------------------------------------------------------------
# System set-up
# ----------------------------------------------------------------------------------------------------------

@dataclass
class System:
    n: int
    box: float
    mass: float = M_AR

    @property
    def vol(self):
        return self.box ** 3

    @property
    def rho(self):
        return self.n / self.vol


def fcc_lattice(ncell: int, box: float) -> torch.Tensor:
    a = box / ncell
    base = torch.tensor([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=DT)
    g = torch.arange(ncell, dtype=DT)
    cells = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return ((cells[:, None, :] + base[None]) * a).reshape(-1, 3) + 0.25 * a


def maxwell_velocities(n, mass, T, gen) -> torch.Tensor:
    v = torch.randn(n, 3, dtype=DT, generator=gen) * math.sqrt(KB * T * ACC / mass)
    v = v - v.mean(0)
    t = float(mass * (v * v).sum() / ACC / ((3 * n - 3) * KB))
    return v * math.sqrt(T / t)


def temperature(k2, n):
    return k2 / ((3 * n - 3) * KB)
