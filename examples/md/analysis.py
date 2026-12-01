"""Post-processing of sampled frames: per-frame observables and their explicit parameter derivatives
(for the fluctuation formula), g(r), S(Q), mean-square displacement and self-diffusion."""
from __future__ import annotations

import math

import numpy as np
import torch

from md import DT, KB, MPA, build_pairs, lj_forces, rdf_counts, rdf_normalize, structure_factor, tail_corrections


def frame_derivatives(frames, sysm, eps_K, sig, rc, T, rs=None, skin=1.0):
    """For each frame: U_dyn (the potential that generates the dynamics) and the observables
    E_conf (kJ/mol per atom, truncated LJ + tail) and P (MPa: ρkT + W/3V + tail), each with its explicit
    derivative w.r.t. θ = (eps_K, sigma_A). Returns dict of numpy arrays (S,) and (S, 2)."""
    out = {k: [] for k in ("U", "dU", "E", "dE", "P", "dP")}
    th = [torch.tensor(float(eps_K), dtype=DT, requires_grad=True), torch.tensor(float(sig), dtype=DT, requires_grad=True)]
    eps = th[0] * KB
    s = th[1]
    u_tail, p_tail = tail_corrections(eps, s, rc, sysm.rho)
    sig2, rc2 = s * s, rc * rc
    c2 = sig2 / rc2
    c6 = c2 * c2 * c2
    uc = 4 * eps * (c6 * c6 - c6)
    for _, x in frames:
        pairs = build_pairs(x, sysm.box, rc + skin)
        _, U, W, n_in = lj_forces(x, sysm.box, eps, s, rc, pairs, rs)
        # E_conf of the full LJ: truncated (unshifted) energy + tail; for the switched model report U as is.
        E = ((U + n_in * uc) / sysm.n if rs is None else U / sysm.n) + u_tail
        P = (sysm.rho * KB * T + W / (3 * sysm.vol) + p_tail) * MPA
        for name, q in (("U", U), ("E", E), ("P", P)):
            g = torch.autograd.grad(q, th, retain_graph=True)
            out[name].append(float(q.detach()))
            out["d" + name].append([float(g[0]), float(g[1])])
    return {k: np.asarray(v) for k, v in out.items()}


def fluct_grad_np(A, dA, dU, beta):
    """d⟨A⟩/dθ = −β(⟨A U'⟩ − ⟨A⟩⟨U'⟩) + ⟨A'⟩ on samples (numpy twin of md.fluctuation_gradient)."""
    A = A[:, None]
    return -beta * ((A * dU).mean(0) - A.mean(0) * dU.mean(0)) + dA.mean(0)


def fluct_grad_err(A, dA, dU, beta, nblocks=10):
    """Block estimate of the statistical error of the fluctuation-formula gradient."""
    m = len(A) // nblocks
    g = [fluct_grad_np(A[b * m:(b + 1) * m], dA[b * m:(b + 1) * m], dU[b * m:(b + 1) * m], beta) for b in range(nblocks)]
    return np.std(g, axis=0, ddof=1) / math.sqrt(nblocks)


def rdf(frames, sysm, nbins=200, rmax=None):
    rmax = rmax or 0.5 * sysm.box
    counts = torch.zeros(nbins, dtype=DT)
    for _, x in frames:
        counts += rdf_counts(x, sysm.box, nbins, rmax)
    g = rdf_normalize(counts, sysm.n, sysm.vol, nbins, rmax, len(frames))
    r = (torch.arange(nbins, dtype=DT) + 0.5) * (rmax / nbins)
    return r.numpy(), g.numpy()


def sq_direct(frames, kv, shell):
    """Shell-averaged S(k) over frames (direct |ρ_k|²/N)."""
    acc = torch.zeros(kv.shape[0], dtype=DT)
    for _, x in frames:
        for a in range(0, kv.shape[0], 4096):
            acc[a:a + 4096] += structure_factor(x, kv[a:a + 4096])
    acc /= len(frames)
    sh = np.unique(shell)
    return np.array([acc.numpy()[shell == s].mean() for s in sh])


def msd_curve(frames, dt_frame, max_lag):
    """MSD(τ) averaged over atoms and time origins (unwrapped positions, centre-of-mass drift removed)."""
    X = torch.stack([x - x.mean(0) for _, x in frames])          # (F, N, 3)
    lags = np.arange(1, max_lag + 1)
    m = np.array([float(((X[l:] - X[:-l]) ** 2).sum(-1).mean()) for l in lags])
    return lags * dt_frame, m


def diffusion(t, msd, t_lo, t_hi):
    """D = slope/6 of a least-squares line through MSD(t) on [t_lo, t_hi], Å²/ps."""
    sel = (t >= t_lo) & (t <= t_hi)
    p = np.polyfit(t[sel], msd[sel], 1)
    return p[0] / 6


def yeh_hummer(T, eta_Pa_s, box_A):
    """Finite-size correction to D for a cubic periodic box (Yeh & Hummer 2004): ξ kT/(6π η L), ξ = 2.837297.
    Returns Å²/ps."""
    kT = 1.380649e-23 * T
    return 2.837297 * kT / (6 * math.pi * eta_Pa_s * box_A * 1e-10) * 1e20 / 1e12
