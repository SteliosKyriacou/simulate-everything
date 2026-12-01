"""Time loops: NVE / Langevin runs with observables, and the exact discrete adjoint of a velocity-Verlet
trajectory (reverse sweep with checkpointing; Lean: `MD.verlet_adjoint` via `Simulate.unsteady_adjoint`)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from md import (ACC, DT, KB, NeighbourList, System, baoab_step, fcc_lattice, kinetic2, lj_forces,
                maxwell_velocities, verlet_step)


@dataclass
class Trace:
    """Per-step series (index k = state after step k; entry 0 = initial state) and sampled frames."""
    U: list = field(default_factory=list)      # shifted potential energy, kJ/mol (total)
    W: list = field(default_factory=list)      # virial Σ r·F, kJ/mol
    K2: list = field(default_factory=list)     # 2K = Σ m v², kJ/mol
    n_in: list = field(default_factory=list)   # number of pairs inside r_c
    frames: list = field(default_factory=list)  # (step, x) samples
    builds: int = 0


def make_force_fn(sysm: System, eps, sig, rc, nl: NeighbourList, rs=None):
    def force_fn(x):
        nl.update(x)
        return lj_forces(x, sysm.box, eps, sig, rc, nl.pairs, rs)
    return force_fn


def initial_state(sysm: System, ncell: int, T: float, seed: int):
    gen = torch.Generator().manual_seed(seed)
    x = fcc_lattice(ncell, sysm.box)
    v = maxwell_velocities(sysm.n, sysm.mass, T, gen)
    return x, v, gen


def run(sysm: System, x, v, eps, sig, rc, steps, dt, mode="nve", T=None, gamma=1.0, gen=None,
        rescale_every=0, sample_every=0, skin=1.0, trace: Trace | None = None, rs=None):
    """Integrate `steps` steps. mode: 'nve' (velocity Verlet) or 'langevin' (BAOAB, friction gamma 1/ps).
    rescale_every > 0 additionally rescales velocities to T (equilibration only). Returns x, v, F, trace."""
    cm = ACC / sysm.mass
    nl = NeighbourList(sysm.box, rc, skin)
    ff = make_force_fn(sysm, eps, sig, rc, nl, rs)
    F, U, W, n_in = ff(x)
    tr = trace if trace is not None else Trace()
    if not tr.U:
        tr.U.append(float(U)); tr.W.append(float(W)); tr.K2.append(float(kinetic2(v, sysm.mass))); tr.n_in.append(int(n_in))
    if mode == "langevin":
        c1 = math.exp(-gamma * dt)
        c2 = math.sqrt((1 - c1 * c1) * KB * T * ACC / sysm.mass)
    for k in range(steps):
        if mode == "nve":
            x, v, F, U, W, n_in = verlet_step(x, v, F, dt, cm, ff)
        else:
            noise = torch.randn(x.shape, dtype=DT, generator=gen)
            x, v, F, U, W, n_in = baoab_step(x, v, F, dt, cm, ff, c1, c2, noise)
        if rescale_every and (k + 1) % rescale_every == 0:
            v = v - v.mean(0)
            t = float(kinetic2(v, sysm.mass)) / ((3 * sysm.n - 3) * KB)
            v = v * math.sqrt(T / t)
        tr.U.append(float(U)); tr.W.append(float(W)); tr.K2.append(float(kinetic2(v, sysm.mass))); tr.n_in.append(int(n_in))
        if sample_every and (k + 1) % sample_every == 0:
            tr.frames.append((k + 1, x.detach().clone()))
    tr.builds += nl.builds
    return x, v, F, tr


# ----------------------------------------------------------------------------------------------------------
# Exact discrete adjoint of an NVE (velocity-Verlet) trajectory
# ----------------------------------------------------------------------------------------------------------

@dataclass
class Objective:
    """J = Σ_{k=1..n} (aU U_k + aW W_k + aK K2_k) + aM · Σ_i |x_i,n − x_i,0|²   (time sums + final MSD)."""
    aU: float = 0.0
    aW: float = 0.0
    aK: float = 0.0
    aM: float = 0.0


def _seg_forward(sysm, x, v, F, eps, sig, rc, dt, k0, k1, ckpt, nl, keep_states, rs=None):
    """Steps k0..k1-1 without gradients. Neighbour list rebuilt (forced) at every checkpoint, so a
    recomputation from a checkpoint reproduces the forward run bit for bit."""
    cm = ACC / sysm.mass
    states, pairs, obs = [], [], []
    for k in range(k0, k1):
        if keep_states:
            states.append((x, v, F))

        def ff(y, k=k):
            nl.update(y, force=((k + 1) % ckpt == 0))
            return lj_forces(y, sysm.box, eps, sig, rc, nl.pairs, rs)
        x, v, F, U, W, _ = verlet_step(x, v, F, dt, cm, ff)
        pairs.append(nl.pairs)
        obs.append((float(U), float(W), float(kinetic2(v, sysm.mass))))
    return x, v, F, states, pairs, obs


def nve_adjoint(sysm: System, x0, v0, eps, sig, rc, dt, nsteps, objectives: dict[str, Objective],
                skin=1.0, ckpt=200, rs=None):
    """Values and exact gradients d J / d(eps, sig) of NVE-trajectory objectives.

    Forward: velocity Verlet with checkpoints every `ckpt` steps. Reverse: for each segment (last first)
    recompute the states, then pull the adjoint (λx, λv, λF) back through every step with one VJP of the
    step map (x, v, F, θ) -> (x', v', F' = F(x', θ)); θ = (eps, sig) is part of the augmented state, so its
    adjoint accumulates the gradient (this is `reverseSweep` of Simulate.unsteady_adjoint).
    eps, sig: 0-d tensors (the gradient is w.r.t. them; chain rule to user parameters is the caller's)."""
    cm = ACC / sysm.mass
    e0, s0 = eps.detach(), sig.detach()
    nl = NeighbourList(sysm.box, rc, skin)
    with torch.no_grad():
        nl.update(x0, force=True)
        F0 = lj_forces(x0, sysm.box, e0, s0, rc, nl.pairs, rs)[0]
        ckpts = {}
        x, v, F = x0, v0, F0
        obs_all = []
        for k0 in range(0, nsteps, ckpt):
            ckpts[k0] = (x, v, F)
            x, v, F, _, _, obs = _seg_forward(sysm, x, v, F, e0, s0, rc, dt, k0, min(k0 + ckpt, nsteps), ckpt, nl, False, rs)
            obs_all += obs
        xn = x
    vals = {}
    for name, ob in objectives.items():
        vals[name] = sum(ob.aU * o[0] + ob.aW * o[1] + ob.aK * o[2] for o in obs_all) \
            + ob.aM * float(((xn - x0) ** 2).sum())
    grads = {name: torch.zeros(2, dtype=DT) for name in objectives}
    lam = {name: (2 * ob.aM * (xn - x0), torch.zeros_like(x0), torch.zeros_like(x0)) for name, ob in objectives.items()}
    for k0 in sorted(ckpts, reverse=True):
        k1 = min(k0 + ckpt, nsteps)
        xs, vs, Fs = ckpts[k0]
        with torch.no_grad():
            nl.update(xs, force=True)
            _, _, _, states, pairs, _ = _seg_forward(sysm, xs, vs, Fs, e0, s0, rc, dt, k0, k1, ckpt, nl, True, rs)
        for k in range(k1 - 1, k0 - 1, -1):
            xk, vk, Fk = (t.detach().requires_grad_(True) for t in states[k - k0])
            th = [e0.clone().requires_grad_(True), s0.clone().requires_grad_(True)]
            h = 0.5 * dt
            vh = vk + h * (cm * Fk)
            x1 = xk + dt * vh
            F1, U1, W1, _ = lj_forces(x1, sysm.box, th[0], th[1], rc, pairs[k - k0], rs)
            v1 = vh + h * (cm * F1)
            K21 = kinetic2(v1, sysm.mass)
            for name, ob in objectives.items():
                lx, lv, lF = lam[name]
                L = (lx * x1).sum() + (lv * v1).sum() + (lF * F1).sum() + ob.aU * U1 + ob.aW * W1 + ob.aK * K21
                gx, gv, gF, ge, gs = torch.autograd.grad(L, [xk, vk, Fk] + th, retain_graph=True, allow_unused=True)
                z = torch.zeros((), dtype=DT)
                lam[name] = (gx, gv, gF)
                grads[name] += torch.stack([ge if ge is not None else z, gs if gs is not None else z])
    # initial forces depend on θ: F0 = F(x0, θ)
    th = [e0.clone().requires_grad_(True), s0.clone().requires_grad_(True)]
    nl.update(x0, force=True)
    F0g = lj_forces(x0, sysm.box, th[0], th[1], rc, nl.pairs, rs)[0]
    for name in objectives:
        g = torch.autograd.grad((lam[name][2] * F0g).sum(), th, retain_graph=True)
        grads[name] += torch.stack(list(g))
    return vals, grads


def nve_autograd(sysm: System, x0, v0, eps, sig, rc, dt, nsteps, ob: Objective, skin=1.0, rs=None):
    """Reference: plain reverse-mode AD through the whole loop (small runs only; used in tests)."""
    cm = ACC / sysm.mass
    nl = NeighbourList(sysm.box, rc, skin)
    ff = make_force_fn(sysm, eps, sig, rc, nl, rs)
    F = ff(x0)[0]
    x, v = x0, v0
    J = 0.0
    for _ in range(nsteps):
        x, v, F, U, W, _ = verlet_step(x, v, F, dt, cm, ff)
        J = J + ob.aU * U + ob.aW * W + ob.aK * kinetic2(v, sysm.mass)
    J = J + ob.aM * ((x - x0) ** 2).sum()
    return J


def build_system(n_cell: int, rho: float, mass: float) -> System:
    n = 4 * n_cell ** 3
    return System(n=n, box=(n / rho) ** (1 / 3), mass=mass)
