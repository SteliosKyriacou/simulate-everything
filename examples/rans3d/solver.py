"""GPU Newton-Krylov solver and discrete adjoint for the RANS residual (rans.py).

Newton   pseudo-transient continuation (PTC):  (V/(CFL dt) + dR/dQ) dQ = -R, CFL grows with the residual drop
         (switched evolution relaxation), positivity-preserving step limiting, step rejection.
Krylov   right-preconditioned restarted GMRES on the GPU; J v by exact forward-mode AD (torch.func.jvp),
         J^T v by exact reverse-mode AD (torch.func.vjp): no finite-difference Jacobian anywhere.
Precond  first-order, compact, frozen-coefficient residual R1 (7-point stencil). Its Jacobian blocks
         (7x7 per neighbour) are extracted exactly with 7 colours x 7 variables = 49 JVPs
         (colour = (i + 3j + 5k) mod 7 separates every cell from its 6 neighbours). M^-1 = a few sweeps of
         line-Jacobi: block-tridiagonal solves along the wall-normal j-lines (Thomas, batched over lines),
         the i/k couplings lagged. The adjoint uses the exact transpose of the same operator.
Adjoint  (dR/dQ)^T lam = df/dQ solved by the same GMRES; gradient df/dp = f_p - lam^T R_p by one VJP
         through mesh(p) -> metrics / wall distance -> residual (Lean: Simulate.adjoint_gradient), and the
         adjoint-residual bound |error| <= |r_lam| |w| (Lean: adjoint_inexact_error).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
from torch.func import jvp, vjp, vmap

from rans import DT, NV, SLIT, cons, prim

OFFSETS = {0: (None, 0), 1: (0, 1), 6: (0, -1), 3: (1, 1), 4: (1, -1), 5: (2, 1), 2: (2, -1)}   # colour delta -> (axis, dir)


def colour_field(ni, nj, nk, device):
    i = torch.arange(ni, device=device)[:, None, None]
    j = torch.arange(nj, device=device)[None, :, None]
    k = torch.arange(nk, device=device)[None, None, :]
    return (i + 3 * j + 5 * k) % 7


def shift(x, ax, o, periodic):
    """y[r] = x[r + o e_ax] (zero outside unless periodic)."""
    if periodic:
        return torch.roll(x, -o, ax)
    n = x.shape[ax]
    z = torch.zeros_like(x.narrow(ax, 0, 1))
    if o == 1:
        return torch.cat([x.narrow(ax, 1, n - 1), z], ax)
    return torch.cat([z, x.narrow(ax, 0, n - 1)], ax)



# ----------------------------------------------------------------------------- log-turbulence unknowns
def to_x(Q):
    """Newton unknowns x = (rho, rho u, rho v, rho w, rho E, log k, log omega) (k, omega > 0)."""
    return torch.cat([Q[..., :5], torch.log(Q[..., 5:7] / Q[..., :1])], -1)


def to_Q(x):
    return torch.cat([x[..., :5], x[..., :1] * torch.exp(x[..., 5:7])], -1)


def dQdx_apply(x, v):
    """(dQ/dx) v without forming the blocks."""
    e = torch.exp(x[..., 5:7])
    return torch.cat([v[..., :5], e * (v[..., :1] + x[..., :1] * v[..., 5:7])], -1)


def dQdx_block(x):
    """Cell-local Jacobian dQ/dx (7x7): identity except rows 5, 6: d(rho k)/d rho = k, d(rho k)/d log k = rho k."""
    n = x.shape[:-1]
    M = torch.zeros(*n, NV, NV, dtype=x.dtype, device=x.device)
    idx = torch.arange(NV, device=x.device)
    M[..., idx, idx] = 1.0
    e = torch.exp(x[..., 5:7])
    M[..., 5, 0], M[..., 6, 0] = e[..., 0], e[..., 1]
    M[..., 5, 5], M[..., 6, 6] = x[..., 0] * e[..., 0], x[..., 0] * e[..., 1]
    return M

# ----------------------------------------------------------------------------- block tridiagonal (j lines)
class BlockTridiag:
    """Batched block-tridiagonal solver along axis 1 (j) of (ni, nj, nk, 7) arrays.
    A[j] couples row j to j-1, D[j] diagonal, C[j] couples row j to j+1."""

    def __init__(self, A, D, C):
        nj = D.shape[1]
        Minv, Ch = [], []
        prevC = None
        for j in range(nj):
            M = D[:, j] if j == 0 else D[:, j] - A[:, j] @ prevC
            Mi, info = torch.linalg.inv_ex(M)
            if bool((info != 0).any()):                     # singular block: tiny diagonal shift (preconditioner only)
                eye = torch.eye(NV, dtype=M.dtype, device=M.device)
                dlt = 1e-6 * M.abs().amax((-1, -2), keepdim=True) + 1e-30
                Mi = torch.linalg.inv(M + dlt * eye)
            Minv.append(Mi)
            prevC = Mi @ C[:, j]
            Ch.append(prevC)
        self.Minv = torch.stack(Minv, 1)
        self.Ch = torch.stack(Ch, 1)
        self.A = A

    def solve(self, b):
        nj = b.shape[1]
        bb = b.to(self.Minv.dtype)[..., None]
        g = [None] * nj
        g[0] = self.Minv[:, 0] @ bb[:, 0]
        for j in range(1, nj):
            g[j] = self.Minv[:, j] @ (bb[:, j] - self.A[:, j] @ g[j - 1])
        x = [None] * nj
        x[-1] = g[-1]
        for j in range(nj - 2, -1, -1):
            x[j] = g[j] - self.Ch[:, j] @ x[j + 1]
        return torch.stack(x, 1)[..., 0].to(b.dtype)


class LinePreconditioner:
    """M^-1 ~ (dR1/dQ + diag(V/(CFL dt)))^-1 by `sweeps` line-Jacobi iterations (j-lines implicit).

    Blocks B[s] (s = colour delta: 0 self, 1 i+, 6 i-, 3 j+, 4 j-, 5 k+, 2 k-, and 7 = mirror cell across the
    slit) are extracted exactly from JVPs of the first-order residual R1. Colouring: (i + 3j + 5k) mod 7, and
    slit cells (j = 0 beyond the tip) get their own ranges 7 + (i + 2k) mod 5 (upper) / 12 + (i + 2k) mod 5
    (lower), so every cell's stencil including its mirror is colour-unique."""

    def __init__(self, rans, Q, G, cfl, sweeps=3, dtype=torch.float32, logturb=False, factorise=True):
        self.periodic = rans.topo.periodic_i
        self.logturb = logturb
        self.sweeps = sweeps
        topo = rans.topo
        ni, nj, nk = Q.shape[:3]
        dev = Q.device
        fz = rans.frozen_coefficients(Q, G)
        col = colour_field(ni, nj, nk, dev).clone()
        self.has_mirror = topo.mirror_i is not None and bool((topo.j_lo == SLIT).any())
        if self.has_mirror:
            slit = topo.j_lo == SLIT
            ii = torch.arange(ni, device=dev)[:, None]
            kk = torch.arange(nk, device=dev)[None, :]
            base = (ii + 2 * kk) % 5
            c2 = torch.where(ii < ni // 2, 7 + base, 12 + base)
            col[:, 0, :] = torch.where(slit, c2, col[:, 0, :])
        ncol = int(col.max()) + 1
        batched = ni * nj * nk <= 150_000               # vmap the 7 variable probes on small grids
        nbr, valid = self._neighbours(topo, ni, nj, nk, dev)
        colf = col.reshape(-1)
        B = torch.zeros((8, ni, nj, nk, NV, NV), dtype=dtype, device=dev)
        Bv = B.view(8, -1, NV, NV)
        Gd = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in G.items()}
        if logturb:                                    # Jacobian w.r.t. x = (.., log k, log omega)
            X0 = to_x(Q)
            f = lambda x: rans.residual(to_Q(x), Gd, low_order=True, frozen=fz)
            self.M = dQdx_block(X0).to(dtype)
        else:
            X0 = Q
            f = lambda q: rans.residual(q, Gd, low_order=True, frozen=fz)
            self.M = None
        for c in range(ncol):
            ind = (col == c).to(Q.dtype)
            if not bool(ind.any()):
                continue
            masks = [valid[sl] & (colf[nbr[sl]] == c) for sl in range(8)]
            if batched:
                T = torch.zeros((NV,) + tuple(Q.shape), dtype=Q.dtype, device=dev)
                for v in range(NV):
                    T[v, ..., v] = ind
                outs = vmap(lambda t: jvp(f, (X0,), (t,))[1])(T)
            for v in range(NV):
                if batched:
                    out = outs[v]
                else:
                    t = torch.zeros_like(Q)
                    t[..., v] = ind
                    _, out = jvp(f, (X0,), (t,))
                out = out.reshape(-1, NV).to(dtype)
                for sl in range(8):
                    Bv[sl, masks[sl], :, v] = out[masks[sl]]
        self.B = B
        lam = rans.spectral_radius(Q, G, frozen=fz)
        self.lam = lam
        if factorise:
            self.set_cfl(cfl, lam)

    @staticmethod
    def _neighbours(topo, ni, nj, nk, dev):
        """Flat neighbour index and validity for slots 0..7 (delta order, 7 = slit mirror)."""
        i = torch.arange(ni, device=dev)[:, None, None].expand(ni, nj, nk)
        j = torch.arange(nj, device=dev)[None, :, None].expand(ni, nj, nk)
        k = torch.arange(nk, device=dev)[None, None, :].expand(ni, nj, nk)
        flat = lambda a, b, c: ((a * nj + b) * nk + c).reshape(-1)
        nbr, valid = [None] * 8, [None] * 8
        tru = torch.ones(ni * nj * nk, dtype=torch.bool, device=dev)
        nbr[0], valid[0] = flat(i, j, k), tru
        for sl, (ax, o) in OFFSETS.items():
            if sl == 0:
                continue
            idx = [i, j, k]
            n = (ni, nj, nk)[ax]
            q = idx[ax] + o
            if ax == 0 and topo.periodic_i:
                ok = tru
                q = q % n
            else:
                ok = ((q >= 0) & (q < n)).reshape(-1)
                q = q.clamp(0, n - 1)
            idx[ax] = q
            nbr[sl], valid[sl] = flat(*idx), ok
        if topo.mirror_i is not None:
            mi = (ni - 1 - i)
            nbr[7] = flat(mi, j, k)
            slit = (topo.j_lo == SLIT)[:, None, :].expand(ni, nj, nk) & (j == 0)
            notnb = (nbr[7] != nbr[1]) & (nbr[7] != nbr[6])
            valid[7] = slit.reshape(-1) & notnb
        else:
            nbr[7], valid[7] = nbr[0], torch.zeros_like(tru)
        return nbr, valid

    def set_cfl(self, cfl, lam):
        self.lam = lam
        D = self.B[0].clone()
        if self.M is not None:
            D += (lam / cfl).to(D.dtype)[..., None, None] * self.M
        else:
            idx = torch.arange(NV, device=D.device)
            D[..., idx, idx] += (lam / cfl).to(D.dtype)[..., None]
        self.D = D
        self.T = BlockTridiag(self.B[4], D, self.B[3])            # delta 4: j-1, delta 3: j+1
        self.TT = None

    def _offline(self, x, transpose=False):
        """(O x) with O = i+-1, k+-1 and slit-mirror blocks;  transpose: O^T x."""
        out = 0
        xx = x.to(self.B.dtype)[..., None]
        for delta in (1, 6, 5, 2):
            ax, o = OFFSETS[delta]
            Bo = self.B[delta]
            per = self.periodic and ax == 0
            if not transpose:
                out = out + (Bo @ shift(xx, ax, o, per))
            else:
                z = Bo.transpose(-1, -2) @ xx
                out = out + shift(z, ax, -o, per)
        if not transpose:
            out = out + self.B[7] @ xx.flip(0)
        else:
            out = out + (self.B[7].transpose(-1, -2) @ xx).flip(0)
        return out[..., 0].to(x.dtype)

    def apply(self, b):
        x = self.T.solve(b)
        for _ in range(self.sweeps - 1):
            x = self.T.solve(b - self._offline(x))
        return x

    def apply_T(self, b):
        if self.TT is None:
            # T^T: diag D^T, sub (row j, col j-1) = C[j-1]^T, super (row j, col j+1) = A[j+1]^T
            Bt = self.B.transpose(-1, -2)
            A_t = torch.cat([torch.zeros_like(Bt[3][:, :1]), Bt[3][:, :-1]], 1)
            C_t = torch.cat([Bt[4][:, 1:], torch.zeros_like(Bt[4][:, :1])], 1)
            self.TT = BlockTridiag(A_t, self.D.transpose(-1, -2), C_t)
        x = self.TT.solve(b)
        for _ in range(self.sweeps - 1):
            x = self.TT.solve(b - self._offline(x, transpose=True))
        return x


# ----------------------------------------------------------------------------- agglomeration multigrid
# offset index -> (axis, direction); same delta convention as the colouring: 0 diag, 1 +i, 6 -i, 3 +j, 4 -j, 5 +k, 2 -k
_OPP = {0: 0, 1: 6, 6: 1, 3: 4, 4: 3, 5: 2, 2: 5}


def transpose_blocks(B, periodic):
    """Blocks of A^T: (A^T)[r, r+o] = A[r+o, r]^T = B_{-o}[r+o]^T; mirror: B_m[mirror(r)]^T."""
    BT = [None] * 8
    BT[0] = B[0].transpose(-1, -2)
    for d in (1, 6, 3, 4, 5, 2):
        ax, o = OFFSETS[d]
        BT[d] = shift(B[_OPP[d]], ax, o, periodic and ax == 0).transpose(-1, -2)
    BT[7] = B[7].flip(0).transpose(-1, -2)
    return BT


def coarsen_blocks(B, flags):
    """Galerkin coarse operator R A P for piecewise-constant aggregation (2 cells per coarsened axis).
    B: list of 8 block arrays (ni, nj, nk, 7, 7). The coarse operator is again a 7-point block stencil
    (+ slit mirror blocks: mirror pairs aggregate to mirror pairs because mirror(i) = ni-1-i)."""
    ni, nj, nk = B[0].shape[:3]
    f = [2 if c else 1 for c in flags]
    n = (ni // f[0], nj // f[1], nk // f[2])
    Bc = [torch.zeros((n[0], n[1], n[2], NV, NV), dtype=B[0].dtype, device=B[0].device) for _ in range(len(B))]
    pdim = {0: 1, 1: 3, 2: 5}                                     # parity dims in the reshaped block array
    for d in range(len(B)):
        Bd = B[d].reshape(n[0], f[0], n[1], f[1], n[2], f[2], NV, NV)
        if d in (0, 7):
            Bc[d] += Bd.sum((1, 3, 5))
            continue
        ax, o = OFFSETS[d]
        if not flags[ax]:
            Bc[d] += Bd.sum((1, 3, 5))
            continue
        p_in, p_out = (0, 1) if o == 1 else (1, 0)              # child parity staying inside / crossing
        Bc[0] += Bd.narrow(pdim[ax], p_in, 1).sum((1, 3, 5))
        Bc[d] += Bd.narrow(pdim[ax], p_out, 1).sum((1, 3, 5))
    return Bc


class _Level:
    """One multigrid level: block 7-point (+ mirror) operator and an alternating line smoother:
    j-lines (wall-normal: diffusion / high aspect ratio) then i-lines (around the section: streamwise
    convection; the periodic loop is cut at the TE, the wrap coupling is lagged). Plain j-line Jacobi alone
    is not a usable smoother at high CFL: the upwind streamwise coupling makes it strongly non-normal
    (one cycle amplified the error 2.7e4 times on the flat plate)."""

    def __init__(self, B, periodic):
        self.B, self.periodic = B, periodic
        self.T = BlockTridiag(B[4], B[0], B[3])
        P = lambda X: X.transpose(0, 1)
        self.Ti = BlockTridiag(P(B[6]), P(B[0]), P(B[1])) if B[0].shape[0] > 1 else None

    def offline(self, x):
        out = 0
        for d in (1, 6, 5, 2):
            ax, o = OFFSETS[d]
            out = out + self.B[d] @ shift(x, ax, o, self.periodic and ax == 0)
        return out + self.B[7] @ x.flip(0)

    def matvec(self, x):
        return (self.B[0] @ x + self.B[4] @ shift(x, 1, -1, False) + self.B[3] @ shift(x, 1, 1, False)
                + self.offline(x))

    def smooth(self, x, b, sweeps):
        for _ in range(sweeps):
            if x is None:
                x = self.T.solve(b[..., 0])[..., None]
            else:
                r = b - self.matvec(x)
                x = x + self.T.solve(r[..., 0])[..., None]
            if self.Ti is not None:
                r = b - self.matvec(x)
                x = x + self.Ti.solve(r[..., 0].transpose(0, 1)).transpose(0, 1)[..., None]
        return x


class MGPreconditioner:
    """V-cycle of agglomeration multigrid on the first-order block Jacobian (+ PTC diagonal),
    j-line-Jacobi smoothing on every level. apply_T: the same cycle on the transposed operator."""

    def __init__(self, rans, Q, G, cfl, sweeps=2, dtype=torch.float32, coarse_sweeps=8, min_cells=4, logturb=False):
        base = LinePreconditioner.__new__(LinePreconditioner)
        self.periodic = rans.topo.periodic_i
        self.sweeps, self.coarse_sweeps, self.min_cells = sweeps, coarse_sweeps, min_cells
        self.cycle = "V"
        LinePreconditioner.__init__(base, rans, Q, G, cfl=1.0, sweeps=1, dtype=dtype, logturb=logturb, factorise=False)
        self.B0 = base.B
        self.M = base.M
        self.lam = base.lam
        self.set_cfl(cfl, self.lam)

    def _hierarchy(self, B):
        levels = [_Level(B, self.periodic)]
        while True:
            ni, nj, nk = levels[-1].B[0].shape[:3]
            flags = tuple((n % 2 == 0 and n >= 2 * self.min_cells) for n in (ni, nj, nk))
            if self.periodic and ni % 2 == 0 and ni >= 2 * self.min_cells:
                flags = (True,) + flags[1:]
            if not any(flags):
                break
            levels.append(_Level(coarsen_blocks(levels[-1].B, flags), self.periodic))
            levels[-1].flags = flags
        return levels

    def set_cfl(self, cfl, lam):
        self.lam = lam
        self.levels = None
        D0 = self.B0[0].clone()
        if self.M is not None:
            D0 += (lam / cfl).to(D0.dtype)[..., None, None] * self.M
        else:
            idx = torch.arange(NV, device=D0.device)
            D0[..., idx, idx] += (lam / cfl).to(D0.dtype)[..., None]
        B = [D0] + [self.B0[d] for d in range(1, 8)]          # list of blocks: no copy of the off-diagonals
        self.levels = self._hierarchy(B)
        self.levelsT = None

    def _restrict(self, r, flags):
        ni, nj, nk = r.shape[:3]
        f = [2 if c else 1 for c in flags]
        return r.reshape(ni // f[0], f[0], nj // f[1], f[1], nk // f[2], f[2], *r.shape[3:]).sum((1, 3, 5))

    def _prolong(self, e, flags):
        for ax, c in enumerate(flags):
            if c:
                e = e.repeat_interleave(2, dim=ax)
        return e

    def _vcycle(self, levels, l, b):
        L = levels[l]
        if l == len(levels) - 1:
            return L.smooth(None, b, self.coarse_sweeps)
        x = L.smooth(None, b, self.sweeps)
        r = b - L.matvec(x)
        flags = levels[l + 1].flags
        ec = self._vcycle(levels, l + 1, self._restrict(r, flags))
        x = x + self._prolong(ec, flags)
        if self.cycle == "W" and l + 1 < len(levels) - 1:
            r = b - L.matvec(x)
            x = x + self._prolong(self._vcycle(levels, l + 1, self._restrict(r, flags)), flags)
        return L.smooth(x, b, self.sweeps)

    def apply(self, b):
        bb = b.to(self.B0.dtype)[..., None]
        return self._vcycle(self.levels, 0, bb)[..., 0].to(b.dtype)

    def apply_T(self, b):
        if self.levelsT is None:
            B = self.levels[0].B
            self.levelsT = self._hierarchy(transpose_blocks(B, self.periodic))
        bb = b.to(self.B0.dtype)[..., None]
        return self._vcycle(self.levelsT, 0, bb)[..., 0].to(b.dtype)


# ----------------------------------------------------------------------------- GMRES
def gmres(A, b, M, tol=1e-3, restart=40, maxiter=200, scale=None, x0=None):
    """Right-preconditioned restarted GMRES minimising |s * (b - A x)| (s = per-variable row scaling).
    A, M: callables on tensors shaped like b; M must be linear (it is applied once more to the combined
    Krylov vector instead of storing M v_i: half the memory). Returns x, info dict."""
    s = scale if scale is not None else torch.ones_like(b)
    bs = b * s
    bnorm = float(torch.linalg.vector_norm(bs))
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    if bnorm == 0:
        return x, {"iters": 0, "rel": 0.0}
    total = 0
    r = bs - (A(x) * s if x0 is not None else 0)
    rel = 1.0
    while total < maxiter:
        beta = float(torch.linalg.vector_norm(r))
        rel = beta / bnorm
        if rel < tol:
            break
        V = [r / beta]
        H = torch.zeros((restart + 1, restart), dtype=torch.float64)
        cs, sn = torch.zeros(restart, dtype=torch.float64), torch.zeros(restart, dtype=torch.float64)
        gvec = torch.zeros(restart + 1, dtype=torch.float64)
        gvec[0] = beta
        k_used = 0
        for k in range(restart):
            z = M(V[k] / s)
            w = A(z) * s
            del z
            for i in range(k + 1):                     # modified Gram-Schmidt (twice for stability)
                h = torch.dot(w.reshape(-1), V[i].reshape(-1))
                w = w - h * V[i]
                H[i, k] += float(h)
            for i in range(k + 1):
                h = torch.dot(w.reshape(-1), V[i].reshape(-1))
                w = w - h * V[i]
                H[i, k] += float(h)
            hn = float(torch.linalg.vector_norm(w))
            H[k + 1, k] = hn
            for i in range(k):
                t = cs[i] * H[i, k] + sn[i] * H[i + 1, k]
                H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]
                H[i, k] = t
            den = math.hypot(float(H[k, k]), float(H[k + 1, k]))
            cs[k], sn[k] = H[k, k] / den, H[k + 1, k] / den
            H[k, k] = den
            H[k + 1, k] = 0.0
            gvec[k + 1] = -sn[k] * gvec[k]
            gvec[k] = cs[k] * gvec[k]
            k_used = k + 1
            total += 1
            rel = abs(float(gvec[k + 1])) / bnorm
            if rel < tol or hn == 0 or total >= maxiter:
                break
            V.append(w / hn)
        y = torch.linalg.solve_triangular(H[:k_used, :k_used], gvec[:k_used, None], upper=True)[:, 0]
        vy = 0
        for i in range(k_used):
            vy = vy + float(y[i]) * V[i]
        x = x + M(vy / s)                     # M is a fixed linear operator: no need to store M v_i
        del V, vy
        if rel < tol or total >= maxiter:
            break
        r = bs - A(x) * s
    return x, {"iters": total, "rel": rel}


# ----------------------------------------------------------------------------- Newton (PTC)
@dataclass
class NewtonOptions:
    tol: float = 1e-10            # rms of R / (lambda Q_s): relative update per unit CFL
    max_iter: int = 300
    cfl0: float = 5.0
    cfl_max: float = 1e8
    cfl_growth: float = 2.0
    gmres_tol: float = 1e-2
    gmres_tol_final: float = 1e-4
    restart: int = 25
    gmres_maxiter: int = 120
    sweeps: int = 2
    max_rel_change: float = 0.3   # step limiter on rho, p (global) and k, omega (per cell)
    reject_factor: float = 20.0
    line_search: int = 4          # backtracking halvings when the step does not reduce the residual
    turb_max_log: float = 2.3     # |delta log k|, |delta log omega| <= 2.3 per step (factor 10), per cell
    k_floor_rel: float = 1e-12    # Newton steps never take k below k_floor_rel * k_inf (~1e-20). Without it, k in a
    #                               tip-cap wall cell fell to 7e-38: the log-k Jacobian column (~k dR/dk) vanished,
    #                               the float32 line solve of the preconditioner returned NaN (NOTES.md, "tip cap").
    #                               Inactive at a converged state (wall-cell k >= 1e-12 here).
    w_floor_rel: float = 1e-6     # same for omega (same value as the positivity floor applied on entry). Without it,
    #                               omega in a slit cell just ahead of the tip-extension LE line fell to 1e-31 on the
    #                               fine_le grid and the solve stalled at res 1e-3 (CFL at cfl_min). Converged states
    #                               have omega >= 1.4e-2 omega_inf.
    clip_until: float = 1e-3      # ... only while the residual is above this (afterwards: line search only)
    cfl_min: float = 0.05
    verbose: bool = True
    precond_dtype: torch.dtype = torch.float32
    rebuild_every: int = 1         # preconditioner rebuild period (in Newton steps) once CFL > 1e3


@dataclass
class SolveInfo:
    converged: bool
    iterations: int
    history: list = field(default_factory=list)
    seconds: float = 0.0
    gmres_iters: int = 0


def _var_norms(R):
    return torch.linalg.vector_norm(R.reshape(-1, NV), dim=0)


def state_scale(rans, Q):
    """Local variable scales Q_s = (rho, rho, rho, rho, rho E, rho (k + k_s), rho (omega + omega_inf))."""
    with torch.no_grad():
        flow = rans.flow
        W = prim(Q, flow.gamma)
        r = W[..., 0]
        ks = 100.0 * flow.k_inf()
        return torch.stack([r, r, r, r, r * (W[..., 4] / (r * (flow.gamma - 1.0)) + 0.5),
                            r * (W[..., 5].abs() + ks), r * (W[..., 6].abs() + flow.w_inf())], -1)


def residual_scale(rans, Q, G, lam=None):
    """Per-cell, per-variable weights 1 / (lambda * Q_s): R * weight = relative update of each variable per unit
    CFL (dimensionless). Q_s = (rho, rho|u|_ref, ., ., rho E, rho (k + k_s), rho omega) with local rho, k, omega."""
    with torch.no_grad():
        flow = rans.flow
        W = prim(Q, flow.gamma)
        r = W[..., 0]
        lam = rans.spectral_radius(Q, G) if lam is None else lam
        ks = 100.0 * flow.k_inf()
        Qs = torch.stack([r, r, r, r, r * (W[..., 4] / (r * (flow.gamma - 1.0)) + 0.5),
                          r * (W[..., 5].abs() + ks), r * (W[..., 6].abs() + flow.w_inf())], -1)
        return 1.0 / (lam[..., None] * Qs)


def _rms(x):
    return float(torch.sqrt(torch.mean(x * x)))


def newton_solve(rans, G, Q0, opt: NewtonOptions | None = None, callback=None):
    """Pseudo-transient Newton-Krylov on x = (rho, rho u, rho v, rho w, rho E, log k, log omega): the equations
    R(Q(x)) = 0 are the conservative residual (same root), but turbulence updates are multiplicative so k and
    omega stay positive. Converged when rms(R / (lambda Q_s)) < opt.tol. Returns Q, info."""
    opt = opt or NewtonOptions()
    t0 = time.time()
    Gd = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in G.items()}
    fx = lambda x: rans.residual(to_Q(x), Gd)
    Q = Q0.detach().clone()
    W0 = prim(Q, rans.flow.gamma)
    floor = torch.tensor([1e-6 * rans.flow.k_inf(), 1e-6 * rans.flow.w_inf()], dtype=Q.dtype, device=Q.device)
    if bool((W0[..., 5:7] <= floor).any()):                  # make k, omega strictly positive for the log map
        Q = cons(torch.cat([W0[..., :5], torch.maximum(W0[..., 5:7], floor)], -1), rans.flow.gamma)
    x = to_x(Q)
    g = rans.flow.gamma
    with torch.no_grad():
        R = fx(x)
    D = residual_scale(rans, Q, Gd)
    res = _rms(R * D)
    hist = [res]
    cfl = opt.cfl0
    gm_total, rejected = 0, 0
    P, last_build = None, -10**9
    it = 0
    tim = {"precond": 0.0, "gmres": 0.0, "residual": 0.0}
    while it < opt.max_iter:
        if res < opt.tol or not math.isfinite(res):
            break
        tb = time.time()
        if P is None or it - last_build >= (opt.rebuild_every if cfl > 1e3 else 1):
            P = None
            if Q.is_cuda:
                torch.cuda.empty_cache()
            P = MGPreconditioner(rans, Q, Gd, cfl, sweeps=opt.sweeps, dtype=opt.precond_dtype, logturb=True)
            last_build = it
        else:
            P.set_cfl(cfl, P.lam)
        tim["precond"] += time.time() - tb
        diag = (P.lam / cfl)[..., None]
        Aop = lambda v: jvp(fx, (x,), (v,))[1] + diag * dQdx_apply(x, v)
        gtol = opt.gmres_tol if res > 1e-4 else max(opt.gmres_tol_final, min(opt.gmres_tol, 10 * res))
        tg = time.time()
        dx, gi = gmres(Aop, -R, P.apply, tol=gtol, restart=opt.restart, maxiter=opt.gmres_maxiter, scale=D)
        tim["gmres"] += time.time() - tg
        gm_total += gi["iters"]
        # step control: global length from rho, p (<= max_rel_change decrease) and log k, log omega (<= turb_max_log)
        alpha = 1.0
        W = prim(Q, g)
        Wn = prim(to_Q(x + dx), g)
        for v in (0, 4):
            dec = (W[..., v] - Wn[..., v]) / W[..., v].abs()
            dec = torch.where(torch.isfinite(dec), dec, torch.full_like(dec, 1e30))
            mx = float(dec.max())
            if mx > opt.max_rel_change:
                alpha = min(alpha, opt.max_rel_change / mx)
        # per-cell clipping of very large log steps (transient only)
        lim = opt.turb_max_log if res > opt.clip_until else 50.0     # transient only
        dl = dx[..., 5:7].clamp(-lim, lim)
        nclip = int((dl != dx[..., 5:7]).sum())
        dx = torch.cat([dx[..., :5], dl], -1)
        lmin = torch.tensor([math.log(opt.k_floor_rel * rans.flow.k_inf()), math.log(opt.w_floor_rel * rans.flow.w_inf())],
                            dtype=dx.dtype, device=dx.device)
        dx = torch.cat([dx[..., :5], torch.maximum(dx[..., 5:7], lmin - x[..., 5:7])], -1)
        tr = time.time()
        best = None
        a_try = alpha
        for _ls in range(opt.line_search + 1):                # backtracking on the residual norm
            xn = x + a_try * dx
            Qn = to_Q(xn)
            with torch.no_grad():
                Rn = fx(xn)
            Dn = residual_scale(rans, Qn, Gd)
            resn = _rms(Rn * Dn)
            if best is None or (math.isfinite(resn) and (not math.isfinite(best[0]) or resn < best[0])):
                best = (resn, xn, Qn, Rn, Dn, a_try)
            if math.isfinite(resn) and resn < res:
                break
            a_try *= 0.5
        resn, xn, Qn, Rn, Dn, alpha_ls = best
        ls_cut = alpha_ls < alpha
        alpha = alpha_ls
        tim["residual"] += time.time() - tr
        if not math.isfinite(resn) and rejected >= 60:
            if opt.verbose:
                print("  newton: no finite step found, stopping", flush=True)
            break
        if (not math.isfinite(resn) or resn > opt.reject_factor * res) and rejected < 60:
            cfl = max(cfl * 0.25, opt.cfl_min)
            rejected += 1
            bad = ~torch.isfinite(dx).all(-1)
            if bool(bad.any()):
                # a non-finite Newton update comes from the linear solve, not the step length: rebuild the
                # preconditioner at the reduced CFL (set_cfl alone keeps the broken factors and repeats the NaN)
                P = None
                if opt.verbose:
                    idx = bad.nonzero()[0].tolist()
                    print(f"  newton {it:3d}  non-finite update in {int(bad.sum())} cells (first {idx}): "
                          f"rebuilding the preconditioner", flush=True)
            else:
                P.set_cfl(cfl, P.lam)
            if opt.verbose:
                print(f"  newton {it:3d}  rejected (res {resn:.2e}, alpha {alpha:.2f})  CFL -> {cfl:.3g}", flush=True)
            continue
        x, Q, R, D = xn, Qn, Rn, Dn
        ratio = res / max(resn, 1e-300)
        res = resn
        hist.append(res)
        if ls_cut and alpha >= 0.1:
            pass                                   # line search did its job: hold the CFL
        elif alpha < 0.3 or gi["rel"] > 0.5:
            cfl = max(cfl * 0.5, opt.cfl_min)
        elif gi["rel"] > 3 * gtol:
            pass                                   # linear solver struggling: hold the CFL
        elif ratio >= 1.0 and alpha == 1.0:
            cfl = min(opt.cfl_max, cfl * opt.cfl_growth)
        elif ratio >= 0.5:
            cfl = min(opt.cfl_max, cfl * 1.2)
        else:
            cfl = max(opt.cfl_min, cfl * 0.7)
        it += 1
        if opt.verbose:
            print(f"  newton {it:3d}  res {res:.3e}  CFL {cfl:9.3g}  alpha {alpha:.2f}  clip {nclip:5d}  gmres "
                  f"{gi['iters']:3d} ({gi['rel']:.1e})  t {time.time() - t0:7.1f}s", flush=True)
        if callback is not None:
            callback(it, Q, res)
    conv = res < opt.tol
    info = SolveInfo(bool(conv), it, hist, time.time() - t0, gm_total)
    info.timing = tim
    return Q, info


def _gmres_refined(A, b, M, tol, restart, maxiter, scale, refinements=5):
    """GMRES to a tolerance on the TRUE (recomputed) scaled residual. The Arnoldi estimate of the residual can
    drift from the true one by ~1e-7 relative: the fp32 multigrid preconditioner is linear and deterministic only
    to fp32 rounding (GPU reductions), and gmres() re-applies it to the combined Krylov vector. Each refinement
    restarts GMRES from the current x; its first step recomputes b - A x exactly and returns at once if the true
    residual already meets the tolerance."""
    x, info = gmres(A, b, M, tol=tol, restart=restart, maxiter=maxiter, scale=scale)
    total = info["iters"]
    for _ in range(refinements):
        x, info = gmres(A, b, M, tol=tol, restart=restart, maxiter=maxiter, scale=scale, x0=x)
        total += info["iters"]
        if info["iters"] == 0 or total >= maxiter:
            break
    info["iters"] = total
    return x, info


# ----------------------------------------------------------------------------- adjoint
def adjoint_solve(rans, G, Q, rhs, tol=1e-12, restart=60, maxiter=2000, sweeps=2, P=None, verbose=False):
    """Solve (dR/dQ)^T lam = rhs by preconditioned GMRES with exact VJPs. Returns lam, info."""
    Gd = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in G.items()}
    ck = rans.checkpoint
    rans.checkpoint = True                      # recompute flux activations in the backward sweep (memory)
    Qr = Q.detach().requires_grad_(True)
    Rg = rans.residual(Qr, Gd)
    AT = lambda v: torch.autograd.grad(Rg, Qr, v, retain_graph=True)[0]
    if P is None:
        P = MGPreconditioner(rans, Q.detach(), Gd, cfl=1e6, sweeps=sweeps)
    # adjoint residual lives in the dual (unknown) space: scale its rows by the local state scales Q_s
    # (with D A S the scaled Jacobian, (D A S)^T = S A^T D)
    lam, info = _gmres_refined(AT, rhs, P.apply_T, tol, restart, maxiter, state_scale(rans, Q))
    r = AT(lam) - rhs
    info["true_rel_residual"] = float(torch.linalg.vector_norm(r) / torch.linalg.vector_norm(rhs))
    del Rg
    rans.checkpoint = ck
    return lam, info, P


def _rhs_scale(rhs):
    """Per-variable row scaling from the right-hand side, bounded (a variable can have an exactly zero rhs,
    e.g. d CL / d (rho k) = 0)."""
    n = _var_norms(rhs) / math.sqrt(rhs[..., 0].numel())
    n = torch.clamp(n, min=1e-8 * float(n.max()) + 1e-300)
    return (1.0 / n).expand_as(rhs)


def tangent_solve(rans, G, Q, rhs, tol=1e-12, restart=60, maxiter=2000, P=None):
    """Solve (dR/dQ) w = rhs (forward / tangent mode)."""
    Gd = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in G.items()}
    f = lambda q: rans.residual(q, Gd)
    A = lambda v: jvp(f, (Q.detach(),), (v,))[1]
    if P is None:
        P = MGPreconditioner(rans, Q.detach(), Gd, cfl=1e6)
    w, info = _gmres_refined(A, rhs, P.apply, tol, restart, maxiter, residual_scale(rans, Q, Gd))
    return w, info, P
