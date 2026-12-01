"""Exact sparse Jacobians of stencil residuals on structured grids, by graph colouring.

A residual R(Q) on a structured grid (Q has shape (*grid, nv)) whose cell residual depends only
on cells at the given stencil offsets has a sparse Jacobian. Cells whose index differs by a
multiple of m_a along every axis a (m_a > 2 * radius_a) never share a residual row, so one
forward-mode JVP per (colour, variable) recovers all their columns at once:
    n_JVP = prod(m_a) * nv      (e.g. 5 x 5 x 3 = 75 for a radius-2 cross stencil in 2-D)
The Jacobian is exact (automatic differentiation, no finite differences).
"""
from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp
import torch
from torch.func import jvp, vmap


def _modulus(n: int, radius: int, periodic: bool) -> int:
    m = 2 * radius + 1
    if m >= n:
        return n
    if not periodic:
        return m
    for mm in range(m, n + 1):  # periodic axes need n % m == 0 so colours do not clash across the seam
        if n % mm == 0:
            return mm
    return n


class StencilJacobian:
    """Builds the CSR Jacobian of R: (*grid, nv) -> (*grid, nv) for a fixed stencil.

    offsets: list of integer tuples (one entry per grid axis) the residual of a cell depends on.
    periodic: tuple of bools, one per grid axis.
    """

    def __init__(self, grid: tuple[int, ...], nv: int, offsets, periodic):
        self.grid, self.nv = tuple(grid), nv
        self.offsets = [tuple(o) for o in offsets]
        self.periodic = tuple(periodic)
        nd = len(grid)
        radius = [max(abs(o[a]) for o in self.offsets) for a in range(nd)]
        self.mod = [_modulus(grid[a], radius[a], periodic[a]) for a in range(nd)]
        idx = np.indices(grid)  # (nd, *grid)
        colour = np.zeros(grid, dtype=np.int64)
        for a in range(nd):
            colour = colour * self.mod[a] + idx[a] % self.mod[a]
        self.ncol = int(np.prod(self.mod))
        self.colour = colour
        # seeds: (ncol * nv, *grid, nv)
        seeds = np.zeros((self.ncol, nv) + tuple(grid) + (nv,))
        for c in range(self.ncol):
            mask = colour == c
            for v in range(nv):
                seeds[c, v, ..., v][mask] = 1.0
        self._seeds_np = seeds.reshape((self.ncol * nv,) + tuple(grid) + (nv,))
        # sparsity pattern: for each row cell and offset, the column cell (if inside the grid)
        rows, cols, src = [], [], []
        ncell = int(np.prod(grid))
        flat = np.arange(ncell).reshape(grid)
        for o in self.offsets:
            nb = []
            valid = np.ones(grid, dtype=bool)
            for a in range(nd):
                j = idx[a] + o[a]
                if periodic[a]:
                    j = j % grid[a]
                else:
                    valid &= (j >= 0) & (j < grid[a])
                    j = np.clip(j, 0, grid[a] - 1)
                nb.append(j)
            colcell = flat[tuple(nb)][valid]
            rowcell = flat[valid]
            ccol = colour.reshape(-1)[colcell]
            for vr in range(nv):
                for vc in range(nv):
                    rows.append(rowcell * nv + vr)
                    cols.append(colcell * nv + vc)
                    # value lives in jvp output (seed = colour*nv + vc) at row (rowcell, vr)
                    src.append((ccol * nv + vc) * ncell * nv + rowcell * nv + vr)
        self.rows = np.concatenate(rows)
        self.cols = np.concatenate(cols)
        self.src = np.concatenate(src)
        self.n = ncell * nv

    def __call__(self, R, Q: torch.Tensor) -> sp.csr_matrix:
        seeds = torch.as_tensor(self._seeds_np, dtype=Q.dtype, device=Q.device)
        f = vmap(lambda s: jvp(R, (Q,), (s,))[1])
        chunk = max(1, int(2e7 // max(1, Q.numel())))   # bound memory on big grids
        outs = torch.cat([f(seeds[i:i + chunk]).detach() for i in range(0, seeds.shape[0], chunk)])
        vals = outs.reshape(-1).cpu().numpy()[self.src]
        J = sp.csr_matrix((vals, (self.rows, self.cols)), shape=(self.n, self.n))
        J.sum_duplicates()
        return J

    def dense_check(self, R, Q: torch.Tensor) -> float:
        """Max |J_coloured - J_dense| (small grids only): verifies the stencil declaration."""
        Jd = torch.autograd.functional.jacobian(lambda q: R(q).reshape(-1), Q).reshape(self.n, self.n)
        return float(np.abs(self(R, Q).toarray() - Jd.detach().cpu().numpy()).max())


def cross_offsets(radius: int, nd: int = 2):
    """Offsets of a cross ('+') stencil of the given radius in nd dimensions."""
    offs = {tuple([0] * nd)}
    for a in range(nd):
        for r in range(1, radius + 1):
            for s in (-r, r):
                o = [0] * nd
                o[a] = s
                offs.add(tuple(o))
    return sorted(offs)


def box_offsets(radius: int, nd: int = 2):
    return list(itertools.product(range(-radius, radius + 1), repeat=nd))
