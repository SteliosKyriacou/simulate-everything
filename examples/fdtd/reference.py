"""Independent reference solvers (scipy, CPU) used only for verification.

* `fdfd_ZL` — assembles the z-domain operator M = (s/dt) I + cos(w dt/2) diag(sigma) + (dt/s) CE^T CE
  (s = 2j sin(w dt/2)) with sparse Kronecker products (not the torch stencils) and solves it with a sparse
  LU: the frequency response the FDTD + DFT must reproduce once the run has decayed.
* `electrostatic_C` — quasi-static Maxwell capacitance matrix on the node graph of the same voxel geometry
  (Laplace with unit edge permittivity, conductors = nodes of metal cells, ground = box walls).
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fdtd import ETA0


def _D(n):
    """(n) x (n+1) forward difference."""
    return sp.diags([-np.ones(n), np.ones(n)], [0, 1], shape=(n, n + 1), format="csr")


def _I(n):
    return sp.identity(n, format="csr")


def _k3(a, b, c):
    return sp.kron(a, sp.kron(b, c, format="csr"), format="csr")


def curl_matrix(nx, ny, nz):
    """Sparse CE (faces x edges), C-order flattening, blocks (Ex, Ey, Ez) -> (Hx, Hy, Hz)."""
    # derivative of Ez along y -> Hx grid (nx+1, ny, nz)
    DyEz = _k3(_I(nx + 1), _D(ny), _I(nz))
    DzEy = _k3(_I(nx + 1), _I(ny), _D(nz))
    DzEx = _k3(_I(nx), _I(ny + 1), _D(nz))
    DxEz = _k3(_D(nx), _I(ny + 1), _I(nz))
    DxEy = _k3(_D(nx), _I(ny), _I(nz + 1))
    DyEx = _k3(_I(nx), _D(ny), _I(nz + 1))
    Z = lambda r, c: sp.csr_matrix((r, c))  # noqa: E731
    nEx, nEy, nEz = nx * (ny + 1) * (nz + 1), (nx + 1) * ny * (nz + 1), (nx + 1) * (ny + 1) * nz
    nHx, nHy, nHz = (nx + 1) * ny * nz, nx * (ny + 1) * nz, nx * ny * (nz + 1)
    return sp.bmat([[Z(nHx, nEx), -DzEy, DyEz],
                    [DzEx, Z(nHy, nEy), -DxEz],
                    [-DyEx, DxEy, Z(nHz, nEz)]], format="csr")


def fdfd_ZL(grid, sig_edges, masks, omega):
    """Loaded transfer impedance matrix Z_L = (M^{-1})_{pp} (normalised), sig_edges = (Sx, Sy, Sz) numpy
    including the port resistors; masks = PEC masks (numpy)."""
    nx, ny, nz, dt = grid.nx, grid.ny, grid.nz, grid.dt
    C = curl_matrix(nx, ny, nz)
    sig = np.concatenate([s.ravel() for s in sig_edges])
    m = np.concatenate([k.ravel() for k in masks]) > 0
    s = 2j * math.sin(0.5 * omega * dt)
    c = math.cos(0.5 * omega * dt)
    M = (s / dt) * sp.identity(C.shape[1]) + c * sp.diags(sig) + (dt / s) * (C.T @ C)
    idx = np.nonzero(m)[0]
    Mi = M.tocsr()[idx][:, idx].tocsc()
    lu = spla.splu(Mi)
    # port edge global indices (Ez block)
    nEx, nEy = nx * (ny + 1) * (nz + 1), (nx + 1) * ny * (nz + 1)
    pg = [nEx + nEy + (p.i * (ny + 1) + p.j) * nz + p.k for p in grid.ports]
    loc = {g: n for n, g in enumerate(idx)}
    pl = [loc[g] for g in pg]
    P = len(pl)
    ZL = np.zeros((P, P), dtype=complex)
    for b in range(P):
        rhs = np.zeros(len(idx), dtype=complex)
        rhs[pl[b]] = 1.0
        x = lu.solve(rhs)
        for i in range(P):
            ZL[i, b] = x[pl[i]]
    return ZL


def electrostatic_C(metal_cells, labels):
    """Maxwell capacitance matrix (normalised, eps = h = 1) between conductors.
    metal_cells: bool (nx,ny,nz); labels: int (nx,ny,nz), conductor id >= 1 for metal cells (0 elsewhere).
    Nodes on the box walls are grounded (id 0). Returns C (K x K) for conductors 1..K."""
    nx, ny, nz = metal_cells.shape
    nid = np.full((nx + 1, ny + 1, nz + 1), -1, dtype=int)   # -1 free, 0 ground, k conductor
    nid[0, :, :] = nid[-1, :, :] = 0
    nid[:, 0, :] = nid[:, -1, :] = 0
    nid[:, :, 0] = nid[:, :, -1] = 0
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                sl = nid[di:di + nx, dj:dj + ny, dk:dk + nz]
                lab = labels
                upd = (lab > 0) & (sl != 0)
                sl[upd] = lab[upd]
    K = int(labels.max())
    N = nid.size
    flat = nid.ravel()
    # Laplacian of the node graph
    idx = np.arange(N).reshape(nid.shape)
    rows, cols = [], []
    for a, b in ((idx[:-1], idx[1:]), (idx[:, :-1], idx[:, 1:]), (idx[:, :, :-1], idx[:, :, 1:])):
        rows.append(a.ravel())
        cols.append(b.ravel())
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    A = (A + A.T).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    free = np.nonzero(flat == -1)[0]
    Lff = L[free][:, free].tocsc()
    lu = spla.splu(Lff)
    Cm = np.zeros((K, K))
    for k in range(1, K + 1):
        phi = np.zeros(N)
        phi[flat == k] = 1.0
        rhs = -(L[free] @ phi)
        phi[free] = lu.solve(rhs)
        q = L @ phi                                   # charges on fixed nodes
        for m in range(1, K + 1):
            Cm[m - 1, k - 1] = q[flat == m].sum()
    return Cm
