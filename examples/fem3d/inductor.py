"""Two-port inductor topology-optimisation problem on top of the FEM solver (problem.Problem).

Geometry (voxels of size h inside a PEC shield box; the bottom wall is the ground plane):
    x: [mx air][terminal column (1 voxel)][design nxd][mx air]
    y: [my air][design nyd][my air]
    z: [zp port gap][design nzd][mt air]
Both terminals sit on the same side (x = x_t, the -x face of the design box): two fixed copper columns of wt
voxels in y, spanning the design height, at y = yc -/+ (sep/2). Each is fed from the ground plane by a 50 ohm
lumped port: the vertical rectangle x = x_t * h, y over the terminal width, z in [0, zp h] (voltage along +z).
Every voxel is cut into 6 tetrahedra (Kuhn / Freudenthal split: conforming across voxels), so the FEM sees the
same staircase geometry as a voxel solver.

Design: one density per design voxel, x in [0,1] -> cone density filter (radius rmin voxels) -> tanh projection
(beta, eta) -> conductivity sigma(rho) (log interpolation, as in the fdtd capacitor) -> eps_r = 1 - j sigma/(w eps0)
per tetrahedron. Outputs at f0 (from the 2-port S-matrix): Z = R (I - S)^-1 (I + S), the impedance between the
two terminals Zd = Z11 + Z22 - Z12 - Z21 (current I into terminal 1, out of terminal 2), L = Im(Zd)/w,
R = Re(Zd), Q = Im(Zd)/Re(Zd). Zd is a driving-point impedance, so Im(Zd) |I|^2 = 2 w (Wm - We) (complex
Poynting theorem in the closed box): lossy grey material cannot fake inductance. The series element of the pi
model, -1/Y21 (Lpi_nH, reported only), is a transfer quantity and can: a grey RC medium gave |L| of tens of nH
with Q ~ 0.1 in a first trial. An open design is capacitive (L < 0) and a short between the terminals has
L ~ 0, so maximising L needs no explicit "no open / no short" constraint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from fem import CT, DT, EPS0, Mesh
from problem import LumpedPort, Problem

SIGMA_CU = 5.8e7


@dataclass
class IndConfig:
    nxd: int = 24
    nyd: int = 24
    nzd: int = 10
    mx: int = 3
    my: int = 3
    zp: int = 2
    mt: int = 3
    h: float = 100e-6
    wt: int = 2                  # terminal width (voxels, along y)
    sep: int = 8                 # centre-to-centre terminal separation (voxels, along y)
    f0: float = 1e9
    sigma_metal: float = SIGMA_CU
    sigma_floor: float = 1e-2    # S/m, lower end of the log interpolation (rho = 0 is exactly air)
    rmin: float = 2.0
    beta: float = 1.0
    eta: float = 0.5
    R: float = 50.0
    order: int = 1
    port_h: int = 0              # port height in voxels (0 = the whole gap zp); if < zp, a copper via of
    port_w: int = 0              # port_w voxels (0 = wt) continues from the port to the terminal (fdtd layout)


# Kuhn split of the unit cube: one tetrahedron per permutation of the axes (path 000 -> 111)
_PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def voxel_mesh(nx, ny, nz, h):
    """Structured tetrahedral mesh of an nx x ny x nz voxel box (6 tets per voxel). Returns nodes (N, 3),
    tets (6V, 4), vox (6V,) voxel index (i * ny + j) * nz + k of each tet."""
    I, J, K = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    nodes = np.stack([I, J, K], -1).reshape(-1, 3) * h
    nid = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k             # noqa: E731
    vi, vj, vk = (a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))
    tets = []
    for p in _PERMS:
        c = [vi.copy(), vj.copy(), vk.copy()]
        verts = [nid(*c)]
        for ax in p:
            c[ax] = c[ax] + 1
            verts.append(nid(*c))
        tets.append(np.stack(verts, 1))
    tets = np.stack(tets, 1).reshape(-1, 4)                             # voxel-major: tet t -> voxel t // 6
    vox = np.repeat((vi * ny + vj) * nz + vk, 6)
    return nodes, tets, vox


def _tet_faces(tets):
    f = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    return np.unique(np.sort(f, 1), axis=0)


class Inductor:
    def __init__(self, cfg: IndConfig = IndConfig()):
        self.cfg = c = cfg
        nx, ny, nz = c.mx + 1 + c.nxd + c.mx, c.my + c.nyd + c.my, c.zp + c.nzd + c.mt
        self.shape_all = (nx, ny, nz)
        self.shape = (c.nxd, c.nyd, c.nzd)
        nodes, tets, vox = voxel_mesh(nx, ny, nz, c.h)
        self.x_t = c.mx                                                  # terminal column (voxel index)
        self.x0, self.y0, self.z0 = c.mx + 1, c.my, c.zp                 # design box origin (voxels)
        yc = c.my + c.nyd // 2
        self.yt = (yc - c.sep // 2 - c.wt // 2, yc + c.sep // 2 - c.wt // 2)     # terminal y starts
        # faces: outer walls (PEC) and the two port rectangles
        F_all = _tet_faces(tets)
        P = nodes[F_all] / c.h                                           # (F, 3, 3) in voxel units
        L = np.array([nx, ny, nz])
        on_wall = np.zeros(len(F_all), bool)
        for ax in range(3):
            on_wall |= np.all(np.isclose(P[:, :, ax], 0), 1) | np.all(np.isclose(P[:, :, ax], L[ax]), 1)
        faces = {"wall": F_all[on_wall]}
        ph, pw = c.port_h or c.zp, c.port_w or c.wt
        self.port_h, self.port_w = ph, pw
        for n, y in zip(("port1", "port2"), self.yt):
            sel = (np.all(np.isclose(P[:, :, 0], self.x_t), 1) & np.all(P[:, :, 1] >= y - 1e-9, 1)
                   & np.all(P[:, :, 1] <= y + pw + 1e-9, 1) & np.all(P[:, :, 2] <= ph + 1e-9, 1))
            faces[n] = F_all[sel]
        self.mesh = Mesh(nodes, tets, np.zeros(len(tets), np.int64), faces)
        self.vox = torch.as_tensor(vox)
        # fixed copper (terminal columns) and the design voxels in the full grid
        fixed = np.zeros((nx, ny, nz))
        for y in self.yt:
            fixed[self.x_t, y:y + c.wt, c.zp:c.zp + c.nzd] = 1.0
            fixed[self.x_t, y:y + pw, ph:c.zp] = 1.0                    # via (empty when ph = zp)
        self.fixed = torch.as_tensor(fixed.ravel())
        dm = np.zeros((nx, ny, nz), bool)
        dm[self.x0:self.x0 + c.nxd, self.y0:self.y0 + c.nyd, self.z0:self.z0 + c.nzd] = True
        self.design_idx = torch.as_tensor(np.flatnonzero(dm.ravel()))    # C order matches x.reshape(shape)
        ports = [LumpedPort(n, (0, 0, 1), pw * c.h, ph * c.h, c.R) for n in ("port1", "port2")]
        self.problem = Problem(self.mesh, {0: (1.0, 1.0)}, pec=["wall"], ports=ports, order=c.order)
        self._kernel, self._wsum = self._filter_setup(c.rmin)

    # ------------------------------------------------------------------ parameterisation
    def _filter_setup(self, r):
        R = int(math.ceil(r)) - 1 if r > 1 else 0
        ax = torch.arange(-R, R + 1, dtype=DT)
        X, Y, Z = torch.meshgrid(ax, ax, ax, indexing="ij")
        w = torch.clamp(r - torch.sqrt(X * X + Y * Y + Z * Z), min=0.0)
        k = w.view(1, 1, *w.shape)
        wsum = F.conv3d(torch.ones((1, 1) + self.shape, dtype=DT), k, padding=R)
        return k, wsum

    def filt(self, x):
        R = (self._kernel.shape[-1] - 1) // 2
        return (F.conv3d(x.view(1, 1, *self.shape), self._kernel, padding=R) / self._wsum).view(self.shape)

    def project(self, xt, eta=None):
        b, e = self.cfg.beta, (self.cfg.eta if eta is None else eta)
        return (math.tanh(b * e) + torch.tanh(b * (xt - e))) / (math.tanh(b * e) + math.tanh(b * (1 - e)))

    def physical(self, x, eta=None):
        return self.project(self.filt(x), eta)

    def sigma(self, rho):
        c = self.cfg
        lg = c.sigma_floor * torch.exp(rho * math.log(c.sigma_metal / c.sigma_floor))
        return rho * lg                                                  # rho = 0: air exactly; rho = 1: copper

    def eps_tet(self, rho, freq):
        """rho: physical density of the design voxels (shape) -> eps_r per tetrahedron (complex)."""
        c = self.cfg
        s = self.fixed * c.sigma_metal
        s = s.index_put((self.design_idx,), self.sigma(rho).reshape(-1))
        eps_vox = 1.0 - 1j * s.to(CT) / (2 * math.pi * freq * EPS0)
        return eps_vox[self.vox]

    def volume(self, x):
        return self.physical(x).mean()

    # ------------------------------------------------------------------ outputs
    def network(self, rho, freq):
        """S (2, 2) and derived quantities for a physical density rho (torch, differentiable)."""
        pr = self.problem
        pr.eps_tet = self.eps_tet(rho, freq)
        S = pr.sparams(freq)
        R = self.cfg.R
        I = torch.eye(2, dtype=CT)
        Z = torch.linalg.solve(I - S, I + S) * R                         # (I - S)^-1 (I + S) R
        Zd = Z[0, 0] + Z[1, 1] - Z[0, 1] - Z[1, 0]                        # between the two terminals
        Y = torch.linalg.solve((I + S).T, (I - S).T).T / R
        Zs = -1.0 / Y[1, 0]
        w = 2 * math.pi * freq
        return dict(S=S, Z=Z, Zd=Zd, L_nH=Zd.imag / w * 1e9, R_ohm=Zd.real, Q=Zd.imag / Zd.real,
                    Lpi_nH=Zs.imag / w * 1e9)

    def evaluate(self, x, eta=None, freq=None):
        with torch.no_grad():
            return self.network(self.physical(torch.as_tensor(x, dtype=DT).reshape(self.shape), eta),
                                freq or self.cfg.f0)

    def grad_L(self, x, eta=None, freq=None):
        """L [nH] at f0 and dL/dx (exact discrete adjoint through filter, projection and interpolation)."""
        xt = torch.as_tensor(x, dtype=DT).reshape(self.shape).clone().requires_grad_(True)
        out = self.network(self.physical(xt, eta), freq or self.cfg.f0)
        (g,) = torch.autograd.grad(out["L_nH"], xt)
        return float(out["L_nH"].detach()), g.numpy(), {k: v.detach() for k, v in out.items()}
