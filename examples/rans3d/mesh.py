"""ONERA M6 wing as a NURBS surface, and a differentiable O-H structured mesh around it.

Geometry  NURBS surface, u = around the section (TE -> upper -> LE -> lower -> TE, cubic, 24 control points
          per row, the TE row shared by both ends: closed sharp TE), v = root -> tip (cubic, nv rows).
          Design parameters: cp (24, nv, 3) control points, weights (24, nv). The root row is held on the
          symmetry plane (y = 0). Baseline = least-squares fit to the ONERA D section (AGARD AR-138; the
          0.07% blunt TE is closed by removing the linear thickness ramp) on the M6 planform.
Mesh      O-H topology, nodes (ni, nj+1, nk+1, 3), periodic in i:
            k = 0..nkw          wing stations (surface nodes S(u_i, v_k))
            k = nkw..nkw+ncap   rounded tip cap: the section thickness collapses elliptically to zero
            k > nkw+ncap        zero-thickness slit (internal interface) out to the side far field
          j-lines start along the in-plane wall normal and blend into straight lines to a cylinder of radius
          R (far field); geometric wall spacing (first cell d_wall).
          Every node is a smooth (torch) function of (cp, weights): shape gradients include the mesh motion.
Wall distance: exact distance from each cell centre to the triangulated wall (point-triangle), with the
          candidate triangles found without gradients; differentiable in the mesh.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from nurbs import bspline_basis, clamped_knots, greville, nurbs_surface
from rans import DT, FAR, SLIT, SYM, WALL, Topology

HERE = Path(__file__).resolve().parent

# ONERA M6 planform (AGARD AR-138; NASA NPARC / TMR), metres
ROOT_CHORD = 0.8059
SEMISPAN = 1.1963
TIP_CHORD = 0.45333
LE_SWEEP = math.radians(30.0)
MAC = 0.64607
S_REF = 0.7532
X_REF = 0.3131 + 0.25 * MAC      # quarter chord of the MAC (moment reference; see NOTES.md)
NU_SEC = 24                       # control points per section row (row 24 == row 0: TE)
P_U = 3


def section_fit(N=NU_SEC, p=P_U, cluster=0.9, iters=40):
    """Symmetric cubic B-spline fit (chord-normalised) of the ONERA D section; returns (P (N, 2), knots)."""
    d = np.loadtxt(HERE / "data" / "onera_d.csv", delimiter=",", skiprows=1)
    x, z = d[:, 0], d[:, 1]
    z = z - x * z[-1]
    m = N + 1 - p - 1
    s = np.linspace(0, 1, m + 2)[1:-1]
    s = s - cluster / (4 * np.pi) * np.sin(4 * np.pi * s)
    t = clamped_knots(N + 1, p, s)
    half = N // 2
    xs, zs = x[::-1], z[::-1]
    L = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xs), np.diff(zs)))])
    u = 0.5 * L / L[-1]
    uu = np.linspace(0, 0.5, 20001)
    Buu = bspline_basis(t, p, uu)
    for _ in range(iters):
        B = bspline_basis(t, p, u)
        Ax = np.zeros((len(u), half))
        Az = np.zeros((len(u), half - 1))
        for i in range(1, half):
            Ax[:, i - 1] = B[:, i] + B[:, N - i]
            Az[:, i - 1] = B[:, i] - B[:, N - i]
        Ax[:, half - 1] = B[:, half]
        cx = np.linalg.lstsq(Ax, xs - (B[:, 0] + B[:, N]), rcond=None)[0]
        cz = np.linalg.lstsq(Az, zs, rcond=None)[0]
        P = np.zeros((N + 1, 2))
        P[0] = P[N] = (1, 0)
        for i in range(1, half):
            P[i] = (cx[i - 1], cz[i - 1])
            P[N - i] = (cx[i - 1], -cz[i - 1])
        P[half] = (cx[half - 1], 0)
        C = Buu @ P
        for j in range(len(u)):
            u[j] = uu[np.argmin((C[:, 0] - xs[j]) ** 2 + (C[:, 1] - zs[j]) ** 2)]
        u[0], u[-1] = 0.0, 0.5
    C = bspline_basis(t, p, u) @ P
    err = float(np.hypot(C[:, 0] - xs, C[:, 1] - zs).max())
    return P[:N], t, err


@dataclass
class MeshConfig:
    ni: int = 168          # around the section (multiple of 14: 7-colouring on two grid levels)
    nj: int = 80           # wall -> far field
    nkw: int = 48          # spanwise cells on the wing
    ncap: int = 4          # tip cap cells
    nslit: int = 20        # cells from the tip to the side far field
    d_wall: float = 1.4e-6 # first cell height (m): y+ ~ 1 at Re_MAC = 11.7e6
    r_far: float = 20.0    # far-field radius (m) ~ 25 root chords
    y_far: float = 20.0    # side far-field plane (m)
    blend: float = 0.05    # fraction of the j-line over which it turns from wall-normal to straight
    nv: int = 5            # spanwise NURBS control rows (cubic)
    u_cluster: float = 0.5 # extra LE/TE clustering of the surface nodes
    v_cluster: float = 0.6 # spanwise clustering toward the tip
    cap_len: float = 0.03  # spanwise length of the tip cap (thickness factor 1 - eta^2: rounded, finite end slope)
    le_cluster: float = 0.0  # extra clustering at the LE only (0 = off: the u_cluster formula alone); see le_clustered
    le_width: float = 0.04   # width (in s) of that LE clustering
    slit_relax: int = 3      # with le_cluster: slit stations over which the sheet returns to the unclustered nodes
    cap_shape: str = "revolved"   # tip cap: the tip section turned about its chord line; "parabolic" = the old cap (see wall_rings)
    cap_r0: float = 1e-3     # revolved cap: minimum spanwise radius (m), keeps the LE/TE cap cells non-degenerate

    @property
    def nk(self):
        return self.nkw + self.ncap + self.nslit

    def coarse(self):
        return MeshConfig(**{**self.__dict__, "ni": self.ni // 2, "nj": self.nj // 2, "nkw": self.nkw // 2,
                             "ncap": max(1, self.ncap // 2), "nslit": self.nslit // 2, "d_wall": 2 * self.d_wall})


def baseline_params(cfg: MeshConfig):
    """NURBS control net of the ONERA M6 (weights 1): section fit x planform, linear in span."""
    P2, tu, _ = section_fit()
    tv = clamped_knots(cfg.nv, 3)
    gv = greville(tv, 3)                     # linear functions are reproduced exactly at Greville abscissae
    cp = np.zeros((NU_SEC, cfg.nv, 3))
    for j, v in enumerate(gv):
        y = v * SEMISPAN
        c = ROOT_CHORD + (TIP_CHORD - ROOT_CHORD) * v
        xle = y * math.tan(LE_SWEEP)
        cp[:, j, 0] = xle + c * P2[:, 0]
        cp[:, j, 1] = y
        cp[:, j, 2] = c * P2[:, 1]
    return {"cp": cp, "weights": np.ones((NU_SEC, cfg.nv))}


def le_clustered(s, c, a, w, n=400001):
    """Surface parameter u(s) with du/ds proportional to (1 - c cos 4 pi s)(1 - a exp(-((s - 1/2)/w)^2)): the
    u_cluster distribution (LE and TE) times a Gaussian dip at the LE (s = 1/2), normalised so u(0) = 0,
    u(1) = 1. Symmetric (u(1 - s) = 1 - u(s)), so upper and lower surfaces mirror. 0 <= a < 1. The surface
    parameters u_i are fixed numbers (not design-dependent), so this quadrature does not enter the gradients."""
    t = np.linspace(0.0, 1.0, n)
    f = (1 - c * np.cos(4 * np.pi * t)) * (1 - a * np.exp(-((t - 0.5) / w) ** 2))
    U = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))])
    U /= U[-1]
    return 0.5 * (np.interp(s, t, U) + 1 - np.interp(1 - s, t, U))


def _geom_dist(n, d1, total=1.0):
    """n intervals, first d1, geometric, summing to total. Returns n+1 points in [0, total]."""
    lo, hi = 1.0 + 1e-12, 3.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        s = d1 * (r ** n - 1) / (r - 1)
        lo, hi = (r, hi) if s < total else (lo, r)
    D = d1 * (r ** np.arange(n + 1) - 1) / (r - 1)
    D[-1] = total
    return D, r


class WingMesh:
    def __init__(self, cfg: MeshConfig, device="cuda"):
        self.cfg = cfg
        self.device = device
        ni = cfg.ni
        assert ni % 2 == 0
        # surface parameter u_i: symmetric (u_{ni-i} = 1 - u_i), clustered at LE (0.5) and TE (0, 1)
        s = np.arange(ni) / ni
        u = s - cfg.u_cluster / (4 * np.pi) * np.sin(4 * np.pi * s)
        if cfg.le_cluster > 0:
            u = le_clustered(s, cfg.u_cluster, cfg.le_cluster, cfg.le_width)
        self.tu = section_fit()[1]
        Nu = bspline_basis(self.tu, P_U, u)                       # (ni, NU_SEC + 1)
        Nu[:, 0] += Nu[:, NU_SEC]                                 # row 24 == row 0 (closed TE)
        Nu = Nu[:, :NU_SEC]
        sv = np.arange(cfg.nkw + 1) / cfg.nkw
        v = sv + cfg.v_cluster / np.pi * np.sin(np.pi * sv)
        v[-1] = 1.0
        self.tv = clamped_knots(cfg.nv, 3)
        Mv = bspline_basis(self.tv, 3, v)
        self.Nu = torch.tensor(Nu, dtype=DT, device=device)
        self.Mv = torch.tensor(Mv, dtype=DT, device=device)
        self.slit_relax = None
        if cfg.le_cluster > 0:
            # beyond the tip, return the chord sheet of the slit to the unclustered distribution over its first
            # `slit_relax` stations: LE-clustered slit cells (zero-thickness sheet, wall-resolving j spacing,
            # chordwise width ~1e-4 c, spanwise length ~0.1 m) stalled the Newton solve (NOTES.md, fine_le)
            u0 = s - cfg.u_cluster / (4 * np.pi) * np.sin(4 * np.pi * s)
            N0 = bspline_basis(self.tu, P_U, u0)
            N0[:, 0] += N0[:, NU_SEC]
            self.Nu_plain = torch.tensor(N0[:, :NU_SEC], dtype=DT, device=device)
            self.Mv_tip = torch.tensor(bspline_basis(self.tv, 3, np.array([1.0])), dtype=DT, device=device)
            b = np.clip(np.arange(1, cfg.nslit + 1) / cfg.slit_relax, 0, 1)
            self.slit_relax = torch.tensor(b * b * (3 - 2 * b), dtype=DT, device=device)   # (nslit,), 0 -> 1
        self.u, self.v = u, v
        self.mirror_node = torch.tensor([(ni - i) % ni for i in range(ni)], device=device)
        self.mirror_cell = torch.tensor([ni - 1 - i for i in range(ni)], device=device)
        # baseline geometry for the fixed far field
        p0 = baseline_params(cfg)
        cp0 = torch.tensor(p0["cp"], dtype=DT, device=device)
        w0 = torch.tensor(p0["weights"], dtype=DT, device=device)
        S0 = nurbs_surface(self.Nu, self.Mv, cp0, w0)            # (ni, nkw+1, 3)
        root = S0[:, 0]
        xi = ((root[:, 0] - root[:, 0].min()) / (root[:, 0].max() - root[:, 0].min())).clamp(0, 1)
        phi = torch.arccos(2 * xi - 1)
        upper = torch.arange(ni, device=device) <= ni // 2
        phi = torch.where(upper, phi, 2 * math.pi - phi)
        self.phi = phi
        self.x0 = 0.5 * ROOT_CHORD
        # spanwise stations of the far field (baseline y)
        eta = np.arange(1, cfg.ncap + 1) / cfg.ncap                # spanwise position in the cap
        cth = 1.0 - eta ** 2                                      # thickness factor (parabolic collapse)
        cth[-1] = 0.0                                             # exact collapse: slit pairs coincide
        if cfg.cap_shape == "revolved":
            th = 0.5 * np.pi * eta
            cth, eta = np.cos(th), np.sin(th)
            cth[-1], eta[-1] = 0.0, 1.0
        self.cap_cos = torch.tensor(cth, dtype=DT, device=device)
        self.cap_sin = torch.tensor(eta, dtype=DT, device=device)
        th = eta
        y_tipend = SEMISPAN + cfg.cap_len
        dy1 = cfg.cap_len / cfg.ncap
        Ds, _ = _geom_dist(cfg.nslit, dy1, cfg.y_far - y_tipend)
        self.slit_off = torch.tensor(Ds[1:], dtype=DT, device=device)          # offsets beyond the cap
        y_o = np.concatenate([v * SEMISPAN, SEMISPAN + cfg.cap_len * np.sin(th), y_tipend + Ds[1:]])
        self.y_o = torch.tensor(y_o, dtype=DT, device=device)                   # (nk+1,)
        D, self.stretch = _geom_dist(cfg.nj, cfg.d_wall / cfg.r_far)
        self.D = torch.tensor(D, dtype=DT, device=device)
        w = np.clip(D / cfg.blend, 0, 1)
        self.W = torch.tensor(w * w * (3 - 2 * w), dtype=DT, device=device)
        nk = cfg.nk
        jlo = torch.full((ni, nk), SLIT, dtype=torch.long, device=device)
        jlo[:, :cfg.nkw + cfg.ncap] = WALL
        self.topo = Topology(ni=ni, nj=cfg.nj, nk=nk, periodic_i=True, j_lo=jlo, j_hi=FAR, k_lo=SYM, k_hi=FAR,
                             mirror_i=self.mirror_cell)

    # ------------------------------------------------------------------ surface
    def control_net(self, cp, weights):
        cp = torch.as_tensor(cp, dtype=DT, device=self.device)
        w = torch.as_tensor(weights, dtype=DT, device=self.device)
        mask = torch.ones_like(cp)
        mask[:, 0, 1] = 0.0                                       # root row on the symmetry plane y = 0
        return cp * mask, w

    def surface(self, cp, weights):
        P, w = self.control_net(cp, weights)
        return nurbs_surface(self.Nu, self.Mv, P, w)               # (ni, nkw+1, 3)

    def wall_rings(self, cp, weights):
        """Surface/sheet node rings for every k station: (ni, nk+1, 3), and the in-plane normals."""
        cfg = self.cfg
        Sw = self.surface(cp, weights)
        tip = Sw[:, -1]
        mid = 0.5 * (tip + tip[self.mirror_node])                  # chord sheet of the tip (exact pairs)
        cap = mid[:, None] + self.cap_cos[None, :, None] * (tip - mid)[:, None]
        if cfg.cap_shape == "revolved":
            # the half-thickness h_i turned about the chord sheet: (y, z) = (R_i sin t, h_i cos t), R_i =
            # sqrt(h_i^2 + r0^2). The parabolic cap (fixed span cap_len, thickness collapsing as 1 - eta^2) twists
            # every wall quad near the LE/TE: corners off-plane by up to 4e-4 m, so the first cell centres sat
            # 1e-5..4e-4 m from the wall (y+ 30..600) despite the 1.4e-6 m node spacing (NOTES.md, "tip cap")
            R = torch.sqrt(((tip - mid) ** 2).sum(-1) + cfg.cap_r0 ** 2)        # (ni,), smooth at h = 0
            cap = cap + torch.stack([torch.zeros_like(cap[..., 0]), R[:, None] * self.cap_sin[None, :],
                                     torch.zeros_like(cap[..., 0])], -1)
            y_end = mid[:, 1] + R
        else:
            cap = cap + torch.stack([torch.zeros_like(self.cap_sin), cfg.cap_len * self.cap_sin,
                                     torch.zeros_like(self.cap_sin)], -1)[None]
            y_end = mid[:, 1] + cfg.cap_len                        # (ni,)
        scale = (cfg.y_far - y_end) / (cfg.y_far - (SEMISPAN + cfg.cap_len))
        off = self.slit_off[None, :] * scale[:, None]              # (ni, nslit)
        sheet = mid[:, None].expand(-1, cfg.nslit, -1)
        if self.slit_relax is not None:
            P, w = self.control_net(cp, weights)
            tip0 = nurbs_surface(self.Nu_plain, self.Mv_tip, P, w)[:, 0]
            mid0 = 0.5 * (tip0 + tip0[self.mirror_node])          # same sheet, unclustered nodes
            sheet = mid[:, None] + self.slit_relax[None, :, None] * (mid0 - mid)[:, None]
        slit = sheet + torch.stack([torch.zeros_like(off), (y_end - mid[:, 1])[:, None] + off,
                                    torch.zeros_like(off)], -1)
        rings = torch.cat([Sw, cap, slit], 1)
        # in-plane (x-z) normals from the wing rings; tip normals reused beyond the tip
        t = torch.roll(Sw, -1, 0) - torch.roll(Sw, 1, 0)
        n = torch.stack([t[..., 2], torch.zeros_like(t[..., 0]), -t[..., 0]], -1)
        n = n / torch.linalg.vector_norm(n, dim=-1, keepdim=True)
        nt = n[:, -1:].expand(-1, cfg.ncap + cfg.nslit, -1)
        n = torch.cat([n, nt], 1)
        return rings, n

    def nodes(self, cp, weights):
        cfg = self.cfg
        Xs, n = self.wall_rings(cp, weights)                       # (ni, nk+1, 3)
        Xo = torch.stack([self.x0 + cfg.r_far * torch.cos(self.phi)[:, None].expand(-1, cfg.nk + 1),
                          self.y_o[None, :].expand(cfg.ni, -1),
                          cfg.r_far * torch.sin(self.phi)[:, None].expand(-1, cfg.nk + 1)], -1)
        rad = Xo - Xs
        L = torch.linalg.vector_norm(rad, dim=-1, keepdim=True)
        dirn = ((1 - self.W)[None, :, None, None] * (L * n)[:, None] + self.W[None, :, None, None] * rad[:, None])
        return Xs[:, None] + self.D[None, :, None, None] * dirn       # (ni, nj+1, nk+1, 3)

    # ------------------------------------------------------------------ wall distance
    def wall_triangles(self, X):
        nw = self.cfg.nkw + self.cfg.ncap
        R = X[:, 0, :nw + 1]                                       # (ni, nw+1, 3)
        R1 = torch.roll(R, -1, 0)
        a, b, c, d = R[:, :-1], R1[:, :-1], R1[:, 1:], R[:, 1:]
        t1 = torch.stack([a, b, c], -2).reshape(-1, 3, 3)
        t2 = torch.stack([a, c, d], -2).reshape(-1, 3, 3)
        return torch.cat([t1, t2], 0)


def point_triangle_distance(p, tri):
    """Exact Euclidean distance from points p (..., 3) to triangles tri (..., 3, 3)."""
    a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    ab, ac = b - a, c - a
    nrm = torch.linalg.cross(ab, ac, dim=-1)
    nn = (nrm * nrm).sum(-1)
    ap = p - a
    dn = (ap * nrm).sum(-1) / nn                                  # signed plane distance / |n|
    q = p - dn[..., None] * nrm                                   # projection on the plane
    # barycentric coordinates of q
    aq = q - a
    d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    d20, d21 = (aq * ab).sum(-1), (aq * ac).sum(-1)
    den = d00 * d11 - d01 * d01
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    inside = (bv >= 0) & (bw >= 0) & (bv + bw <= 1)
    dplane2 = dn * dn * nn

    def seg2(x0, x1):
        e = x1 - x0
        t = (((p - x0) * e).sum(-1) / (e * e).sum(-1)).clamp(0, 1)
        r = p - (x0 + t[..., None] * e)
        return (r * r).sum(-1)
    dseg2 = torch.minimum(torch.minimum(seg2(a, b), seg2(b, c)), seg2(c, a))
    return torch.sqrt(torch.where(inside, dplane2, dseg2))


def nearest_triangle(xc, tri, k=8, chunk=65536):
    """Index of the wall triangle nearest to each cell centre (no gradient): exact point-to-triangle distance to
    the k triangles with the nearest centroids."""
    P = xc.reshape(-1, 3).detach()
    tri = tri.detach()
    cen = tri.mean(1).float()
    out = []
    with torch.no_grad():
        for s in range(0, P.shape[0], chunk):
            p = P[s:s + chunk]
            idx = torch.topk(torch.cdist(p.float(), cen), min(k, cen.shape[0]), largest=False).indices  # (m, k)
            dist = point_triangle_distance(p[:, None, :].expand(-1, idx.shape[1], -1), tri[idx])
            out.append(idx.gather(1, dist.argmin(1, keepdim=True))[:, 0])
    return torch.cat(out).reshape(xc.shape[:-1])


def wall_distance(xc, tri, k=8, chunk=65536, assign=None):
    """Distance from cell centres xc (..., 3) to the triangulated wall tri (T, 3, 3).
    assign=None: to the nearest triangle (exact wall distance; min over triangles, so only piecewise smooth in
    the geometry: kinks where the nearest triangle switches). assign = triangle index per cell (fixed): distance
    to that triangle, C^1 in the geometry (used by WingSim with the association of the baseline design)."""
    if assign is None:
        assign = nearest_triangle(xc, tri, k, chunk)
    P = xc.reshape(-1, 3)
    return point_triangle_distance(P, tri[assign.reshape(-1)]).reshape(xc.shape[:-1])
