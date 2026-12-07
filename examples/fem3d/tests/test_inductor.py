"""Inductor topology-optimisation problem: physics sanity and exact gradients on a small voxel grid."""
import numpy as np
import pytest
import torch

from inductor import IndConfig, Inductor, voxel_mesh


@pytest.fixture(scope="module")
def ind():
    return Inductor(IndConfig(nxd=10, nyd=12, nzd=4, mx=2, my=2, zp=2, mt=2, sep=6))


def test_voxel_mesh_volume_and_conformity():
    nodes, tets, vox = voxel_mesh(3, 2, 2, 0.5)
    X = torch.as_tensor(nodes[tets])
    e1, e2, e3 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]
    vol = torch.linalg.det(torch.stack([e1, e2, e3], 1)).abs() / 6
    assert torch.allclose(vol, torch.full_like(vol, 0.125 / 6))                  # 6 equal tets per voxel
    f = np.sort(np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]), 1)
    _, cnt = np.unique(f, axis=0, return_counts=True)
    n_bnd = 2 * 2 * (3 * 2 + 3 * 2 + 2 * 2)                                     # boundary squares x 2 triangles
    assert (cnt <= 2).all() and (cnt == 1).sum() == n_bnd                       # conforming: no hanging faces


def test_open_is_capacitive_short_is_small(ind):
    empty = ind.evaluate(np.zeros(ind.shape), freq=1e9)
    assert float(empty["L_nH"]) < -100                                           # 1/(w^2 C) with C of a few fF
    x = np.zeros(ind.shape)
    y1, y2 = ind.yt[0] - ind.y0, ind.yt[1] - ind.y0
    x[:2, y1:y2 + 2, :] = 1.0                                                     # bar across the terminals
    ind.cfg.beta = 32.0
    short = ind.evaluate(x, freq=1e9)
    ind.cfg.beta = 1.0
    assert 0 < float(short["L_nH"]) < 1.0


def test_driving_point_impedance_is_passive(ind):
    rng = np.random.default_rng(3)
    for _ in range(3):
        o = ind.evaluate(rng.uniform(size=ind.shape), freq=1e9)
        assert float(o["R_ohm"]) > 0                                              # Re Zd = dissipated power / |I|^2
        S = o["S"]
        assert torch.allclose(S[0, 1], S[1, 0], rtol=1e-9)                       # reciprocity


def test_inductance_gradient_vs_finite_differences(ind):
    rng = np.random.default_rng(1)
    x = rng.uniform(size=ind.shape)
    L, g, _ = ind.grad_L(x, freq=1e9)
    for idx in [(0, 3, 1), (2, 5, 2), (5, 6, 0)]:
        h = 1e-4
        xp, xm = x.copy(), x.copy()
        xp[idx] += h
        xm[idx] -= h
        fd = (float(ind.evaluate(xp, freq=1e9)["L_nH"]) - float(ind.evaluate(xm, freq=1e9)["L_nH"])) / (2 * h)
        assert abs(fd - g[idx]) <= 1e-5 * abs(g).max(), (idx, fd, g[idx])
