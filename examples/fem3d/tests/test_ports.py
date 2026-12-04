"""Ports and boundaries against exact answers: empty waveguide, eigenmode port, lumped port on a TEM line,
matched impedance termination, PML."""
import numpy as np
import pytest

import gmsh
from fem import C0, Z0, Mesh
from meshing import gmsh_session, mesh_from_gmsh
from problem import EigenMode, LumpedPort, Problem, RectMode, WavePort

A, B = 22.86e-3, 10.16e-3


def box(L, h, split=None):
    with gmsh_session():
        occ = gmsh.model.occ
        if split is None:
            v = [occ.addBox(0, 0, 0, A, B, L)]
        else:
            v1, v2 = occ.addBox(0, 0, 0, A, B, split), occ.addBox(0, 0, split, A, B, L - split)
            occ.fragment([(3, v1)], [(3, v2)])
        occ.synchronize()
        p1, p2, mid, w = [], [], [], []
        for _, t in gmsh.model.getEntities(2):
            bb = gmsh.model.getBoundingBox(2, t)
            if bb[5] - bb[2] < 1e-6 and bb[2] < 1e-6:
                p1.append(t)
            elif bb[5] - bb[2] < 1e-6 and bb[2] > L - 1e-6:
                p2.append(t)
            elif split is not None and bb[5] - bb[2] < 1e-6 and abs(bb[2] - split) < 1e-6:
                mid.append(t)
            else:
                w.append(t)
        vols = {t: gmsh.model.occ.getCenterOfMass(3, t)[2] for _, t in gmsh.model.getEntities(3)}
        gmsh.model.addPhysicalGroup(3, [t for t in vols if split is None or vols[t] < split], name="a")
        if split is not None:
            gmsh.model.addPhysicalGroup(3, [t for t in vols if vols[t] > split], name="b")
        for n, ts in (("port1", p1), ("port2", p2), ("mid", mid), ("pec", w)):
            if ts:
                gmsh.model.addPhysicalGroup(2, ts, name=n)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.mesh.generate(3)
        return mesh_from_gmsh({1: "a"} if split is None else {1: "a", 2: "b"}, ["port1", "port2", "mid", "pec"])


@pytest.fixture(scope="module")
def guide():
    return box(40e-3, 4e-3)


@pytest.mark.parametrize("order,tol", [(1, 0.2), (2, 2e-3)])
@pytest.mark.parametrize("kind", ["rect", "eig"])
def test_empty_waveguide(guide, order, tol, kind):
    L = 40e-3
    mk = (lambda z: RectMode((0, 0, z), (1, 0, 0), (0, 1, 0), A, B)) if kind == "rect" else \
        (lambda z: EigenMode(1, ref=((A / 2, B, z), (A / 2, 0, z))))
    pr = Problem(guide, {1: (1, 1)}, pec=["pec"], ports=[WavePort("port1", [mk(0)]), WavePort("port2", [mk(L)])],
                 order=order)
    f = 10e9
    S = pr.sparams(f).detach().numpy()
    k0 = 2 * np.pi * f / C0
    beta = np.sqrt(k0 ** 2 - (np.pi / A) ** 2)
    assert abs(S[0, 1] - S[1, 0]) < 1e-12                        # reciprocity
    assert abs(abs(S[1, 0]) - 1) < 1e-3 and abs(S[0, 0]) < 0.05   # lossless, matched
    assert abs(np.angle(S[1, 0] * np.exp(1j * beta * L))) < tol


def test_eigenmode_beta(guide):
    pr = Problem(guide, {1: (1, 1)}, pec=["pec"], ports=[WavePort("port1", [EigenMode(1)])], order=2)
    k0 = 2 * np.pi * 10e9 / C0
    b = EigenMode(1).solve(pr, guide.nodes, pr.port_data(guide.nodes)[0], k0)[0][2]
    assert abs(b.real / np.sqrt(k0 ** 2 - (np.pi / A) ** 2) - 1) < 1e-4


def test_matched_impedance_and_pml():
    L = 30e-3
    m = box(45e-3, 3e-3, split=L)
    f = 10e9
    k0 = 2 * np.pi * f / C0
    beta = np.sqrt(k0 ** 2 - (np.pi / A) ** 2)
    port = [WavePort("port1", [RectMode((0, 0, 0), (1, 0, 0), (0, 1, 0), A, B)])]
    keep = m.tet_tag.numpy() == 1
    ma = Mesh(m.nodes.numpy(), m.tets.numpy()[keep], m.tet_tag.numpy()[keep], m.faces)
    ma.faces = {k: v[ma.face_index(v) >= 0] for k, v in ma.faces.items()}      # drop faces of the removed block
    pa = Problem(ma, {1: (1, 1)}, pec=["pec"], impedance={"mid": k0 * Z0 / beta}, ports=port, order=2)
    assert abs(complex(pa.sparams(f)[0, 0])) < 5e-3                # Z_TE termination absorbs TE10

    def pml(xc):
        s = np.ones((len(xc), 3), complex)
        s[:, 2] = 1 - 2j * np.clip((xc[:, 2] - L) / 15e-3, 0, 1) ** 2
        return s
    pb = Problem(m, {1: (1, 1), 2: (1, 1)}, pec=["pec", "port2"], ports=port, pml=pml, order=2)
    r = abs(complex(pb.sparams(f)[0, 0]))
    assert r < 0.06 and abs(r - np.exp(-2 * beta * 2 * 15e-3 / 3)) < 0.01   # continuous-PML round trip


def test_lumped_port_tem_line():
    w, h, L = 10e-3, 2e-3, 40e-3
    with gmsh_session():
        v = gmsh.model.occ.addBox(0, 0, 0, w, h, L)
        gmsh.model.occ.synchronize()
        p1, p2, pec = [], [], []
        for _, t in gmsh.model.getBoundary([(3, v)], oriented=False):
            c = gmsh.model.occ.getCenterOfMass(2, t)
            if abs(c[2]) < 1e-9:
                p1.append(t)
            elif abs(c[2] - L) < 1e-9:
                p2.append(t)
            elif abs(c[1]) < 1e-9 or abs(c[1] - h) < 1e-9:
                pec.append(t)
        gmsh.model.addPhysicalGroup(3, [v], name="a")
        for n, ts in (("port1", p1), ("port2", p2), ("pec", pec)):
            gmsh.model.addPhysicalGroup(2, ts, name=n)
        gmsh.option.setNumber("Mesh.MeshSizeMax", 2e-3)
        gmsh.model.mesh.generate(3)
        m = mesh_from_gmsh({1: "a"}, ["port1", "port2", "pec"])
    Zt = Z0 * h / w
    pr = Problem(m, {1: (1, 1)}, pec=["pec"], order=2,
                 ports=[LumpedPort("port1", (0, 1, 0), w, h, Zt), LumpedPort("port2", (0, 1, 0), w, h, Zt)])
    f = 3e9
    S = pr.sparams(f).detach().numpy()
    assert abs(S[0, 0]) < 2e-3
    assert abs(S[1, 0] - np.exp(-2j * np.pi * f / C0 * L)) < 2e-3
