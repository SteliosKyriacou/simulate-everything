"""gmsh -> fem.Mesh. Geometry is built with the OpenCASCADE kernel; physical groups name the regions
(volumes) and the face sets used for boundary conditions and ports.

    with gmsh_session():
        ...build geometry, gmsh.model.addPhysicalGroup(...)...
        mesh = mesh_from_gmsh(volume_groups={"air": 1, "sub": 2}, face_groups=["pec", "port1", ...])
"""
from __future__ import annotations

import contextlib

import gmsh
import numpy as np

from fem import Mesh


@contextlib.contextmanager
def gmsh_session(verbose=False, threads=8):
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.option.setNumber("General.NumThreads", threads)
        gmsh.option.setNumber("Mesh.MaxNumThreads3D", threads)
        gmsh.model.add("m")
        yield gmsh
    finally:
        gmsh.finalize()


def mesh_from_gmsh(volume_tags: dict, face_names: list[str]) -> Mesh:
    """volume_tags: {region tag (int): physical volume group name}; face_names: physical surface group names.
    Region tag of each tetrahedron = the tag of its physical volume group."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    tags, coords = tags[order], coords.reshape(-1, 3)[order]
    pos = {int(t): i for i, t in enumerate(tags)}
    lookup = np.vectorize(pos.__getitem__, otypes=[np.int64])
    tets, ttag = [], []
    groups = {gmsh.model.getPhysicalName(d, t): (d, t) for d, t in gmsh.model.getPhysicalGroups()}
    for rtag, name in volume_tags.items():
        d, t = groups[name]
        for ent in gmsh.model.getEntitiesForPhysicalGroup(d, t):
            et, _, nt = gmsh.model.mesh.getElements(3, ent)
            for k, typ in enumerate(et):
                if typ == 4:                                       # 4-node tetrahedron
                    tt = lookup(nt[k]).reshape(-1, 4)
                    tets.append(tt)
                    ttag.append(np.full(len(tt), rtag))
    faces = {}
    for name in face_names:
        if name not in groups:
            faces[name] = np.zeros((0, 3), np.int64)
            continue
        d, t = groups[name]
        fs = []
        for ent in gmsh.model.getEntitiesForPhysicalGroup(d, t):
            et, _, nt = gmsh.model.mesh.getElements(2, ent)
            for k, typ in enumerate(et):
                if typ == 2:                                       # 3-node triangle
                    fs.append(lookup(nt[k]).reshape(-1, 3))
        faces[name] = np.concatenate(fs) if fs else np.zeros((0, 3), np.int64)
    tets = np.concatenate(tets)
    used = np.unique(np.concatenate([tets.ravel()] + [f.ravel() for f in faces.values()]))
    remap = -np.ones(len(coords), np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(coords[used] * 1.0, remap[tets], np.concatenate(ttag), {k: remap[v] for k, v in faces.items()})
