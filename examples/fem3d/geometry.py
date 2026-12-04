"""Geometry builders (gmsh/OpenCASCADE) for the example structures. Each returns a fem.Mesh with region tags and
named face sets; units are metres.

Region tags: 1 air, 2 substrate (dielectric), 3 PML air, 4 PML substrate.
Face sets: "pec" (ground, box walls, strips: zero-thickness metal is a PEC face set embedded in the volume mesh),
"abc" (first-order absorbing boundary), "port1", "port2", ...
"""
from __future__ import annotations

import gmsh
import numpy as np

from meshing import gmsh_session, mesh_from_gmsh

TOL = 1e-6      # m; OpenCASCADE pads bounding boxes by its own tolerance (~1e-7)


def _classify_faces(tol=1e-9):
    """(dim 2 entity tags, centre of mass, bounding box) of every surface."""
    out = []
    for d, t in gmsh.model.getEntities(2):
        out.append((t, np.array(gmsh.model.occ.getCenterOfMass(d, t)), np.array(gmsh.model.getBoundingBox(d, t))))
    return out


def _refine_near(curves, size_min, size_max, dist_min, dist_max):
    f = gmsh.model.mesh.field
    d = f.add("Distance")
    f.setNumbers(d, "CurvesList", curves)
    f.setNumber(d, "Sampling", 200)
    th = f.add("Threshold")
    f.setNumber(th, "InField", d)
    f.setNumber(th, "SizeMin", size_min)
    f.setNumber(th, "SizeMax", size_max)
    f.setNumber(th, "DistMin", dist_min)
    f.setNumber(th, "DistMax", dist_max)
    f.setAsBackgroundMesh(th)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)


def microstrip_board(strips, x_len, y_len, h, eps_r, air_h, h_max, h_strip, ports=(), walls="pec",
                     verbose=False):
    """Planar microstrip circuit in a box.

    strips: list of rectangles (x0, x1, y0, y1) on the substrate top (z = h), merged into one metal sheet.
    Board: x in [0, x_len], y in [0, y_len], ground (PEC) at z = 0, substrate 0..h, air h..h+air_h.
    ports: list of (name, side) with side in {"x0", "x1", "y0", "y1"}: that whole box face (substrate + air) is a
    wave-port face. Other side faces and the top: `walls` ("pec" or "abc").
    Mesh size: h_strip near the strip edges, growing to h_max."""
    with gmsh_session(verbose=verbose):
        occ = gmsh.model.occ
        sub = occ.addBox(0, 0, 0, x_len, y_len, h)
        air = occ.addBox(0, 0, h, x_len, y_len, air_h)
        rects = [occ.addRectangle(x0, y0, h, x1 - x0, y1 - y0) for x0, x1, y0, y1 in strips]
        if len(rects) > 1:
            fused, _ = occ.fuse([(2, rects[0])], [(2, r) for r in rects[1:]])
        else:
            fused = [(2, rects[0])]
        occ.fragment([(3, sub), (3, air)], fused)
        occ.synchronize()
        vols = gmsh.model.getEntities(3)
        zc = {t: occ.getCenterOfMass(3, t)[2] for _, t in vols}
        gmsh.model.addPhysicalGroup(3, [t for t in zc if zc[t] < h], name="sub")
        gmsh.model.addPhysicalGroup(3, [t for t in zc if zc[t] > h], name="air")
        groups = {"pec": [], "abc": []}
        for name, _ in ports:
            groups[name] = []
        side_of = {"x0": (0, 0.0), "x1": (0, x_len), "y0": (1, 0.0), "y1": (1, y_len)}
        port_side = {s: n for n, s in ports}
        strip_faces = []
        for t, c, bb in _classify_faces():
            flat_z = abs(bb[5] - bb[2]) < TOL
            if flat_z and abs(c[2] - h) < TOL:
                # interface plane z = h: metal where inside a strip rectangle
                if any(x0 - TOL <= c[0] <= x1 + TOL and y0 - TOL <= c[1] <= y1 + TOL for x0, x1, y0, y1 in strips) \
                        and not _is_full_interface(bb, x_len, y_len):
                    groups["pec"].append(t)
                    strip_faces.append(t)
                continue
            if flat_z and abs(c[2]) < TOL:
                groups["pec"].append(t)
                continue
            if flat_z and abs(c[2] - (h + air_h)) < TOL:
                groups[walls].append(t)
                continue
            placed = False
            for s, (ax, val) in side_of.items():
                if abs(bb[ax] - val) < TOL and abs(bb[ax + 3] - val) < TOL:
                    groups[port_side.get(s, walls)].append(t)
                    placed = True
            if not placed:
                pass
        for n, ts in groups.items():
            if ts:
                gmsh.model.addPhysicalGroup(2, ts, name=n)
        curves = [c for t in strip_faces for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)]
        _refine_near(curves, h_strip, h_max, 0.5 * h, 8 * h)
        gmsh.model.mesh.generate(3)
        return mesh_from_gmsh({2: "sub", 1: "air"}, list(groups))


def _is_full_interface(bb, x_len, y_len):
    return bb[0] < TOL and bb[1] < TOL and abs(bb[3] - x_len) < TOL and abs(bb[4] - y_len) < TOL


def iris_filter(a, b, t, windows, lengths, feed, fillet=0.0, h_max=None, side0=0, verbose=False):
    """Rectangular-waveguide H-plane filter with full-height inductive irises attached alternately to the two side
    walls (x = 0 and x = a), propagation along z.

    windows: opening widths W_k of the irises (n_iris); lengths: resonator lengths between iris faces (n_iris - 1);
    t: iris thickness; feed: straight guide before the first and after the last iris. side0: wall of iris 0
    (0: x = 0, 1: x = a). fillet: radius of the milling-cutter rounding at the concave metal corners where an iris
    meets its wall (convex corners of the air channel), 0 = sharp.
    Face sets: "port1" (z = 0), "port2" (z = L), "wall" (every other boundary face: metal). Region tag 1 = air.
    Returns (mesh, z positions of the iris faces)."""
    with gmsh_session(verbose=verbose):
        occ = gmsh.model.occ
        L = 2 * feed + len(windows) * t + sum(lengths)
        box = occ.addBox(0, 0, 0, a, b, L)
        z = feed
        irises, faces_z = [], []
        for k, W in enumerate(windows):
            side = (side0 + k) % 2
            depth = a - W
            x0 = 0.0 if side == 0 else a - depth
            irises.append((3, occ.addBox(x0, -b, z, depth, 3 * b, t)))
            faces_z.append((z, z + t, side))
            z += t + (lengths[k] if k < len(lengths) else 0.0)
        air, _ = occ.cut([(3, box)], irises)
        occ.synchronize()
        vol = air[0][1]
        if fillet > 0:
            curves = []
            for _, c in gmsh.model.getBoundary([(3, vol)], combined=False, oriented=False, recursive=True):
                pass
            for d, c in gmsh.model.getEntities(1):
                bb = gmsh.model.getBoundingBox(1, c)
                if abs(bb[0] - bb[3]) > TOL or abs(bb[2] - bb[5]) > TOL or bb[4] - bb[1] < 0.5 * b:
                    continue                                            # only straight edges along y
                xe, ze = bb[0], bb[2]
                for z0, z1, side in faces_z:
                    xw = 0.0 if side == 0 else a
                    if abs(xe - xw) < TOL and (abs(ze - z0) < TOL or abs(ze - z1) < TOL):
                        curves.append(c)
            out = occ.fillet([vol], curves, [fillet])
            occ.synchronize()
            vol = out[0][1]
        gmsh.model.addPhysicalGroup(3, [vol], name="air")
        p1, p2, wall = [], [], []
        for d, t_ in gmsh.model.getBoundary([(3, vol)], oriented=False):
            bb = gmsh.model.getBoundingBox(2, t_)
            if bb[5] < TOL:
                p1.append(t_)
            elif bb[2] > L - TOL:
                p2.append(t_)
            else:
                wall.append(t_)
        for n, ts in (("port1", p1), ("port2", p2), ("wall", wall)):
            gmsh.model.addPhysicalGroup(2, ts, name=n)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max or a / 8)
        gmsh.model.mesh.generate(3)
        return mesh_from_gmsh({1: "air"}, ["port1", "port2", "wall"]), faces_z


def _yz_rect(x, y0, y1, z0, z1):
    occ = gmsh.model.occ
    p = [occ.addPoint(x, y0, z0), occ.addPoint(x, y1, z0), occ.addPoint(x, y1, z1), occ.addPoint(x, y0, z1)]
    lines = [occ.addLine(p[i], p[(i + 1) % 4]) for i in range(4)]
    return occ.addPlaneSurface([occ.addCurveLoop(lines)])


def planar_open(metal, x_len, y_half, d, air_h, pml, port_win, h_air, h_metal, h_sub=None, metal_dist=(0.5, 6.0),
                verbose=False):
    """Open planar structure on an infinite grounded substrate, fed by a microstrip wave port at the x = 0 edge.

    metal: list of rectangles (x0, x1, y0, y1) (union) minus `holes` given as ("hole", x0, x1, y0, y1) entries,
    on the substrate top z = d. Computational box: x in [0, x_len], |y| <= y_half, z in [0, d + air_h]; PML layers
    of thickness `pml` on the +x, +-y and +z sides (substrate and ground continue through the PML: infinite
    board). Ground (z = 0) is PEC everywhere. On the x = 0 face the port window |y| <= port_win[0],
    z <= port_win[1] is the wave port "port1"; the rest of the x = 0 face is a first-order ABC ("abc"), and so
    is the outer face of the PML ("pmlout", may be PEC instead).
    Region tags: 1 air, 2 substrate, 3 PML air, 4 PML substrate. Returns (mesh, pml_box) with
    pml_box = (x_len, y_half, d + air_h) the inner box limits used by the PML stretch."""
    with gmsh_session(verbose=verbose):
        occ = gmsh.model.occ
        X1, Y1, Z1 = x_len + pml, y_half + pml, d + air_h + pml
        big_sub = occ.addBox(0, -Y1, 0, X1, 2 * Y1, d)
        big_air = occ.addBox(0, -Y1, d, X1, 2 * Y1, Z1 - d)
        inner = occ.addBox(0, -y_half, 0, x_len, 2 * y_half, d + air_h)
        rects = [occ.addRectangle(r[0], r[2], d, r[1] - r[0], r[3] - r[2]) for r in metal if r[0] != "hole"]
        holes = [occ.addRectangle(r[1], r[3], d, r[2] - r[1], r[4] - r[3]) for r in metal if r[0] == "hole"]
        sheet = [(2, rects[0])]
        if len(rects) > 1:
            sheet, _ = occ.fuse(sheet, [(2, t) for t in rects[1:]])
        if holes:
            sheet, _ = occ.cut(sheet, [(2, t) for t in holes])
        win = _yz_rect(0.0, -port_win[0], port_win[0], 0.0, port_win[1])
        tools = [(3, inner)] + sheet + [(2, win)]
        _, omap = occ.fragment([(3, big_sub), (3, big_air)], tools)
        occ.synchronize()
        sheet_out = {t for k in range(len(sheet)) for dd, t in omap[2 + 1 + k] if dd == 2}
        sub_in, sub_pml, air_in, air_pml = [], [], [], []
        for _, t in gmsh.model.getEntities(3):
            bb = gmsh.model.getBoundingBox(3, t)
            inside = bb[3] < x_len + TOL and bb[1] > -y_half - TOL and bb[4] < y_half + TOL and bb[5] < d + air_h + TOL
            sub = bb[5] < d + TOL
            (sub_in if sub and inside else sub_pml if sub else air_in if inside else air_pml).append(t)
        for n, ts in (("sub", sub_in), ("subpml", sub_pml), ("air", air_in), ("airpml", air_pml)):
            gmsh.model.addPhysicalGroup(3, ts, name=n)
        groups = {"pec": [], "port1": [], "abc": [], "pmlout": []}
        metal_faces = []
        for _, t in gmsh.model.getEntities(2):
            bb = gmsh.model.getBoundingBox(2, t)
            c = occ.getCenterOfMass(2, t)
            if bb[5] - bb[2] < TOL and abs(c[2]) < TOL:
                groups["pec"].append(t)                                         # ground
            elif t in sheet_out:
                groups["pec"].append(t)
                metal_faces.append(t)
            elif bb[3] - bb[0] < TOL and abs(c[0]) < TOL:
                inwin = abs(c[1]) < port_win[0] and c[2] < port_win[1]
                groups["port1" if inwin else "abc"].append(t)
            elif (bb[3] - bb[0] < TOL and abs(c[0] - X1) < TOL) or (bb[4] - bb[1] < TOL and abs(abs(c[1]) - Y1) < TOL) \
                    or (bb[5] - bb[2] < TOL and abs(c[2] - Z1) < TOL):
                groups["pmlout"].append(t)
        for n, ts in groups.items():
            if ts:
                gmsh.model.addPhysicalGroup(2, ts, name=n)
        curves = [c for t in metal_faces for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)]
        _refine_near(curves, h_metal, h_air, metal_dist[0] * d, metal_dist[1] * d)
        if h_sub:
            gmsh.option.setNumber("Mesh.MeshSizeMax", h_air)
        gmsh.model.mesh.generate(3)
        mesh = mesh_from_gmsh({2: "sub", 4: "subpml", 1: "air", 3: "airpml"}, list(groups))
    return mesh, (x_len, y_half, d + air_h)


def _in_rect(c, r):
    return r[0] - TOL <= c[0] <= r[1] + TOL and r[2] - TOL <= c[1] <= r[3] + TOL


def pml_stretch(box, thickness, smax):
    """Uniaxial PML stretch s_i = 1 - j smax (dist_i / thickness)^2 beyond the inner box (x_len, y_half, z_top):
    +x, +-y, +z directions; returns callable(centroids) -> (T, 3) complex."""
    xl, yh, zt = box

    def f(xc):
        s = np.ones((len(xc), 3), complex)
        dx = np.clip((xc[:, 0] - xl) / thickness, 0, 1)
        dy = np.clip((np.abs(xc[:, 1]) - yh) / thickness, 0, 1)
        dz = np.clip((xc[:, 2] - zt) / thickness, 0, 1)
        s[:, 0] -= 1j * smax * dx ** 2
        s[:, 1] -= 1j * smax * dy ** 2
        s[:, 2] -= 1j * smax * dz ** 2
        return s
    return f


def planar_box(metal, xr, yr, d, air_h, pml, pml_sides, ports, h_air, h_metal, metal_dist=(0.5, 6.0),
               verbose=False):
    """General open planar structure on a grounded substrate.

    metal: rectangles (x0, x1, y0, y1) (union) and ("hole", x0, x1, y0, y1) entries on z = d.
    Inner box xr = (x0, x1), yr = (y0, y1), z in [0, d + air_h]; PML layers of thickness `pml` on the sides in
    pml_sides (subset of "x0", "x1", "y0", "y1", "z1"; substrate and ground continue through the side PMLs).
    ports: list of (name, side, centre, half_width, height): a wave-port window on that side face of the inner
    box (side in "x0", "x1", "y0", "y1"; a side with a port must not have a PML), |t - centre| <= half_width,
    z <= height. The rest of a face carrying a port is "portwall" (the problem decides: PEC = connector flange, or
    ABC); other non-PML side faces are a first-order ABC ("abc"); the outer PML faces are "pmlout";
    the ground z = 0 and the metal are "pec". Region tags: 1 air, 2 substrate, 3 PML air, 4 PML substrate.
    Returns (mesh, (lo, hi)) with the inner-box corners for pml_stretch_box."""
    lo = np.array([xr[0], yr[0], 0.0])
    hi = np.array([xr[1], yr[1], d + air_h])
    out_lo = lo - pml * np.array(["x0" in pml_sides, "y0" in pml_sides, False])
    out_hi = hi + pml * np.array(["x1" in pml_sides, "y1" in pml_sides, "z1" in pml_sides])
    with gmsh_session(verbose=verbose):
        occ = gmsh.model.occ
        ext = out_hi - out_lo
        big_sub = occ.addBox(out_lo[0], out_lo[1], 0, ext[0], ext[1], d)
        big_air = occ.addBox(out_lo[0], out_lo[1], d, ext[0], ext[1], out_hi[2] - d)
        inner = occ.addBox(lo[0], lo[1], 0, hi[0] - lo[0], hi[1] - lo[1], hi[2])
        rects = [occ.addRectangle(r[0], r[2], d, r[1] - r[0], r[3] - r[2]) for r in metal if r[0] != "hole"]
        holes = [occ.addRectangle(r[1], r[3], d, r[2] - r[1], r[4] - r[3]) for r in metal if r[0] == "hole"]
        sheet = [(2, rects[0])]
        if len(rects) > 1:
            sheet, _ = occ.fuse(sheet, [(2, t) for t in rects[1:]])
        if holes:
            sheet, _ = occ.cut(sheet, [(2, t) for t in holes])
        wins = []
        for name, side, c, hw, ht in ports:
            ax = 0 if side[0] == "x" else 1
            val = lo[ax] if side[1] == "0" else hi[ax]
            if ax == 0:
                wins.append(_yz_rect(val, c - hw, c + hw, 0.0, ht))
            else:
                p = [occ.addPoint(c - hw, val, 0), occ.addPoint(c + hw, val, 0), occ.addPoint(c + hw, val, ht),
                     occ.addPoint(c - hw, val, ht)]
                ln = [occ.addLine(p[i], p[(i + 1) % 4]) for i in range(4)]
                wins.append(occ.addPlaneSurface([occ.addCurveLoop(ln)]))
        tools = [(3, inner)] + sheet + [(2, w) for w in wins]
        _, omap = occ.fragment([(3, big_sub), (3, big_air)], tools)
        occ.synchronize()
        sheet_out = {t for k in range(len(sheet)) for dd, t in omap[3 + k] if dd == 2}
        win_out = {t: ports[k][0] for k in range(len(wins)) for dd, t in omap[3 + len(sheet) + k] if dd == 2}
        groups = {"sub": [], "subpml": [], "air": [], "airpml": []}
        for _, t in gmsh.model.getEntities(3):
            bb = gmsh.model.getBoundingBox(3, t)
            inside = all(bb[i] > lo[i] - TOL and bb[3 + i] < hi[i] + TOL for i in range(3))
            sub = bb[5] < d + TOL
            groups[("sub" if sub else "air") + ("" if inside else "pml")].append(t)
        for n, ts in groups.items():
            if ts:
                gmsh.model.addPhysicalGroup(3, ts, name=n)
        fg = {"pec": [], "abc": [], "pmlout": [], "portwall": []}
        port_sides = {p[1] for p in ports}
        for name, *_ in ports:
            fg[name] = []
        metal_faces = []
        for _, t in gmsh.model.getEntities(2):
            bb = gmsh.model.getBoundingBox(2, t)
            if t in sheet_out:
                fg["pec"].append(t)
                metal_faces.append(t)
            elif t in win_out:
                fg[win_out[t]].append(t)
            elif bb[5] - bb[2] < TOL and bb[2] < TOL:
                fg["pec"].append(t)                                                    # ground
            else:
                for ax in range(3):
                    if bb[3 + ax] - bb[ax] < TOL:
                        v = bb[ax]
                        if abs(v - out_lo[ax]) < TOL and ax < 2 or abs(v - out_hi[ax]) < TOL:
                            side = "xyz"[ax] + ("0" if abs(v - out_lo[ax]) < TOL and ax < 2 else "1")
                            fg["pmlout" if side in pml_sides else "portwall" if side in port_sides else "abc"].append(t)
        for n, ts in fg.items():
            if ts:
                gmsh.model.addPhysicalGroup(2, ts, name=n)
        curves = [c for t in metal_faces for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)]
        _refine_near(curves, h_metal, h_air, metal_dist[0] * d, metal_dist[1] * d)
        gmsh.model.mesh.generate(3)
        names = {2: "sub", 1: "air"}
        if groups["subpml"]:
            names[4] = "subpml"
        if groups["airpml"]:
            names[3] = "airpml"
        mesh = mesh_from_gmsh(names, list(fg))
    return mesh, (lo, hi)


def pml_stretch_box(lo, hi, thickness, smax):
    """s_i = 1 - j smax (dist_i / thickness)^2 for the distance outside the inner box [lo, hi] along axis i."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)

    def f(xc):
        dist = np.maximum(lo[None] - xc, 0) + np.maximum(xc - hi[None], 0)
        return 1 - 1j * smax * np.clip(dist / thickness, 0, 1) ** 2
    return f
