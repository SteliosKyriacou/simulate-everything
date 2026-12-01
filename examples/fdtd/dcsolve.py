"""DC conduction solve between two electrodes (insulation constraint of the capacitor optimisation; taken from
an inductor study outside this repository, where its gradient matched finite differences to 1e-10; it is not
covered by proofs/FDTD.lean)."""
import numpy as np
import torch


def dc_conductance(sig_design, sig_pad, pad_cells, h):
    """DC conductance [S] between pad 1 (1 V) and pad 2 (0 V) through the design box (cell conductivities
    sig_design [S/m], torch, shape (nx, ny, nz)); outside the box is insulating. Pads are columns of cells at
    x = -1 and x = nx: pad_cells = list of (j, k) per pad face. Face conductance = harmonic mean of the two
    cells times h (cubic cells). Returns G as a torch scalar whose gradient w.r.t. sig_design is exact:
    G = sum_f g_f (phi_i - phi_j)^2 at the solution phi (Dirichlet energy, Thomson's principle), so
    dG/dg_f = (phi_i - phi_j)^2 and phi needs no differentiation."""
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla
    nx, ny, nz = sig_design.shape
    s = sig_design
    # extended grid with the pad columns: x index 0 = pad-1 column, nx+1 = pad-2 column
    ext = torch.cat([torch.zeros((1, ny, nz), dtype=s.dtype, device=s.device), s,
                     torch.zeros((1, ny, nz), dtype=s.dtype, device=s.device)], 0)
    padmask = torch.zeros((nx + 2, ny, nz), dtype=torch.bool, device=s.device)
    for (j, k) in pad_cells:
        padmask[0, j, k] = True
        padmask[nx + 1, j, k] = True
    ext = torch.where(padmask, torch.full_like(ext, sig_pad), ext)
    inside = padmask.clone()
    inside[1:nx + 1] = True
    # face conductances (harmonic mean) along each axis, only between cells that are both 'inside'
    faces = []
    for d in range(3):
        a = ext.narrow(d, 0, ext.shape[d] - 1)
        b = ext.narrow(d, 1, ext.shape[d] - 1)
        ok = inside.narrow(d, 0, ext.shape[d] - 1) & inside.narrow(d, 1, ext.shape[d] - 1)
        g = torch.where(ok, harmonic_face(a, b, h), torch.zeros_like(a))
        faces.append(g)
    # linear solve for phi (no autograd): unknowns = inside cells that are not pads
    shp = ext.shape
    N = int(np.prod(shp))
    idx = np.arange(N).reshape(shp)
    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    gf_np = []
    for d in range(3):
        g = faces[d].detach().cpu().numpy()
        i0 = idx.take(range(0, shp[d] - 1), axis=d).ravel()
        i1 = idx.take(range(1, shp[d]), axis=d).ravel()
        gv = g.ravel()
        m = gv > 0
        i0, i1, gv = i0[m], i1[m], gv[m]
        gf_np.append((i0, i1, gv))
        rows += [i0, i1]
        cols += [i1, i0]
        vals += [-gv, -gv]
        np.add.at(diag, i0, gv)
        np.add.at(diag, i1, gv)
    A = sps.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
    A = A + sps.diags(diag)
    pm = padmask.cpu().numpy().ravel()
    phi = np.zeros(N)
    phi[pm & (idx.ravel() < ny * nz)] = 1.0                          # pad-1 column (x = 0) at 1 V
    free = inside.cpu().numpy().ravel() & ~pm & (diag > 0)
    fi = np.where(free)[0]
    rhs = -(A[fi][:, ~free] @ phi[~free])
    lu = spla.splu(A[fi][:, fi].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                   options=dict(SymmetricMode=True))                    # SPD: symmetric ordering, ~3x faster
    phi[fi] = lu.solve(rhs)
    phit = torch.as_tensor(phi.reshape(shp), dtype=s.dtype, device=s.device)
    return dirichlet_energy(faces, [phit.narrow(d, 1, shp[d] - 1) - phit.narrow(d, 0, shp[d] - 1)
                                    for d in range(3)])


def harmonic_face(a, b, h):
    """Face conductance between two cubic cells of conductivity a, b: series connection of two half cells,
    2 a b/(a + b) * h (tiny guard against 0/0 between two insulating cells)."""
    return 2 * a * b / (a + b + 1e-300) * h


def dirichlet_energy(faces, dphis):
    """sum_f g_f (phi_i - phi_j)^2 over the three face families (= DC conductance at the solution)."""
    G = torch.zeros((), dtype=faces[0].dtype, device=faces[0].device)
    for g, dp in zip(faces, dphis):
        G = G + (g * dp * dp).sum()
    return G
