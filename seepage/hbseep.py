"""Library for the seepage-inspired benchmark (Paper 2, NLAA rewrite, 1 Dec 2026).

Adapted from OA_NO/.../routeA_feasibility_2026-11-30/hbcbs.py (unit square, Dirichlet on the
whole boundary). Generalised here to
  * a rectangle [0, Lx] x [0, Ly] with Nx x Ny coarse squares (H = Lx/Nx = Ly/Ny),
  * a partial Dirichlet boundary Gamma_D given as a node mask (the rest is natural/no-flow),
  * free nodes ordered coarse-first, so P = [I; P_f] and E = [0; I],
  * the component-harmonic map J_H = P - E pinv(G_ww) (E^T G P).

Mesh: coarse squares split along the (i,j)-(i+1,j+1) diagonal; the fine mesh is the red
refinement (H = 2h), i.e. the 2Nx x 2Ny mesh with the same diagonal. P1 elements.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla


class RectMesh:
    def __init__(self, Lx, Ly, Nx, Ny, dirichlet_fn):
        """dirichlet_fn(i, j, Mx, My) -> bool, on fine node indices; must describe a union of
        coarse boundary edges (checked)."""
        assert abs(Lx / Nx - Ly / Ny) < 1e-14, "square coarse cells expected"
        self.Lx, self.Ly, self.Nx, self.Ny = Lx, Ly, Nx, Ny
        self.H = Lx / Nx
        self.h = self.H / 2
        Mx, My = 2 * Nx, 2 * Ny
        self.Mx, self.My = Mx, My
        self.nid = lambda i, j: i * (My + 1) + j
        I = np.repeat(np.arange(Mx + 1), My + 1)
        J = np.tile(np.arange(My + 1), Mx + 1)
        self.IJ = np.stack([I, J], 1)
        self.xy = np.stack([I * self.h, J * self.h], 1)
        self.n = (Mx + 1) * (My + 1)
        # fine triangles; t = 2*(a*My + b) + s, s = 0: (a,b)(a+1,b)(a+1,b+1), s = 1: (a,b)(a+1,b+1)(a,b+1)
        nid = self.nid
        tris, cell = [], []
        for a in range(Mx):
            for b in range(My):
                tris.append((nid(a, b), nid(a + 1, b), nid(a + 1, b + 1))); cell.append((a, b, 0))
                tris.append((nid(a, b), nid(a + 1, b + 1), nid(a, b + 1))); cell.append((a, b, 1))
        self.tris = np.array(tris)
        self.cell = np.array(cell)
        self.cent = self.xy[self.tris].mean(axis=1)
        self.bnd = (I == 0) | (I == Mx) | (J == 0) | (J == My)
        self.dir = np.array([bool(dirichlet_fn(i, j, Mx, My)) for i, j in zip(I, J)])
        assert not np.any(self.dir & ~self.bnd), "Dirichlet nodes must be on the boundary"
        self.coarse = (I % 2 == 0) & (J % 2 == 0)
        self.free = ~self.dir
        self.cidx = np.where(self.coarse & self.free)[0]   # free coarse nodes
        self.fidx = np.where(~self.coarse & self.free)[0]  # free detail nodes
        self.order = np.concatenate([self.cidx, self.fidx])  # free nodes, coarse first
        self.nc, self.nw = len(self.cidx), len(self.fidx)
        self.pos = -np.ones(self.n, dtype=int)
        self.pos[self.order] = np.arange(len(self.order))
        self._check_dirichlet_is_union_of_coarse_edges()
        self._grads()
        self.ctri = self._coarse_tri_of_fine()
        self._check_nesting()
        self.P = self._prolong()

    # ---- geometry helpers -------------------------------------------------------------
    def coarse_tri_vertices(self, ct):
        sq, half = divmod(int(ct), 2)
        Ic, Jc = divmod(sq, self.Ny)
        i, j = 2 * Ic, 2 * Jc
        nid = self.nid
        if half == 0:
            return [nid(i, j), nid(i + 2, j), nid(i + 2, j + 2)]
        return [nid(i, j), nid(i + 2, j + 2), nid(i, j + 2)]

    def _check_dirichlet_is_union_of_coarse_edges(self):
        # every Dirichlet detail node on the boundary must have both coarse neighbours along
        # the boundary in Gamma_D; every Dirichlet coarse node must have a Dirichlet neighbour
        for g in np.where(self.dir)[0]:
            i, j = self.IJ[g]
            if self.coarse[g]:
                nb = []
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = i + di, j + dj
                    if 0 <= a <= self.Mx and 0 <= b <= self.My and self.bnd[self.nid(a, b)]:
                        nb.append(self.dir[self.nid(a, b)])
                assert any(nb), "isolated Dirichlet coarse node"
            else:
                if i % 2 == 1:
                    ends = [(i - 1, j), (i + 1, j)]
                else:
                    ends = [(i, j - 1), (i, j + 1)]
                assert all(self.dir[self.nid(a, b)] for a, b in ends), \
                    "Gamma_D must be a union of coarse edges"

    def _grads(self):
        X = self.xy[self.tris]
        d1 = X[:, 1] - X[:, 0]
        d2 = X[:, 2] - X[:, 0]
        area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        assert np.all(area > 0)
        self.area = area
        G = np.zeros((len(self.tris), 3, 2))
        for k in range(3):
            a = X[:, (k + 1) % 3]
            b = X[:, (k + 2) % 3]
            e = b - a
            G[:, k, 0] = e[:, 1]
            G[:, k, 1] = -e[:, 0]
        G /= (2 * area)[:, None, None]
        self.G = G

    def _coarse_tri_of_fine(self):
        out = np.empty(len(self.tris), dtype=int)
        for t, c in enumerate(self.cent):
            x, y = c / self.H
            Ic, Jc = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - Ic, y - Jc
            half = 0 if fx >= fy else 1
            out[t] = 2 * (Ic * self.Ny + Jc) + half
        return out

    def _check_nesting(self):
        cnt = np.bincount(self.ctri, minlength=2 * self.Nx * self.Ny)
        assert np.all(cnt == 4), "red refinement: 4 fine triangles per coarse triangle"
        for t in range(len(self.tris)):
            cv = self.xy[self.coarse_tri_vertices(self.ctri[t])]
            # barycentric coordinates of the fine vertices in the coarse triangle must be >= 0
            T = np.array([cv[1] - cv[0], cv[2] - cv[0]]).T
            for v in self.tris[t]:
                lam = np.linalg.solve(T, self.xy[v] - cv[0])
                assert lam.min() > -1e-12 and lam.sum() < 1 + 1e-12

    def _prolong(self):
        """Standard prolongation, rows = free nodes (coarse first), cols = free coarse nodes."""
        col = {int(g): k for k, g in enumerate(self.cidx)}
        rows, cols, vals = [], [], []
        for g in self.order:
            i, j = self.IJ[g]
            if i % 2 == 0 and j % 2 == 0:
                ends, w = [(i, j)], [1.0]
            elif i % 2 == 1 and j % 2 == 0:
                ends, w = [(i - 1, j), (i + 1, j)], [.5, .5]
            elif i % 2 == 0 and j % 2 == 1:
                ends, w = [(i, j - 1), (i, j + 1)], [.5, .5]
            else:
                ends, w = [(i - 1, j - 1), (i + 1, j + 1)], [.5, .5]
            for (a, b), ww in zip(ends, w):
                hh = self.nid(a, b)
                if hh in col:  # Dirichlet coarse values are zero
                    rows.append(self.pos[g]); cols.append(col[hh]); vals.append(ww)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(self.order), self.nc))

    def stiffness(self, kappa):
        """Stiffness matrix with per-triangle coefficient kappa, on free nodes (coarse first)."""
        T = self.tris
        K = np.einsum('tka,tla->tkl', self.G, self.G) * (self.area * kappa)[:, None, None]
        r = np.repeat(T, 3, axis=1).ravel()
        c = np.tile(T, (1, 3)).ravel()
        A = sp.csr_matrix((K.ravel(), (r, c)), shape=(self.n, self.n))
        o = self.order
        return A[o][:, o].tocsc()


# ---- combinatorics ---------------------------------------------------------------------
def _union_find_components(items, verts_of):
    parent = {t: t for t in items}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    byv = {}
    for t in items:
        for v in verts_of(t):
            byv.setdefault(int(v), []).append(t)
    for v, ts in byv.items():
        for t in ts[1:]:
            ra, rb = find(ts[0]), find(t)
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for t in items:
        groups.setdefault(find(t), []).append(t)
    return [sorted(g) for g in groups.values()]


def counts(mesh, high):
    """Combinatorial counts of Lemma B. high: bool per fine triangle (True = in Omega_hi)."""
    high = np.asarray(high, bool)
    ht = [int(t) for t in np.where(high)[0]]
    fine_hi_vertices = set(mesh.tris[high].ravel().tolist())
    hi_ct = sorted(set(mesh.ctri[high].tolist()))
    coarse_hi_vertices = set()
    for ct in hi_ct:
        coarse_hi_vertices.update(mesh.coarse_tri_vertices(ct))
    cset = set(mesh.cidx.tolist())
    Z = [int(z) for z in mesh.cidx if z in coarse_hi_vertices and z not in fine_hi_vertices]
    # fine components
    fcomps = []
    for ts in _union_find_components(ht, lambda t: mesh.tris[t]):
        vs = set(mesh.tris[ts].ravel().tolist())
        anchored = any(mesh.dir[v] for v in vs)
        ncoarse_free = sum(1 for v in vs if v in cset)
        ncoarse_all = sum(1 for v in vs if mesh.coarse[v])
        if anchored:
            kind = "anchored"
        elif ncoarse_free > 0:
            kind = "floating_coarse_visible"   # counted in n_f
        else:
            kind = "type0"
        fcomps.append(dict(n_triangles=len(ts), n_vertices=len(vs), anchored=bool(anchored),
                           n_free_coarse_nodes=int(ncoarse_free),
                           n_coarse_nodes_incl_dirichlet=int(ncoarse_all),
                           n_dirichlet_vertices=int(sum(1 for v in vs if mesh.dir[v])),
                           kind=kind, triangles=[int(t) for t in ts]))
    n_f = sum(1 for c in fcomps if c["kind"] == "floating_coarse_visible")
    n_type0 = sum(1 for c in fcomps if c["kind"] == "type0")
    # coarse components
    ccomps = []
    for cs in _union_find_components(hi_ct, mesh.coarse_tri_vertices):
        vs = set(v for c in cs for v in mesh.coarse_tri_vertices(c))
        ccomps.append(dict(n_coarse_triangles=len(cs), anchored=bool(any(mesh.dir[v] for v in vs))))
    n_c = sum(1 for c in ccomps if not c["anchored"])
    dimX = sum(1 for z in mesh.cidx if z not in fine_hi_vertices) + n_f
    dimY = sum(1 for z in mesh.cidx if z not in coarse_hi_vertices) + n_c
    d = len(Z) + n_f - n_c
    assert d == dimX - dimY
    # free detail nodes in no high triangle (zero rows of G_ww)
    n_detail_not_high = int(sum(1 for w in mesh.fidx if w not in fine_hi_vertices))
    return dict(Z=Z, nZ=len(Z), n_f=n_f, n_c=n_c, d=d, dimX=dimX, dimY=dimY,
                n_type0=n_type0, fine_components=fcomps, coarse_components=ccomps,
                n_coarse_high_triangles=len(hi_ct), coarse_high_triangles=hi_ct,
                n_free_detail_not_in_high=n_detail_not_high,
                predicted_nullity_Gww=n_detail_not_high + n_type0)


# ---- linear algebra ----------------------------------------------------------------------
def schur(mesh, A):
    nc = mesh.nc
    Acc = A[:nc, :nc].toarray()
    Acf = A[:nc, nc:]
    Aff = A[nc:, nc:].tocsc()
    X = spla.splu(Aff).solve(Acf.T.toarray())
    S = Acc - Acf @ X
    return 0.5 * (S + S.T)


def pinv_sym(M, rtol=None):
    """Moore-Penrose pseudo-inverse of a symmetric PSD matrix via eigh, with the cut-off
    reported. Returns (pinv, nullity, cutoff, smallest kept eigenvalue)."""
    w, V = np.linalg.eigh(M)
    if rtol is None:
        rtol = M.shape[0] * np.finfo(float).eps
    cut = rtol * max(abs(w).max(), 1.0)
    keep = w > cut
    Mp = (V[:, keep] / w[keep]) @ V[:, keep].T
    return 0.5 * (Mp + Mp.T), int((~keep).sum()), float(cut), float(w[keep].min())


def harmonic_map(mesh, Gm):
    """J_H = P - E pinv(G_ww) (E^T G P). Gm: matrix of g on free nodes (coarse first)."""
    nc = mesh.nc
    P = mesh.P.toarray()
    Gd = Gm.toarray()
    Gww = Gd[nc:, nc:]
    Gwc = Gd[nc:, :nc]
    Gwp, nul, cut, wmin = pinv_sym(Gww)
    EtGP = Gd[nc:, :] @ P             # = G_wc + G_ww P_f
    J = P.copy()
    J[nc:, :] = P[nc:, :] - Gwp @ EtGP
    Jf = J[nc:, :]
    R = Gww @ Jf + Gwc
    info = dict(residual_max_abs=float(np.abs(R).max()),
                residual_fro=float(np.linalg.norm(R)),
                G_max_abs=float(np.abs(Gd).max()),
                Gww_nullity_numerical=nul, Gww_pinv_cutoff=cut,
                Gww_smallest_kept_eigenvalue=wmin,
                coarse_rows_identity_err=float(np.abs(J[:nc] - np.eye(nc)).max()))
    return J, info


def p_matrix(mesh, Gm):
    nc = mesh.nc
    Gd = Gm.toarray()
    Gwp, *_ = pinv_sym(Gd[nc:, nc:])
    p = Gd[:nc, :nc] - Gd[:nc, nc:] @ Gwp @ Gd[nc:, :nc]
    return 0.5 * (p + p.T)


def one_minus_gt2(S, A, J):
    B = J.T @ (A @ J)
    B = 0.5 * (B + B.T)
    w = sla.eigh(S, B, eigvals_only=True, subset_by_index=[0, 0])
    return float(w[0])


def gt2_direct(mesh, A, J):
    """Direct principal-angle formula: lambda_max of (J^T A E (E^T A E)^{-1} E^T A J, J^T A J)."""
    nc = mesh.nc
    AJ = A @ J
    B = J.T @ AJ
    B = 0.5 * (B + B.T)
    EAJ = AJ[nc:, :]
    Aff = A[nc:, nc:].tocsc()
    X = spla.splu(Aff).solve(EAJ)
    M = EAJ.T @ X
    M = 0.5 * (M + M.T)
    w = sla.eigh(M, B, eigvals_only=True)
    return float(w[-1])
