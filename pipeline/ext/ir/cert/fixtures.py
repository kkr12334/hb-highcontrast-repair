"""Small two-level P1 fixtures with floating islands and type-0 components (independent of the project mesh code).

Unit square, coarse grid nc x nc cells, fine grid 2nc x 2nc, every square split by its '/' diagonal (nested red
refinement).  Dirichlet boundary; free fine nodes ordered coarse-first.  P = linear interpolation (0, 1/2, 1).
Coefficient: piecewise constant on fine triangles (background 1; contrast C on chosen sets).
"""
import numpy as np
import scipy.sparse as sp


def fine_mesh(nf):
    xs = np.arange(nf + 1)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    coords = np.stack([X.ravel(), Y.ravel()], 1).astype(float) / nf
    nid = lambda i, j: i * (nf + 1) + j
    tris = []
    for i in range(nf):
        for j in range(nf):
            a, b, c, d = nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)
            tris.append((a, b, c)); tris.append((a, c, d))           # '/' diagonal a-c
    return coords, np.array(tris), nid


def p1_stiffness(coords, tris, kappa):
    rows, cols, vals = [], [], []
    for e, (i, j, k) in enumerate(tris):
        x = coords[[i, j, k]]
        B = np.array([[x[1, 0] - x[0, 0], x[2, 0] - x[0, 0]], [x[1, 1] - x[0, 1], x[2, 1] - x[0, 1]]])
        area = 0.5 * abs(np.linalg.det(B))
        G = np.linalg.inv(B).T @ np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
        Ke = kappa[e] * area * (G.T @ G)
        for a, ia in enumerate((i, j, k)):
            for b, ib in enumerate((i, j, k)):
                rows.append(ia); cols.append(ib); vals.append(Ke[a, b])
    n = len(coords)
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n))


class TwoLevel:
    def __init__(self, nc=4):
        self.nc, self.nf = nc, 2 * nc
        self.coords, self.tris, self.nid = fine_mesh(self.nf)
        nf = self.nf
        ij = [(i, j) for i in range(nf + 1) for j in range(nf + 1)]
        interior = [n for n, (i, j) in enumerate(ij) if 0 < i < nf and 0 < j < nf]
        coarse = [n for n in interior if ij[n][0] % 2 == 0 and ij[n][1] % 2 == 0]
        new = [n for n in interior if not (ij[n][0] % 2 == 0 and ij[n][1] % 2 == 0)]
        self.order = np.array(coarse + new); self.nH = len(coarse); self.nF = len(self.order)
        self.loc = -np.ones(len(ij), int); self.loc[self.order] = np.arange(self.nF)
        self.ij = ij
        # interpolation from free coarse nodes to free fine nodes
        rows, cols, vals = [], [], []
        cpos = {n: k for k, n in enumerate(coarse)}
        for k, n in enumerate(self.order):
            i, j = ij[n]
            if i % 2 == 0 and j % 2 == 0:
                rows.append(k); cols.append(cpos[n]); vals.append(1.0); continue
            if i % 2 == 1 and j % 2 == 0: par = [(i - 1, j), (i + 1, j)]
            elif i % 2 == 0 and j % 2 == 1: par = [(i, j - 1), (i, j + 1)]
            else: par = [(i - 1, j - 1), (i + 1, j + 1)]            # '/' diagonal midpoint
            for (pi, pj) in par:
                m = self.nid(pi, pj)
                if m in cpos: rows.append(k); cols.append(cpos[m]); vals.append(0.5)
        self.P = sp.csr_matrix((vals, (rows, cols)), shape=(self.nF, self.nH))

    def tri_cells(self, cells):
        """Fine triangles in fine cells (i, j) (both triangles of each cell)."""
        out = []
        for (i, j) in cells:
            e = 2 * (i * self.nf + j); out += [e, e + 1]
        return out

    def central_triangle(self, ci, cj):
        """Central (all-midpoint) fine triangle of the lower coarse triangle of coarse cell (ci, cj)."""
        i, j = 2 * ci + 1, 2 * cj                                      # fine cell [2ci+1, 2ci+2] x [2cj, 2cj+1]
        return [2 * (i * self.nf + j) + 1]

    def operator(self, kappa):
        A_all = p1_stiffness(self.coords, self.tris, kappa)
        return A_all[self.order][:, self.order].tocsr()

    def components(self, high_tris):
        """Vertex-connected components of the high triangles: list of (vertex node ids)."""
        ht = list(high_tris)
        parent = {e: e for e in ht}
        def f(x):
            while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
            return x
        byv = {}
        for e in ht:
            for v in self.tris[e]: byv.setdefault(v, []).append(e)
        for v, es in byv.items():
            for e in es[1:]: parent[f(e)] = f(es[0])
        comps = {}
        for e in ht: comps.setdefault(f(e), set()).update(self.tris[e].tolist())
        return [np.array(sorted(c)) for c in comps.values()]

    def groups(self, high_tris):
        """Coarse groups (floating islands with coarse vertices) and fine groups (type-0 components)."""
        cg, fg = [], []
        nf = self.nf
        for verts in self.components(high_tris):
            ijs = [self.ij[v] for v in verts]
            if any(i in (0, nf) or j in (0, nf) for i, j in ijs): continue          # anchored
            loc = self.loc[verts]
            cpos = loc[loc < self.nH]
            if len(cpos): cg.append(dict(coarse=cpos, chi=loc))
            else: fg.append(dict(detail=loc - self.nH))
        return cg, fg


def jacobi_corrected(T, A, k=3, omega=0.6):
    """J = P - E X F with X = k damped-Jacobi steps for A_ff (dense float result; generic entries)."""
    nH = T.nH
    B = A[nH:, nH:].toarray(); F = (A @ T.P)[nH:].toarray()
    Dinv = 1.0 / np.diag(B)
    Z = np.zeros_like(F)
    for _ in range(k):
        Z = Z + omega * Dinv[:, None] * (F - B @ Z)
    J = T.P.toarray().copy(); J[nH:] -= Z
    return J
