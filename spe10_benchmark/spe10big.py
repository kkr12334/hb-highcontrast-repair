"""Refined meshes for the large SPE10 run (Paper 2, Section 10): each SPE10 cell of the 58 x 218 window is cut into
r x r fine cells, and the coarse mesh has cells of 2 x 2 fine cells (H = 2h), as in spe10lib for r = 1.

Fine node (i, j), i = 0..58 r, j = 0..218 r, sits at (20 i, 10 j) in units of ft / r. The P1 stiffness matrices do not
depend on that scale, so the stored matrices are those of the physical mesh. Each fine cell is split along its
(i, j)-(i+1, j+1) diagonal, as in spe10lib. Gamma_D is j = 0 and j = 218 r; the sides are no-flow. Free nodes are
ordered coarse first. For odd r the SPE10 cell boundaries at odd multiples of r lie off the coarse grid lines, so half
of the jumps are not aligned with T_H (for even r all are, and d = 0).

The Mesh class has the attributes and methods that spe10lib.counts and spe10lib.detail_blocks use, so those frozen
functions are applied unchanged. With r = 1 it reproduces spe10lib.Mesh exactly (checked by 07_large_counts.py).
"""
import numpy as np
import scipy.sparse as sp

import spe10lib as S


class Mesh:
    def __init__(self, r):
        self.r = r
        MX, MY = S.MX * r, S.MY * r
        self.Mx, self.My = MX, MY
        self.Nx, self.Ny = MX // 2, MY // 2
        nid = lambda i, j: i * (MY + 1) + j                            # noqa: E731
        self.nid = nid
        I = np.repeat(np.arange(MX + 1), MY + 1); J = np.tile(np.arange(MY + 1), MX + 1)
        self.IJ = np.stack([I, J], 1)
        self.xy = np.stack([S.DX * I, S.DY * J], 1).astype(np.int64)   # in units of ft / r
        self.n = (MX + 1) * (MY + 1)
        a = np.repeat(np.arange(MX), MY); b = np.tile(np.arange(MY), MX)
        t0 = np.stack([nid(a, b), nid(a + 1, b), nid(a + 1, b + 1)], 1)
        t1 = np.stack([nid(a, b), nid(a + 1, b + 1), nid(a, b + 1)], 1)
        self.tris = np.empty((2 * MX * MY, 3), np.int64); self.tris[0::2] = t0; self.tris[1::2] = t1
        self.tcell = np.repeat(np.stack([a, b], 1), 2, axis=0)          # fine cell of each triangle
        self.scell = self.tcell // r                                    # SPE10 cell of each triangle
        self.dir = (J == 0) | (J == MY)
        self.coarse = (I % 2 == 0) & (J % 2 == 0)
        self.free = ~self.dir
        self.cidx = np.where(self.coarse & self.free)[0]
        self.fidx = np.where(~self.coarse & self.free)[0]
        self.order = np.concatenate([self.cidx, self.fidx])
        self.nc, self.nw = len(self.cidx), len(self.fidx)
        self.pos = -np.ones(self.n, dtype=np.int64); self.pos[self.order] = np.arange(len(self.order))
        s3 = self.IJ[self.tris].sum(1)
        Ic, Jc = self.tcell[:, 0] // 2, self.tcell[:, 1] // 2
        half = np.where(s3[:, 0] - 6 * Ic >= s3[:, 1] - 6 * Jc, 0, 1)
        self.ctri = 2 * (Ic * self.Ny + Jc) + half
        self.P = self._prolong()
        self._check()

    def coarse_tris(self):
        c = np.arange(2 * self.Nx * self.Ny); sq, half = c // 2, c % 2
        Ic, Jc = sq // self.Ny, sq % self.Ny; i, j = 2 * Ic, 2 * Jc; nid = self.nid
        v0 = nid(i, j); v2 = nid(i + 2, j + 2)
        v1 = np.where(half == 0, nid(i + 2, j), v2)
        v2 = np.where(half == 0, v2, nid(i, j + 2))
        return np.stack([v0, v1, v2], 1).astype(np.int64)

    def coarse_tri_vertices(self, ct):
        return self.coarse_tris()[int(ct)].tolist()

    def _prolong(self):
        col = -np.ones(self.n, np.int64); col[self.cidx] = np.arange(self.nc)
        g = self.order; i, j = self.IJ[g, 0], self.IJ[g, 1]; row = self.pos[g]
        ie, je = i % 2 == 0, j % 2 == 0
        rows, cols, vals = [], [], []
        s = ie & je
        rows.append(row[s]); cols.append(col[g[s]]); vals.append(np.ones(s.sum()))
        for sel, (di, dj) in (((~ie) & je, (1, 0)), (ie & (~je), (0, 1)), ((~ie) & (~je), (1, 1))):
            for sgn in (-1, 1):
                h = self.nid(i[sel] + sgn * di, j[sel] + sgn * dj); c = col[h]; ok = c >= 0
                rows.append(row[sel][ok]); cols.append(c[ok]); vals.append(np.full(ok.sum(), 0.5))
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(self.order), self.nc))

    def _check(self):
        assert self.nc == (self.Nx + 1) * (self.Ny - 1)
        assert self.nc + self.nw == (self.Mx + 1) * (self.My - 1)
        assert np.all(np.bincount(self.ctri, minlength=2 * self.Nx * self.Ny) == 4)
        # nesting: every fine vertex lies in the closed coarse triangle (exact integer barycentric test, vectorized)
        c = self.IJ[self.coarse_tris()[self.ctri]]
        e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        for v in range(3):
            rr = self.IJ[self.tris[:, v]] - c[:, 0]
            l1 = rr[:, 0] * e2[:, 1] - rr[:, 1] * e2[:, 0]; l2 = e1[:, 0] * rr[:, 1] - e1[:, 1] * rr[:, 0]
            assert np.all(l1 * det >= 0) and np.all(l2 * det >= 0) and np.all((l1 + l2) * np.sign(det) <= np.abs(det))
        # every SPE10 cell holds at least one coarse vertex in its closure's interior or boundary, so no fine high
        # component can avoid the coarse grid (no type-0 components)
        cv = self.coarse[self.tris].any(1)
        hit = np.zeros((S.MX, S.MY), bool); np.logical_or.at(hit, (self.scell[:, 0], self.scell[:, 1]), cv)
        assert hit.all()

    def stiffness(self, w):
        """Float stiffness of the per-triangle weight w (0/1) on the free nodes, coarse first (as spe10lib)."""
        X = self.xy[self.tris]
        ex = np.stack([X[:, 2, 0] - X[:, 1, 0], X[:, 0, 0] - X[:, 2, 0], X[:, 1, 0] - X[:, 0, 0]], 1)
        ey = np.stack([X[:, 2, 1] - X[:, 1, 1], X[:, 0, 1] - X[:, 2, 1], X[:, 1, 1] - X[:, 0, 1]], 1)
        det = (X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1])
        K = (ex[:, :, None] * ex[:, None, :] + ey[:, :, None] * ey[:, None, :]) / (2 * np.abs(det))[:, None, None]
        K = K * np.asarray(w, float)[:, None, None]
        r = np.repeat(self.tris, 3, axis=1).ravel(); c = np.tile(self.tris, (1, 3)).ravel()
        A = sp.csr_matrix((K.ravel(), (r, c)), shape=(self.n, self.n))
        o = self.order
        A = A[o][:, o].tocsr(); A.eliminate_zeros()
        return A


def high_triangles(m, Kwin, tau):
    """Omega_hi = SPE10 cells with K_x >= tau; every fine triangle of such a cell."""
    hc = Kwin >= tau
    return hc[m.scell[:, 0], m.scell[:, 1]]


# ------------------------------------------------------------------------------------------------ estimate
def _cholmod(Msp):
    """Sparse Cholesky of an SPD scipy matrix through CHOLMOD (cvxopt); returns a solve function."""
    from cvxopt import spmatrix, matrix, cholmod
    M = sp.tril(sp.csc_matrix(Msp)).tocoo()
    Mc = spmatrix(M.data.tolist(), M.row.tolist(), M.col.tolist(), Msp.shape)
    F = cholmod.symbolic(Mc, uplo='L'); cholmod.numeric(Mc, F)

    def solve(b):
        x = matrix(np.ascontiguousarray(b, dtype=float)); cholmod.solve(F, x); return np.array(x).ravel()
    return solve


def gamma2_lanczos(A, JH, nH, tol=1e-10, maxiter=5000):
    """gt^2(J) = 1 - 1/mu, mu = lambda_max(J^T A J, S), S the Schur complement of A onto the coarse nodes; the same
    pencil and eigsh call as jh.gamma2_implicit, with CHOLMOD factors of A and A_ww in place of SuperLU (memory).
    JH is a jh.ImplicitJH. Returns gt^2, mu, the relative residual of the Ritz pair and the operator counts."""
    import scipy.sparse.linalg as spla
    A = sp.csr_matrix(A); n = A.shape[0]
    Acc = A[:nH, :nH].tocsr(); Afc = A[nH:, :nH].tocsr(); Acf = Afc.T.tocsr()
    sA = _cholmod(A); sF = _cholmod(A[nH:, nH:])
    cnt = dict(K=0, S=0, Sinv=0)

    def Kmv(x):
        cnt['K'] += 1; return JH.applyT(A @ JH.apply(x))

    def Smv(x):
        cnt['S'] += 1; return Acc @ x - Acf @ sF(Afc @ x)

    def Sinv(x):
        cnt['Sinv'] += 1; z = np.zeros(n); z[:nH] = x; return sA(z)[:nH]
    Kop = spla.LinearOperator((nH, nH), matvec=Kmv, dtype=float)
    Sop = spla.LinearOperator((nH, nH), matvec=Smv, dtype=float)
    Siop = spla.LinearOperator((nH, nH), matvec=Sinv, dtype=float)
    mu, V = spla.eigsh(Kop, k=1, M=Sop, Minv=Siop, which='LA', tol=tol, maxiter=maxiter)
    mu = float(mu[0]); v = V[:, 0]
    Kv, Sv = Kmv(v), Smv(v)
    res = float(np.linalg.norm(Kv - mu * Sv) / (abs(mu) * np.linalg.norm(Sv)))
    return dict(gt2=1.0 - 1.0 / mu, mu=mu, ritz_residual_rel=res, ops=cnt)
