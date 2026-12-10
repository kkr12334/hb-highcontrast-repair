"""Structured-mesh confirmation (Paper 2, decision (b)): masks, R, J_H, J_*, CBS constants.

Mesh: hbcbs.Mesh(N) (byte-identical copy of the route-A file): unit square, Dirichlet on the whole boundary,
N x N coarse squares cut along one diagonal, red refinement (H = 2h), P1, coefficient 1 / C on fine triangles.
All quantities are binary64 estimates (not certificates).
"""
from collections import deque
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
from hbcbs import Mesh, components, repairs   # noqa: F401

# ------------------------------------------------------------------ mask families
def f1_mask(m, rng, p=0.7):
    """Route-A F1 (copied verbatim): random sub-triangles inside single coarse triangles on a sublattice."""
    N = m.N
    high = np.zeros(len(m.tris), bool)
    for I in range(1, N - 1):
        for J in range(1, N - 1):
            if I % 3 != 1 or J % 3 != 1 or rng.random() > p:
                continue
            ct = 2 * (I * N + J) + int(rng.integers(2))
            ts = np.where(m.ctri == ct)[0]
            while True:
                pick = rng.random(4) < 0.5
                if pick.any():
                    break
            high[ts[pick]] = True
    return high


def band(m, a, b, r):
    a, b = np.array(a), np.array(b)
    c = m.cent
    t = np.clip(((c - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    d = np.linalg.norm(c - (a + t[:, None] * (b - a)), axis=1)
    return d < r


def f2_mask(m, rng, kind):
    """F2': the route-A island / channel bands with random offsets and widths (fresh geometry per seed)."""
    dy0, dy1 = rng.uniform(-0.08, 0.08, 2); r = rng.uniform(0.05, 0.09)
    if kind == 'island':
        return band(m, (0.2, 0.3 + dy0), (0.8, 0.65 + dy1), r)
    return band(m, (0.0, 0.3 + dy0), (1.0, 0.62 + dy1), r)


def f3_mask(m, rng, q):
    return rng.random(len(m.tris)) < q


def _fine_tri_index(m):
    return {tuple(sorted(t.tolist())): k for k, t in enumerate(m.tris)}


def f4_mask(m, rng, k):
    """F4 corridor: k central children of consecutive coarse triangles along one coarse row (all-detail vertices,
    vertex-connected), anchored at its left end by one corner child that contains a coarse vertex. Position random."""
    N, nid = m.N, m.nid
    idx = _fine_tri_index(m)
    npairs = (k + 1) // 2
    I0 = int(rng.integers(1, max(2, N - 1 - npairs)))
    J0 = int(rng.integers(1, N - 1))
    tris = []
    # anchor: corner child of half-1 coarse triangle (I0,J0) at its coarse vertex (2I0, 2J0+2)
    tris.append((nid(2 * I0, 2 * J0 + 1), nid(2 * I0 + 1, 2 * J0 + 2), nid(2 * I0, 2 * J0 + 2)))
    I = I0; cnt = 0
    while cnt < k and I < N - 1:
        c1 = (nid(2 * I + 1, 2 * J0 + 1), nid(2 * I + 1, 2 * J0 + 2), nid(2 * I, 2 * J0 + 1))      # half-1 central
        c0 = (nid(2 * I + 1, 2 * J0), nid(2 * I + 2, 2 * J0 + 1), nid(2 * I + 1, 2 * J0 + 1))      # half-0 central
        for c in (c1, c0):
            if cnt < k:
                tris.append(c); cnt += 1
        I += 1
    high = np.zeros(len(m.tris), bool)
    for t in tris:
        high[idx[tuple(sorted(t))]] = True
    return high, cnt


# ------------------------------------------------------------------ structure: R, type-0
def structure(m, high):
    col = {g: k for k, g in enumerate(m.cidx)}
    R = 0; n_type0 = 0; n_anch = 0
    for ts, vs in components(m, high):
        anchors = [v for v in vs if (v in col) or m.bnd[v]]
        det = [v for v in vs if m.free[v] and not m.coarse[v]]
        if not anchors:
            n_type0 += 1; continue
        n_anch += 1
        adj = {}
        for t in ts:
            a, b, c = m.tris[t]
            for x, y in ((a, b), (b, c), (c, a)):
                adj.setdefault(x, set()).add(y); adj.setdefault(y, set()).add(x)
        dist = {a: 0 for a in anchors}; q = deque(anchors)
        while q:
            x = q.popleft()
            for y in adj.get(x, ()):
                if y not in dist:
                    dist[y] = dist[x] + 1; q.append(y)
        for v in det:
            R = max(R, dist[v])
    return dict(R=int(R), n_type0=int(n_type0), n_anchored_or_coarse=int(n_anch), n_high=int(high.sum()))


def r_class(R):
    return '<=2' if R <= 2 else '3-4' if R <= 4 else '5-6' if R <= 6 else '7-8' if R <= 8 else '>=9'


# ------------------------------------------------------------------ operators in coarse-first order
class Pair:
    def __init__(self, m, high):
        self.m = m
        fr = np.where(m.free)[0]; loc = {g: k for k, g in enumerate(fr)}
        c = np.array([loc[g] for g in m.cidx]); f = np.array([loc[g] for g in m.fidx])
        self.order = np.concatenate([c, f]); self.nH = len(c); self.loc = loc
        o = self.order
        self.Alo = sp.csr_matrix(m.stiffness(np.where(high, 0.0, 1.0))[o][:, o])
        self.G = sp.csr_matrix(m.stiffness(np.where(high, 1.0, 0.0))[o][:, o])
        self.Alo.eliminate_zeros(); self.G.eliminate_zeros()
        self.P = sp.csr_matrix(m.P[o])
        self.high = high

    def blocks(self):
        """Blocks of G_ww from element connectivity of high fine triangles; singular iff the element component has
        no free coarse vertex and no Dirichlet vertex."""
        m, nH, loc, o = self.m, self.nH, self.loc, self.order
        pos = np.empty(len(o), int); pos[o] = np.arange(len(o))      # local free index -> coarse-first position
        col = set(m.cidx.tolist())
        out = []
        for ts, vs in components(m, self.high):
            det = sorted(pos[loc[v]] - nH for v in vs if m.free[v] and v not in col)
            anchored = any((v in col) or m.bnd[v] for v in vs)
            if not det: continue
            # split det into G_ww-connected pieces via element connectivity among detail vertices
            dset = set(det); par = {d: d for d in det}
            def fnd(x):
                while par[x] != x:
                    par[x] = par[par[x]]; x = par[x]
                return x
            for t in ts:
                dd = [pos[loc[v]] - nH for v in m.tris[t] if m.free[v] and v not in col]
                for a in dd[1:]:
                    ra, rb = fnd(dd[0]), fnd(a)
                    if ra != rb: par[rb] = ra
            groups = {}
            for d in det: groups.setdefault(fnd(d), []).append(d)
            for g in groups.values():
                out.append((np.array(sorted(g)), not anchored))
        return out

    def JH(self):
        nH = self.nH; Gww = self.G[nH:, nH:].tocsr(); R = (self.G @ self.P)[nH:, :].tocsr()
        Y = sp.lil_matrix((Gww.shape[0], nH))
        Yr, Yc, Yv = [], [], []
        self.sing = []
        for idx, singular in self.blocks():
            Gb = Gww[idx][:, idx].tocsc(); Rb = R[idx]; cols = np.unique(Rb.indices)
            if len(cols) == 0: continue
            rhs = Rb[:, cols].toarray()
            if singular:
                self.sing.append(idx)
                one = sp.csc_matrix(np.ones((len(idx), 1)))
                y = spla.splu(sp.bmat([[Gb, one], [one.T, None]]).tocsc()).solve(np.vstack([rhs, np.zeros((1, len(cols)))]))[:-1]
            else:
                y = spla.splu(Gb).solve(rhs)
            rr, cc = np.nonzero(y); Yr.append(idx[rr]); Yc.append(cols[cc]); Yv.append(y[rr, cc])
        Ym = sp.csr_matrix((np.concatenate(Yv), (np.concatenate(Yr), np.concatenate(Yc))), shape=(Gww.shape[0], nH)) if Yr else sp.csr_matrix((Gww.shape[0], nH))
        J = sp.vstack([self.P[:nH], self.P[nH:] - Ym]).tocsr()
        self.resid = float(abs(Gww @ J[nH:] + self.G[nH:, :nH]).max() / abs(self.G).max()) if self.G.nnz else 0.0
        return J

    def Jstar(self, JH):
        nH = self.nH; Gww = self.G[nH:, nH:].tocsr(); nW = Gww.shape[0]
        zero = np.nonzero(np.asarray(abs(Gww).sum(1)).ravel() == 0)[0]
        cols = [sp.csr_matrix((np.ones(len(zero)), (zero, np.arange(len(zero)))), shape=(nW, len(zero)))]
        for idx in self.sing:
            cols.append(sp.csr_matrix((np.ones(len(idx)), (idx, np.zeros(len(idx), int))), shape=(nW, 1)))
        Z0 = sp.hstack(cols).tocsc()
        Lww = self.Alo[nH:, nH:]; Lw = self.Alo[nH:, :]
        M0 = (Z0.T @ Lww @ Z0).tocsc()
        Y = spla.splu(M0).solve((Z0.T @ (Lw @ JH)).toarray())
        Js = JH.toarray(); Js[nH:] -= Z0 @ Y
        return Js

    def A(self, C):
        return (self.Alo + C * self.G).tocsc()

    def schur(self, A):
        nH = self.nH; Afc = A[nH:, :nH]
        X = spla.splu(A[nH:, nH:].tocsc()).solve(Afc.toarray())
        S = A[:nH, :nH].toarray() - Afc.T @ X
        return 0.5 * (S + S.T)


def gamma2(A, J, S):
    """gamma~^2 = 1 - lambda_min(S, J^T A J) (cosine identity), dense generalised symmetric eigenproblem."""
    AJ = A @ J
    K = (J.T @ AJ); K = K.toarray() if sp.issparse(K) else np.asarray(K)
    K = 0.5 * (K + K.T)
    return float(1.0 - sla.eigh(S, K, eigvals_only=True, subset_by_index=[0, 0])[0])
