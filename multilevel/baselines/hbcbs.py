"""Route A feasibility test: CBS constants of standard and Theorem-R-repaired HB splits.

Setting (matches Paper 2's hypotheses): unit square, Dirichlet on the whole boundary,
coarse N x N squares split along the (i,j)-(i+1,j+1) diagonal, fine mesh = red refinement
(structured 2N x 2N), P1 elements, two-valued coefficient (1 or C) on fine triangles.

For a right inverse J of nodal interpolation, the cosine identity gives
    1 - gamma~^2(J) = lambda_min(S, J^T A J),
where S = A_cc - A_cf A_ff^{-1} A_fc is the nodal Schur complement on the free coarse nodes
(minimal extension energy E_C). This is exact linear algebra in binary64, not a certificate.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla


class Mesh:
    def __init__(self, N):
        self.N = N
        M = 2 * N
        self.M = M
        nid = lambda i, j: i * (M + 1) + j
        self.nid = nid
        xy = np.array([(i / M, j / M) for i in range(M + 1) for j in range(M + 1)])
        self.xy = xy
        tris = []  # fine triangles, index t -> (i,j,k)
        for i in range(M):
            for j in range(M):
                tris.append((nid(i, j), nid(i + 1, j), nid(i + 1, j + 1)))
                tris.append((nid(i, j), nid(i + 1, j + 1), nid(i, j + 1)))
        self.tris = np.array(tris)
        self.cent = xy[self.tris].mean(axis=1)
        n = (M + 1) ** 2
        self.n = n
        I = np.repeat(np.arange(M + 1), M + 1)
        J = np.tile(np.arange(M + 1), M + 1)
        self.bnd = (I == 0) | (I == M) | (J == 0) | (J == M)
        self.coarse = (I % 2 == 0) & (J % 2 == 0)
        self.free = ~self.bnd
        self.cidx = np.where(self.coarse & self.free)[0]   # free coarse nodes
        self.fidx = np.where(~self.coarse & self.free)[0]  # free detail nodes
        self.IJ = np.stack([I, J], 1)
        # local P1 gradient data
        self._grads()
        # coarse element of each fine triangle: coarse square (I,J) and which half
        self.ctri = self._coarse_tri_of_fine()
        # standard prolongation P: free fine nodes <- free coarse nodes
        self.P = self._prolong()

    def _grads(self):
        X = self.xy[self.tris]  # (T,3,2)
        d1 = X[:, 1] - X[:, 0]
        d2 = X[:, 2] - X[:, 0]
        area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        self.area = np.abs(area)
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
        # coarse triangle id = 2*(I*N+J) + half, half 0: below diagonal, 1: above
        M, N = self.M, self.N
        out = np.empty(len(self.tris), dtype=int)
        for t, c in enumerate(self.cent):
            x, y = c * N
            I, J = int(x), int(y)
            fx, fy = x - I, y - J
            half = 0 if fx >= fy else 1
            out[t] = 2 * (I * N + J) + half
        return out

    def _prolong(self):
        M = self.M
        col = {g: k for k, g in enumerate(self.cidx)}
        rows, cols, vals = [], [], []
        frow = {g: k for k, g in enumerate(np.where(self.free)[0])}
        for g in np.where(self.free)[0]:
            i, j = self.IJ[g]
            if i % 2 == 0 and j % 2 == 0:
                ends = [(i, j)]
                w = [1.0]
            elif i % 2 == 1 and j % 2 == 0:
                ends = [(i - 1, j), (i + 1, j)]; w = [.5, .5]
            elif i % 2 == 0 and j % 2 == 1:
                ends = [(i, j - 1), (i, j + 1)]; w = [.5, .5]
            else:
                ends = [(i - 1, j - 1), (i + 1, j + 1)]; w = [.5, .5]
            for (a, b), ww in zip(ends, w):
                h = self.nid(a, b)
                if h in col:
                    rows.append(frow[g]); cols.append(col[h]); vals.append(ww)
        nf = int(self.free.sum())
        return sp.csr_matrix((vals, (rows, cols)), shape=(nf, len(self.cidx)))

    def stiffness(self, kappa):
        T = self.tris
        K = np.einsum('tka,tla->tkl', self.G, self.G) * (self.area * kappa)[:, None, None]
        r = np.repeat(T, 3, axis=1).ravel()
        c = np.tile(T, (1, 3)).ravel()
        A = sp.csr_matrix((K.ravel(), (r, c)), shape=(self.n, self.n))
        fr = np.where(self.free)[0]
        return A[fr][:, fr].tocsc()


def components(mesh, high):
    """Vertex-connected components of high fine triangles. Returns list of (tri_ids, vertex_set)."""
    ht = np.where(high)[0]
    parent = {t: t for t in ht}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    by_vertex = {}
    for t in ht:
        for v in mesh.tris[t]:
            by_vertex.setdefault(v, []).append(t)
    for v, ts in by_vertex.items():
        for t in ts[1:]:
            ra, rb = find(ts[0]), find(t)
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for t in ht:
        groups.setdefault(find(t), []).append(t)
    out = []
    for ts in groups.values():
        vs = set(mesh.tris[ts].ravel().tolist())
        out.append((ts, vs))
    return out


def repairs(mesh, high):
    """Standard prolongation and Theorem R's repair J_R, plus d = |Z| + n_f - n_c."""
    P = mesh.P.toarray()
    frow = {g: k for k, g in enumerate(np.where(mesh.free)[0])}
    col = {g: k for k, g in enumerate(mesh.cidx)}
    # coarse triangles meeting the high region
    hi_ct = set(mesh.ctri[high].tolist())
    fine_hi_vertices = set(mesh.tris[high].ravel().tolist()) if high.any() else set()
    # coarse vertices of coarse triangles meeting the high region
    coarse_hi_vertices = set()
    N = mesh.N
    for ct in hi_ct:
        sq, half = divmod(ct, 2)
        I, J = divmod(sq, N)
        i, j = 2 * I, 2 * J
        nid = mesh.nid
        if half == 0:
            vs = [nid(i, j), nid(i + 2, j), nid(i + 2, j + 2)]
        else:
            vs = [nid(i, j), nid(i + 2, j + 2), nid(i, j + 2)]
        coarse_hi_vertices.update(vs)
    Z = [z for z in mesh.cidx if z in coarse_hi_vertices and z not in fine_hi_vertices]
    comps = components(mesh, high)
    islands = []
    n_f = 0
    for ts, vs in comps:
        anchored = any(mesh.bnd[v] for v in vs)
        cn = [v for v in vs if v in col]
        if not anchored and cn:
            islands.append((ts, vs, sorted(cn)))
            n_f += 1
    # n_c: unanchored coarse high components (coarse triangles meeting high, vertex-connected)
    n_c = coarse_components_unanchored(mesh, hi_ct)
    d = len(Z) + n_f - n_c
    JR = P.copy()
    for z in Z:
        JR[:, col[z]] = 0.0
        JR[frow[z], col[z]] = 1.0  # fine hat at z
    for ts, vs, cn in islands:
        r = cn[0]
        iota = np.zeros(P.shape[0])
        for v in vs:
            if mesh.free[v]:
                iota[frow[v]] = 1.0
        colr = iota.copy()
        for z in cn[1:]:
            colr -= P[:, col[z]]
        JR[:, col[r]] = colr
    return P, JR, dict(Z=len(Z), n_f=n_f, n_c=n_c, d=d, n_islands=len(islands),
                       max_island_coarse_nodes=max([len(c) for *_, c in islands], default=0))


def coarse_components_unanchored(mesh, hi_ct):
    N, nid = mesh.N, mesh.nid
    verts = {}
    for ct in hi_ct:
        sq, half = divmod(ct, 2)
        I, J = divmod(sq, N)
        i, j = 2 * I, 2 * J
        vs = [nid(i, j), nid(i + 2, j), nid(i + 2, j + 2)] if half == 0 else \
             [nid(i, j), nid(i + 2, j + 2), nid(i, j + 2)]
        verts[ct] = vs
    parent = {c: c for c in hi_ct}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    byv = {}
    for c, vs in verts.items():
        for v in vs:
            byv.setdefault(v, []).append(c)
    for v, cs in byv.items():
        for c in cs[1:]:
            ra, rb = find(cs[0]), find(c)
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for c in hi_ct:
        groups.setdefault(find(c), []).append(c)
    n = 0
    for cs in groups.values():
        vs = set(v for c in cs for v in verts[c])
        if not any(mesh.bnd[v] for v in vs):
            n += 1
    return n


def schur(mesh, A):
    fr = np.where(mesh.free)[0]
    loc = {g: k for k, g in enumerate(fr)}
    c = np.array([loc[g] for g in mesh.cidx])
    f = np.array([loc[g] for g in mesh.fidx])
    Acc = A[c][:, c].toarray()
    Acf = A[c][:, f]
    Aff = A[f][:, f].tocsc()
    X = spla.splu(Aff).solve(Acf.T.toarray())
    return Acc - Acf @ X


def one_minus_gamma2(S, A, J):
    B = J.T @ (A @ J)
    B = 0.5 * (B + B.T)
    S = 0.5 * (S + S.T)
    w = sla.eigh(S, B, eigvals_only=True, subset_by_index=[0, 0])
    return float(w[0])


def repair_harmonic(mesh, high):
    """Exploratory repair J_H (not in Paper 2; defined after the gate run).
    For each vertex-connected high component kappa: detail vertices of kappa take the
    g_kappa-harmonic extension of the values at kappa's coarse nodes (identity) and Dirichlet
    vertices (0). If kappa has neither, they take one constant: the mean of v over the coarse
    vertices of the coarse triangles meeting kappa. Other detail nodes: standard interpolation.
    Pi J = I, J X in ker g, J is C-independent; constants are reproduced away from the boundary."""
    P = mesh.P.toarray()
    J = P.copy()
    fr = np.where(mesh.free)[0]
    frow = {g: k for k, g in enumerate(fr)}
    col = {g: k for k, g in enumerate(mesh.cidx)}
    N, nid = mesh.N, mesh.nid
    for ts, vs in components(mesh, high):
        vs = sorted(vs)
        det = [v for v in vs if mesh.free[v] and not mesh.coarse[v]]
        fixc = [v for v in vs if v in col]
        fixd = [v for v in vs if mesh.bnd[v]]
        if not det:
            continue
        if not fixc and not fixd:
            cts = set(mesh.ctri[ts].tolist())
            cvs = set()
            for ct in cts:
                sq, half = divmod(ct, 2)
                I, Jq = divmod(sq, N)
                i, j = 2 * I, 2 * Jq
                cvs.update([nid(i, j), nid(i + 2, j), nid(i + 2, j + 2)] if half == 0 else
                           [nid(i, j), nid(i + 2, j + 2), nid(i, j + 2)])
            cvs = [c for c in cvs if c in col]
            row = np.zeros(len(mesh.cidx))
            for c in cvs:
                row[col[c]] = 1.0 / len(cvs)
            for v in det:
                J[frow[v]] = row
            continue
        # g_kappa stiffness on kappa's vertices
        loc = {v: k for k, v in enumerate(vs)}
        Kl = np.zeros((len(vs), len(vs)))
        for t in ts:
            Ke = (mesh.G[t] @ mesh.G[t].T) * mesh.area[t]
            idx = [loc[v] for v in mesh.tris[t]]
            Kl[np.ix_(idx, idx)] += Ke
        di = [loc[v] for v in det]
        ci = [loc[v] for v in fixc]
        # values at fixed coarse nodes = identity rows; Dirichlet = 0 (drop)
        Kdd = Kl[np.ix_(di, di)]
        Kdc = Kl[np.ix_(di, ci)] if ci else np.zeros((len(di), 0))
        X = -np.linalg.solve(Kdd, Kdc) if ci else np.zeros((len(di), 0))
        for a, v in enumerate(det):
            row = np.zeros(len(mesh.cidx))
            for b, c in enumerate(fixc):
                row[col[c]] = X[a, b]
            J[frow[v]] = row
    return J


def repair_nearest(mesh, high):
    """Exploratory local repair J_N: like J_H, but each detail vertex of a component with coarse
    or Dirichlet vertices takes the value of its graph-nearest such vertex inside the component
    (average over ties; Dirichlet counts as 0). Returns J and R_max (largest graph distance used)."""
    from collections import deque
    P = mesh.P.toarray()
    J = P.copy()
    fr = np.where(mesh.free)[0]
    frow = {g: k for k, g in enumerate(fr)}
    col = {g: k for k, g in enumerate(mesh.cidx)}
    N, nid = mesh.N, mesh.nid
    Rmax = 0
    for ts, vs in components(mesh, high):
        det = [v for v in vs if mesh.free[v] and not mesh.coarse[v]]
        if not det:
            continue
        anchors = [v for v in vs if (v in col) or mesh.bnd[v]]
        if not anchors:
            cts = set(mesh.ctri[ts].tolist()); cvs = set()
            for ct in cts:
                sq, half = divmod(ct, 2); I, Jq = divmod(sq, N); i, j = 2 * I, 2 * Jq
                cvs.update([nid(i, j), nid(i + 2, j), nid(i + 2, j + 2)] if half == 0 else
                           [nid(i, j), nid(i + 2, j + 2), nid(i, j + 2)])
            cvs = [c for c in cvs if c in col]
            row = np.zeros(len(mesh.cidx))
            for c in cvs: row[col[c]] = 1.0 / len(cvs)
            for v in det: J[frow[v]] = row
            continue
        adj = {}
        for t in ts:
            a, b, c = mesh.tris[t]
            for x, y in ((a, b), (b, c), (c, a)):
                adj.setdefault(x, set()).add(y); adj.setdefault(y, set()).add(x)
        # multi-source BFS keeping all nearest sources
        dist = {a: 0 for a in anchors}; src = {a: {a} for a in anchors}
        q = deque(anchors)
        while q:
            x = q.popleft()
            for y in adj.get(x, ()):
                if y not in dist:
                    dist[y] = dist[x] + 1; src[y] = set(src[x]); q.append(y)
                elif dist[y] == dist[x] + 1:
                    src[y] |= src[x]
        for v in det:
            Rmax = max(Rmax, dist[v])
            row = np.zeros(len(mesh.cidx))
            s = src[v]
            for a in s:
                if a in col: row[col[a]] += 1.0 / len(s)
            J[frow[v]] = row
    return J, Rmax
