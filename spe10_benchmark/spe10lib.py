"""Library for the SPE10 Upper Ness benchmark (Paper 2, Section 10).

Mesh: a window of 58 x 218 SPE10 cells of one Upper Ness layer, cell size 20 ft (x) by 10 ft (y). Fine node (i, j),
i = 0..58, j = 0..218, sits at (20 i, 10 j) ft: integer coordinates. Each cell is split along its (i, j)-(i+1, j+1)
diagonal into two right triangles (T_h). The coarse mesh T_H has 29 x 109 cells of 2 x 2 fine cells, split along the
same diagonal; T_h is its red refinement (H = 2h). P1 elements.
Gamma_D: the ends y = 0 and y = 2180 ft (j = 0, j = 218); the sides x = 0 and x = 1160 ft are no-flow.
Free nodes are ordered coarse-first, so P = [I; P_f] and E = [0; I].
Coefficient: two-valued, 1 on Omega_lo and C on Omega_hi = {cells with K_x >= tau}; both triangles of a cell share
the value. a_lo and g are the unit-coefficient energies of the low and the high triangles.
"""
import hashlib
import math
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

NXC, NYC = 60, 220                     # SPE10 model 2 grid, x and y
NZ = 85
UPPER_NESS = range(36, 86)             # 1-indexed layers 36..85
DX, DY = 20, 10                        # ft
MX, MY = 58, 218                       # fine cells in the window
OFFSETS = {'A': (0, 0), 'B': (1, 1)}   # window origin in SPE10 cells (x, y)


# ------------------------------------------------------------------------------------------------ data
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_perm(path):
    """spe_perm.dat: K_x, K_y, K_z (mD), each 60*220*85 values with x fastest, then y, then z.
    Returns K_x as an array indexed [ix, iy, iz] (0-based) and a record of the checks."""
    vals = np.array(open(path).read().split(), dtype=float)
    n = NXC * NYC * NZ
    assert vals.size == 3 * n, f'expected {3 * n} values, found {vals.size}'
    K = vals.reshape(3, NZ, NYC, NXC)                    # [component, z, y, x]
    Kx = np.transpose(K[0], (2, 1, 0)).copy()            # [x, y, z]
    Ky = np.transpose(K[1], (2, 1, 0))
    info = dict(n_values=int(vals.size), Kx_equals_Ky=bool(np.array_equal(Kx, Ky)),
                Kx_min=float(Kx.min()), Kx_max=float(Kx.max()))
    return Kx, info


def window(Kx, layer, placement):
    """K_x on the 58 x 218 window of a layer (1-indexed), as [a, b] = [cell x, cell y] of the mesh."""
    ox, oy = OFFSETS[placement]
    return Kx[ox:ox + MX, oy:oy + MY, layer - 1]


def threshold(Kx, layer, rule):
    """tau in mD for a rule: a number (fixed cutoff) or 'P80' (80th percentile of the layer's Placement-A window,
    numpy's default linear interpolation)."""
    if rule == 'P80':
        return float(np.percentile(window(Kx, layer, 'A'), 80.0))
    return float(rule)


# ------------------------------------------------------------------------------------------------ mesh
class Mesh:
    def __init__(self):
        self.Mx, self.My = MX, MY
        self.Nx, self.Ny = MX // 2, MY // 2
        nid = lambda i, j: i * (MY + 1) + j                            # noqa: E731
        self.nid = nid
        I = np.repeat(np.arange(MX + 1), MY + 1); J = np.tile(np.arange(MY + 1), MX + 1)
        self.IJ = np.stack([I, J], 1)
        self.xy = np.stack([DX * I, DY * J], 1).astype(np.int64)        # exact integer coordinates (ft)
        self.n = (MX + 1) * (MY + 1)
        a = np.repeat(np.arange(MX), MY); b = np.tile(np.arange(MY), MX)
        t0 = np.stack([nid(a, b), nid(a + 1, b), nid(a + 1, b + 1)], 1)
        t1 = np.stack([nid(a, b), nid(a + 1, b + 1), nid(a, b + 1)], 1)
        self.tris = np.empty((2 * MX * MY, 3), np.int64); self.tris[0::2] = t0; self.tris[1::2] = t1
        self.tcell = np.repeat(np.stack([a, b], 1), 2, axis=0)          # (a, b) of the cell of each triangle
        self.dir = (J == 0) | (J == MY)
        self.coarse = (I % 2 == 0) & (J % 2 == 0)
        self.free = ~self.dir
        self.cidx = np.where(self.coarse & self.free)[0]
        self.fidx = np.where(~self.coarse & self.free)[0]
        self.order = np.concatenate([self.cidx, self.fidx])
        self.nc, self.nw = len(self.cidx), len(self.fidx)
        self.pos = -np.ones(self.n, dtype=np.int64); self.pos[self.order] = np.arange(len(self.order))
        # coarse triangle of each fine triangle: coarse cell (a//2, b//2), half 0 below the diagonal, 1 above
        s3 = self.IJ[self.tris].sum(1)                                  # 3 x centroid, in fine-index units
        Ic, Jc = self.tcell[:, 0] // 2, self.tcell[:, 1] // 2
        half = np.where(s3[:, 0] - 6 * Ic >= s3[:, 1] - 6 * Jc, 0, 1)
        self.ctri = 2 * (Ic * self.Ny + Jc) + half
        self.P = self._prolong()
        self._check()

    def coarse_tri_vertices(self, ct):
        sq, half = divmod(int(ct), 2); Ic, Jc = divmod(sq, self.Ny); i, j = 2 * Ic, 2 * Jc; nid = self.nid
        if half == 0:
            return [nid(i, j), nid(i + 2, j), nid(i + 2, j + 2)]
        return [nid(i, j), nid(i + 2, j + 2), nid(i, j + 2)]

    def coarse_tris(self):
        return np.array([self.coarse_tri_vertices(c) for c in range(2 * self.Nx * self.Ny)], dtype=np.int64)

    def _prolong(self):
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
            for (p, q), ww in zip(ends, w):
                h = self.nid(p, q)
                if h in col:
                    rows.append(self.pos[g]); cols.append(col[h]); vals.append(ww)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(self.order), self.nc))

    def _check(self):
        assert self.nc == 30 * 108 and self.nc + self.nw == 59 * 217
        assert np.all(np.bincount(self.ctri, minlength=2 * self.Nx * self.Ny) == 4)
        # nesting: every fine vertex lies in the closed coarse triangle (exact integer barycentric test)
        CT = self.coarse_tris()
        for t in range(len(self.tris)):
            c = self.IJ[CT[self.ctri[t]]]
            e1, e2 = c[1] - c[0], c[2] - c[0]; det = e1[0] * e2[1] - e1[1] * e2[0]
            for v in self.tris[t]:
                r = self.IJ[v] - c[0]
                l1 = r[0] * e2[1] - r[1] * e2[0]; l2 = e1[0] * r[1] - e1[1] * r[0]
                assert l1 * det >= 0 and l2 * det >= 0 and (l1 + l2) * np.sign(det) <= abs(det)
        # every fine cell has exactly one coarse-grid vertex (so no type-0 component can occur)
        cv = self.coarse[self.tris[0::2]].sum(1) + self.coarse[self.tris[1::2]][:, 2]
        assert np.all(cv == 1)

    # ---- matrices ---------------------------------------------------------------------------------------
    def _local(self):
        X = self.xy[self.tris]
        ex = np.stack([X[:, 2, 0] - X[:, 1, 0], X[:, 0, 0] - X[:, 2, 0], X[:, 1, 0] - X[:, 0, 0]], 1)
        ey = np.stack([X[:, 2, 1] - X[:, 1, 1], X[:, 0, 1] - X[:, 2, 1], X[:, 1, 1] - X[:, 0, 1]], 1)
        det = (X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1])
        num = ex[:, :, None] * ex[:, None, :] + ey[:, :, None] * ey[:, None, :]      # integers
        return num, 2 * np.abs(det)

    def stiffness(self, w):
        """Float stiffness of the per-triangle weight w (0/1) on the free nodes, coarse first."""
        num, den = self._local()
        K = num / den[:, None, None] * np.asarray(w, float)[:, None, None]
        r = np.repeat(self.tris, 3, axis=1).ravel(); c = np.tile(self.tris, (1, 3)).ravel()
        A = sp.csr_matrix((K.ravel(), (r, c)), shape=(self.n, self.n))
        o = self.order
        A = A[o][:, o].tocsr(); A.eliminate_zeros()
        return A

    def exact_matrix(self, w):
        """Exact {(i, j): Fraction} of the integer per-triangle weight w on the free nodes (coarse first)."""
        num, den = self._local(); acc = {}
        for t in np.nonzero(np.asarray(w))[0]:
            li = [int(self.pos[v]) if self.free[v] else -1 for v in self.tris[t]]
            for p in range(3):
                if li[p] < 0: continue
                for q in range(3):
                    if li[q] < 0: continue
                    key = (li[p], li[q])
                    acc[key] = acc.get(key, 0) + Fr(int(w[t]) * int(num[t, p, q]), int(den[t]))
        return {k: v for k, v in acc.items() if v != 0}

    def exact_coarse_geometric(self, w):
        """Exact coarse P1 matrix of the per-FINE-triangle weight w, assembled geometrically on T_H:
        int_T w grad(phi_i).grad(phi_j) = (sum of the areas of the weighted fine triangles in T) grad.grad."""
        CT = self.coarse_tris(); X = self.xy[CT]
        ex = np.stack([X[:, 2, 0] - X[:, 1, 0], X[:, 0, 0] - X[:, 2, 0], X[:, 1, 0] - X[:, 0, 0]], 1)
        ey = np.stack([X[:, 2, 1] - X[:, 1, 1], X[:, 0, 1] - X[:, 2, 1], X[:, 1, 1] - X[:, 0, 1]], 1)
        det = np.abs((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))
        wsum = np.bincount(self.ctri, weights=np.asarray(w, float), minlength=len(CT)).astype(np.int64)  # of 4
        col = {int(g): k for k, g in enumerate(self.cidx)}; acc = {}
        for c in np.nonzero(wsum)[0]:
            # |T_c| = det/2; weighted area = wsum/4 * det/2; grad.grad = num / det^2
            li = [col.get(int(v), -1) for v in CT[c]]
            for p in range(3):
                if li[p] < 0: continue
                for q in range(3):
                    if li[q] < 0: continue
                    nm = int(ex[c, p] * ex[c, q] + ey[c, p] * ey[c, q])
                    acc[(li[p], li[q])] = acc.get((li[p], li[q]), 0) + Fr(int(wsum[c]) * nm, 8 * int(det[c]))
        return {k: v for k, v in acc.items() if v != 0}


def exact_galerkin(M, P, nc):
    """Exact P^T M P for a rational matrix M (dict) and P with entries 0, 1/2, 1."""
    P = sp.csr_matrix(P)
    rows = [list(zip(P.indices[P.indptr[i]:P.indptr[i + 1]].tolist(), [Fr(x) for x in P.data[P.indptr[i]:P.indptr[i + 1]]]))
            for i in range(P.shape[0])]
    out = {}
    for (i, j), v in M.items():
        for a, pa in rows[i]:
            pv = pa * v
            for b, pb in rows[j]:
                out[(a, b)] = out.get((a, b), 0) + pv * pb
    return {k: v for k, v in out.items() if v != 0}


def float_equals_exact(Mf, Mex):
    """True iff the float sparse matrix equals the exact rational matrix entry by entry."""
    S = sp.coo_matrix(Mf); d = {}
    for i, j, v in zip(S.row, S.col, S.data):
        if v != 0: d[(int(i), int(j))] = d.get((int(i), int(j)), 0.0) + float(v)
    if set(d) != set(Mex): return False
    return all(Fr(d[k]) == Mex[k] for k in d)


# ------------------------------------------------------------------------------------------------ geometry
def high_triangles(m, Kwin, tau):
    """Omega_hi = cells with K_x >= tau; both triangles of a cell."""
    hc = Kwin >= tau
    return hc[m.tcell[:, 0], m.tcell[:, 1]]


def _components(n_vertices, elems):
    """Vertex-connected components of a set of elements (rows of vertex ids). Returns element labels."""
    if len(elems) == 0:
        return np.zeros(0, int), 0
    r = np.concatenate([elems[:, 0], elems[:, 1], elems[:, 0]])
    c = np.concatenate([elems[:, 1], elems[:, 2], elems[:, 2]])
    Gr = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n_vertices, n_vertices))
    ncomp, lab = connected_components(Gr, directed=False)
    el = lab[elems[:, 0]]
    _, el = np.unique(el, return_inverse=True)
    return el, int(el.max()) + 1


def counts(m, high):
    """Lemma 4.3 counts and component records. high: bool per fine triangle."""
    high = np.asarray(high, bool)
    FT = m.tris[high]
    flab, nfc = _components(m.n, FT)
    fine_hi_v = np.zeros(m.n, bool); fine_hi_v[FT.ravel()] = True
    hct = np.unique(m.ctri[high]); CT = m.coarse_tris()[hct]
    clab, ncc = _components(m.n, CT)
    coarse_hi_v = np.zeros(m.n, bool); coarse_hi_v[CT.ravel()] = True
    freec = m.coarse & m.free
    Z = np.where(freec & coarse_hi_v & ~fine_hi_v)[0]
    fcomps = []
    for k in range(nfc):
        vs = np.unique(FT[flab == k].ravel())
        anchored = bool(m.dir[vs].any()); nfree_c = int(freec[vs].sum())
        kind = 'anchored' if anchored else ('floating_coarse_visible' if nfree_c > 0 else 'type0')
        det = vs[m.free[vs] & ~m.coarse[vs]]
        fcomps.append(dict(n_triangles=int((flab == k).sum()), n_vertices=int(len(vs)), anchored=anchored,
                           n_free_coarse_nodes=nfree_c, n_detail_vertices=int(len(det)), kind=kind))
    ccomps = []
    for k in range(ncc):
        vs = np.unique(CT[clab == k].ravel())
        ccomps.append(dict(n_coarse_triangles=int((clab == k).sum()), anchored=bool(m.dir[vs].any())))
    n_f = sum(c['kind'] == 'floating_coarse_visible' for c in fcomps)
    n_type0 = sum(c['kind'] == 'type0' for c in fcomps)
    n_c = sum(not c['anchored'] for c in ccomps)
    dimX = int((freec & ~fine_hi_v).sum()) + n_f
    dimY = int((freec & ~coarse_hi_v).sum()) + n_c
    d = len(Z) + n_f - n_c
    assert d == dimX - dimY
    return dict(Z=[int(z) for z in Z], nZ=int(len(Z)), n_f=int(n_f), n_c=int(n_c), d=int(d), dimX=dimX, dimY=dimY,
                n_type0=int(n_type0), n_fine_components=nfc, n_coarse_components=ncc,
                n_anchored_fine=sum(c['anchored'] for c in fcomps), fine_components=fcomps,
                coarse_components=ccomps, fine_labels=flab, high_frac=float(high.mean()))


def detail_blocks(m, high):
    """Blocks of G_ww in the form jh.build_JH expects: components of the free detail vertices linked by high
    elements; a block is singular iff its element component has no free coarse vertex and no Dirichlet vertex."""
    high = np.asarray(high, bool); FT = m.tris[high]; nH = m.nc
    flab, nfc = _components(m.n, FT)
    comp_has_anchor = np.zeros(nfc, bool)
    for k in range(nfc):
        vs = np.unique(FT[flab == k].ravel())
        comp_has_anchor[k] = bool(m.dir[vs].any() or (m.coarse[vs] & m.free[vs]).any())
    vcomp = -np.ones(m.n, int)
    for k in range(nfc):
        vcomp[np.unique(FT[flab == k].ravel())] = k
    L = m.pos[FT]                                                       # local indices (-1 Dirichlet)
    det = (L >= nH)
    rows, cols = [], []
    for a in range(3):
        for b in range(3):
            if a == b: continue
            s = det[:, a] & det[:, b]
            rows.append(L[s, a] - nH); cols.append(L[s, b] - nH)
    nW = m.nw
    r = np.concatenate(rows); c = np.concatenate(cols)
    Adj = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(nW, nW)).tocsr()
    in_hi = np.zeros(nW, bool); in_hi[L[det] - nH] = True
    _, blab = connected_components(Adj, directed=False)
    out = []
    glob = m.order[nH:]
    for bb in np.unique(blab[in_hi]):
        idx = np.nonzero((blab == bb) & in_hi)[0]
        comps = np.unique(vcomp[glob[idx]]); assert len(comps) == 1 and comps[0] >= 0
        out.append((idx, not comp_has_anchor[comps[0]]))
    return out


def lambda_m(m, high):
    """Theorem 6.8 quantities. For each fine high component kappa with free detail vertices: n_kappa = their number;
    B_kappa = the rectangle of coarse cells containing the coarse cells of kappa's triangles, enlarged by one coarse
    cell on each side and clipped to the domain, then widened along its shorter physical side (inside the domain)
    until its physical aspect ratio is at most 2 (or it spans the domain in that direction); d_kappa = its physical
    diameter; H = 40 ft (the longer side of a coarse cell). Lambda = max n_kappa (1 + log(d_kappa / H));
    m = largest number of the B_kappa covering one coarse cell."""
    high = np.asarray(high, bool); FT = m.tris[high]; ht = np.nonzero(high)[0]
    flab, nfc = _components(m.n, FT)
    cover = np.zeros((m.Nx, m.Ny), int); Lam = 0.0; recs = []
    HX, HY = 2 * DX, 2 * DY
    for k in range(nfc):
        tk = ht[flab == k]; vs = np.unique(m.tris[tk].ravel())
        det = vs[m.free[vs] & ~m.coarse[vs]]
        if len(det) == 0: continue
        cI = m.tcell[tk, 0] // 2; cJ = m.tcell[tk, 1] // 2
        i0, i1 = max(0, cI.min() - 1), min(m.Nx - 1, cI.max() + 1)
        j0, j1 = max(0, cJ.min() - 1), min(m.Ny - 1, cJ.max() + 1)
        side = 0
        while True:
            wx, wy = HX * (i1 - i0 + 1), HY * (j1 - j0 + 1)
            if max(wx, wy) <= 2 * min(wx, wy): break
            if wx < wy:
                if i0 == 0 and i1 == m.Nx - 1: break
                if (side % 2 == 0 and i1 < m.Nx - 1) or i0 == 0: i1 += 1
                else: i0 -= 1
            else:
                if j0 == 0 and j1 == m.Ny - 1: break
                if (side % 2 == 0 and j1 < m.Ny - 1) or j0 == 0: j1 += 1
                else: j0 -= 1
            side += 1
        wx, wy = HX * (i1 - i0 + 1), HY * (j1 - j0 + 1)
        dk = math.hypot(wx, wy)
        val = len(det) * (1.0 + math.log(dk / HX))
        Lam = max(Lam, val)
        cover[i0:i1 + 1, j0:j1 + 1] += 1
        recs.append(dict(n_kappa=int(len(det)), box=[int(i0), int(i1), int(j0), int(j1)], d_kappa_ft=dk, term=val))
    return dict(Lambda=float(Lam), m=int(cover.max()) if recs else 0, components=recs)


def matrices(m, high):
    """Stored A_lo and G (float, exact for these integer meshes) on the free nodes, coarse first."""
    high = np.asarray(high, bool)
    return m.stiffness((~high).astype(float)), m.stiffness(high.astype(float))
