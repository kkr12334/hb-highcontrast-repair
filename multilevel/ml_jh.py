"""Phase 1 (multilevel feasibility, 2 Dec 2026; exploratory, not registered).

Recursive component-harmonic hierarchy on the structured unit-square mesh (hbcbs.Mesh):
  level l has operators A_lo^l, G^l (coarse-first order of Mesh(n_l)); J_l = P_l - E pinv(G_ww^l) E^T G^l P_l
  (pinv blockwise over the connected components of the graph of G_ww^l); next level A^{l-1} = J_l^T A^l J_l
  (same for A_lo and G, so the hierarchy is independent of C and Theorem M applies at every level).
Baseline hierarchy: J_l = P_l (standard HB / AMLI with Galerkin coarse operators).
Preconditioners (symmetric multiplicative two-by-two AMLI step, detail block first):
  y2 = D^{-1} r2; y1 = Coarse^{-1}(r1 - A12 y2); x2 = y2 - D^{-1} A21 y1; x = T [y1; x2], T = [J, E]
  D^{-1}: exact (splu of A_ff) or 2 symmetric Gauss-Seidel sweeps; Coarse^{-1}: exact at the coarsest level,
  else V (one recursive application) or K-cycle (nu flexible-CG steps preconditioned recursively).
Outer solver: flexible CG to relative residual 1e-8.
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sys, os


def connected_components(Adj, directed=False):
    """Union-find replacement for scipy.sparse.csgraph.connected_components (that DLL is blocked on this machine by
    a Windows Application Control policy, 2 Dec 2026). Undirected; returns (n_components, labels)."""
    A = sp.coo_matrix(Adj); n = A.shape[0]
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in zip(A.row.tolist(), A.col.tolist()):
        ri, rj = find(i), find(j)
        if ri != rj: parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    return int(lab.max() + 1) if n else 0, lab
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'structured_confirmation'))
import sc_lib as L                      # noqa: E402

TOL_PATTERN = 1e-13


def level_frame(n):
    """Mesh(n) (fine grid 2n): coarse-first order of its free nodes, P in that order, maps for the next level."""
    m = L.Mesh(n)
    fr = np.where(m.free)[0]; loc = {g: k for k, g in enumerate(fr)}
    o = np.concatenate([[loc[g] for g in m.cidx], [loc[g] for g in m.fidx]]).astype(int)
    P = sp.csr_matrix(m.P[o])
    return dict(m=m, order=o, P=P, nH=len(m.cidx), nF=len(fr))


def coarse_perm(fr_hi, fr_lo):
    """Position, in fr_lo's coarse-first order, of each coarse node of fr_hi (in fr_hi's cidx order)."""
    m_hi, m_lo = fr_hi['m'], fr_lo['m']
    n_lo_grid = m_lo.M                                     # = n_hi
    g_lo_free = np.where(m_lo.free)[0]; loc_lo = {g: k for k, g in enumerate(g_lo_free)}
    pos_lo = np.empty(fr_lo['nF'], int); pos_lo[fr_lo['order']] = np.arange(fr_lo['nF'])
    q = []
    for g in m_hi.cidx:
        i, j = m_hi.IJ[g]
        g_lo = (i // 2) * (n_lo_grid + 1) + (j // 2)
        q.append(pos_lo[loc_lo[g_lo]])
    q = np.array(q)
    assert len(set(q.tolist())) == len(q) == fr_lo['nF']
    return q


def blocks_of(Gww):
    Gww = sp.csr_matrix(Gww); mx = abs(Gww).max() if Gww.nnz else 0.0
    if mx == 0: return []
    Adj = (abs(Gww) > TOL_PATTERN * mx).astype(float)
    active = np.nonzero(np.asarray(Adj.sum(1)).ravel() > 0)[0]
    nc, lab = connected_components(Adj[active][:, active], directed=False)
    return [active[lab == k] for k in range(nc)]


def build_JH(G, P, nH):
    """J = P - E pinv(G_ww) (E^T G P), blockwise; returns (J, info)."""
    G = sp.csr_matrix(G); P = sp.csr_matrix(P)
    Gww = G[nH:, nH:].tocsr(); R = (G @ P)[nH:, :].tocsr()
    Yr, Yc, Yv = [], [], []
    info = dict(n_blocks=0, n_singular=0, max_block=0, dense_blocks=0)
    for idx in blocks_of(Gww):
        info['n_blocks'] += 1; info['max_block'] = max(info['max_block'], len(idx))
        Rb = R[idx]; cols = np.unique(Rb.indices)
        if len(cols) == 0: continue
        rhs = Rb[:, cols].toarray(); Gb = Gww[idx][:, idx]
        if len(idx) <= 2500:
            info['dense_blocks'] += 1
            w, V = np.linalg.eigh(Gb.toarray()); keep = w > 1e-10 * max(w.max(), 1e-300)
            if (~keep).any(): info['n_singular'] += 1
            y = V[:, keep] @ ((V[:, keep].T @ rhs) / w[keep][:, None])
        else:
            y = spla.splu(Gb.tocsc()).solve(rhs)
            if np.abs(Gb @ y - rhs).max() > 1e-8 * max(np.abs(rhs).max(), 1e-300):
                raise RuntimeError(f'large block {len(idx)} looks singular')
        y[np.abs(y) < 1e-15 * max(np.abs(y).max(), 1e-300)] = 0.0
        rr, cc = np.nonzero(y); Yr.append(idx[rr]); Yc.append(cols[cc]); Yv.append(y[rr, cc])
    nW = Gww.shape[0]
    Y = sp.csr_matrix((np.concatenate(Yv), (np.concatenate(Yr), np.concatenate(Yc))), shape=(nW, nH)) if Yr else sp.csr_matrix((nW, nH))
    J = sp.vstack([P[:nH], P[nH:] - Y]).tocsr()
    res = (Gww @ J[nH:] + G[nH:, :nH]); info['resid'] = float(abs(res).max() / max(abs(G).max(), 1e-300)) if res.nnz else 0.0
    return J, info


def drop_small(M, rel=TOL_PATTERN):
    M = sp.csr_matrix(M); mx = abs(M).max() if M.nnz else 0
    M.data[np.abs(M.data) < rel * mx] = 0.0; M.eliminate_zeros(); return M


class Hierarchy:
    """levels[0] = finest. Each level: Alo, G (coarse-first), P, J, nH; operators for any C built on demand."""

    def __init__(self, N, high, nlev, kind='JH'):
        t0 = time.time()
        frames = [level_frame(N >> k) for k in range(nlev - 1)]
        pr = L.Pair(frames[0]['m'], high)
        assert np.array_equal(pr.order, frames[0]['order'])
        Alo, G = pr.Alo, pr.G
        self.levels = []; self.kind = kind
        for k in range(nlev - 1):
            fr = frames[k]; nH = fr['nH']; P = fr['P']
            if kind == 'JH':
                J, info = build_JH(G, P, nH)
            else:
                J, info = P.copy(), dict()
            Alo_c = drop_small(J.T @ Alo @ J); G_c = drop_small(J.T @ G @ J)
            A1 = (Alo + G); gal = drop_small(P.T @ A1 @ P); ours = drop_small(J.T @ A1 @ J)
            lev = dict(Alo=Alo, G=G, P=P, J=J, nH=nH, nF=fr['nF'], info=info,
                       nnz_coarse=int(ours.nnz), nnz_galerkin=int(gal.nnz), nnz_J=int(J.nnz), nnz_P=int(P.nnz))
            self.levels.append(lev)
            if k + 1 < nlev - 1:
                q = coarse_perm(fr, frames[k + 1]); inv = np.argsort(q)
                Alo, G = Alo_c[inv][:, inv].tocsr(), G_c[inv][:, inv].tocsr()
                lev['perm_to_next'] = q
            else:
                lev['perm_to_next'] = None
        self.coarsest = dict(Alo=Alo_c, G=G_c)
        self.build_s = time.time() - t0

    def fill(self):
        return [dict(level=k, nnz_coarse=l['nnz_coarse'], nnz_galerkin=l['nnz_galerkin'],
                     ratio=l['nnz_coarse'] / max(l['nnz_galerkin'], 1), nnz_J_over_P=l['nnz_J'] / max(l['nnz_P'], 1),
                     **{k2: v for k2, v in l['info'].items()}) for k, l in enumerate(self.levels)]


class AMLI:
    def __init__(self, H, C, cycle='K', nu=3, detail='exact', sweeps=2):
        self.cycle, self.nu, self.detail, self.sweeps = cycle, nu, detail, sweeps
        self.ops = []
        for l in H.levels:
            A = (l['Alo'] + C * l['G']).tocsr(); nH = l['nH']; J = l['J']
            AJ = A @ J
            op = dict(A=A, J=J, nH=nH, A21=(AJ[nH:]).tocsr(), A12=(AJ[nH:]).T.tocsr(), perm=l['perm_to_next'])
            Aff = A[nH:, nH:].tocsc()
            if detail == 'exact':
                op['Dsolve'] = spla.splu(Aff).solve
            else:
                Lw = sp.tril(Aff, format='csr'); Up = sp.triu(Aff, format='csr'); dg = Aff.diagonal()
                def sgs(r, Lw=Lw, Up=Up, Aff=Aff, sweeps=sweeps):
                    x = np.zeros_like(r)
                    for _ in range(sweeps):
                        x = x + spla.spsolve_triangular(Lw, r - Aff @ x, lower=True)
                        x = x + spla.spsolve_triangular(Up, r - Aff @ x, lower=False)
                    return x
                op['Dsolve'] = sgs
            self.ops.append(op)
        Ac = (H.coarsest['Alo'] + C * H.coarsest['G']).tocsc()
        self.Ac = Ac; self.coarse_solve = spla.splu(Ac).solve
        # coarse matrices in the next level's order (for the K-cycle inner FCG)
        self.next_A = []
        for k, op in enumerate(self.ops):
            self.next_A.append(self.ops[k + 1]['A'] if k + 1 < len(self.ops) else Ac)

    def apply(self, k, r):
        """B_k^{-1} r at level k (level k operator in its coarse-first order)."""
        op = self.ops[k]; nH = op['nH']; J = op['J']
        rhat1 = J.T @ r; r2 = r[nH:]
        y2 = op['Dsolve'](r2)
        r1 = rhat1 - op['A12'] @ y2
        y1 = self.coarse(k, r1)
        x2 = y2 - op['Dsolve'](op['A21'] @ y1)
        x = J @ y1; x[nH:] += x2
        return x

    def coarse(self, k, r1):
        op = self.ops[k]
        if op['perm'] is None:
            return self.coarse_solve(r1)
        q = op['perm']; rr = np.empty_like(r1); rr[q] = r1          # into next level's order
        if self.cycle == 'V':
            y = self.apply(k + 1, rr)
        else:
            y = fcg(self.next_A[k], rr, lambda z: self.apply(k + 1, z), maxit=self.nu, rtol=0.0)[0]
        return y[q]


def fcg(A, b, prec, maxit=1000, rtol=1e-8):
    """Flexible CG (one-step orthogonalisation, Notay's FCG(1)); returns (x, iterations, relres)."""
    x = np.zeros_like(b); r = b.copy(); nb = np.linalg.norm(b)
    if nb == 0: return x, 0, 0.0
    d_prev = None; Ad_prev = None; it = 0
    while it < maxit:
        z = prec(r)
        d = z.copy()
        if d_prev is not None:
            d -= (z @ Ad_prev) / (d_prev @ Ad_prev) * d_prev
        Ad = A @ d
        alpha = (d @ r) / (d @ Ad)
        x += alpha * d; r -= alpha * Ad; it += 1
        d_prev, Ad_prev = d, Ad
        if rtol > 0 and np.linalg.norm(r) <= rtol * nb: break
    return x, it, float(np.linalg.norm(b - A @ x) / nb)
