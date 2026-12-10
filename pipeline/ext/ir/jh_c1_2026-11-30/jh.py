"""Component-harmonic coarse map J_H = P - E G_ww^+ (E^T G P) and CBS estimates (pilot, 30 Nov 2026).

Definition frozen in PILOT_FREEZE_JH_C1_2026-11-30.md, section 1.  Estimates are binary64, not certified.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla
from scipy.sparse.csgraph import connected_components

import _env  # noqa: F401
import gateA_lib as L
import gateA_dev as D


def pair_matrices(G, mask, j):
    """Stored A_lo and G (unit coefficient off / on the high region) for the pair (j, j+1), coarse-first."""
    hi = mask.astype(float); lo = (~mask).astype(float)
    Ag = sp.csr_matrix(D.fine_operator(G, hi, j)); Alo = sp.csr_matrix(D.fine_operator(G, lo, j))
    return Alo, Ag


def detail_blocks(G, mask, j, nH, nF):
    """Blocks of G_ww: components of the detail vertices linked by high elements of level j+1.
    Returns list of (local detail indices, singular_by_rule)."""
    lev = j + 1
    he = L.hi_elements_mask(G, mask, lev)
    loc = G.loc[lev]                                         # global node -> local index (-1 Dirichlet)
    el = G.elem[lev][he]
    _, lab, dflag = L.components(G, lev, he)                 # element components (global node labels)
    l = loc[el]                                              # local indices, -1 Dirichlet
    det = l >= nH
    rows, cols = [], []
    for a in range(3):
        for b in range(3):
            if a == b: continue
            m = det[:, a] & det[:, b]
            rows.append(l[m, a] - nH); cols.append(l[m, b] - nH)
    nW = nF - nH
    r = np.concatenate(rows); c = np.concatenate(cols)
    Adj = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(nW, nW)).tocsr()
    in_hi = np.zeros(nW, bool); in_hi[(l[det] - nH)] = True
    _, blab = connected_components(Adj, directed=False)
    # rule: a block is singular iff its element component has no free coarse vertex and no Dirichlet vertex
    glob = G.H.nodes[lev]
    coarse_lab = lab[glob[:nH]]
    has_coarse = set(coarse_lab[coarse_lab >= 0].tolist())
    out = []
    det_lab = lab[glob[nH:]]
    for b in np.unique(blab[in_hi]):
        idx = np.nonzero((blab == b) & in_hi)[0]
        comps = np.unique(det_lab[idx]); assert len(comps) == 1 and comps[0] >= 0
        cl = int(comps[0])
        out.append((idx, (cl not in has_coarse) and (not dflag[cl])))
    return out


def build_JH(P, Ag, nH, blocks):
    """J_H = P - E G_ww^+ (E^T G P); returns (sparse J_H, info)."""
    Ag = sp.csr_matrix(Ag); P = sp.csr_matrix(P)
    Gww = Ag[nH:, nH:].tocsr()
    R = (Ag @ P)[nH:, :].tocsr()                            # E^T G P = G_wc + G_ww P_f
    nW = Gww.shape[0]
    Yr, Yc, Yv = [], [], []
    info = dict(n_blocks=len(blocks), n_singular=0, max_block=0, sing_check=0.0)
    for idx, singular in blocks:
        Gb = Gww[idx][:, idx].tocsc(); Rb = R[idx]
        cols = np.unique(Rb.indices)
        info['max_block'] = max(info['max_block'], len(idx))
        if len(cols) == 0: continue
        rhs = Rb[:, cols].toarray()
        if singular:
            info['n_singular'] += 1
            one = np.ones(len(idx))
            info['sing_check'] = max(info['sing_check'], float(np.abs(Gb @ one).max() / max(abs(Gb).max(), 1e-300)))
            Bm = sp.bmat([[Gb, sp.csc_matrix(one[:, None])], [sp.csc_matrix(one[None, :]), None]]).tocsc()
            Y = spla.splu(Bm).solve(np.vstack([rhs, np.zeros((1, len(cols)))]))[:-1]
        else:
            Y = spla.splu(Gb).solve(rhs)
        rr, cc = np.nonzero(Y)
        Yr.append(idx[rr]); Yc.append(cols[cc]); Yv.append(Y[rr, cc])
    if Yr:
        Y = sp.coo_matrix((np.concatenate(Yv), (np.concatenate(Yr), np.concatenate(Yc))), shape=(nW, nH)).tocsr()
    else:
        Y = sp.csr_matrix((nW, nH))
    J = sp.vstack([P[:nH], P[nH:] - Y]).tocsr()
    J.eliminate_zeros()
    res = Gww @ J[nH:] + Ag[nH:, :nH]
    info['resid_rel'] = float(abs(res).max() / abs(Ag).max()) if res.nnz else 0.0
    info['J_nnz'] = int(J.nnz)
    return J, info


def gamma2(A, J, nH, dense):
    """gamma~^2 = 1 - lambda_min(S, J^T A J) (cosine identity); S = Schur complement on the coarse coordinates."""
    A = sp.csc_matrix(A); J = sp.csr_matrix(J)
    K = (J.T @ (A @ J)).toarray() if dense else (J.T @ (A @ J)).tocsc()
    Aff = A[nH:, nH:].tocsc(); Afc = A[nH:, :nH]
    lu = spla.splu(Aff)
    if dense:
        S = A[:nH, :nH].toarray() - Afc.T @ lu.solve(Afc.toarray())
        S = 0.5 * (S + S.T); K = 0.5 * (K + K.T)
        lam = sla.eigh(S, K, eigvals_only=True, subset_by_index=[0, 0])[0]
        return float(1.0 - lam)
    # lambda_max(K, S) with S^{-1} = (A^{-1})_cc
    luA = spla.splu(A)
    n = A.shape[0]

    def Sinv(x):
        z = np.zeros(n); z[:nH] = x; return luA.solve(z)[:nH]

    def Smv(x):
        return A[:nH, :nH] @ x - Afc.T @ lu.solve(Afc @ x)
    Sop = spla.LinearOperator((nH, nH), matvec=Smv, dtype=float)
    Siop = spla.LinearOperator((nH, nH), matvec=Sinv, dtype=float)
    mu = spla.eigsh(K, k=1, M=Sop, Minv=Siop, which='LA', tol=1e-10, maxiter=5000,
                    return_eigenvectors=False)[0]
    return float(1.0 - 1.0 / mu)


class ImplicitJH:
    """x -> J_H x and y -> J_H^T y without forming J_H (block LU factors of G_ww reused)."""

    def __init__(self, P, Ag, nH, blocks):
        Ag = sp.csr_matrix(Ag); self.P = sp.csr_matrix(P); self.nH = nH
        self.R = (Ag @ self.P)[nH:, :].tocsr(); self.nW = self.R.shape[0]
        self.fac = []
        Gww = Ag[nH:, nH:].tocsr()
        for idx, singular in blocks:
            Gb = Gww[idx][:, idx].tocsc()
            if singular:
                one = sp.csc_matrix(np.ones((len(idx), 1)))
                lu = spla.splu(sp.bmat([[Gb, one], [one.T, None]]).tocsc())
            else:
                lu = spla.splu(Gb)
            self.fac.append((idx, singular, lu))

    def _ginv(self, r, trans=False):              # G_ww^+ restricted to the blocks (symmetric, so trans is the same)
        y = np.zeros(self.nW)
        for idx, singular, lu in self.fac:
            rb = r[idx]
            yb = lu.solve(np.append(rb, 0.0))[:-1] if singular else lu.solve(rb)
            y[idx] = yb
        return y

    def apply(self, x):
        u = self.P @ x; u[self.nH:] -= self._ginv(self.R @ x); return u

    def applyT(self, y):
        return self.P.T @ y - self.R.T @ self._ginv(y[self.nH:])


def gamma2_implicit(A, JH, nH):
    """As gamma2(..., dense=False) with K applied as J^T (A (J x))."""
    A = sp.csc_matrix(A); Aff = A[nH:, nH:].tocsc(); Afc = A[nH:, :nH]
    lu = spla.splu(Aff); luA = spla.splu(A); n = A.shape[0]

    def Sinv(x):
        z = np.zeros(n); z[:nH] = x; return luA.solve(z)[:nH]

    def Smv(x):
        return A[:nH, :nH] @ x - Afc.T @ lu.solve(Afc @ x)
    Kop = spla.LinearOperator((nH, nH), matvec=lambda x: JH.applyT(A @ JH.apply(x)), dtype=float)
    Sop = spla.LinearOperator((nH, nH), matvec=Smv, dtype=float)
    Siop = spla.LinearOperator((nH, nH), matvec=Sinv, dtype=float)
    mu = spla.eigsh(Kop, k=1, M=Sop, Minv=Siop, which='LA', tol=1e-10, maxiter=5000, return_eigenvectors=False)[0]
    return float(1.0 - 1.0 / mu)
