"""Exact-pair enclosure for the J_H certificate at C = 1 -- revision 1 (1 Dec 2026, audit).

Changes vs enclose.py (frozen, used by the registered run): (1) the rounding count k of the residual bound covers
the rows of |G-hat - G| as well as of G-hat; (2) absolute underflow terms are added to the residual bound and to the
Frobenius sums; (3) gershgorin_up() bounds lambda_max of the symmetric part with row AND column sums.


Transfer lemma (Paper2_HB_NLAA/CERT_JH_C1_PROTOCOL_DRAFT_2026-11-30.md, section 3a):
  if gamma~^2(J-hat; A-hat) < theta (certified on the stored pair), rho >= ||A_1 - A-hat||_2 / lambda_min(A-hat) < 1,
  and eta^2 >= max_v a-hat(delta v)/E-hat(v) with delta = J_H - J-hat, then
  gamma~^2_1(J_H; A_1) <= 1 - (1-rho)/(1+rho) * (1/sqrt(1-theta) + eta)^-2.

Exact objects: the forms of the stored hierarchy, in exact rational arithmetic.  Level L_k = 4 (and level 5) are
assembled exactly from the stored binary64 vertex coordinates; lower levels are the exact Galerkin restrictions
Q^T M Q with the stored prolongations (entries 0, 1/2, 1), which is what the stored matrices approximate.  (The
stored coordinates are not exactly nested: a binary64 midpoint can be rounded, so direct exact assembly on a coarser
level differs from the Galerkin product by about 1e-15 relative.)
Every float bound below is rounded upward (upper_factor, nextafter); Rump's test is the certifier's own.
"""
import math
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import _env  # noqa: F401
import icc_cert as IC

U = IC.U


def up(x):
    return float(np.nextafter(float(x), np.inf))


def frac_up(q):
    """Smallest float >= the nonnegative rational q (float() rounds to nearest; step up once)."""
    f = float(q)
    return f if Fr(f) >= q else up(f)


# ---------------------------------------------------------------- exact assembly
class ExactMesh:
    def __init__(self, G):
        self.G = G
        c = G.coords
        k = max(Fr(float(x)).denominator.bit_length() - 1 for x in c.ravel())
        self.X = [int(Fr(float(x)) * (1 << k)) for x in c[:, 0]]
        self.Y = [int(Fr(float(y)) * (1 << k)) for y in c[:, 1]]

    def level(self, lev, w_Lk):
        """Exact matrix of the integer coefficient w (on level-L_k elements) on the free nodes of level lev: direct
        assembly for lev >= L_k, exact Galerkin restriction of the level-L_k matrix below."""
        G = self.G; Lk = G.Lk
        if lev >= Lk: return self.matrix(lev, w_Lk)
        M = self.matrix(Lk, w_Lk)
        for k in range(Lk, lev, -1): M = galerkin_exact(M, G.H.P[k])
        return M

    def matrix(self, lev, w_Lk):
        """Exact direct assembly {(i,j): Fraction} on the free nodes of level lev >= L_k."""
        G = self.G; Lk = G.Lk
        assert lev >= Lk, 'below L_k use level() (exact Galerkin)'
        el = G.elem[lev]; loc = G.loc[lev]
        wsum = np.asarray(w_Lk, dtype=np.int64)[np.arange(len(el)) // 4 ** (lev - Lk)]
        den4 = 1
        acc = {}
        X, Y = self.X, self.Y
        for t in np.nonzero(wsum)[0]:
            e = el[t]; li = [int(loc[v]) for v in e]
            if max(li) < 0: continue
            xs = [X[v] for v in e]; ys = [Y[v] for v in e]
            det = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
            ex = (xs[2] - xs[1], xs[0] - xs[2], xs[1] - xs[0]); ey = (ys[2] - ys[1], ys[0] - ys[2], ys[1] - ys[0])
            den = 2 * abs(det) * den4; wt = int(wsum[t])
            for a in range(3):
                if li[a] < 0: continue
                for b in range(3):
                    if li[b] < 0: continue
                    key = (li[a], li[b])
                    acc[key] = acc.get(key, 0) + Fr(wt * (ex[a] * ex[b] + ey[a] * ey[b]), den)
        return acc


def galerkin_exact(M, P):
    """Exact Q^T M Q for a rational matrix M (dict) and a float matrix P with exactly representable entries."""
    P = sp.csr_matrix(P)
    rows = [list(zip(P.indices[P.indptr[i]:P.indptr[i + 1]].tolist(), [Fr(x) for x in P.data[P.indptr[i]:P.indptr[i + 1]]]))
            for i in range(P.shape[0])]
    out = {}
    for (i, j), v in M.items():
        if v == 0: continue
        for a, pa in rows[i]:
            pv = pa * v
            for b, pb in rows[j]:
                out[(a, b)] = out.get((a, b), 0) + pv * pb
    return {k: v for k, v in out.items() if v != 0}


def diff_abs(stored, exact):
    """|stored - exact| entrywise, rounded up, as a sparse float matrix (pattern = union)."""
    S = sp.coo_matrix(stored); sd = {(int(i), int(j)): float(v) for i, j, v in zip(S.row, S.col, S.data)}
    keys = set(sd) | set(exact)
    r, c, v = [], [], []
    for k in keys:
        d = abs(Fr(sd.get(k, 0.0)) - exact.get(k, 0))
        if d:
            r.append(k[0]); c.append(k[1]); v.append(frac_up(d))
    return sp.csr_matrix((v, (r, c)), shape=stored.shape)


def norm2_up(M):
    """Upper bound on ||M||_2 for a nonnegative float matrix (sqrt(||M||_1 ||M||_inf), rounded up)."""
    M = sp.csr_matrix(M)
    if M.nnz == 0: return 0.0
    k = int(max(np.diff(M.indptr).max(), np.diff(M.tocsc().indptr).max()))
    r = float(np.asarray(M.sum(1)).max()) * IC.upper_factor(k)
    c = float(np.asarray(M.sum(0)).max()) * IC.upper_factor(k)
    return up(math.sqrt(up(r * c)))


# ---------------------------------------------------------------- certified lower bound on lambda_min
def certify_lmin(H, c0, err2=0.0, backend='cvxopt'):
    """True only if lambda_min(H_exact) > c0 is proved, where H is a stored symmetric float matrix and
    ||H_exact - H||_2 <= err2.  Test: Rump (Cor. 2.4, bound III with factor-pattern counts) on H - (c0 + err2) I."""
    H0 = sp.csr_matrix(H); H = (sp.tril(H0) + sp.tril(H0, -1).T).tocsr(); n = H.shape[0]
    asym = abs(H0 - H0.T)
    err2 = up(err2 + (norm2_up(asym) if asym.nnz else 0.0))           # lower copy vs (H + H^T)/2
    s = up((c0 + err2) * (1 + 2 * U))
    Hs = H.tolil(copy=True); d0 = H.diagonal(); d1 = IC.prev_float(d0 - s); Hs.setdiag(d1); Hs = Hs.tocsr()
    assert np.all(d1 <= d0 - s)
    try:
        p, t, _ = IC.factor_pattern_counts(Hs, backend)
    except ArithmeticError:
        return False, 'unshifted factorization failed'
    hd = Hs.diagonal()
    if not np.all(hd > 0): return False, 'nonpositive diagonal'
    Mterm = 3.0 * (2.0 * n + float(hd.max())) * n * IC.ETA * (1 + 8 * U)
    beta = np.array([IC.gam(int(ti) + 2) for ti in t])
    cR = (float((beta * hd[p] / (1 - beta)).sum()) * IC.upper_factor(n) + Mterm) * (1 + 8 * U)
    if not cR < 0.5 * hd.min(): return False, 'Rump shift too large'
    At = Hs.tolil(copy=True); d2 = IC.prev_float(hd - cR); At.setdiag(d2); At = At.tocsr()
    assert np.all(At.diagonal() <= hd - cR)
    ok, why = IC.chol_test(At, p, backend)
    return bool(ok), why


def lmin_est(H):
    H = sp.csc_matrix(H)
    if H.shape[0] <= 3000:
        import scipy.linalg as sla
        return float(sla.eigvalsh(H.toarray(), subset_by_index=[0, 0])[0])
    return float(spla.eigsh(H, k=1, sigma=0.0, which='LM', return_eigenvectors=False)[0])


def certified_lmin_lower(H, err2=0.0):
    """Largest of c0 in {0.9, 0.5, 0.25, 0.1} * estimate that certifies; None if none does."""
    e = lmin_est(H)
    for f in (0.9, 0.5, 0.25, 0.1):
        c0 = f * e - err2
        if c0 <= 0: continue
        ok, _ = certify_lmin(H, c0, err2)
        if ok: return c0
    return None


# ---------------------------------------------------------------- the pair-level and case-level quantities
def rho_bound(Ahat, A_exact):
    """rho >= ||A_1 - A-hat||_2 / lambda_min(A-hat), with a certified lambda_min lower bound."""
    D = diff_abs(Ahat, A_exact); dn = norm2_up(D)
    lo = certified_lmin_lower(Ahat)
    if lo is None: return None, dict(dA_norm=dn, lmin_lower=None)
    return up(dn / lo * (1 + 2 * U)), dict(dA_norm=dn, lmin_lower=lo)


def delta_bound(Ghat, G_exact, J, nH, blocks):
    """Upper bound on ||J_H - J-hat||_F.  On each block b, G_bb (J_H - J-hat)_b = -r_b with r = (G J-hat)_W (exact);
    nonsingular: ||delta_b||_F <= ||r_b||_F / l_b; singular (type-0): split along 1 and its complement."""
    Ghat = sp.csr_matrix(Ghat); J = sp.csr_matrix(J)
    DG = diff_abs(Ghat, G_exact)
    k = int(max(np.diff(Ghat.indptr).max(), np.diff(DG.indptr).max() if DG.nnz else 0)) + 1
    Jabs = abs(J); Gabs = abs(Ghat)
    rhat = (Ghat @ J)[nH:].tocsr()
    bound = (abs(rhat) + (DG @ Jabs)[nH:] + IC.gam(k) * (Gabs @ Jabs)[nH:]).tocsr()
    bound = bound * IC.upper_factor(k + 4)
    bound.data = bound.data + (3 * k + 8) * IC.ETA                        # absolute (underflow) terms
    tot = 0.0; info = []
    Gww = Ghat[nH:, nH:].tocsr(); DGww = DG[nH:, nH:].tocsr()
    for idx, singular in blocks:
        rb = bound[idx]
        Fb = up(math.fsum((rb.data ** 2).tolist()) * (1 + 4 * U) + rb.nnz * IC.ETA) if rb.nnz else 0.0
        Gb = Gww[idx][:, idx]; eb = norm2_up(DGww[idx][:, idx])
        if singular:
            nb = len(idx); w = float(np.trace(Gb.toarray())) / nb if nb <= 3000 else float(Gb.diagonal().sum()) / nb
            Hb = sp.csr_matrix(Gb.toarray() + w / nb)                      # G_bb + (w/n) 1 1^T, formed in float
            err = up(eb + nb * U * (abs(Hb).max()) * 2)                    # formation error of the rank-one term
            lo = certified_lmin_lower(Hb, err)
            # mean part: 1^T (J_H - J-hat)_b = 1^T (P_b - J-hat_b) per column, computed below by the caller's P
            info.append(dict(n=int(nb), singular=True, lmin_lower=lo))
            if lo is None: return None, info
            tot = up(tot + up(Fb / (lo * lo)) * (1 + 4 * U))
        else:
            lo = certified_lmin_lower(Gb, eb)
            info.append(dict(n=int(len(idx)), singular=False, lmin_lower=lo, F=Fb))
            if lo is None: return None, info
            tot = up(tot + up(Fb / (lo * lo)) * (1 + 4 * U))
    return tot, info                                                      # bound on ||delta_perp||_F^2


def mean_part_sq(P, J, nH, blocks):
    """sum over singular blocks and columns of (1^T (P_b - J-hat_b))^2 / n_b, rounded up (exact sums by fsum)."""
    P = sp.csc_matrix(P[nH:]); J = sp.csc_matrix(J[nH:]); tot = 0.0
    for idx, singular in blocks:
        if not singular: continue
        Pb = P[idx].tocsc(); Jb = J[idx].tocsc(); nb = len(idx)
        for c in np.unique(np.concatenate([Pb.indices, Jb.indices])):
            vals = Pb[:, c].data.tolist() + (-Jb[:, c].data).tolist()
            s = abs(math.fsum(vals)) * (1 + 2 * U)
            tot = up(tot + up(s * s / nb * (1 + 4 * U)))
    return tot


def gershgorin_up(A):
    """Upper bound on lambda_max((A + A^T)/2): max over rows and columns of the absolute sums, rounded up."""
    A = sp.csr_matrix(A); k = int(max(np.diff(A.indptr).max(), np.diff(A.tocsc().indptr).max()))
    r = float(np.asarray(abs(A).sum(1)).max()); c = float(np.asarray(abs(A).sum(0)).max())
    return up(max(r, c) * IC.upper_factor(k))


def transfer(theta, rho, eta):
    """Upper bound on gamma~^2_1(J_H; A_1) from the transfer lemma (computed with outward rounding)."""
    if rho is None or eta is None or not rho < 1: return None
    assert theta >= 0.5, '1 - theta must be exact (Sterbenz)'
    a = up(1.0 / math.sqrt(1.0 - theta) * (1 + 4 * U) + eta)
    q = (1.0 - rho) / (1.0 + rho) * (1 - 4 * U) / (a * a * (1 + 4 * U))
    return up(1.0 - q * (1 - 4 * U))
