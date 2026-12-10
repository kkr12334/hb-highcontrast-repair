"""Independent exact oracle for small fixtures: exact integer / rational arithmetic on the stored floats.

Every float64 is a dyadic rational, so after multiplication by powers of two all inputs are integers.
exact_M_int  integer matrix  K * M_target(theta)  with an exact positive scale K (so PD-equivalent).
exact_pd     Bareiss fraction-free elimination: all leading principal minors > 0  <=>  PD (Sylvester).
exact_H      S R^T M_target R S as exact Fractions, for the certifier's float scaling S and integer R.
check_bound  entrywise |H-hat_s - H*_s| <= Es exactly.
exact_pd_fraction  slow Fraction LDL^T, used only to cross-check exact_pd on a few cases.
"""
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sp


def _dense(M):
    return M.toarray() if sp.issparse(M) else np.asarray(M, dtype=float)


def _to_int(M):
    """Integer matrix X and power-of-two denominator q with M = X / q exactly."""
    Md = _dense(M)
    q = 1
    for x in Md.ravel():
        if x != 0:
            q = max(q, x.as_integer_ratio()[1])
    X = [[int(Fr(float(x)) * q) for x in row] for row in Md]
    return X, q


def _mm(A, B):
    n, m, p = len(A), len(B), len(B[0])
    Bt = list(zip(*B))
    out = []
    for i in range(n):
        Ai = A[i]; nzk = [k for k in range(m) if Ai[k]]
        out.append([sum(Ai[k] * Bt[j][k] for k in nzk) for j in range(p)])
    return out


def _tr(A):
    return [list(r) for r in zip(*A)]


def exact_M_int(A, J, nH, theta):
    """Returns (Mint, scale) with Mint = scale * M_target(theta) exactly, scale > 0 (Fraction)."""
    Ai, qA = _to_int(A); n = len(Ai)
    A2 = [[Ai[i][j] + Ai[j][i] for j in range(n)] for i in range(n)]          # = 2 qA A_sym
    Ji, qJ = _to_int(J)
    T = [Ji[i] + [qJ if (i >= nH and i - nH == r) else 0 for r in range(n - nH)] for i in range(n)]   # qJ [J, E]
    Mu = _mm(_tr(T), _mm(A2, T))                                               # 2 qA qJ^2 T^T A_sym T
    pt, qt = float(theta).as_integer_ratio()
    M = [[(pt if (i >= nH and j >= nH) else qt) * Mu[i][j] for j in range(n)] for i in range(n)]
    return M, Fr(2 * qA * qJ * qJ * qt)


def exact_pd(Mint):
    """Bareiss: True iff every leading principal minor is positive."""
    A = [row[:] for row in Mint]; n = len(A); prev = 1
    for k in range(n):
        if A[k][k] <= 0:
            return False, k
        akk = A[k][k]
        for i in range(k + 1, n):
            aik = A[i][k]
            for j in range(k + 1, n):
                A[i][j] = (akk * A[i][j] - aik * A[k][j]) // prev
        prev = akk
    return True, None


def exact_H(Mint, scale, R, s):
    """H*_s = S R^T M_target R S as Fractions."""
    Ri, qR = _to_int(R)
    assert qR == 1
    X = _mm(_tr(Ri), _mm(Mint, Ri))
    sf = [Fr(float(x)) for x in s]
    n = len(X)
    return [[sf[i] * sf[j] * Fr(X[i][j]) / scale for j in range(n)] for i in range(n)]


def check_bound(Hs_hat, Hstar, Es, tau=0.0):
    """Exact check of the revision-1 contract |H-hat_s - H*_s|_ij <= (E_s)_ij + tau_s at every (i, j), stored or not.
    tau = 0 checks the pure entrywise contract of revision 0."""
    Hh = _dense(Hs_hat); Eb = _dense(Es); n = len(Hh); t = Fr(float(tau))
    worst, bad = Fr(0), 0
    for i in range(n):
        for j in range(n):
            h = Fr(float(Hh[i][j]))
            err = abs(h - Hstar[i][j])
            if err == 0:
                continue
            b = Fr(float(Eb[i][j])) + t
            if b == 0 or err > b:
                bad += 1; continue
            r = err / b
            if r > worst:
                worst = r
    return bad == 0, float(worst), bad


def exact_pd_fraction(A, J, nH, theta):
    """Independent slow route: Fraction matrices and LDL^T (cross-check only)."""
    Ad = _dense(A); Jd = _dense(J); n = Ad.shape[0]
    Af = [[Fr(float(x)) for x in r] for r in Ad]
    As = [[(Af[i][j] + Af[j][i]) / 2 for j in range(n)] for i in range(n)]
    Jf = [[Fr(float(x)) for x in r] for r in Jd]
    T = [Jf[i] + [Fr(1) if (i >= nH and i - nH == r) else Fr(0) for r in range(n - nH)] for i in range(n)]
    M = _mm(_tr(T), _mm(As, T))
    th = Fr(float(theta))
    for i in range(nH, n):
        for j in range(nH, n):
            M[i][j] *= th
    for k in range(n):
        if M[k][k] <= 0:
            return False
        for i in range(k + 1, n):
            if M[i][k] == 0: continue
            f = M[i][k] / M[k][k]
            for j in range(k + 1, n):
                if M[k][j]: M[i][j] -= f * M[k][j]
    return True
