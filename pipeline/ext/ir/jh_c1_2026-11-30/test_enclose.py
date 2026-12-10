"""Checks for enclose.py.  Usage: python test_enclose.py  (prints PASS/FAIL lines; exit 1 on any FAIL)."""
import math, sys, time
from fractions import Fraction as Fr
import numpy as np, scipy.sparse as sp
import _env  # noqa: F401
import gateA_lib as L, gateA_dev as D
import enclose as En

FAILS = []


def rec(name, ok, **kw):
    print(('PASS ' if ok else 'FAIL ') + name, kw, flush=True)
    if not ok: FAILS.append(name)


def galerkin_exact(M, P):
    P = sp.csr_matrix(P); rows = {i: list(zip(P.indices[P.indptr[i]:P.indptr[i + 1]], P.data[P.indptr[i]:P.indptr[i + 1]]))
                                  for i in range(P.shape[0])}
    out = {}
    for (i, j), v in M.items():
        for a, pa in rows[i]:
            for b, pb in rows[j]:
                out[(a, b)] = out.get((a, b), 0) + Fr(pa) * Fr(pb) * v
    return {k: v for k, v in out.items() if v != 0}


G = L.view_for('channels', 1e2); EM = En.ExactMesh(G)
mask = L.mask_of('barriers', 44003)
keep4 = G.keep[G.Lk].astype(np.int64)
assert np.all(np.isin(np.unique(G.H.P[G.Lk].data), [0.5, 1.0]))
for j in (1, 2, 3):
    Ahat = sp.csr_matrix(D.fine_operator(G, np.ones(len(keep4)), j))
    Ex = EM.level(j + 1, keep4)
    dn = En.norm2_up(En.diff_abs(Ahat, Ex))
    rec(f'stored A_1 close to exact Galerkin, pair {j}', dn < 1e-12, dA_norm=dn,
        sym=bool(abs(Ahat - Ahat.T).max() == 0))
# certify_lmin soundness on a matrix with known spectrum
n = 300; T = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocsr()
lam = 2 - 2 * math.cos(math.pi / (n + 1))
ok1, _ = En.certify_lmin(T, 0.99 * lam); ok2, _ = En.certify_lmin(T, 1.01 * lam)
rec('certify_lmin: below true lambda_min certifies, above does not', ok1 and not ok2, lam=lam)
lo = En.certified_lmin_lower(T); rec('certified_lmin_lower <= true value', lo is not None and lo < lam, lo=lo)
# transfer: no perturbation returns (just above) theta; monotone in rho and eta
t0 = En.transfer(0.8, 0.0, 0.0); t1 = En.transfer(0.8, 1e-6, 0.0); t2 = En.transfer(0.8, 0.0, 1e-6)
rec('transfer(theta,0,0) >= theta, small; increasing in rho, eta', 0.8 <= t0 < 0.8 + 1e-14 and t1 > t0 and t2 > t0,
    t0=t0, t1=t1, t2=t2)
sys.exit(1 if FAILS else 0)
