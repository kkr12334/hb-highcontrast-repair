"""Regression tests for enclose_rev2.py: the mean term of type-0 blocks and the canonical matrix digest.
Pure NumPy/SciPy (no cvxopt).  Usage: python test_enclose_rev2.py  (PASS/FAIL lines; exit 1 on any FAIL)."""
import sys
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sp

import _env  # noqa: F401
import enclose_rev1 as E1
import enclose_rev2 as E2

FAILS = []
U = E2.U


def rec(name, ok, **kw):
    print(('PASS ' if ok else 'FAIL ') + name, kw, flush=True)
    if not ok:
        FAILS.append(name)


def brute_mean(P, J, nH, blocks):
    """Reference: dense, exact rational, every coarse column."""
    Pd = P.toarray()[nH:]; Jd = J.toarray()[nH:]
    tot = Fr(0)
    for idx, singular in blocks:
        if not singular:
            continue
        for c in range(P.shape[1]):
            s = sum(Fr(float(Pd[i, c])) for i in idx) - sum(Fr(float(Jd[i, c])) for i in idx)
            tot += s * s / len(idx)
    return tot


def tight(got, exact):
    """got is the smallest float >= exact (one rounding up), or 0.0 when exact is 0."""
    if exact == 0:
        return got == 0.0
    return Fr(got) >= exact and (Fr(float(np.nextafter(got, -np.inf))) < exact)


# 1. the two-row case of the review: one type-0 block of two detail rows, coarse column 4; exact value 1/128
nH = 5
P = sp.lil_matrix((7, nH)); P[:nH] = sp.eye(nH); P[nH:, 4] = 0.5
J = P.copy(); J[5, 4] = 0.625
P, J = P.tocsr(), J.tocsr()
blocks = [(np.array([0, 1]), True)]
got = E2.mean_part_sq(P, J, nH, blocks); old = E1.mean_part_sq(P, J, nH, blocks)
rec('two-row case: revision 2 equals 1/128', got == 1 / 128, got=got)
rec('two-row case: revision 1 understated it (the defect)', Fr(old) < Fr(1, 128), rev1=old)

# 2. high-numbered coarse columns, unsorted block rows, a column present only in J-hat, a non-singular block ignored
nH = 50; nW = 12
P = sp.lil_matrix((nH + nW, nH)); P[:nH] = sp.eye(nH)
for i in range(nW):
    P[nH + i, 40 + (i % 8)] = 0.5; P[nH + i, 41 + (i % 8)] = 0.5
J = P.copy()
J[nH + 7, 47] = 0.5 + 2.0 ** -20; J[nH + 9, 49] = 0.5 - 3.0 * 2.0 ** -30; J[nH + 3, 49] = 2.0 ** -40
J[nH + 2, 45] = 0.25                                                     # in a non-singular block: must not count
P, J = P.tocsr(), J.tocsr()
blocks = [(np.array([9, 3, 7]), True), (np.array([2, 5]), False), (np.array([11, 0, 4, 6]), True)]
exact = brute_mean(P, J, nH, blocks); got = E2.mean_part_sq(P, J, nH, blocks)
rec('high-numbered columns 47 and 49: rounded-up exact value', exact > 0 and tight(got, exact),
    got=got, exact=float(exact))
rec('high-numbered columns: revision 1 missed them', Fr(E1.mean_part_sq(P, J, nH, blocks)) < exact,
    rev1=E1.mean_part_sq(P, J, nH, blocks))

# 3. random property test against the dense exact reference
rng = np.random.default_rng(20261209)
worst = 0.0; ok_all = True
for trial in range(200):
    nH = int(rng.integers(3, 40)); nW = int(rng.integers(2, 30))
    P = sp.random(nH + nW, nH, density=0.2, random_state=rng, format='lil')
    P[:nH] = sp.eye(nH)
    J = P.copy().tocsr().astype(float).tolil()
    for _ in range(int(rng.integers(0, 6))):
        i = nH + int(rng.integers(0, nW)); c = int(rng.integers(0, nH))
        J[i, c] = float(J[i, c]) + float(rng.choice([1.0, -1.0])) * 2.0 ** -int(rng.integers(1, 60))
    P, J = P.tocsr(), J.tocsr()
    perm = rng.permutation(nW); cut = sorted(rng.choice(np.arange(1, nW), size=min(2, nW - 1), replace=False))
    parts = np.split(perm, cut)
    blocks = [(p, bool(rng.integers(0, 2))) for p in parts if len(p)]
    exact = brute_mean(P, J, nH, blocks); got = E2.mean_part_sq(P, J, nH, blocks)
    if not tight(got, exact):
        ok_all = False
        print('  mismatch in trial', trial, got, float(exact))
    worst = max(worst, float(Fr(got) - exact))
rec('200 random cases: one rounding up of the exact value', ok_all, largest_excess=worst)

# 4. canonical digest: invariant to storage, sensitive to one ulp
A = sp.random(30, 20, density=0.3, random_state=np.random.default_rng(1), format='coo')
B = sp.coo_matrix((np.concatenate([A.data / 2, A.data / 2, [0.0, -0.0]]),
                   (np.concatenate([A.row, A.row, [0, 1]]), np.concatenate([A.col, A.col, [0, 1]]))), shape=A.shape)
Cs = sp.csc_matrix(A)
d0 = E2.canonical_digest(A)
rec('digest: same matrix in COO, CSC, with duplicates and explicit zeros', d0 == E2.canonical_digest(B) ==
    E2.canonical_digest(Cs) == E2.canonical_digest(A.tocsr()))
A2 = A.tocsr(copy=True); A2.data[0] = np.nextafter(A2.data[0], np.inf)
rec('digest: one ulp in one entry changes it', E2.canonical_digest(A2) != d0)
rec('digest: shape is part of it', E2.canonical_digest(sp.csr_matrix((30, 21))) != E2.canonical_digest(sp.csr_matrix((30, 20))))

sys.exit(1 if FAILS else 0)
