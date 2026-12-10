"""Exact-pair enclosure for the J_H certificate at C = 1 -- revision 2 (9 Dec 2026).

Identical to enclose_rev1.py except for two additions:

1. mean_part_sq() is corrected.  In enclose.py and enclose_rev1.py it converted each singular (type-0) block to CSC
   and used its .indices as column numbers; CSC stores ROW indices there, so the routine could skip every coarse
   column whose mean discrepancy is nonzero (found in an independent review, 9 Dec 2026).  It now takes the active
   columns from the CSC column pointers (indptr) of the block of P and of J-hat, forms each column sum and the total
   in exact rational arithmetic on the stored binary64 entries, and rounds the total up once.
2. canonical_digest(): the SHA-256 of a sparse matrix's canonical CSR representation, so that the matrix on which
   the stored-pair certificate and the transfer were computed can be identified afterwards.

Everything else (exact assembly, rho, the residual and Frobenius bounds, Gershgorin bound, transfer) is imported
unchanged from enclose_rev1.py.
"""
import hashlib
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sp

import _env  # noqa: F401
from enclose_rev1 import *  # noqa: F401,F403  (unchanged parts)
from enclose_rev1 import U, frac_up, up  # noqa: F401  (explicit, for readers and linters)


def mean_part_sq(P, J, nH, blocks):
    """Upper bound on sum over singular blocks b and coarse columns c of (1^T (P_b - J-hat_b) e_c)^2 / n_b.

    On a type-0 block J_H keeps the component mean of P, so this is the squared Frobenius norm of the component of
    (J_H - J-hat)_b along the constants.  The columns are those with a stored entry in P_b or J-hat_b (from the CSC
    column pointers); sums are exact rationals of the binary64 entries; the result is rounded up once."""
    Pd = sp.csc_matrix(P[nH:]); Jd = sp.csc_matrix(J[nH:])
    if Pd.shape != Jd.shape:
        raise ValueError(f'P and J-hat detail blocks differ in shape: {Pd.shape} vs {Jd.shape}')
    total = Fr(0)
    for idx, singular in blocks:
        if not singular:
            continue
        idx = np.asarray(idx, dtype=np.int64); nb = len(idx)
        if nb == 0:
            continue
        Pb = Pd[idx].tocsc(); Jb = Jd[idx].tocsc()
        cols = np.flatnonzero(np.diff(Pb.indptr) + np.diff(Jb.indptr))
        for c in cols:
            s = sum((Fr(float(x)) for x in Pb.data[Pb.indptr[c]:Pb.indptr[c + 1]]), Fr(0))
            s -= sum((Fr(float(x)) for x in Jb.data[Jb.indptr[c]:Jb.indptr[c + 1]]), Fr(0))
            if s:
                total += s * s / nb
    return frac_up(total) if total else 0.0


def canonical_digest(M):
    """SHA-256 of the canonical CSR form of M: duplicates summed, explicit zeros (including -0.0) dropped, column
    indices sorted in each row; hashed as shape, indptr and indices (int64, little-endian) and data (float64,
    little-endian), in that order."""
    C = sp.csr_matrix(M, copy=True)
    C.sum_duplicates(); C.eliminate_zeros(); C.sort_indices()
    h = hashlib.sha256()
    h.update(np.asarray(C.shape, dtype='<i8').tobytes())
    h.update(np.ascontiguousarray(C.indptr, dtype='<i8').tobytes())
    h.update(np.ascontiguousarray(C.indices, dtype='<i8').tobytes())
    h.update(np.ascontiguousarray(C.data, dtype='<f8').tobytes())
    return h.hexdigest()
