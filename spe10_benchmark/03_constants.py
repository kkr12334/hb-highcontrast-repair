"""Step 3: constants (PROTOCOL_SPE10.md, section 4.2), Placements A and B.

gamma^2_C(P) and gt^2_C(J_H) on the 33-point grid C = 10^(8 i/32); monotonicity of gt^2_C(J_H); hypothesis residual
of J_H; gt^2_C(J_*) at C = 1 and 1e8 (Proposition 6.7); the Theorem 6.8 diagnostic (1 - gt^2_1(J_H))(1 + m Lambda).
Dense binary64 estimates through the cosine identity (not certificates). Writes CONSTANTS.json.
Usage: python 03_constants.py
"""
import json, os, time
import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla
import spe10_setup as U
import spe10lib as S

GRID = [10.0 ** (8 * i / 32) for i in range(33)]


def schur(A, nH):
    Acc = A[:nH, :nH].toarray(); Acf = A[:nH, nH:]; Aff = A[nH:, nH:].tocsc()
    X = spla.splu(Aff).solve(Acf.T.toarray())
    Sm = Acc - Acf @ X
    return 0.5 * (Sm + Sm.T)


def gt2(Sm, A, J):
    """1 - lambda_min(S, J^T A J) (cosine identity)."""
    B = J.T @ (A @ J); B = 0.5 * (B + B.T)
    return float(1.0 - sla.eigh(Sm, B, eigvals_only=True, subset_by_index=[0, 0])[0])


def jstar(c, J):
    """J_* = J_H - E Z0 (Z0^T L_ww Z0)^{-1} Z0^T E^T L J_H, Z0 = unit vectors at the detail vertices in no high element
    (no type-0 components occur here, Section 3 of the protocol)."""
    nH = c.nH
    inblk = np.zeros(c.m.nw, bool)
    for idx, sing in c.blocks:
        assert not sing
        inblk[idx] = True
    w0 = nH + np.nonzero(~inblk)[0]
    L = c.Alo.tocsr()
    L00 = L[w0][:, w0].tocsc()
    rhs = (L @ J)[w0]
    Js = J.copy(); Js[w0] -= spla.splu(L00).solve(rhs)
    return Js, len(w0)


def run(placement, Kx, pred):
    t0 = time.time()
    c = U.Case(placement, Kx, pred); nH = c.nH
    J = c.JH.toarray(); P = c.P.toarray()
    Gd = c.G.tocsr()
    res = Gd[nH:, nH:] @ J[nH:] + Gd[nH:, :nH].toarray()
    out = dict(placement=placement, d=c.counts['d'], J_nnz=int(c.JH.nnz), n_blocks=len(c.blocks),
               max_block=c.jh_info['max_block'], resid_max_abs=float(np.abs(res).max()),
               resid_rel=c.jh_info['resid_rel'], G_max_abs=float(abs(Gd).max()), rows=[])
    Js, n0 = jstar(c, J); out['n_W0'] = n0
    for C in GRID:
        t1 = time.time()
        A = c.A(C); Sm = schur(A, nH)
        row = dict(C=C, gamma2_P=gt2(Sm, A, P), gt2_JH=gt2(Sm, A, J))
        if C in (1.0, 1e8):
            row['gt2_Jstar'] = gt2(Sm, A, Js)
        row['seconds'] = time.time() - t1
        out['rows'].append(row)
        print(placement, f'C={C:.3g}', {k: v for k, v in row.items() if k != 'C'}, flush=True)
    g = np.array([r['gt2_JH'] for r in out['rows']])
    out['monotone_JH'] = bool(np.all(np.diff(g) <= 1e-12))
    out['max_increase_JH'] = float(np.diff(g).max())
    lm = S.lambda_m(c.m, c.high)
    out['Lambda'], out['m'] = lm['Lambda'], lm['m']
    out['thm68_diag'] = (1.0 - g[0]) * (1.0 + lm['m'] * lm['Lambda'])
    out['seconds'] = time.time() - t0
    print(placement, {k: out[k] for k in ('monotone_JH', 'max_increase_JH', 'thm68_diag', 'resid_max_abs', 'J_nnz')},
          flush=True)
    return out


def main():
    pred = U.prediction()
    Kx, _ = S.load_perm(U.DATA)
    res = dict(prediction_sha256=U._sha(os.path.join(U.HERE, 'PREDICTION.json')), layer=pred['layer'],
               threshold_mD=pred['threshold_mD'], grid=GRID, placements={},
               versions=dict(numpy=np.__version__, scipy=__import__('scipy').__version__))
    for p in ('A', 'B'):
        res['placements'][p] = run(p, Kx, pred)
    json.dump(res, open(os.path.join(U.HERE, 'CONSTANTS.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
