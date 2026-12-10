"""Step 2: count and spectrum (PROTOCOL_SPE10.md, section 4.1), Placements A and B.

Numerical nullities of p = J_H^T G J_H and G_H = P^T G P against dim X and dim Y of the prediction; for
C = 1e0, ..., 1e8 the d + 5 smallest eigenvalues mu_k = 1 - lambda_k(K) of the pencil (S_C, A_H,C), with backward
errors, and the checks (i)-(iii). Writes SPECTRUM.json.  Usage: python 02_spectrum.py
"""
import json, math, os, time
import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla
import spe10_setup as U
import spe10lib as S

CS = [10.0 ** k for k in range(9)]


def schur(A, nH):
    Acc = A[:nH, :nH].toarray(); Acf = A[:nH, nH:]; Aff = A[nH:, nH:].tocsc()
    X = spla.splu(Aff).solve(Acf.T.toarray())
    Sm = Acc - Acf @ X
    return 0.5 * (Sm + Sm.T)


def lmax(M):
    return float(spla.eigsh(M, k=1, which='LA', return_eigenvectors=False, tol=1e-12)[0])


def nullity(M, rtol=1e-9):
    w = np.linalg.eigvalsh(0.5 * (M + M.T)); top = float(w.max()); cut = rtol * top
    k = int((w < cut).sum())
    return dict(nullity=k, cut=cut, largest_zero=float(w[k - 1]) if k else None,
                smallest_nonzero=float(w[k]) if k < len(w) else None, lambda_max=top)


def run(placement, Kx, pred):
    t0 = time.time()
    c = U.Case(placement, Kx, pred)
    d, nH = c.counts['d'], c.nH
    J = c.JH.toarray(); P = c.P.toarray(); G = c.G
    pmat = J.T @ (G @ J); GH = P.T @ (G @ P)
    nx, ny = nullity(pmat), nullity(GH)
    out = dict(placement=placement, d=d, nZ=c.counts['nZ'], n_f=c.counts['n_f'], n_c=c.counts['n_c'],
               dimX_comb=c.counts['dimX'], dimY_comb=c.counts['dimY'], dimX_num=nx, dimY_num=ny,
               dimX_match=nx['nullity'] == c.counts['dimX'], dimY_match=ny['nullity'] == c.counts['dimY'],
               jh_info=c.jh_info, rows=[])
    k_want = d + 5
    for C in CS:
        t1 = time.time()
        A = c.A(C)
        Sm = schur(A, nH); AH = P.T @ (A @ P); AH = 0.5 * (AH + AH.T)
        mu, V = sla.eigh(Sm, AH, subset_by_index=[0, k_want - 1])
        R = Sm @ V - (AH @ V) * mu
        nS, nA = lmax(Sm), lmax(AH)
        be = np.linalg.norm(R, axis=0) / ((nS + np.abs(mu) * nA) * np.linalg.norm(V, axis=0))
        out['rows'].append(dict(C=C, mu=mu.tolist(), backward_error_max=float(be.max()),
                                n_mu_below_1em3=int((mu < 1e-3).sum()), seconds=time.time() - t1))
        print(placement, f'C={C:.0e}', 'mu_d', mu[d - 1], 'mu_d+1', mu[d], 'be', be.max(), f'{time.time() - t1:.1f}s',
              flush=True)
    M = np.array([r['mu'] for r in out['rows']])            # [C, k]
    i6, i7, i8 = 6, 7, 8
    slopes = (np.log(M[i8, :d]) - np.log(M[i6, :d])) / (math.log(1e8) - math.log(1e6))
    cm = np.array([CS[i] * M[i, :d] for i in (i6, i7, i8)])
    var = (cm.max(0) - cm.min(0)) / cm.min(0)
    nxt = M[:, d]
    chk = dict(slope_min=float(slopes.min()), slope_max=float(slopes.max()),
               Cmu_min=float(cm.min()), Cmu_max=float(cm.max()), Cmu_relvar_max=float(var.max()),
               mu_d1_at_1e8=float(nxt[i8]), mu_d1_relchange_1e6_1e8=float(abs(nxt[i8] - nxt[i6]) / nxt[i8]),
               n_below_1em3_at_1e8=out['rows'][i8]['n_mu_below_1em3'],
               backward_error_max=max(r['backward_error_max'] for r in out['rows']))
    chk['pass_i'] = bool(np.all(np.abs(slopes + 1) <= 0.01) and var.max() <= 1e-3)
    chk['pass_ii'] = bool(nxt[i8] >= 1e-2 and chk['mu_d1_relchange_1e6_1e8'] <= 1e-2)
    chk['pass_iii'] = chk['n_below_1em3_at_1e8'] == d
    chk['pass_backward'] = chk['backward_error_max'] < 1e-12
    out['checks'] = chk; out['seconds'] = time.time() - t0
    print(placement, chk, flush=True)
    return out


def main():
    pred = U.prediction()
    Kx, _ = S.load_perm(U.DATA)
    res = dict(prediction_sha256=U._sha(os.path.join(U.HERE, 'PREDICTION.json')), layer=pred['layer'],
               threshold_mD=pred['threshold_mD'], contrasts=CS, placements={})
    for p in ('A', 'B'):
        res['placements'][p] = run(p, Kx, pred)
    res['versions'] = dict(numpy=np.__version__, scipy=__import__('scipy').__version__)
    json.dump(res, open(os.path.join(U.HERE, 'SPECTRUM.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
