"""Step 8: gt^2_C(J_H) at C = 1 and 1e8 by Lanczos with J_H applied implicitly, r = 1, 3, 9, Placements A and B
(PROTOCOL_SPE10_LARGE.md, section 3). Binary64 estimates, not certificates. Appends to LARGE.jsonl.
Usage: python 08_large_gamma.py [r ...] [--C c ...]      (default r = 1 3 9, C = 1 1e8)
"""
import json, os, platform, resource, sys, time
import numpy as np
import scipy, scipy.sparse as sp
import spe10_setup as U
import spe10lib as S
import spe10big as BG
import jh

CS = (1.0, 1e8)
TOL = {1.0: 1e-10, 1e8: 1e-8}   # eigsh tolerance; at C = 1e8 the top of the spectrum is clustered near mu = 2


def check_prediction():
    sums = dict(reversed(l.split()) for l in open(os.path.join(U.HERE, 'SHA256SUMS_PREDICTION_LARGE.txt')))
    pj = os.path.join(U.HERE, 'PREDICTION_LARGE.json')
    assert U._sha(pj) == sums['PREDICTION_LARGE.json'], 'PREDICTION_LARGE.json differs from its recorded digest'
    return json.load(open(pj))


def run(r, p, Kx, pred, big, cons, cs):
    t0 = time.time()
    m = BG.Mesh(r)
    hi = BG.high_triangles(m, S.window(Kx, pred['layer'], p), pred['threshold_mD'])
    Alo, G = m.stiffness((~hi).astype(float)), m.stiffness(hi.astype(float))
    blocks = S.detail_blocks(m, hi)
    if r > 1:
        c = S.counts(m, hi); want = big['cases'][f'r{r}{p}']
        assert all(c[k] == want[k] for k in ('nZ', 'n_f', 'n_c', 'd')), 'counts differ from PREDICTION_LARGE.json'
    t1 = time.time(); J = jh.ImplicitJH(m.P, G, m.nc, blocks); tj = time.time() - t1
    x = np.random.default_rng(0).standard_normal(m.nc)
    resid = float(np.abs(G[m.nc:, m.nc:] @ J.apply(x)[m.nc:] + G[m.nc:, :m.nc] @ x).max() / np.abs(x).max())
    rows = []
    for C in cs:
        t2 = time.time()
        est = BG.gamma2_lanczos((Alo + C * G).tocsr(), J, m.nc, tol=TOL[C])
        row = dict(r=r, placement=p, C=C, tol=TOL[C], n_fine_free=int(m.nc + m.nw), n_coarse_free=int(m.nc), **est,
                   JH_resid_random=resid, JH_factor_s=tj, lanczos_s=time.time() - t2, setup_s=t1 - t0,
                   maxrss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                   versions=dict(numpy=np.__version__, scipy=scipy.__version__, python=platform.python_version(),
                                 platform=platform.platform()))
        if r == 1:
            dense = cons['placements'][p]['rows'][0 if C == 1.0 else -1]['gt2_JH']
            row['dense_gt2'] = dense; row['diff_dense'] = row['gt2'] - dense
        if r == 3 and C == 1.0:
            row['superlu_gt2'] = jh.gamma2_implicit((Alo + G).tocsr(), J, m.nc); row['diff_superlu'] = row['gt2'] - row['superlu_gt2']
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'versions'}), flush=True)
    return rows


def main():
    args = sys.argv[1:]
    k = args.index('--C') if '--C' in args else len(args)
    rs = [int(a) for a in args[:k]] or [1, 3, 9]
    cs = [float(a) for a in args[k + 1:]] or list(CS)
    assert all(c in TOL for c in cs)
    pred = U.prediction(); big = check_prediction()
    cons = json.load(open(os.path.join(U.HERE, 'CONSTANTS.json')))
    Kx, _ = S.load_perm(U.DATA)
    out = os.path.join(U.HERE, 'LARGE.jsonl')
    for r in rs:
        for p in 'AB':
            for row in run(r, p, Kx, pred, big, cons, cs):
                with open(out, 'a') as fh:
                    fh.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
