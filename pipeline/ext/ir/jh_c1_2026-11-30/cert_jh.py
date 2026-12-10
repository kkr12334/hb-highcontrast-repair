"""Certificate of the component-harmonic split at C = 1, transferred to the exact pair (A_1, J_H).

Per case (family, seed, pair j):
  1. stored A-hat = A_{j+1} at C = 1 (the registered pipeline's fine_operator), stored G-hat (unit coefficient on the
     high region), explicit J-hat_H = P - E G_ww^+ (E^T G P) (jh.build_JH);
  2. estimate of gamma~^2(J-hat; A-hat) (dense for pairs 1-2, Lanczos for pair 3);
  3. Rump certificate ladder on the stored pair (icc_cert.certified_upper, plain, CHOLMOD), stored gate GATE_STORED;
  4. enclosure: rho (pair-level, cached), ||J_H - J-hat||_F, eta, and the transfer bound theta_exact;
  5. PASS iff theta_exact < THETA_GATE.
Usage: python cert_jh.py MODE OUT.jsonl [--pairs 1,2,3] [--keys fam|seed,...] [--limit N]
  MODE 'development' (development seeds) or 'confirmation' (the 90 masks of CONFIRM_MANIFEST_S.json, in order).
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import scipy.sparse as sp

import _env  # noqa: F401
B = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(B), 'confirm'))
import confirm_inputs as CI          # noqa: E402
import gateA_lib as L                # noqa: E402
import gateA_dev as D                # noqa: E402
import icc_cert as IC                # noqa: E402
import jh                            # noqa: E402
import enclose as En                 # noqa: E402

THETA_GATE = 0.90
GATE_STORED = 0.899
MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(B))))),
                        'Kaggle_results', 'CONFIRM_OUT_S', 'CONFIRM_MANIFEST_S.json')
MANIFEST_SHA = '672024c372999562c5e368a5a157005003a0eb49ef34f3bf41a076aa49a5a21c'
DEV_CASES = [('channels', 44000), ('barriers', 44003), ('barriers', 40037)]


def manifest_cases():
    raw = open(MANIFEST, 'rb').read()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, 'manifest hash differs from the frozen digest'
    return [(r['family'], int(r['seed']), r['mask_sha256'], r['stratum']) for r in json.loads(raw)['selected']]


_PAIR = {}


def pair_data(G, j):
    """Mask-independent: stored A-hat_1, exact A_1, rho, certified lambda_min lower bound, Gershgorin upper bound."""
    if j in _PAIR: return _PAIR[j]
    t0 = time.time()
    Ahat = sp.csr_matrix(D.fine_operator(G, np.ones(len(G.elem[G.Lk])), j))
    EM = En.ExactMesh(G); keep4 = G.keep[G.Lk].astype(np.int64)
    Aex = EM.level(j + 1, keep4)
    rho, ri = En.rho_bound(Ahat, Aex)
    k = int(np.diff(Ahat.indptr).max())
    gersh = float(np.asarray(abs(Ahat).sum(1)).max()) * IC.upper_factor(k)
    _PAIR[j] = dict(Ahat=Ahat, EM=EM, keep4=keep4, rho=rho, gersh=gersh, seconds=time.time() - t0, **ri)
    return _PAIR[j]


def one(G, fam, s, j, mode, mask_sha_expected=None):
    t0 = time.time()
    mask = CI.mask_of(fam, s, mode)
    msha = L.mask_sha(mask)
    if mask_sha_expected is not None and msha != mask_sha_expected:
        return dict(status='error', reason='mask hash differs from manifest', mask_sha256=msha)
    pd = pair_data(G, j)
    st = D.structure(G, j); nH, nF = st.nH, st.nF
    Ahat = pd['Ahat']
    _, Ghat = jh.pair_matrices(G, mask, j)
    blocks = jh.detail_blocks(G, mask, j, nH, nF)
    J, info = jh.build_JH(st.P, Ghat, nH, blocks)
    an = L.analysis(G, mask, j)
    row = dict(mask_sha256=msha, nH=nH, nF=nF, nZ=an['nZ'], n_f=an['n_f'], n_c=an['n_c'], d=an['d'],
               J_nnz=int(J.nnz), n_blocks=info['n_blocks'], n_singular=info['n_singular'], max_block=info['max_block'],
               resid_rel=info['resid_rel'])
    t1 = time.time()
    est = jh.gamma2(Ahat, J, nH, dense=(j <= 2)); row['estimate'] = est; row['estimate_s'] = time.time() - t1
    t1 = time.time()
    lad = IC.certified_upper(Ahat, J, nH, est, (), (), backend='cvxopt', gate=GATE_STORED)
    row['certified_stored'] = lad['upper']; row['cert_s'] = time.time() - t1
    row['attempts'] = [dict(theta=a['theta'], certified=bool(a.get('certified')), reason=a.get('reason'),
                            eps=a.get('eps'), c=a.get('c')) for a in lad['attempts']]
    t1 = time.time()
    Gex = pd['EM'].level(j + 1, pd['keep4'] * mask.astype(np.int64))
    dperp, binfo = En.delta_bound(Ghat, Gex, J, nH, blocks)
    dmean = En.mean_part_sq(st.P, J, nH, blocks)
    row['enclose_s'] = time.time() - t1
    row['block_lmin_lower'] = [b.get('lmin_lower') for b in binfo]
    if dperp is None or pd['rho'] is None or pd['lmin_lower'] is None:
        row.update(delta_F2=None, eta=None, theta_exact=None)
    else:
        dF2 = En.up(dperp + dmean)
        eta2 = En.up(pd['gersh'] * dF2 / pd['lmin_lower'] * (1 + 4 * En.U))
        eta = En.up(math.sqrt(eta2))
        row.update(delta_F2=dF2, eta=eta)
        row['theta_exact'] = En.transfer(lad['upper'], pd['rho'], eta) if lad['upper'] is not None else None
    row['rho'] = pd['rho']; row['A_lmin_lower'] = pd['lmin_lower']; row['dA_norm'] = pd['dA_norm']
    row['status'] = 'PASS' if (row.get('theta_exact') is not None and row['theta_exact'] < THETA_GATE) else 'NOT_PASS'
    row['seconds'] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('development', 'confirmation')); ap.add_argument('out')
    ap.add_argument('--pairs', default='1,2,3'); ap.add_argument('--keys', default=''); ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    pairs = [int(x) for x in a.pairs.split(',')]
    if a.mode == 'confirmation':
        cases = manifest_cases()
    else:
        cases = [(f, s, None, 'dev') for f, s in DEV_CASES]
    if a.keys:
        want = set(a.keys.split(',')); cases = [c for c in cases if f'{c[0]}|{c[1]}' in want]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                r = json.loads(l)
                if r.get('status') in ('PASS', 'NOT_PASS'): done.add(r['key'])
    G = L.view_for('channels', 1e2)
    n = 0
    for j in pairs:
        for fam, s, msha, stratum in cases:
            key = f'{fam}|{s}|{j}|1'
            if key in done: continue
            if a.limit is not None and n >= a.limit: return
            try:
                row = one(G, fam, s, j, a.mode, msha)
            except Exception as e:  # recorded, never hidden
                row = dict(status='error', reason=repr(e))
            row.update(key=key, family=fam, seed=s, pair=j, stratum=stratum, mode=a.mode,
                       theta_gate=THETA_GATE, gate_stored=GATE_STORED, versions=IC.versions())
            with open(a.out, 'a') as fh: fh.write(json.dumps(row) + '\n')
            n += 1
            print(key, row['status'], {k: row.get(k) for k in ('estimate', 'certified_stored', 'theta_exact', 'eta', 'rho',
                                                                 'seconds')}, row.get('reason', ''), flush=True)


if __name__ == '__main__':
    main()
