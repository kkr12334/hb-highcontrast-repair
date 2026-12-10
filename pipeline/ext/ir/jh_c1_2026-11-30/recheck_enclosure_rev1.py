"""Post-hoc audit re-check (1 Dec 2026, disclosed): recompute the exact-pair enclosure of every registered case with
enclose_rev1.py, keeping each case's stored certificate theta (the certificate itself is unaffected by the audit
findings).  J-hat_H is rebuilt with the frozen jh.py; its nonzero count and hypothesis residual must equal the
registered row (deterministic rebuild on the same machine and libraries).
Released copy (9 Dec 2026, declared change): a row whose rebuilt J-hat differs from the registered one in nonzero
count or residual is now reported as MISMATCH instead of PASS (all 270 archived rows matched, so their status is
unchanged).  This re-check is superseded by cert_jh_rev2.py, which certifies and transfers on one matrix.
Usage: python recheck_enclosure_rev1.py OUT.jsonl KEYFILE   (KEYFILE: comma-separated keys fam|seed|pair|1)."""
import json, math, sys, time
import numpy as np
import _env  # noqa: F401
import cert_jh as CJ
import confirm_inputs as CI
import gateA_lib as L
import gateA_dev as D
import jh
import enclose_rev1 as E1

REG = {}
for f in ('REG_JH_C1_A.jsonl', 'REG_JH_C1_B.jsonl'):
    for l in open(f):
        if l.strip():
            r = json.loads(l); REG[r['key']] = r

_P = {}


def pair(G, j):
    if j not in _P:
        Ahat = CJ.pair_data(G, j)['Ahat']; pd = CJ.pair_data(G, j)
        _P[j] = dict(pd, gersh_rev1=E1.gershgorin_up(Ahat))
    return _P[j]


def main():
    out, keyfile = sys.argv[1], sys.argv[2]
    keys = open(keyfile).read().strip().split(',')
    done = set()
    try:
        done = {json.loads(l)['key'] for l in open(out) if l.strip()}
    except FileNotFoundError:
        pass
    G = L.view_for('channels', 1e2)
    for key in keys:
        if key in done: continue
        t0 = time.time(); r = REG[key]; fam, s, j = r['family'], r['seed'], r['pair']
        row = dict(key=key)
        try:
            mask = CI.mask_of(fam, s, 'confirmation'); assert L.mask_sha(mask) == r['mask_sha256']
            pd = pair(G, j); st = D.structure(G, j); nH, nF = st.nH, st.nF
            _, Ghat = jh.pair_matrices(G, mask, j)
            blocks = jh.detail_blocks(G, mask, j, nH, nF)
            J, info = jh.build_JH(st.P, Ghat, nH, blocks)
            row['same_J_nnz'] = int(J.nnz) == r['J_nnz']; row['same_resid'] = info['resid_rel'] == r['resid_rel']
            Gex = pd['EM'].level(j + 1, pd['keep4'] * mask.astype(np.int64))
            dperp, binfo = E1.delta_bound(Ghat, Gex, J, nH, blocks)
            dmean = E1.mean_part_sq(st.P, J, nH, blocks)
            dF2 = E1.up(dperp + dmean)
            eta = E1.up(math.sqrt(E1.up(pd['gersh_rev1'] * dF2 / pd['lmin_lower'] * (1 + 4 * E1.U))))
            th = E1.transfer(r['certified_stored'], pd['rho'], eta)
            row.update(delta_F2_rev1=dF2, eta_rev1=eta, gersh_rev1=pd['gersh_rev1'], gersh_frozen=pd['gersh'],
                       theta_exact_rev1=th, theta_exact_frozen=r['theta_exact'],
                       status_rev1=('MISMATCH' if not (row['same_J_nnz'] and row['same_resid'])
                                    else 'PASS' if th < CJ.THETA_GATE else 'NOT_PASS'))
        except Exception as e:  # recorded
            row.update(status_rev1='error', reason=repr(e))
        row['seconds'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')
        print(key, row.get('status_rev1'), row.get('theta_exact_rev1'), row.get('same_J_nnz'), row.get('same_resid'), flush=True)


if __name__ == '__main__':
    main()
