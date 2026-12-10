"""Step 4: all-contrast certificate of J_H at C = 1 (PROTOCOL_SPE10.md, sections 4.3-4.4), Placements A and B.

The Study B code is used unchanged: jh.build_JH (explicit J-hat_H), jh.gamma2 (dense estimate), icc_cert.certified_upper
(Rump test on the stored pair, CHOLMOD via CVXOPT, stored gate 0.899) and the corrected enclosure enclose_rev1
(rho, ||J_H - J-hat_H||_F, eta, transfer to the exact pair). Only the exact forms are assembled here, from the integer
vertex coordinates. Also checks, in exact rational arithmetic, that the stored A_1, A_lo and G equal the exact forms
and that the exact Galerkin coarse forms equal the exact geometric coarse P1 forms.
Writes CERTIFICATE.jsonl (one row per placement).  Usage: python 04_certificate.py [A|B ...]
"""
import json, math, os, sys, time
import numpy as np
import spe10_setup as U
import spe10lib as S
import jh
import icc_cert as IC
import enclose_rev1 as E1

THETA_GATE = 0.90          # Study B label (PASS iff theta_exact < 0.90)
GATE_STORED = 0.899


def run(placement, Kx, pred):
    t0 = time.time()
    c = U.Case(placement, Kx, pred); m, nH = c.m, c.nH
    w1 = np.ones(len(m.tris), np.int64); wh = c.high.astype(np.int64); wl = 1 - wh
    Ahat = (c.Alo + c.G).tocsr(); Ghat = c.G
    row = dict(placement=placement, layer=c.layer, threshold_mD=c.tau, nH=nH, nF=nH + m.nw, d=c.counts['d'],
               J_nnz=int(c.JH.nnz), n_blocks=c.jh_info['n_blocks'], n_singular=c.jh_info['n_singular'],
               max_block=c.jh_info['max_block'], resid_rel=c.jh_info['resid_rel'])
    # exactness (section 4.4)
    t1 = time.time()
    A1ex, Gex, Aloex = m.exact_matrix(w1), m.exact_matrix(wh), m.exact_matrix(wl)
    row['stored_A1_exact'] = S.float_equals_exact(Ahat, A1ex)
    row['stored_G_exact'] = S.float_equals_exact(Ghat, Gex)
    row['stored_Alo_exact'] = S.float_equals_exact(c.Alo, Aloex)
    row['galerkin_equals_geometric_A1'] = S.exact_galerkin(A1ex, c.P, nH) == m.exact_coarse_geometric(w1)
    row['galerkin_equals_geometric_G'] = S.exact_galerkin(Gex, c.P, nH) == m.exact_coarse_geometric(wh)
    row['exact_s'] = time.time() - t1
    # estimate and certificate on the stored pair (Study B, cert_jh.one, steps 2-3)
    t1 = time.time()
    est = jh.gamma2(Ahat, c.JH, nH, dense=True); row['estimate'] = est; row['estimate_s'] = time.time() - t1
    t1 = time.time()
    lad = IC.certified_upper(Ahat, c.JH, nH, est, (), (), backend='cvxopt', gate=GATE_STORED)
    row['certified_stored'] = lad['upper']; row['cert_s'] = time.time() - t1
    row['attempts'] = [dict(theta=a['theta'], certified=bool(a.get('certified')), reason=a.get('reason'),
                            eps=a.get('eps'), c=a.get('c'), L_nnz=a.get('L_nnz'), n=a.get('n')) for a in lad['attempts']]
    # transfer to the exact pair (corrected enclosure, as in recheck_enclosure_rev1.py)
    t1 = time.time()
    rho, ri = E1.rho_bound(Ahat, A1ex)
    gersh = E1.gershgorin_up(Ahat)
    dperp, binfo = E1.delta_bound(Ghat, Gex, c.JH, nH, c.blocks)
    dmean = E1.mean_part_sq(c.P, c.JH, nH, c.blocks)
    row['enclose_s'] = time.time() - t1
    row.update(rho=rho, A_lmin_lower=ri['lmin_lower'], dA_norm=ri['dA_norm'], gersh_rev1=gersh,
               block_lmin_lower_min=min(b['lmin_lower'] for b in binfo) if binfo else None)
    if dperp is None or rho is None or ri['lmin_lower'] is None or lad['upper'] is None:
        row.update(delta_F2=None, eta=None, theta_exact=None)
    else:
        dF2 = E1.up(dperp + dmean)
        eta = E1.up(math.sqrt(E1.up(gersh * dF2 / ri['lmin_lower'] * (1 + 4 * E1.U))))
        row.update(delta_F2=dF2, eta=eta, theta_exact=E1.transfer(lad['upper'], rho, eta))
    row['status'] = 'PASS' if (row.get('theta_exact') is not None and row['theta_exact'] < THETA_GATE) else 'NOT_PASS'
    row['seconds'] = time.time() - t0
    row['versions'] = IC.versions()
    return row


def main():
    pls = sys.argv[1:] or ['A', 'B']
    pred = U.prediction(); Kx, _ = S.load_perm(U.DATA)
    out = os.path.join(U.HERE, 'CERTIFICATE.jsonl')
    for p in pls:
        try:
            row = run(p, Kx, pred)
        except Exception as e:  # recorded, never hidden
            row = dict(placement=p, status='error', reason=repr(e))
        row['prediction_sha256'] = U._sha(os.path.join(U.HERE, 'PREDICTION.json'))
        with open(out, 'a') as fh: fh.write(json.dumps(row) + '\n')
        print(p, row.get('status'), {k: row.get(k) for k in ('estimate', 'certified_stored', 'theta_exact', 'eta', 'rho',
                                                               'J_nnz', 'seconds')}, row.get('reason', ''), flush=True)


if __name__ == '__main__':
    main()
