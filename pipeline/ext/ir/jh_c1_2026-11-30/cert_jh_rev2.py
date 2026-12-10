"""Study B regenerated (9 Dec 2026): the stored-pair certificate and the corrected transfer on the same matrix.

For each registered case (family, seed, pair) this rebuilds the stored A-hat, G-hat and J-hat_H exactly as
cert_jh.py does, records the SHA-256 of their canonical CSR forms (enclose_rev2.canonical_digest), runs the frozen
estimate and Rump certificate ladder of cert_jh.py on that J-hat_H, and then the exact-pair enclosure of revision 2
(enclose_rev2.py: revision 1 plus the corrected mean term of type-0 blocks) on the same in-memory matrices.  The
digest of J-hat_H is taken again after the transfer and must be unchanged.  PASS iff theta_exact < THETA_GATE = 0.90
and the digest is unchanged.  The registered row's nonzero count and hypothesis residual are compared and recorded,
for information only: certificate and transfer refer to the matrix whose digest is recorded here.

Protocol: study_b/PROTOCOL_REGENERATE_STUDY_B_2026-12-09.md (frozen before any registered case was run).
Usage (normally through study_b/run_regenerate.py):
  python cert_jh_rev2.py REG_ROWS_GLOB OUT.jsonl KEYFILE [--backend cvxopt]
  KEYFILE: comma-separated keys family|seed|pair|1.  --backend lapack is for development smoke tests only (dense
  Cholesky with full-pattern counts); the protocol's runs use cvxopt (CHOLMOD), as the registered run did.
"""
import argparse, glob, json, math, os, sys, time

import numpy as np
import scipy.sparse as sp

import _env  # noqa: F401
import cert_jh as CJ
import confirm_inputs as CI
import gateA_lib as L
import gateA_dev as D
import icc_cert as IC
import jh
import enclose_rev1 as E1
import enclose_rev2 as E2

THETA_GATE = CJ.THETA_GATE          # 0.90, unchanged
GATE_STORED = CJ.GATE_STORED        # 0.899, unchanged
_PAIR = {}


def pair_level(G, j):
    """Mask-independent quantities with the revision-2 enclosure: stored A-hat_1 and its digest, exact A_1, rho with a
    certified lambda_min lower bound, and the Gershgorin bound on rows and columns."""
    if j in _PAIR:
        return _PAIR[j]
    t0 = time.time()
    # stored A-hat and the exact mesh, built as in cert_jh.pair_data (whose rho uses the frozen enclose.py)
    Ahat = sp.csr_matrix(D.fine_operator(G, np.ones(len(G.elem[G.Lk])), j))
    EM = E2.ExactMesh(G); keep4 = G.keep[G.Lk].astype(np.int64)
    Aex = EM.level(j + 1, keep4)
    rho, ri = E2.rho_bound(Ahat, Aex)
    _PAIR[j] = dict(Ahat=Ahat, EM=EM, keep4=keep4, rho=rho, lmin_lower=ri['lmin_lower'],
                    dA_norm=ri['dA_norm'], gersh=E2.gershgorin_up(Ahat), Ahat_sha256=E2.canonical_digest(Ahat),
                    seconds=time.time() - t0)
    return _PAIR[j]


def one(G, reg, backend):
    t0 = time.time()
    fam, s, j = reg['family'], reg['seed'], reg['pair']
    mask = CI.mask_of(fam, s, 'confirmation')
    msha = L.mask_sha(mask)
    if msha != reg['mask_sha256']:
        return dict(status='error', reason='mask hash differs from the registered row', mask_sha256=msha)
    pd = pair_level(G, j)
    st = D.structure(G, j); nH, nF = st.nH, st.nF
    Ahat = pd['Ahat']
    _, Ghat = jh.pair_matrices(G, mask, j)
    blocks = jh.detail_blocks(G, mask, j, nH, nF)
    J, info = jh.build_JH(st.P, Ghat, nH, blocks)
    J_sha = E2.canonical_digest(J)
    row = dict(mask_sha256=msha, nH=nH, nF=nF, J_nnz=int(J.nnz), n_blocks=info['n_blocks'],
               n_singular=info['n_singular'], max_block=info['max_block'], resid_rel=info['resid_rel'],
               Ahat_sha256=pd['Ahat_sha256'], Ghat_sha256=E2.canonical_digest(Ghat),
               P_sha256=E2.canonical_digest(st.P), J_sha256=J_sha,
               same_J_nnz_as_registered=int(J.nnz) == reg['J_nnz'],
               same_resid_as_registered=info['resid_rel'] == reg['resid_rel'])
    # 1. estimate and the stored-pair certificate ladder (frozen code of cert_jh.py)
    t1 = time.time()
    est = jh.gamma2(Ahat, J, nH, dense=(j <= 2)); row['estimate'] = est
    lad = IC.certified_upper(Ahat, J, nH, est, (), (), backend=backend, gate=GATE_STORED)
    row['certified_stored'] = lad['upper']; row['cert_s'] = time.time() - t1
    row['attempts'] = [dict(theta=a['theta'], certified=bool(a.get('certified')), reason=a.get('reason'),
                            eps=a.get('eps'), c=a.get('c')) for a in lad['attempts']]
    # 2. the exact-pair enclosure of revision 2 on the same matrices
    t1 = time.time()
    Gex = pd['EM'].level(j + 1, pd['keep4'] * mask.astype(np.int64))
    dperp, binfo = E2.delta_bound(Ghat, Gex, J, nH, blocks)
    dmean = E2.mean_part_sq(st.P, J, nH, blocks)
    row['delta_mean_F2_rev1_routine'] = E1.mean_part_sq(st.P, J, nH, blocks)    # the defective value, for comparison
    row['block_lmin_lower'] = [b.get('lmin_lower') for b in binfo]
    row.update(rho=pd['rho'], A_lmin_lower=pd['lmin_lower'], dA_norm=pd['dA_norm'], gersh=pd['gersh'],
               delta_perp_F2=dperp, delta_mean_F2=dmean)
    if dperp is None or pd['rho'] is None or pd['lmin_lower'] is None or lad['upper'] is None:
        row.update(delta_F2=None, eta=None, theta_exact=None)
    else:
        dF2 = E2.up(dperp + dmean)
        eta = E2.up(math.sqrt(E2.up(pd['gersh'] * dF2 / pd['lmin_lower'] * (1 + 4 * E2.U))))
        row.update(delta_F2=dF2, eta=eta, theta_exact=E2.transfer(lad['upper'], pd['rho'], eta))
    row['enclose_s'] = time.time() - t1
    row['J_sha256_after'] = E2.canonical_digest(J)
    same = row['J_sha256_after'] == J_sha
    th = row.get('theta_exact')
    row['status'] = 'PASS' if (same and th is not None and th < THETA_GATE) else 'NOT_PASS'
    if not same:
        row['reason'] = 'J-hat changed between certificate and transfer'
    row['seconds'] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('reg_glob'); ap.add_argument('out'); ap.add_argument('keyfile')
    ap.add_argument('--backend', default='cvxopt', choices=('cvxopt', 'lapack'))
    a = ap.parse_args()
    if a.backend != 'cvxopt':                     # development smoke tests only: route the enclosure's Rump tests too
        E1.certify_lmin.__defaults__ = (0.0, a.backend)
    reg = {}
    for f in sorted(glob.glob(a.reg_glob)):
        for l in open(f):
            if l.strip():
                r = json.loads(l); reg[r['key']] = r
    keys = [k for k in open(a.keyfile).read().strip().split(',') if k]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            if l.strip():
                r = json.loads(l)
                if r.get('status') in ('PASS', 'NOT_PASS'):
                    done.add(r['key'])
    G = L.view_for('channels', 1e2)
    for key in keys:
        if key in done:
            continue
        r = reg[key]
        try:
            row = one(G, r, a.backend)
        except Exception as e:  # recorded, never hidden
            row = dict(status='error', reason=repr(e))
        row.update(key=key, family=r['family'], seed=r['seed'], pair=r['pair'], stratum=r['stratum'],
                   mode='regenerate', backend=a.backend, theta_gate=THETA_GATE, gate_stored=GATE_STORED,
                   versions=IC.versions())
        with open(a.out, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(key, row['status'], {k: row.get(k) for k in ('estimate', 'certified_stored', 'theta_exact', 'eta',
                                                            'delta_mean_F2', 'seconds')}, row.get('reason', ''),
              flush=True)


if __name__ == '__main__':
    main()
