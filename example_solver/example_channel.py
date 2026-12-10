"""Task 1: lead example, anchored inclined channel, N = 8 (illustrative, not a registered study).

Shape: salvage 'inclined channel' |y - 0.3 - 0.4 x| < 0.04 (high = fine triangles whose centroid is inside),
structured mesh of the salvage code (= routeA hbcbs mesh; checked below).
Computes, on C = 10^(k/4), k = 0..32:
  mu_k = 1 - lambda_k(K), k = 1..10 (smallest mu = largest coupling eigenvalues) of the standard split;
  gamma~^2_C for P (standard), J_R (Theorem R / explicit repair), J_H (component-harmonic map).
Checks: counts (own code, salvage scaling.count, routeA hbcbs.repairs), #{mu < 1e-3} at C = 1e8 equals d,
log-log slopes, monotonicity of gamma~^2_C(J_H), g(J_H v) = p(v), cross-method agreement.
Writes example_channel.json.
"""
import json, os, sys, time, platform
import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hbtools import Problem, mus, count, shapes  # noqa: E402
sys.path.insert(0, os.path.join(HERE, 'hbcbs_copy'))
import hbcbs  # noqa: E402  (byte-identical copy of routeA hbcbs.py)

N, SHAPE = 8, 'inclined channel'
CS = 10.0 ** (np.arange(33) / 4.0)
KMAX = 10


def main():
    t0 = time.time()
    pr = Problem(N, SHAPE)
    out = dict(description=__doc__, python=sys.version, numpy=np.__version__, platform=platform.platform(),
               N=N, shape=SHAPE, shape_definition='|y - 0.3 - 0.4 x| < 0.04 (centroid test)')
    cnt = pr.counts()
    out['counts_own'] = cnt
    z, nf, nc, d, ncf = count(N, pr.hi)
    out['counts_salvage_scaling_count'] = dict(Z=z, n_f=nf, n_c=nc, d=d, n_coarse_free=ncf)
    out['anchored'] = bool(all(c & pr.bnd for c in pr.fine_comps))
    # ---- cross-check against routeA hbcbs (its own mesh, assembly and count code)
    m = hbcbs.Mesh(N)
    hiF = set(frozenset(v) for v in pr.hiF)
    high_transfer = np.array([frozenset(t.tolist()) in hiF for t in m.tris])
    inside = shapes[SHAPE]
    high_own_centroid = np.array([inside(*c) for c in m.cent])
    Ph, JRh, info = hbcbs.repairs(m, high_transfer)
    JHold = hbcbs.repair_harmonic(m, high_transfer)
    Ah = m.stiffness(np.where(high_transfer, 1e8, 1.0)).toarray()
    fr = np.where(m.free)[0]
    same_nodes = bool(np.array_equal(fr, np.array(pr.free)) and np.array_equal(m.cidx, np.array(pr.cfree)))
    out['hbcbs_crosscheck'] = dict(
        fine_triangle_sets_equal=bool(set(frozenset(t.tolist()) for t in m.tris) ==
                                      set(frozenset(v) for (_, _, v) in pr.fine)),
        high_mask_transfer_count=int(high_transfer.sum()),
        high_mask_hbcbs_centroids_equal_transfer=bool(np.array_equal(high_transfer, high_own_centroid)),
        free_and_coarse_ordering_equal=same_nodes,
        counts_hbcbs=info,
        max_abs_P_diff=float(np.abs(Ph - pr.P).max()),
        max_abs_JR_diff=float(np.abs(JRh - pr.JR).max()),
        max_abs_JH_new_minus_hbcbs_old_variant=float(np.abs(JHold - pr.JH).max()),
        max_abs_A_diff_C1e8_rel=float(np.abs(Ah - pr.A(1e8)).max() / np.abs(Ah).max()))
    # ---- J_H properties
    out['JH_info'] = pr.JH_info
    G = pr.G; c, dd = pr.ci, pr.di
    pmat = G[np.ix_(c, c)] - G[np.ix_(c, dd)] @ np.linalg.pinv(G[np.ix_(dd, dd)], rcond=1e-10, hermitian=True) @ G[np.ix_(dd, c)]
    gJH = pr.JH.T @ G @ pr.JH
    out['JH_g_equals_p_max_abs_rel'] = float(np.abs(gJH - pmat).max() / np.abs(G).max())
    out['JR_kernel_check'] = 'JR X in ker g is the Theorem R property; not checked separately here'
    # ---- sweep over C
    rows = []
    for C in CS:
        A = pr.A(C); S = pr.schur(A)
        mu, mud = mus(S, A, pr.P)
        r = dict(C=float(C), mu=mu[:KMAX].tolist(), mu_direct=mud[:KMAX].tolist(),
                 lam=(1 - mu[:KMAX]).tolist())
        for nm, J in (('std', pr.P), ('JR', pr.JR), ('JH', pr.JH)):
            mj, mjd = mus(S, A, J)
            r['gamma2_' + nm] = float(1 - mj[0]); r['one_minus_gamma2_' + nm] = float(mj[0])
            r['one_minus_gamma2_direct_' + nm] = float(mjd[0])
        rows.append(r)
    out['sweep'] = rows
    # ---- checks
    last = rows[-1]
    mu8 = np.array(last['mu'])
    n_small = int(np.sum(mu8 < 1e-3))
    lgC = np.log10(CS)
    sel = CS >= 1e4
    M = np.array([r['mu'] for r in rows])
    slopes = [float(np.polyfit(lgC[sel], np.log10(M[sel, k]), 1)[0]) for k in range(KMAX)]
    g = np.array([r['gamma2_JH'] for r in rows])
    dg = np.diff(g)
    gR = np.array([r['gamma2_JR'] for r in rows]); gS = np.array([r['gamma2_std'] for r in rows])
    reldiff = np.max(np.abs(M - np.array([r['mu_direct'] for r in rows])) / M, axis=1)
    out['checks'] = dict(
        n_mu_below_1em3_at_C1e8=n_small, d=cnt['d'], count_equals_d=(n_small == cnt['d']),
        mu_d_at_C1e8=float(mu8[cnt['d'] - 1]), mu_dplus1_at_C1e8=float(mu8[cnt['d']]),
        gap_ratio_mu_dplus1_over_mu_d_at_C1e8=float(mu8[cnt['d']] / mu8[cnt['d'] - 1]),
        C_times_mu_k_at_C1e8=(mu8 * CS[-1])[:cnt['d']].tolist(),
        mu_k_at_C1e8=mu8.tolist(),
        loglog_slopes_C_1e4_to_1e8=slopes,
        JH_gamma2_max_increment=float(dg.max()), JH_gamma2_n_increments_gt_1em12=int(np.sum(dg > 1e-12)),
        JH_gamma2_nonincreasing_tol_1em12=bool(np.all(dg <= 1e-12)),
        JR_gamma2_max_increment=float(np.diff(gR).max()), std_gamma2_max_increment=float(np.diff(gS).max()),
        max_rel_diff_mu_reversed_vs_direct_per_C=reldiff.tolist(),
        gamma2_at_C1={k: rows[0]['gamma2_' + k] for k in ('std', 'JR', 'JH')},
        gamma2_at_C1e8={k: last['gamma2_' + k] for k in ('std', 'JR', 'JH')},
        one_minus_gamma2_std_at_C1e8=last['one_minus_gamma2_std'])
    # ---- geometry for the figure
    out['geometry'] = dict(
        high_triangles=[pr.xy[v].tolist() for v in pr.hiF],
        Z_xy=[pr.xy[zz].tolist() for zz in pr.Z],
        N=N)
    out['seconds'] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, 'example_channel.json'), 'w'), indent=1)
    ck = out['checks']
    print('counts', cnt, '\nsalvage', out['counts_salvage_scaling_count'], '\nhbcbs', info)
    print({k: v for k, v in out['hbcbs_crosscheck'].items() if k != 'counts_hbcbs'})
    print('JH', pr.JH_info, 'g=p', out['JH_g_equals_p_max_abs_rel'])
    for k in ('n_mu_below_1em3_at_C1e8', 'count_equals_d', 'mu_d_at_C1e8', 'mu_dplus1_at_C1e8',
              'gap_ratio_mu_dplus1_over_mu_d_at_C1e8', 'loglog_slopes_C_1e4_to_1e8', 'JH_gamma2_max_increment',
              'JH_gamma2_nonincreasing_tol_1em12', 'JR_gamma2_max_increment', 'gamma2_at_C1', 'gamma2_at_C1e8',
              'one_minus_gamma2_std_at_C1e8', 'C_times_mu_k_at_C1e8'):
        print(k, ck[k])
    print('max rel diff reversed/direct', max(ck['max_rel_diff_mu_reversed_vs_direct_per_C']))
    print('seconds', out['seconds'])


if __name__ == '__main__':
    main()
