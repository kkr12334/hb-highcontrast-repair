"""Synthetic validation of icc_cert against the exact rational oracle (oracle.py).

Every certified result must be exactly positive definite (soundness), and every entry of the certifier's error
bound must dominate the exact error (bound validity).  Power is reported, not required, except where stated.
Writes ICC_TESTS_<tag>.json.  Usage: python test_icc_cert.py [tag]
"""
import json
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

import fixtures as Fx
import icc_cert as IC
import oracle as O

RES = []


def rec(name, ok, **kw):
    RES.append(dict(test=name, passed=bool(ok), **kw))
    print(('PASS ' if ok else 'FAIL ') + name + ' ' + json.dumps({k: v for k, v in kw.items() if k != 'detail'})[:260])


def gamma2(A, J, nH):
    A = A.toarray() if sp.issparse(A) else np.asarray(A); J = J.toarray() if sp.issparse(J) else np.asarray(J)
    A = 0.5 * (A + A.T)
    Ac = J.T @ A @ J; Bt = (A @ J)[nH:]; D = A[nH:, nH:]
    Mt = Bt.T @ np.linalg.solve(D, Bt)
    return float(sla.eigh(0.5 * (Mt + Mt.T), 0.5 * (Ac + Ac.T), eigvals_only=True)[-1])


def fixture(C, high='island+type0', nc=4):
    T = Fx.TwoLevel(nc)
    isl = T.tri_cells([(i, j) for i in range(1, 5) for j in range(1, 3)])
    t0 = T.central_triangle(2, 2)
    hi = (list(isl) if 'island' in high else []) + (list(t0) if 'type0' in high else [])
    kap = np.ones(len(T.tris)); kap[hi] = C
    A = T.operator(kap)
    cg, fg = T.groups(hi)
    return T, A, cg, fg


def blend_J(T, A, t):
    """J(t) = P - t E A_ff^-1 F (t = 1: energy-minimizing extension, gamma = 0; t = 0: HB)."""
    nH = T.nH; Ad = A.toarray()
    Z = np.linalg.solve(Ad[nH:, nH:], (Ad @ T.P.toarray())[nH:])
    J = T.P.toarray().copy(); J[nH:] -= t * Z
    return J


def oracle_check(T, A, J, theta, cg, fg, backend='numpy_loop'):
    r = IC.certify(A, J, T.nH, theta, cg, fg, backend=backend, lmin_estimate=True, return_mats=True)
    mats = r.pop('_mats', None)
    M, scale = O.exact_M_int(A, J, T.nH, theta); pd = O.exact_pd(M)[0]
    ok_b, worst, bad = True, 0.0, 0
    if mats is not None:
        Rm, _ = IC.congruence_matrix(T.nH, T.nF, *IC.check_groups(T.nH, T.nF, cg, fg))
        Hstar = O.exact_H(M, scale, Rm, mats['s'])
        ok_b, worst, bad = O.check_bound(mats['Hs'], Hstar, mats['Es'], mats.get('tau_s', 0.0))
    sound = (not r.get('certified')) or pd
    return r, pd, sound, ok_b, worst, bad


def t_rowsum_example():
    K = sp.csr_matrix(np.array([[1 + 2.0 ** -50, -1.0], [-1.0, 1.0]]))
    y = IC._rowwise_fsum_cols(K, np.array([0, 1]), 2)
    rec('T0 stored row-sum residual kept (worked example)', y[0] == 2.0 ** -50 and y[1] == 0.0, value=y.tolist())


def t_oracle_crosscheck():
    T, A, cg, fg = fixture(1e6, nc=3)
    J = blend_J(T, A, 0.5); est = gamma2(A, J, T.nH); agree = True
    for dth in (-1e-6, 1e-6):
        a = O.exact_pd(O.exact_M_int(A, J, T.nH, est + dth)[0])[0]
        b = O.exact_pd_fraction(A, J, T.nH, est + dth)
        agree &= (a == b) and (a == (dth > 0))
    rec('T8 oracle cross-check: integer Bareiss = Fraction LDL^T, and brackets the float estimate', agree, n=T.nF)


def t_groups():
    T, A, cg, fg = fixture(1e4)
    try:
        IC.check_groups(T.nH, T.nF, cg + cg, fg); ok1 = False
    except ValueError:
        ok1 = True
    try:
        IC.check_groups(T.nH, T.nF, [dict(coarse=[], chi=[])], []); ok2 = False
    except ValueError:
        ok2 = True
    R, N = IC.congruence_matrix(T.nH, T.nF, *IC.check_groups(T.nH, T.nF, cg, fg))
    N2 = (N @ N); Rinv = sp.identity(T.nF) - N
    ok3 = N2.nnz == 0 and abs(R @ Rinv - sp.identity(T.nF)).max() == 0
    rec('T6 group checks (overlap, empty rejected; N^2 = 0, R^-1 = I - N exactly)', ok1 and ok2 and ok3)


def t_sweep():
    n_cert = n_pd = 0; allsound = allbound = True; rows = []
    for C in (1.0, 1e4, 1e8, 1e12):
        for high in ('island+type0', 'type0'):
            T, A, cg, fg = fixture(C, high)
            for jname in ('P', 'jacobi3', 'blend0.7'):
                J = (T.P if jname == 'P' else Fx.jacobi_corrected(T, A, 3) if jname == 'jacobi3' else blend_J(T, A, 0.7))
                est = gamma2(A, J, T.nH)
                for dth in (-1e-3, -1e-7, 1e-7, 1e-3):
                    th = est + dth
                    if not 0 < th < 1.5: continue
                    for use in (False, True):
                        r, pd, sound, okb, worst, bad = oracle_check(T, A, J, th, cg if use else [], fg if use else [])
                        allsound &= sound; allbound &= okb
                        n_cert += bool(r.get('certified')); n_pd += pd
                        rows.append(dict(C=C, high=high, J=jname, est=est, dtheta=dth, icc=use, certified=r.get('certified'),
                                         exact_pd=pd, eps=r.get('eps'), cR=r.get('cR'), lmin=r.get('lmin_est'),
                                         bound_worst_ratio=worst, bound_violations=bad))
    rec('T1 sweep: soundness (certified => exact PD) on every case', allsound, cases=len(rows))
    rec('T1 sweep: entrywise error bound dominates the exact error on every case', allbound, cases=len(rows),
        worst_ratio=max(x['bound_worst_ratio'] for x in rows))
    big = [x for x in rows if x['dtheta'] == 1e-3 and x['exact_pd'] and x['icc'] and x['C'] <= 1e8]
    rec('T1 sweep: ICC power at theta = est + 1e-3 within the design range C <= 1e8 (certified / exactly PD)',
        all(x['certified'] for x in big), certified=sum(bool(x['certified']) for x in big), exact_pd=len(big))
    rest = [x for x in rows if x['dtheta'] == 1e-3 and x['exact_pd'] and not (x['icc'] and x['C'] <= 1e8)]
    rec('T1 sweep (reported, not required): power of plain and of C = 1e12 cases', True,
        certified=sum(bool(x['certified']) for x in rest), exact_pd=len(rest),
        not_certified=[dict(C=x['C'], high=x['high'], J=x['J'], icc=x['icc'], eps=x['eps'], lmin=x['lmin'])
                       for x in rest if not x['certified']])
    return rows


def t_gate_either_side():
    """theta = largest float below 0.8; gamma2 tuned to 0.8 -/+ 1e-6 and confirmed exactly."""
    out = {}
    for C in (1e2, 1e8):
        T, A, cg, fg = fixture(C)
        f = lambda t: gamma2(A, blend_J(T, A, t), T.nH)
        for side, target in (('below', 0.8 - 1e-6), ('above', 0.8 + 1e-6)):
            lo, hi = 0.0, 1.0                                       # gamma2 decreases in t
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if f(mid) > target: lo = mid
                else: hi = mid
            J = blend_J(T, A, 0.5 * (lo + hi))
            if side == 'below':
                proof = O.exact_pd(O.exact_M_int(A, J, T.nH, 0.8 - 5e-7)[0])[0]           # gamma2 < 0.8 - 5e-7
            else:
                proof = not O.exact_pd(O.exact_M_int(A, J, T.nH, 0.8 + 5e-7)[0])[0]       # gamma2 >= 0.8 + 5e-7
            res = {}
            for use in (False, True):
                r, pd, sound, okb, worst, bad = oracle_check(T, A, J, IC.prev_float(0.8), cg if use else [], fg if use else [])
                res['icc' if use else 'plain'] = dict(certified=r.get('certified'), exact_pd=pd, sound=sound, bound_ok=okb,
                                                     eps=r.get('eps'), c=r.get('c'), lmin=r.get('lmin_est'))
            want = side == 'below'
            ok = (proof and all(v['sound'] and v['bound_ok'] for v in res.values())
                  and bool(res['icc']['certified']) == want and (want or not res['plain']['certified']))
            out[f'{C:g}/{side}'] = dict(proof=proof, **res)
            rec(f'T2 gate 0.8 {side} (C={C:g}): exact proof; ICC verdict as expected; plain sound', ok,
                **{k: v['certified'] for k, v in res.items()})
    return out


def t_near_singular():
    rows = []; ok = True
    for C in (1e8, 1e12):
        T, A, cg, fg = fixture(C)
        J = blend_J(T, A, 0.5); est = gamma2(A, J, T.nH)
        for dth in (-1e-12, 1e-12, 1e-10):
            for use in (False, True):
                r, pd, sound, okb, worst, bad = oracle_check(T, A, J, est + dth, cg if use else [], fg if use else [])
                ok &= sound and okb
                rows.append(dict(C=C, dtheta=dth, icc=use, certified=r.get('certified'), exact_pd=pd, eps=r.get('eps'),
                                 c=r.get('c'), lmin=r.get('lmin_est')))
    rec('T3 nearly singular (theta within 1e-12 of gamma2): sound, bound valid', ok, cases=len(rows),
        certified=sum(bool(x['certified']) for x in rows))
    return rows


def t_perturbed():
    rows = []; ok = True
    for C in (1e4, 1e8):
        T, A, cg, fg = fixture(C)
        J = blend_J(T, A, 0.8); est = gamma2(A, J, T.nH)
        node = int(cg[0]['chi'][len(cg[0]['chi']) // 2])
        variants = {}
        Ad = A.tolil(copy=True); Ad[node, node] = Ad[node, node] + C * 2.0 ** -20; variants['diag_rowsum'] = Ad.tocsr()
        Aa = A.tolil(copy=True); nb = A[node].indices[A[node].indices != node][0]
        Aa[node, nb] = Aa[node, nb] + C * 2.0 ** -30; variants['asymmetric'] = Aa.tocsr()
        for vn, Av in variants.items():
            estv = gamma2(Av, J, T.nH)
            for dth in (-1e-6, 1e-4):
                for use in (False, True):
                    r, pd, sound, okb, worst, bad = oracle_check(T, Av, J, estv + dth, cg if use else [], fg if use else [])
                    ok &= sound and okb
                    rows.append(dict(C=C, variant=vn, dtheta=dth, icc=use, certified=r.get('certified'), exact_pd=pd,
                                     A_exactly_symmetric=r.get('A_exactly_symmetric'), worst=worst))
    rec('T4 perturbed stored row sums and asymmetric stored A: sound, bound valid', ok, cases=len(rows))
    return rows


def t_near_constant():
    rows = []; ok = True
    rng = np.random.default_rng(7)                                    # synthetic noise, not a coefficient field
    for C in (1e6, 1e10):
        T, A, cg, fg = fixture(C)
        J0 = blend_J(T, A, 0.9)
        for tau in (1e-14, 1e-10):
            J = J0.copy(); rows_isl = cg[0]['chi']
            J[rows_isl] += tau * rng.standard_normal((len(rows_isl), T.nH))
            est = gamma2(A, J, T.nH)
            for dth in (-1e-6, 1e-4):
                for use in (False, True):
                    r, pd, sound, okb, worst, bad = oracle_check(T, A, J, est + dth, cg if use else [], fg if use else [])
                    ok &= sound and okb
                    rows.append(dict(C=C, tau=tau, dtheta=dth, icc=use, certified=r.get('certified'), exact_pd=pd,
                                     d_max_on_chi=r.get('d_max_on_chi'), worst=worst))
    rec('T5 near-constant group columns (noise 1e-14, 1e-10): sound, bound valid', ok, cases=len(rows))
    return rows


def t_backends():
    agree = True; rows = []
    for C in (1e2, 1e8):
        T, A, cg, fg = fixture(C)
        J = blend_J(T, A, 0.6); est = gamma2(A, J, T.nH)
        for dth in (-1e-4, 1e-4):
            v = {}
            for b in ('numpy_loop', 'lapack', 'cvxopt'):
                v[b] = bool(IC.certify(A, J, T.nH, est + dth, cg, fg, backend=b).get('certified'))
            agree &= len(set(v.values())) == 1; rows.append(dict(C=C, dtheta=dth, **v))
    rec('T7 backends agree (numpy loop, LAPACK, CHOLMOD supernodal)', agree, cases=len(rows))
    return rows


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'local'
    t0 = time.time()
    t_rowsum_example(); t_oracle_crosscheck(); t_groups()
    detail = dict(sweep=t_sweep(), gate=t_gate_either_side(), near_singular=t_near_singular(),
                  perturbed=t_perturbed(), near_constant=t_near_constant(), backends=t_backends())
    out = dict(tag=tag, seconds=time.time() - t0, all_passed=all(r['passed'] for r in RES), results=RES, detail=detail)
    json.dump(out, open(f'ICC_TESTS_{tag}.json', 'w'), indent=1, default=float)
    print('ALL PASSED' if out['all_passed'] else 'SOME FAILED', f"({out['seconds']:.0f} s)")
