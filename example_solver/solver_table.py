"""Task 2: two-level solver comparison (illustrative small dense tests, not a registered study).

Shapes, meshes, N = 8, 16, 24, right-hand sides (numpy default_rng(0), one standard-normal b per (shape, N),
drawn in the order of salvage thmR.py / compare_std.py), PCG (salvage pcg.pcg_iters: x0 = 0, stop at
||r|| <= 1e-8 ||b||, maxit 2000) and the additive preconditioner (salvage pcg.prec) are those of the
27 Nov salvage code.  Preconditioners, at C = 1e8 and C = 1:
  (i)   std    HB additive two-level, coarse range(P), detail W, exact blocks
  (ii)  JR     same with coarse range(J_R) (Theorem R / explicit repair)
  (iii) JH     same with coarse range(J_H) (component-harmonic map)
  (iv)  schwarz  P A_H^{-1} P^T + diag(A)^{-1} (salvage compare_std.py)
Also: (ii') JR_salvage_cols = salvage thmR_space columns (same span as J_R), for the reproduction check.
For (i)-(iii): gamma~^2_C by the cosine identity, 1 - gamma~^2 = lambda_min(S, J^T A J) (computed as
1/lambda_max(J^T A J, S)); kappa = (1+gamma)/(1-gamma) (exact for an additive two-level direct-sum
preconditioner with exact blocks), cross-checked by an independent symmetric generalized eigen solve of
the preconditioned operator.  For (iv): kappa from the symmetric form L^T A L, B^{-1} = L L^T.
Rounding sensitivity: PCG is repeated with NPERT right-hand sides b (1 + 1e-12 xi), xi ~ N(0,1).

Usage: python solver_table.py                      -> solver_table.json
       python solver_table.py --iters-only OUT.json -> iterations only (used by pcg_kernel_sensitivity.py)
"""
import json, os, sys, time, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hbtools import (Problem, SHAPE_ORDER, prec, pcg_iters, mus, kappa_additive, kappa_schwarz,  # noqa: E402
                     schwarz_prec)

NS = [8, 16, 24]
CS = [1e8, 1.0]
NPERT = 4


def main():
    iters_only = '--iters-only' in sys.argv
    outname = sys.argv[sys.argv.index('--iters-only') + 1] if iters_only else os.path.join(HERE, 'solver_table.json')
    t00 = time.time()
    out = dict(description=__doc__, python=sys.version, numpy=np.__version__, platform=platform.platform(),
               env={k: os.environ.get(k) for k in ('OPENBLAS_CORETYPE', 'OPENBLAS_NUM_THREADS')},
               iters_only=iters_only, cases=[])
    rng = np.random.default_rng(0)
    for name in SHAPE_ORDER:
        for N in NS:
            t0 = time.time()
            pr = Problem(N, name)
            b = rng.standard_normal(len(pr.free))
            case = dict(shape=name, N=N, counts=pr.counts(), JH_info=pr.JH_info, n_islands_JR=len(pr.islands),
                        b_first3=b[:3].tolist())
            Pm = pr.JR_salvage_span()
            case['JR_span_check'] = dict(rank_JR=int(np.linalg.matrix_rank(pr.JR)),
                                         rank_JR_and_salvage_cols=int(np.linalg.matrix_rank(np.hstack([pr.JR, Pm]))),
                                         JR_right_inverse_err=float(np.abs(pr.JR[pr.ci] - np.eye(len(pr.cfree))).max()))
            rp = np.random.default_rng(1000 + 100 * NS.index(N) + SHAPE_ORDER.index(name))
            bps = [b * (1 + 1e-12 * rp.standard_normal(b.size)) for _ in range(NPERT)]
            for C in CS:
                A = pr.A(C)
                res = {}
                Bs = {'std': prec(A, pr.P, pr.E), 'JR': prec(A, pr.JR, pr.E), 'JH': prec(A, pr.JH, pr.E),
                      'JR_salvage_cols': prec(A, Pm, pr.E), 'schwarz': schwarz_prec(A, pr.P)}
                for k, Bi in Bs.items():
                    it = pcg_iters(A, Bi, b)
                    itp = [pcg_iters(A, Bi, bp) for bp in bps]
                    res[k] = dict(iters=it, iters_perturbed=itp, iters_min=min([it] + itp), iters_max=max([it] + itp))
                if not iters_only:
                    S = pr.schur(A)
                    mu_std = None
                    for k, J in (('std', pr.P), ('JR', pr.JR), ('JH', pr.JH)):
                        mu, mud = mus(S, A, J)
                        m0 = mu[0]; gam = np.sqrt(1 - m0)
                        lmax, lmin = kappa_additive(A, J, pr.E)
                        res[k].update(gamma2=float(1 - m0), one_minus_gamma2=float(m0),
                                      one_minus_gamma2_direct=float(mud[0]),
                                      kappa=float((1 + gam) ** 2 / m0),          # (1+g)/(1-g), 1-g = m0/(1+g)
                                      kappa_eig=float(lmax / lmin), lam_max_eig=lmax, lam_min_eig=lmin,
                                      gamma_from_lam_max=float(lmax - 1), gamma_from_lam_min=float(1 - lmin))
                        if k == 'std':
                            mu_std = mu
                    res['std']['n_mu_below_1e-3'] = int(np.sum(mu_std < 1e-3))
                    res['std']['n_prec_eigs_below_1e-4'] = int(np.sum(1 - np.sqrt(np.clip(1 - mu_std, 0, 1)) < 1e-4))
                    res['std']['mu_first'] = mu_std[:min(len(mu_std), pr.d + 3)].tolist()
                    lmax, lmin = kappa_schwarz(A, Bs['schwarz'])
                    res['schwarz'].update(kappa=lmax / lmin, lam_max=lmax, lam_min=lmin)
                case['C=%g' % C] = res
            case['seconds'] = time.time() - t0
            out['cases'].append(case)
            r8, r1 = case['C=1e+08'], case['C=1']
            print(f"{name:17s} N={N:2d} d={pr.d:2d} | C=1e8 it std {r8['std']['iters']:4d} JR {r8['JR']['iters']:3d} "
                  f"(salv cols {r8['JR_salvage_cols']['iters']:3d}) JH {r8['JH']['iters']:3d} schw {r8['schwarz']['iters']:3d}"
                  f" | C=1 it std {r1['std']['iters']:3d} JR {r1['JR']['iters']:3d} JH {r1['JH']['iters']:3d} "
                  f"schw {r1['schwarz']['iters']:3d} | {case['seconds']:.1f}s", flush=True)
            if not iters_only:
                print('    gamma2 C=1e8: std 1-%.3e  JR %.4f  JH %.4f | C=1: std %.4f JR %.4f JH %.4f | kappa C=1e8 '
                      'std %.3e (eig %.3e) JR %.2f (eig %.2f) JH %.2f (eig %.2f)' % (
                          r8['std']['one_minus_gamma2'], r8['JR']['gamma2'], r8['JH']['gamma2'], r1['std']['gamma2'],
                          r1['JR']['gamma2'], r1['JH']['gamma2'], r8['std']['kappa'], r8['std']['kappa_eig'],
                          r8['JR']['kappa'], r8['JR']['kappa_eig'], r8['JH']['kappa'], r8['JH']['kappa_eig']), flush=True)
            json.dump(out, open(outname, 'w'), indent=1)
    out['seconds_total'] = time.time() - t00
    json.dump(out, open(outname, 'w'), indent=1)


if __name__ == '__main__':
    main()
