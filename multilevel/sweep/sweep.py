"""Parametric contrast sweep (2 Dec 2026; exploratory, not registered).
One geometry, ten contrasts. J_H multilevel: the hierarchy (J_l, coarse forms A_lo^l, G^l) is built ONCE, because it
does not depend on C; per contrast only A^l = A_lo^l + C G^l, the detail factorisations and the coarsest
factorisation are formed. Baselines (RS-AMG, SA-AMG, GenEO tau=0.3, two-level AS with P1 coarse space) are set up
from scratch for every contrast, as they depend on the coefficient. Same mesh, masks and right-hand side as Phase 1 and
the baselines. Timings: one process, Python implementations (pyamg's setup and cycle are compiled), so wall-clock
comparisons are indicative only. Usage: python sweep.py OUT.json [N]"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'baselines'))
import ml_jh as M                      # noqa: E402
import bl_lib as B                     # noqa: E402
import sc_lib as L                     # noqa: E402

CS = [1.0, 3.0, 10.0, 30.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e8]
FAMS = ['F1', 'F3q08', 'F4k8', 'F2channel']
BASEL = ['amg_rs', 'amg_sa', 'geneo_tau0.3', 'as2_p1']


def main():
    out = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    m = L.Mesh(N); fr = np.where(m.free)[0]
    b_nat = B.rhs(N, len(fr))
    dec = B.Decomposition(m)
    res = dict(N=N, contrasts=CS, cases={})
    for fam in FAMS:
        high = B.make_mask(L, m, fam, N, 0)
        rec = dict(n_high=int(high.sum()))
        t0 = time.perf_counter(); H = M.Hierarchy(N, high, 4, 'JH'); rec['JH_hierarchy_s'] = time.perf_counter() - t0
        rec['JH_fill_max'] = max(f['ratio'] for f in H.fill())
        order = M.level_frame(N)['order']; b = b_nat[order]
        rows = {'JH-K-exact': []}
        for C in CS:
            t0 = time.perf_counter(); pc = M.AMLI(H, C, cycle='K', nu=3, detail='exact'); t1 = time.perf_counter()
            x, it, rel = M.fcg(pc.ops[0]['A'], b, lambda r: pc.apply(0, r), maxit=500, rtol=1e-8)
            t2 = time.perf_counter()
            rows['JH-K-exact'].append(dict(C=C, it=it, relres=rel, setup_s=t1 - t0, solve_s=t2 - t1))
        for meth in BASEL:
            rows[meth] = []
            for C in CS:
                kappa = np.where(high, C, 1.0); A = m.stiffness(kappa); A.eliminate_zeros()
                r = B.run_method(meth, m, dec, A, kappa, b_nat)
                rows[meth].append(dict(C=C, it=r['iterations'], conv=r['converged'], setup_s=r['setup_s'],
                                       solve_s=r['solve_s'], relres_true=r['rel_res_true']))
        rec['runs'] = rows
        tot = {k: sum(r['setup_s'] + r['solve_s'] for r in v) for k, v in rows.items()}
        tot['JH-K-exact'] += rec['JH_hierarchy_s']
        rec['total_s_over_sweep'] = tot
        res['cases'][fam] = rec
        print(fam, 'hier %.1fs' % rec['JH_hierarchy_s'], {k: [r['it'] for r in v] for k, v in rows.items()},
              {k: round(v, 1) for k, v in tot.items()}, flush=True)
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
