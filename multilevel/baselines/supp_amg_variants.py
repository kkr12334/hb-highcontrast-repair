"""SUPPLEMENTARY (not part of the requested baseline set): is the failure of default smoothed aggregation on the
inclusion families a parameter artefact? Two common non-default SA settings, same PCG / problems / RHS:
  amg_sa_theta0.25 : pyamg.smoothed_aggregation_solver(A, strength=('symmetric', {'theta': 0.25}))
  amg_sa_evolution : pyamg.smoothed_aggregation_solver(A, strength='evolution')
Writes JSON lines to raw/supp/amg_variants.jsonl (kept out of the main tables). Exploratory, NOT registered.
Usage: python supp_amg_variants.py --N 32 64 128
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import sys
import time

import numpy as np
import pyamg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_lib  # noqa: E402
import bl_lib  # noqa: E402

VARIANTS = {'amg_sa_theta0.25': dict(strength=('symmetric', {'theta': 0.25})),
            'amg_sa_evolution': dict(strength='evolution')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, nargs='+', required=True)
    ap.add_argument('--families', nargs='+', default=['F1', 'F3q08', 'F2island'])
    ap.add_argument('--contrasts', type=float, nargs='+', default=[1.0, 1e4, 1e8])
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'raw', 'supp', 'amg_variants.jsonl'))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'a', encoding='utf-8') as fo:
        fo.write(json.dumps(dict(record='header', argv=sys.argv, pyamg=pyamg.__version__, variants={k: repr(v) for k, v in VARIANTS.items()},
                                 blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'), started=time.strftime('%Y-%m-%d %H:%M:%S'))) + '\n')
        for N in a.N:
            m = sc_lib.Mesh(N)
            nf = int(m.free.sum())
            b = bl_lib.rhs(N, nf)
            for fam in a.families:
                for s in (0, 1):
                    high = bl_lib.make_mask(sc_lib, m, fam, N, s)
                    for C in a.contrasts:
                        A = m.stiffness(np.where(high, C, 1.0)).tocsr()
                        A.eliminate_zeros()
                        for name, kw in VARIANTS.items():
                            rec = dict(record='case', N=N, family=fam, seed=s, C=C, method=name, kwargs=repr(kw))
                            try:
                                t0 = time.perf_counter()
                                ml = pyamg.smoothed_aggregation_solver(A, **kw)
                                Mop = ml.aspreconditioner(cycle='V')
                                t1 = time.perf_counter()
                                x, it, conv, rel, lmin, lmax, brk = bl_lib.pcg(A, b, Mop.matvec)
                                t2 = time.perf_counter()
                                rec.update(iterations=int(it), converged=bool(conv), rel_res_recursive=rel,
                                           rel_res_true=float(np.linalg.norm(b - A @ x)), setup_s=t1 - t0, solve_s=t2 - t1,
                                           operator_complexity=float(ml.operator_complexity()),
                                           grid_complexity=float(ml.grid_complexity()), amg_levels=len(ml.levels),
                                           kappa_est=(lmax / lmin if lmin and lmin > 0 else None), breakdown=brk)
                            except Exception as e:
                                rec.update(error=repr(e), converged=False, iterations=None)
                            fo.write(json.dumps(rec) + '\n'); fo.flush()
                            print(N, fam, s, f'{C:.0e}', name, rec.get('iterations'), rec.get('converged'),
                                  f"{rec.get('setup_s', 0):.2f}+{rec.get('solve_s', 0):.2f}s", rec.get('error', ''), flush=True)
        fo.write(json.dumps(dict(record='footer', finished=time.strftime('%Y-%m-%d %H:%M:%S'))) + '\n')


if __name__ == '__main__':
    main()
