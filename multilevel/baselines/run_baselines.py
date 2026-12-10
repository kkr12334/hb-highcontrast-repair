"""Run the baseline preconditioners on the development problems and append one JSON record per
(method, N, family, seed, C) to a JSON-lines file (exploratory, NOT registered).

Usage (from this folder):
  python run_baselines.py --N 32 64 --families F1 F2channel F2island --out raw/part_A.jsonl
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # single-threaded BLAS: reproducible single-process timings
import argparse
import json
import platform
import sys
import time
import traceback
import warnings

import numpy as np
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_lib  # noqa: E402
import bl_lib  # noqa: E402

ALL_METHODS = ['jacobi', 'as2_p1', 'geneo_tau0.1', 'geneo_tau0.3', 'amg_sa', 'amg_rs']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, nargs='+', required=True)
    ap.add_argument('--families', nargs='+', default=bl_lib.FAMILIES)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--contrasts', type=float, nargs='+', default=bl_lib.CONTRASTS)
    ap.add_argument('--methods', nargs='+', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    methods = a.methods or list(ALL_METHODS)
    try:
        import pyamg
        pyamg_version = pyamg.__version__
    except Exception as e:  # pragma: no cover
        pyamg_version = None
        methods = [mm for mm in methods if not mm.startswith('amg')]
        print('pyamg not importable, AMG skipped:', e, flush=True)
    env = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, pyamg=pyamg_version,
               platform=platform.platform(), blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'a', encoding='utf-8') as fo:
        fo.write(json.dumps(dict(record='header', argv=sys.argv, env=env, methods=methods,
                                 started=time.strftime('%Y-%m-%d %H:%M:%S'))) + '\n')
        fo.flush()
        for N in a.N:
            t0 = time.perf_counter()
            m = sc_lib.Mesh(N)
            dec = bl_lib.Decomposition(m, ncell=8, ovl=1)
            nf = int(m.free.sum())
            b = bl_lib.rhs(N, nf)
            print(f'N={N} mesh+decomposition {time.perf_counter() - t0:.2f}s  n_free={nf}  {dec.info()}', flush=True)
            for fam in a.families:
                for s in a.seeds:
                    high = bl_lib.make_mask(sc_lib, m, fam, N, s)
                    for C in a.contrasts:
                        kappa = np.where(high, C, 1.0)
                        A0 = m.stiffness(kappa)
                        nnz_stored = int(A0.nnz)
                        A = A0.tocsr()
                        A.eliminate_zeros()
                        base = dict(record='case', N=N, family=fam, seed=s, mask_seed=bl_lib.mask_seed(fam, N, s),
                                    C=C, n_free=nf, n_high_tris=int(high.sum()), nnz_A_stored=nnz_stored,
                                    nnz_A=int(A.nnz), **{f'dd_{k}': v for k, v in dec.info().items()})
                        for meth in methods:
                            rec = dict(base)
                            try:
                                with warnings.catch_warnings(record=True) as wl:
                                    warnings.simplefilter('always')
                                    rec.update(bl_lib.run_method(meth, m, dec, A, kappa, b))
                                rec['warnings'] = sorted(set(str(w.message)[:200] for w in wl))
                            except Exception as e:
                                rec.update(method=meth, error=repr(e), traceback=traceback.format_exc()[-1500:],
                                           converged=False, iterations=None)
                            fo.write(json.dumps(rec) + '\n')
                            fo.flush()
                            print(f"N={N} {fam} s={s} C={C:.0e} {meth:13s} it={rec.get('iterations')} "
                                  f"conv={rec.get('converged')} true={rec.get('rel_res_true', float('nan')):.1e} "
                                  f"setup={rec.get('setup_s', float('nan')):.2f}s solve={rec.get('solve_s', float('nan')):.2f}s "
                                  f"cdim={rec.get('coarse_dim')} {rec.get('error', '')}", flush=True)
        fo.write(json.dumps(dict(record='footer', finished=time.strftime('%Y-%m-%d %H:%M:%S'))) + '\n')


if __name__ == '__main__':
    main()
