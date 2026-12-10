"""Compare repeat runs in raw/repro/*.jsonl with the main records in RESULTS_BASELINES.json (same key
(N, family, seed, C, method)); writes REPRO.json. Exploratory, NOT registered. Usage: python compare_repro.py"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
main = json.load(open(os.path.join(HERE, 'RESULTS_BASELINES.json'), encoding='utf-8'))['records']
M = {(r['N'], r['family'], r['seed'], r['C'], r['method']): r for r in main}
out = {}
for fn in sorted(glob.glob(os.path.join(HERE, 'raw', 'repro', '*.jsonl'))):
    rows, hdr = [], None
    for line in open(fn, encoding='utf-8'):
        r = json.loads(line)
        if r['record'] == 'header':
            hdr = r
        if r['record'] != 'case':
            continue
        k = (r['N'], r['family'], r['seed'], r['C'], r['method'])
        if k not in M:
            continue
        a = M[k]
        rows.append(dict(N=k[0], family=k[1], seed=k[2], C=k[3], method=k[4], it_main=a['iterations'],
                         it_repeat=r['iterations'], conv_main=a['converged'], conv_repeat=r['converged'],
                         coarse_dim_main=a.get('coarse_dim'), coarse_dim_repeat=r.get('coarse_dim')))
    diff = [x for x in rows if x['it_main'] != x['it_repeat'] or x['coarse_dim_main'] != x['coarse_dim_repeat']]
    out[os.path.basename(fn)] = dict(blas_threads=(hdr or {}).get('env', {}).get('blas_threads'), n_compared=len(rows),
                                     n_identical=len(rows) - len(diff),
                                     max_abs_it_diff=max((abs(x['it_main'] - x['it_repeat']) for x in rows), default=None),
                                     differing=diff)
json.dump(out, open(os.path.join(HERE, 'REPRO.json'), 'w', encoding='utf-8'), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'differing'} for k, v in out.items()}, indent=1))
for k, v in out.items():
    for x in v['differing']:
        print(k, x)
