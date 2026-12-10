"""Lanczos (CG-coefficient) condition-number estimates and GenEO coarse dims from RESULTS_BASELINES.json
-> KAPPA_SUMMARY.json. Max over families and seeds, per (N, method, C). Exploratory, NOT registered."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, 'RESULTS_BASELINES.json'), encoding='utf-8'))['records']
out = {}
for N in (32, 64, 128):
    for meth in ('as2_p1', 'geneo_tau0.1', 'geneo_tau0.3', 'amg_sa', 'amg_rs'):
        for C in (1.0, 1e2, 1e4, 1e6, 1e8):
            rs = [r for r in R if r['N'] == N and r['method'] == meth and r['C'] == C and r.get('kappa_est')]
            if not rs: continue
            w = max(rs, key=lambda r: r['kappa_est'])
            d = dict(kappa_est_max=w['kappa_est'], worst=f"{w['family']} s{w['seed']}")
            if meth.startswith('geneo'):
                d['coarse_dim_max'] = max(r['coarse_dim'] for r in rs)
                d['subs_cap_binding_max'] = max(r['geneo_n_subs_cap_binding'] for r in rs)
                d['n_per_sub_max'] = max(r['geneo_n_per_sub_max'] for r in rs)
            out[f'N{N}|{meth}|C{C:g}'] = d
json.dump(out, open(os.path.join(H, 'KAPPA_SUMMARY.json'), 'w', encoding='utf-8'), indent=1)
for k, v in out.items():
    if 'geneo' in k or 'C1e+08' in k or 'C1|' in k: print(k, v)
