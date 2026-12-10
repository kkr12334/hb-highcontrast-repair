"""Analysis of the registered structured confirmation (endpoints E1, E2, S of the frozen protocol)."""
import json, collections
rows = [json.loads(l) for i in range(3) for l in open(f'REG_SC_{i}.jsonl') if l.strip()]
out = dict(n_rows=len(rows), n_keys=len({r['key'] for r in rows}), status=dict(collections.Counter(r['status'] for r in rows)))
ok = [r for r in rows if r['status'] == 'ok']
out['S_monotone_all'] = all(r['JH_monotone'] for r in ok)
out['S_max_resid'] = max(r['resid_JH'] for r in ok)
classes = ['<=2', '3-4', '5-6', '7-8', '>=9']
worst = {c: {N: None for N in (8, 16, 32, 64)} for c in classes}
for r in ok:
    w = worst[r['r_class']][r['N']]
    if w is None or r['primary_gamma2_1_JH'] > w[0]: worst[r['r_class']][r['N']] = (r['primary_gamma2_1_JH'], r['key'], r['R'])
out['worst_by_class_N'] = worst
E1 = {}
for c in classes:
    a, b = worst[c][32], worst[c][64]
    if a and b: E1[c] = dict(delta=b[0] - a[0], pass_=bool(b[0] - a[0] < 0.01))
out['E1'] = E1
le4 = [r for r in ok if r['R'] <= 4]
w4 = max(le4, key=lambda r: r['primary_gamma2_1_JH'])
out['E2'] = dict(worst=w4['primary_gamma2_1_JH'], key=w4['key'], R=w4['R'], pass_=bool(w4['primary_gamma2_1_JH'] <= 0.90),
                 n_over_090=sum(r['primary_gamma2_1_JH'] > 0.90 for r in le4), keys_over=[r['key'] for r in le4 if r['primary_gamma2_1_JH'] > 0.90])
fams = sorted({r['family'] for r in ok})
out['worst_by_family_N'] = {f: {N: max((r['primary_gamma2_1_JH'] for r in ok if r['family'] == f and r['N'] == N), default=None) for N in (8, 16, 32, 64)} for f in fams}
out['R_by_family_N'] = {f: {N: sorted({r['R'] for r in ok if r['family'] == f and r['N'] == N}) for N in (8, 16, 32, 64)} for f in fams}
# secondary: J_* and controls
out['secondary_max'] = {k: {N: max(r['gamma2'][k]['1'] for r in ok if r['N'] == N) for N in (8, 16, 32, 64)} for k in ('Jstar', 'P', 'JR')}
out['secondary_max_1e8'] = {k: {N: max(r['gamma2'][k]['1e+08'] for r in ok if r['N'] == N) for N in (8, 16, 32, 64)} for k in ('Jstar', 'P', 'JR', 'JH')}
wsJ = {c: {N: max((r['gamma2']['Jstar']['1'] for r in ok if r['r_class'] == c and r['N'] == N), default=None) for N in (32, 64)} for c in classes}
out['Jstar_E1_descriptive'] = {c: (v[64] - v[32]) if v[32] and v[64] else None for c, v in wsJ.items()}
out['Jstar_E2_descriptive'] = max(r['gamma2']['Jstar']['1'] for r in le4)
json.dump(out, open('RESULT_SC.json', 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
