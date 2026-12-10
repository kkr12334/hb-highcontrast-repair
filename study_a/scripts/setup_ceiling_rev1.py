"""Revision 1 (5 Nov): per-repetition pairing.
Exploratory, post-confirmation: setup anatomy and a zero-cost-setup counterfactual for the IR setup buckets.
For each case and repetition i: L_i = type0_discovery_i + interval_i + deflation_setup_i + inner_setup_i,
N_i = setup_total_i + analysis_k1_i + synthesis_k1_i (the frozen numerator), oracle_case = median_i(N_i - L_i)/baseline_median.
Group values are medians of case values. Application-only: median_i(analysis_i + synthesis_i)/baseline_median.
Assembly share of setup: median_i(assembly_i / total_i) per case, then median over the group.
Usage: python3 -I setup_ceiling_rev1.py <dir containing CONFIRM_OUT_T01/>"""
import json, sys, statistics as st, collections
root = sys.argv[1]
rows = [json.loads(l) for l in open(root + '/CONFIRM_OUT_T01/CONFIRM_T_T01.jsonl')]
man = json.load(open(root + '/CONFIRM_OUT_T01/CONFIRM_MANIFEST_confirmation.json'))
strat = {(m['family'], m['seed']): m['stratum'] for m in man['selected']}
prim = [r for r in rows if r['family'] != 'const']; assert len(prim) == 1440
LEARN = ['type0_discovery', 'interval', 'deflation_setup', 'inner_setup']
med = st.median
def case(r):
    sp, a1, s1 = r['setup_parts'], r['analysis_k1'], r['synthesis_k1']; b = r['baseline']['median']
    n = len(sp); assert n == len(a1) == len(s1) == len(r['numerator_k1_reps'])
    N = [sp[i]['total'] + a1[i] + s1[i] for i in range(n)]
    assert max(abs(N[i] - r['numerator_k1_reps'][i]) for i in range(n)) < 1e-12, 'numerator not reconstructed'
    L = [sum(sp[i].get(k, 0.0) for k in LEARN) for i in range(n)]
    return dict(ratio=r['ratio_k1'], ratio_recomputed=med(N) / b, oracle=med([N[i] - L[i] for i in range(n)]) / b,
                removed_ms=1e3 * med(L), app_only=med([a1[i] + s1[i] for i in range(n)]) / b,
                asm_share=med([sp[i]['assembly'] / sp[i]['total'] for i in range(n)]),
                setup_share=med([sp[i]['total'] / N[i] for i in range(n)]))
groups = collections.defaultdict(list); diffs = []
for r in prim:
    c = case(r); diffs.append(abs(c['ratio'] - c['ratio_recomputed']))
    groups[(r['pair'], 'all')].append(c); groups[(r['pair'], strat[(r['family'], r['seed'])])].append(c)
out = {'max_abs_ratio_reconstruction_error': max(diffs)}
for (p, s), L in sorted(groups.items()):
    out[f'{p}|{s}'] = {k: med([x[k] for x in L]) for k in L[0]} | {'n': len(L)}
json.dump(out, open('SETUP_CEILING_REV1_2026-11-05.json', 'w'), indent=1)
print('max |ratio - recomputed|', out['max_abs_ratio_reconstruction_error'])
print(f"{'pair':>4} {'str':>4} {'n':>4} {'ratio':>9} {'oracle':>9} {'removed ms':>10} {'app-only':>9} {'asm/setup':>9} {'setup/N':>8}")
for (p, s) in sorted(groups):
    g = out[f'{p}|{s}']
    print(f"{p:>4} {s:>4} {g['n']:>4} {g['ratio']:9.6f} {g['oracle']:9.6f} {g['removed_ms']:10.3f} {g['app_only']:9.6f} {g['asm_share']:9.4f} {g['setup_share']:8.4f}")
