"""Revision 1 (5 Nov): populations stated, paired comparisons, timing labels.
Exploratory summary of the confirmation certificate rows; no certificate is recomputed.
Usage: python3 -I cert_information_rev1.py <dir with C01..C15 unpacked archives>"""
import json, glob, sys, statistics as st, collections
root = sys.argv[1]
rows = []
for f in sorted(glob.glob(root + '/C*/CONFIRM_OUT_C*/CONFIRM_C_C*.jsonl')):
    rows += [json.loads(l) for l in open(f) if l.strip()]
assert len(rows) == 1440 and len({r['key'] for r in rows}) == 1440
icc = [r for r in rows if r['certified_from'] == 'icc']
fail79 = [r for r in icc if not any(a['certified'] for a in r['plain']['attempts'])]
tight22 = [r for r in icc if any(a['certified'] for a in r['plain']['attempts'])]
gate_reached = all(any(abs(a['theta'] - r['plain']['gate']) < 1e-12 for a in r['plain']['attempts']) for r in fail79)
o = {'n_icc': len(icc), 'n_plain_failed_through_gate': len(fail79), 'gate_rung_reached_in_all_79': gate_reached,
     'n_plain_certified_only_looser': len(tight22),
     'fail79_by_pair_C': dict(collections.Counter(f"pair{r['pair']}|C={r['C']:g}" for r in fail79))}
# ranges over the 79 cases only (marginal ranges; not a paired inequality)
o['fail79_est_range'] = [min(r['est'] for r in fail79), max(r['est'] for r in fail79)]
o['fail79_min_plain_lmin_est_range'] = [min(min(a['lmin_est'] for a in r['plain']['attempts']) for r in fail79),
                                        max(min(a['lmin_est'] for a in r['plain']['attempts']) for r in fail79)]
o['fail79_median_plain_shift_range'] = [min(st.median(a['c'] for a in r['plain']['attempts']) for r in fail79),
                                        max(st.median(a['c'] for a in r['plain']['attempts']) for r in fail79)]
o['fail79_icc_first_rung_lmin_est_range'] = [min(r['icc']['attempts'][0]['lmin_est'] for r in fail79),
                                             max(r['icc']['attempts'][0]['lmin_est'] for r in fail79)]
# paired diagnostics (eigenvalue estimates; acceptance comes from the certificate itself)
att79 = [a for r in fail79 for a in r['plain']['attempts']]
o['fail79_plain_attempts'] = len(att79)
o['fail79_plain_attempts_with_lmin_est_below_shift'] = sum(a['lmin_est'] < a['c'] for a in att79)
def first_rung_pair(r):
    p0, i0 = r['plain']['attempts'][0], r['icc']['attempts'][0]
    assert abs(p0['theta'] - i0['theta']) < 1e-15, 'first rungs differ'
    return p0['lmin_est'] < p0['c'], i0['lmin_est'] > i0['c']
fr = [first_rung_pair(r) for r in icc]
o['icc101_first_rung_plain_est_below_shift'] = sum(a for a, _ in fr)
o['icc101_first_rung_icc_est_above_shift'] = sum(b for _, b in fr)
o['icc101_icc_certified_at_first_rung'] = sum(r['icc']['attempts'][0]['certified'] for r in icc)
ratio = [min(a['theta'] for a in r['plain']['attempts'] if a['certified']) / r['certified_upper'] for r in tight22]
o['tight22_plain_over_icc_bound_range'] = [min(ratio), max(ratio)]
# timing: two different quantities, labelled
def final_test_s(r):
    return next(a for a in r[r['certified_from']]['attempts'] if a['certified'])['test_s']
o['timing'] = {f'pair{p}': {'case_wall_time_s_median': st.median(r['case_seconds'] for r in rows if r['pair'] == p),
                            'final_successful_test_s_median': st.median(final_test_s(r) for r in rows if r['pair'] == p)}
               for p in (1, 2, 3, 4)}
json.dump(o, open('CERT_INFORMATION_REV1_2026-11-05.json', 'w'), indent=1)
for k, v in o.items(): print(k, v)
