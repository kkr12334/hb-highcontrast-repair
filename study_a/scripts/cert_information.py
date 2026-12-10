"""Exploratory summary from the confirmation certificate rows (no new computation of certificates).
For the 101 cases certified through the ICC (island-congruence) ladder: what the plain ladder did.
Usage: python3 -I cert_information.py <dir containing C01..C15 unpacked archives> <manifest json>"""
import json, glob, sys, statistics as st, collections
root, man = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(root + '/C*/CONFIRM_OUT_C*/CONFIRM_C_C*.jsonl')):
    rows += [json.loads(l) for l in open(f) if l.strip()]
M = json.load(open(man)); strat = {(m['family'], m['seed']): m['stratum'] for m in M['selected']}
assert len(rows) == 1440 and len({r['key'] for r in rows}) == 1440
icc = [r for r in rows if r['certified_from'] == 'icc']
plain = [r for r in rows if r['certified_from'] == 'plain']
out = {'n_rows': len(rows), 'n_icc': len(icc), 'n_plain': len(plain)}
# plain ladder in ICC cases
pl_any_cert = sum(any(a['certified'] for a in r['plain']['attempts']) for r in icc)
pl_max_theta = [max(a['theta'] for a in r['plain']['attempts']) for r in icc]
pl_reasons = collections.Counter(a['reason'].split('(')[0] for r in icc for a in r['plain']['attempts'])
pl_margin = [max(a['margin_est'] for a in r['plain']['attempts']) for r in icc]
pl_lmin = [min(a['lmin_est'] for a in r['plain']['attempts']) for r in icc]
pl_c = [st.median(a['c'] for a in r['plain']['attempts']) for r in icc]
ic_lmin = [r['icc']['attempts'][-1]['lmin_est'] for r in icc]
ic_first = sum(len(r['icc']['attempts']) == 1 for r in icc)
est = [r['est'] for r in icc]
gate_tried = sum(any(abs(a['theta'] - r['plain']['gate']) < 1e-12 for a in r['plain']['attempts']) for r in icc)
out.update(dict(
    icc_cases_where_plain_certified_any_rung=pl_any_cert,
    icc_cases_where_plain_tried_the_gate=gate_tried,
    plain_max_theta_tried_range=[min(pl_max_theta), max(pl_max_theta)],
    plain_failure_reasons=dict(pl_reasons),
    plain_best_margin_est_range=[min(pl_margin), max(pl_margin)],
    plain_lmin_est_range=[min(pl_lmin), max(pl_lmin)],
    plain_shift_c_median_range=[min(pl_c), max(pl_c)],
    icc_lmin_est_range=[min(ic_lmin), max(ic_lmin)],
    icc_certified_at_first_rung=ic_first,
    est_range_icc_cases=[min(est), max(est)],
    icc_by_stratum=dict(collections.Counter(strat[(r['family'], r['seed'])] for r in icc)),
    icc_by_pair_C=dict(collections.Counter(f"pair{r['pair']}|C={r['C']:g}" for r in icc)),
    deflated_among_icc=sum((r.get('deflation_rank') or 0) > 0 for r in icc), r0_among_icc=sum(bool(r.get('aligned')) for r in icc),
))
# plain cases: how many plain certificates needed more than one rung
out['plain_cases_first_rung'] = sum(next(i for i, a in enumerate(r['plain']['attempts']) if a['certified']) == 0 for r in plain)
json.dump(out, open('CERT_INFORMATION_2026-11-05.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
# Split the ICC cases: plain impossible up to the gate vs plain only looser
no_plain = [r for r in icc if not any(a['certified'] for a in r['plain']['attempts'])]
no_plain_gate = [r for r in no_plain if any(abs(a['theta'] - r['plain']['gate']) < 1e-12 for a in r['plain']['attempts'])]
loose = [r for r in icc if any(a['certified'] for a in r['plain']['attempts'])]
loose_theta = [min(a['theta'] for a in r['plain']['attempts'] if a['certified']) for r in loose]
loose_ratio = [min(a['theta'] for a in r['plain']['attempts'] if a['certified']) / r['certified_upper'] for r in loose]
extra = dict(
    icc_cases_plain_failed_every_rung=len(no_plain),
    of_which_gate_rung_tried_and_failed=len(no_plain_gate),
    of_which_gate_not_reached=len(no_plain) - len(no_plain_gate),
    no_plain_by_pair_C=dict(collections.Counter(f"pair{r['pair']}|C={r['C']:g}" for r in no_plain)),
    no_plain_est_range=[min(r['est'] for r in no_plain), max(r['est'] for r in no_plain)],
    loose_cases=len(loose), loose_by_pair_C=dict(collections.Counter(f"pair{r['pair']}|C={r['C']:g}" for r in loose)),
    loose_plain_theta_range=[min(loose_theta), max(loose_theta)],
    loose_plain_over_icc_bound_range=[min(loose_ratio), max(loose_ratio)],
)
out.update(extra); json.dump(out, open('CERT_INFORMATION_2026-11-05.json', 'w'), indent=1)
for k, v in extra.items(): print(k, v)
# rung structure of the plain ladder in a no-gate case
r = [x for x in no_plain if x not in no_plain_gate]
if r: print('example not reaching gate:', r[0]['key'], [round(a['theta'], 6) for a in r[0]['plain']['attempts']], r[0]['plain'].get('stop_reason'), list(r[0]['plain'].keys()))
# Certificate cost (descriptive): case wall time and the certifying attempt's time, by pair
cost = {}
for p in [1, 2, 3, 4]:
    rp = [r for r in rows if r['pair'] == p]
    def cert_attempt(r):
        lad = r[r['certified_from']]['attempts']; return next(a for a in lad if a['certified'])
    cost[f'pair{p}'] = dict(
        n=len(rp),
        case_seconds_median=st.median(r['case_seconds'] for r in rp),
        case_seconds_range=[min(r['case_seconds'] for r in rp), max(r['case_seconds'] for r in rp)],
        certifying_attempt_test_s_median=st.median(cert_attempt(r)['test_s'] for r in rp),
        J_density_median=(st.median(r['J_density'] for r in rp if r.get('J_density') is not None) if any(r.get('J_density') is not None for r in rp) else None),
        n_order_median=st.median(cert_attempt(r)['n'] for r in rp))
out['cert_cost'] = cost; json.dump(out, open('CERT_INFORMATION_2026-11-05.json', 'w'), indent=1)
for k, v in cost.items(): print(k, v)
