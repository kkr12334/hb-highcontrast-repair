"""Revision 1 (6 Nov): adds the paired batching comparison and the pair-4 range;
exposes compute() for the portable checker. Numbers for the confirmation and cost sections of Paper 2, computed from
the returned archives (no new runs).
Usage: python3 -I paper_tables_rev1.py <dir with C01..C15 unpacked> <dir containing CONFIRM_OUT_T01> <out json>"""
import json, glob, sys, math, statistics as st
def compute(CDIR, TDIR):
    rows = []
    for f in sorted(glob.glob(CDIR + '/C*/CONFIRM_OUT_C*/CONFIRM_C_C*.jsonl')):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    man = json.load(open(TDIR + '/CONFIRM_OUT_T01/CONFIRM_MANIFEST_confirmation.json'))
    strat = {(m['family'], m['seed']): m['stratum'] for m in man['selected']}
    S = lambda r: strat[(r['family'], r['seed'])]
    SO, PAIRS, CS = ['I0', 'I+', 'A'], (1, 2, 3, 4), (1e2, 1e4, 1e6, 1e8)
    def up4(x):  # round outward (up) to four significant digits
        e = math.floor(math.log10(x)) - 3; return math.ceil(x / 10 ** e - 1e-9) * 10 ** e
    out = {}
    # ---------------- confirmation
    assert len(rows) == 1440 and len({r['key'] for r in rows}) == 1440
    masks = {}
    for r in rows: masks.setdefault((r['family'], r['seed']), []).append(r['outcome'] == 'PASS')
    out['n_cases'] = len(rows); out['n_pass'] = sum(r['outcome'] == 'PASS' for r in rows)
    out['masks_per_stratum'] = {s: sum(1 for k in masks if strat[k] == s) for s in SO}
    out['masks_passing_per_stratum'] = {s: sum(1 for k, v in masks.items() if strat[k] == s and len(v) == 16 and all(v)) for s in SO}
    out['A_by_family'] = {fam: sum(1 for k in masks if strat[k] == 'A' and k[0] == fam) for fam in ('barriers', 'channels')}
    out['max_certified_up4'] = {s: {p: up4(max(r['certified_upper'] for r in rows if S(r) == s and r['pair'] == p)) for p in PAIRS} for s in SO}
    out['max_certified_raw'] = {s: {p: max(r['certified_upper'] for r in rows if S(r) == s and r['pair'] == p) for p in PAIRS} for s in SO}
    out['median_certified'] = {p: st.median(r['certified_upper'] for r in rows if r['pair'] == p) for p in PAIRS}
    out['median_certified_by_C'] = {f'{p}|{C:g}': st.median(r['certified_upper'] for r in rows if r['pair'] == p and r['C'] == C) for p in PAIRS for C in CS}
    out['n_plain'] = sum(r['certified_from'] == 'plain' for r in rows); out['n_icc'] = sum(r['certified_from'] == 'icc' for r in rows)
    icc = {}
    for r in rows:
        if r['certified_from'] == 'icc': icc[f"pair{r['pair']}|{r['C']:g}"] = icc.get(f"pair{r['pair']}|{r['C']:g}", 0) + 1
    out['icc_by_pair_C'] = icc
    out['icc_by_stratum'] = {s: sum(1 for r in rows if r['certified_from'] == 'icc' and S(r) == s) for s in SO}
    out['n_est_above_0.75'] = sum(r['est'] > 0.75 for r in rows)
    B = lambda r: float.fromhex(r['gershgorin_b_hex']) if r.get('gershgorin_b_hex') else None
    assert all(B(r) == float(r['gershgorin_b']) for r in rows if B(r) is not None)   # repr and hex agree
    exc = [r for r in rows if B(r) is not None and B(r) > 2.7751848835]
    out['b_excursions'] = dict(n=len(exc), masks=sorted({f"{r['family']} {r['seed']} ({S(r)})" for r in exc}), pairs=sorted({r['pair'] for r in exc}),
                             b_range=[min(B(r) for r in exc), max(B(r) for r in exc)],
                             cert_range=[min(r['certified_upper'] for r in exc), max(r['certified_upper'] for r in exc)])
    na = [r for r in rows if r['pair'] != 4 and not r.get('aligned')]
    out['n_nonaligned_rows'] = len(na)
    out['max_deflation_rank'] = max(r['caps']['R']['measured'] for r in na)
    out['max_Q_column'] = max(r['caps']['Q_column']['measured'] for r in na); out['max_Q_total'] = max(r['caps']['Q_total']['measured'] for r in na)
    sm = min(na, key=lambda r: r['caps']['S']['margin'])
    out['min_S_margin'] = dict(margin=sm['caps']['S']['margin'], measured=sm['caps']['S']['measured'], limit=sm['caps']['S']['limit'], key=sm['key'])
    out['n_deflated_rows'] = sum(r['caps']['R']['measured'] > 0 for r in na)
    out['n_aligned_rows'] = sum(1 for r in rows if r['pair'] == 4 or r.get('aligned'))
    out['n_aligned_nonpair4'] = sum(1 for r in rows if r['pair'] != 4 and r.get('aligned'))
    # ---------------- cost (phase T)
    T = [json.loads(l) for l in open(TDIR + '/CONFIRM_OUT_T01/CONFIRM_T_T01.jsonl')]; T = [r for r in T if r['family'] != 'const']
    assert len(T) == 1440
    def summ(sel, f):
        v = [f(r) for r in sel]; return dict(n=len(v), median=st.median(v), min=min(v), max=max(v), frac_le_1=sum(x <= 1 for x in v) / len(v))
    cost = {}
    for p in PAIRS:
        sel = [r for r in T if r['pair'] == p]
        cost[f'pair{p}'] = dict(
            one_field=summ(sel, lambda r: r['ratio_k1']),
            application_only=st.median(st.median(a + s for a, s in zip(r['analysis_k1'], r['synthesis_k1'])) / r['baseline']['median'] for r in sel),
            k64_per_field=st.median(r['ratio_k64_per_field'] for r in sel),
            k64_application_per_field=st.median(st.median(a + y for a, y in zip(r['analysis_k64'], r['synthesis_k64'])) / (64 * r['baseline']['median']) for r in sel),
            k64_recomputed=st.median(st.median(s_ + a + y for s_, a, y in zip(r['setup_reps'], r['analysis_k64'], r['synthesis_k64'])) / (64 * r['baseline']['median']) for r in sel),
            end_to_end=st.median(r['ratio_k1_end_to_end'] for r in sel),
            baseline_level=sorted({r['baseline']['level'] for r in sel}),
            baseline_median_s=st.median(r['baseline']['median'] for r in sel),
            baseline_e2e_median_s=st.median(r['baseline']['median_end_to_end'] for r in sel),
            numerator_median_s=st.median(r['numerator_k1_median'] for r in sel),
            storage_bytes_median=st.median(r['logical_transform_storage']['bytes'] for r in sel) if p != 4 else None,
            by_stratum={s: summ([r for r in sel if S(r) == s], lambda r: r['ratio_k1']) for s in SO})
    cost['all_verified'] = all(r.get('ratio_k1') is not None for r in T)
    rt = {}
    for r in T: rt[repr(r['baseline']['matched_rtol'])] = rt.get(repr(r['baseline']['matched_rtol']), 0) + 1
    cost['matched_rtol_counts'] = rt
    out['cost'] = cost
    batch = {}
    for p in PAIRS:
        sel = [r for r in T if r['pair'] == p]
        v = [st.median([(a + y) / 64 for a, y in zip(r['analysis_k64'], r['synthesis_k64'])]) /
             st.median([a + y for a, y in zip(r['analysis_k1'], r['synthesis_k1'])]) for r in sel]
        batch[f'pair{p}'] = dict(median_ratio=st.median(v), n_faster=sum(x < 1 for x in v), n=len(v))
    out['batch_vs_single'] = batch
    v4 = [r['certified_upper'] for r in rows if r['pair'] == 4]
    out['pair4_range'] = [min(v4), max(v4)]
    return out


if __name__ == '__main__':
    CDIR, TDIR, OUT = sys.argv[1:4]
    out = compute(CDIR, TDIR); cost = out['cost']; PAIRS = (1, 2, 3, 4); SO = ['I0', 'I+', 'A']
    json.dump(out, open(OUT, 'w'), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ['n_pass', 'masks_passing_per_stratum', 'A_by_family', 'max_certified_up4', 'n_plain', 'n_icc', 'icc_by_pair_C',
                                           'icc_by_stratum', 'n_est_above_0.75', 'b_excursions', 'max_deflation_rank', 'max_Q_column', 'max_Q_total',
                                           'min_S_margin', 'n_deflated_rows', 'n_aligned_rows', 'n_aligned_nonpair4']}, indent=1, default=str))
    for p in PAIRS:
        c = cost[f'pair{p}']
        print(p, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items() if k not in ('one_field', 'by_stratum')},
              {k: round(v, 4) for k, v in c['one_field'].items()})
    for s in SO: print('pair3', s, {k: round(v, 4) for k, v in cost['pair3']['by_stratum'][s].items()})
    print(cost['matched_rtol_counts'], cost['all_verified'])
    print(out['batch_vs_single'], out['pair4_range'])
