"""Collect the numbers quoted in README.md from the result JSONs into summary.json (no new computation)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
L = lambda f: json.load(open(os.path.join(HERE, f)))
EX, ST, RP, SE, T0 = (L('example_channel.json'), L('solver_table.json'), L('reproduce_salvage.json'),
                      L('pcg_sensitivity.json'), L('test_jh_type0.json'))
C8, C1 = 'C=1e+08', 'C=1'
out = {}

# ---- Task 1
ck = EX['checks']
out['example'] = dict(
    counts_own=EX['counts_own'], counts_salvage=EX['counts_salvage_scaling_count'],
    counts_hbcbs=EX['hbcbs_crosscheck']['counts_hbcbs'], anchored=EX['anchored'],
    hbcbs_crosscheck={k: v for k, v in EX['hbcbs_crosscheck'].items() if k != 'counts_hbcbs'},
    JH_info=EX['JH_info'], JH_g_equals_p=EX['JH_g_equals_p_max_abs_rel'],
    **{k: ck[k] for k in ('n_mu_below_1em3_at_C1e8', 'count_equals_d', 'mu_d_at_C1e8', 'mu_dplus1_at_C1e8',
                          'gap_ratio_mu_dplus1_over_mu_d_at_C1e8', 'C_times_mu_k_at_C1e8', 'loglog_slopes_C_1e4_to_1e8',
                          'JH_gamma2_max_increment', 'JH_gamma2_nonincreasing_tol_1em12', 'JR_gamma2_max_increment',
                          'gamma2_at_C1', 'gamma2_at_C1e8', 'one_minus_gamma2_std_at_C1e8')},
    max_rel_diff_mu_reversed_vs_direct=max(ck['max_rel_diff_mu_reversed_vs_direct_per_C']),
    gamma2_JH_at_C=[(r['C'], r['gamma2_JH']) for r in EX['sweep'][::4]],
    JR_gamma2_min_increment=min(b['gamma2_JR'] - a['gamma2_JR'] for a, b in zip(EX['sweep'][:-1], EX['sweep'][1:])),
    gamma2_JR_at_C=[(r['C'], r['gamma2_JR']) for r in EX['sweep'][::4]])

# ---- Task 2
cases = ST['cases']


def rng_(key, C, field='iters'):
    v = [c[C][key][field] for c in cases]
    return [min(v), max(v)]


out['solver'] = dict(
    rows=[dict(shape=c['shape'], N=c['N'], **{k: c['counts'][k] for k in ('Z', 'n_f', 'n_c', 'd')},
               it_C1e8={k: c[C8][k]['iters'] for k in ('std', 'JR', 'JH', 'schwarz')},
               it_C1={k: c[C1][k]['iters'] for k in ('std', 'JR', 'JH', 'schwarz')},
               gamma2_C1={k: c[C1][k]['gamma2'] for k in ('std', 'JR', 'JH')},
               gamma2_C1e8={k: c[C8][k]['gamma2'] for k in ('JR', 'JH')},
               one_minus_gamma2_std_C1e8=c[C8]['std']['one_minus_gamma2'],
               kappa_C1e8={k: c[C8][k]['kappa'] for k in ('std', 'JR', 'JH', 'schwarz')},
               kappa_C1={k: c[C1][k]['kappa'] for k in ('std', 'JR', 'JH', 'schwarz')}) for c in cases],
    ranges={f'{k}_{C}': rng_(k, C) for k in ('std', 'JR', 'JH', 'schwarz') for C in (C8, C1)},
    gamma2_ranges={f'{k}_{C}': rng_(k, C, 'gamma2') for k in ('std', 'JR', 'JH') for C in (C8, C1)},
    one_minus_gamma2_std_C1e8_range=rng_('std', C8, 'one_minus_gamma2'),
    kappa_ranges={f'{k}_{C}': rng_(k, C, 'kappa') for k in ('std', 'JR', 'JH', 'schwarz') for C in (C8, C1)},
    d_count_check_all=all(c[C8]['std']['n_mu_below_1e-3'] == c['counts']['d'] == c[C8]['std']['n_prec_eigs_below_1e-4']
                          for c in cases),
    d_count_at_C1_all_zero=all(c[C1]['std']['n_mu_below_1e-3'] == 0 for c in cases),
    max_rel_kappa_identity_vs_eig={f'{k}_{C}': max(abs(c[C][k]['kappa'] - c[C][k]['kappa_eig']) / c[C][k]['kappa']
                                                   for c in cases) for k in ('std', 'JR', 'JH') for C in (C8, C1)},
    max_rel_mu_reversed_vs_direct={f'{k}_{C}': max(abs(c[C][k]['one_minus_gamma2'] - c[C][k]['one_minus_gamma2_direct'])
                                                   / c[C][k]['one_minus_gamma2'] for c in cases)
                                   for k in ('std', 'JR', 'JH') for C in (C8, C1)},
    JH_max_resid=max(c['JH_info']['resid_rel_GwwJf_plus_Gwc'] for c in cases),
    JH_max_diff_vs_full_pinv=max(c['JH_info']['max_abs_diff_vs_full_pinv'] for c in cases),
    JH_total_type0_blocks=sum(c['JH_info']['n_type0_blocks'] for c in cases),
    JR_span_equal_all=all(c['JR_span_check']['rank_JR'] == c['JR_span_check']['rank_JR_and_salvage_cols']
                          == c['counts']['n_coarse_free'] for c in cases),
    JR_vs_salvage_cols_iteration_diffs=[(c['shape'], c['N'], C, c[C]['JR']['iters'], c[C]['JR_salvage_cols']['iters'])
                                        for c in cases for C in (C8, C1)
                                        if c[C]['JR']['iters'] != c[C]['JR_salvage_cols']['iters']],
    JH_gamma2_C1_ge_C1e8_all=all(c[C1]['JH']['gamma2'] >= c[C8]['JH']['gamma2'] for c in cases),
    JR_gamma2_C1_gt_C1e8_cases=[(c['shape'], c['N']) for c in cases if c[C1]['JR']['gamma2'] > c[C8]['JR']['gamma2']],
    seconds_total=ST.get('seconds_total'))

# ---- sensitivity
sens = {(r['shape'], r['N'], r['C'], r['prec']): r for r in SE['rows']}
out['sensitivity'] = dict(
    used_settings=SE['used_settings'],
    failed_settings={k: v['returncode'] for k, v in SE['settings'].items() if not v['ok']},
    max_rel_spread={f'{p}_{C}': max((r['max_all'] - r['min_all']) / r['min_all'] for r in SE['rows']
                                    if r['prec'] == p and r['C'] == C)
                    for p in ('std', 'JR', 'JR_salvage_cols', 'JH', 'schwarz') for C in (C8, C1)},
    nonconstant=[(r['shape'], r['N'], r['C'], r['prec'], r['min_all'], r['max_all']) for r in SE['rows']
                 if r['min_all'] != r['max_all']])

# ---- reproduction
mism = []
for r in RP['thmR']['rows']:
    for k, pk in (('it_std', 'std'), ('it_thmR', 'JR_salvage_cols'), ('it_aug', None)):
        g, e = r['got'][k], r['expected'][k]
        if g != e:
            s = sens.get((r['shape'], r['N'], C8, pk)) if pk else None
            mism.append(dict(script='thmR.py', shape=r['shape'], N=r['N'], quantity=k, rerun=g, salvage_27nov=e,
                             spread_here=[s['min_all'], s['max_all']] if s else None,
                             salvage_within_spread=(s['min_all'] <= e <= s['max_all']) if s else None))
kap = []
for r in RP['thmR']['rows']:
    c = next(c for c in cases if c['shape'] == r['shape'] and c['N'] == r['N'])
    kap.append(dict(shape=r['shape'], N=r['N'], kap_std_salvage_27nov=r['expected']['kap_std'],
                    kap_std_salvage_method_rerun=r['got']['kap_std'], kap_std_accurate=c[C8]['std']['kappa'],
                    gam2_thmR_salvage_from_kappa=r['expected']['gam2_thmR_from_kappa'],
                    gam2_JR_cosine_identity=c[C8]['JR']['gamma2']))
for r in RP['compare_std']['rows']:
    for k, pk, C in (('it_HB', 'std', C8), ('it_Std', 'schwarz', C8), ('it_Std_C1', 'schwarz', C1),
                     ('small_HB', None, None), ('small_Std', None, None), ('d', None, None)):
        g, e = r['got'][k], r['expected'][k]
        if g != e:
            s = sens.get((r['shape'], r['N'], C, pk)) if pk else None
            mism.append(dict(script='compare_std.py', shape=r['shape'], N=r['N'], quantity=k, rerun=g, salvage_27nov=e,
                             spread_here=[s['min_all'], s['max_all']] if s else None,
                             salvage_within_spread=(s['min_all'] <= e <= s['max_all']) if s else None))
n_it = lambda key, rows: sum(1 for r in rows if r['got'][key] == r['expected'][key])
out['reproduction'] = dict(
    copies_sha256=RP['copies_sha256'],
    matches=dict(thmR_it_std=n_it('it_std', RP['thmR']['rows']), thmR_it_thmR=n_it('it_thmR', RP['thmR']['rows']),
                 thmR_it_aug=n_it('it_aug', RP['thmR']['rows']), thmR_d=n_it('d', RP['thmR']['rows']),
                 thmR_kap_thmR_printed=sum(1 for r in RP['thmR']['rows']
                                           if '%.1f' % r['got']['kap_thmR'] == '%.1f' % r['expected']['kap_thmR']),
                 thmR_gam2_printed=sum(1 for r in RP['thmR']['rows'] if '%.3f' % r['got']['gam2_thmR_from_kappa']
                                       == '%.3f' % r['expected']['gam2_thmR_from_kappa']),
                 thmR_kap_std_printed=sum(1 for r in RP['thmR']['rows']
                                          if '%.2e' % r['got']['kap_std'] == '%.2e' % r['expected']['kap_std']),
                 cmp_it_HB=n_it('it_HB', RP['compare_std']['rows']), cmp_it_Std=n_it('it_Std', RP['compare_std']['rows']),
                 cmp_it_Std_C1=n_it('it_Std_C1', RP['compare_std']['rows']),
                 cmp_small_HB=n_it('small_HB', RP['compare_std']['rows']),
                 cmp_small_Std=n_it('small_Std', RP['compare_std']['rows']), cmp_d=n_it('d', RP['compare_std']['rows']),
                 n_cases=len(RP['thmR']['rows'])),
    mismatches=mism, kappa_std_and_gamma2_thmR=kap,
    max_rel_dev_kappa_std_record_vs_accurate=max(abs(k['kap_std_salvage_27nov'] - k['kap_std_accurate']) / k['kap_std_accurate']
                                                 for k in kap),
    max_rel_dev_kappa_std_rerun_vs_accurate=max(abs(k['kap_std_salvage_method_rerun'] - k['kap_std_accurate'])
                                                / k['kap_std_accurate'] for k in kap),
    max_abs_diff_gam2_thmR_salvage_vs_cosine=max(abs(k['gam2_thmR_salvage_from_kappa'] - k['gam2_JR_cosine_identity'])
                                                 for k in kap))

# ---- type-0 test
out['type0_test'] = [dict(shape=c['shape'], counts=c['counts'], type0_block_sizes=c['type0_block_sizes'],
                          max_abs_block_mean=c['max_abs_block_mean_of_JH_minus_P'],
                          diff_vs_full_pinv=c['JH_info']['max_abs_diff_vs_full_pinv'],
                          resid=c['JH_info']['resid_rel_GwwJf_plus_Gwc'], g_equals_p=c['g_JH_equals_p_rel'],
                          n_mu_below_1em3_at_C1e8=c['n_mu_below_1em3_at_C1e8'],
                          gamma2_JH_C1=c['gamma2_JH'][0], gamma2_JH_C1e8=c['gamma2_JH'][-1],
                          gamma2_JH_max_increment=c['gamma2_JH_max_increment'],
                          nonincreasing_tol_1em12=c['gamma2_JH_nonincreasing_tol_1em12']) for c in T0['cases']]
json.dump(out, open(os.path.join(HERE, 'summary.json'), 'w'), indent=1)
print(json.dumps(out['sensitivity'], indent=0))
print(json.dumps(out['type0_test'], indent=0))
print(json.dumps({k: v for k, v in out['solver'].items() if k != 'rows'}, indent=1))
