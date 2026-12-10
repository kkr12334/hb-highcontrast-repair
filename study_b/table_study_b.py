"""Study B table and summary numbers from the stored records (no recomputation).

Reads the 270 registered rows (REG_JH_C1_A.jsonl, REG_JH_C1_B.jsonl), the 1 Dec enclosure re-check
(RECHECK_ENCLOSURE_REV1_A.jsonl, RECHECK_ENCLOSURE_REV1_B.jsonl) and the regenerated study of 9 Dec
(regenerate_2026-12-09/REGEN_1.jsonl ... REGEN_5.jsonl: certificate and corrected transfer on the same matrix,
PROTOCOL_REGENERATE_STUDY_B_2026-12-09.md), and writes STUDY_B_TABLE.json:
  - the largest certified bound theta_exact of the regenerated study per stratum and pair, rounded up to four decimals
    (Table "Study B" of the paper);
  - the counts and extremes quoted in the text, from the regenerated rows;
  - the comparison with the 1 Dec re-check and the defective mean term it replaced.
Usage: python table_study_b.py [output json]   (run from this folder)
"""
import glob, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def rows(*names):
    out = []
    for n in names:
        with open(os.path.join(HERE, n), encoding='utf-8') as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def up4(x):
    return math.ceil(x * 1e4) / 1e4


def main():
    reg = {r['key']: r for r in rows('REG_JH_C1_A.jsonl', 'REG_JH_C1_B.jsonl')}
    rec = {r['key']: r for r in rows('RECHECK_ENCLOSURE_REV1_A.jsonl', 'RECHECK_ENCLOSURE_REV1_B.jsonl')}
    gen_files = sorted(os.path.relpath(p, HERE) for p in glob.glob(os.path.join(HERE, 'regenerate_2026-12-09',
                                                                                  'REGEN_*.jsonl')))
    gen_rows = rows(*gen_files)
    gen = {r['key']: r for r in gen_rows}
    assert len(reg) == 270 and set(reg) == set(rec) == set(gen) and len(gen_rows) == 270, (len(reg), len(rec), len(gen))
    strata, pairs = ['I0', 'I+', 'A'], [1, 2, 3]
    th = {k: gen[k]['theta_exact'] for k in gen}
    worst = {s: {p: max(th[k] for k, r in reg.items() if r['stratum'] == s and r['pair'] == p) for p in pairs}
             for s in strata}
    worst_rev1 = {s: {p: max(rec[k]['theta_exact_rev1'] for k, r in reg.items() if r['stratum'] == s and r['pair'] == p)
                      for p in pairs} for s in strata}
    per_cell = {s: {p: sum(1 for r in reg.values() if r['stratum'] == s and r['pair'] == p) for p in pairs}
                for s in strata}
    wk = max(th, key=th.get)
    t0 = [k for k, r in gen.items() if r['n_singular']]
    short = {k: gen[k]['delta_mean_F2'] - gen[k]['delta_mean_F2_rev1_routine'] for k in t0}
    out = dict(
        source='regenerated study (regenerate_2026-12-09): certificate and corrected transfer on the same matrix',
        table_theta_exact_rounded_up={s: {f'pair {p}': up4(worst[s][p]) for p in pairs} for s in strata},
        table_theta_exact_raw={s: {f'pair {p}': worst[s][p] for p in pairs} for s in strata},
        table_same_as_recheck_rev1=all(up4(worst[s][p]) == up4(worst_rev1[s][p]) for s in strata for p in pairs),
        cases_per_cell=per_cell,
        n_cases=len(reg),
        n_pass_registered=sum(r['status'] == 'PASS' for r in reg.values()),
        n_pass_recheck=sum(r['status_rev1'] == 'PASS' for r in rec.values()),
        n_pass_regenerated=sum(r['status'] == 'PASS' for r in gen.values()),
        masks_with_any_non_pass=len({(r['family'], r['seed']) for r in gen.values() if r['status'] != 'PASS'}),
        all_certified_at_first_rung=all(r['attempts'][0]['certified'] for r in gen.values()),
        backends=sorted({r['backend'] for r in gen.values()}),
        worst_case=dict(key=wk, theta_exact=th[wk], d=reg[wk]['d'], n_f=reg[wk]['n_f'], n_c=reg[wk]['n_c']),
        smallest_theta_exact=min(th.values()),
        max_transfer_cost=max(th[k] - gen[k]['certified_stored'] for k in gen),
        max_theta_minus_estimate=max(th[k] - gen[k]['estimate'] for k in gen),
        max_eta=max(r['eta'] for r in gen.values()),
        max_rho=max(r['rho'] for r in gen.values()),
        type0_cases=len(t0),
        type0_blocks=sum(gen[k]['n_singular'] for k in t0),
        max_J_nnz=max(r['J_nnz'] for r in gen.values()),
        digest_unchanged_through_transfer=all(r['J_sha256'] == r['J_sha256_after'] for r in gen.values()),
        rebuilt_J_matches_registered=all(r['same_J_nnz_as_registered'] and r['same_resid_as_registered']
                                         for r in gen.values()),
        mean_term_understated_by_old_routine=sum(v > 0 for v in short.values()),
        mean_term_largest_shortfall=max(short.values()),
        max_change_vs_recheck_rev1=max(abs(th[k] - rec[k]['theta_exact_rev1']) for k in gen),
        max_recheck_change=max(abs(r['theta_exact_rev1'] - r['theta_exact_frozen']) for r in rec.values()),
        recheck_never_downward=all(r['theta_exact_rev1'] >= r['theta_exact_frozen'] for r in rec.values()),
        recheck_same_J=all(r['same_J_nnz'] and r['same_resid'] for r in rec.values()),
        clopper_pearson_95_upper_per_stratum=1 - 0.05 ** (1 / 30),
    )
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'STUDY_B_TABLE.json')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, indent=1)
        f.write('\n')
    print('Stratum   pair 1   pair 2   pair 3')
    for s in strata:
        print(f'{s:<8}' + ''.join(f'{up4(worst[s][p]):9.4f}' for p in pairs))
    print('worst case', out['worst_case'])
    print('passes', out['n_pass_regenerated'], '/', out['n_cases'], '; same table as the 1 Dec re-check:',
          out['table_same_as_recheck_rev1'])


if __name__ == '__main__':
    main()
