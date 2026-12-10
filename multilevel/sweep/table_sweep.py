"""Contrast-sweep table from the stored sweep record (no recomputation).

For each geometry and method: the largest iteration count over the ten contrasts, and the total setup-plus-solve time
over the sweep in seconds (for the J_H K-cycle including the one-off hierarchy), as in Table "Contrast sweep at N = 64"
of the paper. Also reports the J_H hierarchy build times and the largest fill ratio.
Usage: python table_sweep.py [SWEEP_N64.json] [output json]   (run from this folder)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAMS = [('F1', 'separated'), ('F3q08', 'random (q = 0.08)'), ('F4k8', 'corridor (R = 9)'), ('F2channel', 'anchored band')]
METHODS = [('JH-K-exact', 'J_H K-cycle, built once'), ('amg_rs', 'classical AMG (RS)'),
           ('amg_sa', 'smoothed-aggregation AMG'), ('geneo_tau0.3', 'GenEO-type Schwarz'),
           ('as2_p1', 'Schwarz, P1 coarse space')]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'SWEEP_N64.json')
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, 'SWEEP_TABLE.json')
    d = json.load(open(src, encoding='utf-8'))
    table = {}
    for mk, mname in METHODS:
        table[mname] = {}
        for fk, fname in FAMS:
            c = d['cases'][fk]
            table[mname][fname] = dict(max_iterations=max(r['it'] for r in c['runs'][mk]),
                                       total_seconds=round(c['total_s_over_sweep'][mk], 1))
    out = dict(N=d['N'], contrasts=d['contrasts'], table=table,
               JH_hierarchy_seconds={fk: d['cases'][fk]['JH_hierarchy_s'] for fk, _ in FAMS},
               JH_fill_max={fk: d['cases'][fk]['JH_fill_max'] for fk, _ in FAMS})
    with open(dst, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, indent=1)
        f.write('\n')
    w = 28
    print(' ' * w + ''.join(f'{n:>22}' for _, n in FAMS))
    for mname, row in table.items():
        print(f'{mname:<{w}}' + ''.join(f"{'%d / %.1f' % (v['max_iterations'], v['total_seconds']):>22}"
                                         for v in row.values()))


if __name__ == '__main__':
    main()
