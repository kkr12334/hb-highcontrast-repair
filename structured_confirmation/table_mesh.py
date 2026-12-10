"""Table "Registered structured study" of the paper from RESULT_SC.json (written by analyse_sc.py); no recomputation.
Worst gamma~^2_1(J_H) over the masks of each family, per N, three decimals. Usage: python table_mesh.py [RESULT_SC.json]"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [('F1', 'separated inclusions'), ('F2channel', 'anchored bands'), ('F2island', 'floating bands'),
        ('F3q08', 'random, q = 0.08'), ('F3q12', 'random, q = 0.12'), ('F4k2', 'corridor'), ('F4k4', 'corridor'),
        ('F4k8', 'corridor'), ('F4k12', 'corridor'), ('F4k16', 'corridor')]


def main():
    d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'RESULT_SC.json'), encoding='utf-8'))
    w, R = d['worst_by_family_N'], d['R_by_family_N']
    print(f"{'family':<22}{'R':>7}" + ''.join(f'{"N = " + n:>10}' for n in ('8', '16', '32', '64')))
    for key, name in ROWS:
        ns = ('64',) if key.startswith('F4') else ('8', '16', '32', '64')   # corridors: R at N = 64 (truncated at N = 8)
        rs = sorted({r for n in ns for r in R[key][n]})
        rtxt = str(rs[0]) if len(rs) == 1 else f'{rs[0]}-{rs[-1]}'
        print(f'{name:<22}{rtxt:>7}' + ''.join(f'{w[key][n]:10.3f}' for n in ('8', '16', '32', '64')))
    print('E1 (rise from N = 32 to 64 below 0.01, per R class):',
          {c: f"{v['delta']:.4f} {'pass' if v['pass_'] else 'FAIL'}" for c, v in d['E1'].items()})
    print('E2 (worst value at most 0.90 for R <= 4): worst %.5f (%s), %s' %
          (d['E2']['worst'], d['E2']['key'], 'pass' if d['E2']['pass_'] else 'FAIL'))


if __name__ == '__main__':
    main()
