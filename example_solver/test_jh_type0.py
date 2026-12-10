"""Check of the type-0 branch of J_H (blocks of G_ww with no coarse or Dirichlet neighbour), which none of
the four salvage shapes exercises.  Two masks at N = 8, defined by centroid tests registered in the shapes
dict of this process only (hbtools.py unchanged):
  'one middle child'  : the middle red child of the lower coarse triangle of coarse square (3,3)
                        (vertices = three edge midpoints, all detail nodes);
  'two middle children': that child and the middle child of the upper triangle of the same square
                        (they share the midpoint of the diagonal).
Checks: type-0 block found; bordered solve equals numpy pinv of the whole G_ww; G_ww J_f + G_wc = 0;
(J_H - P) has zero mean over the block (pinv = minimum-norm solution); g(J_H v) = p(v);
#{mu_k < 1e-3} at C = 1e8 equals d; gamma~^2_C(J_H) nonincreasing on C = 10^(k/4), k = 0..32.
Writes test_jh_type0.json.  Illustrative.
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hbtools  # noqa: E402
from hbtools import Problem, mus, shapes  # noqa: E402

N = 8; M = 2 * N; i = j = 3
c1 = np.array([(6 * i + 4) / 3, (6 * j + 2) / 3]) / M      # centroid, middle child of lower triangle
c2 = np.array([(6 * i + 2) / 3, (6 * j + 4) / 3]) / M      # centroid, middle child of upper triangle
near = lambda x, y, c: abs(x - c[0]) < 1e-9 and abs(y - c[1]) < 1e-9
shapes['one middle child'] = lambda x, y: near(x, y, c1)
shapes['two middle children'] = lambda x, y: near(x, y, c1) or near(x, y, c2)
CS = 10.0 ** (np.arange(33) / 4.0)

out = dict(description=__doc__, cases=[])
for name in ('one middle child', 'two middle children'):
    pr = Problem(N, name)
    blocks = pr.detail_blocks()
    t0 = [idx for idx, ty in blocks if ty]
    Dlt = pr.JH - pr.P
    means = [float(np.abs(Dlt[pr.di[idx]].mean(axis=0)).max()) for idx in t0]
    G = pr.G; c, dd = pr.ci, pr.di
    pmat = G[np.ix_(c, c)] - G[np.ix_(c, dd)] @ np.linalg.pinv(G[np.ix_(dd, dd)], rcond=1e-10, hermitian=True) @ G[np.ix_(dd, c)]
    gp = float(np.abs(pr.JH.T @ G @ pr.JH - pmat).max() / np.abs(G).max())
    g2 = []
    for C in CS:
        A = pr.A(C); S = pr.schur(A)
        g2.append(float(1 - mus(S, A, pr.JH)[0][0]))
        if C == CS[-1]:
            mu = mus(S, A, pr.P)[0]
    dg = np.diff(g2)
    case = dict(shape=name, counts=pr.counts(), n_high=len(pr.hi), JH_info=pr.JH_info,
                type0_block_sizes=[len(x) for x in t0], max_abs_block_mean_of_JH_minus_P=max(means, default=None),
                g_JH_equals_p_rel=gp, n_mu_below_1em3_at_C1e8=int(np.sum(mu < 1e-3)), mu_first=mu[:5].tolist(),
                gamma2_JH=g2, gamma2_JH_max_increment=float(dg.max()),
                gamma2_JH_nonincreasing_tol_1em12=bool(np.all(dg <= 1e-12)))
    out['cases'].append(case)
    print(name, case['counts'], 'type0 sizes', case['type0_block_sizes'], 'mean', case['max_abs_block_mean_of_JH_minus_P'],
          'pinvdiff', pr.JH_info['max_abs_diff_vs_full_pinv'], 'resid', pr.JH_info['resid_rel_GwwJf_plus_Gwc'],
          'g=p', gp, '#mu<1e-3', case['n_mu_below_1em3_at_C1e8'], 'g2 C=1 %.4f C=1e8 %.4f maxinc %.2e' % (g2[0], g2[-1], dg.max()))
json.dump(out, open(os.path.join(HERE, 'test_jh_type0.json'), 'w'), indent=1)
