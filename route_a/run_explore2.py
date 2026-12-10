import json, numpy as np
from hbcbs import Mesh, repair_harmonic, repair_nearest, schur, one_minus_gamma2
from run_families import f1_mask, band, f3_mask
CS = [1, 1.5, 2, 3, 5, 10, 30, 100, 1e4, 1e8]
res = {}
for N in [8, 16, 32]:
    m = Mesh(N); res[N] = {}
    cases = {'F1': [f1_mask(m, np.random.default_rng(1000*N+s)) for s in range(10)],
             'F2_island': [band(m, (0.2, 0.3), (0.8, 0.65), 0.07)],
             'F2_channel': [band(m, (0.0, 0.3), (1.0, 0.62), 0.07)],
             'F3': [f3_mask(m, np.random.default_rng(7000*N+s)) for s in range(5)]}
    for fam, masks in cases.items():
        H, Nn, R = [], [], 0
        for high in masks:
            JH = repair_harmonic(m, high); JN, Rm = repair_nearest(m, high); R = max(R, Rm)
            h, n = [], []
            for C in CS:
                A = m.stiffness(np.where(high, C, 1.0)); S = schur(m, A)
                h.append(1 - one_minus_gamma2(S, A, JH)); n.append(1 - one_minus_gamma2(S, A, JN))
            H.append(h); Nn.append(n)
        res[N][fam] = dict(JH=np.max(H, 0).tolist(), JN=np.max(Nn, 0).tolist(), Rmax=R)
        print(N, fam, 'R=', R, '\n  JH', ' '.join(f'{x:.3f}' for x in res[N][fam]['JH']),
              '\n  JN', ' '.join(f'{x:.3f}' for x in res[N][fam]['JN']), flush=True)
json.dump(res, open('results_explore2.json', 'w'), indent=1)
