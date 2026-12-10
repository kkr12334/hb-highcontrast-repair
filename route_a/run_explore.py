import json, numpy as np
from hbcbs import Mesh, repairs, repair_harmonic, schur, one_minus_gamma2
from run_families import f1_mask, band, f3_mask, CS
res = {}
for N in [8, 16, 32]:
    m = Mesh(N); res[N] = {}
    cases = {'F1': [f1_mask(m, np.random.default_rng(1000*N+s)) for s in range(10)],
             'F2_island': [band(m, (0.2, 0.3), (0.8, 0.65), 0.07)],
             'F2_channel': [band(m, (0.0, 0.3), (1.0, 0.62), 0.07)],
             'F3': [f3_mask(m, np.random.default_rng(7000*N+s)) for s in range(5)]}
    for fam, masks in cases.items():
        vals = []
        for high in masks:
            JH = repair_harmonic(m, high)
            # check Pi J = I on coarse rows
            fr = np.where(m.free)[0]; frow = {g: k for k, g in enumerate(fr)}
            rows = [frow[c] for c in m.cidx]
            assert np.allclose(JH[rows], np.eye(len(m.cidx)))
            v = []
            for C in CS:
                A = m.stiffness(np.where(high, C, 1.0)); S = schur(m, A)
                v.append(1 - one_minus_gamma2(S, A, JH))
            vals.append(v)
        res[N][fam] = np.max(np.array(vals), 0).tolist()
        print(N, fam, ' '.join(f'{x:.4f}' for x in res[N][fam]), flush=True)
json.dump(res, open('results_explore_JH.json', 'w'), indent=1)
