"""Post-hoc (2 Dec 2026, exploratory): the geometric quantity of the component-size bound,
Lambda = max over high components kappa with detail vertices of n_kappa * (1 + log(d_kappa / H)),
n_kappa = number of free detail vertices of kappa, d_kappa = side (in units of H, at least 1) of the smallest square of
coarse cells containing kappa, enlarged by one coarse cell; m = largest number of these squares covering a coarse cell.
Compared with 1 - gamma~^2_1(J_H) from the registered rows (REG_SC_*.jsonl). Writes LAMBDA_CHECK.json."""
import json, math, numpy as np
import sc_lib as L, run_sc as R

rows = {}
for i in range(3):
    for l in open(f'REG_SC_{i}.jsonl'):
        r = json.loads(l); rows[r['key']] = r
out = []
for N in (8, 16, 32, 64):
    m = L.Mesh(N); H = 1.0 / N
    for fam, s, seed, kw in R.masks_for(N, 'registered'):
        key = f'{fam}|N{N}|{s}'; r = rows[key]
        high, _ = R.make_mask(m, fam, seed, kw)
        Lam = 0.0; cover = np.zeros((N + 2, N + 2), int); nmax = 0
        for ts, vs in L.components(m, high):
            det = [v for v in vs if m.free[v] and not m.coarse[v]]
            if not det: continue
            xy = m.xy[list(vs)]
            i0, j0 = np.floor(xy.min(0) * N - 1e-12).astype(int) - 1, np.floor(xy.min(0) * N - 1e-12).astype(int) - 1
            lo = np.floor(xy.min(0) * N + 1e-12).astype(int) - 1; hi = np.ceil(xy.max(0) * N - 1e-12).astype(int) + 1
            side = max(1, int(max(hi - lo)))
            Lam = max(Lam, len(det) * (1.0 + math.log(side))); nmax = max(nmax, len(det))
            a, b = np.clip(lo, 0, N + 1), np.clip(lo + side, 0, N + 1)
            cover[a[0]:b[0], a[1]:b[1]] += 1
        gap = 1.0 - r['primary_gamma2_1_JH']
        out.append(dict(key=key, family=fam, N=N, R=r['R'], Lambda=Lam, n_max=nmax, overlap=int(cover.max()),
                        gap=gap, gap_times_1pLm=gap * (1 + cover.max() * Lam)))
json.dump(out, open('LAMBDA_CHECK.json', 'w'), indent=1)
import collections
by = collections.defaultdict(list)
for o in out: by[(o['family'], o['N'])].append(o)
for (f, N), v in sorted(by.items()):
    print(f'{f:10s} N={N:2d} Lambda max {max(o["Lambda"] for o in v):7.1f}  n_max {max(o["n_max"] for o in v):4d}  '
          f'overlap {max(o["overlap"] for o in v):2d}  min gap {min(o["gap"] for o in v):.3f}  '
          f'min gap*(1+m*Lambda) {min(o["gap_times_1pLm"] for o in v):.3f}')
