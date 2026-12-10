"""Post-hoc (3 Dec 2026, exploratory): lambda_check.py redone with the patch definition of the
revised Theorem 6.8. Geometry only; reads the registered rows, runs no case.

Revised definition: B_kappa is a union of coarse elements inside the closed domain that contains every
coarse element containing a fine element of kappa, and d_kappa is its diameter. Here B_kappa is the
smallest square of coarse cells inside the unit square that contains the bounding box of kappa enlarged
by one coarse cell (the box of lambda_check.py, clipped to the square); d_kappa = sqrt(2) * side.
The old check used the unclipped square (which could leave the domain) and d_kappa = side.

Lambda = max over high components kappa with free detail vertices of n_kappa * (1 + log(d_kappa / H));
m = largest number of these squares covering a coarse cell. Writes LAMBDA_CHECK_V2.json."""
import json, math, collections
import numpy as np
import sc_lib as L, run_sc as R

rows = {}
for i in range(3):
    for l in open(f'REG_SC_{i}.jsonl'):
        r = json.loads(l); rows[r['key']] = r
out = []
for N in (8, 16, 32, 64):
    m = L.Mesh(N)
    for fam, s, seed, kw in R.masks_for(N, 'registered'):
        key = f'{fam}|N{N}|{s}'; r = rows[key]
        high, _ = R.make_mask(m, fam, seed, kw)
        Lam = 0.0; cover = np.zeros((N, N), int); nmax = 0; dmax = 0.0
        for ts, vs in L.components(m, high):
            det = [v for v in vs if m.free[v] and not m.coarse[v]]
            if not det:
                continue
            xy = m.xy[list(vs)]
            lo = np.floor(xy.min(0) * N + 1e-12).astype(int) - 1     # same box as lambda_check.py
            hi = np.ceil(xy.max(0) * N - 1e-12).astype(int) + 1
            lo, hi = np.clip(lo, 0, N), np.clip(hi, 0, N)             # clipped to the unit square
            side = int(max(1, (hi - lo).max()))
            x0 = np.maximum(0, np.minimum(lo, N - side))             # square of that side inside the square
            assert np.all(x0 <= lo) and np.all(x0 + side >= hi) and np.all(x0 >= 0) and np.all(x0 + side <= N)
            d = math.sqrt(2.0) * side                                 # diameter, in units of H
            Lam = max(Lam, len(det) * (1.0 + math.log(d))); nmax = max(nmax, len(det)); dmax = max(dmax, d)
            cover[x0[0]:x0[0] + side, x0[1]:x0[1] + side] += 1
        gap = 1.0 - r['primary_gamma2_1_JH']
        mm = int(cover.max())
        out.append(dict(key=key, family=fam, N=N, R=r['R'], Lambda=Lam, n_max=nmax, d_max=dmax, overlap=mm,
                        gap=gap, gap_times_1pLm=gap * (1 + mm * Lam), gap_times_1pL=gap * (1 + Lam)))
json.dump(out, open('LAMBDA_CHECK_V2.json', 'w'), indent=1)
by = collections.defaultdict(list)
for o in out:
    by[(o['family'], o['N'])].append(o)
for (f, N), v in sorted(by.items()):
    print(f'{f:10s} N={N:2d} Lambda max {max(o["Lambda"] for o in v):7.1f}  n_max {max(o["n_max"] for o in v):4d}  '
          f'overlap {max(o["overlap"] for o in v):2d}  min gap {min(o["gap"] for o in v):.3f}  '
          f'min gap*(1+m*Lambda) {min(o["gap_times_1pLm"] for o in v):.3f}  '
          f'max gap*(1+Lambda) {max(o["gap_times_1pL"] for o in v):.3f}')
print('overall min gap*(1+m*Lambda):', round(min(o['gap_times_1pLm'] for o in out), 3))
