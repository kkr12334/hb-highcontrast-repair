"""Route A gate run: families F1 (small separated inclusions), F2 (fixed-geometry island and
channel), F3 (dense random fine-scale inclusions). Writes results.json."""
import json, time, sys
import numpy as np
from hbcbs import Mesh, repairs, schur, one_minus_gamma2

CS = [1.0, 1e2, 1e4, 1e6, 1e8]
NS = [4, 8, 16, 32]


def f1_mask(m, rng, p=0.7):
    N = m.N
    high = np.zeros(len(m.tris), bool)
    for I in range(1, N - 1):
        for J in range(1, N - 1):
            if I % 3 != 1 or J % 3 != 1 or rng.random() > p:
                continue
            ct = 2 * (I * N + J) + int(rng.integers(2))
            ts = np.where(m.ctri == ct)[0]
            while True:
                pick = rng.random(4) < 0.5
                if pick.any():
                    break
            high[ts[pick]] = True
    return high


def band(m, a, b, r):
    a, b = np.array(a), np.array(b)
    c = m.cent
    t = np.clip(((c - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    d = np.linalg.norm(c - (a + t[:, None] * (b - a)), axis=1)
    return d < r


def f3_mask(m, rng, q=0.12):
    return rng.random(len(m.tris)) < q


def run_case(m, high):
    P, JR, info = repairs(m, high)
    out = dict(info=info, std=[], R=[])
    for C in CS:
        A = m.stiffness(np.where(high, C, 1.0))
        S = schur(m, A)
        out['std'].append(1 - one_minus_gamma2(S, A, P))
        out['R'].append(1 - one_minus_gamma2(S, A, JR))
    return out


def main():
    res = {}
    t0 = time.time()
    for N in NS:
        m = Mesh(N)
        res[N] = {}
        if N >= 8:
            res[N]['F1'] = [run_case(m, f1_mask(m, np.random.default_rng(1000 * N + s))) for s in range(10)]
        res[N]['F2_island'] = run_case(m, band(m, (0.2, 0.3), (0.8, 0.65), 0.07))
        res[N]['F2_channel'] = run_case(m, band(m, (0.0, 0.3), (1.0, 0.62), 0.07))
        res[N]['F3'] = [run_case(m, f3_mask(m, np.random.default_rng(7000 * N + s))) for s in range(5)]
        print(f'N={N} done, {time.time()-t0:.1f}s', flush=True)
    json.dump(res, open('results.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
