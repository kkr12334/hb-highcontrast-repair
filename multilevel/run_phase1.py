"""Phase 1 driver (exploratory). Usage: python run_phase1.py OUT.jsonl --N 32,64 [--nlev 4]
Same development masks and right-hand sides as the baselines (seeds 700000+...)."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ml_jh as M
import sc_lib as L

CS = [1.0, 1e2, 1e4, 1e6, 1e8]


def masks(m, N):
    out = []
    for s in range(2):
        out.append(('F1', s, L.f1_mask(m, np.random.default_rng(700000 + 1000 * N + s))))
        out.append(('F2channel', s, L.f2_mask(m, np.random.default_rng(710000 + 1000 * N + s), 'channel')))
        out.append(('F2island', s, L.f2_mask(m, np.random.default_rng(720000 + 1000 * N + s), 'island')))
        out.append(('F3q08', s, L.f3_mask(m, np.random.default_rng(730000 + 1000 * N + s), 0.08)))
        out.append(('F4k8', s, L.f4_mask(m, np.random.default_rng(740000 + 1000 * N + 10 * 8 + s), 8)[0]))
        out.append(('barrier-like', s, ~L.f2_mask(m, np.random.default_rng(750000 + 1000 * N + s), 'channel')))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--N', default='32,64')
    ap.add_argument('--nlev', type=int, default=4); ap.add_argument('--families', default='')
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out): done = {json.loads(l)['key'] for l in open(a.out) if l.strip()}
    for N in [int(x) for x in a.N.split(',')]:
        m = L.Mesh(N)
        fr = np.where(m.free)[0]
        b_nat = np.random.default_rng(12345 + N).standard_normal(len(fr)); b_nat /= np.linalg.norm(b_nat)
        for fam, s, high in masks(m, N):
            key = f'{fam}|N{N}|{s}'
            if key in done or (a.families and fam not in a.families.split(',')): continue
            row = dict(key=key, family=fam, N=N, seed_index=s, nlev=a.nlev, n_high=int(high.sum()))
            try:
                HJ = M.Hierarchy(N, high, a.nlev, 'JH'); HP = M.Hierarchy(N, high, a.nlev, 'P')
                row['fill_JH'] = HJ.fill(); row['fill_P'] = HP.fill(); row['build_s'] = dict(JH=HJ.build_s, P=HP.build_s)
                order = HJ.levels[0]['nF'] and M.level_frame(N)['order']
                b = b_nat[order]
                res = {}
                for C in CS:
                    for name, H, cyc, det in (('JH-K-exact', HJ, 'K', 'exact'), ('JH-K-sgs', HJ, 'K', 'sgs'),
                                              ('JH-V-exact', HJ, 'V', 'exact'), ('P-K-exact', HP, 'K', 'exact'),
                                              ('P-K-sgs', HP, 'K', 'sgs')):
                        t0 = time.perf_counter(); pc = M.AMLI(H, C, cycle=cyc, nu=3, detail=det); t1 = time.perf_counter()
                        A0 = pc.ops[0]['A']
                        x, it, rel = M.fcg(A0, b, lambda r: pc.apply(0, r), maxit=500, rtol=1e-8)
                        t2 = time.perf_counter()
                        res.setdefault(name, {})[f'{C:g}'] = dict(it=it, relres=rel, setup_s=t1 - t0, solve_s=t2 - t1)
                row['solve'] = res; row['status'] = 'ok'
            except Exception as e:
                row['status'] = 'error'; row['reason'] = repr(e)
            with open(a.out, 'a') as fh: fh.write(json.dumps(row) + '\n')
            msg = row.get('reason', '')
            if row['status'] == 'ok':
                fj = max(f['ratio'] for f in row['fill_JH'])
                its = {k: [row['solve'][k][f'{C:g}']['it'] for C in CS] for k in row['solve']}
                msg = f"fill_max={fj:.2f} " + ' '.join(f"{k}:{v}" for k, v in its.items())
            print(key, row['status'], msg, flush=True)


if __name__ == '__main__':
    main()
