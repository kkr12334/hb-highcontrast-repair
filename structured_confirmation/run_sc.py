"""Runner for the structured-mesh confirmation (protocol PROTOCOL_STRUCTURED_CONFIRMATION_2026-12-02.md).

Usage: python run_sc.py MODE OUT.jsonl [--N 8,16,32,64] [--shard i/n]
  MODE 'registered' uses the registered seed bases; 'development' uses DEV_OFFSET added to every seed
  (for testing only; development rows are never mixed into the registered output).
One JSONL row per mask; resumable (keys already in OUT are skipped)."""
import argparse, json, os, sys, time, platform
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sc_lib as L

DEV_OFFSET = 80000                    # development seeds = registered seed + 80000 (590000+ ranges)
CS = [1.0, 1e2, 1e4, 1e8]


def masks_for(N, mode):
    off = DEV_OFFSET if mode == 'development' else 0
    out = []
    for s in range(10):
        out.append(('F1', s, 510000 + 1000 * N + s + off, dict()))
    for s in range(5):
        out.append(('F2island', s, 520000 + 1000 * N + s + off, dict(kind='island')))
        out.append(('F2channel', s, 520500 + 1000 * N + s + off, dict(kind='channel')))
    for s in range(5):
        out.append(('F3q08', s, 530000 + 1000 * N + s + off, dict(q=0.08)))
        out.append(('F3q12', s, 540000 + 1000 * N + s + off, dict(q=0.12)))
    for k in (2, 4, 8, 12, 16):
        for s in range(2):
            out.append((f'F4k{k}', s, 550000 + 1000 * N + 10 * k + s + off, dict(k=k)))
    return out


def make_mask(m, fam, seed, kw):
    rng = np.random.default_rng(seed)
    if fam == 'F1': return L.f1_mask(m, rng), {}
    if fam.startswith('F2'): return L.f2_mask(m, rng, kw['kind']), {}
    if fam.startswith('F3'): return L.f3_mask(m, rng, kw['q']), {}
    if fam.startswith('F4'):
        h, cnt = L.f4_mask(m, rng, kw['k']); return h, dict(corridor_children=cnt)
    raise ValueError(fam)


def one(m, N, fam, s, seed, kw, mode):
    t0 = time.time()
    high, extra = make_mask(m, fam, seed, kw)
    st = L.structure(m, high)
    row = dict(key=f'{fam}|N{N}|{s}', family=fam, N=N, index=s, seed=seed, mode=mode, **st, **extra,
               r_class=L.r_class(st['R']))
    if not high.any():
        row.update(status='empty mask'); return row
    pr = L.Pair(m, high)
    assert abs(pr.P[:pr.nH] - np.eye(pr.nH)).max() == 0, 'coarse rows of P must be I'
    JH = pr.JH(); row['resid_JH'] = pr.resid; row['n_type0_blocks'] = len(pr.sing)
    P, JR, info = L.repairs(m, high)                      # Theorem R control (dense, free-node order)
    JR = JR[pr.order]; row['d'] = info['d']; row['nZ'] = info['Z']
    Js = pr.Jstar(JH)
    g = {'JH': {}, 'P': {}, 'JR': {}, 'Jstar': {}}
    for C in CS:
        A = pr.A(C); S = pr.schur(A)
        g['JH'][f'{C:g}'] = L.gamma2(A, JH, S)
        if C in (1.0, 1e8):
            g['P'][f'{C:g}'] = L.gamma2(A, pr.P, S)
            g['JR'][f'{C:g}'] = L.gamma2(A, JR, S)
            g['Jstar'][f'{C:g}'] = L.gamma2(A, Js, S)
    row['gamma2'] = g
    gj = [g['JH'][f'{C:g}'] for C in CS]
    row['JH_monotone'] = bool(all(gj[i + 1] <= gj[i] + 1e-10 for i in range(len(gj) - 1)))
    row['primary_gamma2_1_JH'] = gj[0]
    row['status'] = 'ok'; row['seconds'] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('registered', 'development')); ap.add_argument('out')
    ap.add_argument('--N', default='8,16,32,64'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--only', default='')
    a = ap.parse_args()
    si, sn = map(int, a.shard.split('/'))
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['key'] for l in open(a.out) if l.strip()}
    for N in [int(x) for x in a.N.split(',')]:
        m = L.Mesh(N)
        jobs = masks_for(N, a.mode)
        for i, (fam, s, seed, kw) in enumerate(jobs):
            if i % sn != si: continue
            key = f'{fam}|N{N}|{s}'
            if key in done or (a.only and not fam.startswith(a.only)): continue
            try:
                row = one(m, N, fam, s, seed, kw, a.mode)
            except Exception as e:
                row = dict(key=key, family=fam, N=N, index=s, seed=seed, mode=a.mode, status='error', reason=repr(e))
            row['env'] = dict(numpy=np.__version__, python=sys.version.split()[0], platform=platform.platform())
            with open(a.out, 'a') as fh: fh.write(json.dumps(row) + '\n')
            print(key, row.get('status'), row.get('R'), row.get('primary_gamma2_1_JH'), row.get('JH_monotone'),
                  round(row.get('seconds', 0), 1), flush=True)


if __name__ == '__main__':
    main()
