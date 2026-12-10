"""Pair-4 re-run of the pilot with J_H applied implicitly (explicit J_H exceeded memory: up to 2.3e8 nonzeros).
Same definition, same estimator (Lanczos on the pencil); only the application of J_H changes."""
import json, sys, time
import _env  # noqa: F401
from run_pilot import CASES, CONTRASTS


def one(fam, s, j=4):
    import gateA_lib as L, gateA_dev as D, jh
    t0 = time.time()
    G = L.view_for(fam, 1e2); mask = L.mask_of(fam, s)
    st = D.structure(G, j); nH, nF = st.nH, st.nF
    Alo, Ag = jh.pair_matrices(G, mask, j)
    bl = jh.detail_blocks(G, mask, j, nH, nF)
    JH = jh.ImplicitJH(st.P, Ag, nH, bl)
    an = L.analysis(G, mask, j)
    gJ, gP = [], []
    for C in CONTRASTS:
        A = Alo + C * Ag
        gJ.append(jh.gamma2_implicit(A, JH, nH)); gP.append(jh.gamma2(A, st.P, nH, False))
    mono = all(gJ[i + 1] <= gJ[i] + 1e-8 for i in range(len(gJ) - 1))
    return dict(key=f'{fam}|{s}|{j}', fam=fam, seed=s, pair=j, nH=nH, nF=nF, mask_sha256=L.mask_sha(mask),
                nZ=an['nZ'], n_f=an['n_f'], n_c=an['n_c'], d=an['d'], estimator='lanczos-implicit',
                contrasts=list(CONTRASTS), gamma2_JH=gJ, gamma2_P=gP, monotone_JH=mono,
                n_blocks=len(bl), n_singular=sum(1 for _, sg in bl if sg), max_block=max(len(i) for i, _ in bl),
                seconds=time.time() - t0)


if __name__ == '__main__':
    out = sys.argv[1]
    done = {json.loads(l)['key'] for l in open(out) if l.strip() and 'error' not in json.loads(l)}
    with open(out, 'a') as fh:
        for fam, s in CASES:
            if f'{fam}|{s}|4' in done: continue
            try: row = one(fam, s)
            except Exception as e: row = dict(key=f'{fam}|{s}|4', fam=fam, seed=s, pair=4, error=repr(e))
            fh.write(json.dumps(row) + '\n'); fh.flush(); print(row['key'], row.get('error') or row['gamma2_JH'], flush=True)
