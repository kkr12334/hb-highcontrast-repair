"""Pilot run (PILOT_FREEZE_JH_C1_2026-11-30.md): 20 development masks x pairs 1-4, estimates only.
Usage: python run_pilot.py OUT.jsonl [NPROC]   (resumes: keys already in OUT are skipped)."""
import json, os, sys, time
import _env  # noqa: F401
import numpy as np

CASES = [('channels', s) for s in range(44000, 44008)] + [('barriers', s) for s in range(44000, 44008)] \
    + [('barriers', s) for s in (40007, 40018, 40037, 40048)]
PAIRS = (1, 2, 3, 4)
CONTRASTS = (1.0, 1e2, 1e4, 1e6, 1e8)


def one(arg):
    fam, s, j = arg
    import gateA_lib as L, gateA_dev as D, jh
    t0 = time.time()
    try:
        L.assert_development_seed(s)
        G = L.view_for(fam, 1e2); mask = L.mask_of(fam, s)
        st = D.structure(G, j); nH, nF = st.nH, st.nF
        Alo, Ag = jh.pair_matrices(G, mask, j)
        bl = jh.detail_blocks(G, mask, j, nH, nF)
        J, info = jh.build_JH(st.P, Ag, nH, bl)
        an = L.analysis(G, mask, j)
        dense = j <= 2
        gJ, gP = [], []
        for C in CONTRASTS:
            A = Alo + C * Ag
            gJ.append(jh.gamma2(A, J, nH, dense)); gP.append(jh.gamma2(A, st.P, nH, dense))
        mono = all(gJ[i + 1] <= gJ[i] + 1e-8 for i in range(len(gJ) - 1))
        return dict(key=f'{fam}|{s}|{j}', fam=fam, seed=s, pair=j, nH=nH, nF=nF, mask_sha256=L.mask_sha(mask),
                    nZ=an['nZ'], n_f=an['n_f'], n_c=an['n_c'], d=an['d'], estimator='dense' if dense else 'lanczos',
                    contrasts=list(CONTRASTS), gamma2_JH=gJ, gamma2_P=gP, monotone_JH=mono, **info,
                    seconds=time.time() - t0)
    except Exception as e:  # recorded, never hidden
        return dict(key=f'{fam}|{s}|{j}', fam=fam, seed=s, pair=j, error=repr(e), seconds=time.time() - t0)


if __name__ == '__main__':
    out = sys.argv[1]; nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)['key'] for l in open(out) if l.strip() and 'error' not in json.loads(l)}
    todo = [(f, s, j) for j in PAIRS for (f, s) in CASES if f'{f}|{s}|{j}' not in done]
    from multiprocessing import Pool
    with Pool(nproc) as pool, open(out, 'a') as fh:
        for row in pool.imap_unordered(one, todo):
            fh.write(json.dumps(row) + '\n'); fh.flush()
            print(row['key'], row.get('error') or f"JH@1={row['gamma2_JH'][0]:.4f} mono={row['monotone_JH']} {row['seconds']:.0f}s",
                  flush=True)
