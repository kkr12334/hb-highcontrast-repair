"""Step 7 (geometry only): counts of Lemma 4.3 on the refined meshes (PROTOCOL_SPE10_LARGE.md, section 2).

Checks that spe10big.Mesh(1) reproduces spe10lib.Mesh and the stored prediction, then computes the counts and the
G_ww block sizes for r = 3 and r = 9, Placements A and B, with the frozen spe10lib.counts and spe10lib.detail_blocks.
Writes PREDICTION_LARGE.json and SHA256SUMS_PREDICTION_LARGE.txt. Usage: python 07_large_counts.py
"""
import json, os, time
import numpy as np
import spe10_setup as U
import spe10lib as S
import spe10big as BG

RS = (3, 9)
KEYS = ('nZ', 'n_f', 'n_c', 'd', 'n_type0', 'dimX', 'dimY')


def check_r1(Kx, pred):
    m0, m1 = S.Mesh(), BG.Mesh(1)
    for k in ('tris', 'tcell', 'dir', 'coarse', 'order', 'pos', 'ctri', 'IJ', 'xy'):
        assert np.array_equal(getattr(m0, k), getattr(m1, k)), k
    assert abs(m0.P - m1.P).nnz == 0 and np.array_equal(m0.coarse_tris(), m1.coarse_tris())
    for p in 'AB':
        K = S.window(Kx, pred['layer'], p)
        h0 = S.high_triangles(m0, K, pred['threshold_mD']); h1 = BG.high_triangles(m1, K, pred['threshold_mD'])
        assert np.array_equal(h0, h1)
        for w in (h1.astype(float), (~h1).astype(float)):
            assert abs(m0.stiffness(w) - m1.stiffness(w)).max() == 0
        c = S.counts(m1, h1)
        assert all(c[k] == pred[p][k] for k in KEYS), p
        b0, b1 = S.detail_blocks(m0, h0), S.detail_blocks(m1, h1)
        assert len(b0) == len(b1) and all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(b0, b1))
    return True


def main():
    pred = U.prediction()
    Kx, _ = S.load_perm(U.DATA)
    out = dict(protocol='PROTOCOL_SPE10_LARGE.md', layer=pred['layer'], threshold_mD=pred['threshold_mD'],
               r1_reproduces_spe10lib=check_r1(Kx, pred), cases={},
               created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               note='Geometry only; written before any eigenvalue at r = 9 was computed.')
    for r in RS:
        m = BG.Mesh(r)
        for p in 'AB':
            t0 = time.time()
            hi = BG.high_triangles(m, S.window(Kx, pred['layer'], p), pred['threshold_mD'])
            c = S.counts(m, hi)
            bl = S.detail_blocks(m, hi)
            rec = {k: c[k] for k in KEYS}
            rec.update(r=r, placement=p, n_fine_free=int(m.nc + m.nw), n_coarse_free=int(m.nc), n_detail=int(m.nw),
                       high_frac=c['high_frac'], n_fine_components=c['n_fine_components'],
                       n_coarse_components=c['n_coarse_components'], n_blocks=len(bl),
                       n_singular_blocks=int(sum(s for _, s in bl)), largest_block=int(max(len(i) for i, _ in bl)),
                       detail_in_blocks=int(sum(len(i) for i, _ in bl)), seconds=time.time() - t0)
            out['cases'][f'r{r}{p}'] = rec
            print(f'r={r} {p}', {k: rec[k] for k in KEYS + ('n_fine_free', 'largest_block')}, flush=True)
    pj = os.path.join(U.HERE, 'PREDICTION_LARGE.json')
    json.dump(out, open(pj, 'w'), indent=1)
    with open(os.path.join(U.HERE, 'SHA256SUMS_PREDICTION_LARGE.txt'), 'w', newline='\n') as f:
        f.write(f'{U._sha(pj)}  PREDICTION_LARGE.json\n')


if __name__ == '__main__':
    main()
