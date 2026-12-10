"""Step 1 (geometry only): screen the Upper Ness layers, select the layer and threshold by the frozen rule of
PROTOCOL_SPE10.md, and write the pre-spectral prediction. No eigenvalue, CBS constant or certificate is computed here.

Usage (from this folder):  python 01_screen.py [data/spe_perm.dat]
Writes SCREEN.json (every candidate), PREDICTION.json (the selected layer, Placements A and B) and
SHA256SUMS_PREDICTION.txt (digests of PREDICTION.json and of the data file).
"""
import json, os, sys, time
import numpy as np
import spe10lib as S

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = [100, 200, 500, 'P80']          # frozen order (PROTOCOL_SPE10.md, section 3)


def geometry(m, Kx, layer, tau, placement):
    K = S.window(Kx, layer, placement)
    high = S.high_triangles(m, K, tau)
    c = S.counts(m, high)
    blocks = S.detail_blocks(m, high)
    big = max((len(b[0]) for b in blocks), default=0)
    lm = S.lambda_m(m, high)
    return dict(nZ=c['nZ'], n_f=c['n_f'], n_c=c['n_c'], d=c['d'], n_type0=c['n_type0'], dimX=c['dimX'],
                dimY=c['dimY'], high_frac=c['high_frac'], n_anchored_fine=c['n_anchored_fine'],
                n_fine_components=c['n_fine_components'], n_coarse_components=c['n_coarse_components'],
                largest_block=int(big), largest_block_frac=big / m.nw, n_blocks=len(blocks),
                m=lm['m'], Lambda=lm['Lambda'], Z=c['Z']), high


def criteria(a, b):
    c1 = a['n_anchored_fine'] >= 1 and a['high_frac'] <= 0.5 and a['largest_block_frac'] <= 0.5
    c2 = (a['nZ'] >= 20 and a['nZ'] != b['nZ'] and abs(a['d'] - b['d']) >= max(2, 0.05 * max(a['d'], b['d'])))
    c3_t1 = a['n_f'] != a['n_c']
    c3_t2 = a['n_f'] + a['n_c'] >= 1
    return dict(C1=bool(c1), C2=bool(c2), C3_tier1=bool(c3_t1), C3_tier2=bool(c3_t2))


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'data', 'spe_perm.dat')
    t0 = time.time()
    dsha = S.sha256_file(data)
    Kx, kinfo = S.load_perm(data)
    m = S.Mesh()
    rows = []
    for rule in RULES:
        for layer in S.UPPER_NESS:
            tau = S.threshold(Kx, layer, rule)
            ga, _ = geometry(m, Kx, layer, tau, 'A'); gb, _ = geometry(m, Kx, layer, tau, 'B')
            cr = criteria(ga, gb)
            rows.append(dict(rule=str(rule), layer=layer, tau_mD=tau, A={k: v for k, v in ga.items() if k != 'Z'},
                             B={k: v for k, v in gb.items() if k != 'Z'}, **cr))
            print(rule, layer, f'tau={tau:.4g}', {k: ga[k] for k in ('nZ', 'n_f', 'n_c', 'd', 'high_frac')},
                  {k: gb[k] for k in ('nZ', 'd')}, cr, flush=True)
    sel, tier = None, None
    for t, key in ((1, 'C3_tier1'), (2, 'C3_tier2')):
        for r in rows:
            if r['C1'] and r['C2'] and r[key]:
                sel, tier = r, t; break
        if sel: break
    screen = dict(data_file=os.path.basename(data), data_sha256=dsha, perm_info=kinfo, rules=[str(r) for r in RULES],
                  rows=rows, selected=None if sel is None else dict(rule=sel['rule'], layer=sel['layer'],
                                                                     tau_mD=sel['tau_mD'], tier=tier),
                  seconds=time.time() - t0, versions=dict(numpy=np.__version__))
    json.dump(screen, open(os.path.join(HERE, 'SCREEN.json'), 'w'), indent=1)
    if sel is None:
        print('NO CANDIDATE PASSES; stop (PROTOCOL_SPE10.md, section 3).'); return
    pred = dict(protocol='PROTOCOL_SPE10.md', data_sha256=dsha, layer=sel['layer'], rule=sel['rule'],
                threshold_mD=sel['tau_mD'], tier=tier, created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                note='Written before any eigenvalue, CBS constant or certificate was computed.')
    for p in ('A', 'B'):
        g, _ = geometry(m, Kx, sel['layer'], sel['tau_mD'], p)
        pred[p] = dict(offset_cells=list(S.OFFSETS[p]), **g)
    pj = os.path.join(HERE, 'PREDICTION.json')
    json.dump(pred, open(pj, 'w'), indent=1)
    with open(os.path.join(HERE, 'SHA256SUMS_PREDICTION.txt'), 'w', newline='\n') as f:
        f.write(f'{S.sha256_file(pj)}  PREDICTION.json\n{dsha}  data/{os.path.basename(data)}\n')
    print('selected', pred['layer'], pred['rule'], pred['threshold_mD'], 'tier', tier,
          {p: {k: pred[p][k] for k in ('nZ', 'n_f', 'n_c', 'd', 'n_type0', 'm', 'Lambda')} for p in 'AB'})


if __name__ == '__main__':
    main()
