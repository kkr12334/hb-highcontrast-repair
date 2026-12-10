"""Reproduction check of the 27 Nov salvage PCG tables (illustrative, not a registered study).

Runs the byte-identical copies salvage_copy/thmR.py (salvage table 4) and salvage_copy/compare_std.py
(salvage table 3) as subprocesses with this machine's Python, saves their stdout, parses it, and
compares with the values transcribed below from the results report of 27 Nov 2026 (sections 3 and 4).
The copies differ from the 27 Nov files only in that an inert sys.path line, naming a directory of the
earlier environment, was removed; Python puts the script's own directory first on sys.path in any case.

Writes: logs/salvage_thmR_stdout.txt, logs/salvage_compare_std_stdout.txt, reproduce_salvage.json
"""
import json, os, subprocess, sys, time, hashlib, platform

HERE = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(HERE, 'salvage_copy')
LOGS = os.path.join(HERE, 'logs')
os.makedirs(LOGS, exist_ok=True)

SHAPES = ['disc r=0.2', 'inclined channel', 'floating bar', '5 discs r=0.08']

# Transcribed from RESULTS_2026-11-27.md, section 4 (thmR.py):
# (shape, N): d, it_std, it_thmR, it_aug, kap_std, kap_thmR, gam2_thmR, kap_aug
EXP_THMR = {
    ('disc r=0.2', 8): (8, 153, 32, 22, 1.21e8, 28.2, 0.868, 6.26),
    ('disc r=0.2', 16): (16, 272, 45, 31, 1.63e8, 74.5, 0.948, 8.00),
    ('disc r=0.2', 24): (19, 293, 44, 31, 1.29e8, 60.9, 0.936, 12.21),
    ('inclined channel', 8): (8, 78, 27, 27, 1.52e8, 42.4, 0.910, 6.34),
    ('inclined channel', 16): (18, 195, 35, 23, 1.41e8, 67.8, 0.943, 6.71),
    ('inclined channel', 24): (20, 190, 45, 35, 1.10e8, 73.5, 0.947, 12.43),
    ('floating bar', 8): (10, 186, 33, 21, 1.52e8, 67.4, 0.942, 6.34),
    ('floating bar', 16): (14, 263, 48, 32, 1.41e8, 134.7, 0.971, 8.24),
    ('floating bar', 24): (16, 231, 56, 35, 1.10e8, 192.9, 0.979, 12.43),
    ('5 discs r=0.08', 8): (20, 274, 39, 27, 1.25e8, 24.1, 0.847, 9.58),
    ('5 discs r=0.08', 16): (29, 325, 53, 33, 1.08e8, 45.8, 0.916, 10.80),
    ('5 discs r=0.08', 24): (47, 462, 63, 26, 1.92e8, 64.3, 0.940, 7.95),
}
# Transcribed from RESULTS_2026-11-27.md, section 3 (compare_std.py):
# (shape, N): d, n_f, small_HB, small_Std, it_HB, it_Std, it_Std_C1
EXP_CMP = {
    ('disc r=0.2', 8): (8, 1, 8, 0, 153, 35, 17),
    ('disc r=0.2', 16): (16, 1, 16, 0, 272, 39, 18),
    ('disc r=0.2', 24): (19, 1, 19, 0, 293, 42, 18),
    ('inclined channel', 8): (8, 0, 8, 0, 78, 31, 18),
    ('inclined channel', 16): (18, 0, 18, 0, 195, 35, 18),
    ('inclined channel', 24): (20, 0, 20, 0, 190, 34, 18),
    ('floating bar', 8): (10, 1, 10, 0, 186, 34, 17),
    ('floating bar', 16): (14, 1, 14, 0, 263, 39, 18),
    ('floating bar', 24): (16, 1, 16, 0, 231, 38, 18),
    ('5 discs r=0.08', 8): (20, 5, 20, 1, 274, 66, 17),
    ('5 discs r=0.08', 16): (29, 5, 29, 0, 325, 51, 18),
    ('5 discs r=0.08', 24): (47, 5, 47, 0, 462, 48, 18),
}


def run(script):
    t0 = time.time()
    p = subprocess.run([sys.executable, '-u', script], cwd=SC, capture_output=True, text=True)
    return p.stdout, p.stderr, p.returncode, time.time() - t0


def parse(stdout):
    rows = {}
    for line in stdout.splitlines():
        for s in SHAPES:
            if line.startswith(s):
                rest = line[len(s):].replace('|', ' ').split()
                rows[(s, int(rest[0]))] = rest[1:]
    return rows


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main():
    out = dict(description=__doc__, python=sys.version, platform=platform.platform(),
               copies_sha256={f: sha(os.path.join(SC, f)) for f in sorted(os.listdir(SC)) if f.endswith('.py')})
    # thmR.py
    so, se, rc, dt = run('thmR.py')
    open(os.path.join(LOGS, 'salvage_thmR_stdout.txt'), 'w').write(so + ('\n[stderr]\n' + se if se else ''))
    rows = parse(so)
    res, allmatch = [], True
    for key, exp in EXP_THMR.items():
        got = rows.get(key)
        if got is None:
            res.append(dict(shape=key[0], N=key[1], missing=True)); allmatch = False; continue
        d, its, itr, ita = int(got[0]), int(got[1]), int(got[2]), int(got[3])
        ks, kr, g, ka = float(got[4]), float(got[5]), float(got[6]), float(got[7])
        it_match = (d, its, itr, ita) == exp[:4]
        # printed with 3 significant digits / 1 decimal: compare as printed
        k_match = (f'{ks:.2e}' == f'{exp[4]:.2e}', f'{kr:.1f}' == f'{exp[5]:.1f}', f'{g:.3f}' == f'{exp[6]:.3f}',
                   f'{ka:.2f}' == f'{exp[7]:.2f}')
        allmatch &= it_match and all(k_match)
        res.append(dict(shape=key[0], N=key[1], got=dict(d=d, it_std=its, it_thmR=itr, it_aug=ita, kap_std=ks,
                                                         kap_thmR=kr, gam2_thmR_from_kappa=g, kap_aug=ka),
                        expected=dict(zip(['d', 'it_std', 'it_thmR', 'it_aug', 'kap_std', 'kap_thmR',
                                           'gam2_thmR_from_kappa', 'kap_aug'], exp)),
                        iterations_match=it_match, printed_kappa_gamma_match=all(k_match)))
    out['thmR'] = dict(returncode=rc, seconds=dt, stderr=se, all_match=allmatch, rows=res)
    # compare_std.py
    so, se, rc, dt = run('compare_std.py')
    open(os.path.join(LOGS, 'salvage_compare_std_stdout.txt'), 'w').write(so + ('\n[stderr]\n' + se if se else ''))
    rows = parse(so)
    res, allmatch = [], True
    for key, exp in EXP_CMP.items():
        got = rows.get(key)
        if got is None:
            res.append(dict(shape=key[0], N=key[1], missing=True)); allmatch = False; continue
        g = tuple(int(x) for x in got[:7])
        m = g == exp
        allmatch &= m
        res.append(dict(shape=key[0], N=key[1],
                        got=dict(zip(['d', 'n_f', 'small_HB', 'small_Std', 'it_HB', 'it_Std', 'it_Std_C1'], g)),
                        expected=dict(zip(['d', 'n_f', 'small_HB', 'small_Std', 'it_HB', 'it_Std', 'it_Std_C1'], exp)),
                        match=m))
    out['compare_std'] = dict(returncode=rc, seconds=dt, stderr=se, all_match=allmatch, rows=res)
    json.dump(out, open(os.path.join(HERE, 'reproduce_salvage.json'), 'w'), indent=1)
    print('thmR all match:', out['thmR']['all_match'], ' compare_std all match:', out['compare_std']['all_match'])


if __name__ == '__main__':
    main()
