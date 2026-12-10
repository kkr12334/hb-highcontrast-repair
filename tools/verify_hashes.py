"""Check every SHA-256 list in the release (SHA256SUMS*.txt, written when the runs were frozen or finished) against
the released files.

Each entry is resolved relative to the folder of its list; Study B lists also look in the folder of the Study B code,
and a few entries whose files moved are mapped explicitly (MOVED). For each entry the result is one of
  OK          the released file has the listed digest;
  ORIGINAL    the listed digest is the digest of the original file recorded in EQUIVALENCE.txt, and the released
              copy differs from it only as EQUIVALENCE.txt states (comments and docstrings, or a declared change);
  SUPERSEDED  an earlier version of a file whose later version is also listed (see SUPERSEDED below);
  EXTERNAL    a data file that is not redistributed and is absent (see EXTERNAL below);
  FAIL        anything else.
Usage: python tools/verify_hashes.py [release root]   (exit code 1 if any entry fails)
"""
import glob, hashlib, os, sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..'))
JH_CODE = os.path.join('pipeline', 'ext', 'ir', 'jh_c1_2026-11-30')
MOVED = {
    'Kaggle_results/CONFIRM_OUT_S/CONFIRM_MANIFEST_S.json': 'study_a/records/CONFIRM_MANIFEST_S.json',
    '../numerics_2026-12-01/drift_diagnostic/diag_f3.py': 'drift_diagnostic/diag_f3.py',
    '../numerics_2026-12-01/drift_diagnostic/diag_f3.json': 'drift_diagnostic/diag_f3.json',
}
# jh.py was frozen for the pilot (first digest) and then extended by the implicit application (jh.ImplicitJH) used for
# the pilot's pair-4 re-run; the new digest was appended to the list before that re-run, and the same version was
# frozen for the registered run. The release has the later version only.
SUPERSEDED = {'34ab315a2fdc8b8e18a2899062389cd9db585832a213b1ee957283c57c211615'}
# The SPE10 permeability file is not redistributed (no licence is stated); spe10_benchmark/00_fetch_data.py downloads
# it. While it is absent its entry is reported as EXTERNAL; when present it must match.
EXTERNAL = {'spe10_benchmark/data/spe_perm.dat'}
# Listed in a frozen hash list but not released (9 Dec 2026): the PNG preview of Figure 4, which spe10_benchmark/
# 05_figure.py writes next to the released fig_spe10.pdf. While it is absent its entry is reported as EXTERNAL.
OMITTED = {'spe10_benchmark/fig_spe10_preview.png': 'preview image, not released; 05_figure.py writes it'}


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def equivalence():
    eq = {}
    path = os.path.join(ROOT, 'EQUIVALENCE.txt')
    if os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            if line.startswith('#') or '|' not in line:
                continue
            status, orig, _, rel = (x.strip() for x in line.split('|'))
            eq[rel] = (orig, status)
    return eq


def resolve(listdir, name):
    rel_list = os.path.relpath(listdir, ROOT).replace('\\', '/')
    cands = [os.path.normpath(os.path.join(rel_list, name)).replace('\\', '/')]
    if rel_list == 'study_b':
        cands.append(os.path.normpath(os.path.join(JH_CODE, name)).replace('\\', '/'))
    if name in MOVED:
        cands.insert(0, MOVED[name])
    for c in cands:
        if os.path.exists(os.path.join(ROOT, c)):
            return c
    return cands[0]


def main():
    eq = equivalence()
    lists = sorted(glob.glob(os.path.join(ROOT, '**', 'SHA256SUMS*.txt'), recursive=True))
    n = dict(OK=0, ORIGINAL=0, SUPERSEDED=0, EXTERNAL=0, FAIL=0)
    for lp in lists:
        print('==', os.path.relpath(lp, ROOT).replace('\\', '/'))
        for line in open(lp, encoding='utf-8'):
            line = line.strip()
            if not line or len(line) < 66 or line[64] != ' ':
                continue
            digest, name = line[:64], line[65:].lstrip(' *')
            rel = resolve(os.path.dirname(lp), name)
            p = os.path.join(ROOT, rel)
            if os.path.exists(p) and sha(p) == digest:
                res, note = 'OK', ''
            elif rel in eq and eq[rel][0] == digest:
                res, note = 'ORIGINAL', eq[rel][1]
            elif digest in SUPERSEDED:
                res, note = 'SUPERSEDED', 'earlier version, replaced before the registered freeze'
            elif rel in EXTERNAL and not os.path.exists(p):
                res, note = 'EXTERNAL', 'not redistributed; run spe10_benchmark/00_fetch_data.py'
            elif rel in OMITTED and not os.path.exists(p):
                res, note = 'EXTERNAL', OMITTED[rel]
            else:
                res, note = 'FAIL', 'missing' if not os.path.exists(p) else 'digest differs'
            n[res] += 1
            print(f'  {res:<10} {rel}' + (f'  ({note})' if note else ''))
    print('summary:', ', '.join(f'{k} {v}' for k, v in n.items()))
    return 1 if n['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
