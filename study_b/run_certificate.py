"""Re-run Study B certificates with the frozen runner, pipeline/ext/ir/jh_c1_2026-11-30/cert_jh.py, unchanged.

The frozen runner looks for the Study A manifest at its place in the original working tree; this wrapper points it at
study_a/records/CONFIRM_MANIFEST_S.json (the runner checks its SHA-256 against the frozen digest) and then calls the
runner's main(). Needs cvxopt.

Usage (from this folder):
  python run_certificate.py confirmation OUT.jsonl [--pairs 1,2,3] [--keys barriers|60165,...] [--limit N]
  python run_certificate.py development OUT.jsonl            (the three development cases of the smoke test)
Each output row can be compared with the registered row of the same key, e.g. with
  python ../tools/compare_rows.py OUT.jsonl REG_JH_C1_A.jsonl REG_JH_C1_B.jsonl
A whole-case run takes about 5-15 s at pairs 1-2 and about 3-5 min at pair 3 on one core.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, '..', 'pipeline', 'ext', 'ir', 'jh_c1_2026-11-30')
sys.path.insert(0, CODE)
import cert_jh  # noqa: E402

cert_jh.MANIFEST = os.path.join(HERE, '..', 'study_a', 'records', 'CONFIRM_MANIFEST_S.json')

if __name__ == '__main__':
    sys.argv = [cert_jh.__file__] + sys.argv[1:]
    cert_jh.main()
