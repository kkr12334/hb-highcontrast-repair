"""Re-run the post-hoc enclosure re-check (revision 1) with the frozen script
pipeline/ext/ir/jh_c1_2026-11-30/recheck_enclosure_rev1.py, unchanged.

The script reads the registered rows REG_JH_C1_A.jsonl and REG_JH_C1_B.jsonl from the working directory, so this
wrapper runs it from this folder. Needs cvxopt.

Usage (from this folder):
  python run_recheck.py OUT.jsonl KEYFILE      KEYFILE: comma-separated keys fam|seed|pair|1, e.g. recheck_keysB.txt
Compare with the stored rows: python ../tools/compare_rows.py OUT.jsonl RECHECK_ENCLOSURE_REV1_A.jsonl RECHECK_ENCLOSURE_REV1_B.jsonl
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline', 'ext', 'ir', 'jh_c1_2026-11-30'))

if __name__ == '__main__':
    sys.argv[1:] = [os.path.abspath(a) for a in sys.argv[1:]]
    os.chdir(HERE)
    import recheck_enclosure_rev1 as R  # noqa: E402
    R.main()
