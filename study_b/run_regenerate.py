"""Regenerate Study B: certificate and corrected transfer on the same matrix, with matrix digests
(pipeline/ext/ir/jh_c1_2026-11-30/cert_jh_rev2.py; protocol PROTOCOL_REGENERATE_STUDY_B_2026-12-09.md).

The runner reads the registered rows REG_JH_C1_A.jsonl and REG_JH_C1_B.jsonl from this folder (for the case list,
the mask digests and the comparison of diagnostics).  Needs cvxopt for the protocol's runs.

Usage (from this folder):
  python run_regenerate.py OUT.jsonl KEYFILE                   KEYFILE: comma-separated keys, e.g. regen_keys_1.txt
  python run_regenerate.py OUT.jsonl KEYFILE --backend lapack  development smoke test only (dense Cholesky)
Resumable: rerun the same command and finished keys are skipped.  Table: python table_study_b.py (reads REGEN_*.jsonl
when all 270 rows are present).
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline', 'ext', 'ir', 'jh_c1_2026-11-30'))

if __name__ == '__main__':
    args = [os.path.abspath(a) if i < 2 else a for i, a in enumerate(sys.argv[1:])]
    os.chdir(HERE)
    import cert_jh_rev2 as R  # noqa: E402
    sys.argv = [R.__file__, os.path.join(HERE, 'REG_JH_C1_[AB].jsonl')] + args
    R.main()
