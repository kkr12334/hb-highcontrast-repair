"""Re-run selected cases of the Study B pilot (estimates only, development masks) with the frozen pilot code,
pipeline/ext/ir/jh_c1_2026-11-30/run_pilot.py, and write one row per case in the format of PILOT_JH_C1_2026-11-30.jsonl.
The frozen script runs all 80 cases in parallel; this wrapper calls its per-case function for the keys given.
Does not need cvxopt.

Usage (from this folder): python rerun_pilot_sample.py OUT.jsonl channels|44000|1 barriers|40037|2 ...
Compare: python ../tools/compare_rows.py OUT.jsonl PILOT_JH_C1_2026-11-30.jsonl
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline', 'ext', 'ir', 'jh_c1_2026-11-30'))
import run_pilot  # noqa: E402

if __name__ == '__main__':
    out = sys.argv[1]
    with open(out, 'w', encoding='utf-8') as f:
        for k in sys.argv[2:]:
            fam, s, j = k.split('|')
            row = run_pilot.one((fam, int(s), int(j)))
            f.write(json.dumps(row) + '\n')
            print(k, row.get('error') or [round(x, 6) for x in row['gamma2_JH']], flush=True)
