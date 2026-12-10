"""Compare re-run JSON-lines rows with stored rows of the same key.

Usage: python compare_rows.py NEW.jsonl STORED.jsonl [STORED2.jsonl ...] [--rtol 1e-9] [--atol 1e-12] [--key FIELDS]
FIELDS is one field name, or several separated by commas that together identify a row (default: key). Rows without
these fields (for example header rows) are skipped. Every row of NEW must have a stored row with the same key; fields
are compared as in jsondiff.py (numbers within the tolerance; timings, versions and host fields skipped).
Exit code 0 if every row agrees.
"""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jsondiff  # noqa: E402


def read(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('new'); ap.add_argument('stored', nargs='+')
    ap.add_argument('--rtol', type=float, default=1e-9); ap.add_argument('--atol', type=float, default=1e-12)
    ap.add_argument('--key', default='key'); ap.add_argument('--ignore', default=jsondiff.IGNORE)
    a = ap.parse_args()
    fields = a.key.split(',')

    def key(r):
        return '|'.join(str(r[f]) for f in fields) if all(f in r for f in fields) else None

    stored = {}
    for p in a.stored:
        for r in read(p):
            if key(r) is not None:
                stored[key(r)] = r
    ign = re.compile(a.ignore)
    n = bad = 0
    for r in read(a.new):
        k = key(r)
        if k is None:
            continue
        n += 1
        s = stored.get(k)
        if s is None:
            bad += 1; print(f'{k}: no stored row'); continue
        out = []
        jsondiff.diff(r, s, '', a.rtol, a.atol, ign, out)
        if out:
            bad += 1; print(f'{k}:'); print('  ' + '\n  '.join(out[:10]))
    print(f'{n} rows compared, {n - bad} agree, {bad} differ')
    sys.exit(1 if bad or not n else 0)


if __name__ == '__main__':
    main()
