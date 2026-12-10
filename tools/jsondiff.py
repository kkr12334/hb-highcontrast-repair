"""Compare two JSON files (or JSON-lines files) value by value.

Numbers are compared with a relative and absolute tolerance; strings, booleans and structure exactly. Keys that hold
timings, dates, host or interpreter descriptions are skipped (see IGNORE). Usage:
  python jsondiff.py NEW.json STORED.json [--rtol 1e-9] [--atol 1e-12] [--ignore REGEX]
Exit code 0 if equal within tolerance, 1 otherwise; the first differences are printed.
"""
import argparse, json, math, re, sys

IGNORE = (r'(^|_)(seconds|secs|time|times|timing|elapsed|started|finished|date|when|wall|t_?total)(_|$)'
          r'|_s$|^s_|(^|_)(python|platform|system|machine|host|node|executable|versions?|env|argv|cwd|blas.*)$'
          r'|setup_s|solve_s|^total_s|hierarchy_s|created$|_json_sha256$')


def load(path):
    with open(path, encoding='utf-8') as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(l) for l in text.splitlines() if l.strip()]


def diff(a, b, path, rtol, atol, ign, out, limit=40):
    if len(out) >= limit:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if ign.search(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f'{path}/{k}: present only in {"new" if k in a else "stored"}')
                continue
            diff(a[k], b[k], f'{path}/{k}', rtol, atol, ign, out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{path}: length {len(a)} vs {len(b)}')
            return
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f'{path}[{i}]', rtol, atol, ign, out, limit)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append(f'{path}: {a!r} vs {b!r}')
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
            out.append(f'{path}: {a!r} vs {b!r}')
    elif a != b:
        out.append(f'{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}')


def compare(new, stored, rtol=1e-9, atol=1e-12, ignore=IGNORE):
    out = []
    diff(load(new), load(stored), '', rtol, atol, re.compile(ignore), out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('new'); ap.add_argument('stored')
    ap.add_argument('--rtol', type=float, default=1e-9); ap.add_argument('--atol', type=float, default=1e-12)
    ap.add_argument('--ignore', default=IGNORE)
    a = ap.parse_args()
    d = compare(a.new, a.stored, a.rtol, a.atol, a.ignore)
    print('\n'.join(d) if d else 'equal within tolerance')
    sys.exit(1 if d else 0)


if __name__ == '__main__':
    main()
