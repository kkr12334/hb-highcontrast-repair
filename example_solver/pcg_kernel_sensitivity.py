"""Rounding sensitivity of the PCG iteration counts (illustrative).

Reruns `solver_table.py --iters-only` in subprocesses under different OpenBLAS settings (same machine, same
code, same right-hand sides; only the floating-point kernels / thread count change), then reports for every
(shape, N, C, preconditioner) the iteration counts per setting and the overall min/max, including the
1e-12 right-hand-side perturbations done inside solver_table.py.  A setting whose process crashes is
recorded with its return code and left out.
Writes logs/iters_<setting>.json and pcg_sensitivity.json.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, 'logs')
SETTINGS = {
    'default': {},
    'threads1': {'OPENBLAS_NUM_THREADS': '1'},
    'Sandybridge': {'OPENBLAS_CORETYPE': 'Sandybridge'},
    'Prescott': {'OPENBLAS_CORETYPE': 'Prescott'},
    'Haswell': {'OPENBLAS_CORETYPE': 'Haswell'},
}
PRECS = ['std', 'JR', 'JR_salvage_cols', 'JH', 'schwarz']


def main():
    os.makedirs(LOGS, exist_ok=True)
    runs = {}
    for name, env in SETTINGS.items():
        e = dict(os.environ); e.pop('OPENBLAS_CORETYPE', None); e.pop('OPENBLAS_NUM_THREADS', None); e.update(env)
        fn = os.path.join(LOGS, f'iters_{name}.json')
        if os.path.exists(fn): os.remove(fn)
        p = subprocess.run([sys.executable, '-u', os.path.join(HERE, 'solver_table.py'), '--iters-only', fn],
                           env=e, capture_output=True, text=True)
        open(os.path.join(LOGS, f'iters_{name}_stdout.txt'), 'w').write(p.stdout + '\n[stderr]\n' + p.stderr)
        ok = p.returncode == 0 and os.path.exists(fn)
        runs[name] = dict(env=env, returncode=p.returncode, ok=ok)
        if ok:
            runs[name]['data'] = json.load(open(fn))
        print(name, 'rc', p.returncode, flush=True)
    table = []
    good = [n for n in runs if runs[n]['ok']]
    base = runs[good[0]]['data']['cases']
    for ci, case in enumerate(base):
        for Ck in ('C=1e+08', 'C=1'):
            for pk in PRECS:
                per = {n: runs[n]['data']['cases'][ci][Ck][pk]['iters'] for n in good}
                allv = []
                for n in good:
                    r = runs[n]['data']['cases'][ci][Ck][pk]
                    allv += [r['iters']] + r['iters_perturbed']
                table.append(dict(shape=case['shape'], N=case['N'], C=Ck, prec=pk, iters_by_setting=per,
                                  min_all=min(allv), max_all=max(allv)))
    out = dict(description=__doc__, settings={n: {k: v for k, v in r.items() if k != 'data'} for n, r in runs.items()},
               used_settings=good, rows=table)
    json.dump(out, open(os.path.join(HERE, 'pcg_sensitivity.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
