"""Reproduce the paper's tables and figures, and re-run its computations, and compare with the stored records.

Usage:
  python reproduce.py                 # default targets: hashes tables quick
  python reproduce.py TARGET ...      # any of: hashes tables quick certificates baselines long spe10 all
  python reproduce.py --list          # list the steps of every target

Every step runs in a fresh copy of this tree under _reproduce/tree/ (the stored files are never overwritten) and its
output is compared with the stored file:
  bytes  identical after line-ending normalisation (tables written from the records);
  json   equal within a relative tolerance, with timings, dates and host fields skipped (tools/jsondiff.py);
  rows   every re-run JSON-lines row equals the stored row with the same key, as for json (tools/compare_rows.py).
Steps that need cvxopt (certificates) or pyamg (baselines) are skipped, with a note, where the package cannot be
imported; the spe10 steps are skipped while spe10_benchmark/data/spe_perm.dat is absent (the SPE10 data are not
redistributed: run python spe10_benchmark/00_fetch_data.py first). A summary is printed and written to
_reproduce/SUMMARY.txt. Exit code 1 if a step fails or differs.

Re-computed results are compared tightly; on another platform or BLAS, results of ill-conditioned computations
(iteration counts at C = 1e8, Lanczos estimates) can differ in the last digits or by a few iterations, see README.md.
"""
import os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(ROOT, '_reproduce')
TREE = os.path.join(WORK, 'tree')
PY = sys.executable
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import jsondiff  # noqa: E402

A = 'study_a'
SC_REG = ['REG_SC_0.jsonl', 'REG_SC_1.jsonl', 'REG_SC_2.jsonl']


class Step:
    def __init__(self, name, cwd, cmd, checks=(), needs=(), minutes=0.1, mkdir=None):
        self.name, self.cwd, self.cmd, self.checks, self.needs, self.minutes = name, cwd, cmd, list(checks), needs, minutes
        self.mkdir = mkdir          # output folder the script expects to exist (created fresh, inside the step's folder)


def B(new, stored=None):           # bytes: new file (relative to the step's folder) vs stored file (relative to ROOT)
    return ('bytes', new, stored)


def J(new, stored, rtol=1e-9, atol=1e-12, ignore=None):
    return ('json', new, stored, rtol, atol, ignore)


def R(new, stored, key='key', rtol=1e-9, ignore=None, atol=1e-12):   # ignore: extra field names to skip (regex alternatives)
    return ('rows', new, stored, key, rtol, ignore, atol)


# Field classes and their tolerances, set on 9 Dec 2026 from a Linux run against the stored Windows records
# (study_b/regenerate_2026-12-09/REPRODUCE_SUMMARY.txt): strings and booleans are always compared exactly, and counts,
# dimensions and O(1) results keep each step's tight tolerance, except that iteration counts and coarse sizes of the
# two solver steps (baselines, sweep) use COUNT_*; the following classes differ by platform and are relaxed only in
# the steps where they occur:
NOISE = r'max_rel_diff.*'            # agreement between two solvers of the same problem (rounding level, 1e-12..1e-7)
KRYLOV_RES = r'rel_?res.*|kappa_est|ritz_.*'   # residuals and Ritz/condition estimates of Krylov runs stopped at 1e-8
SMALL_ATOL = 5e-8                    # quantities that are zero up to rounding at C = 1e8 (J_* constants up to ~3e-8, flat slopes)
COUNT_RTOL, COUNT_ATOL = 0.05, 3     # iteration counts of Krylov methods up to C = 1e8, and GenEO coarse sizes

# Study B on another host (9-10 Dec, GitHub Actions): the explicit J-hat_H can store a different set of tiny
# entries, so its nonzero count, residual and digests, and the transfer quantities that bound J_H - J-hat_H
# (delta, eta, block bounds), differ; the estimate, the certified bound and theta_exact agree to about 1e-15.
# The 1 Dec re-check then rightly reports MISMATCH, because its stored certificate refers to another matrix.
STORED_J = (r'J_nnz|resid_rel|eta.*|delta_.*|dmean.*|block_lmin_lower|same_.*|.*_sha256(_after)?'
            r'|enclose_.*|n_blocks|max_block|eps|c')   # eps, c: formation error and Rump shift of the stored M


def F(new):
    return ('file', new)


TARGETS = {
    'hashes': [
        Step('SHA-256 lists of the frozen and finished runs', '.', [PY, 'tools/verify_hashes.py', '.']),
    ],
    'tables': [
        Step('Table 2 and Tables S2-S5 (Study A)', A,
             [PY, '-I', 'scripts/paper_tables_rev1.py', 'records/carch', 'records/t01', 'PAPER_TABLES_REV1_2026-11-06.json'],
             [B('PAPER_TABLES_REV1_2026-11-06.json', A + '/expected/PAPER_TABLES_REV1_2026-11-06.json')]),
        Step('Study A certificate information', A, [PY, '-I', 'scripts/cert_information_rev1.py', 'records/carch'],
             [B('CERT_INFORMATION_REV1_2026-11-05.json', A + '/expected/CERT_INFORMATION_REV1_2026-11-05.json')]),
        Step('Study A certificate information (timing ledger)', A,
             [PY, '-I', 'scripts/cert_information.py', 'records/carch',
              'records/t01/CONFIRM_OUT_T01/CONFIRM_MANIFEST_confirmation.json'],
             [B('CERT_INFORMATION_2026-11-05.json', A + '/expected/CERT_INFORMATION_2026-11-05.json')]),
        Step('Table S5 (setup anatomy)', A, [PY, '-I', 'scripts/setup_ceiling_rev1.py', 'records/t01'],
             [B('SETUP_CEILING_REV1_2026-11-05.json', A + '/expected/SETUP_CEILING_REV1_2026-11-05.json')]),
        Step('Figure 2 (count against contrast)', A,
             [PY, '-I', 'scripts/make_figures.py', 'inputs/L1_CHECK_2026-10-25.json', 'inputs/IR1_SPECTRA_KR1.json',
              'records/carch', 'records/t01', 'fig'],
             [B('fig/FIGURE_DATA_2026-11-05.json', A + '/expected/FIGURE_DATA_2026-11-05.json'), F('fig/fig_count.pdf')],
             mkdir='fig'),
        Step('Figure 3 (domain)', A, [PY, '-I', 'scripts/make_domain_figure.py', '../pipeline', 'fig'],
             [B('fig/DOMAIN_DATA.json', A + '/expected/DOMAIN_DATA.json'), F('fig/fig_domain.pdf')], mkdir='fig'),
        Step('Table 3 (Study B)', 'study_b', [PY, 'table_study_b.py', 'STUDY_B_TABLE.json'],
             [B('STUDY_B_TABLE.json', 'study_b/STUDY_B_TABLE.json')]),
        Step('Table 1 (structured study): endpoints', 'structured_confirmation', [PY, 'analyse_sc.py'],
             [B('RESULT_SC.json', 'structured_confirmation/RESULT_SC.json')]),
        Step('Table 1 (structured study): table', 'structured_confirmation', [PY, 'table_mesh.py']),
        Step('Table 4 (two-level solvers)', 'example_solver', [PY, 'make_table_solver.py'],
             [B('table_solver.tex', 'example_solver/table_solver.tex'),
              B('table_solver_gamma.tex', 'example_solver/table_solver_gamma.tex')]),
        Step('Example and solver summary', 'example_solver', [PY, 'summarize.py'],
             [J('summary.json', 'example_solver/summary.json')]),
        Step('Figure 1 (anchored channel)', 'example_solver', [PY, 'make_fig_example_v2.py'], [F('fig_example_v2.pdf')]),
        Step('Section 10 numbers (SPE10 benchmark)', 'spe10_benchmark', [PY, '06_write_tex.py'],
             [B('sec_spe10_draft.tex', 'spe10_benchmark/sec_spe10_draft.tex')]),
        Step('Seepage figure (earlier drafts, not in the paper)', 'seepage', [PY, '03_figure.py'], [F('fig_seepage.pdf')]),
        Step('Seepage numbers (earlier drafts, not in the paper)', 'seepage', [PY, '04_write_tex.py'],
             [B('sec_seepage_draft.tex', 'seepage/sec_seepage_draft.tex')]),
        Step('Table 5 (contrast sweep)', 'multilevel/sweep', [PY, 'table_sweep.py', 'SWEEP_N64.json', 'SWEEP_TABLE.json'],
             [B('SWEEP_TABLE.json', 'multilevel/sweep/SWEEP_TABLE.json')]),
        Step('Baseline summaries', 'multilevel/baselines', [PY, 'collect.py'],
             [J('RESULTS_BASELINES.json', 'multilevel/baselines/RESULTS_BASELINES.json'),
              J('SUMMARY_TABLES.json', 'multilevel/baselines/SUMMARY_TABLES.json')]),
        Step('Baseline condition estimates', 'multilevel/baselines', [PY, 'kappa_summary.py'],
             [J('KAPPA_SUMMARY.json', 'multilevel/baselines/KAPPA_SUMMARY.json')]),
        Step('Baseline repeat run', 'multilevel/baselines', [PY, 'compare_repro.py'],
             [J('REPRO.json', 'multilevel/baselines/REPRO.json')]),
    ],
    'quick': [
        Step('Seepage counts (earlier drafts)', 'seepage', [PY, '01_counts.py'],
             [J('counts.json', 'seepage/counts.json')]),
        Step('Seepage spectra (earlier drafts)', 'seepage', [PY, '02_spectrum.py'], [J('spectrum.json', 'seepage/spectrum.json', 1e-8, ignore=NOISE)],
             minutes=0.3),
        Step('Anchored channel example', 'example_solver', [PY, 'example_channel.py'],
             [J('example_channel.json', 'example_solver/example_channel.json', 1e-8, atol=SMALL_ATOL, ignore=NOISE)]),
        Step('Anchored channel, J_*', 'example_solver', [PY, 'example_jstar.py'],
             [J('example_jstar.json', 'example_solver/example_jstar.json', 1e-8)]),
        Step('Type-0 branch of J_H', 'example_solver', [PY, 'test_jh_type0.py'],
             [J('test_jh_type0.json', 'example_solver/test_jh_type0.json', 1e-8)]),
        Step('Structured study, registered masks at N = 8 and 16', 'structured_confirmation',
             [PY, 'run_sc.py', 'registered', 'RERUN_SC_N8_16.jsonl', '--N', '8,16'],
             [R('RERUN_SC_N8_16.jsonl', ['structured_confirmation/' + f for f in SC_REG], rtol=1e-8, atol=SMALL_ATOL)], minutes=0.2),
        Step('Component-size bound check (earlier patch definition)', 'structured_confirmation', [PY, 'lambda_check.py'],
             [J('LAMBDA_CHECK.json', 'structured_confirmation/LAMBDA_CHECK.json', 1e-8)]),
        Step('Component-size bound check (patch of the revised Theorem 6.8)', 'structured_confirmation',
             [PY, 'lambda_check_v2.py'],
             [J('LAMBDA_CHECK_V2.json', 'structured_confirmation/LAMBDA_CHECK_V2.json', 1e-8)]),
        Step('Study B pilot, two development cases', 'study_b',
             [PY, 'rerun_pilot_sample.py', 'RERUN_PILOT.jsonl', 'channels|44000|1', 'barriers|40037|2'],
             [R('RERUN_PILOT.jsonl', ['study_b/PILOT_JH_C1_2026-11-30.jsonl'], rtol=1e-8, ignore=STORED_J)], minutes=0.5),
        Step('Neck diagnostic, random family', 'drift_diagnostic', [PY, 'diag_f3.py'],
             [J('diag_f3.json', 'drift_diagnostic/diag_f3.json', 1e-8)], minutes=0.6),
        Step('Enclosure regression tests, revision 2 (mean term, digest)', 'pipeline/ext/ir/jh_c1_2026-11-30',
             [PY, 'test_enclose_rev2.py'], minutes=0.2),
    ],
    'certificates': [
        Step('Enclosure tests', 'pipeline/ext/ir/jh_c1_2026-11-30', [PY, 'test_enclose.py'], needs=('cvxopt',),
             minutes=0.5),
        Step('Study B development smoke test, pairs 1-2', 'study_b',
             [PY, 'run_certificate.py', 'development', 'RERUN_DEV.jsonl', '--pairs', '1,2'],
             [R('RERUN_DEV.jsonl', ['study_b/DEV_CERT_SMOKE.jsonl'], ignore=STORED_J)], needs=('cvxopt',), minutes=1),
        Step('Study B certificates, two registered masks at pairs 1-2', 'study_b',
             [PY, 'run_certificate.py', 'confirmation', 'RERUN_REG.jsonl', '--pairs', '1,2',
              '--keys', 'barriers|60000,channels|66000'],
             [R('RERUN_REG.jsonl', ['study_b/REG_JH_C1_A.jsonl', 'study_b/REG_JH_C1_B.jsonl'], ignore=STORED_J)],
             needs=('cvxopt',), minutes=1),
        Step('Study B enclosure re-check, one registered case', 'study_b',
             [PY, 'run_recheck.py', 'RERUN_RECHECK.jsonl', 'recheck_keys_test.txt'],
             [R('RERUN_RECHECK.jsonl', ['study_b/RECHECK_ENCLOSURE_REV1_A.jsonl', 'study_b/RECHECK_ENCLOSURE_REV1_B.jsonl'],
                ignore=STORED_J + '|status_rev1')],
             needs=('cvxopt',), minutes=0.5),
        Step('Study B regenerated, one registered case (certificate and corrected transfer)', 'study_b',
             [PY, 'run_regenerate.py', 'RERUN_REGEN.jsonl', 'regen_keys_test.txt'],
             [R('RERUN_REGEN.jsonl', ['study_b/regenerate_2026-12-09/REGEN_%d.jsonl' % k for k in range(1, 6)],
                ignore=STORED_J)], needs=('cvxopt',), minutes=0.5),
        Step('Certifier test suite (exact rational oracle)', 'pipeline/ext/ir/cert', [PY, 'test_icc_cert.py', 'reproduce'],
             [F('ICC_TESTS_reproduce.json')], needs=('cvxopt',), minutes=9),
    ],
    'baselines': [
        Step('AMG, GenEO-type and Schwarz baselines, N = 32, seed 0, C = 1e8', 'multilevel/baselines',
             [PY, 'run_baselines.py', '--N', '32', '--seeds', '0', '--contrasts', '1e8', '--out', 'RERUN_BL.jsonl'],
             [R('RERUN_BL.jsonl', ['multilevel/baselines/raw/N32_64_partA.jsonl', 'multilevel/baselines/raw/N32_64_partB.jsonl'],
                key='record,N,family,seed,C,method', rtol=COUNT_RTOL, atol=COUNT_ATOL, ignore=KRYLOV_RES)], needs=('pyamg',), minutes=1),
        Step('Contrast sweep at N = 64 (Table 5)', 'multilevel/sweep', [PY, 'sweep.py', 'RERUN_SWEEP.json', '64'],
             [J('RERUN_SWEEP.json', 'multilevel/sweep/SWEEP_N64.json', COUNT_RTOL, atol=COUNT_ATOL, ignore=KRYLOV_RES)], needs=('pyamg',), minutes=4),
    ],
    'long': [
        Step('Two-level solver table (Table 4 data)', 'example_solver', [PY, 'solver_table.py'],
             [J('solver_table.json', 'example_solver/solver_table.json', 1e-8)], minutes=5),
        Step('Reproduction of the 27 Nov tables', 'example_solver', [PY, 'reproduce_salvage.py'],
             [J('reproduce_salvage.json', 'example_solver/reproduce_salvage.json', 1e-8)], minutes=2),
        Step('Structured study, registered masks at N = 32', 'structured_confirmation',
             [PY, 'run_sc.py', 'registered', 'RERUN_SC_N32.jsonl', '--N', '32'],
             [R('RERUN_SC_N32.jsonl', ['structured_confirmation/' + f for f in SC_REG], rtol=1e-8, atol=SMALL_ATOL)], minutes=3),
        Step('Multilevel phase 1, family F1 at N = 32', 'multilevel',
             [PY, 'run_phase1.py', 'RERUN_P1.jsonl', '--N', '32', '--families', 'F1'],
             [R('RERUN_P1.jsonl', ['multilevel/PHASE1.jsonl'], rtol=1e-6)], minutes=10),
        Step('Neck diagnostic, registered worst case', 'drift_diagnostic', [PY, 'diag.py', 'RERUN_DIAG.json'],
             [J('RERUN_DIAG.json', 'drift_diagnostic/diag.json', 1e-8)], minutes=10),
        Step('J_* check, registered cases', 'drift_diagnostic', [PY, 'jstar_check.py', 'registered_only'],
             [J('jstar_check_registered.json', 'drift_diagnostic/jstar_check_registered.json', 1e-8)], minutes=10),
    ],
    'spe10': [   # needs the SPE10 data file: python spe10_benchmark/00_fetch_data.py
        Step('Figure 4 and Table 6 (SPE10 benchmark)', 'spe10_benchmark', [PY, '05_figure.py'],
             [F('fig_spe10.pdf'), B('table_spe10.tex', 'spe10_benchmark/table_spe10.tex'),
              J('SUMMARY.json', 'spe10_benchmark/SUMMARY.json')], needs=('spe10_data',), minutes=0.3),
        Step('SPE10 count and spectrum, both placements', 'spe10_benchmark', [PY, '02_spectrum.py'],
             [J('SPECTRUM.json', 'spe10_benchmark/SPECTRUM.json', 1e-5)], needs=('spe10_data',), minutes=2),
        Step('SPE10 constants on the 33-point grid', 'spe10_benchmark', [PY, '03_constants.py'],
             [J('CONSTANTS.json', 'spe10_benchmark/CONSTANTS.json', 1e-8)], needs=('spe10_data',), minutes=10),
        Step('SPE10 certificates at C = 1, both placements', 'spe10_benchmark', [PY, '04_certificate.py'],
             [R('CERTIFICATE.jsonl', ['spe10_benchmark/CERTIFICATE.jsonl'], key='placement', rtol=1e-8)],
             needs=('spe10_data', 'cvxopt'), minutes=3),
        Step('SPE10 refined meshes: counts at r = 3 and 9 (geometry only)', 'spe10_benchmark', [PY, '07_large_counts.py'],
             [J('PREDICTION_LARGE.json', 'spe10_benchmark/PREDICTION_LARGE.json')], needs=('spe10_data',), minutes=1),
        Step('SPE10 refined meshes: Lanczos estimates at r = 1 and 3', 'spe10_benchmark',
             [PY, '08_large_gamma.py', '1', '3'],
             [R('LARGE.jsonl', ['spe10_benchmark/LARGE.jsonl'], key='r,placement,C', rtol=1e-6,
                ignore='ops|maxrss_GB|ritz_residual_rel|JH_resid_random|diff_dense|diff_superlu')], needs=('spe10_data',), minutes=2),
        Step('SPE10 at 1,025,603 unknowns: Lanczos estimate at C = 1', 'spe10_benchmark',
             [PY, '08_large_gamma.py', '9', '--C', '1'],
             [R('LARGE.jsonl', ['spe10_benchmark/LARGE.jsonl'], key='r,placement,C', rtol=1e-6,
                ignore='ops|maxrss_GB|ritz_residual_rel|JH_resid_random|diff_dense|diff_superlu')], needs=('spe10_data',), minutes=4),
        # last, because it rewrites PREDICTION.json (with a new creation time) in the copy
        Step('SPE10 layer screening and prediction (geometry only)', 'spe10_benchmark', [PY, '01_screen.py'],
             [J('SCREEN.json', 'spe10_benchmark/SCREEN.json'), J('PREDICTION.json', 'spe10_benchmark/PREDICTION.json')],
             needs=('spe10_data',), minutes=0.5),
    ],
}
DEFAULT = ['hashes', 'tables', 'quick']
SPE10_DATA = os.path.join('spe10_benchmark', 'data', 'spe_perm.dat')


def importable(mod):
    return subprocess.run([PY, '-c', f'import {mod}'], capture_output=True).returncode == 0


def norm(path):
    with open(path, 'rb') as f:
        return f.read().replace(b'\r\n', b'\n')


def check(step, c):
    here = os.path.join(TREE, step.cwd)
    kind, new = c[0], os.path.join(here, c[1])
    if not os.path.exists(new):
        return f'missing output {c[1]}'
    if kind == 'file':
        return None
    if kind == 'bytes':
        return None if norm(new) == norm(os.path.join(ROOT, c[2])) else f'{c[1]} differs from {c[2]}'
    if kind == 'json':
        ign = jsondiff.IGNORE + ('|^(' + c[5] + ')$' if c[5] else '')
        d = jsondiff.compare(new, os.path.join(ROOT, c[2]), rtol=c[3], atol=c[4], ignore=ign)
        return None if not d else f'{c[1]} vs {c[2]}: ' + '; '.join(d[:5])
    if kind == 'rows':
        extra = ['--ignore', jsondiff.IGNORE + '|^(' + c[5] + ')$'] if c[5] else []
        p = subprocess.run([PY, os.path.join(ROOT, 'tools', 'compare_rows.py'), new]
                           + [os.path.join(ROOT, s) for s in c[2]] + ['--key', c[3], '--rtol', str(c[4]),
                                                                       '--atol', str(c[6])] + extra,
                           capture_output=True, text=True)
        if p.returncode == 0:
            return None
        out = p.stdout.strip().splitlines() or [p.stderr.strip()[-300:]]
        return f'{c[1]}: ' + ' / '.join(out[:6])[:600]


def main():
    args = sys.argv[1:]
    if '--list' in args:
        for t, steps in TARGETS.items():
            print(f'{t}:')
            for s in steps:
                print(f'  {s.name}  [{s.cwd}]' + (f"  needs {', '.join(s.needs)}" if s.needs else '')
                      + f'  ~{s.minutes:g} min')
        return 0
    targets = [t for t in args if not t.startswith('-')] or DEFAULT
    if 'all' in targets:
        targets = list(TARGETS)
    unknown = [t for t in targets if t not in TARGETS]
    if unknown:
        sys.exit(f'unknown target(s): {unknown}; choose from {list(TARGETS)} or all')
    if os.path.exists(TREE):
        shutil.rmtree(TREE)
    shutil.copytree(ROOT, TREE, ignore=shutil.ignore_patterns('_reproduce', '.git', '__pycache__'))
    avail = {m: importable(m) for m in ('cvxopt', 'pyamg')}
    avail['spe10_data'] = os.path.exists(os.path.join(ROOT, SPE10_DATA))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    lines, failed = [], 0
    for t in targets:
        for s in TARGETS[t]:
            label = s.name
            missing = [m for m in s.needs if not avail.get(m, True)]
            if missing:
                why = [f'{SPE10_DATA} is absent (run spe10_benchmark/00_fetch_data.py)' if m == 'spe10_data'
                       else f'{m} cannot be imported here' for m in missing]
                lines.append(f'SKIP  {t:<12} {label}: {"; ".join(why)}')
                print(lines[-1], flush=True)
                continue
            if s.mkdir:
                os.makedirs(os.path.join(TREE, s.cwd, s.mkdir), exist_ok=True)
            t0 = time.time()
            p = subprocess.run(s.cmd, cwd=os.path.join(TREE, s.cwd), capture_output=True, text=True, env=env)
            dt = time.time() - t0
            log = os.path.join(WORK, 'logs', f'{t}_{len(lines):02d}.txt')
            os.makedirs(os.path.dirname(log), exist_ok=True)
            with open(log, 'w', encoding='utf-8') as f:
                f.write(' '.join(s.cmd) + '\n\n' + p.stdout + '\n[stderr]\n' + p.stderr)
            if p.returncode != 0:
                res, why = 'FAIL', f'exit code {p.returncode}; see {os.path.relpath(log, ROOT)}'
            else:
                errs = [e for e in (check(s, c) for c in s.checks) if e]
                res, why = ('OK', '') if not errs else ('DIFF', ' | '.join(errs))
            failed += res != 'OK'
            lines.append(f'{res:<5} {t:<12} {label} ({dt:.0f} s)' + (f': {why}' if why else ''))
            print(lines[-1], flush=True)
    with open(os.path.join(WORK, 'SUMMARY.txt'), 'w', encoding='utf-8') as f:
        f.write(f'python {sys.version.split()[0]} on {sys.platform}; targets {targets}\n' + '\n'.join(lines) + '\n')
    print(f'\n{sum(l.startswith("OK") for l in lines)} OK, {failed} failed or different, '
          f'{sum(l.startswith("SKIP") for l in lines)} skipped; details in _reproduce/')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
