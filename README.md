# hb-highcontrast-repair

Code and data for the paper

> K. K. Ranjan, *Hierarchical-basis splittings for non-aligned high-contrast coefficients: exact deficit count and
> contrast-monotone repair*, manuscript, 2026.

The paper studies the two-level hierarchical-basis (HB) splitting of piecewise-linear elements for a two-valued
coefficient of contrast C whose jumps are resolved only on the fine mesh. It proves how many directions of the
splitting fail as C grows, what a coarse map must do to repair them, and that the repaired constant of a class of maps
(among them the component-harmonic map J_H) is nonincreasing in C, so that one computation at C = 1 bounds it for every
C >= 1. This repository holds everything behind the paper's numbers:

- **Study A** (certified, registered): the 1,440 verified certificates of the polynomial construction, from the
  earlier release of this work, with the scripts that produce Table 2, Figures 2 and 3 and Supplementary Tables S2-S5.
- **Study B** (certified, registered): verified certificates of J_H at C = 1 on 270 registered cases, transferred to
  the exact pair, with the frozen protocol, pilot, records and the post-hoc enclosure re-check (Table 3). On 9 Dec a
  defect was found in the transfer's mean term for type-0 blocks (`enclose.py`, `enclose_rev1.py`); the corrected
  enclosure is `enclose_rev2.py`. Under `study_b/PROTOCOL_REGENERATE_STUDY_B_2026-12-09.md` all 270 cases were
  regenerated on Linux with certificate and corrected transfer on the same matrix (`study_b/regenerate_2026-12-09/`:
  270 PASS, matrix digests recorded, Table 3 unchanged); Table 3 is computed from these rows.
- **The structured-mesh study** (registered; it fails its criteria on dense random inclusions): Table 1.
- **The SPE10-derived test** (protocol and prediction hashed before the computations, certified): one layer of the SPE10
  reservoir model at two placements of the coarse grid, with the count, the constants and the C = 1 certificates
  (Figure 4, Table 6), and the same layer refined to 1,025,603 unknowns (counts and Lanczos estimates). The SPE10 data are downloaded by `spe10_benchmark/00_fetch_data.py`, not redistributed.
- **Exploratory computations**: the anchored-channel example (Figure 1) and two-level solver table (Table 4), the
  multilevel K-cycle with AMG, GenEO-type and Schwarz baselines and the
  contrast sweep (Table 5), and diagnostics quoted in the text.

`python reproduce.py` regenerates the tables and figures from the stored records, re-runs the quick computations, and
compares everything with the stored files (about two minutes).

## Contents

| folder | content |
|---|---|
| `pipeline/` | the registered pipeline in the layout its frozen code expects: meshes and masks (`coarse_meshes.py`, `ext/sa/`), the verified certifier (`ext/ir/cert/icc_cert.py`, with its test suite against an exact rational oracle), the input layer of the registered study (`ext/ir/confirm/`, `ext/ir/seed_audit/`) and the Study B code (`ext/ir/jh_c1_2026-11-30/`: `jh.py` builds J_H, `enclose.py` and `enclose_rev1.py` transfer a certificate to the exact pair, `cert_jh.py` is the registered runner) |
| `study_a/` | records of the 1,440-case study (`records/`), the manifest of its 90 registered masks, the analysis and figure scripts (`scripts/`) and their stored outputs (`expected/`) |
| `study_b/` | frozen protocol and pilot rule, SHA-256 lists, pilot, registered and re-check records, run logs, result reports, wrappers that run the frozen code, and `table_study_b.py` |
| `structured_confirmation/` | registered structured-mesh study: frozen protocol, code (`sc_lib.py`, `run_sc.py`, `hbcbs.py`), records, analysis, the component-size check of Theorem 6.8 (`lambda_check_v2.py`; `lambda_check.py` is the earlier version) |
| `example_solver/` | anchored-channel example and figure, two-level solver table, rounding-sensitivity and type-0 checks; folder `README.md` |
| `spe10_benchmark/` | SPE10-derived test of Section 10: frozen protocol, data download, screening, prediction, spectra, constants, certificates, Figure 4, Table 6; folder `README.md` |
| `seepage/` | seepage-inspired benchmark of earlier drafts, replaced in the paper by the SPE10-derived test: count, spectra, figure; folder `README.md` and `DESIGN.md` |
| `multilevel/` | recursive J_H hierarchy and K-cycle (`ml_jh.py`, `run_phase1.py`), `baselines/` (classical and smoothed-aggregation AMG, GenEO-type and two-level Schwarz; folder `README.md`), `sweep/` (Table 5) |
| `drift_diagnostic/` | diagnostics of the dense random family and of J_* (exploratory) |
| `route_a/` | the first exploration of the repairs on structured meshes (`hbcbs.py`, `run_families.py`) |
| `tools/` | `verify_hashes.py`, `check_equivalence.py`, `jsondiff.py`, `compare_rows.py`, `declared_changes.txt` |
| `reproduce.py` | runs and checks everything listed below |

Each study folder keeps the names under which the code was run, because the scripts locate each other by them.

## Installation

Python 3.13 (the runs used 3.13.15) and the pinned packages:

```
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

NumPy, SciPy and Matplotlib are enough for every table, every figure and the quick re-computations. CVXOPT (sparse
Cholesky through CHOLMOD) is needed only for the certificates, and PyAMG only for the AMG baselines and the sweep.
scikit-sparse is not used: `pipeline/ext/ir/jh_c1_2026-11-30/_shim/` holds stand-ins for `sksparse` and `resource` that
raise if called, so no result can depend on them.

## Checking the release

```
python reproduce.py                    # hashes, tables, quick     (about 2 min)
python reproduce.py certificates       # needs cvxopt             (about 12 min)
python reproduce.py baselines          # needs pyamg              (about 5 min)
python reproduce.py long               #                          (about 40 min)
python reproduce.py spe10              # needs the SPE10 data     (about 25 min)
python reproduce.py --list             # every step, with its folder and time
```

Each step runs in a fresh copy of the tree under `_reproduce/` and compares its output with the stored file: tables
written from the records must be identical (after line-ending normalisation); re-computed JSON and JSON-lines records
must agree to a relative 1e-9 to 1e-6 (depending on the step), with timings, dates and host fields skipped. Steps whose
optional package cannot be imported are skipped and say so. `_reproduce/SUMMARY.txt` lists the results. The GitHub
Actions workflow (`.github/workflows/reproduce.yml`) runs `hashes tables quick certificates baselines` on Linux with the
pinned packages at every push. The `spe10` target needs the SPE10 data file, which the release does not contain: run
`python spe10_benchmark/00_fetch_data.py` first (until then its steps are skipped, and `verify_hashes.py` reports the
data file as `EXTERNAL`).

## Tables and figures

Numbers refer to the submitted manuscript and its supplement. "From records" means the script reads stored records
only; the last column says how to re-run the underlying computation.

| paper | content | from records (run in the folder) | re-computation |
|---|---|---|---|
| Figure 1 | anchored channel, N = 8: mask, 1 - lambda_k(K) against C, constants of P, J_R, J_H, J_* | `example_solver/`: `make_fig_example_v2.py` | `example_channel.py`, `example_jstar.py` (seconds) |
| Figure 2 | count against contrast (development records) | `study_a/`: `scripts/make_figures.py inputs/L1_CHECK_2026-10-25.json inputs/IR1_SPECTRA_KR1.json records/carch records/t01 fig` | development runs of the earlier release |
| Figure 3 | level-0 mesh of the perforated square | `study_a/`: `scripts/make_domain_figure.py ../pipeline fig` | (geometry only) |
| Figure 4 | SPE10-derived test: sand mask and Z, 1 - lambda_k against C, constants and certified bound | `spe10_benchmark/`: `05_figure.py` (reads the data file for the mask) | `02_spectrum.py` (2 min), `03_constants.py` (10 min) |
| Figure 5 | refined meshes of the SPE10-derived test (schematic, no data) | `spe10_benchmark/`: `make_fig_refine.py fig_refine.pdf` | (geometry only) |
| Table 1 | registered structured study, worst constant of J_H by family and N | `structured_confirmation/`: `analyse_sc.py`, `table_mesh.py` | `run_sc.py registered OUT.jsonl --shard i/3`, i = 0, 1, 2 (about 25 min per shard) |
| Table 2 | Study A, largest certified bound per stratum and pair | `study_a/`: `scripts/paper_tables_rev1.py records/carch records/t01 OUT.json` | the frozen runner of the earlier release (Kaggle) |
| Table 3 | Study B, largest certified bound valid for all C >= 1 | `study_b/`: `table_study_b.py` | `run_certificate.py confirmation OUT.jsonl` (about 4 h on two cores), `run_recheck.py` |
| Table 4 | two-level solvers on four shapes, C = 1e8 and 1 | `example_solver/`: `make_table_solver.py` | `solver_table.py` (5 min), `pcg_kernel_sensitivity.py` |
| Table 5 | contrast sweep at N = 64 | `multilevel/sweep/`: `table_sweep.py` | `sweep.py OUT.json 64` (4 min, needs pyamg) |
| Table 6 | SPE10-derived test: counts, constants of J_H, certified bounds, and the rows at 1,025,603 unknowns | `spe10_benchmark/`: `05_figure.py` | `01_screen.py` (30 s), `04_certificate.py` (3 min, needs cvxopt), `07_large_counts.py` (1 min), `08_large_gamma.py 9 --C 1` (4 min) |
| Tables S2-S5 | Study A ladders, digests, cost and setup anatomy | `study_a/`: `scripts/paper_tables_rev1.py`, `scripts/cert_information_rev1.py records/carch`, `scripts/cert_information.py records/carch records/t01/CONFIRM_OUT_T01/CONFIRM_MANIFEST_confirmation.json`, `scripts/setup_ceiling_rev1.py records/t01` | earlier release |

Numbers in the text come from these records as well: the Study B pilot, transfer quantities and enclosure re-check
(`study_b/`, `STUDY_B_TABLE.json`); the component-size bound of Theorem 6.8 (`structured_confirmation/LAMBDA_CHECK_V2.json`, from
`lambda_check_v2.py`, which uses the patch of the revised theorem; `LAMBDA_CHECK.json` is the earlier check); the neck
and J_* diagnostics (`drift_diagnostic/`); the fill of the recursive hierarchy (`multilevel/PHASE1.jsonl`); the baseline
iteration counts and their repeat run (`multilevel/baselines/RESULTS_BASELINES.json`, `REPRO.json`); and the early
route-A values of the explicit repair (`route_a/results*.json`).

## Re-running the studies

**Study B** (needs cvxopt). From `study_b/`:

```
python run_certificate.py confirmation OUT.jsonl --pairs 1,2,3          # all 270 cases; resumable
python run_certificate.py confirmation OUT.jsonl --keys barriers|60165 --pairs 3   # one case
python run_recheck.py OUT_RECHECK.jsonl recheck_keysA.txt               # enclosure re-check (revision 1)
python run_regenerate.py REGEN_1.jsonl regen_keys_1.txt                 # regenerated study, shard 1 of 5
python ../tools/compare_rows.py OUT.jsonl REG_JH_C1_A.jsonl REG_JH_C1_B.jsonl
python rerun_pilot_sample.py OUT_PILOT.jsonl channels|44000|1           # pilot cases (estimates only)
```

`run_certificate.py` and `run_recheck.py` call the frozen scripts unchanged; the only thing the wrapper sets is the
location of the Study A manifest, whose SHA-256 the frozen runner checks. The registered run used two processes on one
15 GB machine (`keysA.txt`, `keysB.txt`); a pair-3 case takes about 3 min. The certifier's own test suite runs with
`python test_icc_cert.py local` in `pipeline/ext/ir/cert/` (about 9 min); its record from the Study B machine is
`study_b/ICC_TESTS_local.json`.

**Structured-mesh study**. From `structured_confirmation/`: `python run_sc.py registered OUT.jsonl --shard i/3` for
i = 0, 1, 2 (or `--N 8,16` for a subset), then `analyse_sc.py`, `table_mesh.py`, `lambda_check_v2.py` (geometry only; seconds).

**SPE10-derived test**: see `spe10_benchmark/README.md` (data download, then eight scripts; about 25 min in all, plus
the slow C = 1e8 estimate at a million unknowns).

**Exploratory computations**: the folder READMEs of `example_solver/`, `seepage/` and `multilevel/baselines/` list
their commands and run times. `multilevel/run_phase1.py OUT.jsonl --N 32,64` re-runs the K-cycle study (pure Python,
slow at N = 64); `drift_diagnostic/diag.py OUT.json`, `diag_f3.py` and `jstar_check.py [registered_only]` the diagnostics.

## Registered studies, frozen files and this release

Study B and the structured-mesh study were registered: their protocol and code were hashed (SHA-256) before any
registered case was computed, and the result files were hashed when the runs finished. The lists are kept as written
(`study_b/SHA256SUMS_*.txt`, `structured_confirmation/SHA256SUMS_*.txt`; the exploratory folders have their own
`SHA256SUMS.txt`). The SPE10-derived test was pre-specified in the same way (`spe10_benchmark/SHA256SUMS_FREEZE.txt`,
written before the data were opened, `SHA256SUMS_PREDICTION.txt` and `SHA256SUMS_RESULT.txt`), but it is one layer,
not a registered sample. `python tools/verify_hashes.py` checks every entry against this release.

The released files were copied from the working folders, except `spe10_benchmark/`, which was written and run in the
release tree itself and so has no entries in `EQUIVALENCE.txt`. A few were edited for release: personal paths and names of
tools used in the work were removed from comments, documents and records, and a few path lines were made relative.
`EQUIVALENCE.txt` lists every copied file with the SHA-256 of its original and of the released copy, and its status:

- byte-identical: most files, among them every registered record and every frozen source file of Study B and of the
  structured study except the certifier;
- differing from the original only in comments and docstrings, checked by comparing parse trees and token streams:
  the certifier `icc_cert.py` and a few other modules of the earlier release, which cleaned them this way;
- changed as declared in `tools/declared_changes.txt`, with the reason (see `RELEASE_NOTES.md`).

For the three frozen protocol documents and the three result reports, the opening sentence, which named the
addressees, was removed; nothing else changed. Their frozen digests therefore match the originals recorded in `EQUIVALENCE.txt`, not the released copies,
and `verify_hashes.py` reports them as `ORIGINAL`. The exact original documents are available from the author on
request. `tools/check_equivalence.py` reproduces `EQUIVALENCE.txt` from a tree of the originals.

Study A was run and archived earlier: code and data release OFW_NO v2.0.1, doi:10.5281/zenodo.24045984, with the exact
frozen originals of that study in doi:10.5281/zenodo.24046031. Its records, manifest, analysis scripts and outputs are
copied here unchanged so that this repository reproduces every table of the paper on its own.

## Platform

Study B, the structured study and the exploratory computations ran on Windows 11 (x86-64) with Python 3.13.15,
NumPy 2.5.5, SciPy 1.18.1 (OpenBLAS), CVXOPT 1.3.3, PyAMG 5.4.1 and Matplotlib 3.11.2; the SPE10-derived test ran on
Linux (x86-64) with Python 3.13.18 and the same packages. Every record row stores the versions it ran with. Study A ran on Kaggle (Linux) with NumPy 2.1.3 and CVXOPT 1.3.2. The scripts are deterministic
given the platform. On another BLAS or platform, iteration counts of ill-conditioned solves (C = 1e8) can move by a few
per cent and Lanczos estimates in their last digits (`example_solver/README.md` measures this); whether a certificate
succeeds, and the bound it certifies, can depend on the arithmetic of the host, while the soundness of each successful
certificate does not. Timings are from one machine and indicative only.

`.gitattributes` keeps every file byte-identical on checkout, so the SHA-256 lists verify on every platform.

## Licence

Code (`*.py`): MIT licence (`LICENSE`). Records, logs, generated tables and figures, and the documents of the studies:
Creative Commons Attribution 4.0 International (`LICENSE-DATA.md`).

## Citation

Please cite the paper and this release; `CITATION.cff` has the metadata, and the Zenodo record has the DOI of each
version.

v1.0.0: https://doi.org/10.5281/zenodo.25029493 (all versions: https://doi.org/10.5281/zenodo.25029492).
