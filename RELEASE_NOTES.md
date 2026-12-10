# Release notes

## v1.0.0

First release: the code and records of the paper *Hierarchical-basis splittings for non-aligned high-contrast
coefficients: exact deficit count and contrast-monotone repair*. Every file was copied from the working folders in
which the computations ran; `EQUIVALENCE.txt` gives, for each, the SHA-256 of the original and of the released copy.

### Included

- `pipeline/`: the modules of the registered pipeline that Study B imports (traced by running its entry points), in
  the folder layout the frozen code expects, and the two data files it reads (`ext/sa/SA1_T7B_TUNE_A1-2026-10-25.json`;
  the Study A manifest, `study_a/records/CONFIRM_MANIFEST_S.json`). Modules that the earlier release (OFW_NO v2.0.1)
  had cleaned of comments are taken from it; they are AST-equal to the originals.
- `study_a/`: the confirmation records C01-C15 and T01, the manifest, the analysis and figure scripts and their
  stored outputs, copied unchanged from OFW_NO v2.0.1 (doi:10.5281/zenodo.24045984), and the two development records
  that Figure 2 reads.
- `study_b/`: the pilot rule and registered protocol, every SHA-256 list, the pilot (98 rows including 18 recorded
  out-of-memory errors of the first pair-4 attempt), the 270 registered rows, the 270 re-check rows, the development
  smoke test, the certifier's test record, run logs and key files, and the pilot and result reports.
- `structured_confirmation/`, `example_solver/`, `seepage/`, `multilevel/`, `drift_diagnostic/`: the folders of the
  paper's new computations, complete, with their records, logs, figures and hash lists. `seepage/` holds the
  seepage-inspired benchmark of earlier drafts, which the SPE10-derived test replaced in the paper (7 Dec).
- `spe10_benchmark/` (7 Dec): the SPE10-derived test of Section 10, Figure 4 and Table 6. It was written and run in this
  tree, so it has no entries in `EQUIVALENCE.txt`: the protocol, the library and the screening script were hashed
  before the data file was opened (`SHA256SUMS_FREEZE.txt`), the prediction before any eigenvalue
  (`SHA256SUMS_PREDICTION.txt`), and the records when the runs finished (`SHA256SUMS_RESULT.txt`). Two departures from
  the first protocol are recorded in `DEVIATIONS.md`: the mask of Figure 4(a) is drawn from the data file, and
  `05_figure.py` was restyled after the runs to the fonts and colours of Figure 1, with Table 6 to four decimals (no
  number changed; the four changed files are declared in `EQUIVALENCE.txt`). The same layer refined to 1,025,603
  unknowns (steps 7 and 8) was frozen under its own protocol (`PROTOCOL_SPE10_LARGE.md`,
  `SHA256SUMS_LARGE_FREEZE.txt`) and run the same day: counts hashed before any eigenvalue
  (`SHA256SUMS_PREDICTION_LARGE.txt`), then Lanczos estimates of the constant of J_H with J_H applied implicitly
  (`LARGE.jsonl`, `SHA256SUMS_RESULT_LARGE.txt`). Table 6 gained two rows and Section 10 a paragraph from them;
  `05_figure.py`, `06_write_tex.py` and their outputs are declared in `EQUIVALENCE.txt` as well.
  `tools/verify_hashes.py` now reads hash lists written with two spaces (the `sha256sum` format) and reports the
  absent SPE10 data file as `EXTERNAL`; `reproduce.py` has a target `spe10`.
- `spe10_benchmark/make_fig_refine.py` (9 Dec): the schematic of Figure 5 (refined meshes; no data), byte-identical
  to the script that drew it for the manuscript.
- `structured_confirmation/lambda_check_v2.py` and `LAMBDA_CHECK_V2.json` (3 Dec): the component-size check redone
  with the patch of the revised Theorem 6.8 (the square of coarse cells is kept inside the domain, and its diameter is
  used). Geometry only, from the registered rows; the paper's component-size numbers come from it. The earlier
  `lambda_check.py` and `LAMBDA_CHECK.json` are kept unchanged, as listed in `SHA256SUMS_RESULT.txt`.
- `route_a/`: the scripts and results of the first exploration of the repairs (its reports are internal and left out;
  the paper states its findings).
- **Study B regenerated (9 Dec), written in this tree.** An independent review found that `mean_part_sq` in
  `enclose.py` (registered run) and `enclose_rev1.py` (1 Dec re-check) read the row indices of a CSC matrix as
  coarse-column numbers, so the mean term of type-0 blocks could be understated (34 cases have such blocks; 23 were
  understated, by at most 5.14e-33; adding the whole exact term back leaves all 34 final bounds unchanged). It also
  noted that the re-check combined stored certificates with a rebuilt matrix identified only by its nonzero count
  and one residual. New files: `pipeline/ext/ir/jh_c1_2026-11-30/enclose_rev2.py` (corrected mean term: active
  columns from the CSC column pointers, exact rational sums, one rounding up; `canonical_digest()` for matrices),
  `test_enclose_rev2.py` (the review's two-row case, high-numbered columns, 200 random cases, digest),
  `cert_jh_rev2.py` (certificate and corrected transfer on the same matrix, with the digests of A-hat, G-hat, P and
  J-hat_H), `study_b/run_regenerate.py`, the protocol `study_b/PROTOCOL_REGENERATE_STUDY_B_2026-12-09.md`, its
  shards `regen_keys_1.txt` to `regen_keys_5.txt` and freeze list `SHA256SUMS_REGENERATE_FREEZE_2026-12-09.txt`, and
  the workflow `.github/workflows/regenerate-study-b.yml`. `recheck_enclosure_rev1.py` now reports MISMATCH instead
  of PASS when the rebuilt matrix differs (declared change; no archived status changes).
  **Results** (`study_b/regenerate_2026-12-09/`, run on a cloud Linux VM with the pinned packages, not on GitHub
  Actions; host and times in `NOTES.md`; outputs listed in `SHA256SUMS_REGENERATE_RESULT_2026-12-09.txt`): 270 PASS,
  all at the first rung, digests unchanged through the transfer in every row, rebuilt J-hat_H equal to the registered
  nonzero count and residual in every row, worst theta_exact 0.8459064191561507 (barriers 60165, pair 3), largest
  change against the 1 Dec re-check 8.9e-16. `study_b/table_study_b.py` now computes Table 3 and the Study B summary
  from these rows (`STUDY_B_TABLE.json`); every cell is unchanged. The same folder holds the Linux run of
  `reproduce.py hashes tables quick certificates baselines` (33 OK, 5 differing steps), from which the field-specific
  tolerances in `reproduce.py` and the ignored host field `system` in `tools/jsondiff.py` were set (9 Dec).
  The first GitHub Actions run (10 Dec) rebuilt J-hat_H with a different set of tiny stored entries (nonzero
  counts 1-4% lower); estimates, certified bounds and theta_exact agreed to about 1e-15, and the 1 Dec re-check
  reported MISMATCH as intended. `reproduce.py` therefore compares the stored-matrix fields of the Study B steps
  (class `STORED_J`) only on the host that produced them.

New in this release (not part of any run): `reproduce.py`, `tools/`, `study_b/table_study_b.py`,
`study_b/run_certificate.py`, `study_b/run_recheck.py`, `study_b/rerun_pilot_sample.py`,
`structured_confirmation/table_mesh.py`, `multilevel/sweep/table_sweep.py`, and the tables they write
(`study_b/STUDY_B_TABLE.json`, `multilevel/sweep/SWEEP_TABLE.json`). The wrappers call the frozen scripts unchanged.

### Edited for release

Names of tools used in the work and personal paths were removed. Every change is listed in
`tools/declared_changes.txt` and checked by `tools/check_equivalence.py`:

- **Frozen documents.** `study_b/PILOT_FREEZE_JH_C1_2026-11-30.md`, `study_b/REGISTERED_PROTOCOL_JH_C1_2026-11-30.md`
  and `structured_confirmation/PROTOCOL_STRUCTURED_CONFIRMATION_2026-12-02.md` opened with a sentence naming the
  addressees of the document; that sentence was removed, and nothing else changed. Their frozen digests are those of
  the originals (`EQUIVALENCE.txt`, first hash column). The original documents are available from the author on
  request. The three result reports were edited the same way.
- **Hash list.** One entry of `study_b/SHA256SUMS_REGISTERED_FREEZE_2026-11-30.txt` named the Study A manifest by an
  absolute path on the author's machine; the path now starts at `Kaggle_results/`. The digest is unchanged.
- **Code.** `drift_diagnostic/diag.py`, `diag_f3.py` and `jstar_check.py` located the pipeline by absolute paths; they
  now use paths relative to the script. The four copies in `example_solver/salvage_copy/` each had a `sys.path` line
  naming a directory of an earlier environment, which did not exist where the runs were made; it was removed.
  In the certifier's test suite, one test function was renamed and its label reworded; the certifier is unchanged.
  None of these files belongs to a frozen code list.
- **Records and logs.** In `study_b/ICC_TESTS_local.json` the label of that test was reworded the same way. In
  `study_a/inputs/IR1_SPECTRA_KR1.json` the provenance keys named directories of an earlier environment; the prefix is
  now `<session>` (Figure 2 data are byte-identical before and after). In `multilevel/sweep/sweep64.log` the path of
  the local virtual environment in two warnings is now `<venv>`.
- **Regenerated.** `example_solver/reproduce_salvage.json` was regenerated by running `reproduce_salvage.py` in this
  tree, because it embedded the edited docstring and the hashes of the edited copies; every result in it is unchanged
  and its logs are byte-identical. `example_solver/summary.json`, which copies those hashes, was regenerated by
  `summarize.py`.
- **Notes.** The folder READMEs of `example_solver/`, `seepage/` and `multilevel/baselines/` gave a local interpreter
  path and three internal phrases; these were reworded.

### Not included

- Internal correspondence, reviews, handovers and audit notes. The draft transfer protocol that the registered Study B
  protocol cites (`CERT_JH_C1_PROTOCOL_DRAFT_2026-11-30.md`, section 3a) is internal; its transfer lemma is stated
  and proved in the paper.
- `spe10_benchmark/fig_spe10_preview.png`, the PNG preview of Figure 4 (withdrawn 9 Dec; `05_figure.py` writes it
  next to the released `fig_spe10.pdf`). Its digest stays in `SHA256SUMS_RESULT.txt`; `tools/verify_hashes.py`
  reports it as not released.
- The pair-4 bundle prepared for a cloud run of Study B. It was never run: pair 4 is not part of Study B (the paper
  explains why).
- The pilot version of `jh.py` (digest 34ab315a...). It was extended by the implicit application `jh.ImplicitJH` for
  the pilot's pair-4 re-run, and its new digest was appended to the pilot list before that re-run; the released file
  is that later version, which was also frozen for the registered run. `tools/verify_hashes.py` reports the earlier
  digest as `SUPERSEDED`.
- The full Study A pipeline (scan, runner, launchers, protocol documents), which is in OFW_NO v2.0.1 and its
  provenance archive (doi:10.5281/zenodo.24046031).
- The LaTeX sources of the paper.
- The SPE10 data file (`spe_perm.dat`, from `por_perm_case2a.zip` on the SPE comparative-solution page), whose terms
  of use are not stated. `spe10_benchmark/00_fetch_data.py` downloads it and checks its SHA-256.

### Verification of this release

On the original machine (Windows 11, Python 3.13.15, the versions of `requirements.txt`), `python reproduce.py`
passed every step of the targets `hashes`, `tables`, `quick` and `long`: all SHA-256 entries verify (as `OK`, as
`ORIGINAL` for the edited files, or as `SUPERSEDED` for the pilot `jh.py`); every table and figure data file written
from the records is identical to the stored one; and every re-computation agrees with its record (structured study at
N = 8, 16 and 32, pilot cases, two-level solver table, multilevel phase 1, diagnostics).

The targets `certificates` and `baselines` could not be run there at release time: the operating system's application
control had begun to block the compiled extensions of CVXOPT and PyAMG, in a fresh environment as well. They are run by
the GitHub Actions workflow on Linux. The Study B records themselves were produced with CVXOPT on that machine before
the block, and the AMG baseline records with PyAMG.

The SPE10-derived test ran on Linux (x86-64, Python 3.13.18, the versions of `requirements.txt`), where
`python reproduce.py spe10` then passed all five steps: the figure and table from the records, the spectra,
constants and certificates re-computed and equal to the records within the step tolerances, and the screening and
prediction unchanged. The certificate re-run took about 20 s per placement; the 82-92 s in `CERTIFICATE.jsonl` were
measured while other jobs shared the machine.
