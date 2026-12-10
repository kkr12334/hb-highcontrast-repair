# Regenerated Study B and reproduce check on cloud Linux (9 Dec 2026)

Protocol: `study_b/PROTOCOL_REGENERATE_STUDY_B_2026-12-09.md` (unchanged). Run book: `RUN_IN_CLOUD.md`.
Nothing outside `results/` was changed in the copy that was run; the device folder received only the files in `results/`.

## Host

- Cloud Linux VM (Firecracker), `Linux vm 6.18.44-fc-v1422 #1 SMP PREEMPT_DYNAMIC x86_64 GNU/Linux`, glibc 2.39
- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 vCPU (1 socket, 4 cores, 1 thread per core)
- RAM: 15 GiB, no swap
- Not GitHub Actions: the protocol allows "any host where cvxopt imports"; each row records the host in `versions`.

## Software

- Python 3.13.18 (CPython) in a fresh venv; `pip install -r requirements.txt`:
  numpy 2.5.5, scipy 1.18.1, cvxopt 1.3.3 (`import cvxopt.cholmod` works), pyamg 5.4.1, matplotlib 3.11.2
- numpy/scipy BLAS: scipy-openblas 0.3.34 (DYNAMIC_ARCH, Haswell kernels). Thread settings left at their defaults.

## Checks before the runs

- `sha256sum -c SHA256SUMS_REGENERATE_FREEZE_2026-12-09.txt` in `study_b`: 18 x OK
- `test_enclose_rev2.py`: 8 x PASS, exit 0

## Shards (UTC)

Run from `study_b/` as `python run_regenerate.py ../results/REGEN_k.jsonl regen_keys_k.txt`, output to `regen_k.log`.

| Shard | Cases | Start | End |
|---|---|---|---|
| 1 (pairs 1-2) | 180 | 08:01:58 | 09:01:42 |
| 2 (pair 3) | 22 | 08:01:58 | 09:29:40 |
| 3 (pair 3) | 22 | 08:01:58 | 09:30:45 |
| 4 (pair 3) | 23 | 09:01:44 | 10:35:28 |
| 5 (pair 3) | 23 | 09:29:45 | 10:54:57 |

- Shards 1-3 ran in parallel; shard 4 started when shard 1 ended and shard 5 when shard 2 ended, so at most three
  shards ran at once. reproduce.py ran alongside shards 4 and 5 (09:30:45-10:20:35), so its step times and the
  shards' `seconds` fields are inflated by CPU sharing.
- Peak resident memory of one pair-3 process, sampled every 20 s: about 3.6 GB.
- 270 rows, 270 distinct keys, every key of the registered rows present, no `error` row. No re-run of any kind.
- Every row has the fields listed in RUN_IN_CLOUD.md; `backend` = cvxopt in all rows.

## Outcome

- 270 PASS, 0 NOT_PASS, 0 error. Largest theta_exact 0.8459064191561507 (barriers|60165|3|1); smallest 0.5527657310215209.
- J-hat_H digest after the transfer equals the digest before the certificate in all 270 rows.
- Rebuilt J-hat_H has the registered nonzero count in 270 rows and the registered residual (bit for bit) in 270 rows.
- All certified at the first rung; largest transfer cost theta_exact - certified_stored 7.85e-11; largest eta 3.17e-10;
  largest rho 9.16e-13.
- Type-0 cases: 34 (35 singular blocks). The defective rev-1 mean term was below the corrected one in 23 of them,
  largest shortfall 5.135813185e-33 (barriers|60753|3|1), as in the review.
- Against the 1 Dec re-check (theta_exact_rev1): 181 cases differ in the last bits, largest |difference| 8.9e-16
  (barriers|60028|2|1, upward), largest downward 5.6e-16; no case changes at four decimals rounded up.
- Table 3 recomputed from these rows (largest theta_exact per stratum and pair, rounded up to four decimals) is
  identical in all nine cells to the archived table (STUDY_B_TABLE.json). Details: `COMPARISON_TABLE3.md` and
  `COMPARISON_TABLE3.json` (written by a separate comparison script that is not part of the release).

## reproduce.py

`python reproduce.py hashes tables quick certificates baselines` (09:30:45-10:20:35): 33 OK, 5 DIFF, 0 failed, 0 skipped.
`REPRODUCE_SUMMARY.txt` is `_reproduce/SUMMARY.txt`; `reproduce_logs/` is `_reproduce/logs/`; `reproduce.log` is stdout.
All hashes, tables and certificates steps are OK. The five DIFFs, all against stored values computed on Windows:

1. Seepage spectra (earlier drafts, not in the paper): `environment/system` Linux vs Windows and diagnostic
   relative differences of order 1e-12.
2. Anchored channel example: log-log slopes of order 1e-7 (that is, zero) differ in the sixth digit.
3. Structured study at N = 8 and 16: 36 entries beyond rtol 1e-8, all of absolute size at most 1.3e-8
   (e.g. gamma2 of J_* at C = 1e8, 3.1e-9 vs 3.4e-9); no integer field differs.
4. Baselines at N = 32, seed 0, C = 1e8: GenEO coarse nonzeros 891 vs 890 and 1361 vs 1360 (F1), SA-AMG iterations
   865 vs 885 (F3q08), residuals and timings.
5. Contrast sweep at N = 64 (Table 5 data): iteration counts differ in 10 runs (new vs stored): SA-AMG F1 at
   C = 1e5 396 vs 395; SA-AMG F3q08 at C = 1e4, 1e5, 1e6, 1e8 219/422/638/1262 vs 215/419/645/1265; Schwarz F3q08 at
   C = 1e5 and 1e8 193 vs 194 and 370 vs 369; J_H K-cycle F4k8 at C = 3, 10, 30 17/15/14 vs 19/17/16. Table 5 (largest count over the ten contrasts) changes in two baseline cells: F3q08 SA-AMG
   1262 (stored 1265) and F3q08 Schwarz 370 (stored 369). The J_H K-cycle cells are unchanged (F4k8 maximum 20 at C = 1).

## Remarks

- The wrapper's recorded exit codes are not reliable (taken after a command substitution); completion of each shard
  was checked from its row count instead.
- `REGEN_k.jsonl` and `regen_k.log` were copied to the device as each shard finished; the final copies are the same files.
