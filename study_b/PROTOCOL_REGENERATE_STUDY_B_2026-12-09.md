# Study B regenerated: certificate and corrected transfer on the same matrix (protocol, 9 Dec 2026)

Frozen before any registered case is run under it; the SHA-256 of every file it names is in
`SHA256SUMS_REGENERATE_FREEZE_2026-12-09.txt`.

## Why

An independent review (9 Dec 2026) found two defects in the exact-pair transfer of Study B.

1. `mean_part_sq` (in `enclose.py`, used by the registered run, and in `enclose_rev1.py`, used by the 1 Dec
   re-check) took the `.indices` of a CSC matrix, which are row indices, as coarse-column numbers. It could therefore
   skip every column whose mean discrepancy on a type-0 block is nonzero, and understate the squared Frobenius bound
   on J_H - J-hat. Only the 34 registered cases with type-0 blocks (all barrier masks) enter this branch. In the
   review's check on rebuilt inputs, 23 of them were understated, by at most 5.14e-33, and adding the whole exact
   term back to the archived bounds left all 34 final binary64 bounds unchanged. The routine nevertheless did not
   deliver the bound it claims.
2. The 1 Dec re-check combined each case's stored certificate theta with a transfer computed on a rebuilt J-hat_H
   whose identity with the certified matrix was checked only by its nonzero count and one residual (recorded as
   booleans; a mismatch would still have given PASS). All 270 matched, but the pair is not identified uniquely.

## What is run

- **Cases:** all 270 registered cases of Study B (90 masks, pairs 1-3; the keys of `REG_JH_C1_A.jsonl` and
  `REG_JH_C1_B.jsonl`), in five fixed shards: `regen_keys_1.txt` (pairs 1-2, 180 cases) and `regen_keys_2.txt` to
  `regen_keys_5.txt` (pair 3, balanced by the registered run times). The 34 type-0 cases are spread over the shards.
- **Code:** `pipeline/ext/ir/jh_c1_2026-11-30/cert_jh_rev2.py` through `run_regenerate.py`. Per case, in one process
  and on the same in-memory matrices: rebuild A-hat, G-hat and J-hat_H as in the registered run (`jh.py`, unchanged);
  record the SHA-256 of their canonical CSR forms (`enclose_rev2.canonical_digest`); run the registered estimate and
  Rump certificate ladder (`icc_cert.certified_upper`, backend cvxopt/CHOLMOD, stored gate 0.899, unchanged); run the
  exact-pair enclosure of revision 2 (`enclose_rev2.py` = `enclose_rev1.py` with the corrected mean term: active
  columns from the CSC column pointers, exact rational sums of the binary64 entries, one rounding up); compute
  theta_exact by the transfer lemma; take the digest of J-hat_H again.
- **Platform:** GitHub Actions, `ubuntu-latest`, Python 3.13, the pinned `requirements.txt`, workflow
  `.github/workflows/regenerate-study-b.yml` (or any host where cvxopt imports; the host is recorded in each row).
  The registered run used Windows; the certificate's floating-point model is checked at run time on every host.
- **Before the shards:** `test_enclose_rev2.py` must pass (the review's two-row case, exact value 1/128;
  high-numbered coarse columns; 200 random cases against a dense exact reference; digest invariance).

## Criteria, fixed now

- A case **passes** iff theta_exact < 0.90 (the registered gate) and the digest of J-hat_H after the transfer equals
  the digest before the certificate.
- Every row is reported, whatever its status. A row with status `error` caused by the platform (out of memory, time
  limit, a failed import) may be re-run once with the same code and keys; the re-run is disclosed. No other re-run.
- **Outcome used in the paper:** Table 3 and the Study B numbers in the text are recomputed from these 270 rows
  (largest theta_exact per stratum and pair, rounded up to four decimals). Changes against the 1 Dec re-check are
  reported in full: per case, theta_exact and the mean term against the defective routine's value, and whether the
  rebuilt J-hat_H matched the registered nonzero count and residual (recorded for information; the certificate and
  the transfer of a row both refer to the matrix whose digest is in that row).
- If any case does not pass, Study B is reported with that case as not passing; nothing is re-sampled.

## Seen before this freeze (disclosed)

- The review's checker on this machine: 270 registered, 34 with type-0 blocks, 23 understated, largest shortfall
  5.135813185e-33 (barriers 60753, pair 3), all 34 final bounds unchanged by the add-back, worst 0.8459064191561506
  (barriers 60165, pair 3).
- A development smoke test of `cert_jh_rev2.py` with the dense LAPACK backend (cvxopt cannot be loaded on this
  machine) on two registered pair-1 cases, barriers 60041 (type-0) and channels 66000: both PASS, theta_exact
  0.73929785 and 0.61442644. These two runs are not part of the regenerated study.
