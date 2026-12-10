# SPE10-derived test: fluvial channels (Section 10, Figures 4 and 5, Table 6)

One layer of the Upper Ness part of SPE10 Model 2 (Christie and Blunt, *Tenth SPE comparative solution project: a
comparison of upscaling techniques*, SPE Reserv. Eval. Eng. 4(4):308-317, 2001, doi:10.2118/72469-PA), thresholded to
a two-valued coefficient and meshed so that the sand/shale boundaries are resolved only on the fine mesh. On it the
benchmark tests the deficit count (Theorem 4.1, Lemma 4.3), the monotonicity of the repaired constant (Theorem 6.3),
J_* (Proposition 6.7), the component-size bound (Theorem 6.8) and the C = 1 certificate valid for every C >= 1
(Lemmas 8.1 and 8.2, Corollary 6.4), at two placements of the coarse grid over the same field.

## Data (not redistributed)

The SPE publishes the data set on its comparative-solution page (https://www.spe.org/web/csp/datasets/set02.htm)
without a stated licence, so this folder does not include it. Fetch it first:

```
python 00_fetch_data.py                              # downloads por_perm_case2a.zip from spe.org
python 00_fetch_data.py PATH/por_perm_case2a.zip     # or use a copy you downloaded yourself
```

The script extracts `spe_perm.dat` into `data/` (ignored by git) and checks its SHA-256,
`7e5d613bf44dabaec2ed2dd7ebe87e79515bb77ac071dad9d33823efc37c7914`. Every later step checks it again.

## Set-up

- Window of 58 x 218 cells of one layer (cells 20 ft x 10 ft): the domain (0, 1160) x (0, 2180) ft, with integer
  vertex coordinates. Each cell is cut along one diagonal into two right triangles (T_h); T_H is the mesh of 2 x 2
  cells, of which T_h is the red refinement (H = 2h).
- Prescribed pressure on y = 0 and y = 2180 ft, no-flow sides: 12,803 fine and 3,240 coarse unknowns.
- Coefficient C on the sand (cells with K_x >= tau), 1 on the shale.
- Placement A: SPE10 cells x 0-57, y 0-217 (0-based). Placement B: x 1-58, y 1-218, which moves the coarse grid by
  half a coarse cell over the same field.

## Order of work

1. `PROTOCOL_SPE10.md`, `spe10lib.py` and `01_screen.py` were written and hashed in `SHA256SUMS_FREEZE.txt`
   (7 Dec 2026, 08:55:03 UTC) before `spe_perm.dat` was opened. The list also pins the Study B code that the
   certificate uses unchanged (`../pipeline/ext/ir/jh_c1_2026-11-30/jh.py`, `enclose_rev1.py`,
   `../pipeline/ext/ir/cert/icc_cert.py`). The selection criteria use the thresholded field and the meshes (the
   counts of Lemma 4.3 on both placements), never an eigenvalue; they and their order are in protocol section 3.
   The times in the records are those the scripts wrote. The file times of the working directory where the runs
   were made, which are not part of this release, agree with them: the list was written at 08:55:03.6 UTC; the
   data archive, saved by the author from spe.org at 08:49 UTC and copied to that machine at 08:52:45 UTC, was first read
   at 08:55:09.9 UTC; `spe_perm.dat` was extracted at 08:55:15 UTC; `PREDICTION.json` and
   `SHA256SUMS_PREDICTION.txt` were written at 08:55:25 UTC.
2. `01_screen.py` (thresholded field and meshes, no eigenvalue) screened the 50 Upper Ness layers under the frozen threshold rules
   (`SCREEN.json`, all 200 candidates) and selected layer 46 at 100 mD. `PREDICTION.json` holds the counts of
   Lemma 4.3 for both placements; it was hashed with the data file in `SHA256SUMS_PREDICTION.txt` before any
   eigenvalue, constant or certificate was computed.
3. `02_spectrum.py`, `03_constants.py` and `04_certificate.py` ran on the selected layer; `05_figure.py` and
   `06_write_tex.py` made the figure, the table and the text of Section 10 from the records. Every step checks
   `PREDICTION.json` and `spe_perm.dat` against `SHA256SUMS_PREDICTION.txt` first.

`DEVIATIONS.md` lists the departures from the protocol: the mask of Figure 4(a) is drawn from the data file, and
Figure 4 and Table 6 were restyled after the runs (no number changed), and Table 6 gained the two r = 9 rows of the
refined runs (below), which have their own protocol. `SHA256SUMS_RESULT.txt` lists the records,
scripts and outputs as they were when the runs finished.

## Results

| placement | \|Z\| | n_f | n_c | d | type-0 | gt2_1(J_H) | gt2_1e8(J_H) | certified, all C >= 1 |
|---|---|---|---|---|---|---|---|---|
| A | 410 | 57 | 5 | 462 | 0 | 0.7905 | 0.4991 | < 0.7906 |
| B | 445 | 56 | 3 | 498 | 0 | 0.8060 | 0.4992 | < 0.8061 |

The estimates gt2 are truncated and the certified bounds rounded up, to four decimals.

- Count: dim X and dim Y equal the numerical nullities on both placements; at C = 1e8 exactly d values 1 - lambda_k
  lie below 1e-3, with log-log slopes in [-1.00000, -0.99988] between C = 1e6 and 1e8, and 1 - lambda_{d+1} levels
  off at 0.018 (A) and 0.027 (B). All checks of protocol section 4.1 pass (`SPECTRUM.json`).
- Constants: gt2_C(J_H) does not increase anywhere on the 33-point grid (largest step -5.3e-12 on A, -1.4e-9 on B);
  J_* gives 0.762 (A) and 0.771 (B) at C = 1 (`CONSTANTS.json`).
- Certificates: the Rump test succeeded at the first value tried on both placements; the stored matrices equal the
  exact forms (checked in rational arithmetic), so rho = 0, and eta <= 1.5e-10. The recorded 82-92 s per placement
  (`CERTIFICATE.jsonl`) were measured while other jobs shared the machine; a re-run took about 20 s.
- No type-0 component can occur: every fine cell has exactly one coarse vertex (protocol, section 3).

## About a million unknowns (steps 7 and 8)

The same layer, threshold and placements on refined meshes: every SPE10 cell is cut into r x r fine cells, with
H = 2h as before (`spe10big.py`; for r = 1 it reproduces `spe10lib` exactly). r = 9 gives 1,025,603 fine and 256,760
coarse unknowns; r is odd, so half of the cell boundaries stay off the coarse grid lines. `PROTOCOL_SPE10_LARGE.md`,
`spe10big.py`, `07_large_counts.py` and `08_large_gamma.py` were hashed (`SHA256SUMS_LARGE_FREEZE.txt`) before any
count or eigenvalue at r = 9; the counts were then hashed (`PREDICTION_LARGE.json`, `SHA256SUMS_PREDICTION_LARGE.txt`)
before any eigenvalue. In the working directory, `SHA256SUMS_LARGE_FREEZE.txt` was written at 10:52:46 UTC and
`PREDICTION_LARGE.json` (its `created` value, 10:52:47, is set after the r = 1 reproduction check) was closed at
10:52:51 UTC. r = 1 and r = 3 had been run in a scratch copy before that freeze (protocol section 5); nothing at r = 9.

| r | placement | fine unknowns | \|Z\| | n_f = n_c | d | largest G_ww block | gt2_1(J_H), Lanczos |
|---|---|---|---|---|---|---|---|
| 3 | A | 114,275 | 2,322 | 57 | 2,322 | 9,988 | 0.6944 |
| 3 | B | 114,275 | 2,477 | 56 | 2,477 | 9,819 | 0.6954 |
| 9 | A | 1,025,603 | 7,536 | 57 | 7,536 | 83,572 | 0.6544 |
| 9 | B | 1,025,603 | 7,943 | 56 | 7,943 | 82,305 | 0.6554 |

gt2_C(J_H) = 1 - 1/mu with mu = lambda_max(J_H^T A_C J_H, S_C) from `eigsh`, J_H applied implicitly by the frozen
`jh.ImplicitJH` and S_C through CHOLMOD factors (`spe10big.gamma2_lanczos`, the pencil of the frozen
`jh.gamma2_implicit`). These are binary64 estimates (a Lanczos value lies below the largest eigenvalue), not
certificates; as in Table 6 they are truncated to four decimals. Checks: at r = 1 they equal the dense values of
`CONSTANTS.json` (to 1e-15 at C=1); at r = 3 they equal the SuperLU route of `jh.gamma2_implicit`. At r = 9 each run
at C=1 took under 2 min and 2.1 GB. At C=1e8, gt2(J_H) = 0.49999 on both placements (r = 9), after 3,000-4,000
applications of the operator (24 and 31 min), because the top of the spectrum is clustered near mu = 2 there. d at
r>=3 comes from the meshes (Lemma 4.3) and is not checked against eigenvalues. The r = 9 rows of Table 6 and the
paragraph "About a million unknowns" of Section 10 report these runs.

## Files

| file | content |
|---|---|
| `00_fetch_data.py` | downloads and checks the data |
| `PROTOCOL_SPE10.md`, `SHA256SUMS_FREEZE.txt` | frozen protocol and the digests written before the data were opened |
| `spe10lib.py` | data reader, window, threshold, mesh, exact rational assembly, counts of Lemma 4.3, Theorem 6.8 quantities (frozen) |
| `01_screen.py` | layer and threshold selection from the thresholded field and the meshes, no eigenvalue (frozen) -> `SCREEN.json`, `PREDICTION.json`, `SHA256SUMS_PREDICTION.txt` |
| `spe10_setup.py` | shared set-up of steps 2-5 (prediction check, matrices, J_H through the frozen `jh.build_JH`) |
| `02_spectrum.py` | nullities, pencil spectra at C = 1e0..1e8, the checks of protocol 4.1 -> `SPECTRUM.json` |
| `03_constants.py` | gamma2_C(P), gt2_C(J_H) on the 33-point grid, monotonicity, J_*, Theorem 6.8 diagnostic -> `CONSTANTS.json` |
| `04_certificate.py` | C = 1 certificate with the Study B code and the exactness checks -> `CERTIFICATE.jsonl` |
| `05_figure.py` | Figure 4 (`fig_spe10.pdf`, `fig_spe10_preview.png`), Table 6 (`table_spe10.tex`), `SUMMARY.json` |
| `06_write_tex.py` | the text of Section 10 with every number read from the records -> `sec_spe10_draft.tex`; the paper's Section 10 was then edited by hand (wording, four decimals) |
| `PROTOCOL_SPE10_LARGE.md`, `SHA256SUMS_LARGE_FREEZE.txt` | protocol of the refined runs and the digests written before them |
| `spe10big.py` | refined meshes (r x r cells per SPE10 cell) and the Lanczos estimate |
| `07_large_counts.py` | counts on the refined meshes and the sand mask, no eigenvalue -> `PREDICTION_LARGE.json`, `SHA256SUMS_PREDICTION_LARGE.txt` |
| `08_large_gamma.py` | gt2_C(J_H) at C = 1 and 1e8 by Lanczos, r = 1, 3, 9 -> `LARGE.jsonl` |
| `SHA256SUMS_RESULT_LARGE.txt` | digests of `LARGE.jsonl` and the logs of steps 7 and 8 when those runs finished |
| `logs/` | console output of steps 1-4, 7 and 8 |
| `DEVIATIONS.md`, `SHA256SUMS_RESULT.txt` | departures from the protocol; digests of the finished records |

## Re-running

From this folder, after `00_fetch_data.py`:

```
python 01_screen.py         # about 30 s
python 02_spectrum.py       # about 2 min
python 03_constants.py      # about 8 min
python 04_certificate.py    # about 3 min, needs cvxopt; appends to CERTIFICATE.jsonl
python 05_figure.py
python 06_write_tex.py
python 07_large_counts.py            # about 1 min
python 08_large_gamma.py 1 3         # about 2 min; appends to LARGE.jsonl
python 08_large_gamma.py 9 --C 1     # about 4 min, 2.1 GB
python 08_large_gamma.py 9 --C 1e8   # about 1 h: the top of the spectrum is clustered at C = 1e8
```

`05_figure.py` and `06_write_tex.py` add the r = 9 rows and the paragraph on them when `LARGE.jsonl` exists.

`01_screen.py` rewrites `PREDICTION.json` and its hash list, with a new creation time; the counts are unchanged.
From the release root, `python reproduce.py spe10` runs all of these in a copy of the tree and compares the results
with the stored records. The runs were made on Linux x86-64 (4 cores, 15 GB) with Python 3.13.18 and the packages
pinned in `../requirements.txt`; times are from that machine.
