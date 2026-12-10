# Example figure and solver table for Paper 2 (NLAA rewrite), 1 Dec 2026

**Status.** These are illustrative computations. They are **not** a registered study and **not** a
certificate. All arithmetic is dense binary64 (numpy 2.5.5 / scipy 1.18.1, OpenBLAS 0.3.34, Windows 11, Python 3.13.15).
Every number below is read from a JSON file in this folder; `summary.json` collects the derived ones
(ranges, maxima, mismatch lists). Nothing outside this folder was modified.

## What was computed

1. **Lead example** (`example_channel.py` → `example_channel.json`; `make_fig_example.py` → `fig_example.pdf`).
   The anchored inclined channel |y − 0.3 − 0.4x| < 0.04 at N = 8 (salvage shape; high set = fine triangles whose
   centroid is inside). On C = 10^(k/4), k = 0..32, it computes the 10 smallest μ_k = 1 − λ_k(K) of the standard split
   and γ̃²_C for P, J_R (Theorem R / explicit repair) and J_H (component-harmonic map).
2. **Solver table** (`solver_table.py` → `solver_table.json`; `make_table_solver.py` → `table_solver.tex`,
   `table_solver_gamma.tex`). The four salvage shapes at N = 8, 16, 24 and C = 10⁸ and C = 1. It records CG iterations to relative residual
   10⁻⁸ for (i) the standard HB additive two-level preconditioner, (ii) J_R, (iii) J_H (all with exact block solves, detail space W)
   and (iv) standard two-level Schwarz (P A_H⁻¹ Pᵀ + diag(A)⁻¹). For (i)–(iii) it also records γ̃² (cosine identity) and κ.
3. **Reproduction of the 27 Nov salvage tables** (`reproduce_salvage.py` → `reproduce_salvage.json`, stdout in `logs/`).
   It runs byte-identical copies of `thmR.py` and `compare_std.py`.
4. **Rounding sensitivity of the iteration counts** (`pcg_kernel_sensitivity.py` → `pcg_sensitivity.json`, `logs/iters_*.json`).
5. **Check of the type-0 branch of J_H** (`test_jh_type0.py` → `test_jh_type0.json`).
6. `summarize.py` → `summary.json`.

### Definitions used in the code (`hbtools.py`)

- **Mesh, assembly, P, E, PCG, preconditioner.** Taken from the salvage code. `salvage_copy/` holds byte-identical copies;
  their SHA-256 values equal `SHA256SUMS_2026-11-27.txt`. In this release an inert `sys.path` line naming a directory of
  the earlier environment was removed from each copy (see `RELEASE_NOTES.md`); Python searches the script's own folder first.
  PCG is salvage `pcg_iters`: x₀ = 0, stop at ‖r‖₂ ≤ 10⁻⁸‖b‖₂, at most 2000 iterations.
- **J_R.** Right-inverse form, as in routeA `hbcbs.repairs`:
  - the coarse hat at each z ∈ Z becomes the fine hat at z;
  - for each coarse-visible island, the column of its smallest-id coarse node becomes the island indicator minus the other coarse hats of the island.

  It has the same span as the salvage `thmR_space` columns, which replace that column by the bare indicator. Rank checks agree in all 12 cases.
- **J_H.** J_H = P − E·G_ww⁺·(EᵀGP), evaluated block by block over the components of detail vertices linked by high fine triangles:
  - a block with a coarse or Dirichlet neighbour uses a Cholesky solve;
  - a type-0 block uses a bordered (mean-zero) solve.

  Checks: against `numpy.linalg.pinv` of the whole G_ww, and the residual G_ww(J_H)_f + G_wc (relative to max|G|).
- **γ̃²_C(J).** γ̃²_C(J) = 1 − λ_min(S, JᵀAJ), with S the nodal Schur complement on the free coarse nodes. It is computed as
  1/λ_max(JᵀAJ, S), which is accurate for the tiny values at large C. The direct form eigh(S, JᵀAJ) is kept as a cross-check.
- **κ.** κ = (1+γ̃)/(1−γ̃). This is exact for an additive two-level direct-sum preconditioner with exact blocks. It is cross-checked
  by an independent symmetric generalized eigen solve of the preconditioned operator.
  - Largest relative difference at C = 10⁸: P 8.3·10⁻⁹, J_R 8.3·10⁻⁸, J_H 7.5·10⁻¹¹.
  - At C = 1: ≤ 7·10⁻¹⁵.

## How to rerun

From this folder, with `PY=python` (bash), in the environment of `requirements.txt`:

```
$PY reproduce_salvage.py        # ~1.5 min
$PY example_channel.py          # < 5 s
$PY make_fig_example.py
$PY solver_table.py             # ~4.5 min
$PY pcg_kernel_sensitivity.py   # ~5 min (5 subprocess runs; the Haswell one crashes, see below)
$PY test_jh_type0.py
$PY make_table_solver.py        # reads solver_table.json and pcg_sensitivity.json
$PY summarize.py
```

## Results, Task 1 (anchored channel, N = 8)

**Mesh and counts.**
- The salvage mesh and the routeA `hbcbs` mesh are the same: same fine triangles, same node numbering, same P (difference 0),
  same mask (the centroid test gives 38 high fine triangles on both). The assembled A agrees to a relative 2.2·10⁻¹⁶.
- The salvage mesh and assembly were used.
- Counts, identical with three codes (own, salvage `scaling.count`, routeA `hbcbs.repairs`): **|Z| = 8, n_f = 0, n_c = 0, d = 8**.
  There is one high component, and it is anchored.

**J_H.**
- One block (26 detail vertices), no type-0 block.
- Residual 7.1·10⁻¹⁷; difference from the full pinv 1.1·10⁻¹⁵.
- ‖J_HᵀGJ_H − p‖/max|G| = 6.1·10⁻¹⁶, i.e. g(J_H v) = p(v).
- It coincides with routeA's older J_H variant to 2.2·10⁻¹⁶. This is expected: the two differ only on type-0 components.

**Eigenvalue count at C = 10⁸.**
- #{μ_k < 10⁻³} = **8 = d**.
- μ_8 = 7.58·10⁻⁸ and μ_9 = 0.532, a ratio of 7.0·10⁶.
- C·μ_k = 2.631, 2.631, 4.579, 4.579, 4.666, 4.666, 7.575, 7.575. They come in near-degenerate pairs because the shape and mesh are
  point-symmetric about (½, ½). In panel (b), pairs (3,4) and (5,6) differ by 2% and overlap, so three accent lines are visible for eight eigenvalues.
- Log-log slopes over C ∈ [10⁴, 10⁸]:
  - k = 1..8: −0.99994 to −0.99998;
  - k = 9, 10: −1.2·10⁻⁷ and −1.3·10⁻⁷ (flat).
- The reversed and direct pencils agree to 8.7·10⁻⁹ (relative).

**γ̃²_C:**

| C | 1 | 10 | 10² | 10⁴ | 10⁸ |
|---|---|---|---|---|---|
| standard P | 0.4903 | 0.8006 | 0.9745 | 0.99974 | 1 − 2.63·10⁻⁸ |
| J_R | 0.7929 | 0.8591 | 0.9027 | 0.9099 | 0.9100 |
| J_H | 0.6219 | 0.4732 | 0.4725 | 0.4724 | 0.4724 |

**Monotonicity check.**
- γ̃²_C(J_H) is nonincreasing on the grid. In fact it is strictly decreasing: the largest increment is −6.2·10⁻¹¹. No violation.
- γ̃²_C(J_R) is **not** nonincreasing. It increases at every grid step: the smallest increment is +6.0·10⁻⁹ and the largest +0.020.
- By Theorem M, J_R therefore cannot satisfy g∘J = p.

**Figure.** `fig_example.pdf` is 6.5 × 2.15 in, STIX fonts embedded; `fig_example_preview.png` is a 300 dpi preview.
- (a) The mask (grey), the fine mesh (light), the coarse mesh (dark) and the 8 straddled nodes Z (accent).
- (b) 1 − λ_k(K) against C for k = 1..10: k ≤ 8 in the accent colour, k = 9, 10 in black, with a slope −1 guide.
- (c) γ̃²_C for P (accent), J_R (grey dashed) and J_H (black).

The accent colour marks the straddle defect throughout. Suggested caption note: the eight curves form four near-degenerate pairs (point symmetry).

## Results, Task 2

### Reproduction of the salvage numbers (`reproduce_salvage.json`)

| quantity | matches (of 12) |
|---|---|
| d, #small eigenvalues (HB and Schwarz) | 12 |
| (iv) Schwarz iterations, C = 10⁸ and C = 1 | 12 and 12 |
| (ii) Theorem R iterations | 11 |
| Theorem R κ and γ² (printed digits) | 12 |
| (i) standard HB iterations | 5 |
| κ of the standard split (printed digits) | 6 |
| 'aug' iterations (not in the new table) | 11 |

**Mismatches.**
- **Standard HB.** Six cases differ by 1–2 iterations. Floating bar N = 8 gives 203 here against 186 on 27 Nov.
- **Theorem R.** Floating bar N = 16 gives 42 here against 48.
- **aug.** Disc N = 8 gives 24 here against 22.

**Why.**
- The iteration counts of the ill-conditioned runs depend on rounding. On this machine, OpenBLAS kernels (default, 1 thread,
  Sandybridge, Prescott) and 10⁻¹² right-hand-side perturbations move them as follows:
  - standard split at C = 10⁸: up to 11.4%;
  - J_R at C = 10⁸: up to 14.3% (floating bar N = 16: 42–48);
  - Schwarz: up to 3.1%;
  - J_H: 0 (every count identical);
  - at C = 1: 0 for all methods.
- The salvage value lies inside this spread in every mismatched case but one:
  - floating bar N = 8: 184–205 here, salvage 186;
  - floating bar N = 16, Theorem R: 42–48 here, salvage 48;
  - the exception is channel N = 8: salvage 78, here 79–81.
- The 'aug' preconditioner was not part of the sensitivity runs.

**The salvage κ of the standard split is inaccurate.** It came from nonsymmetric `eigvals(B⁻¹A)`, which is inaccurate for eigenvalues of
size 10⁻⁸. Measured against the accurate values (identity, confirmed by the symmetric solve):
- the 27 Nov record deviates by up to 35%;
- a rerun of the same method here deviates by up to 145%;
- worst case, 5 discs N = 24: record 1.92·10⁸, rerun 3.47·10⁸, accurate 1.42·10⁸.

Only the order of magnitude of those salvage κ values should be used.

γ̃²(J_R) by the cosine identity agrees with the salvage κ-derived γ² to within 4.8·10⁻⁴ in all 12 cases (three printed digits).

### New table (`solver_table.json`, `table_solver.tex`)

| shape | N | d | P, C = 10⁸ | J_R, C = 10⁸ | J_H, C = 10⁸ | Schwarz, C = 10⁸ | P, C = 1 | J_R, C = 1 | J_H, C = 1 | Schwarz, C = 1 | γ̃² J_R, C = 10⁸ | γ̃² J_H, C = 10⁸ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| disc | 8 | 8 | 153 | 33 | 24 | 35 | 21 | 29 | 25 | 17 | 0.868 | 0.464 |
| | 16 | 16 | 272 | 45 | 22 | 39 | 21 | 40 | 28 | 18 | 0.948 | 0.493 |
| | 24 | 19 | 293 | 44 | 22 | 42 | 22 | 46 | 25 | 18 | 0.936 | 0.497 |
| channel | 8 | 8 | 80 | 27 | 24 | 31 | 21 | 24 | 24 | 18 | 0.910 | 0.472 |
| | 16 | 18 | 194 | 35 | 24 | 35 | 21 | 34 | 24 | 18 | 0.943 | 0.493 |
| | 24 | 20 | 190 | 45 | 22 | 34 | 22 | 36 | 25 | 18 | 0.947 | 0.497 |
| bar | 8 | 10 | 203 | 33 | 26 | 34 | 21 | 28 | 26 | 17 | 0.942 | 0.472 |
| | 16 | 14 | 262 | 43 | 22 | 39 | 21 | 38 | 28 | 18 | 0.971 | 0.493 |
| | 24 | 16 | 232 | 56 | 22 | 38 | 22 | 42 | 25 | 18 | 0.979 | 0.497 |
| 5 discs | 8 | 20 | 274 | 39 | 26 | 66 | 20 | 40 | 29 | 17 | 0.847 | 0.457 |
| | 16 | 29 | 326 | 53 | 24 | 51 | 21 | 57 | 29 | 18 | 0.916 | 0.487 |
| | 24 | 47 | 461 | 63 | 22 | 48 | 22 | 69 | 28 | 18 | 0.940 | 0.494 |

**Ranges over the 12 cases.**

| map | γ̃², C = 1 | γ̃², C = 10⁸ | κ, C = 1 | κ, C = 10⁸ |
|---|---|---|---|---|
| P | 0.490–0.499 | 1 − (2.6–3.8)·10⁻⁸ | 5.7–5.8 | 1.05·10⁸–1.53·10⁸ |
| J_R | 0.793–0.978 | 0.847–0.979 | 17–176 | 24–193 |
| J_H | 0.593–0.750 | 0.457–0.497 | 7.7–13.9 | 5.2–5.8 |

Schwarz κ at C = 10⁸ is 8.0–18.2, except 5 discs N = 8, where it is 2.9·10⁷. That case has one small eigenvalue, as the salvage
reported ("#small Std = 1"), and needs 66 iterations. At C = 1 the Schwarz κ is 4.0.

**Checks.**
- For all 12 cases at C = 10⁸: #{μ < 10⁻³} = #{eigenvalues of B⁻¹A below 10⁻⁴} = d. Both counts are 0 at C = 1.
- γ̃²_1(J_H) ≥ γ̃²_{10⁸}(J_H) in all 12 cases.
- J_R moves in different directions for different shapes:
  - γ̃²_1 > γ̃²_{10⁸} for the disc and the 5 discs (every N);
  - γ̃²_1 < γ̃²_{10⁸} for the channel and the bar.

  J_R is not covered by Theorem M.
- J_H residual ≤ 1.8·10⁻¹⁶; difference from the full pinv ≤ 7.3·10⁻¹⁵.
- None of the 12 cases has a type-0 block, so the type-0 branch is not exercised in the table.

**Type-0 check** (`test_jh_type0.json`). The masks are one middle red child (d = 2) and two middle children sharing a vertex (d = 3), at N = 8.
- Type-0 blocks of size 3 and 5 were found.
- The bordered solve equals the full pinv to 3.3·10⁻¹⁶.
- The block mean of J_H − P is ≤ 2.2·10⁻¹⁷, so the correction is mean-zero.
- g(J_H v) = p(v) to 6·10⁻¹⁸.
- #{μ < 10⁻³} = d.
- γ̃²_C(J_H) is nonincreasing up to rounding. The two-children curve has one increment of +4.3·10⁻¹³ on its flat tail, below the 10⁻¹² tolerance.

## Deviations, failures, caveats

- The salvage iteration counts are not reproduced exactly; see above. The paper's quoted triple for the N = 8 channel (78 / 27 / 31) is
  80 / 27 / 31 here, with a rounding spread for the standard split of 79–81. J_H needs 24.
- `OPENBLAS_CORETYPE=Haswell` crashes the process with an access violation (return code 3221225477). That setting is recorded and left out
  of the sensitivity statistics. `logs/iters_Haswell.json` is the partial output written before the crash; it is not used.
- In the new table J_R is in right-inverse form, with the same span as the salvage columns. Its iteration counts differ from the salvage-column
  form in two cases (33 vs 32 and 43 vs 42), within the rounding spread.
- The right-hand sides are numpy `default_rng(0)`, one per (shape, N) in the order of salvage `thmR.py` / `compare_std.py`. The same b is used at
  C = 1, as `compare_std.py` did. The salvage `pcg.py` table 2 used a different random sequence, so its C = 1 HB counts are not comparable one-to-one.
- The table snippets use the paper's macros `\JH` and `\gt` (defined in `latex_2026-12-01/main.tex`) and need `booktabs`. They compile without
  overfull boxes at 6.5 in text width.
- Two levels, H/h = 2, structured meshes, dense linear algebra (≤ 2209 unknowns), one right-hand side per case, and two contrasts in the table.
  No speed-up is claimed.

## Files

| file | content |
|---|---|
| `hbtools.py` | shared definitions (assembly copy, J_R, J_H, Schur, γ̃², κ) |
| `salvage_copy/` | byte-identical copies of salvage `disc.py`, `pcg.py`, `scaling.py`, `thmR.py`, `compare_std.py` |
| `hbcbs_copy/hbcbs.py` | byte-identical copy of routeA `hbcbs.py` (cross-check only) |
| `example_channel.py`, `example_channel.json` | Task 1 computation and data |
| `make_fig_example.py`, `fig_example.pdf`, `fig_example_preview.png` | figure |
| `solver_table.py`, `solver_table.json` | Task 2 computation and data |
| `make_table_solver.py`, `table_solver.tex`, `table_solver_gamma.tex` | LaTeX snippets |
| `reproduce_salvage.py`, `reproduce_salvage.json` | reproduction check |
| `pcg_kernel_sensitivity.py`, `pcg_sensitivity.json` | rounding sensitivity |
| `test_jh_type0.py`, `test_jh_type0.json` | type-0 branch check |
| `summarize.py`, `summary.json` | numbers quoted here |
| `logs/` | stdout of every run, `iters_*.json` per OpenBLAS setting |
| `SHA256SUMS.txt` | hashes of scripts, JSON, figures, tables, logs |
