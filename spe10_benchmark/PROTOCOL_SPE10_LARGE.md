# SPE10 benchmark at about one million unknowns: protocol (7 Dec 2026)

Addendum to `PROTOCOL_SPE10.md`. This file, `spe10big.py`, `07_large_counts.py` and `08_large_gamma.py` are hashed
(`SHA256SUMS_LARGE_FREEZE.txt`) before any count or eigenvalue at r = 9 is computed.

## 1. What is fixed

- Field, layer, threshold and placements of the benchmark: layer 46, tau = 100 mD, Placements A and B
  (`PREDICTION.json`, unchanged).
- Refinement: every SPE10 cell of the 58 x 218 window is cut into r x r fine cells; T_H has cells of 2 x 2 fine cells
  (H = 2h); same diagonal, same Gamma_D (the ends y = 0 and y = 2180 ft), coarse-first ordering (`spe10big.Mesh`).
  r = 9 is the large case: 1,025,603 free fine nodes and 256,760 free coarse nodes. r is odd so that the SPE10 cell
  boundaries at odd multiples of r lie off the coarse grid lines (for even r every jump is aligned and d = 0).
  r = 3 (114,275 fine unknowns) is an intermediate case, and r = 1 must reproduce the stored 13k results.
- The coefficient is C on the fine triangles of SPE10 cells with K_x >= tau and 1 elsewhere.

## 2. Counts (geometry only)

`07_large_counts.py` checks that `spe10big.Mesh(1)` reproduces `spe10lib.Mesh` (nodes, triangles, ordering, coarse
triangles, P, stiffness, high mask, the counts of `PREDICTION.json` and the G_ww blocks) and then computes, with the
frozen `spe10lib.counts` and `spe10lib.detail_blocks`, the counts of Lemma 4.3 (|Z|, n_f, n_c, d, type-0, dim X,
dim Y) and the G_ww block sizes for r = 3 and r = 9, both placements. They are written to `PREDICTION_LARGE.json` and
hashed (`SHA256SUMS_PREDICTION_LARGE.txt`) before step 3. At this size d is not checked against eigenvalues: it is
given by Lemma 4.3, whose spectral check is the 13k case.

## 3. Constant of J_H (estimate, not a certificate)

`08_large_gamma.py`: for r = 1, 3, 9 and both placements, gt^2_C(J_H) at C = 1 (the worst case over all C >= 1 by
Theorem 6.3) and at C = 1e8, by Lanczos: mu = lambda_max(J_H^T A_C J_H, S_C) with `scipy.sparse.linalg.eigsh`
(which = 'LA', tol = 1e-10 at C = 1 and 1e-8 at C = 1e8), S_C applied through CHOLMOD factors of A_C and of its detail block, S_C^{-1} as the
coarse block of A_C^{-1}, and J_H applied implicitly by the frozen `jh.ImplicitJH` (block factors of G_ww). This is
the pencil of the frozen `jh.gamma2_implicit`, with CHOLMOD in place of SuperLU for memory. gt^2 = 1 - 1/mu. Recorded:
gt^2, mu, the relative residual of the Ritz pair, operator counts, times, memory.
Checks: (a) at r = 1 the estimates agree with the dense values of `CONSTANTS.json` to 1e-9 at C = 1 and to 1e-7 at
C = 1e8; (b) at r = 3, C = 1, they agree with the frozen `jh.gamma2_implicit` (SuperLU) to 1e-9; (c) at C = 1 the
relative Ritz residual is below 1e-8. At C = 1e8 the top of the spectrum is clustered near mu = 2 and the residual
(about 1e-7 to 1e-6 in the development runs) is reported, not required. The runs at C = 1 come first; C = 1e8 at
r = 9 may be run separately.
A Lanczos value is a lower estimate of the largest eigenvalue, so gt^2 is estimated from below; it is not certified.
A certificate at r = 9 would need the explicit J_H, whose blocks are dense (Section 11 of the paper), and is not
attempted.

## 4. Reporting

Records: `LARGE.jsonl` (one row per r, placement and C). The paper reports r = 9 (both placements) beside the
certified r = 1 case, and states that the r = 9 values are binary64 estimates and that d at r = 9 comes from the
meshes. r = 3 is reported in the records. Nothing is selected on the basis of the results.

## 5. Development runs before this freeze

To size the computation and test the scripts, they were run in a scratch copy for r = 1 and r = 3 (both
placements, C = 1 and 1e8): r = 1 reproduced the dense values (to 1e-15 at C = 1, 4e-11 at C = 1e8); r = 3 gave
|Z| = 2322 and 2477, n_f = n_c = 57 and 56, so d = |Z|; gt^2_1(J_H) = 0.6944 (A) and 0.6954 (B), equal by the CHOLMOD
and the SuperLU route; gt^2_1e8(J_H) = 0.4999 on both, after about 780 Lanczos steps (33 s). Nothing at r = 9 was
computed before the freeze.
