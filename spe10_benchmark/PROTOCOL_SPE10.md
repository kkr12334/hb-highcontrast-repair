# SPE10 Upper Ness benchmark: frozen protocol (7 Dec 2026)

This file, `spe10lib.py` and `01_screen.py` were written and hashed (`SHA256SUMS_FREEZE.txt`) before the
permeability file was opened. The selection below uses geometry and mesh topology only. The pre-spectral prediction
(`PREDICTION.json`) is hashed before any eigenvalue, CBS constant or certificate is computed.

## 1. Data

SPE10 Model 2 (Christie and Blunt, SPE Reserv. Eval. Eng. 4(4):308-317, 2001), file `spe_perm.dat` from
`por_perm_case2a.zip` (the corrected set on the SPE comparative-solution page). The release does not redistribute it;
`00_fetch_data.py` (or the user) places it in `data/`. SHA-256 of the zip and of `spe_perm.dat` are recorded.
Layout: K_x, K_y, K_z, each 60 x 220 x 85 values, x fastest, then y, then z. The benchmark uses K_x (mD); whether
K_x = K_y is recorded. Upper Ness: layers 36-85 (1-indexed).

## 2. Domain, mesh, boundary conditions, placements

- Window of 58 x 218 cells of one layer, cell size 20 ft x 10 ft: domain [0, 1160] x [0, 2180] ft. Fine node (i, j)
  at (20 i, 10 j), integer coordinates. Each cell is split along its (i, j)-(i+1, j+1) diagonal into two right
  (non-obtuse) triangles: T_h. T_H: 29 x 109 cells of 2 x 2 fine cells, same diagonal; T_h is its red refinement.
- Gamma_D: y = 0 and y = 2180 ft (prescribed pressure); x = 0 and x = 1160 ft are no-flow. Free nodes:
  59 x 217 = 12,803 fine, 30 x 108 = 3,240 coarse.
- Placement A: SPE10 cells x 0..57, y 0..217 (0-based). Placement B: x 1..58, y 1..218, i.e. the coarse grid
  shifted by half a coarse cell relative to the field.
- Two-valued coefficient: Omega_hi = {cells with K_x >= tau} (sand), coefficient C; Omega_lo the rest (shale),
  coefficient 1. Both triangles of a cell share its value.
- All vertex coordinates are integers and every element stiffness entry is a dyadic rational, so the stored binary64
  matrices are expected to equal the exact forms, and the exact Galerkin coarse forms P^T M P to equal the exact
  geometric coarse P1 forms. Both identities are checked in exact rational arithmetic (step 4) and reported.

## 3. Threshold rule and layer selection (geometry only)

Candidates are taken in this frozen order: rule 100 mD for layers 36..85, then 200 mD, then 500 mD, then P80 (the
80th percentile of the layer's Placement-A window, numpy default interpolation). For each candidate the counts of
Lemma 4.3 are computed on both placements with the same tau. Criteria, on Placement A unless stated:

- C1 (localised sand channels touching Gamma_D): at least one anchored fine high component; high-cell fraction
  <= 0.5; largest block of G_ww <= 0.5 of the free detail nodes (no domain-spanning background block).
- C2 (straddled nodes, placement effect): |Z_A| >= 20; |Z_A| != |Z_B|; |d_A - d_B| >= max(2, 0.05 max(d_A, d_B)).
- C3 (floating coarse-visible components): tier 1: n_f != n_c (so d != |Z|); tier 2: n_f + n_c >= 1.
- The requested fourth condition (a type-0 sand body) is dropped: it cannot hold. Every fine cell has exactly one
  vertex with two even indices, a coarse node (checked in `Mesh._check`), and both triangles of a high cell are high,
  so every fine high component contains a coarse node and no type-0 component exists for any layer or threshold.
  n_type0 is still computed and reported (expected 0). The third branch of Definition 6.2 is exercised in Study B.

Selection: the first candidate in the frozen order that passes C1, C2 and C3 tier 1; if none, the first that passes
C1, C2 and C3 tier 2; if none, stop and report. `PREDICTION.json` records, for A and B: layer, rule, tau, |Z|, n_f,
n_c, d, n_type0, dim X, dim Y, m, Lambda and the list Z. Theorem 6.8 quantities as in `spe10lib.lambda_m`.

## 4. Computations on the selected layer (both placements)

1. Count and spectrum. Combinatorial dim X and dim Y against the numerical nullities of p = J_H^T G J_H (= the
   Schur complement of G) and G_H = P^T G P (dense eigenvalues; nullity = eigenvalues below 1e-9 lambda_max; the gap
   is reported). For C in {1e0, 1e1, ..., 1e8}: all eigenvalues mu_k of the pencil (S_C, A_H,C), S_C the Schur
   complement of A_C onto the coarse nodes, A_H,C = P^T A_C P (dense generalized eigh); report the d + 5 smallest
   with normwise backward errors ||S x - mu A x|| / ((||S|| + |mu| ||A||) ||x||), required < 1e-12.
   Checks: (i) for k <= d, the log-log slope of mu_k between C = 1e6 and 1e8 is within 0.01 of -1, and C mu_k varies
   by at most 1e-3 (relative) over C in {1e6, 1e7, 1e8}; (ii) mu_{d+1} at C = 1e8 is >= 1e-2 and changes by at most
   1e-2 (relative) between 1e6 and 1e8; (iii) exactly d values mu_k lie below 1e-3 at C = 1e8.
2. Constants. gamma^2_C(P) and gt^2_C(J_H) on the 33-point grid C = 10^(8 i/32), i = 0..32 (dense, cosine
   identity), J_H from the frozen `jh.build_JH`; monotonicity check gt^2_{C_{i+1}} <= gt^2_{C_i} + 1e-12 at every
   step; hypothesis residual max |G_ww (J_H)_f + G_wc| (absolute and relative to max |G|). J_* (Proposition 6.7)
   at C = 1 and 1e8. Theorem 6.8 diagnostic (1 - gt^2_1(J_H)) (1 + m Lambda).
3. Certificate at C = 1 with the Study B code unchanged: `jh.build_JH`, `jh.gamma2` (dense estimate),
   `icc_cert.certified_upper` (CHOLMOD via CVXOPT, stored gate 0.899), and the corrected enclosure `enclose_rev1`
   (rho_bound, delta_bound, mean_part_sq, gershgorin_up, transfer) with exact rational A_1 and G assembled from the
   integer coordinates. Logged: estimate, theta_stored, rho, eta, theta_exact, nnz(J-hat_H), times. The Study B
   label PASS means theta_exact < 0.90; theta_exact is reported either way. Fallback (only if a full-window case
   exceeds the memory of the machine or 15 min): the same layer and tau on the 58 x 110 half-length window (y cells
   0..109 for A, 1..110 for B), stated explicitly.
4. Exactness checks (exact rational arithmetic): stored A_1, G, A_lo equal the exact forms entrywise; exact
   P^T M P equals the exact geometric coarse assembly, for M = A_1 and M = G.
5. Figure 4 and a two-row summary table (A, B) from the stored JSON files only.

Any departure from this protocol is recorded in `DEVIATIONS.md` with its reason.
