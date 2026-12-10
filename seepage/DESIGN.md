# DESIGN — seepage-inspired benchmark (Paper 2, NLAA rewrite)

Written 1 Dec 2026, **before** any spectrum was computed. Nothing below was tuned on eigenvalues.
This is a *seepage-inspired benchmark*: a dimensionless cross-section with a two-valued
coefficient. It is not a calibrated seepage model, and it is not part of the frozen 1,440-case
study or of the registered masks.

## 1. Domain and mesh pair

- Domain: rectangle Omega = [0, 2] x [0, 1] (width 2, height 1), dimensionless.
- Coarse mesh T_H: 20 x 10 squares, H = 0.1, each square split along its
  lower-left-to-upper-right diagonal ("/"), i.e. triangles (i,j)(i+1,j)(i+1,j+1) and
  (i,j)(i+1,j+1)(i,j+1). 231 coarse nodes.
- Fine mesh T_h: red refinement (H = 2h), which on this structured mesh is the 40 x 20
  "/"-mesh with h = 0.05. 861 fine nodes, 1,600 fine triangles.
- Fine node (i, j), i = 0..40, j = 0..20, sits at (x, y) = (0.05 i, 0.05 j). Coarse nodes are the
  fine nodes with i and j both even. Fine cell (a, b) is [0.05a, 0.05(a+1)] x [0.05b, 0.05(b+1)].
- The grid 20 x 10 (instead of the suggested 16 x 8) is chosen so that the ends of the
  prescribed-head segments, x = 0.6 and x = 1.4, are coarse nodes exactly.

## 2. Boundary representation

- Gamma_D (prescribed head): the top edge y = 1 for x in [0, 0.6] (upstream bed under the
  reservoir) and for x in [1.4, 2.0] (downstream bed). Both are unions of coarse edges; their
  endpoints (0.6, 1) and (1.4, 1) are coarse nodes. Fine nodes on Gamma_D: (i, 20) with i <= 12 or
  i >= 28 (26 nodes, 14 of them coarse). They are not unknowns.
- No-flow (natural Neumann): the bottom y = 0, the sides x = 0 and x = 2, and the middle of the
  top, 0.6 < x < 1.4 (the impervious base of the structure). Nodes there are unknowns.
- Free nodes: 835 fine, of which 217 coarse and 618 detail.
- The prescribed head values (e.g. 1 upstream, 0 downstream) do not enter any quantity here:
  all quantities are defined on the homogeneous space (Dirichlet nodes eliminated).

## 3. Coefficient (two values, constant on fine triangles)

Physical picture: soil and sand have conductivity 1; the cutoff wall and the clay have 1/C.
After scaling by C, k = C on Omega_hi and k = 1 on Omega_lo, so
a_C = a_lo + C g, with a_lo, g the unit-coefficient energies on Omega_lo, Omega_hi.
Omega_hi is the *complement* of the two low features (plus the sand lens): the low cutoff is
counted through its high complement, as in the "barriers" family of the paper.

Every feature is a union of whole fine cells or fine triangles, so membership is exact.

| Feature | Fine cells / triangles | Region | k (physical) | Role |
|---|---|---|---|---|
| Soil (background) | all others | rest of Omega | 1 (high) | anchored high component (touches Gamma_D) |
| Cutoff wall (sheet pile) | cells a in {19, 20}, b in {9..19} | x in [0.95, 1.05], y in [0.45, 1.0] | 1/C (low) | hangs from the impervious base at mid-span; depth 0.55. Its left, right and bottom edges are fine lines inside coarse triangles (non-aligned), and the coarse node line x = 1.0 runs inside it: straddled nodes Z. Partially penetrating, so flow passes under it. |
| Clay lens | cells a in {27..32}, b in {3..6} | x in [1.35, 1.65], y in [0.15, 0.35] | 1/C (low) | under the downstream bed; all four edges non-aligned; hosts the sand lens; its interior coarse nodes are straddled. |
| Sand lens | the single fine triangle (1.50,0.25)(1.55,0.25)(1.55,0.30) = lower-right-type triangle T1 of fine cell (30, 5) | inside the clay | 1 (high) | type-0 component: a high component with no coarse node and no Gamma_D vertex. |

Why the sand lens is one triangle: in a red refinement, the only fine triangles without a coarse
vertex are the central triangles of the coarse triangles, and two central triangles never share
an edge. A type-0 component therefore consists of central triangles only; we take one, the
central triangle of the coarse triangle (1.5,0.2)(1.6,0.3)(1.5,0.3). All three of its vertices,
(30,5), (31,5), (31,6), are interior to the clay (every fine triangle around them, other than the
lens itself, is clay), so it is vertex-separated from the soil.

## 4. Counts (definitions used by the code)

"High element" = fine triangle in Omega_hi; coarse high triangle = coarse triangle containing at
least one high fine triangle. Components are vertex-connected; a component is anchored if one
of its vertices lies on Gamma_D.

- Z = free coarse nodes that are vertices of a coarse high triangle but of no fine high triangle.
- n_f = unanchored fine high components containing a free coarse node.
- n_c = unanchored coarse high components.
- d = |Z| + n_f - n_c. Type-0 = fine high component with no coarse node and no Gamma_D vertex.
- Also dim X = #(free coarse nodes in no fine high triangle) + n_f and
  dim Y = #(free coarse nodes in no coarse high triangle) + n_c (Lemma B), so d = dim X - dim Y.

Expectation by hand (the binding values are those that 01_counts.py writes to counts.json
before any eigenvalue is computed):
- Z (wall): (1.0, y) for y = 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 — 6 nodes; (1.0, 1.0) is a free node
  on the no-flow part of the top.
- Z (clay): (x, y) for x in {1.4, 1.5, 1.6}, y in {0.2, 0.3} — 6 nodes.
- |Z| = 12, n_f = 0, n_c = 0, d = 12; one type-0 component (the sand lens).
- The sand lens makes its coarse triangle high, but that triangle's vertices are already in Z and
  it is vertex-connected to the anchored coarse background, so it changes neither Z nor n_c.

**Control (declared now):** the same geometry *without* the sand lens (its triangle set low).
Expectation: identical |Z|, n_f, n_c, d, and the same number of eigenvalues near 1.

## 5. Computation

- Contrast grid: C = 10^(k/4), k = 0..32 (33 values, 1 to 1e8).
- A_C = A_lo + C G on the free nodes, ordered coarse first. S = A_cc - A_cf A_ff^{-1} A_fc
  (sparse LU of A_ff). P = standard prolongation (free fine <- free coarse; Gamma_D coarse
  values are zero, Neumann boundary nodes are kept). B = P^T A_C P.
- Standard split: mu_k = eigenvalues of the pencil (S, B), lambda_k = 1 - mu_k, ordered
  lambda_1 >= lambda_2 >= ... ; "1 - lambda_k" is reported as mu_k (no subtraction).
  Primary method: all eigenvalues rho of the reversed pencil (B, S), mu = 1/rho (Cholesky of S,
  whose smallest eigenvalue does not decrease with C, so the large rho ~ C are computed to small
  relative error). Secondary: eigh(S, B) directly; the two are compared and the difference is
  recorded. gamma^2_C (standard) = lambda_1.
- Repaired split: J_H = P - E pinv(G_ww) (E^T G P), G = matrix of g on the free nodes (coarse
  first), E = [0; I]. 1 - gt^2_C(J_H) = lambda_min(S, J_H^T A_C J_H). Residual
  max |G_ww J_f + G_wc| recorded. J_H does not depend on C.
- Numerical dims: nullity of p = G_cc - G_cw pinv(G_ww) G_wc (dim X) and of P^T G P (dim Y),
  eigenvalues below 1e-10 x (largest eigenvalue) counted as zero.

## 6. Checks declared before computing (pass/fail reported as found)

- K1 counts.json is written by 01_counts.py before 02_spectrum.py runs; 02_spectrum.py reads d
  from it and does not recompute it.
- K2 (count) #{k : 1 - lambda_k < 1e-3 at C = 1e8} = d.
- K3 (rate) for k = 1..d, C (1 - lambda_k) varies by less than 1% (max/min - 1) over the grid
  points C in [1e6, 1e8].
- K4 (gap) 1 - lambda_{d+1} >= 1e-2 at C = 1e8, and it changes by less than 1% (relative) between
  C = 1e6 and C = 1e8.
- K5 (dims) numerical nullities of p and P^T G P equal dim X and dim Y from the counts.
- K6 (J_H) residual max |G_ww J_f + G_wc| <= 1e-12 max|G|; monotonicity: no increase of
  gt^2_C(J_H) between consecutive grid points larger than 1e-8 (allowance for rounding at
  C = 1e8). Every increase, even below the allowance, is listed. A violation above the allowance
  is treated as a bug to be found, not as a result.
- K7 (code check) gt^2 from the cosine identity agrees with the direct principal-angle formula
  lambda_max((J^T A J)^{-1} J^T A E (E^T A E)^{-1} E^T A J) to 1e-8 at C = 1, 1e4, 1e8.
- Control: counts equal to the main case; K2 holds with the same d.

## 7. Files

- hbseep.py — library (adapted from routeA_feasibility_2026-11-30/hbcbs.py: rectangle, partial
  Dirichlet boundary, geometry, counts, Schur complement, J_H).
- 01_counts.py -> counts.json (combinatorial counts, both variants; no eigenvalues).
- 02_spectrum.py -> spectrum.json (spectra, J_H constants, checks K2-K7, control).
- 03_figure.py -> fig_seepage.pdf.
- 04_write_tex.py -> sec_seepage_draft.tex (numbers read from the JSON files).
- README.md, SHA256SUMS.txt.
