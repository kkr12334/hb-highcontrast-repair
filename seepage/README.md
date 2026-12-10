# Seepage-inspired benchmark (Paper 2, NLAA rewrite) — 1 Dec 2026

One illustrative cross-section for the section "A seepage-inspired benchmark"
(`latex_2026-12-01/sec_seepage.tex`, currently a todo). It is a **seepage-inspired benchmark**,
not a calibrated seepage model. It is separate from the frozen 1,440-case study and from the
registered masks. All values are binary64 estimates, not certificates.

## What

A dimensionless dam-foundation cross-section, [0,2] x [0,1]. The coarse mesh is 20 x 10 squares
cut along one diagonal (H = 0.1), and the fine mesh is its red refinement (h = 0.05). P1 elements.
- Prescribed head (Gamma_D) on the top for x <= 0.6 and x >= 1.4. No-flow elsewhere,
  including the impervious base 0.6 < x < 1.4, whose nodes are unknowns.
- Two-valued coefficient. Soil has 1, and a sheet-pile cutoff (x in [0.95, 1.05], y in
  [0.45, 1]) and a clay lens ([1.35, 1.65] x [0.15, 0.35]) have 1/C. So Omega_hi is the
  complement of the low features. A sand lens (one fine triangle, conductivity 1) inside the
  clay is a type-0 component.
- Full declaration, each feature's role, and the checks were written **before** any spectrum was
  computed: see `DESIGN.md`. `counts.json` stores the SHA-256 of `DESIGN.md`, and
  `spectrum.json` stores the SHA-256 of `counts.json`; both still match.

## How to rerun

From this folder, with the Python of `requirements.txt`
(Python 3.13.15, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2):

```
python 01_counts.py      # -> counts.json   (combinatorics only, no eigenvalues; < 1 s)
python 02_spectrum.py    # -> spectrum.json (33 contrasts x 2 variants; ~11 s)
python 03_figure.py      # -> fig_seepage.pdf, fig_seepage_preview.png
python 04_write_tex.py   # -> sec_seepage_draft.tex (all numbers read from the JSON files)
```

A rerun of steps 1–2 in a scratch copy, on 1 Dec, gave `counts.json` and `spectrum.json`
identical to the stored files in every field except the timestamps and the stored hash.

Library: `hbseep.py`, adapted from `OA_NO/.../routeA_feasibility_2026-11-30/hbcbs.py`. It
generalises that code to a rectangle and a partial Dirichlet boundary, orders the free nodes
coarse-first, and implements J_H = P - E pinv(G_ww)(E^T G P). The geometry is in `geometry.py`.
Nothing outside this folder was modified.

## Results (from counts.json and spectrum.json)

**Precomputed counts** (01_counts.py, 10:35:11; spectrum run at 10:36:00)

| | main (with sand lens) | control (no lens) |
|---|---|---|
| \|Z\| | 12: (1.0, y), y = 0.5..1.0 (6, incl. the free top node (1,1)); (x, y), x in {1.4,1.5,1.6}, y in {0.2,0.3} (6) | 12, same nodes |
| n_f, n_c | 0, 0 | 0, 0 |
| d = \|Z\| + n_f - n_c | 12 | 12 |
| dim X, dim Y | 12, 0 | 12, 0 |
| fine high components | 1 anchored (1,508 triangles) + 1 type-0 (the lens) | 1 anchored |
| free coarse / detail unknowns | 217 / 618 | 217 / 618 |

Lens check: none of its 3 vertices is a coarse node, none is on Gamma_D, and none is shared
with another high triangle. It is its own one-triangle component of kind type-0. Its coarse
triangle (1.5,0.2)(1.6,0.3)(1.5,0.3) has all three vertices in Z already, and it joins the
anchored coarse component, so the lens changes neither |Z| nor n_c. No feature edge lies on a
coarse grid line.

**Spectrum vs counts** (declared checks K2–K7; all passed in both variants)

| Check | main | control |
|---|---|---|
| K2: #{1 - lambda_k < 1e-3} at C = 1e8 | 12 = d | 12 = d |
| K3: max over k <= d of [max/min - 1] of C(1 - lambda_k), C in [1e6, 1e8] | 4.3e-6 | 6.2e-6 |
| C(1 - lambda_k) at 1e8, k = 1..d | 1.842 ... 3.767 | 1.842 ... 4.764 |
| K4: 1 - lambda_{d+1} at 1e6 / 1e8 (relative change) | 0.37742 / 0.37742 (5.5e-6) | 0.37749 / 0.37749 (5.5e-6) |
| 1 - lambda_{d+2}, 1 - lambda_{d+3} at 1e8 | 0.5014, 0.5052 | 0.5014, 0.5052 |
| K5: numerical dim X, dim Y (tolerance 1e-10 relative) | 12, 0 (match) | 12, 0 (match) |
| extra: nullity of G_ww, numerical vs predicted | 12 = 12 | 14 = 14 |
| count of 1 - lambda_k < 1e-3 first equals d at | C = 5.6e3 (10 at C = 3.2e3) | same |
| primary (B,S) vs direct (S,B) pencil, max relative difference on the first d+5 values | 6.4e-8 | 8.0e-8 |

Exactly d = 12 eigenvalues tend to 1 at rate 1/C, and the rest stay bounded away from 1:
1 - lambda_13 levels off at 0.377. This agrees with the precomputed count. No mismatch was found.

**CBS constants**

| | main | control |
|---|---|---|
| standard split gamma^2_C at C = 1 | 0.499399 | 0.499399 |
| standard split 1 - gamma^2_C at C = 1e8 | 1.842e-8 | 1.842e-8 |
| gt^2_C(J_H) at C = 1 | 0.591037 | 0.591037 |
| gt^2_C(J_H) at C = 10, 1e2, 1e4 | 0.304576, 0.251370, 0.245002 | 0.319759, 0.307519, 0.306018 |
| gt^2_C(J_H) at C = 1e8 | 0.244937 | 0.306002 |
| K6: increases of gt^2_C(J_H) between consecutive grid points | none (max increase 0) | none |
| K6: residual max \|G_ww J_f + G_wc\| (max\|G\| = 4) | 4.1e-15 | 3.7e-15 |
| K7: cosine identity vs direct principal-angle formula, C = 1, 1e4, 1e8 | <= 3.3e-16 | <= 5.6e-16 |

gt^2_C(J_H) is nonincreasing in C on the 33-point grid, as the monotonicity theorem predicts.
The worst value is at C = 1. As in the paper's remark, gt^2_1(J_H) = 0.591 exceeds the standard
gamma^2_1 = 0.499.

## Files

- `DESIGN.md`: declaration (geometry, conductivities, boundary, mesh pair, expected counts,
  checks), written first.
- `hbseep.py`, `geometry.py`: library and geometry.
- `01_counts.py` → `counts.json`; `02_spectrum.py` → `spectrum.json` (all 217 values of
  1 - lambda_k at every C for the main case); `03_figure.py` → `fig_seepage.pdf` (+ PNG
  preview); `04_write_tex.py` → `sec_seepage_draft.tex`.
- `SHA256SUMS.txt`: checksums of every other file in this folder.

The snippet was test-compiled in a scratch copy, with the preamble of
`latex_2026-12-01/main.tex` and the figure at `\textwidth`: no errors, warnings or overfull
boxes. To use it, copy `fig_seepage.pdf` to `latex_2026-12-01/fig/` and replace the body of
`sec_seepage.tex`. Neither was done here.

## Deviations from the study design, and other notes

1. **Grid 20 x 10 (fine 40 x 20) instead of 16 x 8.** This makes x = 0.6 and 1.4 coarse nodes, so
   Gamma_D is a union of coarse edges exactly as specified.
2. **The sand lens is one fine triangle, not "a few fine triangles inside one coarse
   triangle".** In a red refinement, the only fine triangle of a coarse triangle without a
   coarse vertex is the central one. Two central triangles share at most a vertex, never an
   edge. A type-0 lens inside a single coarse triangle is therefore exactly one triangle.
3. **Cutoff 0.1 wide (two fine columns) and 0.55 deep (not 0.5).** The coarse line x = 1.0 must
   lie strictly inside the wall: a one-column wall would add no straddled nodes. With depth 0.55 the bottom edge
   (y = 0.45) is also non-aligned, which adds the node (1.0, 0.5) to Z.
4. **The clay is a finite lens, not a full-width band.** It hosts the type-0 sand lens and adds
   6 straddled nodes. n_f and n_c are not exercised (both 0). A full-width layer would make the
   lower aquifer floating (n_f = n_c = 1, cancelling) and add about 42 straddled nodes.
5. **The lens leaves d unchanged here only because of where it sits.** A type-0 component never
   enters n_f. It still makes its coarse triangle "high", which can change Z and n_c. If that
   coarse triangle had free vertices outside the fine high stars and no high neighbours, d would
   rise by 2 (|Z| + 3, n_c + 1): this is the paper's Example (d). The sentence in Remark
   "What the terms count" ("…has zero coarse trace and does not enter d") is exact for n_f
   only. Consider rewording it.
6. **The lens does change J_H.** Its three vertices take the lens mean of standard
   interpolation. At large C, gt^2_C(J_H) is 0.245 with the lens and 0.306 without it; at C = 1
   both are 0.591. Both are monotone. This comparison was not predeclared. The control was
   declared for the counts and K2 only.
7. **Extra checks, not predeclared:** G_ww nullity against its combinatorial prediction
   (#free detail nodes in no high triangle + #type-0 components), and the primary-vs-direct
   pencil comparison. Both agree.
8. **Process note.** The first two launches of `02_spectrum.py` stopped at parse time
   (SyntaxError: keyword names containing "1e-3"). The keys were renamed to `..._1em3`. No
   eigenvalue had been computed before the fix. `03_figure.py` and `04_write_tex.py` were
   iterated for layout and wording only, with no numerical change.
9. **Figure.** It has three panels: (a) cross-section with an inset, (b) 1 - lambda_k, and (c)
   the CBS constants. The study design allowed a third panel for gt^2_C(J_H).
