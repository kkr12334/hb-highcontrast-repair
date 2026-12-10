# Protocol: structured-mesh confirmation of γ̃²₁(J_H) under refinement (frozen 2 Dec 2026)

This implements decision (b), approved 30 Nov, with the run approved on 2 Dec. The protocol, the code (`sc_lib.py`, `run_sc.py`, `hbcbs.py`) and their SHA-256 records (`SHA256SUMS_FREEZE.txt`) were fixed **before** any registered seed was generated.

## 1. Question

Is the worst value of γ̃²₁(J_H) stable under mesh refinement on stated mask families, for a fixed in-component distance R? By Theorem M, γ̃²₁ is the worst case over all C ≥ 1.

## 2. Setting

- **Mesh.** Unit square, Dirichlet conditions on the whole boundary. The coarse mesh is N × N squares cut along one diagonal, refined once by red refinement (H = 2h), with P1 elements. N ∈ {8, 16, 32, 64}. The mesh code is `hbcbs.py`, byte-identical to the route-A file (SHA-256 4382d3a7…).
- **Coefficient.** 1 or C on fine triangles.
- **Map.** J_H is the paper's Definition, P − E·G_ww⁺·(EᵀGP): block solves over the element components of high fine triangles, with a mean-zero bordered solve on type-0 blocks.
- **Controls** (secondary): the standard split P, the explicit repair J_R (route-A `repairs`) and J_* (Proposition `prop:Jstar`, closed form).
- **Values.** All values are binary64 estimates, not certificates. The primary quantity is computed as 1 − λ_min(S, JᵀAJ) with a dense generalised eigensolver.

## 3. Families and seeds

For each N, there are 50 masks. The seeds are disjoint from all route-A and pilot seeds; development testing used each registered seed + 80000 and is excluded.

- **F1** (10 masks): route-A F1 generator (random sub-triangles inside single coarse triangles on a sublattice, p = 0.7). Seeds 510000 + 1000N + s.
- **F2′** (5 islands and 5 channels): the route-A bands with offsets U(−0.08, 0.08) at both ends and width U(0.05, 0.09). Seeds 520000 + 1000N + s (island) and 520500 + 1000N + s (channel).
- **F3** (5 masks at q = 0.08 and 5 at q = 0.12): i.i.d. fine triangles. Seeds 530000 + 1000N + s and 540000 + 1000N + s.
- **F4** (2 masks each for k ∈ {2, 4, 8, 12, 16}): corridors of k central children (fine triangles with no coarse vertex) of consecutive coarse triangles along one coarse row, anchored at one end by a corner child that holds a coarse vertex; random position. Seeds 550000 + 1000N + 10k + s. At N = 8 the k = 16 corridor is truncated by the domain (recorded as `corridor_children`).

## 4. Measured structure

- **R** is the largest graph distance (along the fine edges of a component's own triangles), over high components that have a free coarse or a Dirichlet vertex, from a detail vertex of the component to its nearest such vertex.
- **Type-0 components** are excluded from R and counted separately.
- **R classes:** ≤ 2, 3–4, 5–6, 7–8, ≥ 9.

## 5. Endpoints and thresholds (decision (b))

- **E1, stability under refinement.** For each R class with masks at both N = 32 and N = 64, Δ = (worst γ̃²₁(J_H) at N = 64) − (worst at N = 32). The class passes if Δ < 0.01.
- **E2, level.** The worst γ̃²₁(J_H) over all masks with R ≤ 4, at all N, is ≤ 0.90.
- **S, sanity (not a criterion).** γ̃²_C(J_H) is nonincreasing over C ∈ {1, 10², 10⁴, 10⁸}, and the hypothesis residual is ≤ 10⁻¹². A violation is reported as a bug.
- **Reporting.** Every row is reported, including errors. Endpoints are given per class and per family. Secondary: P, J_R and J_* at C = 1 and 10⁸, and E1/E2 applied to J_* descriptively.

## 6. What a result supports

- **If E1 and E2 pass for a class:** "on these families, the worst γ̃²₁(J_H) for R in that class is stable under refinement from N = 32 to 64 and at most …". This is an observation confirmed on a registered sample, not a theorem.
- **If they fail:** the paper states the failure, with the numbers.

## 7. Disclosure: development runs before the freeze

Development seeds (registered + 80000) were run at N = 8 and 16 (all families) and for two masks at N = 64, to test the code and time it. They showed:
- F4 corridors give R = k + 1, with γ̃²₁ rising with R (about 0.80, 0.89, 0.94, 0.96, 0.97 for R = 3, 5, 9, 13, 17) and nearly equal at N = 8 and 16;
- one F3 (q = 0.12) development mask at N = 64 has γ̃²₁ = 0.903 (R = 4).

These observations did not change the thresholds, which were fixed on 30 Nov from the route-A exploration. The development rows are in `DEV_TEST.jsonl` and are not part of the result.

## 8. Run

`python run_sc.py registered REG_SC.jsonl --shard i/3` for i = 0, 1, 2: three processes on the local machine (Python 3.13.15, numpy 2.5.5, scipy 1.18.1).
