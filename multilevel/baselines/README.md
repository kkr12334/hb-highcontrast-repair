# Comparison baselines for the high-contrast study (exploratory, NOT registered)

Created 2026-12-02. Development seeds only (700000–750000 + 1000N + …), separate from the registered seeds.
Every number below comes from JSON files written by the scripts in this folder. Tables are copied verbatim from
`SUMMARY.md`, which `collect.py` generates from `RESULTS_BASELINES.json`.

## What
Problems, set up exactly as specified in the study design: `sc_lib.Mesh(N)` for N = 32, 64, 128 (n_free = 3969, 16129, 65025). The free nodes are kept in natural order and
`A = m.stiffness(np.where(high, C, 1.0))`. There are 6 mask families × seeds {0,1} × C ∈ {1,1e2,1e4,1e6,1e8}. The right-hand side is
`b = rng(12345+N).standard_normal; b/=‖b‖` and x0 = 0. PCG is hand-written in `bl_lib.pcg` and stops at ‖r_k‖₂/‖b‖₂ ≤ 1e-8 or after 2000 iterations.
`hbcbs.py` and `sc_lib.py` are unmodified copies; their hashes match the originals in `structured_confirmation/`.

Methods (`bl_lib.py`):
* `jacobi`: diagonal preconditioner.
* `as2_p1`: two-level additive Schwarz. There are Nsub×Nsub subdomains (Nsub = N/8) of 8×8 coarse cells. Each is extended by **1 coarse cell =
  2 fine element layers on every side**, so neighbouring extended subdomains overlap in a band 2 coarse cells (4h) wide.
  Local unknowns are the free nodes strictly inside the extended rectangle. A_i = R_i A R_iᵀ is solved exactly (splu). Coarse space = `m.P` (P1 on the 2h grid,
  dim 961/3969/16129), with exact coarse solve. B⁻¹ = Σ R_iᵀA_i⁻¹R_i + P(PᵀAP)⁻¹Pᵀ.
* `geneo_tau0.1`, `geneo_tau0.3`: same local solves, with a GenEO coarse space. D_i = diag(1/multiplicity) on the local unknowns
  (Σ R_iᵀD_iR_i = I, checked). The eigenproblem is A_i^Neu v = λ D_i R_i A R_iᵀ D_i v on the free nodes of the *closed* extended subdomain.
  A_i^Neu is assembled only from the subdomain's elements, and Dirichlet nodes are dropped. D_i is 0 on the interface nodes Γ_i, so Γ_i is
  eliminated exactly by a Neumann-harmonic extension. The reduced pencil S_i v_I = λ D A_i D v_I is solved densely with
  `scipy.linalg.eigh` (diagonally scaled, smallest 31). The coarse space keeps eigenvectors with λ < τ, at most 30 per subdomain. Z = [R_iᵀ D_i v], and ZᵀAZ is solved exactly.
* `amg_sa`, `amg_rs`: `pyamg.smoothed_aggregation_solver(A)` and `pyamg.ruge_stuben_solver(A)` with pyamg defaults, each applied as a
  V-cycle `ml.aspreconditioner()`. pyamg version 5.4.1.

Each record holds: iterations, converged (recursive residual), true relative residual, the rounding level u·‖|A||x|‖/‖b‖,
setup and solve seconds (`perf_counter`, one process, BLAS forced to 1 thread), coarse dimension and GenEO statistics,
AMG operator/grid complexity and levels, nnz(A) both stored and after `eliminate_zeros`, and Lanczos (CG-coefficient) estimates of
λmin, λmax and κ of B⁻¹A.

## How to rerun (from this folder, with the Python of `requirements.txt`)
```
python check_baselines.py                      # -> CHECKS.json
python run_baselines.py --N 32 64 --families F1 F2channel F2island --out raw/N32_64_partA.jsonl
python run_baselines.py --N 32 64 --families F3q08 F4k8 barrier-like --out raw/N32_64_partB.jsonl
python run_baselines.py --N 128 --families F1 F2channel F2island --out raw/N128_partA.jsonl
python run_baselines.py --N 128 --families F3q08 F4k8 barrier-like --out raw/N128_partB.jsonl
python collect.py                              # -> RESULTS_BASELINES.json, SUMMARY_TABLES.json, SUMMARY.md
python kappa_summary.py                        # -> KAPPA_SUMMARY.json
python run_baselines.py --N 32 64 --seeds 0 --contrasts 1e8 --out raw/repro/repeat_N32_64_s0_C1e8.jsonl
python compare_repro.py                        # -> REPRO.json
python supp_amg_variants.py --N 32 64 128      # -> raw/supp/amg_variants.jsonl (supplementary)
```
These runs used two processes at a time. Logs are in `logs/`. `raw/smoke/` holds an early smoke test written before the
rounding-level field was added; it is not used in any table. `bl_lib.py` was not changed after the production runs started.

## Results
All 1080 cases (6 methods × 3 N × 6 families × 2 seeds × 5 C) ran with **0 exceptions**. N = 128 was run for every case:
the slowest case took 31.2 s (amg_sa, stagnating to 2000 iterations), which is under the 60 s limit.

## N = 32: iterations at C = 1 | C = 1e8

| method | F1 C=1 | F1 C=1e8 | F2channel C=1 | F2channel C=1e8 | F2island C=1 | F2island C=1e8 | F3q08 C=1 | F3q08 C=1e8 | F4k8 C=1 | F4k8 C=1e8 | barrier-like C=1 | barrier-like C=1e8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jacobi | 194/194 | 2000*/2000* | 194/194 | 295/285 | 194/194 | 403/415 | 194/194 | 2000*/2000* | 194/194 | 375/380 | 194/194 | 237/243 |
| as2_p1 | 18/18 | 27/27 | 18/18 | 27/24 | 18/18 | 24/28 | 18/18 | 89/142 | 18/18 | 19/19 | 18/18 | 22/22 |
| geneo_tau0.1 | 33/33 | 44/43 | 33/33 | 51/48 | 33/33 | 49/49 | 33/33 | 29/28 | 33/33 | 34/32 | 33/33 | 39/41 |
| geneo_tau0.3 | 24/24 | 36/36 | 24/24 | 33/35 | 24/24 | 34/35 | 24/24 | 29/28 | 24/24 | 24/24 | 24/24 | 28/30 |
| amg_sa | 7/7 | 796/601 | 7/7 | 10/10 | 7/7 | 11/11 | 7/7 | 885/636 | 7/7 | 10/9 | 7/7 | 9/10 |
| amg_rs | 5/5 | 10/13 | 5/5 | 9/8 | 5/5 | 9/10 | 5/5 | 17/16 | 5/5 | 7/7 | 5/5 | 6/6 |

## N = 64: iterations at C = 1 | C = 1e8

| method | F1 C=1 | F1 C=1e8 | F2channel C=1 | F2channel C=1e8 | F2island C=1 | F2island C=1e8 | F3q08 C=1 | F3q08 C=1e8 | F4k8 C=1 | F4k8 C=1e8 | barrier-like C=1 | barrier-like C=1e8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jacobi | 383/383 | 2000*/2000* | 383/383 | 565/549 | 383/383 | 783/787 | 383/383 | 2000*/2000* | 383/383 | 673/738 | 383/383 | 466/464 |
| as2_p1 | 18/18 | 30/30 | 18/18 | 28/28 | 18/18 | 21/25 | 18/18 | 370/164 | 18/18 | 18/18 | 18/18 | 26/26 |
| geneo_tau0.1 | 44/44 | 56/54 | 44/44 | 71/64 | 44/44 | 67/64 | 44/44 | 32/34 | 44/44 | 45/58 | 44/44 | 57/54 |
| geneo_tau0.3 | 25/25 | 42/39 | 25/25 | 36/38 | 25/25 | 36/41 | 25/25 | 32/31 | 25/25 | 25/30 | 25/25 | 36/37 |
| amg_sa | 8/8 | 2000*/2000* | 8/8 | 10/10 | 8/8 | 11/11 | 8/8 | 1271/1398 | 8/8 | 11/11 | 8/8 | 10/10 |
| amg_rs | 5/5 | 14/14 | 5/5 | 10/9 | 5/5 | 10/10 | 5/5 | 22/23 | 5/5 | 6/9 | 5/5 | 7/7 |

## N = 128: iterations at C = 1 | C = 1e8

| method | F1 C=1 | F1 C=1e8 | F2channel C=1 | F2channel C=1e8 | F2island C=1 | F2island C=1e8 | F3q08 C=1 | F3q08 C=1e8 | F4k8 C=1 | F4k8 C=1e8 | barrier-like C=1 | barrier-like C=1e8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| jacobi | 761/761 | 2000*/2000* | 761/761 | 976/1071 | 761/761 | 1554/1537 | 761/761 | 2000*/2000* | 761/761 | 1308/1319 | 761/761 | 887/946 |
| as2_p1 | 18/18 | 31/32 | 18/18 | 28/28 | 18/18 | 26/30 | 18/18 | 1720/1586 | 18/18 | 19/25 | 18/18 | 28/25 |
| geneo_tau0.1 | 54/54 | 66/65 | 54/54 | 79/78 | 54/54 | 81/83 | 54/54 | 30/37 | 54/54 | 69/69 | 54/54 | 68/71 |
| geneo_tau0.3 | 25/25 | 44/44 | 25/25 | 39/43 | 25/25 | 38/42 | 25/25 | 30/36 | 25/25 | 26/38 | 25/25 | 41/40 |
| amg_sa | 9/9 | 2000*/2000* | 9/9 | 11/11 | 9/9 | 11/12 | 9/9 | 2000*/2000* | 9/9 | 12/13 | 9/9 | 10/11 |
| amg_rs | 5/5 | 15/16 | 5/5 | 9/10 | 5/5 | 11/10 | 5/5 | 36/38 | 5/5 | 7/8 | 5/5 | 8/10 |

Full iteration-vs-C tables, coarse dimensions, AMG complexities and timing aggregates: `SUMMARY.md`.

## Aggregates per method and N (all families, seeds, contrasts)

| N | method | cases | converged | max true rel. res. (converged) | #conv. with true res > 1e-8 | max rounding level u·‖|A||x|‖/‖b‖ | max setup s | max solve s | max setup+solve s | mean setup s | mean solve s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 | jacobi | 60 | 54 | 1.0e-06 | 8 | 6.0e-07 | 0.00 | 0.25 | 0.25 | 0.00 | 0.05 |
| 32 | as2_p1 | 60 | 60 | 3.6e-07 | 9 | 6.0e-07 | 0.03 | 0.08 | 0.10 | 0.02 | 0.02 |
| 32 | geneo_tau0.1 | 60 | 60 | 5.2e-07 | 8 | 6.0e-07 | 0.39 | 0.04 | 0.42 | 0.34 | 0.02 |
| 32 | geneo_tau0.3 | 60 | 60 | 4.1e-07 | 8 | 6.0e-07 | 0.39 | 0.03 | 0.41 | 0.34 | 0.02 |
| 32 | amg_sa | 60 | 60 | 4.9e-07 | 9 | 6.0e-07 | 0.03 | 1.29 | 1.30 | 0.02 | 0.12 |
| 32 | amg_rs | 60 | 60 | 2.5e-07 | 7 | 6.0e-07 | 0.02 | 0.03 | 0.05 | 0.01 | 0.01 |
| 64 | jacobi | 60 | 48 | 6.8e-07 | 5 | 2.8e-07 | 0.00 | 0.55 | 0.55 | 0.00 | 0.18 |
| 64 | as2_p1 | 60 | 60 | 2.4e-07 | 8 | 2.8e-07 | 0.10 | 0.77 | 0.83 | 0.07 | 0.11 |
| 64 | geneo_tau0.1 | 60 | 60 | 3.2e-07 | 7 | 2.8e-07 | 1.70 | 0.21 | 1.83 | 1.50 | 0.12 |
| 64 | geneo_tau0.3 | 60 | 60 | 2.3e-07 | 6 | 2.8e-07 | 1.73 | 0.14 | 1.85 | 1.48 | 0.08 |
| 64 | amg_sa | 60 | 58 | 4.7e-07 | 5 | 2.8e-07 | 0.07 | 9.06 | 9.09 | 0.04 | 0.79 |
| 64 | amg_rs | 60 | 60 | 1.3e-07 | 6 | 2.8e-07 | 0.05 | 0.12 | 0.16 | 0.03 | 0.04 |
| 128 | jacobi | 60 | 46 | 1.9e-06 | 6 | 7.5e-07 | 0.00 | 1.41 | 1.41 | 0.00 | 0.81 |
| 128 | as2_p1 | 60 | 60 | 1.3e-06 | 10 | 7.5e-07 | 0.41 | 18.87 | 19.11 | 0.29 | 1.40 |
| 128 | geneo_tau0.1 | 60 | 60 | 7.1e-07 | 12 | 7.5e-07 | 6.74 | 1.11 | 7.47 | 5.96 | 0.65 |
| 128 | geneo_tau0.3 | 60 | 60 | 4.7e-07 | 9 | 7.5e-07 | 6.75 | 0.64 | 7.13 | 5.98 | 0.38 |
| 128 | amg_sa | 60 | 56 | 3.0e-07 | 7 | 7.5e-07 | 0.19 | 31.11 | 31.19 | 0.13 | 3.52 |
| 128 | amg_rs | 60 | 60 | 3.0e-07 | 6 | 7.5e-07 | 0.16 | 0.58 | 0.74 | 0.10 | 0.16 |

## Iteration growth: max over C of iterations, and ratio max_C it / it(C=1) (max over seeds and families)

| N | method | max_C it (all fam/seeds) | max ratio max_C it / it(C=1) | worst family |
|---|---|---|---|---|
| 32 | jacobi | 2000 | 10.31 | F1 s0 |
| 32 | as2_p1 | 142 | 7.89 | F3q08 s1 |
| 32 | geneo_tau0.1 | 51 | 1.55 | F2channel s0 |
| 32 | geneo_tau0.3 | 36 | 1.50 | F1 s0 |
| 32 | amg_sa | 885 | 126.43 | F3q08 s0 |
| 32 | amg_rs | 17 | 3.40 | F3q08 s0 |
| 64 | jacobi | 2000 | 5.22 | F1 s0 |
| 64 | as2_p1 | 370 | 20.56 | F3q08 s0 |
| 64 | geneo_tau0.1 | 71 | 1.61 | F2channel s0 |
| 64 | geneo_tau0.3 | 42 | 1.68 | F1 s0 |
| 64 | amg_sa | 2000 | 250.00 | F1 s0 |
| 64 | amg_rs | 23 | 4.60 | F3q08 s1 |
| 128 | jacobi | 2000 | 2.63 | F1 s0 |
| 128 | as2_p1 | 1720 | 95.56 | F3q08 s0 |
| 128 | geneo_tau0.1 | 83 | 1.54 | F2island s1 |
| 128 | geneo_tau0.3 | 44 | 1.76 | F1 s0 |
| 128 | amg_sa | 2000 | 222.22 | F1 s0 |
| 128 | amg_rs | 38 | 7.60 | F3q08 s1 |

### Key findings
* **GenEO preconditioned κ is bounded in C.** The Lanczos estimates of κ(B⁻¹A) (`KAPPA_SUMMARY.json`, maximum over families and seeds) flatten
  once C ≥ 1e4. For τ = 0.1 the values for C = 1e4, 1e6, 1e8 are 55.4 / 55.4 / 55.4 (N=32), 71.1 / 71.1 / 71.1 (N=64) and 58.7 / 58.5 / 57.7 (N=128).
  For τ = 0.3 they are 11.3 / 11.3 / 11.3, 14.4 / 14.4 / 14.4 and 14.3 / 14.5 / 14.5.
  Iteration counts still rise slowly with C: τ=0.1, N=128 goes from 54 at C=1 to a maximum of 83 at 1e8, and the worst ratio max_C it / it(C=1) is ≤ 1.8 for
  every N. The likely cause is the 2-norm residual stopping test. Its link to the A-norm error that CG minimises gets weaker as κ(A) ∝ C grows,
  and κ_est stays flat while the counts rise. The 30-vector cap never bound. The largest count per subdomain was 28 (F3q08, N=128),
  and the largest coarse dimension was 4291 (N=128, C ≥ 1e4).
* **`as2_p1` (2h P1 coarse grid)** stays roughly bounded on F1, F2, F4 and barrier-like (κ_est ≈ 6–7; at most 32 iterations at C=1e8).
  It **fails to be robust on F3q08**: 89/142, 370/164 and 1720/1586 iterations at C=1e8 for N = 32/64/128, with κ_est ≈ 1e7.
* **AMG ran** (pyamg 5.4.1). Default RS was the strongest baseline: at most 38 iterations (F3q08, N=128, C=1e8), operator complexity in
  `SUMMARY.md`, solve ≤ 0.6 s. Default SA breaks down on the inclusion families F1 and F3q08 at high C, with κ_est ~ C.
  It needed 600–900 iterations at N=32 and did not converge in 2000 iterations for F1 at N=64 and for F1 and F3q08 at N=128.
  It is robust on F2, F4 and barrier-like (≤ 13 iterations).
* Supplementary run, not part of the requested set (`raw/supp/amg_variants.jsonl`): SA with strength θ=0.25 converges in every case,
  for example 86 iterations on F1 and 107/73 on F3q08 at N=128, C=1e8, but it already needs 73 at C=1. SA with `strength='evolution'` handles F1 and F2island
  (≤ 29 iterations) but still degrades on F3q08 (1539/1254 iterations at N=128). The failure of default SA therefore depends partly on parameters.
* Jacobi needs 194/383/761 iterations at C=1 and does not converge for F1 or F3q08 at C=1e8.

### Problems / caveats (honest reporting)
* **The true residual is often above 1e-8 at high C.** "Converged" refers to the recursively updated residual. At N=128, 6–12 converged cases per method
  have a true relative residual above 1e-8 (up to 1.9e-6 for Jacobi and 1.3e-6 for as2_p1). The rounding level of evaluating b − Ax itself, u·‖|A||x|‖/‖b‖, reaches 7.5e-7 at N=128
  (6.0e-7 at N=32), so 1e-8 cannot be certified in the 2-norm for those cases with any method. All methods are affected in the same way.
* **Reproducibility.** A repeat of N=32/64, seed 0, C=1e8 (72 cases, single-thread BLAS; `REPRO.json`) gave identical results in 69 cases.
  The 3 that differed were stagnating amg_sa runs (796→810, 885→863, 1271→1232 iterations). GenEO coarse dimensions and all other counts were identical.
  An informal multi-thread-BLAS check (not saved, so no numbers are quoted) also changed GenEO counts slightly at C=1e8. Treat differences of a few iterations as noise.
* Environment: during the work, a Windows Application Control policy started blocking `scipy.sparse.csgraph` (DLL load failure).
  No script here imports it. A fresh process ran SA and RS with csgraph not loaded, so pyamg was unaffected. The policy was not touched.
* Deviations and choices: (i) the overlap is read as an extension by one coarse cell on each side; (ii) the stored exact zeros of A
  (90° diagonal-edge couplings) are removed with `eliminate_zeros()` before use. The matrix is the same, and both nnz values are recorded;
  (iii) the local solves use one splu of blockdiag(A_i), which is the same as separate local solves; (iv) GenEO for τ=0.1 and τ=0.3 is set up independently,
  so each setup time includes the eigensolves; (v) setup time excludes mesh and subdomain index construction and matrix assembly;
  (vi) at C=1 all families give the same matrix, which is why the counts repeat.
* The 2h P1 coarse space is much larger than a usual subdomain-scale coarse grid (dimension ≈ n/4). Keep this in mind when comparing it with GenEO, whose coarse dimension is 12–4291.

## Files
`bl_lib.py` (methods, PCG), `run_baselines.py`, `collect.py`, `kappa_summary.py`, `check_baselines.py`, `compare_repro.py`,
`supp_amg_variants.py`; copies `hbcbs.py` and `sc_lib.py`; results `RESULTS_BASELINES.json`, `SUMMARY_TABLES.json`, `SUMMARY.md`,
`KAPPA_SUMMARY.json`, `CHECKS.json`, `REPRO.json`, `raw/**.jsonl`, `logs/`; `SHA256SUMS.txt`.
CHECKS.json covers the following: partition of unity exact (deviation 0); masks reproducible; all preconditioners symmetric (≤ 6e-12) and positive;
GenEO reduced pencil backward error ≤ 2e-10; hand-written PCG matches the iteration counts of `scipy.sparse.linalg.cg`.
