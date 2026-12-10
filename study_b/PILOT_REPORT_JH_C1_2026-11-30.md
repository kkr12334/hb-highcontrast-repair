# Pilot report: J_H on development masks (30 Nov 2026)

Rules: `PILOT_FREEZE_JH_C1_2026-11-30.md` (hashed before the run). Data: `PILOT_JH_C1_2026-11-30.jsonl` (80 complete rows, plus 18 recorded pair-4 errors from the first attempt). Estimates are binary64 and not certified. No registered mask was generated.

## Result

- **Gate (frozen rule):** the worst C = 1 estimate is w = 0.8085 (barriers 40037, pair 2), which is ≤ 0.90, so the run may proceed. θ_gate = max(0.80, ⌈(0.8585)/0.05⌉·0.05) = **0.90**.
- **Monotonicity:** γ̃²_C(J_H) was nonincreasing over C ∈ {1, 10², 10⁴, 10⁶, 10⁸} in all 80 cases, as Theorem M predicts.
- **Hypothesis check:** ‖G_ww Ĵ_f + G_wc‖_max/‖G‖_max ≤ 2.9·10⁻¹⁶. The singular (type-0) blocks have ‖G_bb·1‖ ≤ 5.7·10⁻¹⁶ relative.
- **At high contrast** J_H stays ≤ 0.607 for every C ≥ 10², every case and every pair. The standard split goes to 1 − O(1/C) on the non-aligned pairs 1–3.
- **The price is at C = 1.** There J_H is worse than standard interpolation: up to 0.81 against 0.49–0.61. By Theorem M this C = 1 value is the bound for all contrasts.

## Worst estimates by pair and family (max over masks; columns C = 1, 10², 10⁴, 10⁶, 10⁸)

| Pair | Family | Cases | J_H | Standard P | d |
|---|---|---|---|---|---|
| 1 | channels | 8 | 0.697 / 0.489 / 0.488 / 0.488 / 0.488 | 0.491 / 0.976 / 0.9998 / 1.000 / 1.000 | 18–40 |
| 1 | barriers | 12 | 0.791 / 0.507 / 0.467 / 0.466 / 0.466 | 0.491 / 0.977 / 0.9998 / 1.000 / 1.000 | 2–12 |
| 2 | channels | 8 | 0.720 / 0.563 / 0.563 / 0.563 / 0.563 | 0.563 / 0.977 / 0.9998 / 1.000 / 1.000 | 71–99 |
| 2 | barriers | 12 | 0.809 / 0.539 / 0.522 / 0.522 / 0.522 | 0.563 / 0.974 / 0.9997 / 1.000 / 1.000 | 54–89 |
| 3 | channels | 8 | 0.739 / 0.597 / 0.597 / 0.597 / 0.597 | 0.597 / 0.985 / 0.9998 / 1.000 / 1.000 | 188–226 |
| 3 | barriers | 12 | 0.783 / 0.583 / 0.583 / 0.583 / 0.583 | 0.597 / 0.980 / 0.9998 / 1.000 / 1.000 | 126–236 |
| 4 | channels | 8 | 0.607 / 0.607 / 0.607 / 0.607 / 0.607 | 0.607 / 0.611 / 0.612 / 0.612 / 0.612 | 0 |
| 4 | barriers | 12 | 0.606 / 0.606 / 0.606 / 0.606 / 0.606 | 0.607 / 0.615 / 0.616 / 0.616 / 0.616 | 0 |

Pair 4 is aligned: the coefficient lives on level 4, so d = 0, and J_H and P nearly coincide.

## Deviations from the freeze, all disclosed

- **Pair 4, first attempt:** all 20 cases failed with out-of-memory errors (8 parallel processes on a 15 GB machine, explicit J_H). The errors are kept in the jsonl.
- **Pair 4, second attempt:** I re-ran pair 4 one case at a time with J_H applied implicitly. The definition and the estimator (Lanczos on the same pencil) are unchanged. The implicit and explicit applications agree to 6·10⁻¹⁵ on a pair-2 case, and the resulting γ̃² values agree to 10⁻¹⁵. Code: `run_pilot_p4.py`, `jh.ImplicitJH`; hashes were appended to the SHA256SUMS file before the re-run.

## Findings that affect the registered run and the paper

1. **J_H is not local.** On barrier masks the high region is the connected background. Its detail block reaches 23,803 nodes at pair 4 and 5,931 at pair 3. The explicit Ĵ_H then has up to 2.3·10⁸ nonzeros at pair 4 (about 1.8 GB of values). The existing certifier works on an explicit Ĵ, so pair 4 needs a large-memory machine, or a change of plan.
2. **The C = 1 penalty is intrinsic to the class.** Inside the high set, J_H's detail values are forced by g∘J = p. Only the detail nodes outside the high set, and the type-0 means, are free. Choosing those to minimise the a_1 energy (rather than using P) could lower γ̃²_1. Not tried; it would be a new definition and a new freeze.
3. **The gate is 0.90, not the 0.8 of the frozen 1,440.** The paper should say plainly that the all-contrast bound for J_H is weaker at C = 1 than the bounds certified for the polynomial construction at fixed C.
