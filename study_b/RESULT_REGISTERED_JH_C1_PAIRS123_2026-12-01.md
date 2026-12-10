# Result: J_H certificate at C = 1, pairs 1–3 on the 90 registered masks (1 Dec 2026)

Protocol: `REGISTERED_PROTOCOL_JH_C1_2026-11-30.md`, frozen 30 Nov at 12:32 UTC. Data: `REG_JH_C1_A.jsonl` and `REG_JH_C1_B.jsonl` (270 rows, 270 distinct keys); hashes are in `SHA256SUMS_REGISTERED_RESULT_2026-12-01.txt`. On 1 Dec the frozen code and manifest hashes were re-checked and all match.

## Result

**All 270 cases PASS** (θ_exact < 0.90). No case errored, and no case was re-run. The primary endpoint, masks with any non-passing pair among 1–3, is **0 of 90**.

**Claim per case:** γ̃²_C(J_H) < θ_exact < 0.90 for every C ≥ 1, for the exact Galerkin forms of the stored hierarchy at that pair. This rests on three steps:
- Theorem M (proved);
- the stored-pair certificate (certified);
- the transfer to the exact pair (certified).

**Per-stratum bound (pairs 1–3 only; pair 4 is pending on Kaggle):** 30 of 30 masks passed in each of I0, I+ and A. The one-sided 95% upper bound on the per-mask non-pass probability is **9.51%** in each stratum (1 − 0.05^{1/30} = 0.09503, rounded outward; corrected in the audit of 1 Dec). As in the 1,440 study, these bounds are per stratum and not simultaneous.

## Worst certified bound θ_exact (maximum over 30 masks)

| Pair | I0 | I+ | A |
|---|---|---|---|
| 1 | 0.8039 | 0.8337 | 0.7185 |
| 2 | 0.8294 | 0.8101 | 0.7598 |
| 3 | **0.8459** | 0.8444 | 0.8145 |

- The overall worst case is barriers 60165, pair 3: θ_exact = 0.84591, with d = 147, n_f = 3, n_c = 4.
- The registered worst case (0.846) is above the development pilot's worst (0.809), but below the gate.

## Certificate details

- **Ladder:** every case was certified at the first rung (estimate + 10⁻⁶). The congruence was not used.
- **Transfer cost:** the largest η is 3.2·10⁻¹⁰ and the largest ρ is 9.2·10⁻¹³. θ_exact − estimate ≤ 1.0·10⁻⁶ in every case.
- **Construction:** there were 35 type-0 (singular) blocks, and every one was enclosed. The largest explicit Ĵ_H had 1.35·10⁷ nonzeros (pair 3).
- **Cost:** the median whole-case time at pair 3 was 177 s. The run used two parallel shards on one 15 GB machine.

## Caveats

- These are estimates of γ̃²_1(J_H), certified to within 10⁻⁶. They are not small: at C = 1, J_H is worse than standard interpolation (0.49–0.61). This is the price of contrast-uniformity.
- The exact objects are the exact level-4 forms of the stored binary64 mesh and their exact Galerkin restrictions. Because binary64 midpoints are rounded, these are not the direct P1 forms on the coarser levels; the difference is about 10⁻¹⁵ relative.
- The environment (cvxopt 1.3.3, numpy 2.5.5, Windows) differs from the 1,440 study (cvxopt 1.3.2, numpy 2.1.3, Kaggle). The certifier test suite passed here.
