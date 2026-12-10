# Result: structured-mesh confirmation of γ̃²₁(J_H) (2 Dec 2026)

The protocol, `PROTOCOL_STRUCTURED_CONFIRMATION_2026-12-02.md`, was frozen at 05:33 UTC, and its frozen files re-verify as OK.
- **Data:** `REG_SC_{0,1,2}.jsonl`, with 160 rows and 160 distinct keys; every row is `ok`.
- **Analysis:** `analyse_sc.py` writes `RESULT_SC.json`; hashes are in `SHA256SUMS_RESULT.txt`.
- **Values:** all are binary64 estimates.

## Verdict

**The predeclared confirmation fails.** It fails narrowly, and only on the dense random family F3:
- **E1** (rise < 0.01 from N = 32 to N = 64, per R class) passes for R ≤ 2 (Δ = 0.0010), R 5–6 (Δ = 0.0002) and R ≥ 9 (Δ = 0.0002). It **fails for R 3–4** (Δ = 0.0167), driven by F3 at q = 0.08 (0.8835 → 0.9002). The class R 7–8 is empty.
- **E2** (worst ≤ 0.90 for R ≤ 4) **fails** on one mask of 40 at N = 64: F3q08 seed 4, R = 4, γ̃²₁ = 0.90022.
- **S** (sanity) passes: γ̃²_C(J_H) is nonincreasing in C in all 160 rows, and the hypothesis residual is ≤ 2.6·10⁻¹⁶.

## Worst γ̃²₁(J_H) by family (N = 8 / 16 / 32 / 64)

| Family | Worst values | R |
|---|---|---|
| F1 (separated inclusions) | 0.746 / 0.755 / 0.758 / 0.759 | 1–2 |
| F2′ channel | 0.611 / 0.605 / 0.610 / 0.616 | 1–2 |
| F2′ island | 0.797 / 0.691 / 0.670 / 0.651 | 1–2 |
| F3 q = 0.08 | 0.803 / 0.867 / 0.884 / 0.900 | 2–5 |
| F3 q = 0.12 | 0.846 / 0.853 / 0.899 / 0.900 | 2–5 |
| F4 corridor, R = 3 | 0.799 / 0.801 / 0.801 / 0.801 | 3 |
| F4 corridor, R = 5 | 0.889 / 0.887 / 0.892 / 0.893 | 5 |
| F4 corridor, R = 9 | 0.941 / 0.948 / 0.949 / 0.949 | 9 |
| F4 corridor, R = 13 | 0.959 / 0.966 / 0.967 / 0.968 | 13 |
| F4 corridor, R = 17 | 0.959* / 0.974 / 0.977 / 0.977 | 17 (*R = 13 at N = 8, truncated) |

## Reading

- **Stable families.** For geometries whose in-component distance R is fixed (F1, F2′, F4), the worst value is stable under refinement to within 0.002 between N = 32 and N = 64, and it rises with R: about 0.80, 0.89, 0.95, 0.97 and 0.98 for R = 3, 5, 9, 13 and 17.
- **R alone does not control the constant.** On the dense random family the worst value keeps rising with N at fixed R (3–4), the drift already seen in route A.
- **What can be stated.** Mesh-stability for fixed R on separated and corridor geometries (an observation confirmed on these families), and a confirmed failure of mesh-uniformity on dense random inclusions.

## Secondary (descriptive)

- **J_*:** worst at C = 1 is 0.955 / 0.971 / 0.974 / 0.975 over all families (on corridors, like J_H). At C = 10⁸ it is ≤ 7.7·10⁻⁶. For J_*, E1 at R 3–4 gives Δ = 0.0177 and E2 gives 0.888.
- **Explicit repair J_R:** worst at C = 1 is 0.959 / 0.979 / 0.994 / 0.999. It degrades with N, which confirms Remark R.
- **Standard split:** 0.490 → 0.4998 at C = 1, with 1 − γ² ≈ 2.6·10⁻⁸ at C = 10⁸.

## Disclosures

- **Mask count.** The protocol prose says "50 masks per N". The family list in protocol §3 and the frozen code define 10 + 10 + 10 + 10 = 40 masks per N, and 40 were run. The "50" is an arithmetic slip in the prose; no mask was dropped.
- **Development results.** These were seen before the freeze (protocol §7) and predicted the E2 risk.
