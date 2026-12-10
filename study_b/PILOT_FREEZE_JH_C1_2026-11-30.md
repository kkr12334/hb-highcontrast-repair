# Pilot freeze: J_H on development masks (30 Nov 2026)

Kaushik's decision (30 Nov, thread): yes to (a) J_H + Theorem M + C = 1 certificate, (b) the structured-mesh thresholds, (c) scalar only, the exact-pair enclosure (T1), a main-text section for the polynomial construction, and a short semidefinite/elasticity remark. This file is written, and its SHA-256 recorded, **before** J_H is evaluated on any mask of the registered pipeline.

## 1. Definition of J_H used from here on (fixed now)

For a pair (j, j+1) with stored stiffness matrices in coarse-first order, let G be the matrix of g (unit coefficient on Ω_hi, zero elsewhere; for pairs 1–3 the exact Galerkin restriction of the level-L_k matrix, as for A), P the standard prolongation and E = [0; I]. Then

  J_H = P − E · G_ww⁺ · (Eᵀ G P),

with G_ww⁺ the Moore–Penrose pseudo-inverse of the detail block. Properties: ΠJ_H = I; G_ww (J_H)_f + G_wc = 0, hence g(J_H v) = p(v) (Lemma 9) and Theorem M applies; on detail nodes outside the high set J_H = P; on a high component with a coarse or Dirichlet vertex its detail values are the g-harmonic extension; on a type-0 component (no coarse, no Dirichlet vertex) it is P plus the mean-zero harmonic correction, i.e. it keeps the component mean of P.

This replaces the handover's "local mean of coarse vertices" rule for type-0 components by the mean of standard interpolation over the component. Reason: one algebraic formula with no geometric rule; chosen before any evaluation.

Implementation: G_ww is block diagonal over the components of detail vertices linked by high elements (element connectivity, not matrix nonzeros). Each block is solved by sparse LU if nonsingular; singular blocks (rank deficiency 1, constants) by a bordered solve with the mean-zero constraint. Block singularity is decided by the rule (no coarse and no Dirichlet vertex in the element component) and checked numerically.

## 2. Masks and pairs

- Development masks only: channels and barriers, seeds 44000–44007 (16 masks), and the barrier island fixtures 40007, 40018, 40037, 40048 (4 masks). 20 masks × pairs 1–4 = 80 cases. The 90 registered masks (barriers 60000–60911, channels 66000–66014) are not generated.

## 3. What is computed per case

- Sizes, Lemma B counts (|Z|, n_f, n_c, d), number of G_ww blocks by type.
- Residual check: ‖G_ww (Ĵ_H)_f + G_wc‖_max relative to ‖G‖_max.
- Estimates (binary64, not certified) of γ̃²_C(J_H) and of the standard γ²_C(P) at C ∈ {1, 10², 10⁴, 10⁶, 10⁸}; dense for pairs 1–2, Lanczos (eigsh) for pairs 3–4.
- Monotonicity check: γ̃²_C(J_H) nonincreasing over the five contrasts within 10⁻⁸ absolute plus the Lanczos tolerance. A violation is reported as a bug in J_H or the estimator, not as evidence against Theorem M.

## 4. Gate rule (unchanged from the draft protocol, now frozen)

Let w be the worst C = 1 estimate of γ̃²_1(J_H) over the 80 cases.
- If w > 0.90: stop and report; no registered run until discussed.
- Otherwise θ_gate = max(0.80, ⌈(w + 0.05)/0.05⌉ · 0.05), capped at 0.95.

## 5. Not in this pilot

- No certificate. This machine has neither cvxopt nor scikit-sparse (the registered study ran on Kaggle); the pilot is estimate-only. `_shim/` holds stand-ins for `sksparse` and `resource` that raise on any call, so no number can depend on them.
- The exact-pair enclosure (T1). The registered mesh has non-dyadic coordinates, so the stored A_1 is not exact; T1 step 1 needs an enclosure (planned: exact rational assembly from the stored binary64 coordinates).
