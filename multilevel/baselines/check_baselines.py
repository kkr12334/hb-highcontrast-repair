"""Sanity checks of the baseline implementation; writes CHECKS.json (exploratory, NOT registered).
  1. decomposition: every free node interior to >= 1 subdomain; sum_i R_i^T D_i R_i = I
  2. masks reproducible from their seeds
  3. preconditioners symmetric and positive on random vectors (N = 32, F1 seed 0, C = 1e8)
  4. GenEO reduced pencil: (v_I, v_G = -A_GG^{-1} A_GI v_I) satisfies the full pencil A^Neu v = lam D A D v
     (normwise backward error ||r|| / ((||A^Neu|| + |lam| ||DAD||) ||v||))
  5. hand-written PCG vs scipy.sparse.linalg.cg iteration counts (same preconditioner, rtol 1e-8)
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_lib  # noqa: E402
import bl_lib  # noqa: E402

out = {}
rng = np.random.default_rng(1)

# 1 decomposition
for N in (32, 64, 128):
    m = sc_lib.Mesh(N)
    dec = bl_lib.Decomposition(m)
    D = sp.diags(np.concatenate([1.0 / dec.mult[s['I']] for s in dec.subs]))
    PoU = dec.RT @ D @ dec.R
    out[f'decomposition_N{N}'] = dict(info=dec.info(), min_mult=int(dec.mult.min()),
                                      pou_max_dev_from_I=float(abs(PoU - sp.eye(dec.nf)).max()))

# 2 masks
N = 32
m = sc_lib.Mesh(N)
dec = bl_lib.Decomposition(m)
mk = {}
for fam in bl_lib.FAMILIES:
    for s in (0, 1):
        h1 = bl_lib.make_mask(sc_lib, m, fam, N, s); h2 = bl_lib.make_mask(sc_lib, m, fam, N, s)
        mk[f'{fam}_s{s}'] = dict(seed=bl_lib.mask_seed(fam, N, s), n_high=int(h1.sum()), reproducible=bool((h1 == h2).all()))
out['masks_N32'] = mk

# 3 symmetry / positivity
high = bl_lib.make_mask(sc_lib, m, 'F1', N, 0)
C = 1e8
kappa = np.where(high, C, 1.0)
A = m.stiffness(kappa).tocsr(); A.eliminate_zeros()
nf = A.shape[0]
u, v = rng.standard_normal(nf), rng.standard_normal(nf)
import pyamg  # noqa: E402
precs = {}
precs['as2_p1'] = bl_lib.make_as2(dec, A, m.P)[0]
precs['geneo_tau0.1'] = bl_lib.make_geneo(dec, m, kappa, A, 0.1)[0]
precs['amg_sa'] = pyamg.smoothed_aggregation_solver(A).aspreconditioner().matvec
precs['amg_rs'] = pyamg.ruge_stuben_solver(A).aspreconditioner().matvec
sym = {}
for k, M in precs.items():
    Mu, Mv = M(u), M(v)
    sym[k] = dict(rel_asym=float(abs(u @ Mv - v @ Mu) / (np.linalg.norm(u) * np.linalg.norm(Mv))),
                  min_rayleigh_over_10_vectors=float(min((w @ M(w)) / (w @ w) for w in rng.standard_normal((10, nf)))))
out['symmetry_N32_F1_s0_C1e8'] = sym

# 4 GenEO reduced pencil on one floating subdomain (interior one) and one boundary subdomain
T = m.tris
Ke = np.einsum('tka,tla->tkl', m.G, m.G) * (m.area * kappa)[:, None, None]
pen = {}
for idx in (0, 5):
    s = dec.subs[idx]
    CL, I, el = s['CL'], s['I'], s['el']
    lf = dec.loc[T[el]]; valid = lf >= 0
    p = np.searchsorted(CL, np.where(valid, lf, 0))
    Aneu = np.zeros((len(CL), len(CL)))
    for a in range(3):
        for c in range(3):
            q = valid[:, a] & valid[:, c]
            np.add.at(Aneu, (p[q, a], p[q, c]), Ke[el][q, a, c])
    ip = np.searchsorted(CL, I); isI = np.zeros(len(CL), bool); isI[ip] = True; gp = np.where(~isI)[0]
    d = 1.0 / dec.mult[I]
    Adir = A[I][:, I].toarray()
    Bfull = np.zeros_like(Aneu); Bfull[np.ix_(ip, ip)] = d[:, None] * Adir * d[None, :]
    S = Aneu[np.ix_(ip, ip)] - Aneu[np.ix_(ip, gp)] @ np.linalg.solve(Aneu[np.ix_(gp, gp)], Aneu[np.ix_(gp, ip)])
    B = Bfull[np.ix_(ip, ip)]
    sc = 1 / np.sqrt(np.diag(B))
    w, V = sla.eigh(0.5 * (sc[:, None] * S * sc + (sc[:, None] * S * sc).T), sc[:, None] * B * sc, subset_by_index=[0, 9])
    res = []
    nA, nB = np.linalg.norm(Aneu, 2), np.linalg.norm(Bfull, 2)
    for j in range(10):
        vI = sc * V[:, j]
        vfull = np.zeros(len(CL)); vfull[ip] = vI
        vfull[gp] = -np.linalg.solve(Aneu[np.ix_(gp, gp)], Aneu[np.ix_(gp, ip)] @ vI)
        r = Aneu @ vfull - w[j] * Bfull @ vfull
        res.append(float(np.linalg.norm(r) / ((nA + abs(w[j]) * nB) * np.linalg.norm(vfull))))
    ev = np.linalg.eigvalsh(Aneu)
    pen[f'sub{idx}_box{s["box"]}'] = dict(lambdas=[float(x) for x in w], max_normwise_backward_error_full_pencil=max(res),
                                         neumann_matrix_eig_min=float(ev[0]), neumann_matrix_eig_2nd=float(ev[1]),
                                         neumann_matrix_eig_max=float(ev[-1]))
out['geneo_pencil_N32_F1_s0_C1e8'] = pen

# 5 PCG vs scipy cg
b = bl_lib.rhs(N, nf)
cmp = {}
for k in ('as2_p1', 'amg_rs'):
    M = precs[k]
    it_mine = bl_lib.pcg(A, b, M)[1]
    cnt = [0]
    xs, info = spla.cg(A, b, rtol=1e-8, atol=0.0, maxiter=2000, M=spla.LinearOperator(A.shape, matvec=M),
                       callback=lambda xk: cnt.__setitem__(0, cnt[0] + 1))
    cmp[k] = dict(pcg_iterations=int(it_mine), scipy_cg_iterations=int(cnt[0]), scipy_info=int(info))
out['pcg_vs_scipy_N32_F1_s0_C1e8'] = cmp

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CHECKS.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
