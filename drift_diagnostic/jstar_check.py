"""Exact J_* (Kaushik's closed form, 2 Dec 2026; exploratory, binary64, not certified).
J_* = J_H - E Z0 (Z0^T Lww Z0)^{-1} Z0^T Lw. J_H, Z0 = unit vectors at detail nodes with zero G_ww row + indicator of each
type-0 block.  Checks: (i) G_ww J*_f + G_wc = 0; (ii) Z0^T Lw. J_* = 0 (a_lo-orthogonality to W_0);
(iii) gamma2_C(J_*) <= gamma2_C(J_H) for C in CS; (iv) monotone in C; (v) small cases: gamma2_C(J_*) <= k1/(k1+C), k1 dense.
Cases: registered barriers 60165 pairs 1-3 and development barriers 40037 pair 2 (sparse pipeline);
dense random family F3 (route A) N = 8, 16, 32, five masks each; the N = 8 anchored channel (example)."""
import os, sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline', 'ext', 'ir', 'jh_c1_2026-11-30'))
import _env  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline', 'ext', 'ir', 'confirm'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'route_a'))
CS = [1.0, 1e2, 1e4, 1e8]

def z0_basis(Gww, blocks_singular_idx):
    Gww = sp.csr_matrix(Gww); nW = Gww.shape[0]
    zero = np.nonzero(np.asarray(abs(Gww).sum(1)).ravel() == 0)[0]   # value-based: stored explicit zeros occur
    cols = [sp.csr_matrix((np.ones(len(zero)), (zero, np.arange(len(zero)))), shape=(nW, len(zero)))]
    for idx in blocks_singular_idx:
        cols.append(sp.csr_matrix((np.ones(len(idx)), (idx, np.zeros(len(idx), int))), shape=(nW, 1)))
    return sp.hstack(cols).tocsc()

def jstar(JH, Alo, nH, Z0):
    L = sp.csr_matrix(Alo); Lww = L[nH:, nH:]; Lw = L[nH:, :]
    M0 = (Z0.T @ Lww @ Z0).tocsc()
    R = Z0.T @ (Lw @ JH)
    R = R.toarray() if sp.issparse(R) else R
    Y = spla.splu(M0).solve(R)
    JHd = JH.toarray() if sp.issparse(JH) else np.array(JH)
    Js = JHd.copy(); Js[nH:] -= Z0 @ Y
    return Js

def schur(A, nH):
    A = sp.csc_matrix(A); Afc = A[nH:, :nH]; lu = spla.splu(A[nH:, nH:].tocsc())
    S = A[:nH, :nH].toarray() - Afc.T @ lu.solve(Afc.toarray()); return 0.5 * (S + S.T)

def g2(A, J, S):
    A = sp.csr_matrix(A); K = J.T @ (A @ J); K = 0.5 * (K + K.T)
    return float(1 - sla.eigh(S, K, eigvals_only=True, subset_by_index=[0, 0])[0])

def kappa1(Alo, G, nH, Z0):
    L = np.asarray(sp.csr_matrix(Alo)[nH:, nH:].todense()); Gw = np.asarray(sp.csr_matrix(G)[nH:, nH:].todense())
    Z = Z0.toarray(); M0 = Z.T @ L @ Z
    Pr = np.eye(L.shape[0]) - Z @ np.linalg.solve(M0, Z.T @ L)       # a_lo-projection onto W_1 along W_0
    w, V = np.linalg.eigh(Gw); Z1 = V[:, w > 1e-12 * w.max()]        # complement of ker G_ww
    B = Pr @ Z1; A1 = B.T @ L @ B; G1 = Z1.T @ Gw @ Z1
    return float(sla.eigh(0.5 * (A1 + A1.T), 0.5 * (G1 + G1.T), eigvals_only=True)[-1])

def analyse(name, Alo, G, P, JH, nH, sing_idx, small):
    Gww = sp.csr_matrix(G)[nH:, nH:]; Z0 = z0_basis(Gww, sing_idx)
    Js = jstar(JH, Alo, nH, Z0)
    Gm = sp.csr_matrix(G)
    r1 = float(np.abs(Gm[nH:, :] @ Js).max() / abs(Gm).max())
    r2 = float(np.abs(Z0.T @ (sp.csr_matrix(Alo)[nH:, :] @ Js)).max() / abs(sp.csr_matrix(Alo)).max())
    out = dict(case=name, dimW0=int(Z0.shape[1]), resid_g=r1, resid_alo_orth=r2, JH={}, Jstar={})
    JHd = JH.toarray() if sp.issparse(JH) else np.array(JH)
    for C in CS:
        A = (sp.csr_matrix(Alo) + C * Gm); S = schur(A, nH)
        out['JH'][f'{C:g}'] = g2(A, JHd, S); out['Jstar'][f'{C:g}'] = g2(A, Js, S)
    gs = [out['Jstar'][f'{C:g}'] for C in CS]
    out['Jstar_le_JH_all_C'] = all(out['Jstar'][k] <= out['JH'][k] + 1e-12 for k in out['JH'])
    out['Jstar_monotone'] = all(gs[i + 1] <= gs[i] + 1e-12 for i in range(len(gs) - 1))
    if small:
        k1 = kappa1(Alo, G, nH, Z0); out['kappa1'] = k1
        out['bound_holds_all_C'] = all(out['Jstar'][f'{C:g}'] <= k1 / (k1 + C) + 1e-12 for C in CS)
        out['bound_at_C'] = {f'{C:g}': k1 / (k1 + C) for C in CS}
    print(json.dumps(out), flush=True); return out

res = []
# ---- registered / development (sparse pipeline)
import confirm_inputs as CI, gateA_lib as L, gateA_dev as D, jh
for fam, s, j, mode in [('barriers', 60165, 3, 'confirmation'), ('barriers', 60165, 2, 'confirmation'),
                        ('barriers', 60165, 1, 'confirmation'), ('barriers', 40037, 2, 'development')]:
    G = L.view_for(fam, 1e2); mask = CI.mask_of(fam, s, mode); st = D.structure(G, j); nH, nF = st.nH, st.nF
    Alo, Ag = jh.pair_matrices(G, mask, j); bl = jh.detail_blocks(G, mask, j, nH, nF)
    JH, _ = jh.build_JH(st.P, Ag, nH, bl)
    res.append(analyse(f'{fam}|{s}|{j}', Alo, Ag, st.P, JH, nH, [idx for idx, sg in bl if sg], small=False))
if 'registered_only' in sys.argv:
    json.dump(res, open('jstar_check_registered.json', 'w'), indent=1); sys.exit()
# ---- structured: F3 and the N = 8 channel
from hbcbs import Mesh
from run_families import f3_mask
from scipy.sparse.csgraph import connected_components
def structured(m, high, name, small):
    fr = np.where(m.free)[0]; loc = {g: k for k, g in enumerate(fr)}
    c = np.array([loc[g] for g in m.cidx]); f = np.array([loc[g] for g in m.fidx]); order = np.concatenate([c, f]); nH = len(c)
    Alo = sp.csr_matrix(m.stiffness(np.where(high, 0.0, 1.0)).toarray()[np.ix_(order, order)])
    Gd = m.stiffness(np.where(high, 1.0, 0.0)).toarray()[np.ix_(order, order)]; G = sp.csr_matrix(Gd)
    P = np.asarray(m.P.todense())[order]; Gww = Gd[nH:, nH:]; Gwc = Gd[nH:, :nH]
    JH = P.copy(); JH[nH:] = P[nH:] - np.linalg.pinv(Gww, rcond=1e-12, hermitian=True) @ (Gwc + Gww @ P[nH:])
    # singular blocks: components of the detail graph of nonzero G_ww rows whose block is singular
    nz = np.nonzero(np.abs(Gww).sum(1) > 0)[0]
    adj = sp.csr_matrix((np.abs(Gww) > 0).astype(float))
    ncomp, lab = connected_components(adj[nz][:, nz], directed=False)
    sing = []
    for k in range(ncomp):
        idx = nz[lab == k]; blk = Gww[np.ix_(idx, idx)]
        if np.abs(blk @ np.ones(len(idx))).max() < 1e-12 * np.abs(blk).max(): sing.append(idx)
    return analyse(name, Alo, G, P, JH, nH, sing, small)
for N in (8, 16, 32):
    m = Mesh(N)
    for s in range(5):
        res.append(structured(m, f3_mask(m, np.random.default_rng(7000 * N + s)), f'F3|N{N}|{s}', small=(N <= 16)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'example_solver'))
json.dump(res, open('jstar_check.json', 'w'), indent=1)
