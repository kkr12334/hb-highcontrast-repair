"""Post-hoc diagnostic (2 Dec 2026, exploratory, not registered): where does a_lo(J_H v*) concentrate for the worst
direction v* at C = 1, and how does J_H compare with J_inf (the C -> infinity limit of the a_C-harmonic extension,
= argmin of a_lo over the admissible class)?  Cases: registered barriers 60165 pair 3 (worst of Study B) and pairs 1-2,
plus development barriers 40037 pair 2.  Usage: python diag.py OUT.json"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline', 'ext', 'ir', 'jh_c1_2026-11-30'))
import _env  # noqa
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline', 'ext', 'ir', 'confirm'))
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, scipy.linalg as sla
import confirm_inputs as CI, gateA_lib as L, gateA_dev as D, jh

def schur(A, nH):
    A = sp.csc_matrix(A); Afc = A[nH:, :nH]; lu = spla.splu(A[nH:, nH:].tocsc())
    S = A[:nH, :nH].toarray() - Afc.T @ lu.solve(Afc.toarray()); return 0.5 * (S + S.T)

def J_inf(Alo, Ag, P, nH):
    """argmin a_lo(u) s.t. Pi u = v and G_ww u_f + G_wc v = 0: KKT on detail coords, minimal-norm multipliers."""
    Alo = sp.csr_matrix(Alo); Ag = sp.csr_matrix(Ag)
    Lff = Alo[nH:, nH:]; Lfc = Alo[nH:, :nH]; Gww = Ag[nH:, nH:]; Gwc = Ag[nH:, :nH]
    nW = Lff.shape[0]
    # penalty form: limit of (Lff + C Gww) u_f = -(Lfc + C Gwc) v as C -> inf, evaluated at C = 1e10 (O(1/C) error)
    C = 1e10
    lu = spla.splu((Lff + C * Gww).tocsc())
    Uf = -lu.solve((Lfc + C * Gwc).toarray())
    return np.vstack([np.eye(nH), Uf])

def gam(A, J, S):
    K = J.T @ (A @ J); K = 0.5 * (K + K.T)
    w, V = sla.eigh(S, K, subset_by_index=[0, 0]); return 1 - w[0], V[:, 0]

def run(fam, s, j, mode):
    G = L.view_for(fam, 1e2); mask = CI.mask_of(fam, s, mode)
    st = D.structure(G, j); nH, nF = st.nH, st.nF
    Alo, Ag = jh.pair_matrices(G, mask, j); A1 = (Alo + Ag).tocsr()
    bl = jh.detail_blocks(G, mask, j, nH, nF); JH, _ = jh.build_JH(st.P, Ag, nH, bl); JH = JH.toarray()
    S = schur(A1, nH)
    gH, v = gam(A1, JH, S)
    Ji = J_inf(Alo, Ag, st.P, nH)
    gI1, _ = gam(A1, Ji, S)
    gI = {}
    for C in (1e2, 1e4, 1e8):
        AC = (Alo + C * Ag).tocsr(); gI[f'{C:g}'] = gam(AC, Ji, schur(AC, nH))[0]
    # energy split of the worst direction: a_lo(J_H v) vs a_1-minimal extension
    u = JH @ v; Alo_ = sp.csr_matrix(Alo)
    lu = spla.splu(sp.csc_matrix(A1[nH:, nH:])); umin = np.concatenate([v, -lu.solve(A1[nH:, :nH] @ v)])
    # per-element a_lo energy of J_H v on low elements, classified by how many distinct high components touch it
    lev = j + 1; el = G.elem[lev]; loc = G.loc[lev]
    he = L.hi_elements_mask(G, mask, lev); _, lab, _ = L.components(G, lev, he)
    from enclose import ExactMesh  # noqa (not used)
    X = G.coords[el]; d1 = X[:, 1] - X[:, 0]; d2 = X[:, 2] - X[:, 0]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    # nodal values (Dirichlet = 0); for pairs < L_k this is the level-(j+1) P1 field: energy per level-(j+1) element
    vals = np.zeros(len(G.coords)); glob = G.H.nodes[lev]; vals[glob] = u
    valsm = np.zeros(len(G.coords)); valsm[glob] = umin
    def elem_energy(vv):
        f = vv[el]; gx = (f[:, 1] - f[:, 0]) * d2[:, 1] - (f[:, 2] - f[:, 0]) * d1[:, 1]
        gy = -(f[:, 1] - f[:, 0]) * d2[:, 0] + (f[:, 2] - f[:, 0]) * d1[:, 0]
        return (gx ** 2 + gy ** 2) / (4 * area)
    # low fraction per level-(j+1) element = share of its L_k children that are low
    m = G.Lk - lev
    lofrac = (1 - np.add.reduceat(mask.astype(float), np.arange(0, len(mask), 4 ** m)) / 4 ** m) if m > 0 else (~mask).astype(float)
    eH = elem_energy(vals) * lofrac; eM = elem_energy(valsm) * lofrac
    comps = [set(int(c) for c in lab[e] if c >= 0) for e in el]
    ncomp = np.array([len(c) for c in comps])
    allhi = np.array([bool(np.all(lab[e] >= 0)) for e in el])
    out = dict(case=f'{fam}|{s}|{j}', mode=mode, d=L.analysis(G, mask, j)['d'], gamma2_1_JH=gH, gamma2_1_Jinf=gI1,
               gamma2_C_Jinf=gI, alo_JH_v=float(eH.sum()), alo_min_ext_v=float(eM.sum()),
               share_alo_JH_on_elements_touching_2plus_components=float(eH[ncomp >= 2].sum() / eH.sum()),
               share_alo_min_on_same=float(eM[ncomp >= 2].sum() / max(eM.sum(), 1e-300)),
               frac_elements_touching_2plus=float((ncomp >= 2).mean()),
               share_alo_JH_on_low_elements_all_vertices_high=float(eH[allhi].sum() / eH.sum()),
               share_alo_min_on_same_allhi=float(eM[allhi].sum() / max(eM.sum(), 1e-300)),
               frac_low_energy_elements_all_vertices_high=float(((lofrac > 0) & allhi).sum() / max((lofrac > 0).sum(), 1)),
               top10_alo_JH_elements_ncomp=[int(ncomp[i]) for i in np.argsort(-eH)[:10]])
    print(out, flush=True); return out

if __name__ == '__main__':
    res = [run('barriers', 60165, 3, 'confirmation'), run('barriers', 60165, 2, 'confirmation'),
           run('barriers', 60165, 1, 'confirmation'), run('barriers', 40037, 2, 'development')]
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
