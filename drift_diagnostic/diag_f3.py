"""Exploratory (2 Dec 2026): dense random family F3 (route A), C = 1. J_H by the paper's definition (pinv on G_ww),
J_inf (C->inf limit of the a_C-harmonic extension), and where a_lo(J_H v*) sits for the worst v*."""
import os, sys, json, numpy as np, scipy.linalg as sla
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'route_a'))
from hbcbs import Mesh, components
from run_families import f3_mask
res = []
for N in (8, 16, 32):
    m = Mesh(N); fr = np.where(m.free)[0]; loc = {g: k for k, g in enumerate(fr)}
    c = np.array([loc[g] for g in m.cidx]); f = np.array([loc[g] for g in m.fidx]); order = np.concatenate([c, f]); nH = len(c)
    for s in range(5):
        high = f3_mask(m, np.random.default_rng(7000 * N + s))
        Alo = m.stiffness(np.where(high, 0.0, 1.0)).toarray()[np.ix_(order, order)]
        G = m.stiffness(np.where(high, 1.0, 0.0)).toarray()[np.ix_(order, order)]
        A1 = Alo + G
        P = np.asarray(m.P.todense())[order]          # free fine (coarse-first) <- free coarse
        Gww, Gwc = G[nH:, nH:], G[nH:, :nH]
        JH = P.copy(); JH[nH:] = P[nH:] - np.linalg.pinv(Gww, rcond=1e-12, hermitian=True) @ (Gwc + Gww @ P[nH:])
        Cb = 1e10; Ji = np.vstack([np.eye(nH), -np.linalg.solve(Alo[nH:, nH:] + Cb * Gww, Alo[nH:, :nH] + Cb * Gwc)])
        S = A1[:nH, :nH] - A1[:nH, nH:] @ np.linalg.solve(A1[nH:, nH:], A1[nH:, :nH]); S = (S + S.T) / 2
        def g2(J):
            K = J.T @ A1 @ J; w, V = sla.eigh(S, (K + K.T) / 2, subset_by_index=[0, 0]); return 1 - w[0], V[:, 0]
        gH, v = g2(JH); gI, _ = g2(Ji)
        # element energies of J_H v on low triangles; components of high triangles
        u = np.zeros(m.n); u[fr[order]] = JH @ v
        comps = components(m, high); lab = -np.ones(m.n, int)
        for k, (ts, vs) in enumerate(comps):
            for x in vs: lab[x] = k
        e = np.zeros(len(m.tris)); n2 = np.zeros(len(m.tris), bool)
        for t, tri in enumerate(m.tris):
            if high[t]: continue
            xy = m.xy[tri]; d1 = xy[1] - xy[0]; d2 = xy[2] - xy[0]; ar = abs(d1[0] * d2[1] - d1[1] * d2[0]) / 2
            fv = u[tri]; gx = ((fv[1] - fv[0]) * d2[1] - (fv[2] - fv[0]) * d1[1]) / (2 * ar); gy = (-(fv[1] - fv[0]) * d2[0] + (fv[2] - fv[0]) * d1[0]) / (2 * ar)
            e[t] = ar * (gx * gx + gy * gy); n2[t] = len({lab[x] for x in tri if lab[x] >= 0}) >= 2
        r = dict(N=N, seed=s, gamma2_1_JH=float(gH), gamma2_1_Jinf=float(gI), share_alo_on_lo_elems_touching_2plus_comps=float(e[n2].sum() / e.sum()),
                 frac_lo_elems_touching_2plus=float(n2.sum() / (~high).sum()))
        print(r, flush=True); res.append(r)
json.dump(res, open('diag_f3.json', 'w'), indent=1)
