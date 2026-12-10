"""Add J_* (a_lo-optimal member of the admissible class, Kaushik's closed form) to the N = 8 channel example
(2 Dec 2026; illustrative binary64). J_* = J_H - E Z0 (Z0^T Lww Z0)^{-1} Z0^T Lw. J_H with Z0 a basis of ker G_ww.
Writes example_jstar.json (same C grid as example_channel.json); checks J_* <= J_H for all C, monotonicity,
and gamma2_C(J_*) <= k1/(k1+C)."""
import json, os, sys
import numpy as np, scipy.linalg as sla
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from hbtools import Problem, mus  # noqa: E402
N, SHAPE = 8, 'inclined channel'; CS = 10.0 ** (np.arange(33) / 4.0)
pr = Problem(N, SHAPE); c, d = pr.ci, pr.di
L = pr.Alo; G = pr.G; Lww = L[np.ix_(d, d)]; Gww = G[np.ix_(d, d)]
w, V = np.linalg.eigh(Gww); tol = 1e-12 * w.max()
Z0 = V[:, w <= tol]                                   # orthonormal basis of ker G_ww (dense; small example)
JH = pr.JH; E = pr.E
Y = np.linalg.solve(Z0.T @ Lww @ Z0, Z0.T @ (E.T @ L @ JH))
Js = JH - E @ (Z0 @ Y)
Z1 = V[:, w > tol]; Pr = np.eye(len(d)) - Z0 @ np.linalg.solve(Z0.T @ Lww @ Z0, Z0.T @ Lww)
B = Pr @ Z1; k1 = float(sla.eigh(B.T @ Lww @ B, Z1.T @ Gww @ Z1, eigvals_only=True)[-1])
rows = []
for C in CS:
    A = pr.A(C); S = pr.schur(A)
    rows.append(dict(C=float(C), gamma2_JH=float(1 - mus(S, A, JH)[0][0]), gamma2_Jstar=float(1 - mus(S, A, Js)[0][0]),
                     bound=k1 / (k1 + C)))
gs = np.array([r['gamma2_Jstar'] for r in rows]); gh = np.array([r['gamma2_JH'] for r in rows])
out = dict(doc=__doc__, dim_W0=int(Z0.shape[1]), kappa1=k1,
           resid_g=float(np.abs(G[d] @ Js).max() / np.abs(G).max()),
           resid_alo_orth=float(np.abs(Z0.T @ (L[d] @ Js)).max() / np.abs(L).max()),
           Jstar_le_JH=bool(np.all(gs <= gh + 1e-12)), Jstar_monotone=bool(np.all(np.diff(gs) <= 1e-12)),
           bound_holds=bool(all(r['gamma2_Jstar'] <= r['bound'] + 1e-12 for r in rows)), sweep=rows)
json.dump(out, open(os.path.join(HERE, 'example_jstar.json'), 'w'), indent=1)
print({k: v for k, v in out.items() if k not in ('sweep', 'doc')}, 'J* at C=1 %.4f, 1e8 %.2e; JH %.4f %.4f' % (gs[0], gs[-1], gh[0], gh[-1]))
