"""Shared tools for the example figure and the solver table (Paper 2, NLAA rewrite; 1 Dec 2026).

Illustrative dense binary64 computations, not a registered study and not a certificate.

Mesh, high set, standard prolongation P, detail injection E, PCG and the additive two-level
preconditioner are taken unchanged from the 27 Nov salvage code (byte-identical copies in
salvage_copy/; the assembly below is a line-by-line copy of salvage_copy/pcg.py::setup that also
keeps a_lo and g separately).  Setting: unit square, Dirichlet on the whole boundary, N x N coarse
squares cut along the (2i,2j)-(2i+2,2j+2) diagonal, red refinement (H = 2h), P1; the high set is the
set of fine triangles whose centroid lies in the shape.  Free nodes are kept in natural order
(node id = i*(2N+1)+j); P has identity rows at the free coarse nodes, so every J below is a right
inverse of nodal interpolation in these coordinates.

Maps:
  P    standard prolongation (salvage pcg.setup).
  J_R  Theorem R / explicit repair, right-inverse form (as routeA hbcbs.repairs): coarse hat at
       z in Z -> fine hat at z; for each unanchored fine high component containing free coarse
       nodes, the column of its smallest-id coarse node r -> island indicator minus the coarse hats
       of its other coarse nodes.  Same span as the salvage thmR_space columns (checked).
  J_H  component-harmonic map J_H = P - E pinv(G_ww) (E^T G P)  (paper, Definition def:JH),
       pinv evaluated block by block over the components of detail vertices linked by high fine
       triangles: plain solve on blocks with a coarse or Dirichlet neighbour, bordered (mean-zero)
       solve on type-0 blocks.  Cross-checked against numpy.linalg.pinv of the whole G_ww.
"""
import os, sys
import numpy as np
import scipy.linalg as sla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'salvage_copy'))
import disc                                     # noqa: E402  (salvage copy, unchanged)
from pcg import prec, pcg_iters                 # noqa: E402,F401
from scaling import shapes, hi_set, count       # noqa: E402,F401

SHAPE_ORDER = ['disc r=0.2', 'inclined channel', 'floating bar', '5 discs r=0.08']
assert list(shapes.keys()) == SHAPE_ORDER


class Problem:
    def __init__(self, N, shape_name):
        self.N, self.shape = N, shape_name
        hi = hi_set(N, shapes[shape_name])
        self.hi = hi
        xy, ctri, fine, bnd, cnodes = disc.mesh(N)
        self.xy, self.ctri, self.fine, self.bnd, self.cnodes = xy, ctri, fine, bnd, cnodes
        M = 2 * N; nn = len(xy)
        idx = lambda i, j: i * (M + 1) + j
        hs = set(hi)
        # --- assembly: copy of salvage pcg.setup (A_lo and G kept separately)
        A = np.zeros((nn, nn)); G = np.zeros((nn, nn))
        for (t, k, v) in fine:
            Ke = disc.local_K(xy, v); tgt = G if (t, k) in hs else A
            tgt[np.ix_(v, v)] += Ke
        free = [n for n in range(nn) if n not in bnd]; pos = {n: i for i, n in enumerate(free)}
        self.free, self.pos = free, pos
        self.Alo = A[np.ix_(free, free)]
        self.G = G[np.ix_(free, free)]
        cfree = [z for z in cnodes if z not in bnd]; cpos = {z: j for j, z in enumerate(cfree)}
        P = np.zeros((len(free), len(cfree)))
        for p in range(M + 1):
            for q in range(M + 1):
                n = idx(p, q)
                if n not in pos: continue
                if p % 2 == 0 and q % 2 == 0: par = [(p, q)]
                elif p % 2 == 1 and q % 2 == 0: par = [(p - 1, q), (p + 1, q)]
                elif p % 2 == 0 and q % 2 == 1: par = [(p, q - 1), (p, q + 1)]
                else: par = [(p - 1, q - 1), (p + 1, q + 1)]
                w = 1.0 / len(par)
                for (a, b) in par:
                    z = idx(a, b)
                    if z in cpos: P[pos[n], cpos[z]] += w
        cset = set(cnodes); dfree = [n for n in free if n not in cset]
        E = np.zeros((len(free), len(dfree)))
        for j, n in enumerate(dfree): E[pos[n], j] = 1
        self.cfree, self.cpos, self.dfree, self.P, self.E = cfree, cpos, dfree, P, E
        self.ci = np.array([pos[z] for z in cfree]); self.di = np.array([pos[n] for n in dfree])
        self._counts()
        self.JR = self._build_JR()
        self.JH, self.JH_info = self._build_JH()

    # ------------------------------------------------------------------ counts
    def _counts(self):
        hs = set(self.hi)
        hiF = [v for (t, k, v) in self.fine if (t, k) in hs]
        hiC = [self.ctri[t] for t in sorted(set(t for (t, k) in hs))]
        self.hiF = hiF

        def comps(els):
            par = {}

            def f(x):
                while par[x] != x: par[x] = par[par[x]]; x = par[x]
                return x
            for e in els:
                for v in e: par.setdefault(v, v)
                for v in e[1:]: par[f(v)] = f(e[0])
            cs = {}
            for v in par: cs.setdefault(f(v), set()).add(v)
            return list(cs.values())
        fc, cc = comps(hiF), comps(hiC)
        vF = set(v for e in hiF for v in e); vC = set(v for e in hiC for v in e)
        cset = set(self.cfree)
        self.Z = [z for z in self.cfree if z in vC and z not in vF]
        self.fine_comps = fc
        self.n_f = sum(1 for c in fc if not (c & self.bnd) and (c & cset))
        self.n_c = sum(1 for c in cc if not (c & self.bnd))
        self.n_floating_fine = sum(1 for c in fc if not (c & self.bnd))
        self.d = len(self.Z) + self.n_f - self.n_c
        self.n_hi_fine = len(hiF)

    def counts(self):
        return dict(Z=len(self.Z), n_f=self.n_f, n_c=self.n_c, d=self.d, n_floating_fine=self.n_floating_fine,
                    n_high_fine_triangles=self.n_hi_fine, n_fine_components=len(self.fine_comps),
                    n_free=len(self.free), n_coarse_free=len(self.cfree), n_detail=len(self.dfree))

    # ------------------------------------------------------------------ J_R
    def _build_JR(self):
        P, pos, cpos = self.P, self.pos, self.cpos
        JR = P.copy()
        for z in self.Z:
            JR[:, cpos[z]] = 0.0; JR[pos[z], cpos[z]] = 1.0
        self.islands = []
        for c in self.fine_comps:
            if c & self.bnd: continue
            cn = [z for z in self.cfree if z in c]
            if not cn: continue
            r = cn[0]
            col = np.zeros(len(self.free))
            for v in c: col[pos[v]] = 1.0
            for z in cn[1:]: col -= P[:, cpos[z]]
            JR[:, cpos[r]] = col
            self.islands.append((r, cn))
        return JR

    def JR_salvage_span(self):
        """Columns exactly as salvage thmR.py::thmR_space (indicator replaces the representative hat)."""
        Pm = self.P.copy()
        for z in self.Z:
            Pm[:, self.cpos[z]] = 0; Pm[self.pos[z], self.cpos[z]] = 1.0
        for c in self.fine_comps:
            if c & self.bnd: continue
            cn = [z for z in self.cfree if z in c]
            if not cn: continue
            u = np.zeros(len(self.free))
            for v in c: u[self.pos[v]] = 1.0
            Pm[:, self.cpos[cn[0]]] = u
        return Pm

    # ------------------------------------------------------------------ J_H
    def detail_blocks(self):
        """Components of the detail vertices linked by high fine triangles; each with its type-0 flag
        (no free coarse vertex and no Dirichlet vertex in any high triangle touching the block)."""
        dset = set(self.dfree); dl = {n: j for j, n in enumerate(self.dfree)}
        par = {}

        def f(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        nbr = {}
        for e in self.hiF:
            dv = [v for v in e if v in dset]
            for v in dv: par.setdefault(v, v); nbr.setdefault(v, set()).update(e)
            for v in dv[1:]: par[f(v)] = f(dv[0])
        groups = {}
        for v in par: groups.setdefault(f(v), []).append(v)
        out = []
        for vs in groups.values():
            vs = sorted(vs)
            touched = set().union(*[nbr[v] for v in vs])
            anchored = any((u in self.bnd) or (u in self.cpos) for u in touched)
            out.append((np.array([dl[v] for v in vs]), not anchored))
        return out

    def _build_JH(self):
        P, E, G = self.P, self.E, self.G
        Gww = E.T @ G @ E
        R = E.T @ G @ P                                   # E^T G P = G_wc + G_ww P_f
        Y = np.zeros((len(self.dfree), len(self.cfree)))
        blocks = self.detail_blocks()
        n0 = 0
        for idx, type0 in blocks:
            Gb = Gww[np.ix_(idx, idx)]; rb = R[idx]
            if type0:
                n0 += 1
                one = np.ones((len(idx), 1))
                Bm = np.block([[Gb, one], [one.T, np.zeros((1, 1))]])
                Y[idx] = np.linalg.solve(Bm, np.vstack([rb, np.zeros((1, rb.shape[1]))]))[:-1]
            else:
                Y[idx] = sla.solve(Gb, rb, assume_a='pos')
        JH = P - E @ Y
        # checks
        sc = np.abs(G).max()
        resid = np.abs(E.T @ G @ JH).max() / sc            # G_ww (J_H)_f + G_wc in nodal coordinates
        right_inv = np.abs(JH[self.ci] - np.eye(len(self.cfree))).max()
        JH_pinv = P - E @ (np.linalg.pinv(Gww, rcond=1e-10, hermitian=True) @ R)
        in_blocks = np.zeros(len(self.dfree), bool)
        for idx, _ in blocks: in_blocks[idx] = True
        zero_rows_ok = bool(np.all(np.abs(Gww[~in_blocks]).max(initial=0.0) == 0.0))
        info = dict(n_blocks=len(blocks), n_type0_blocks=n0, max_block=int(max([len(i) for i, _ in blocks], default=0)),
                    resid_rel_GwwJf_plus_Gwc=float(resid), right_inverse_err=float(right_inv),
                    max_abs_diff_vs_full_pinv=float(np.abs(JH - JH_pinv).max()),
                    Gww_rows_outside_blocks_zero=zero_rows_ok,
                    max_abs_JH_minus_P=float(np.abs(JH - P).max()))
        return JH, info

    # ------------------------------------------------------------------ algebra
    def A(self, C):
        return self.Alo + C * self.G

    def schur(self, A):
        c, d = self.ci, self.di
        X = sla.solve(A[np.ix_(d, d)], A[np.ix_(d, c)], assume_a='pos')
        S = A[np.ix_(c, c)] - A[np.ix_(c, d)] @ X
        return 0.5 * (S + S.T)


def sym(M):
    return 0.5 * (M + M.T)


def mus(S, A, J):
    """All mu_k = eigenvalues of the pencil (S, J^T A J) in increasing order, computed as 1/nu with nu the
    eigenvalues of (J^T A J, S) (accurate for the smallest mu at large C: S is the well-conditioned B matrix).
    Also returns the direct eigh(S, J^T A J) values for a cross-check."""
    B = sym(J.T @ A @ J)
    nu = sla.eigh(B, S, eigvals_only=True)
    mu = np.sort(1.0 / nu)
    mu_direct = sla.eigh(S, B, eigvals_only=True)
    return mu, mu_direct


def gamma2(S, A, J):
    """gamma~^2_C(J) = 1 - lambda_min(S, J^T A J) (cosine identity). Returns (gamma2, mu_min, mu_min_direct)."""
    mu, mud = mus(S, A, J)
    return 1.0 - mu[0], mu[0], mud[0]


def kappa_additive(A, J, E):
    """Independent spectral check for B^{-1} = J (J^T A J)^{-1} J^T + E (E^T A E)^{-1} E^T (direct sum):
    the eigenvalues of B^{-1}A are those of the pencil (T^T A T, D), T = [J E], D = blockdiag.
    lambda_max from that pencil, lambda_min as 1/max eig of the reversed pencil (D, T^T A T)."""
    T = np.hstack([J, E]); M = sym(T.T @ A @ T)
    nc = J.shape[1]
    D = np.zeros_like(M); D[:nc, :nc] = M[:nc, :nc]; D[nc:, nc:] = M[nc:, nc:]
    lmax = sla.eigh(M, D, eigvals_only=True)[-1]
    lmin = 1.0 / sla.eigh(D, M, eigvals_only=True)[-1]
    return float(lmax), float(lmin)


def kappa_schwarz(A, Binv):
    L = np.linalg.cholesky(sym(Binv))
    ev = np.linalg.eigvalsh(sym(L.T @ A @ L))
    return float(ev[-1]), float(ev[0])


def schwarz_prec(A, P):
    """Standard two-level additive Schwarz, exactly as salvage compare_std.py: P A_H^{-1} P^T + diag(A)^{-1}."""
    return P @ np.linalg.inv(P.T @ A @ P) @ P.T + np.diag(1 / np.diag(A))
