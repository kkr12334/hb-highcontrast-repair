"""Comparison baselines for the high-contrast P1 diffusion problems of sc_lib.Mesh (exploratory, NOT registered).

Problem (identical to the main multilevel study): m = sc_lib.Mesh(N) (unit square, Dirichlet on the whole boundary,
fine grid 2N x 2N, each square cut along the (i,j)-(i+1,j+1) diagonal, P1), free nodes np.where(m.free)[0] in natural
order, A = m.stiffness(np.where(high, C, 1.0)).

Preconditioners (all symmetric positive definite, used in the same hand-written PCG):
  jacobi        diag(A)^{-1}
  as2_p1        two-level additive Schwarz, exact local Dirichlet solves, coarse space = m.P (standard P1 hats)
  geneo_tauX    two-level additive Schwarz, same local solves, GenEO coarse space (Spillane et al. 2014) with
                threshold tau = X, at most `cap` vectors per subdomain
  amg_sa        pyamg.smoothed_aggregation_solver(A).aspreconditioner(cycle='V')   (pyamg defaults)
  amg_rs        pyamg.ruge_stuben_solver(A).aspreconditioner(cycle='V')            (pyamg defaults)

Subdomains: Nsub x Nsub non-overlapping blocks of ncell x ncell coarse cells (ncell = 8), each extended by `ovl`
coarse cells (= 2*ovl fine element layers) on every side (clipped at the domain boundary). Local unknowns = free fine
nodes strictly inside the extended (closed) rectangle; A_i = R_i A R_i^T (homogeneous Dirichlet on the rectangle
boundary). Partition of unity D_i = diag(1/multiplicity) on those local unknowns, so sum_i R_i^T D_i R_i = I.
"""
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as sla

FAMILIES = ['F1', 'F2channel', 'F2island', 'F3q08', 'F4k8', 'barrier-like']
CONTRASTS = [1.0, 1e2, 1e4, 1e6, 1e8]
_BASE = {'F1': 700000, 'F2channel': 710000, 'F2island': 720000, 'F3q08': 730000, 'F4k8': 740000,
         'barrier-like': 750000}


# ------------------------------------------------------------------ problems
def mask_seed(family, N, s):
    return _BASE[family] + 1000 * N + (10 * 8 if family == 'F4k8' else 0) + s


def make_mask(sc_lib, m, family, N, s):
    rng = np.random.default_rng(mask_seed(family, N, s))
    if family == 'F1':
        return sc_lib.f1_mask(m, rng)
    if family == 'F2channel':
        return sc_lib.f2_mask(m, rng, 'channel')
    if family == 'F2island':
        return sc_lib.f2_mask(m, rng, 'island')
    if family == 'F3q08':
        return sc_lib.f3_mask(m, rng, 0.08)
    if family == 'F4k8':
        return sc_lib.f4_mask(m, rng, 8)[0]
    if family == 'barrier-like':
        return ~sc_lib.f2_mask(m, rng, 'channel')
    raise ValueError(family)


def rhs(N, n_free):
    b = np.random.default_rng(12345 + N).standard_normal(n_free)
    return b / np.linalg.norm(b)


# ------------------------------------------------------------------ PCG
def pcg(A, b, M, tol=1e-8, maxit=2000):
    """Standard PCG, x0 = 0, stop when ||r_k||_2 / ||b||_2 <= tol (recursively updated residual).
    Returns x, iterations, converged, final recursive rel. residual, Lanczos (Ritz) extreme eigenvalue
    estimates of M^{-1}A from the CG coefficients."""
    nb = np.linalg.norm(b)
    x = np.zeros_like(b)
    r = b.copy()
    z = M(r)
    p = z.copy()
    rz = float(r @ z)
    alphas, betas = [], []
    rel = 1.0
    conv = False
    it = 0
    breakdown = None
    for k in range(1, maxit + 1):
        Ap = A @ p
        pAp = float(p @ Ap)
        if not (pAp > 0) or not (rz > 0):
            breakdown = f'pAp={pAp}, rz={rz} at it {k}'
            it = k - 1
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        alphas.append(alpha)
        rel = float(np.linalg.norm(r) / nb)
        it = k
        if rel <= tol:
            conv = True
            break
        z = M(r)
        rz_new = float(r @ z)
        beta = rz_new / rz
        betas.append(beta)
        rz = rz_new
        p = z + beta * p
    # Lanczos tridiagonal from CG coefficients
    lmin = lmax = None
    k = len(alphas)
    if k >= 1:
        d = np.empty(k)
        e = np.empty(max(k - 1, 0))
        for j in range(k):
            d[j] = 1.0 / alphas[j] + (betas[j - 1] / alphas[j - 1] if j > 0 else 0.0)
            if j < k - 1:
                e[j] = np.sqrt(betas[j]) / alphas[j]
        ev = sla.eigvalsh_tridiagonal(d, e) if k > 1 else d
        lmin, lmax = float(ev.min()), float(ev.max())
    return x, it, conv, rel, lmin, lmax, breakdown


# ------------------------------------------------------------------ decomposition (mesh only)
class Decomposition:
    def __init__(self, m, ncell=8, ovl=1):
        N, M = m.N, m.M
        assert N % ncell == 0
        self.ncell, self.ovl, self.Nsub = ncell, ovl, N // ncell
        fr = np.where(m.free)[0]
        self.nf = len(fr)
        loc = -np.ones(m.n, int)
        loc[fr] = np.arange(len(fr))
        self.loc = loc
        self.subs = []
        for a in range(self.Nsub):
            for bb in range(self.Nsub):
                i0 = max(0, 2 * (ncell * a - ovl)); i1 = min(M, 2 * (ncell * (a + 1) + ovl))
                j0 = max(0, 2 * (ncell * bb - ovl)); j1 = min(M, 2 * (ncell * (bb + 1) + ovl))
                ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing='ij')
                g = (ii * (M + 1) + jj).ravel()
                inner = ((ii > i0) & (ii < i1) & (jj > j0) & (jj < j1)).ravel()
                fg = m.free[g]
                si, sj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing='ij')
                sq = (si * M + sj).ravel()
                el = np.sort(np.concatenate([2 * sq, 2 * sq + 1]))
                I = loc[g[fg & inner]]
                CL = loc[g[fg]]
                assert np.all(np.diff(I) > 0) and np.all(np.diff(CL) > 0)
                self.subs.append(dict(ab=(a, bb), box=(i0, i1, j0, j1), I=I, CL=CL, el=el))
        sizes = [len(s['I']) for s in self.subs]
        self.offs = np.concatenate([[0], np.cumsum(sizes)])
        rows = np.arange(self.offs[-1])
        cols = np.concatenate([s['I'] for s in self.subs])
        self.R = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.offs[-1], self.nf))
        self.RT = self.R.T.tocsr()
        self.mult = np.asarray(self.R.sum(0)).ravel()
        assert self.mult.min() >= 1, 'some free node is not interior to any subdomain'

    def info(self):
        sz = [len(s['I']) for s in self.subs]
        return dict(Nsub=self.Nsub, n_sub=len(self.subs), ncell=self.ncell, ovl_coarse_cells=self.ovl,
                    local_dofs_min=int(min(sz)), local_dofs_max=int(max(sz)),
                    mult_max=int(self.mult.max()))


# ------------------------------------------------------------------ preconditioners
def local_solver(dec, A):
    """Exact local Dirichlet solves: one splu of blockdiag(A_i) (the blocks are uncoupled, so this is the same as
    one splu per subdomain)."""
    blocks = [A[s['I']][:, s['I']] for s in dec.subs]
    lu = spla.splu(sp.block_diag(blocks, format='csc'))
    return lu


def make_as2(dec, A, Pc):
    """Two-level additive Schwarz with coarse basis matrix Pc (n_free x n_c)."""
    lu = local_solver(dec, A)
    Pc = sp.csr_matrix(Pc)
    PcT = Pc.T.tocsr()
    Ac = (PcT @ A @ Pc).tocsc()
    luc = spla.splu(Ac)
    R, RT = dec.R, dec.RT

    def apply(r):
        return RT @ lu.solve(R @ r) + Pc @ luc.solve(PcT @ r)
    piv = np.abs(luc.U.diagonal())
    return apply, dict(coarse_dim=int(Pc.shape[1]), coarse_nnz=int(Ac.nnz),
                       coarse_lu_pivot_ratio=float(piv.min() / piv.max()))


def geneo_basis(dec, m, kappa, A, tau, cap=30):
    """GenEO coarse basis Z = [R_i^T D_i v], v: eigenvectors of A_i^Neu v = lambda D_i R_i A R_i^T D_i v with
    lambda < tau (smallest first, at most `cap` per subdomain).
    The pencil lives on the free nodes of the closed extended subdomain; D_i vanishes on its interface Gamma_i (nodes on
    the rectangle boundary, which are not local unknowns), so the right-hand matrix is zero on Gamma_i. Eliminating
    Gamma_i (v_Gamma = Neumann-harmonic extension) gives the equivalent SPD-definite pencil
        S_i v_I = lambda D_I A_i D_I v_I,   S_i = A^Neu_II - A^Neu_IG (A^Neu_GG)^{-1} A^Neu_GI,
    whose finite eigenpairs are exactly those of the original pencil, and R_i^T D_i v only needs v_I.
    Solved densely (scipy.linalg.eigh, generalized, subset_by_index, after symmetric diagonal scaling)."""
    T = m.tris
    Ke = np.einsum('tka,tla->tkl', m.G, m.G) * (m.area * kappa)[:, None, None]
    loc = dec.loc
    Zr, Zc, Zv = [], [], []
    ncol = 0
    nsel, ncapped, lam_in_max, lam_out_min, neu_dir_diff = [], 0, 0.0, np.inf, 0.0
    for s in dec.subs:
        CL, I, el = s['CL'], s['I'], s['el']
        nc = len(CL)
        lf = loc[T[el]]                       # (E,3) free index or -1
        valid = lf >= 0
        p = np.searchsorted(CL, np.where(valid, lf, 0))
        assert np.all(CL[p[valid]] == lf[valid])
        Kel = Ke[el]
        Aneu = np.zeros((nc, nc))
        for a in range(3):
            for c in range(3):
                mk = valid[:, a] & valid[:, c]
                np.add.at(Aneu, (p[mk, a], p[mk, c]), Kel[mk, a, c])
        ip = np.searchsorted(CL, I)
        isI = np.zeros(nc, bool); isI[ip] = True
        gp = np.where(~isI)[0]
        AII = Aneu[np.ix_(ip, ip)]
        Adir = A[I][:, I].toarray()
        neu_dir_diff = max(neu_dir_diff, float(np.abs(AII - Adir).max() / np.abs(Adir).max()))
        if len(gp):
            AIG = Aneu[np.ix_(ip, gp)]
            AGG = Aneu[np.ix_(gp, gp)]
            S = AII - AIG @ sla.solve(AGG, AIG.T, assume_a='pos')
        else:
            S = AII
        d = 1.0 / dec.mult[I]
        B = d[:, None] * Adir * d[None, :]
        sc = 1.0 / np.sqrt(np.diag(B))
        S2 = sc[:, None] * S * sc[None, :]; S2 = 0.5 * (S2 + S2.T)
        B2 = sc[:, None] * B * sc[None, :]; B2 = 0.5 * (B2 + B2.T)
        k = min(cap + 1, len(I))
        w, V = sla.eigh(S2, B2, subset_by_index=[0, k - 1])
        sel = np.where(w < tau)[0][:cap]
        if k == cap + 1 and w[cap] < tau:
            ncapped += 1
        if len(sel):
            lam_in_max = max(lam_in_max, float(w[sel].max()))
        rest = np.setdiff1d(np.arange(k), sel)
        if len(rest):
            lam_out_min = min(lam_out_min, float(w[rest].min()))
        nsel.append(len(sel))
        if len(sel) == 0:
            continue
        Zl = d[:, None] * (sc[:, None] * V[:, sel])
        Zl /= np.linalg.norm(Zl, axis=0)[None, :]
        rr, cc = np.nonzero(Zl)
        Zr.append(I[rr]); Zc.append(ncol + cc); Zv.append(Zl[rr, cc])
        ncol += len(sel)
    if ncol == 0:
        raise RuntimeError('GenEO selected no eigenvectors in any subdomain')
    Z = sp.csr_matrix((np.concatenate(Zv), (np.concatenate(Zr), np.concatenate(Zc))), shape=(dec.nf, ncol))
    info = dict(geneo_tau=tau, geneo_cap=cap, geneo_n_per_sub_min=int(min(nsel)), geneo_n_per_sub_max=int(max(nsel)),
                geneo_n_subs_cap_binding=int(ncapped), geneo_lambda_selected_max=lam_in_max,
                geneo_lambda_rejected_min=(None if not np.isfinite(lam_out_min) else lam_out_min),
                geneo_neu_dir_interior_block_reldiff=neu_dir_diff)
    return Z, info


def make_geneo(dec, m, kappa, A, tau, cap=30):
    Z, info = geneo_basis(dec, m, kappa, A, tau, cap)
    apply, info2 = make_as2(dec, A, Z)
    info.update(info2)
    return apply, info


# ------------------------------------------------------------------ one case
def run_method(method, m, dec, A, kappa, b, tol=1e-8, maxit=2000):
    rec = dict(method=method)
    t0 = time.perf_counter()
    if method == 'jacobi':
        dinv = 1.0 / A.diagonal()
        M = lambda r: dinv * r  # noqa: E731
    elif method == 'as2_p1':
        M, info = make_as2(dec, A, m.P)
        rec.update(info)
    elif method.startswith('geneo_tau'):
        tau = float(method[len('geneo_tau'):])
        M, info = make_geneo(dec, m, kappa, A, tau)
        rec.update(info)
    elif method in ('amg_sa', 'amg_rs'):
        import pyamg
        ml = (pyamg.smoothed_aggregation_solver(A) if method == 'amg_sa' else pyamg.ruge_stuben_solver(A))
        Mop = ml.aspreconditioner(cycle='V')
        M = Mop.matvec
        rec.update(amg_levels=len(ml.levels), operator_complexity=float(ml.operator_complexity()),
                   grid_complexity=float(ml.grid_complexity()), amg_coarsest_n=int(ml.levels[-1].A.shape[0]))
    else:
        raise ValueError(method)
    t1 = time.perf_counter()
    x, it, conv, rel, lmin, lmax, brk = pcg(A, b, M, tol, maxit)
    t2 = time.perf_counter()
    true_rel = float(np.linalg.norm(b - A @ x) / np.linalg.norm(b))
    # rounding level of the residual evaluation itself: u * || |A| |x| ||_2 / ||b||_2
    res_floor = float(np.finfo(float).eps * np.linalg.norm(abs(A) @ np.abs(x)) / np.linalg.norm(b))
    rec.update(iterations=int(it), converged=bool(conv), rel_res_recursive=rel, rel_res_true=true_rel,
               rel_res_rounding_level=res_floor,
               setup_s=t1 - t0, solve_s=t2 - t1, ritz_min=lmin, ritz_max=lmax,
               kappa_est=(lmax / lmin if (lmin and lmin > 0) else None), breakdown=brk)
    return rec
