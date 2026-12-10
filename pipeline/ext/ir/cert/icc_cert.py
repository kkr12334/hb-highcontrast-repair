"""ICC certifier: rigorous floating-point test of  gamma~^2 < theta  for a STORED pair (A, J-hat) on one HB pair.

DEVELOPMENT PROTOTYPE (29 Oct 2026).

TARGET.  The float64 matrices as stored:  A (nF x nF, free fine unknowns, coarse-first order) and J-hat (nF x nH).
  If A is not exactly symmetric, the target is A_sym = (A + A^T)/2 (exact) and |A - A_sym| enters the error bound.
  M_target(theta) = [[J^T A J, J^T A E], [E^T A J, theta E^T A E]],  E = [0; I] (detail coordinates).
  gamma~^2 < theta  <=>  M_target(theta) > 0  (Schur complement; theta is the float given, used exactly).
  Nothing here certifies an ideal FE operator, an ideal polynomial map or a matrix-free application of J.

CONGRUENCE (exact, entries 0/1).  Disjoint nonempty groups with distinct pivots p_g = min(g):
  coarse groups (floating islands: coarse coordinates g, high-region fine vertices chi_g) and
  fine groups (type-0 components: detail coordinates g, chi_g = the component's vertices).
  R = I + sum_g (1_g - e_p) e_p^T = I + N, N^2 = 0, R^-1 = I - N.  Column p of T R (T = [J, E]) is w_g = T 1_g.
  H* = S R^T M_target R S for a positive float diagonal S chosen below; H* > 0  <=>  M_target > 0.

EVALUATION (split form; no stored-matrix term is dropped).  w_g = chi_g + d_g* exactly, d_g* = w_g - chi_g.
  d_g is computed entrywise with math.fsum (correctly rounded: |d - d*| <= u|d*|).
  A w_g = A chi_g + A d_g*: (A chi_g)_i = sum_{k in chi_g} A_ik by math.fsum (exact sum of STORED entries, correctly
  rounded), which keeps the stored row-sum residual K-hat 1 in full; A d by a sparse product with the gamma bound.
  Inner products with chi_g are math.fsum sums.  Every other product carries the standard bound
  |fl(sum_k a_k b_k) - sum_k a_k b_k| <= gamma_m sum_k |a_k b_k|  (m terms, any order, FMA allowed).

ERROR CONTRACT (revision 1, 30 Oct 2026; replaces the 2^-800 floor argument, which did not cover underflow).
  Model: IEEE binary64, round to nearest, gradual underflow.  A product or FMA gives (x o y)(1 + delta) + nu with
  |delta| <= u, |nu| <= ETA/2 (ETA = 2^-1074); sums are exact when they underflow (nu = 0); math.fsum is correctly
  rounded and exact in the subnormal range.  Lemma U: |fl(x^T y) - x^T y| <= gamma_m |x|^T|y| + m ETA, any order, FMA
  allowed.  The relative (gamma) parts are bounded entrywise by Err, every bound quantity inflated by 1/(1 - gamma_K)
  with K >= the number of roundings on any evaluation path (including the |chi| and supp(d) sums of group entries,
  hence K >= 2N).  The absolute (underflow) parts -- the m ETA terms, bound terms that underflow, and entries that
  vanish from the sparse pattern -- are bounded uniformly: with
     Q = 2 max(1, N, m_A, m_J, max row sum |A|, max column sum |J|, max_g (|chi_g| + ||d_g||_1 + 1),
               max_g max(|y_g|, e_g), theta),
  every entry (i, j), stored or not, of the unscaled H-hat and Err is affected by at most 500 Q^3 ETA <= Q^3 2^-1000,
  and after scaling by s (s_max <= 2^100) every entry of the scaled pair by at most
     tau_s = (s_max^2 Q^3 + s_max + 1) 2^-1000.
  Contract:  |H-hat_s - H*_s|_ij <= (E_s)_ij + tau_s for all i, j;  hence  ||H-hat_s - H*_s||_2 <= eps + N tau_s.
  The asymmetry allowance |A - A_sym| is itself computed (fl(|fl(A - A^T)| * 0.5)); the halving can lose up to ETA/2
  per entry in the subnormal range, and that loss, amplified by |J| and by the group vectors, is part of the envelope.
  Derivation (revision 1.1, with that term): ir/cert/CERT_ERROR_CONTRACT_REV1_1_2026-10-31.md.
REVISION 1.1 (31 Oct 2026): numerical path unchanged; adds the runtime environment check (gradual underflow in numpy,
  correctly rounded math.fsum; INCONCLUSIVE if either fails), the guard K u <= 1/4 used by the proof (ValueError
  otherwise; it holds for N up to about 2^40), and records Python and platform in versions().

VERIFICATION (Rump, BIT 46 (2006) 433-452, Thm 2.3 / Cor 2.4).  P = fill-reducing permutation (AMD), L the stored
  supernodal factor pattern of P H-hat P^T from a preliminary factorization (a superset of the symbolic pattern, so
  t_i >= s(i, j) for all j >= i);  c_R = upper(sum_i delta_i^2 + n M eta),  delta_i^2 = beta_i a_ii / (1 - beta_i),
  beta_i = gamma_{t_i+2},  M = 3(2n + max a_ii)  (bound II/III form; bound I = gamma_{n+1}/(1-gamma_{n+1}) tr + n M eta
  is reported for comparison).  c = upper(c_R + eps).  A-tilde: off-diagonal entries of H-hat, diagonal
  nextafter(fl(h_ii - c), -inf) <= h_ii - c.  If the floating-point Cholesky LL^T of P A-tilde P^T runs to completion,
  lambda_min(H-hat) > c - c_R >= eps, hence H* > 0, hence gamma~^2 < theta for the stored pair.
  Assumptions stated in every result: IEEE binary64, round to nearest, no extended-precision intermediates, no
  Strassen-type multiplication (any summation order, blocking and FMA keep the inner-product bounds Rump's proof uses).
"""
import math
import time

import numpy as np
import scipy.sparse as sp

U = 2.0 ** -53
ETA = 2.0 ** -1074
FLOOR = 2.0 ** -800
CONTRACT = ('stored float64 A and J-hat (explicit); target A_sym=(A+A^T)/2; exact 0/1 congruence R; '
            'entrywise outward error bound plus uniform underflow term tau_s (rev 1); '
            'Rump Cor. 2.4 with factor-pattern counts')
CERT_REVISION = 'rev1.1-2026-10-31'


def versions():
    import platform, sys
    import scipy
    v = dict(numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0],
             python_implementation=platform.python_implementation(), platform=platform.platform(),
             machine=platform.machine())
    try:
        import cvxopt
        v['cvxopt'] = cvxopt.__version__
    except Exception:                                                    # noqa: BLE001
        v['cvxopt'] = None
    return v
ASSUMPTIONS = ('IEEE binary64, round-to-nearest, gradual underflow (no flush-to-zero or denormals-are-zero), '
               'correctly rounded math.fsum, no extended-precision intermediates, no Strassen-type products; '
               'Cholesky = floating-point LL^T (CHOLMOD supernodal / LAPACK / numpy loop), any order, FMA allowed; '
               'm u < 1/2 for every gamma_m used')


def runtime_checks():
    """Checks of the runtime assumptions that can fail on a conforming CPU: gradual underflow in numpy arithmetic (a
    library loaded with flush-to-zero / denormals-are-zero would break it) and correctly rounded math.fsum (Python
    documents double rounding on some extended-precision builds).  Not a proof of conformance; a guard."""
    t = np.array([2.0 ** -1070, 2.0 ** -1074, 3.0 * 2.0 ** -1074])
    c = dict(subnormal_product=bool((t[:1] * np.array([0.125]))[0] == 2.0 ** -1073),
             subnormal_input=bool((t[1:2] * np.array([2.0]))[0] == 2.0 ** -1073),
             subnormal_sum=bool((t[1:2] + t[2:3])[0] == 4.0 * 2.0 ** -1074),
             halving_rounds_to_even=bool((t[2:3] * np.array([0.5]))[0] == 2.0 * 2.0 ** -1074),
             fsum_exact_cancellation=bool(math.fsum([1e16, 1.0, -1e16]) == 1.0),
             fsum_double_rounding=bool(math.fsum([1.0, 1e-16, 1e-16]) == 1.0000000000000002),
             fsum_subnormal=bool(math.fsum([2.0 ** -1074, 2.0 ** -1074, -2.0 ** -1073, 2.0 ** -1074]) == 2.0 ** -1074))
    c['ok'] = all(c.values())
    return c


def gam(k):
    k = float(k)
    if not k * U < 0.5:
        raise ValueError('gamma_k undefined')
    return k * U / (1.0 - k * U)


def upper_factor(K):
    """Multiplier turning a computed nonnegative quantity (<= K roundings, no underflow) into an upper bound."""
    return (1.0 / (1.0 - gam(K + 4))) * (1.0 + 8 * U)


def _abs(M):
    M = M.copy()
    M.data = np.abs(M.data)
    return M


def _floor(M):
    M = sp.csr_matrix(M, copy=True)
    M.data = np.maximum(M.data, FLOOR)
    return M


def prev_float(x):
    return np.nextafter(x, -np.inf)


# ============================================================================== groups
def check_groups(nH, nF, coarse_groups, fine_groups):
    """Disjoint, nonempty groups with distinct pivots; returns normalized lists."""
    seen_c, seen_f, cg, fg = set(), set(), [], []
    for g in coarse_groups:
        idx = np.unique(np.asarray(g['coarse'], dtype=np.int64))
        chi = np.unique(np.asarray(g['chi'], dtype=np.int64))
        if len(idx) == 0 or idx.min() < 0 or idx.max() >= nH:
            raise ValueError('coarse group empty or out of range')
        if seen_c & set(idx.tolist()):
            raise ValueError('coarse groups overlap')
        if len(chi) and (chi.min() < 0 or chi.max() >= nF):
            raise ValueError('chi out of range')
        seen_c |= set(idx.tolist())
        cg.append(dict(coarse=idx, chi=chi, pivot=int(idx[0])))
    for g in fine_groups:
        idx = np.unique(np.asarray(g['detail'], dtype=np.int64))
        if len(idx) == 0 or idx.min() < 0 or idx.max() >= nF - nH:
            raise ValueError('fine group empty or out of range')
        if seen_f & set(idx.tolist()):
            raise ValueError('fine groups overlap')
        seen_f |= set(idx.tolist())
        fg.append(dict(detail=idx, chi=nH + idx, pivot=int(nH + idx[0])))
    return cg, fg


def congruence_matrix(nH, nF, cg, fg):
    """R = I + N (sparse, exact 0/1); used only for checks and the oracle."""
    rows, cols = [], []
    for g in cg:
        others = g['coarse'][g['coarse'] != g['pivot']]
        rows += others.tolist(); cols += [g['pivot']] * len(others)
    for g in fg:
        idx = nH + g['detail']; others = idx[idx != g['pivot']]
        rows += others.tolist(); cols += [g['pivot']] * len(others)
    N = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nF, nF))
    return (sp.identity(nF, format='csr') + N).tocsr(), N


# ============================================================================== assembly of H-hat and Err
def _rowwise_fsum_cols(A_csr, cols, n):
    """out_i = fsum_{k in cols} A_ik for every row i (correctly rounded sums of stored entries)."""
    sub = A_csr[:, cols].tocsr()
    out = np.zeros(n)
    ip, dt = sub.indptr, sub.data
    nz = np.nonzero(np.diff(ip))[0]
    for i in nz:
        out[i] = math.fsum(dt[ip[i]:ip[i + 1]])
    return out


def _group_vector(J_csr, nF, g):
    """d = fl(J 1_g - chi) entrywise by fsum (coarse group); exact zero for fine groups."""
    d = np.zeros(nF)
    chi_mask = np.zeros(nF, bool); chi_mask[g['chi']] = True
    if 'coarse' in g:
        sub = J_csr[:, g['coarse']].tocsr()
        ip, dt = sub.indptr, sub.data
        rows = np.union1d(np.nonzero(np.diff(ip))[0], g['chi'])
        for i in rows:
            vals = list(dt[ip[i]:ip[i + 1]])
            if chi_mask[i]:
                vals.append(-1.0)
            d[i] = math.fsum(vals)
    return d, chi_mask


def _envelope(nF, mA, mJ, Aabs, Asym_half, Jc, theta, yh, ey, dd, chim):
    """Inputs of the uniform underflow bound (see ERROR CONTRACT).  Computed norms carry relative rounding only;
    the factor 2 in Q covers it."""
    a = float(np.asarray(Aabs.sum(1)).max())
    if Asym_half is not None: a += float(np.asarray(Asym_half.sum(1)).max())
    W = max([float(chim[i].sum()) + float(np.abs(dd[i]).sum()) + 1.0 for i in range(len(yh))], default=1.0)
    Y = max([max(float(np.abs(yh[i]).max()), float(ey[i].max())) for i in range(len(yh))], default=1.0)
    parts = dict(N=float(nF), m_A=float(mA), m_J=float(mJ), A_rowsum=a, J_colsum=Jc, group_W=W, group_Y=Y,
                 theta=float(theta))
    return dict(parts, Q=2.0 * max([1.0] + list(parts.values())))


def underflow_budget(Q, smax, n):
    """tau_s and N tau_s (outward).  Infinite if the envelope overflows: then the test is inconclusive."""
    if not (math.isfinite(Q) and math.isfinite(smax)):
        return float('inf'), float('inf')
    q3 = Q * Q * Q
    tau = math.ldexp((smax * smax * q3 + smax + 1.0) * (1 + 16 * U), -1000)
    return tau, float(n) * tau * (1 + 8 * U)


def assemble(A, J, nH, theta, coarse_groups=(), fine_groups=()):
    """Return H-hat (CSR, symmetric, unscaled), Err (CSR, entrywise bound vs H*_unscaled), and diagnostics."""
    t0 = time.perf_counter()
    A = sp.csr_matrix(A, dtype=float); nF = A.shape[0]; nD = nF - nH
    J = sp.csc_matrix(J, dtype=float)
    if J.shape != (nF, nH): raise ValueError('J has the wrong shape')
    if not (np.all(np.isfinite(A.data)) and np.all(np.isfinite(J.data))): raise ValueError('non-finite input')
    theta = float(theta)
    cg, fg = check_groups(nH, nF, coarse_groups, fine_groups)
    piv_c = np.array([g['pivot'] for g in cg], dtype=np.int64)
    piv_f = np.array([g['pivot'] for g in fg], dtype=np.int64)          # global index nH + r
    Aabs = _abs(A)
    asym = (A - A.T).tocsr(); asym.eliminate_zeros()
    Asym_half = _abs(asym) * 0.5 if asym.nnz else None                 # ~|A - A_sym|; halving may lose ETA/2 (subnormal)
    mA = int(np.diff(A.indptr).max())
    # ---- ordinary columns: J0 = J with coarse pivot columns removed
    keep_c = np.ones(nH, bool); keep_c[piv_c] = False
    Dc = sp.diags(keep_c.astype(float))
    J0 = (J @ Dc).tocsc(); J0.eliminate_zeros(); J0abs = _abs(J0)
    mJ = int(max(1, np.diff(J0.indptr).max() if J0.nnz else 1))
    AJ0 = (A @ J0).tocsc()
    EY = gam(mA) * (Aabs @ J0abs)
    if Asym_half is not None: EY = EY + Asym_half @ J0abs
    AJ0abs = _abs(AJ0)
    Hcc = (J0.T @ AJ0).tocsr()
    Ecc = (gam(mJ) * (J0abs.T @ AJ0abs) + J0abs.T @ EY).tocsr()
    Hdc = AJ0[nH:, :].tocsr(); Edc = sp.csr_matrix(EY)[nH:, :]
    Add = A[nH:, nH:].tocsr()
    Hdd = (theta * Add).tocsr()
    Edd = U * _abs(Hdd) / (1 - U)
    if Asym_half is not None: Edd = Edd + theta * Asym_half[nH:, nH:]
    # remove fine-pivot rows/columns from the ordinary detail blocks
    keep_d = np.ones(nD, bool); keep_d[piv_f - nH] = False
    Kd = sp.diags(keep_d.astype(float))
    Hdc = (Kd @ Hdc).tocsr(); Edc = (Kd @ Edc).tocsr()
    Hdd = (Kd @ Hdd @ Kd).tocsr(); Edd = (Kd @ Edd @ Kd).tocsr()
    Hord = sp.bmat([[Hcc, None], [Hdc, Hdd]], format='csr')            # ordinary blocks (pivot rows/cols empty)
    Eord = sp.bmat([[Ecc, None], [Edc, Edd]], format='csr')
    # ---- group columns (split form)
    groups = [dict(g, kind='coarse') for g in cg] + [dict(g, kind='fine') for g in fg]
    Jcsr = J.tocsr()
    yh, ey, dd, rr, chim = [], [], [], [], []
    for g in groups:
        d, chi_mask = _group_vector(Jcsr, nF, g)
        rho = U * np.abs(d) / (1 - U)                                   # |d - d*| <= rho
        a_chi = _rowwise_fsum_cols(A, g['chi'], nF)                     # A chi, stored entries, fsum
        ad = A @ d
        y = a_chi + ad
        e = U * np.abs(a_chi) + gam(mA) * (Aabs @ np.abs(d)) + Aabs @ rho + U * np.abs(y)
        if Asym_half is not None:
            wabs = chi_mask.astype(float) + np.abs(d) + rho
            e = e + Asym_half @ wabs
        yh.append(y); ey.append(e); dd.append(d); rr.append(rho); chim.append(chi_mask)
    ng = len(groups)
    is_det = lambda g: g['kind'] == 'fine'
    R_, C_, V_, EV_ = [], [], [], []
    for a_, g in enumerate(groups):
        p = g['pivot']; y, e = yh[a_], ey[a_]
        v = J0.T @ y                                                    # ordinary coarse rows: J0^T A w_g
        ev = gam(mJ) * (J0abs.T @ np.abs(y)) + J0abs.T @ e
        vd = y[nH:].copy(); evd = e[nH:].copy()                         # ordinary detail rows: E^T A w_g
        if is_det(g):                                                   # detail-detail block carries theta
            vd_t = theta * vd
            evd = theta * evd + U * np.abs(vd_t) / (1 - U)
            vd = vd_t
        vd[~keep_d] = 0.0; evd[~keep_d] = 0.0
        v[~keep_c] = 0.0; ev[~keep_c] = 0.0
        col_val = np.concatenate([v, vd]); col_err = np.concatenate([ev, evd])
        col_val[p] = 0.0; col_err[p] = 0.0
        idx = np.nonzero((col_val != 0) | (col_err != 0))[0]
        R_.append(np.maximum(idx, p)); C_.append(np.minimum(idx, p)); V_.append(col_val[idx]); EV_.append(col_err[idx])
        for b_ in range(a_ + 1):                                        # group-group entries
            h = groups[b_]; q = h['pivot']
            s1 = math.fsum(y[chim[b_]])                                 # chi_h^T A w_g
            dh = dd[b_]; sup = np.nonzero(dh)[0]
            s2 = float(np.dot(dh[sup], y[sup])) if len(sup) else 0.0    # d_h^T A w_g
            val = s1 + s2
            err = (U * abs(s1) + float(e[chim[b_]].sum()) * (1 + gam(len(e)))
                   + gam(max(1, len(sup))) * float(np.abs(dh[sup]) @ np.abs(y[sup]))
                   + float(rr[b_][sup] @ (np.abs(y[sup]) + e[sup]))
                   + float((np.abs(dh[sup]) + rr[b_][sup]) @ e[sup]) + U * abs(val))
            if is_det(g) and is_det(h):
                val_t = theta * val; err = theta * err + U * abs(val_t) / (1 - U); val = val_t
            R_.append(np.array([max(p, q)])); C_.append(np.array([min(p, q)]))
            V_.append(np.array([val])); EV_.append(np.array([err]))
    if R_:
        rows, cols = np.concatenate(R_), np.concatenate(C_)
        Hg = sp.csr_matrix((np.concatenate(V_), (rows, cols)), shape=(nF, nF))
        Eg = sp.csr_matrix((np.concatenate(EV_), (rows, cols)), shape=(nF, nF))
    else:
        Hg = sp.csr_matrix((nF, nF)); Eg = sp.csr_matrix((nF, nF))
    Hl = (sp.tril(Hord, format='csr') + Hg).tocsr()
    El = (sp.tril(Eord, format='csr') + Eg).tocsr()
    pat = Hl.copy(); pat.data = np.full(pat.nnz, FLOOR)                 # error pattern covers every entry of H
    El = (El + pat).tocsr()
    H = (Hl + sp.tril(Hl, -1).T).tocsr()
    Err = (El + sp.tril(El, -1).T).tocsr()
    K = 2 * (mA + mJ) + 2 * nF + 4 * nF.bit_length() + 64               # roundings on any bound path, incl. |chi|, supp(d)
    if K * U > 0.25: raise ValueError('rounding budget too large for the error analysis (K u > 1/4)')
    Err = _floor(Err * upper_factor(K))
    info = dict(nF=nF, nH=nH, n_coarse_groups=len(cg), n_fine_groups=len(fg), mA=mA, mJ=mJ,
                A_exactly_symmetric=bool(asym.nnz == 0), asym_max=float(abs(asym).max()) if asym.nnz else 0.0,
                group_sizes=[int(len(g.get('coarse', g.get('detail')))) for g in groups],
                chi_sizes=[int(len(g['chi'])) for g in groups],
                d_max_on_chi=[float(np.max(np.abs(dd[i][chim[i]]))) if chim[i].any() else 0.0 for i in range(ng)],
                K_roundings=int(K), assemble_s=time.perf_counter() - t0)
    Jc = float(np.asarray(_abs(J).sum(0)).max()) if J.shape[1] else 0.0
    info['envelope'] = _envelope(nF, mA, mJ, Aabs, Asym_half, Jc, theta, yh, ey, dd, chim)
    return H, Err, info


# ============================================================================== Cholesky backends (LL^T)
class NotPD(Exception):
    pass


def chol_numpy_loop(Hd):
    """Dense right-looking LL^T with numpy elementwise ops only (no BLAS, no FMA); small n."""
    A = np.array(Hd, dtype=float, copy=True); n = A.shape[0]
    for k in range(n):
        piv = A[k, k]
        if not piv > 0: raise NotPD(k)
        r = math.sqrt(piv); A[k, k] = r
        col = A[k + 1:, k] / r; A[k + 1:, k] = col
        if k + 1 < n:
            A[k + 1:, k + 1:] -= np.multiply.outer(col, col)            # elementwise, then subtraction
    return True


def factor_pattern_counts(Hs, backend):
    """Ordering p and row counts t_i (left of the diagonal) of the stored LL^T pattern of Hs[p,p]."""
    n = Hs.shape[0]
    if backend == 'cvxopt':
        import cvxopt, cvxopt.cholmod as cm, cvxopt.amd as amd
        C = sp.tril(Hs, format='coo')
        M = cvxopt.spmatrix(C.data.tolist(), C.row.tolist(), C.col.tolist(), (n, n))
        p = amd.order(M)
        cm.options['supernodal'] = 2; cm.options['nmethods'] = 1; cm.options['postorder'] = False
        F = cm.symbolic(M, p=p, uplo='L')
        cm.numeric(M, F)                                                 # may raise ArithmeticError
        Lf = cm.getfactor(F)
        Lc = sp.csc_matrix((np.array(Lf.V).ravel(), (np.array(Lf.I).ravel(), np.array(Lf.J).ravel())), shape=(n, n))
        Lr = sp.tril(Lc, -1, format='csr')
        t = np.diff(sp.csr_matrix((np.ones(Lr.nnz), Lr.indices, Lr.indptr), shape=(n, n)).indptr)
        return np.array(list(p), dtype=np.int64), t.astype(np.int64), dict(L_nnz=int(Lc.nnz))
    # dense backends: full pattern, natural order
    return np.arange(n), np.arange(n, dtype=np.int64), dict(L_nnz=int(n * (n + 1) // 2))


def chol_test(At, p, backend):
    n = At.shape[0]
    if backend == 'cvxopt':
        import cvxopt, cvxopt.cholmod as cm
        C = sp.tril(At, format='coo')
        M = cvxopt.spmatrix(C.data.tolist(), C.row.tolist(), C.col.tolist(), (n, n))
        cm.options['supernodal'] = 2; cm.options['nmethods'] = 1; cm.options['postorder'] = False
        F = cm.symbolic(M, p=cvxopt.matrix(p.astype(int).tolist()), uplo='L')
        try:
            cm.numeric(M, F)
        except ArithmeticError as e:
            return False, f'ArithmeticError({e})'
        b = cvxopt.matrix(1.0, (n, 1)); cm.solve(F, b)
        return bool(np.all(np.isfinite(np.array(b)))), 'completed'
    Ad = At.toarray() if sp.issparse(At) else np.asarray(At)
    if backend == 'lapack':
        import scipy.linalg as sla
        try:
            sla.cholesky(Ad, lower=True, check_finite=True); return True, 'completed'
        except np.linalg.LinAlgError as e:
            return False, f'LinAlgError({e})'
    if backend == 'numpy_loop':
        try:
            chol_numpy_loop(Ad); return True, 'completed'
        except NotPD as e:
            return False, f'pivot {e} not positive'
    raise ValueError(backend)


# ============================================================================== the test
def certify(A, J, nH, theta, coarse_groups=(), fine_groups=(), backend='cvxopt', lmin_estimate=False, return_mats=False):
    t0 = time.perf_counter()
    H, Err, info = assemble(A, J, nH, theta, coarse_groups, fine_groups)
    n = H.shape[0]
    out = dict(theta=float(theta), contract=CONTRACT, revision=CERT_REVISION, assumptions=ASSUMPTIONS, backend=backend,
               versions=versions(), n=n, **info)
    out['runtime_checks'] = runtime_checks()
    if not out['runtime_checks']['ok']:
        out.update(certified=False, reason='runtime environment check failed (inconclusive)'); return out
    dg = H.diagonal()
    if not (np.all(np.isfinite(dg)) and np.all(dg > 0)):
        out.update(certified=False, reason='nonpositive diagonal'); return out
    s = 1.0 / np.sqrt(dg)
    if s.min() < 2.0 ** -100 or s.max() > 2.0 ** 100:
        out.update(certified=False, reason='scaling out of range'); return out
    S = sp.diags(s)
    Hs = (S @ H @ S).tocsr()
    Hs = (sp.tril(Hs) + sp.tril(Hs, -1).T).tocsr()                      # exact symmetric copy of the lower part
    g2 = gam(2) / (1 - gam(2))
    Es = (S @ Err @ S).tocsr()
    Es = (Es + g2 * _abs(Hs)).tocsr()
    rn = int(np.diff(Es.indptr).max())
    Es = Es * upper_factor(rn + 8)
    eps = float(np.asarray(Es.sum(1)).max()) * upper_factor(rn + 8)
    tau_s, eps_uf = underflow_budget(info['envelope']['Q'], float(s.max()), n)
    out.update(tau_s=tau_s, eps_underflow=eps_uf, eps_entrywise=eps)
    if return_mats: out['_mats'] = dict(H=H, Err=Err, s=s, Hs=Hs, Es=Es, tau_s=tau_s)
    if not math.isfinite(eps_uf):
        out.update(certified=False, reason='underflow envelope not finite (inconclusive)'); return out
    eps = (eps + eps_uf) * (1 + 8 * U)
    hd = Hs.diagonal()
    tr = float(hd.sum()) * upper_factor(n); maxd = float(hd.max())
    Mterm = 3.0 * (2.0 * n + maxd) * n * ETA * (1 + 8 * U)
    cR_I = (gam(n + 1) / (1 - gam(n + 1)) * tr + Mterm) * (1 + 8 * U)
    try:
        p, t, finfo = factor_pattern_counts(Hs, backend)
    except ArithmeticError as e:
        out.update(certified=False, reason=f'unshifted factorization failed ({e})', eps=eps, cR_boundI=cR_I); return out
    a_perm = hd[p]
    beta = np.array([gam(int(ti) + 2) for ti in t])
    delta2 = beta * a_perm / (1 - beta)
    cR = (float(delta2.sum()) * upper_factor(n) + Mterm) * (1 + 8 * U)
    c = (cR + eps) * (1 + 8 * U)
    out.update(eps=eps, cR=cR, cR_boundI=cR_I, c=c, L_nnz=finfo['L_nnz'], min_scaled_diag=float(hd.min()))
    if not c < 0.5 * hd.min():
        out.update(certified=False, reason='shift too large'); return out
    At = Hs.tolil(copy=True)
    newd = prev_float(hd - c)
    At.setdiag(newd)
    At = At.tocsr()
    assert np.all(At.diagonal() <= hd - c), 'shift rounding'
    ok, why = chol_test(At, p, backend)
    out.update(certified=bool(ok), reason=why, test_s=time.perf_counter() - t0)
    if lmin_estimate:
        out['lmin_est'] = lambda_min_estimate(Hs)
        out['margin_est'] = out['lmin_est'] - c
    return out


def lambda_min_estimate(Hs):
    """Diagnostic estimate (not a bound) of lambda_min of the scaled matrix."""
    n = Hs.shape[0]
    if n <= 4000:
        import scipy.linalg as sla
        return float(sla.eigvalsh(Hs.toarray(), subset_by_index=[0, 0])[0])
    from scipy.sparse.linalg import eigsh
    try:
        v = eigsh(Hs.tocsc(), k=1, sigma=0.0, which='LM', return_eigenvectors=False)
        return float(v[0])
    except Exception as e:                                               # noqa: BLE001
        return float('nan')


def certified_upper(A, J, nH, est, coarse_groups=(), fine_groups=(), backend='cvxopt', gate=None, lmin=False):
    """DEV2-style ladder: est + {1e-6, max(1e-4, 1e-3 est), 1e-2}, then the gate value (default: largest float < 0.8)."""
    gate = prev_float(0.8) if gate is None else gate
    tries = sorted({float(est + max(1e-6, 1e-6 * abs(est))), float(est + max(1e-4, 1e-3 * abs(est))),
                    float(est + 1e-2)})
    att = []
    for th in tries:
        if th >= 1.0: continue
        r = certify(A, J, nH, th, coarse_groups, fine_groups, backend, lmin_estimate=lmin)
        att.append(r)
        if r.get('certified'): break
    best = min((r['theta'] for r in att if r.get('certified')), default=None)
    if not (best is not None and best <= gate) and est < gate:
        r = certify(A, J, nH, gate, coarse_groups, fine_groups, backend, lmin_estimate=lmin); att.append(r)
    best = min((r['theta'] for r in att if r.get('certified')), default=None)   # recomputed after the fallback
    ok_gate = best is not None and best <= gate
    return dict(upper=best, certified_lt_gate=bool(ok_gate), gate=float(gate), attempts=att)


# ============================================================================== dense-J path (pair 3, explicit Chebyshev J)
def _dense_group_vector(Jd, nF, g):
    """d = fl(J 1_g - chi) entrywise by fsum from the dense stored J (coarse group); zero for fine groups."""
    d = np.zeros(nF)
    chi_mask = np.zeros(nF, bool); chi_mask[g['chi']] = True
    if 'coarse' in g:
        sub = Jd[:, g['coarse']]
        rows = np.nonzero(np.any(sub != 0, axis=1) | chi_mask)[0]
        for i in rows:
            vals = sub[i][sub[i] != 0].tolist()
            if chi_mask[i]:
                vals.append(-1.0)
            d[i] = math.fsum(vals)
    return d, chi_mask


def certify_dense(A, Jd, nH, theta, coarse_groups=(), fine_groups=(), lmin_estimate=False, return_mats=False):
    """certify() for a dense stored J-hat: same target, congruence, split evaluation, error contract and Rump test.
    Ordinary blocks: AW by the sparse product (gamma_mA), W^T(AW) by BLAS (gamma_nF; any blocking/FMA, no Strassen).
    The test is CHOLMOD supernodal LL^T (cvxopt) with a fixed AMD order, as in certify(backend='cvxopt')."""
    import cvxopt, cvxopt.cholmod as cm, cvxopt.amd as amd
    t0 = time.perf_counter()
    A = sp.csr_matrix(A, dtype=float); nF = A.shape[0]; nD = nF - nH
    Jd = np.array(Jd, dtype=float, copy=True)
    if Jd.shape != (nF, nH): raise ValueError('J has the wrong shape')
    if not (np.all(np.isfinite(A.data)) and np.all(np.isfinite(Jd))): raise ValueError('non-finite input')
    theta = float(theta)
    cg, fg = check_groups(nH, nF, coarse_groups, fine_groups)
    piv_c = np.array([g['pivot'] for g in cg], dtype=np.int64)
    piv_f = np.array([g['pivot'] for g in fg], dtype=np.int64)
    Aabs = _abs(A); mA = int(np.diff(A.indptr).max())
    asym = (A - A.T).tocsr(); asym.eliminate_zeros()
    Asym_half = _abs(asym) * 0.5 if asym.nnz else None                 # ~|A - A_sym|; halving may lose ETA/2 (subnormal)
    keep_c = np.ones(nH, bool); keep_c[piv_c] = False
    keep_d = np.ones(nD, bool); keep_d[piv_f - nH] = False
    groups = [dict(g, kind='coarse') for g in cg] + [dict(g, kind='fine') for g in fg]
    # ---- group columns (split form) from the stored J, before the pivot columns are removed
    yh, ey, dd, rr, chim = [], [], [], [], []
    for g in groups:
        d, chi_mask = _dense_group_vector(Jd, nF, g)
        rho = U * np.abs(d) / (1 - U)
        a_chi = _rowwise_fsum_cols(A, g['chi'], nF)
        y = a_chi + A @ d
        e = U * np.abs(a_chi) + gam(mA) * (Aabs @ np.abs(d)) + Aabs @ rho + U * np.abs(y)
        if Asym_half is not None:
            e = e + Asym_half @ (chi_mask.astype(float) + np.abs(d) + rho)
        yh.append(y); ey.append(e); dd.append(d); rr.append(rho); chim.append(chi_mask)
    Jc = max([float(np.abs(Jd[:, b:b + 256]).sum(0).max()) for b in range(0, nH, 256)], default=0.0)
    envelope = _envelope(nF, mA, nF, Aabs, Asym_half, Jc, theta, yh, ey, dd, chim)
    # ---- ordinary blocks
    Jd[:, ~keep_c] = 0.0
    W = Jd; Wabs = np.abs(W)
    AW = np.asarray(A @ W)
    EY = gam(mA) * np.asarray(Aabs @ Wabs)
    if Asym_half is not None: EY += np.asarray(Asym_half @ Wabs)
    Hcc = W.T @ AW
    Ecc = Wabs.T @ (gam(nF) * np.abs(AW) + EY)
    Hdc = AW[nH:].copy(); Edc = EY[nH:].copy()
    del AW, EY
    Hdc[~keep_d] = 0.0; Edc[~keep_d] = 0.0
    Kd = sp.diags(keep_d.astype(float))
    Hdd = (Kd @ (theta * A[nH:, nH:]) @ Kd).tocsr()
    Edd = (U * _abs(Hdd) / (1 - U)).tocsr()
    if Asym_half is not None: Edd = (Edd + theta * (Kd @ Asym_half[nH:, nH:] @ Kd)).tocsr()
    # ---- insert group columns; detail-detail entries as lower-triangle triplets
    tr_r, tr_c, tr_v, tr_e = [], [], [], []
    gg = []
    for a_, g in enumerate(groups):
        p = g['pivot']; y, e = yh[a_], ey[a_]
        v = W.T @ y; ev = Wabs.T @ (gam(nF) * np.abs(y) + e)
        v[~keep_c] = 0.0; ev[~keep_c] = 0.0
        vd = y[nH:].copy(); evd = e[nH:].copy()
        if g['kind'] == 'fine':
            vd_t = theta * vd; evd = theta * evd + U * np.abs(vd_t) / (1 - U); vd = vd_t
        vd[~keep_d] = 0.0; evd[~keep_d] = 0.0
        if g['kind'] == 'coarse':
            Hcc[:, p] = v; Hcc[p, :] = v; Ecc[:, p] = ev; Ecc[p, :] = ev
            Hdc[:, p] = vd; Edc[:, p] = evd
        else:
            r = p - nH
            Hdc[r, :] = v; Edc[r, :] = ev
            idx = np.nonzero((vd != 0) | (evd != 0))[0]
            tr_r.append(np.maximum(idx, r)); tr_c.append(np.minimum(idx, r)); tr_v.append(vd[idx]); tr_e.append(evd[idx])
        for b_ in range(a_ + 1):
            h = groups[b_]; q = h['pivot']
            s1 = math.fsum(y[chim[b_]])
            dh = dd[b_]; sup = np.nonzero(dh)[0]
            s2 = float(np.dot(dh[sup], y[sup])) if len(sup) else 0.0
            val = s1 + s2
            err = (U * abs(s1) + float(e[chim[b_]].sum()) * (1 + gam(nF))
                   + gam(max(1, len(sup))) * float(np.abs(dh[sup]) @ np.abs(y[sup]))
                   + float(rr[b_][sup] @ (np.abs(y[sup]) + e[sup]))
                   + float((np.abs(dh[sup]) + rr[b_][sup]) @ e[sup]) + U * abs(val))
            if g['kind'] == 'fine' and h['kind'] == 'fine':
                val_t = theta * val; err = theta * err + U * abs(val_t) / (1 - U); val = val_t
            gg.append((max(p, q), min(p, q), val, err))
    for (i, j, val, err) in gg:                                          # group-group entries last
        if i < nH:
            Hcc[i, j] = Hcc[j, i] = val; Ecc[i, j] = Ecc[j, i] = err
        elif j < nH:
            Hdc[i - nH, j] = val; Edc[i - nH, j] = err
        else:
            tr_r.append(np.array([i - nH])); tr_c.append(np.array([j - nH])); tr_v.append(np.array([val])); tr_e.append(np.array([err]))
    del W, Wabs
    if tr_r:
        rr_ = np.concatenate(tr_r); cc_ = np.concatenate(tr_c)
        Hg = sp.csr_matrix((np.concatenate(tr_v), (rr_, cc_)), shape=(nD, nD))
        Eg = sp.csr_matrix((np.concatenate(tr_e), (rr_, cc_)), shape=(nD, nD))
    else:
        Hg = sp.csr_matrix((nD, nD)); Eg = sp.csr_matrix((nD, nD))
    Hl = (sp.tril(Hdd, format='csr') + Hg).tocsr(); El = (sp.tril(Edd, format='csr') + Eg).tocsr()
    pat = Hl.copy(); pat.data = np.full(pat.nnz, FLOOR); El = (El + pat).tocsr()
    Hdd = (Hl + sp.tril(Hl, -1).T).tocsr(); Edd = (El + sp.tril(El, -1).T).tocsr()
    il = np.tril_indices(nH, -1)
    Hcc[il[1], il[0]] = Hcc[il]; Ecc[il[1], il[0]] = Ecc[il]           # exact symmetric copy of the lower part
    del il
    K = 2 * (mA + nF) + 4 * nF.bit_length() + 64
    if K * U > 0.25: raise ValueError('rounding budget too large for the error analysis (K u > 1/4)')
    fK = upper_factor(K)
    np.maximum(Ecc * fK, FLOOR, out=Ecc); np.maximum(Edc * fK, FLOOR, out=Edc)
    Edd = _floor(Edd * fK)
    dg = np.concatenate([np.diag(Hcc).copy(), Hdd.diagonal()])
    out = dict(theta=theta, contract=CONTRACT + '; dense explicit J path', revision=CERT_REVISION, versions=versions(),
               assumptions=ASSUMPTIONS, backend='cvxopt',
               n=nF, nF=nF, nH=nH, n_coarse_groups=len(cg), n_fine_groups=len(fg), mA=mA, mJ=nF,
               A_exactly_symmetric=bool(asym.nnz == 0), asym_max=float(abs(asym).max()) if asym.nnz else 0.0,
               group_sizes=[int(len(g.get('coarse', g.get('detail')))) for g in groups],
               chi_sizes=[int(len(g['chi'])) for g in groups],
               d_max_on_chi=[float(np.max(np.abs(dd[i][chim[i]]))) if chim[i].any() else 0.0 for i in range(len(groups))],
               assemble_s=time.perf_counter() - t0)
    out['runtime_checks'] = runtime_checks()
    if not out['runtime_checks']['ok']:
        out.update(certified=False, reason='runtime environment check failed (inconclusive)'); return out
    if not (np.all(np.isfinite(dg)) and np.all(dg > 0)):
        out.update(certified=False, reason='nonpositive diagonal'); return out
    s = 1.0 / np.sqrt(dg)
    if s.min() < 2.0 ** -100 or s.max() > 2.0 ** 100:
        out.update(certified=False, reason='scaling out of range'); return out
    sc, sd = s[:nH], s[nH:]
    g2 = gam(2) / (1 - gam(2))
    Hcc *= sc[:, None]; Hcc *= sc[None, :]
    Hdc *= sd[:, None]; Hdc *= sc[None, :]
    Sd = sp.diags(sd); Hdd = (Sd @ Hdd @ Sd).tocsr(); Hdd = (sp.tril(Hdd) + sp.tril(Hdd, -1).T).tocsr()
    Hcc[np.triu_indices(nH, 1)] = Hcc.T[np.triu_indices(nH, 1)]         # keep the scaled coarse block symmetric
    Ecc *= sc[:, None]; Ecc *= sc[None, :]; Ecc += g2 * np.abs(Hcc)
    Edc *= sd[:, None]; Edc *= sc[None, :]; Edc += g2 * np.abs(Hdc)
    Edd = (Sd @ Edd @ Sd).tocsr() + g2 * _abs(Hdd)
    fr = upper_factor(nF + 8)
    rs = np.concatenate([Ecc.sum(1) + Edc.sum(0), Edc.sum(1) + np.asarray(Edd.sum(1)).ravel()])
    eps = float(rs.max()) * fr * fr
    tau_s, eps_uf = underflow_budget(envelope['Q'], float(s.max()), nF)
    out.update(tau_s=tau_s, eps_underflow=eps_uf, eps_entrywise=eps, envelope=envelope, K_roundings=int(K))
    if return_mats:                                                      # small cases only (tests)
        Hs_full = sp.bmat([[sp.csr_matrix(Hcc), sp.csr_matrix(Hdc).T], [sp.csr_matrix(Hdc), Hdd]], format='csr')
        Es_full = sp.bmat([[sp.csr_matrix(Ecc), sp.csr_matrix(Edc).T], [sp.csr_matrix(Edc), Edd]], format='csr') * fr
        out['_mats'] = dict(Hs=Hs_full, Es=Es_full, s=s, tau_s=tau_s)
    del Ecc, Edc, Edd, rs
    if not math.isfinite(eps_uf):
        out.update(certified=False, reason='underflow envelope not finite (inconclusive)'); return out
    eps = (eps + eps_uf) * (1 + 8 * U)
    hd = np.concatenate([np.diag(Hcc).copy(), Hdd.diagonal()])
    n = nF
    Mterm = 3.0 * (2.0 * n + float(hd.max())) * n * ETA * (1 + 8 * U)
    cR_I = (gam(n + 1) / (1 - gam(n + 1)) * float(hd.sum()) * upper_factor(n) + Mterm) * (1 + 8 * U)
    # ---- lower triangle of H-hat_s (global indices), the AMD order and the stored factor pattern
    rc, ccl = np.tril_indices(nH, -1)
    rD, cD = np.nonzero(Hdc)
    Ld = sp.tril(Hdd, -1, format='coo')
    rows = np.concatenate([np.arange(n), rc, rD + nH, Ld.row + nH]).astype(np.int64)
    cols = np.concatenate([np.arange(n), ccl, cD, Ld.col + nH]).astype(np.int64)
    offv = np.concatenate([Hcc[rc, ccl], Hdc[rD, cD], Ld.data])
    del rc, ccl, rD, cD, Ld
    del Hcc, Hdc, Hdd
    nnz_lower = int(len(rows))
    cvR = cvxopt.matrix(rows); cvC = cvxopt.matrix(cols)
    del rows, cols
    M0 = cvxopt.spmatrix(cvxopt.matrix(np.concatenate([hd, offv])), cvR, cvC, (n, n))
    p = amd.order(M0)
    cm.options['supernodal'] = 2; cm.options['nmethods'] = 1; cm.options['postorder'] = False
    F = cm.symbolic(M0, p=p, uplo='L')
    try:
        cm.numeric(M0, F)
    except ArithmeticError as ex:
        out.update(certified=False, reason=f'unshifted factorization failed ({ex})', eps=eps, cR_boundI=cR_I); return out
    if lmin_estimate:
        from scipy.sparse.linalg import LinearOperator, eigsh
        def solve(x):
            b = cvxopt.matrix(np.ascontiguousarray(np.asarray(x, dtype=float).reshape(-1)), (n, 1))
            cm.solve(F, b); return np.array(b).ravel()
        try:
            mu = eigsh(LinearOperator((n, n), matvec=solve, dtype=float), k=1, which='LA', tol=1e-10,
                       maxiter=3000, return_eigenvectors=False)[0]
            out['lmin_est'] = float(1.0 / mu)
        except Exception:                                                # noqa: BLE001
            out['lmin_est'] = float('nan')
    Lf = cm.getfactor(F)                                                 # (converts F to symbolic)
    LI = np.array(Lf.I).ravel(); LJ = np.array(Lf.J).ravel()
    t = np.bincount(LI[LI > LJ], minlength=n).astype(np.int64)
    L_nnz = int(len(LI)); del Lf, LI, LJ
    del F, M0
    pp = np.array(list(p), dtype=np.int64)
    beta = np.array([gam(int(ti) + 2) for ti in t])
    a_perm = hd[pp]
    cR = (float((beta * a_perm / (1 - beta)).sum()) * upper_factor(n) + Mterm) * (1 + 8 * U)
    c = (cR + eps) * (1 + 8 * U)
    out.update(eps=eps, cR=cR, cR_boundI=cR_I, c=c, L_nnz=L_nnz, min_scaled_diag=float(hd.min()), nnz_lower=nnz_lower)
    if 'lmin_est' in out: out['margin_est'] = out['lmin_est'] - c
    if not c < 0.5 * hd.min():
        out.update(certified=False, reason='shift too large'); return out
    newd = prev_float(hd - c)
    assert np.all(newd <= hd - c), 'shift rounding'
    M1 = cvxopt.spmatrix(cvxopt.matrix(np.concatenate([newd, offv])), cvR, cvC, (n, n))
    del offv
    F1 = cm.symbolic(M1, p=p, uplo='L')
    try:
        cm.numeric(M1, F1); ok, why = True, 'completed'
        b = cvxopt.matrix(1.0, (n, 1)); cm.solve(F1, b); ok = bool(np.all(np.isfinite(np.array(b))))
    except ArithmeticError as ex:
        ok, why = False, f'ArithmeticError({ex})'
    out.update(certified=ok, reason=why, test_s=time.perf_counter() - t0)
    return out


def certified_upper_dense(A, Jd, nH, est, coarse_groups=(), fine_groups=(), gate=None, lmin=False):
    """certified_upper() ladder with certify_dense()."""
    gate = prev_float(0.8) if gate is None else gate
    tries = sorted({float(est + max(1e-6, 1e-6 * abs(est))), float(est + max(1e-4, 1e-3 * abs(est))),
                    float(est + 1e-2)})
    att = []
    for th in tries:
        if th >= 1.0: continue
        r = certify_dense(A, Jd, nH, th, coarse_groups, fine_groups, lmin_estimate=lmin); att.append(r)
        if r.get('certified'): break
    best = min((r['theta'] for r in att if r.get('certified')), default=None)
    if not (best is not None and best <= gate) and est < gate:
        r = certify_dense(A, Jd, nH, gate, coarse_groups, fine_groups, lmin_estimate=lmin); att.append(r)
    best = min((r['theta'] for r in att if r.get('certified')), default=None)   # recomputed after the fallback
    ok_gate = best is not None and best <= gate
    return dict(upper=best, certified_lt_gate=bool(ok_gate), gate=float(gate), attempts=att)
