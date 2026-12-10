"""Gate A development driver, round 2.  DEVELOPMENT ONLY.

Masks: development seeds 44000-44007 per family, the declared stress fixtures (GATEA_STRESS_SCAN_2026-10-26.json)
and the labelled prior island fixtures.  The held-out pool (45000+) is never generated (gateA_lib asserts it).

Construction LOD-l-<set> on the HB pair (j, j+1): for every coarse hat p_y in the corrected set,
    j_y = p_y - E_w c_y,   c_y = (E_w^T A E_w)^{-1} E_w^T A p_y,
with E_w the detail injections of the new level-(j+1) nodes whose fine star lies in omega_l(y) (coarse star of y plus
l vertex layers of coarse elements).  Pi J = I exactly (the update lies in ker Pi).  Corrected sets: 'near' = coarse
hats whose coarse star meets the high region, the high region being read from the coefficient alone
(gateA_lib.high_from_coefficient: elements above the geometric mean of the extreme values; EMPTY for a constant
coefficient, so LOD1-near = standard HB at C = 1), or 'all'.  No component labelling is used by any variant.

Implementation: geometry-only preprocessing per mesh pair and radius (timed and reported separately, reused
on the fixed mesh): coarse patch/element incidence by sparse products, interior detail sets, and for every patch the
positions of its local matrix and right-hand-side entries in the fixed element sparsity pattern of A_{j+1}.
Coefficient-dependent work per case (all charged to the setup time): assembly of A_{j+1} (at L_k and Galerkin-restricted
when j+1 < L_k), mapping into the fixed pattern, high-region discovery, one indexed gather of all local matrices,
batched dense solves grouped by patch size, J assembly (CSR, the detail rows are a zero-copy view) and the coarse
Galerkin operator J^T A J.  No per-hat scan of global arrays.

Phases (rows keyed by the full case identity incl. the mask hash, a configuration hash and the producer/input hashes;
restarts refuse rows of another producer and duplicates; the final record is written atomically after a coverage check):
  validate  untimed.  Per variant: Pi J, reconstruction, analysis-after-synthesis, adjoint, finiteness, support inside
            the declared patches, SPD of the coarse operator (CHOLMOD), scale-aware local stationarity, nnz cap ratio,
            changed columns, update rank (dense pairs), normalized high-region defects on X (Lemma B space).
            Spectra: dense with eigenpair residuals (n_H <= DENSE_VARIANT_MAX), otherwise Lanczos Ritz values (Rayleigh-
            Ritz lower bounds, residual inclusion).  For every split a CERTIFIED upper bound (Rump-type floating-point
            certificate of positive definiteness of diag-scaled [[A_c, B],[B^T, theta D]]).  Standard split: full dense
            spectrum for n_H <= DENSE_STANDARD_MAX (r(theta), Corollary F floors), otherwise Ritz count lower bounds.
            Exact global extension on the dense pairs (algebraic reference).
  select    untimed.  GMG tolerance for the classical baseline per (family, level, contrast): the loosest rtol in the
            grid meeting relative FE-energy error and both goal errors <= 1e-2 against a same-level CHOLMOD reference
            (one refinement step) on every development mask.
  time      timed, run alone.  One warm-up and five repetitions of the coefficient-dependent setup and of one-field
            analysis and synthesis per variant (plus batched fields), and of the classical baseline (assembly + GMG
            setup + PCG solve at max(L_k, j+1), frozen tolerance).  tracemalloc peaks and retained bytes measured in
            separate untimed runs.
C = 1 is mask-independent (constant coefficient, empty near set): computed once per pair, key family 'const'.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, time, hashlib, argparse, tracemalloc, warnings
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
from scipy.sparse.linalg import eigsh, LinearOperator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sa_core as S
import sa_harness as Hn
import gateA_lib as L
import sksparse.cholmod as chm

U = 2.0 ** -53
PAIRS = (1, 2, 3, 4)
CONTRASTS = (1.0, 1e2, 1e4, 1e6, 1e8)
VARIANTS = {'LOD1-near': (1, 'near'), 'LOD1-all': (1, 'all'), 'LOD2-near': (2, 'near'), 'LOD2-all': (2, 'all')}
TIMED = ('LOD1-near', 'LOD2-near', 'LOD2-all')     # LOD1-all: spectral diagnostic only (not timed)
PRIMARY = None                                     # development: no primary; the freeze names it
THETAS = (0.75, 0.8, 0.9, 0.95)
GATE_THETA = 0.8
DENSE_VARIANT_MAX = 1000
DENSE_STANDARD_MAX = 4000
RITZ_K_STANDARD = 8
RTOL_GRID = [0.5, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001] + [10.0 ** (-k) for k in range(4, 11)]
ACCURACY = 1e-2
CHANNELS = (1, 4, 16, 64)
REPS = 5
CHUNK = 2048
CODE = ('gateA_dev.py', 'gateA_lib.py', 'sa_core.py', 'sa_harness.py', '../../oa_lifting.py', '../../ofwno_core.py',
        '../../coarse_meshes.py', '../../grf_field.py', '../../frozen_basis.py')
INPUTS = (L.T7B, 'GATEA_STRESS_SCAN_2026-10-26.json')
CONFIG = dict(PAIRS=PAIRS, CONTRASTS=CONTRASTS, VARIANTS=VARIANTS, TIMED=TIMED, PRIMARY=PRIMARY, THETAS=THETAS, GATE_THETA=GATE_THETA,
              DENSE_VARIANT_MAX=DENSE_VARIANT_MAX, DENSE_STANDARD_MAX=DENSE_STANDARD_MAX, RTOL_GRID=RTOL_GRID,
              ACCURACY=ACCURACY, CHANNELS=CHANNELS, REPS=REPS, CHUNK=CHUNK, RITZ_K_STANDARD=RITZ_K_STANDARD)
CONFIG_SHA = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()


def gam(k):
    return k * U / (1 - k * U)


def sha_file(f):
    return hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()


def producer():
    return dict(code={f: sha_file(f) for f in CODE}, inputs={f: sha_file(f) for f in INPUTS}, config=CONFIG_SHA)


def chol(M):
    """CHOLMOD supernodal LL^T with METIS ordering; raises on loss of positive definiteness (warnings are errors)."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', chm.CholmodWarning)
        return chm.cho_factor(sp.csc_matrix(M), order='metis', supernodal_mode='supernodal')


# ============================================================================== masks and cases
def fixture_masks():
    sc = json.load(open(os.path.join(HERE, INPUTS[1])))
    fx = []
    for key, v in sorted(sc['selection'].items()):
        if v.get('seed') is not None:
            fam, crit = key.split('/'); fx.append((fam, int(v['seed']), f'stress {crit}'))
    fx += [(fam, s, 'prior island fixture') for fam, s in L.PRIOR_ISLAND_FIXTURES]
    return fx


def all_masks():
    out = [(fam, s, 'development') for fam in ('channels', 'barriers') for s in L.DEV_SEEDS]
    seen = {(f, s) for f, s, _ in out}
    for f, s, lab in fixture_masks():
        if (f, s) in seen:
            out = [(a, b, c + f' + {lab}' if (a, b) == (f, s) else c) for a, b, c in out]
        else:
            out.append((f, s, lab)); seen.add((f, s))
    return out


def case_list(masks, pairs, with_level=False):
    """Expected keys.  C = 1 once per pair (family 'const', seed 0)."""
    keys = []
    for j in pairs:
        keys.append(('const', 0, '-', j, 1.0))
        for f, s, _ in masks:
            ms = L.mask_sha(L.mask_of(f, s))[:16]
            for C in CONTRASTS[1:]:
                keys.append((f, s, ms, j, C))
    return keys


def key_str(t):
    return '|'.join(str(p) for p in t) + '|' + CONFIG_SHA[:12]


def case_inputs(fam, seed, C):
    """(geometry view, mask, coefficient) for a case; C = 1 is the shared constant case."""
    if fam == 'const':
        G = L.view_for('channels', 1.0); n = len(G.elem[G.Lk])
        return G, np.zeros(n, bool), np.ones(n)
    G = L.view_for(fam, C); mask = L.mask_of(fam, seed)
    return G, mask, L.coefficient(fam, mask, C)


# ============================================================================== geometry-only preprocessing
class PairStructure:
    """Everything about the mesh pair (j, j+1) and the patch radii that does not depend on the coefficient."""

    def __init__(self, G, j):
        t0 = time.perf_counter()
        H = G.H; self.G, self.j = G, j
        self.nH, self.nF = len(H.nodes[j]), len(H.nodes[j + 1]); self.n_new = self.nF - self.nH
        assert np.array_equal(H.nodes[j + 1][:self.nH], H.nodes[j]), 'coarse-first ordering expected'
        self.P = sp.csr_matrix(H.P[j + 1], dtype=float)
        assert abs(self.P[:self.nH] - sp.identity(self.nH, format='csr')).max() == 0, 'P must be I on coarse rows'
        E = sp.csc_matrix(H.E[j + 1])
        assert E.shape == (self.nF, self.n_new) and np.array_equal(E.indices, np.arange(self.nH, self.nF)) \
            and np.all(E.data == 1), 'E must be the injection [0; I]'
        assert np.array_equal(H.nodes[j + 1][self.nH:], H.new[j + 1]), 'new nodes must follow the coarse nodes'
        el = G.elem[j + 1]; l = G.loc[j + 1][el]
        a_ = np.repeat(l, 3, 1).ravel(); b_ = np.tile(l, (1, 3)).ravel(); m = (a_ >= 0) & (b_ >= 0)
        self.keys = np.unique(a_[m].astype(np.int64) * self.nF + b_[m])
        self.zero_slot = len(self.keys)
        self.patches = {}
        self.t_pattern = time.perf_counter() - t0

    def pos(self, r, c):
        k = np.asarray(r, np.int64) * self.nF + np.asarray(c, np.int64)
        p = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        return np.where(self.keys[p] == k, p, self.zero_slot).astype(np.int32)

    def build_patches(self, ell):
        if ell in self.patches: return self.patches[ell]
        t0 = time.perf_counter()
        G, j, H = self.G, self.j, self.G.H
        el_c = G.elem[j]; ne = len(el_c); ng = len(G.coords)
        N = sp.csr_matrix((np.ones(3 * ne), (el_c.ravel(), np.repeat(np.arange(ne), 3))), shape=(ng, ne))
        N.sum_duplicates(); N.data[:] = 1
        patch = N[H.nodes[j]].tocsr()
        for _ in range(ell):
            nod = (patch @ N.T).tocsr(); nod.data[:] = 1
            patch = (nod @ N).tocsr(); patch.data[:] = 1
        el_f = G.elem[j + 1]; parent = np.arange(len(el_f)) // 4
        Wc = sp.csr_matrix((np.ones(el_f.size), (el_f.ravel(), np.repeat(parent, 3))), shape=(ng, ne))
        Wc.sum_duplicates(); Wc.data[:] = 1
        Wn = Wc[H.new[j + 1]].tocsr(); deg = np.diff(Wn.indptr)
        cnt = (patch @ Wn.T).tocsr(); cnt.sort_indices()
        inter = cnt.data == deg[cnt.indices]
        Pc = self.P.tocsc()
        per_y = []
        for y in range(self.nH):
            sl = slice(cnt.indptr[y], cnt.indptr[y + 1])
            per_y.append((cnt.indices[sl][inter[sl]], Pc.indices[Pc.indptr[y]:Pc.indptr[y + 1]],
                          Pc.data[Pc.indptr[y]:Pc.indptr[y + 1]]))
        m_y = np.array([len(t) for t, _, _ in per_y]); s_max = max(len(r) for _, r, _ in per_y)
        buckets = []
        for m in np.unique(m_y):
            if m == 0: continue
            Y = np.nonzero(m_y == m)[0]
            W = np.stack([self.nH + per_y[y][0] for y in Y]).astype(np.int64)
            R = np.full((len(Y), s_max), -1, np.int64); V = np.zeros((len(Y), s_max))
            for i, y in enumerate(Y):
                r, v = per_y[y][1], per_y[y][2]; R[i, :len(r)] = r; V[i, :len(r)] = v
            posA = np.empty((len(Y), m, m), np.int32); posR = np.empty((len(Y), m, s_max), np.int32)
            for i0 in range(0, len(Y), 256):                            # bounded int64 temporaries
                w = W[i0:i0 + 256]; r = R[i0:i0 + 256]; n = len(w)
                posA[i0:i0 + n] = self.pos(w[:, :, None], w[:, None, :])
                pr = self.pos(w[:, :, None], np.where(r >= 0, r, 0)[:, None, :])
                posR[i0:i0 + n] = np.where((r >= 0)[:, None, :], pr, self.zero_slot)
            assert (posA[:, np.arange(m), np.arange(m)] != self.zero_slot).all(), 'diagonal outside the pattern'
            buckets.append(dict(m=int(m), Y=Y, W=W, posA=posA, posR=posR, V=V))
        info = dict(seconds=time.perf_counter() - t0, n_patches=int((m_y > 0).sum()), m_median=float(np.median(m_y)),
                    m_max=int(m_y.max()), n_buckets=len(buckets),
                    bytes=int(sum(b['W'].nbytes + b['posA'].nbytes + b['posR'].nbytes + b['V'].nbytes + b['Y'].nbytes
                                  for b in buckets)))
        self.patches[ell] = (buckets, info, m_y)
        return self.patches[ell]


_STRUCT = {}


def structure(G, j):
    key = (id(G.H), j)
    if key not in _STRUCT: _STRUCT[key] = PairStructure(G, j)
    return _STRUCT[key]


# ============================================================================== coefficient-dependent construction
def fine_operator(G, a, j):
    """A_{j+1} for the given L_k coefficient: direct P1 assembly at levels >= L_k, exact Galerkin restriction below."""
    jf = j + 1
    if jf >= G.Lk: return Hn.assemble_level(G, jf, a)
    A = Hn.assemble_level(G, G.Lk, a)
    for k in range(G.Lk, jf, -1):
        P = G.H.P[k]; A = (P.T @ A @ P).tocsc()
    return A


def canon(st, A):
    A = sp.csr_matrix(A); A.sum_duplicates(); A.sort_indices()
    rows = np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr))
    k = rows * st.nF + A.indices
    p = np.searchsorted(st.keys, k)
    if not (p < len(st.keys)).all() or not np.array_equal(st.keys[p], k):
        raise RuntimeError('A_{j+1} has an entry outside the fixed element pattern')
    data = np.zeros(len(st.keys) + 1); data[p] = A.data
    return data


def near_set(G, j, a):
    hi = L.high_from_coefficient(a)
    he = L.hi_elements_mask(G, hi, j)
    flag = np.zeros(len(G.coords), bool); flag[G.elem[j][he].ravel()] = True
    return flag[G.H.nodes[j]]


def detail_view(st, J):
    """Rows nH: of a CSR matrix as a CSR matrix sharing J's arrays (no copy)."""
    s = J.indptr[st.nH]
    return sp.csr_matrix((J.data[s:], J.indices[s:], J.indptr[st.nH:] - s), shape=(st.n_new, st.nH), copy=False)


def construct(G, j, a, ell, cset, check=False):
    """Coefficient-dependent setup.  Returns J (CSR), J_low (view), A_c = J^T A J, A, timings, info."""
    st = structure(G, j); buckets, pinfo, _ = st.build_patches(ell)
    t = {}; t0 = time.perf_counter()
    A = fine_operator(G, a, j); t['assembly'] = time.perf_counter() - t0
    t1 = time.perf_counter(); data = canon(st, A); t['pattern_map'] = time.perf_counter() - t1
    t1 = time.perf_counter()
    sel = near_set(G, j, a) if cset == 'near' else np.ones(st.nH, bool)
    t['discovery'] = time.perf_counter() - t1
    t1 = time.perf_counter()
    rows, cols, vals = [], [], []; worst = 0.0; ncorr = 0; mmax = 0
    for b in buckets:
        msk = sel[b['Y']]
        if not msk.any(): continue
        Y, W, PA, PR, V = b['Y'][msk], b['W'][msk], b['posA'][msk], b['posR'][msk], b['V'][msk]
        m = b['m']; ncorr += len(Y); mmax = max(mmax, m)
        for i0 in range(0, len(Y), CHUNK):
            sl = slice(i0, i0 + CHUNK)
            Aloc = data[PA[sl]]
            rhs = np.einsum('nms,ns->nm', data[PR[sl]], V[sl])
            c = np.linalg.solve(Aloc, rhs[..., None])[..., 0]
            if check:
                res = np.linalg.norm(np.einsum('nab,nb->na', Aloc, c) - rhs, axis=1)
                scale = np.linalg.norm(Aloc, axis=(1, 2)) * np.linalg.norm(c, axis=1) + np.linalg.norm(rhs, axis=1)
                worst = max(worst, float(np.max(res / np.maximum(scale, 1e-300))))
            rows.append(W[sl].ravel()); cols.append(np.repeat(Y[sl], m)); vals.append(-c.ravel())
    t['local_solves'] = time.perf_counter() - t1
    t1 = time.perf_counter()
    if rows:
        corr = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(st.nF, st.nH))
        J = (st.P + corr).tocsr()
    else:
        J = st.P.copy()
    J.sort_indices()
    J_low = detail_view(st, J)
    t['storage'] = time.perf_counter() - t1
    t1 = time.perf_counter(); Ac = (J.T @ (A @ J)).tocsr(); t['galerkin'] = time.perf_counter() - t1
    t['total'] = time.perf_counter() - t0
    info = dict(r_changed=int(ncorr), m_max=int(mmax), patch=pinfo, stationarity=worst if check else None)
    return J, J_low, Ac, A, t, info


def analysis_op(st, J_low, u):
    xc = u[:st.nH]; return xc, u[st.nH:] - J_low @ xc


def synthesis_op(st, J, xc, xw):
    u = J @ xc; u[st.nH:] += xw; return u


# ============================================================================== spectra and certification
def blocks(st, J, A):
    T1 = (sp.csr_matrix(J).T @ sp.csc_matrix(A)).tocsr()
    Ac = (T1 @ J).tocsc(); B = T1[:, st.nH:].tocsc(); D = sp.csc_matrix(A)[st.nH:, st.nH:].tocsc()
    return Ac, B, D


def dense_spectrum(st, J, A, nvec=0):
    Ac, B, D = blocks(st, J, A)
    AH = Ac.toarray(); AH = 0.5 * (AH + AH.T)
    X = chol(D).solve(B.T.toarray())
    M = np.asarray(B @ X); M = 0.5 * (M + M.T)
    lam, V = sla.eigh(M, AH)
    lam, V = lam[::-1], V[:, ::-1]
    v = V[:, 0]; rv = M @ v - lam[0] * (AH @ v)
    chk = dict(top_residual=float(np.linalg.norm(rv) / (np.linalg.norm(M @ v) + abs(lam[0]) * np.linalg.norm(AH @ v)
                                                         + 1e-300)),
               top5_AH_orthonormality=float(np.abs(V[:, :5].T @ AH @ V[:, :5] - np.eye(min(5, V.shape[1]))).max()))
    return lam, chk


def lanczos_top(st, J, A, k):
    """Top generalized eigenvalues of (B D^-1 B^T, A_c) by ARPACK, then an explicit Rayleigh-Ritz on the returned
    vectors: its values are lower bounds of the top-k eigenvalues (interlacing).  eta: residual inclusion radius of
    the top Ritz pair (some eigenvalue lies within eta; it does not certify that it is the largest)."""
    Ac, B, D = blocks(st, J, A)
    fD, fA = chol(D), chol(Ac); n = st.nH
    Kf = lambda v: B @ fD.solve(B.T @ v)
    K = LinearOperator((n, n), matvec=Kf, dtype=float)
    Mop = LinearOperator((n, n), matvec=lambda v: Ac @ v, dtype=float)
    Minv = LinearOperator((n, n), matvec=lambda v: fA.solve(v), dtype=float)
    v0 = np.random.default_rng(12345).standard_normal(n)
    w, X = eigsh(K, k=k, M=Mop, Minv=Minv, which='LA', tol=1e-10, maxiter=50000, v0=v0)
    KX = np.column_stack([Kf(X[:, i]) for i in range(k)]); AX = np.asarray(Ac @ X)
    Kr = X.T @ KX; Ar = X.T @ AX; Kr = 0.5 * (Kr + Kr.T); Ar = 0.5 * (Ar + Ar.T)
    mu, Q = sla.eigh(Kr, Ar); mu, Q = mu[::-1], Q[:, ::-1]
    x = X @ Q[:, 0]; x = x / np.sqrt(x @ (Ac @ x))
    r = Kf(x) - mu[0] * (Ac @ x)
    eta = float(np.sqrt(max(r @ fA.solve(r), 0.0)))
    return mu, dict(ritz=[float(v) for v in mu], eta=eta, arpack=[float(v) for v in sorted(w)[::-1]])


class Certifier:
    """Rigorous floating-point test of gamma^2 < theta for the stored operators J and A (CSR/CSC float64).
    gamma^2 < theta  <=>  M = [[A_c, B],[B^T, theta D]] > 0 (Schur complement; D > 0 is implied).  With S = diag(M)^-1/2
    (any positive diagonal: congruence), let Ms be the computed fl(S fl(M) S).  CHOLMOD's supernodal LL^T of Ms - cI
    (shift by beta) completing implies lambda_min(Ms) > c - c_chol with c_chol = gamma_{n+1}/(1-gamma_{n+1}) tr(Ms)
    (Rump, BIT 46 (2006), order-independent), and ||Ms - S M_exact S||_2 <= c_err, the infinity norm of the entrywise
    bound S (gamma-bounded assembly errors of J^T A J and J^T A E, rounding of theta D) S plus gamma_2|Ms|.  Taking
    c = 1.1 (c_chol + c_err) + 4u gives M_exact > 0.  Underflow is not modelled (no subnormal data occur)."""

    def __init__(self, st, J, A):
        Jc = sp.csc_matrix(J); Ar = sp.csr_matrix(A)
        self.Ac, self.B, self.D = blocks(st, J, A)
        k1 = int(np.diff(Jc.indptr).max())
        g = gam(k1) + gam(k1) * (1 + gam(k1))
        Ja, Aa = abs(Jc), abs(Ar)
        T1a = (Ja.T @ Aa).tocsr()
        self.Wc = (g * (T1a @ Ja)).tocsc(); self.Wb = (g * T1a[:, st.nH:]).tocsc(); self.Dabs = abs(self.D)
        self.n = st.nF

    def test(self, theta):
        M = sp.bmat([[self.Ac, self.B], [self.B.T, theta * self.D]], format='csc')
        d = M.diagonal()
        if not (np.all(np.isfinite(d)) and np.all(d > 0)): return dict(theta=theta, certified=False, reason='diagonal')
        Sd = sp.diags(1.0 / np.sqrt(d))
        Ms = (Sd @ M @ Sd).tocsc()
        W = sp.bmat([[self.Wc, self.Wb], [self.Wb.T, (U * theta) * self.Dabs]], format='csr')
        c_err = (float(np.max(abs(Sd @ W @ Sd).sum(1))) + gam(2) * float(np.max(abs(Ms).sum(1)))) * (1 + gam(8))
        tr = float(Ms.diagonal().sum())
        c_chol = gam(self.n + 1) / (1 - gam(self.n + 1)) * tr
        c = 1.1 * (c_chol + c_err) + 4 * U
        out = dict(theta=float(theta), c=c, c_chol=c_chol, c_err=c_err)
        if c >= 0.5: out.update(certified=False, reason='margin too large'); return out
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', chm.CholmodWarning)
                F = chm.cho_factor(Ms, beta=-c, order='metis', supernodal_mode='supernodal')
            ok = bool(np.all(np.isfinite(F.solve(np.ones(Ms.shape[0])))))
            out.update(certified=ok)
        except (chm.CholmodNotPositiveDefiniteError, chm.CholmodWarning) as e:
            out.update(certified=False, reason=type(e).__name__)
        return out


def certified_upper(st, J, A, est):
    """Smallest certified theta among est + {1e-6, 1e-4 (or 1e-3 relative), 1e-2}; then the gate value 0.8 if not yet
    certified below it.  Monotone: PD at theta implies PD at every larger theta."""
    C = Certifier(st, J, A)
    tries = sorted({float(est + max(1e-6, 1e-6 * abs(est))), float(est + max(1e-4, 1e-3 * abs(est))),
                    float(est + 1e-2)})
    att = []
    for th in tries:
        r = C.test(th); att.append(r)
        if r['certified']: break
    best = min((r['theta'] for r in att if r['certified']), default=None)
    gate = best is not None and best <= GATE_THETA
    if not gate and est < GATE_THETA:
        r = C.test(GATE_THETA); att.append(r); gate = r['certified']
    return dict(upper=best, certified_le_gate=bool(gate), attempts=att)


def spectrum(st, J, A, dense):
    if dense:
        lam, chk = dense_spectrum(st, J, A); est = float(lam[0]); out = dict(method='dense', gamma2=est, **chk)
    else:
        lam = None; mu, chk = lanczos_top(st, J, A, k=2); est = float(mu[0])
        out = dict(method='lanczos', gamma2=est, lower_bound=est, **chk)
    out['certified'] = certified_upper(st, J, A, out['gamma2'])
    return lam, out


# ============================================================================== Lemma B space X and high-region defects
def x_basis(G, mask, j):
    """Basis of X (L1 Lemma B): coarse hats at nodes that are not vertices of fine high elements, and indicators of
    unanchored fine high components containing coarse nodes (islands)."""
    an = L.analysis(G, mask, j)
    in_hi, _, _ = L.components(G, j + 1, L.hi_elements_mask(G, mask, j + 1))
    nH = len(G.H.nodes[j]); free = np.nonzero(~in_hi[G.H.nodes[j]])[0]
    cols = [sp.csc_matrix((np.ones(len(free)), (free, np.arange(len(free)))), shape=(nH, len(free)))]
    for _, pos, _ in an['islands']:
        cols.append(sp.csc_matrix((np.ones(len(pos)), (pos, np.zeros(len(pos), int))), shape=(nH, 1)))
    return sp.hstack(cols).tocsc(), an


def hi_defects(G, mask, a, j, J, st, Xb, C, dense):
    """Normalized high-region defects of a C-dependent J on X:  eta = C g(J x) / a_1(P x), g = high-region Dirichlet
    form, a_1 = unit-coefficient form.  Columnwise maximum over the X basis, and (dense pairs) the maximum over X."""
    if Xb.shape[1] == 0: return dict(dimX=0)
    hi = L.high_from_coefficient(a).astype(float)
    if not hi.any(): return dict(dimX=int(Xb.shape[1]), note='empty high region')
    Gh = fine_operator(G, hi, j); A1 = fine_operator(G, np.ones_like(hi), j)
    JX = sp.csr_matrix(J) @ Xb; PX = st.P @ Xb
    num = C * np.asarray(JX.multiply(Gh @ JX).sum(0)).ravel(); den = np.asarray(PX.multiply(A1 @ PX).sum(0)).ravel()
    out = dict(dimX=int(Xb.shape[1]), columnwise_max=float(np.max(num / den)))
    if dense and Xb.shape[1] <= DENSE_VARIANT_MAX:
        Nm = C * (JX.T @ Gh @ JX).toarray(); Dm = (PX.T @ A1 @ PX).toarray()
        out['subspace_max'] = float(sla.eigh(0.5 * (Nm + Nm.T), 0.5 * (Dm + Dm.T), eigvals_only=True)[-1])
    return out


# ============================================================================== validation per case
def support_check(st, J, ell, sel):
    """Changed entries of J lie in rows W(y) of corrected columns y (declared patch support)."""
    buckets, _, _ = st.build_patches(ell)
    Dl = (sp.csr_matrix(J) - st.P).tocsc(); Dl.eliminate_zeros()
    r_, c_ = [], []
    for b in buckets:
        msk = sel[b['Y']]
        r_.append(b['W'][msk].ravel()); c_.append(np.repeat(b['Y'][msk], b['m']))
    allowed = sp.csc_matrix((np.ones(sum(len(x) for x in r_)), (np.concatenate(r_), np.concatenate(c_))),
                            shape=Dl.shape) if r_ else sp.csc_matrix(Dl.shape)
    pat = abs(Dl).sign(); outside = pat - pat.multiply(allowed.sign())
    return dict(entries_outside_patch=int(abs(outside).sum()), changed_entries=int(Dl.nnz),
                changed_columns=int((np.diff(Dl.indptr) > 0).sum()), rows_below_nH=int((Dl.indices < st.nH).sum()))


def validate_variant(st, G, j, a, mask, ell, cset, rng, Xb, C):
    J, J_low, Ac, A, t, info = construct(G, j, a, ell, cset, check=True)
    nH = st.nH; sel = near_set(G, j, a) if cset == 'near' else np.ones(nH, bool)
    rec = dict(r_corrected=info['r_changed'], patch=info['patch'], m_max_used=info['m_max'],
               stationarity=info['stationarity'], setup_parts_untimed=t)
    rec['finite'] = bool(np.all(np.isfinite(J.data)) and np.all(np.isfinite(Ac.data)))
    rec['PiJ_defect'] = float(abs(J[:nH] - sp.identity(nH, format='csr')).max()) if nH else 0.0
    x = rng.standard_normal(st.nF)
    xc, xw = analysis_op(st, J_low, x); y = synthesis_op(st, J, xc, xw)
    rec['reconstruction'] = float(np.linalg.norm(y - x) / np.linalg.norm(x))
    zc, zw = rng.standard_normal(nH), rng.standard_normal(st.n_new)
    u = synthesis_op(st, J, zc, zw); bc, bw = analysis_op(st, J_low, u)
    rec['analysis_after_synthesis'] = float(np.sqrt(np.sum((bc - zc) ** 2) + np.sum((bw - zw) ** 2)) /
                                            np.sqrt(np.sum(zc ** 2) + np.sum(zw ** 2)))
    v = rng.standard_normal(st.nF)                                      # <T z, v> = <z, T^T v>, T = [J, E]
    rec['adjoint'] = float(abs(u @ v - (zc @ (J.T @ v) + zw @ v[nH:])) /
                           (np.linalg.norm(np.concatenate([zc, zw])) * np.linalg.norm(
                               np.concatenate([J.T @ v, v[nH:]])) + 1e-300))
    try:
        chol(Ac); rec['coarse_spd'] = True
    except Exception as e:                                              # noqa: BLE001
        rec['coarse_spd'] = False; rec['coarse_spd_error'] = type(e).__name__
    rec['support'] = support_check(st, J, ell, sel)
    rec['nnz'] = dict(J=int(J.nnz), P=int(st.P.nnz), E=int(st.n_new),
                      cap_ratio=float((J.nnz + st.n_new) / (st.P.nnz + st.n_new)))
    dense = nH <= DENSE_VARIANT_MAX
    if dense and info['r_changed'] > 0:
        Cm = (sp.csr_matrix(J) - st.P)[nH:].toarray()
        sv = np.linalg.svd(Cm, compute_uv=False)
        rec['update_rank'] = int(np.sum(sv > sv[0] * max(Cm.shape) * U * 2)) if sv[0] > 0 else 0
    _, spec = spectrum(st, J, A, dense)
    rec['spectrum'] = spec
    if Xb is not None: rec['hi_defect'] = hi_defects(G, mask, a, j, J, st, Xb, C, dense)
    return rec


def validate_case(fam, seed, j, C, label):
    G, mask, a = case_inputs(fam, seed, C)
    st = structure(G, j); rng = np.random.default_rng(seed * 10 + j)
    rec = dict(family=fam, seed=seed, pair=j, C=C, label=label, mask_sha256=L.mask_sha(mask), nH=st.nH, nF=st.nF,
               n_new=st.n_new, structure_pattern_seconds=st.t_pattern)
    Xb = None
    if fam != 'const':
        Xb, an = x_basis(G, mask, j)
        rec.update(d=an['d'], nZ=an['nZ'], n_f=an['n_f'], n_c=an['n_c'], dimX=int(Xb.shape[1]))
        if seed == L.DEV_SEEDS[0] and j <= 2 and C in (1e2, 1e8):    # assembly path vs sa_core.Instance
            inst = S.Instance(fam, 4, a_Lk=a)
            rec['A_vs_sa_core'] = float(abs(inst.A[j + 1] - fine_operator(G, a, j)).max() / abs(inst.A[j + 1]).max())
            rec['mask_cache_check'] = bool(L.mask_of(fam, seed, check=True) is not None)
    A = fine_operator(G, a, j)
    dense_std = st.nH <= DENSE_STANDARD_MAX
    std = {}
    if dense_std:
        lam, chk = dense_spectrum(st, st.P, A)
        std['spectrum'] = dict(method='dense', gamma2=float(lam[0]), **chk)
        std['r_theta'] = {f'{t:g}': int((lam > t).sum()) for t in THETAS}
        if fam != 'const':
            nB = an['nZ'] + an['n_f']
            std['floor_d'] = float(lam[an['d']]) if an['d'] < len(lam) else None
            std['floor_B'] = float(lam[nB]) if nB < len(lam) else None
    else:
        mu, chk = lanczos_top(st, st.P, A, k=RITZ_K_STANDARD)
        std['spectrum'] = dict(method='lanczos', gamma2=float(mu[0]), lower_bound=float(mu[0]), **chk)
        std['r_theta_lower_bound'] = {f'{t:g}': int((mu > t).sum()) for t in THETAS}
    std['spectrum']['certified'] = certified_upper(st, st.P, A, std['spectrum']['gamma2'])
    if Xb is not None: std['hi_defect'] = hi_defects(G, mask, a, j, st.P, st, Xb, C, st.nH <= DENSE_VARIANT_MAX)
    rec['standard'] = std
    rec['near_count'] = int(near_set(G, j, a).sum())
    rec['variants'] = {}
    for name, (ell, cset) in VARIANTS.items():
        rec['variants'][name] = validate_variant(st, G, j, a, mask, ell, cset, rng, Xb, C)
    if st.nH <= DENSE_VARIANT_MAX:                                     # exact global extension (algebraic reference)
        D = sp.csc_matrix(A)[st.nH:, st.nH:]
        X = chol(D).solve((sp.csr_matrix(A)[st.nH:] @ st.P).toarray())
        Jex = (st.P - sp.vstack([sp.csr_matrix((st.nH, st.nH)), sp.csr_matrix(X)])).tocsr()
        lam_ex, _ = dense_spectrum(st, Jex, A)
        rec['exact_extension_gamma2'] = float(lam_ex[0])
    return rec


# ============================================================================== baseline selection and timing
def reference(Gv, a, Lb):
    LV = Hn.Levels(Gv, a, [Lb], ('a', 'b'))
    A, F = LV.A[Lb], LV.F[Lb]
    ch = S.SparseChol(A, log=False); u = ch.solve(F); u = u + ch.solve(F - A @ u)
    uA = float(np.sqrt(max(u @ (A @ u), 0.0)))
    goals = {}
    for g in ('a', 'b'):
        gv = LV.G[g][Lb]; z = ch.solve(gv)
        goals[g] = dict(J=float(gv @ u), s_cs=float(np.sqrt(max(gv @ z, 0.0)) * uA), vec=gv)
    return A, F, u, goals


def select_case(fam, seed, C, Lb):
    G, mask, a = case_inputs(fam, seed, C)
    A, F, uref, goals = reference(G, a, Lb)
    eA = float(np.sqrt(uref @ (A @ uref)))
    mg = Hn.GMG(A, G.H, Lb, G.coarsest)
    rows = []
    for rt in RTOL_GRID:
        u, it, conv, _ = Hn.pcg(A, F, mg, rt)
        du = u - uref
        r = dict(rtol=rt, iters=int(it), converged=bool(conv), energy=float(np.sqrt(max(du @ (A @ du), 0.0)) / eA))
        for g, gd in goals.items():
            r[f'goal_{g}'] = float(abs(gd['vec'] @ u - gd['J']) / max(abs(gd['J']), 1e-2 * gd['s_cs']))
            r[f'goal_{g}_normalized_by_scs'] = bool(abs(gd['J']) < 1e-2 * gd['s_cs'])
        rows.append(r)
    return dict(family=fam, seed=seed, C=C, level=Lb, mask_sha256=L.mask_sha(mask), rows=rows)


def rule_from(select_rows):
    """Per (family, level, contrast): the loosest grid rtol meeting ACCURACY on every development case."""
    rule = {}
    groups = sorted({(r['family'], r['level'], r['C']) for r in select_rows})
    for f, Lb, C in groups:
        cases = [r for r in select_rows if (r['family'], r['level'], r['C']) == (f, Lb, C)]
        ok = [rt for rt in RTOL_GRID
              if all(any(x['rtol'] == rt and x['converged'] and max(x['energy'], x['goal_a'], x['goal_b']) <= ACCURACY
                         for x in c['rows']) for c in cases)]
        rule[f'{f}/L{Lb}/C{C:g}'] = max(ok) if ok else None
    return rule


def timed_reps(fn, reps=REPS):
    fn()                                                                # warm-up
    out = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = fn(); out.append((time.perf_counter() - t0, r))
    return out


def sparse_bytes(*Ms):
    return int(sum(M.data.nbytes + M.indices.nbytes + M.indptr.nbytes for M in Ms))


def peak_bytes(fn):
    tracemalloc.start(); tracemalloc.reset_peak(); fn(); p = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return int(p)


def time_case(fam, seed, j, C, rule):
    G, mask, a = case_inputs(fam, seed, C)
    st = structure(G, j); Lb = max(G.Lk, j + 1)
    rec = dict(family=fam, seed=seed, pair=j, C=C, mask_sha256=L.mask_sha(mask), baseline_level=Lb, variants={},
               structure_pattern_seconds=st.t_pattern)
    rng = np.random.default_rng(seed + 7 * j)
    for name in TIMED:
        ell, cset = VARIANTS[name]
        st.build_patches(ell)                                           # geometry-only, outside the timed region
        reps = timed_reps(lambda: construct(G, j, a, ell, cset))
        J, J_low, Ac = reps[-1][1][0], reps[-1][1][1], reps[-1][1][2]
        v = dict(setup_reps=[r[0] for r in reps], setup_parts=[r[1][4] for r in reps], r_corrected=reps[-1][1][5]['r_changed'])
        v['setup_median'] = float(np.median(v['setup_reps']))
        for k in CHANNELS:
            x = rng.standard_normal((st.nF, k)) if k > 1 else rng.standard_normal(st.nF)
            ta = timed_reps(lambda: analysis_op(st, J_low, x))
            xc, xw = analysis_op(st, J_low, x)
            ts = timed_reps(lambda: synthesis_op(st, J, xc, xw))
            v[f'analysis_median_k{k}'] = float(np.median([r[0] for r in ta]))
            v[f'synthesis_median_k{k}'] = float(np.median([r[0] for r in ts]))
            if k == 1:
                v['analysis_reps'] = [r[0] for r in ta]; v['synthesis_reps'] = [r[0] for r in ts]
        v['retained_bytes'] = sparse_bytes(J, Ac)
        v['peak_traced_bytes'] = peak_bytes(lambda: construct(G, j, a, ell, cset))
        v['geometry_preprocessing'] = st.patches[ell][1]
        rec['variants'][name] = v
    rk = f"{fam if fam != 'const' else 'const'}/L{Lb}/C{C:g}"
    rt = rule.get(rk)
    if rt is None:
        rec['baseline'] = dict(status=f'inconclusive: no frozen tolerance for {rk}')
    else:
        reps = timed_reps(lambda: Hn.run_uniform(G, a, 'a', 'U-GMG', Lb, rtol=rt))
        parts = [dict(assembly=r[1][0]['t_assembly'], integration=r[1][0]['t_integration'], setup=r[1][0]['t_setup'],
                      solve=r[1][0]['t_solve']) for r in reps]
        tb = [p['assembly'] + p['setup'] + p['solve'] for p in parts]
        A_L = Hn.assemble_level(G, Lb, a); mg = Hn.GMG(A_L, G.H, Lb, G.coarsest)
        rec['baseline'] = dict(rtol=rt, rule_key=rk, reps=tb, median=float(np.median(tb)), parts=parts,
                               iters=[r[1][0]['iters'] for r in reps], converged=[r[1][0]['converged'] for r in reps],
                               retained_bytes=sparse_bytes(*mg.A.values()),
                               retained_bytes_note='Galerkin operators of all GMG levels; mesh-only P/R and the '
                                                   'coarsest CHOLMOD factor excluded',
                               peak_traced_bytes=peak_bytes(lambda: Hn.run_uniform(G, a, 'a', 'U-GMG', Lb, rtol=rt)))
        for name, v in rec['variants'].items():
            lhs = [s + an + sy for s, an, sy in zip(v['setup_reps'], v['analysis_reps'], v['synthesis_reps'])]
            v['cost_ratio_median'] = float(np.median(lhs) / rec['baseline']['median'])
            v['cost_ratio_worst_rep'] = float(max(lhs) / min(tb))
            v['retained_ratio'] = v['retained_bytes'] / rec['baseline']['retained_bytes']
            v['peak_ratio'] = v['peak_traced_bytes'] / rec['baseline']['peak_traced_bytes']
    return rec


# ============================================================================== restart-safe store
class Store:
    def __init__(self, phase, tag):
        self.path = os.path.join(HERE, f'GATEA_DEV_{phase.upper()}_{tag}.jsonl')
        self.final = self.path.replace('.jsonl', '.json')
        self.prod = producer(); self.rows = {}
        if os.path.exists(self.final): raise SystemExit(f'final record {self.final} exists')
        if os.path.exists(self.path):
            for n, line in enumerate(open(self.path)):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    raise SystemExit(f'{self.path}: line {n + 1} is not complete JSON (partial write); inspect it')
                if r['producer'] != self.prod:
                    raise SystemExit(f'{self.path}: row written by a different producer/config; use a new --tag')
                if r['key'] in self.rows: raise SystemExit(f'{self.path}: duplicate key {r["key"]}')
                self.rows[r['key']] = r

    def done(self, key):
        return key in self.rows

    def add(self, key, payload):
        r = dict(key=key, producer=self.prod, payload=payload)
        line = json.dumps(r, default=float) + '\n'
        with open(self.path, 'a') as f: f.write(line); f.flush(); os.fsync(f.fileno())
        self.rows[key] = r

    def finalize(self, expected, extra):
        missing = sorted(set(expected) - set(self.rows)); unexpected = sorted(set(self.rows) - set(expected))
        if missing or unexpected:
            raise SystemExit(f'coverage check failed: {len(missing)} missing, {len(unexpected)} unexpected')
        rec = dict(extra, producer=self.prod, keys=list(expected), rows=[self.rows[k]['payload'] for k in expected],
                   n=len(expected), jsonl_sha256=hashlib.sha256(open(self.path, 'rb').read()).hexdigest())
        tmp = self.final + '.tmp'
        with open(tmp, 'w') as f: json.dump(rec, f, indent=1, default=float)
        os.replace(tmp, self.final)
        return self.final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=('validate', 'select', 'time'))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--pairs', default='1,2,3,4')
    ap.add_argument('--shard', default=None, choices=('channels', 'barriers'),
                    help='validate/time: one family (the channels shard also holds the C = 1 cases)')
    ap.add_argument('--only', default=None, help='comma list of family:seed to restrict (no finalize)')
    ap.add_argument('--limit', type=int, default=None, help='stop after N new rows (no finalize)')
    ap.add_argument('--select-record', default=None, help='finalized select record (for --phase time)')
    args = ap.parse_args()
    S.set_instrumentation(False)
    pairs = [int(x) for x in args.pairs.split(',')]
    masks = all_masks(); labels = {(f, s): lab for f, s, lab in masks}; labels[('const', 0)] = 'constant (C = 1)'
    store = Store(args.phase, args.tag)
    only = None if args.only is None else {(x.split(':')[0], int(x.split(':')[1])) for x in args.only.split(',')}
    t0 = time.time(); n_new = 0
    if args.phase in ('validate', 'time'):
        cases = case_list(masks, pairs)
        if args.shard is not None:
            cases = [c for c in cases if c[0] == args.shard or (c[0] == 'const' and args.shard == 'channels')]
    else:
        cases = [('const', 0, '-', Lb, 1.0) for Lb in (4, 5)] + \
                [(f, s, L.mask_sha(L.mask_of(f, s))[:16], Lb, C) for f, s, _ in masks if lab_is_dev(labels[(f, s)])
                 for Lb in (4, 5) for C in CONTRASTS[1:]]
    expected = [key_str(c) for c in cases]
    rule = None
    if args.phase == 'time':
        sel = json.load(open(os.path.join(HERE, args.select_record))); rule = sel['rule']
    for c, k in zip(cases, expected):
        if store.done(k): continue
        if only is not None and (c[0], c[1]) not in only: continue
        if args.limit is not None and n_new >= args.limit: break
        f, s, _, j, C = c
        tc = time.time()
        if args.phase == 'validate':
            rec = validate_case(f, s, j, C, labels[(f, s)])
        elif args.phase == 'select':
            rec = select_case(f, s, C, j)
        else:
            rec = time_case(f, s, j, C, rule)
        rec['seconds'] = time.time() - tc
        store.add(k, rec); n_new += 1
        if args.phase == 'validate':
            v = rec['variants']
            print(f"{f:8s} {s} p{j} C={C:7.0e} std={rec['standard']['spectrum']['gamma2']:.4f} " +
                  ' '.join(f"{n}={v[n]['spectrum']['gamma2']:.4f}<={v[n]['spectrum']['certified']['upper']}"
                           for n in v) + f" ({rec['seconds']:.0f}s)", flush=True)
        elif args.phase == 'select':
            print(k, [(r['rtol'], round(max(r['energy'], r['goal_a'], r['goal_b']), 4)) for r in rec['rows'][:5]],
                  flush=True)
        else:
            print(k, ' '.join(f"{n}: setup {v['setup_median']:.4f}s ratio {v.get('cost_ratio_median')}"
                              for n, v in rec['variants'].items()), flush=True)
    if args.limit is None and only is None:
        extra = dict(phase=args.phase, tag=args.tag, shard=args.shard, pairs=pairs, masks=masks, config=CONFIG, config_sha=CONFIG_SHA,
                     seconds_this_invocation=time.time() - t0)
        if args.phase == 'select':
            extra['rule'] = rule_from([store.rows[k]['payload'] for k in expected])
        if args.phase == 'time':
            extra['select_record'] = args.select_record; extra['select_record_sha256'] = sha_file(args.select_record)
        print('final record:', store.finalize(expected, extra))


def lab_is_dev(label):
    """Baseline tolerance selection uses the 16 development masks only (fixtures are stress controls)."""
    return label.startswith('development')


if __name__ == '__main__':
    main()
