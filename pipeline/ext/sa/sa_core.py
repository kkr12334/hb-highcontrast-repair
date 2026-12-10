"""SA-1 core, version 2 (25 Oct 2026; protocol SA1_PROTOCOL_v2_1_2026-10-25.md).

Faithful classical selective goal adaptivity after Sudarshan, Amaratunga & Graetsch, IJNME 66 (2006),
section 4.3 and Algorithm 1 (route W: each retained wavelet = its HB function minus a combination of
retained coarser functions), the same-selection A-HB comparator, exact current-pair solves (S-XI, Delta_refit,
S-OPT) and the normalised-coupling spectrum K_j.  numpy / scipy / CHOLMOD (scikit-sparse), float64.

Changes from the 21 Oct version (d5cc30ac...; archived in superseded_2026-10-21/), (items F1-F5, 21-25 Oct):
  * instrumentation (matrix hashes, factorisation log) is OFF unless set_instrumentation(True); sparse matrices
    are hashed from their canonical CSC arrays without densifying, at every size;
  * CHOLMOD is called with an explicit supernodal_mode (default 'supernodal'); the mode is recorded.  The numeric
    factorisation is supernodal (symbolic object is_super=True; residual signature equals 'auto' and differs from
    'simplicial'); scikit-sparse 0.5.0 returns the factor in simplicial form, so is_super reads False afterwards;
  * factor attributes (.nnz, .colcount) are never read: in scikit-sparse 0.5.0 they leak the factor (~28 MB per call
    at L5); fill counts come from fill_count() (METIS permutation + symbolic factorisation, identical value);
  * Instance validates its inputs: known family, finite positive goal-region areas, and a hierarchy built to
    max(Luse, L_k, mask level) so that goal regions are integrated exactly and restricted (no fractional ancestry);
  * SelectiveRun checks the dense-block cap BEFORE changing any state; a resource failure leaves the run at its
    last completed level with .failure set; .succeeded(jstop) requires no failure and the intended level;
  * rule 'geo' (S-GEO) skips residuals and the predictor; linalg='refactor' gives the A-HB workflow (retained HB
    system re-assembled and refactored by CHOLMOD at every pair) on the same selection loop;
  * PairExact accepts a candidate subset (genuinely small pairs for T8);
  * K_spectrum returns generalised eigenvectors w_i (M w = lam D w, W^T D W = I) with a truthful status derived
    from scaled residuals, finiteness, range and D-orthogonality; incomplete ARPACK runs keep validated partial
    eigenpairs and are marked 'partial';  goal_correction() implements the generalised formula
        delta_d_q = sum_{i<=q} lam_i/(1-lam_i) w_i (w_i^T g),  delta_J_q = sum lam_i/(1-lam_i) (w_i^T Q)(w_i^T g)
    with no second whitening.

Notation (pair j = coarse level j, candidates = the new nodes of level j+1):
    A[j]      level-j stiffness on interior nodes
    P[j+1]    nodal prolongation j -> j+1;  E[j+1] injection of the new level-(j+1) nodes
    D         raw HB detail block  E^T A[j+1] E
    B         interaction of the current retained space with the candidates
    g, Q      primal / dual HB residuals of the current retained solutions  (eqs. 42b, 45)
"""
from __future__ import annotations
import os, sys, hashlib, itertools, time
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.sparse.linalg import LinearOperator, eigsh, ArpackNoConvergence

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.dirname(os.path.dirname(HERE)), HERE):          # OFW_NO root (ext/sa/..) or local copy
    if os.path.exists(os.path.join(cand, 'oa_lifting.py')) and cand not in sys.path:
        sys.path.insert(0, cand)
from oa_lifting import NestedHierarchy, field_channels                # noqa: E402
from coarse_meshes import perforated_square                           # noqa: E402
from ofwno_core import MeshHierarchy                                  # noqa: E402
import sksparse.cholmod as chm                                        # noqa: E402

U_MACH = np.finfo(float).eps
FAMILIES = ('P0', 'channels', 'barriers', 'const')
CHOLMOD_MODE = 'supernodal'

# ----------------------------------------------------------------------------------------- instrumentation (T5)
FACTOR_LOG: list = []
_INSTR = {'on': False}


def set_instrumentation(on: bool):
    """Validation passes only.  Timed passes must run with instrumentation off."""
    _INSTR['on'] = bool(on)


def instrumentation_on():
    return _INSTR['on']


def mhash(M):
    """Deterministic matrix hash; sparse matrices are hashed from canonical CSC arrays (no densification)."""
    if sp.issparse(M):
        C = sp.csc_matrix(M, copy=True); C.sum_duplicates(); C.sort_indices()
        h = hashlib.sha256()
        h.update(np.asarray(C.shape, np.int64).tobytes()); h.update(C.indptr.astype(np.int64).tobytes())
        h.update(C.indices.astype(np.int64).tobytes()); h.update(np.round(C.data, 14).tobytes())
        return h.hexdigest()[:16]
    M = np.ascontiguousarray(np.round(np.asarray(M, float), 14))
    return hashlib.sha256(np.asarray(M.shape, np.int64).tobytes() + M.tobytes()).hexdigest()[:16]


class SparseChol:
    """CHOLMOD Cholesky, METIS ordering, explicit supernodal mode.  Logged only when instrumentation is on."""

    def __init__(self, A, tag='', log=True, mode=None):
        A = sp.csc_matrix(A)
        self.n = A.shape[0]
        self.mode = mode or CHOLMOD_MODE
        self.F = chm.cho_factor(A, order='metis', supernodal_mode=self.mode)
        if log and _INSTR['on']:
            FACTOR_LOG.append(dict(tag=tag, kind='cholmod', mode=self.mode, n=self.n, hash=mhash(A)))

    def solve(self, b):
        return self.F.solve(np.asarray(b, float))

    def nnz(self):
        raise RuntimeError('do not read factor attributes (scikit-sparse 0.5.0 leaks the factor on .nnz/.colcount); '
                           'use fill_count(A) offline')


def fill_count(A):
    """nnz(L) of the METIS-ordered Cholesky factor, from a METIS permutation and a symbolic factorisation
    (equals CholeskyFactor.nnz; no numeric factor is touched, so no memory is leaked).  Offline use only."""
    A = sp.csc_matrix(A)
    p = np.asarray(chm.metis(A))
    r = chm.symbfact(sp.csc_array(A[p][:, p]))
    return int(np.asarray(r[0] if isinstance(r, tuple) else r).sum())


class DenseChol:
    def __init__(self, C, tag='', log=True):
        C = 0.5 * (np.asarray(C) + np.asarray(C).T)
        self.n = C.shape[0]
        self.c = sla.cho_factor(C, lower=True, check_finite=False)
        if log and _INSTR['on']:
            FACTOR_LOG.append(dict(tag=tag, kind='dense', n=self.n, hash=mhash(C)))

    def solve(self, b):
        return sla.cho_solve(self.c, b, check_finite=False)


# ------------------------------------------------------------------------------------------------- geometry
def _areas(xy):
    return 0.5 * np.abs((xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1])
                        - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1]))


def _grads(xy):
    """P1 basis gradients per element: (ne, 3, 2)."""
    x, y = xy[..., 0], xy[..., 1]
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    gx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / det[:, None]
    gy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / det[:, None]
    return np.stack([gx, gy], -1)


SPECS = {
    # family: goal rectangles (protocol section 2)
    'P0':   dict(omega=((0.25, 0.5), (0.25, 0.5)), R=((0.5, 0.625), (0.375, 0.5)), d=(0.0, 1.0)),
    'perf': dict(omega=((0.70, 0.85), (0.12, 0.27)), R=((0.85, 0.95), (0.40, 0.60)), d=(1.0, 0.0)),
}


def coefficient_Lk(family, contrast, seed, Lk=4):
    """The common supplied input: element values on the coefficient level L_k (generation untimed)."""
    if family not in FAMILIES: raise ValueError(f'unknown family {family!r}; expected one of {FAMILIES}')
    if family == 'P0':
        return None
    Hk = NestedHierarchy(Lk, coarse=perforated_square(n=9))
    if family == 'const':
        return np.ones(Hk.n_elem)
    if family == 'channels' and not contrast > 1: raise ValueError('channels need contrast > 1')
    if family == 'barriers' and not 0 < contrast < 1: raise ValueError('barriers need 0 < contrast < 1')
    return field_channels(Hk, contrast, np.random.default_rng(seed))


class Instance:
    """One discrete SA-1 instance: hierarchy, fixed coefficient on L_k, loads, goals, Galerkin levels.

    family: 'P0' (L-shape, k = 1), 'channels' (contrast c > 1), 'barriers' (c < 1), 'const' (perforated, k = 1).
    The hierarchy is built to Ltop = max(Luse, L_k, mask level): goal regions are element unions of the mask level,
    integrated exactly at Ltop and restricted; operators at every level are exact Galerkin restrictions (= direct
    P1 assembly for levels >= L_k).  Luse is the finest level the caller intends to use.
    """

    def __init__(self, family, Luse, contrast=1.0, seed=0, Lk=4, mask_level=None, spec=None, a_Lk=None):
        if family not in FAMILIES: raise ValueError(f'unknown family {family!r}; expected one of {FAMILIES}')
        if int(Luse) != Luse or Luse < 1: raise ValueError('Luse must be a positive integer')
        self.family = family
        self.Lk = Lk if family != 'P0' else 0
        self.mask_level = int(mask_level if mask_level is not None else (3 if family == 'P0' else self.Lk))
        if self.mask_level < 0: raise ValueError('mask_level must be >= 0')
        self.Luse = int(Luse)
        self.Ltop = max(self.Luse, self.Lk, self.mask_level)
        self.coarse = None if family == 'P0' else perforated_square(n=9)
        self.H = (NestedHierarchy(self.Ltop, domain='L') if family == 'P0'
                  else NestedHierarchy(self.Ltop, coarse=self.coarse))
        H = self.H
        ne = H.n_elem
        # ---- coefficient: fixed on the coefficient level, inherited by descendants (protocol 1.2)
        if family == 'P0':
            a = np.ones(ne)
        else:
            ak = a_Lk if a_Lk is not None else coefficient_Lk(family, contrast, seed, self.Lk)
            ak = np.asarray(ak, float)
            if ak.shape != (ne // 4 ** (self.Ltop - self.Lk),): raise ValueError('a_Lk has the wrong length')
            a = ak[np.arange(ne) // 4 ** (self.Ltop - self.Lk)]          # red refinement: children 4p..4p+3
            self.a_Lk = ak
        if not (np.all(np.isfinite(a)) and np.all(a > 0)): raise ValueError('coefficient must be finite, positive')
        self.a = a
        self.kept = H.keep.copy()
        xy = H.coords[H.elem]
        self.area = _areas(xy)
        self.grad = _grads(xy)
        # ---- load (protocol 1.3)
        fe = (a >= 0.5).astype(float) if family == 'barriers' else np.ones(ne)
        fe = fe * self.kept
        self.idx = H.nodes[self.Ltop]
        F = np.zeros(len(H.coords))
        for j in range(3):
            np.add.at(F, H.elem[:, j], fe * self.area / 3.0)
        # ---- goals (protocol 2): frozen element unions at the mask level (mask_level <= Ltop by construction)
        s = spec or SPECS['P0' if family == 'P0' else 'perf']
        mh = MeshHierarchy() if family == 'P0' else MeshHierarchy(*self.coarse)
        mh.refine_to_level(self.mask_level)
        mc = np.asarray(mh.coords)[np.asarray(mh.elements)].mean(1)
        nsub = 4 ** (self.Ltop - self.mask_level)                       # integer descendant count

        def union(rect, label):
            (x0, x1), (y0, y1) = rect
            sel = (mc[:, 0] > x0) & (mc[:, 0] < x1) & (mc[:, 1] > y0) & (mc[:, 1] < y1)
            if family == 'P0': sel &= ~((mc[:, 0] > 0.5) & (mc[:, 1] > 0.5))
            ids = np.nonzero(sel)[0]
            fine = np.isin(np.arange(ne) // nsub, ids) & self.kept
            area = float(self.area[fine].sum())
            if len(ids) == 0 or not np.isfinite(area) or area <= 0:
                raise ValueError(f'goal region {label} {rect} is empty at mask level {self.mask_level}')
            return ids, fine, area
        self.omega_ids, om, self.area_omega = union(s['omega'], 'omega')
        self.R_ids, Rm, self.area_R = union(s['R'], 'R')
        self.region_hash = hashlib.sha256(np.concatenate([self.omega_ids, [-1], self.R_ids]).astype(np.int64)
                                          .tobytes()).hexdigest()[:16]
        Ga = np.zeros(len(H.coords))
        for j in range(3):
            np.add.at(Ga, H.elem[om, j], self.area[om] / 3.0 / self.area_omega)
        dvec = np.asarray(s['d'], float)
        Gb = np.zeros(len(H.coords))
        coef = -(a[Rm] * self.area[Rm] / self.area_R)
        for j in range(3):
            np.add.at(Gb, H.elem[Rm, j], coef * (self.grad[Rm, j, :] @ dvec))
        self.om_mask, self.R_mask, self.dvec = om, Rm, dvec
        # ---- operators and vectors on every level (Galerkin restriction, exact for P1)
        A = {self.Ltop: H.A_fine(a)}
        Fv = {self.Ltop: F[self.idx]}
        Gv = {'a': {self.Ltop: Ga[self.idx]}, 'b': {self.Ltop: Gb[self.idx]}}
        for k in range(self.Ltop, 0, -1):
            Pk = H.P[k]
            A[k - 1] = (Pk.T @ A[k] @ Pk).tocsc()
            Fv[k - 1] = Pk.T @ Fv[k]
            for g in ('a', 'b'):
                Gv[g][k - 1] = Pk.T @ Gv[g][k]
        self.A, self.F, self.G = A, Fv, Gv

    # nodal values of a level-j interior vector on all global nodes (zeros on Dirichlet nodes)
    def full(self, j, v):
        out = np.zeros(len(self.H.coords)); out[self.H.nodes[j]] = v
        return out

    def prolong(self, j_from, j_to, v):
        for k in range(j_from + 1, j_to + 1):
            v = self.H.P[k] @ v
        return v


# ---------------------------------------------------------------------------------------------- uniform solve
def uniform_solve(inst, j, goal):
    ch = SparseChol(inst.A[j], tag=f'uniform-L{j}', log=False)
    u = ch.solve(inst.F[j])
    return u, float(inst.G[goal][j] @ u)


def s_cs(inst, j, goal, u=None):
    """Cauchy-Schwarz scale ||g||_{A^-1} ||u||_A at level j."""
    ch = SparseChol(inst.A[j], log=False)
    if u is None: u = ch.solve(inst.F[j])
    z = ch.solve(inst.G[goal][j])
    return float(np.sqrt(max(inst.G[goal][j] @ z, 0.0)) * np.sqrt(max(u @ (inst.A[j] @ u), 0.0)))


# ------------------------------------------------------------------------------------------- predictor (iii)
def jacobi_cg(D, b, k=6, rel_stop=1e-14):
    """Exactly k Jacobi-preconditioned CG steps from zero; early exit only when the preconditioned residual norm
    falls to rel_stop of its initial value.  Returns (x, steps).  (Scalar P1: block-diagonal = Jacobi.)"""
    b = np.asarray(b, float)
    x = np.zeros_like(b)
    if not np.any(b): return x, 0
    dinv = 1.0 / D.diagonal()
    r = b.copy(); z = dinv * r; p = z.copy(); rz = r @ z; r0 = np.sqrt(rz)
    steps = 0
    for _ in range(k):
        Ap = D @ p; al = rz / (p @ Ap)
        x += al * p; r -= al * Ap; steps += 1
        z = dinv * r; rzn = r @ z
        if np.sqrt(max(rzn, 0.0)) <= rel_stop * r0: break
        p = z + (rzn / rz) * p; rz = rzn
    return x, steps


# -------------------------------------------------------------------------------- S-HB-G / S-HB-E (Algorithm 1)
class SelectiveRun:
    """Route-W selective adaptivity.

    linalg='alg1'    : Sudarshan's incremental block-LDL^T (Algorithm 1) -- S-HB-G / S-HB-E / S-GEO / S-PROTO.
    linalg='refactor': the retained HB Galerkin system T^T A T re-assembled and refactored by CHOLMOD at every
                       pair, on the same selection loop -- A-HB-WF (with keep_fn replaying records: A-HB-LA).
    rule: 'goal' (eq. 44, rule 46), 'energy' (HB proxy |d_m| sqrt(D_mm) of Amaratunga-Sudarshan eq. 27, rule 27),
          'proto' (diagnostic), 'geo' (keep_fn required; residuals and predictor are skipped).

    blocks[b] = dict(lvl, T (HB functions of the block in current-level nodal coords), C (factor), ...)
    S[(i, b)] = orthogonalisation coefficients (dense r_i x r_b), i < b.
    """

    def __init__(self, inst, goal='b', j0=1, rule='goal', eps=1e-3, k_cg=6, keep_fn=None, dense_cap=8000,
                 ledger=True, linalg='alg1'):
        if rule not in ('goal', 'energy', 'proto', 'geo'): raise ValueError(rule)
        if rule == 'geo' and keep_fn is None: raise ValueError("rule 'geo' needs keep_fn")
        if linalg not in ('alg1', 'refactor'): raise ValueError(linalg)
        if goal not in ('a', 'b'): raise ValueError(goal)
        self.inst, self.goal, self.j0, self.rule, self.eps, self.k = inst, goal, j0, rule, eps, k_cg
        self.keep_fn, self.dense_cap, self.linalg = keep_fn, dense_cap, linalg
        self.j = j0
        self.led = {} if ledger else None
        self.failure = None
        self.history = []
        self.max_dense_rows = 0
        t0 = time.perf_counter()
        n0 = inst.A[j0].shape[0]
        C0 = SparseChol(inst.A[j0], tag=f'SHB-block0-L{j0}')
        y_f, y_g = inst.F[j0].copy(), inst.G[goal][j0].copy()
        self.blocks = [dict(lvl=j0, T=sp.identity(n0, format='csr'), C=C0, yf=y_f, yg=y_g,
                            df=C0.solve(y_f), dg=C0.solve(y_g), new_ids=np.arange(n0))]
        self.S = {}
        self._u = self._z = None                                   # refactor path: current nodal solutions
        if linalg == 'refactor':
            self._u, self._z = C0.solve(y_f), C0.solve(y_g)
        self.factor_sizes = [n0]                                     # fill counts: fill_count() offline
        self._tick('coarse', t0)

    @property
    def resource_failure(self):                                    # backward-compatible flag
        return self.failure is not None

    def succeeded(self, jstop):
        return self.failure is None and self.j == jstop

    def _tick(self, name, t0):
        if self.led is not None:
            self.led[name] = self.led.get(name, 0.0) + time.perf_counter() - t0

    def hb_coeffs(self, which='f'):
        """Back substitution x = L^{-T} d: x_b = d_b - sum_{k>b} S[b,k] x_k."""
        nb = len(self.blocks)
        x = [None] * nb
        for b in range(nb - 1, -1, -1):
            v = self.blocks[b]['d' + which].copy()
            for kk in range(b + 1, nb):
                v -= self.S[(b, kk)] @ x[kk]
            x[b] = v
        return x

    def nodal(self, which='f'):
        if self.linalg == 'refactor':
            return (self._u if which == 'f' else self._z).copy()
        x = self.hb_coeffs(which)
        return sum(blk['T'] @ xb for blk, xb in zip(self.blocks, x))

    def T_all(self):
        return sp.hstack([blk['T'] for blk in self.blocks]).tocsr()

    def output(self):
        return float(self.inst.G[self.goal][self.j] @ self.nodal('f'))

    def n_retained(self):
        return int(sum(blk['T'].shape[1] for blk in self.blocks))

    def step(self):
        """Pair j -> j+1.  On a resource failure nothing is changed except .failure and the history record."""
        if self.failure is not None:
            raise RuntimeError(f'run already failed: {self.failure}')
        inst, j = self.inst, self.j
        H = inst.H; P, E = H.P[j + 1], H.E[j + 1]
        A1 = inst.A[j + 1]
        rec = dict(pair=j, n_cand=int(E.shape[1]))
        g = Q = D = dt = c = None; steps = 0
        if self.rule != 'geo':
            t0 = time.perf_counter()
            u = P @ self.nodal('f'); z = P @ self.nodal('g')                      # (vii) of the previous pair
            self._tick('reconstruct', t0)
            t0 = time.perf_counter()
            g = E.T @ (inst.F[j + 1] - A1 @ u)                                    # (ii) eq. 42b
            Q = E.T @ (inst.G[self.goal][j + 1] - A1 @ z)                         # (ii) eq. 45
            self._tick('residuals', t0)
            t0 = time.perf_counter()
            D = (E.T @ A1 @ E).tocsr()                                            # (i) raw HB detail block
            self._tick('blocks_all', t0)
            t0 = time.perf_counter()
            dt, steps = jacobi_cg(D, g, self.k)                                   # (iii) one predictor
            self._tick('predictor', t0)
        t0 = time.perf_counter()
        if self.rule == 'goal':
            c = dt * Q                                                            # (iv) eq. 44
        elif self.rule == 'energy':
            c = np.abs(dt) * np.sqrt(D.diagonal())                                # HB proxy of A-S eq. 27
        elif self.rule == 'proto':
            qt, _ = jacobi_cg(D, Q, self.k); c = dt * qt                          # old prototype (diagnostic)
        if self.keep_fn is not None:
            M = np.unique(np.asarray(self.keep_fn(j, dict(g=g, Q=Q, D=D, dt=dt, c=c, E=E, P=P, run=self)), int))
            if M.size and (M[0] < 0 or M[-1] >= E.shape[1]): raise ValueError('keep_fn returned invalid indices')
        else:
            cm = np.max(np.abs(c)) if c.size else 0.0
            M = np.nonzero(np.abs(c) >= self.eps * cm)[0] if cm > 0 else np.zeros(0, int)   # rule 46, ties kept
            rec['max_c_zero'] = bool(cm == 0)
        self._tick('selection', t0)
        rec.update(n_keep=int(len(M)), cg_steps=int(steps), g=g, Q=Q, dt=dt, c=c, M=M)
        if len(M) > self.dense_cap and self.linalg == 'alg1':                     # checked before any change
            self.failure = 'resource_cap'
            rec['resource_failure'] = True
            self.history.append(rec)
            return rec
        t0 = time.perf_counter()
        for blk in self.blocks:                                                   # move retained functions to j+1
            blk['T'] = (P @ blk['T']).tocsr()
        self._tick('reconstruct', t0)
        if self.linalg == 'refactor':
            self._step_refactor(j, E, M, A1)
        elif len(M):
            self._step_alg1(j, E, M, A1, D)
        self.history.append(rec)
        self.j = j + 1
        return rec

    def _step_alg1(self, j, E, M, A1, D):
        inst = self.inst
        t0 = time.perf_counter()
        EM = E[:, M]
        AEM = (A1 @ EM).tocsc()
        Bt = [np.asarray((blk['T'].T @ AEM).todense()) for blk in self.blocks]       # B^HB_{i,J}
        CJ = (np.asarray(D[M][:, M].todense()) if D is not None
              else np.asarray((EM.T @ AEM).todense()))                              # C^HB_J
        nb = len(self.blocks); Snew = {}
        for i in range(nb):
            Si = self.blocks[i]['C'].solve(Bt[i])                                  # S_{i,J} = C_i^{-1} Btilde_i
            Snew[(i, nb)] = Si
            for kk in range(i + 1, nb):
                Bt[kk] = Bt[kk] - self.S[(i, kk)].T @ Bt[i]
            CJ = CJ - Si.T @ Bt[i]
        self._tick('alg1_orth', t0)
        t0 = time.perf_counter()
        CJf = DenseChol(CJ, tag=f'SHB-block{nb}-pair{j}')
        self._tick('alg1_factor', t0)
        t0 = time.perf_counter()
        yf = (EM.T @ inst.F[j + 1]) - sum(Snew[(i, nb)].T @ self.blocks[i]['yf'] for i in range(nb))
        yg = (EM.T @ inst.G[self.goal][j + 1]) - sum(Snew[(i, nb)].T @ self.blocks[i]['yg'] for i in range(nb))
        self.S.update(Snew)
        self.blocks.append(dict(lvl=j + 1, T=EM.tocsr(), C=CJf, yf=yf, yg=yg, df=CJf.solve(yf),
                                dg=CJf.solve(yg), new_ids=M, CJ=CJ if len(M) <= 3000 else None))
        self.max_dense_rows = max(self.max_dense_rows, len(M))
        self._tick('retained_solves', t0)

    def _step_refactor(self, j, E, M, A1):
        inst = self.inst
        t0 = time.perf_counter()
        if len(M):
            self.blocks.append(dict(lvl=j + 1, T=E[:, M].tocsr(), C=None, new_ids=M))
        T = self.T_all()
        K = (T.T @ A1 @ T).tocsc()
        self._tick('refactor_assembly', t0)
        t0 = time.perf_counter()
        ch = SparseChol(K, tag=f'AHB-pair{j}')
        self._tick('refactor_factor', t0)
        t0 = time.perf_counter()
        self._u = T @ ch.solve(T.T @ inst.F[j + 1])
        self._z = T @ ch.solve(T.T @ inst.G[self.goal][j + 1])
        self.factor_sizes.append(K.shape[0])
        self._tick('retained_solves', t0)

    def run_to(self, jstop):
        while self.j < jstop and self.failure is None:
            self.step()
        return self


# ------------------------------------------------------------------------------------- A-HB (same kept sets)
def a_hb_solve(inst, run, goal=None):
    """Retained HB Galerkin system on the same kept sets, assembled and factored afresh (CHOLMOD)."""
    goal = goal or run.goal
    j = run.j
    T = run.T_all()
    K = (T.T @ inst.A[j] @ T).tocsc()
    ch = SparseChol(K, tag=f'AHB-L{j}')
    x = ch.solve(T.T @ inst.F[j]); u = T @ x
    xz = ch.solve(T.T @ inst.G[goal][j]); zz = T @ xz
    return u, zz, K, ch


# ------------------------------------------------------------------------------------- spectral helpers (F1/F2)
def _validate_pairs(Mop, Dmat, lam, W, res_tol, orth_tol):
    """Scaled generalised residuals res_i = ||M w_i - lam_i D w_i|| / ((1 + |lam_i|) ||D||_1 ||w_i||)
    (backward-error scaling; ||M||_2 <= ||D||_2 <= ||D||_1 because 0 <= M <= D), finiteness, range [0, 1),
    and D-orthonormality.  Returns (per-pair ok mask, residuals, orthogonality defect)."""
    k = len(lam)
    if k == 0:
        return np.zeros(0, bool), np.zeros(0), 0.0
    MW = np.column_stack([Mop(W[:, i]) for i in range(k)]) if callable(Mop) else Mop @ W
    DW = Dmat @ W
    dn = float(abs(Dmat).sum(axis=0).max()) if sp.issparse(Dmat) else float(np.abs(Dmat).sum(axis=0).max())
    scale = (1.0 + np.abs(lam)) * dn * np.maximum(np.linalg.norm(W, axis=0), 1e-300)
    res = np.linalg.norm(MW - DW * lam, axis=0) / scale
    G = W.T @ DW
    orth = float(np.max(np.abs(G - np.eye(k))))
    ok = (np.isfinite(lam) & np.all(np.isfinite(W), 0) & (res <= res_tol)
          & (lam >= -1e-10) & (lam < 1.0 + 1e-10))
    return ok, res, orth


def goal_correction(lam, W, g, Q, qs=None):
    """Generalised-coordinate correction.  W holds generalised eigenvectors (M w = lam D w, W^T D W = I);
    NO further whitening is applied.  Returns per-q (delta_d_q, delta_J_q), with q over `qs` (default: all)."""
    lam = np.asarray(lam, float)
    wg = W.T @ g; wq = W.T @ Q; f = lam / (1.0 - lam)
    qs = list(qs) if qs is not None else [len(lam)]
    out = {}
    for q in qs:
        q = min(q, len(lam))
        out[q] = (W[:, :q] @ (f[:q] * wg[:q]), float(np.sum(f[:q] * wq[:q] * wg[:q])))
    return out


# ------------------------------------------------------------------------------------- exact current-pair solves
class PairExact:
    """Exact quantities of one current pair (V_cur, W): offline diagnostics (S-XI, Delta_refit, S-OPT, K_j).
    cand: optional subset of the new level-(j+1) nodes forming W (default: all candidates)."""

    def __init__(self, inst, Tcur, j, goal, cand=None):
        """Tcur: retained basis of V_cur in level-j nodal coords (sparse n_j x r)."""
        self.inst, self.j, self.goal = inst, j, goal
        H = inst.H; P, E = H.P[j + 1], H.E[j + 1]
        if cand is not None:
            cand = np.asarray(cand, int); E = E[:, cand]
        self.cand = cand
        A1 = inst.A[j + 1]
        self.PT = (P @ Tcur).tocsr(); self.E = E.tocsc(); self.A1 = A1
        self.Acur = (self.PT.T @ A1 @ self.PT).tocsc()
        self.B = (self.PT.T @ A1 @ self.E).tocsc()
        self.D = (self.E.T @ A1 @ self.E).tocsc()
        self.ch_cur = SparseChol(self.Acur, log=False)
        self.ubar = self.ch_cur.solve(self.PT.T @ inst.F[j + 1])
        self.zbar = self.ch_cur.solve(self.PT.T @ inst.G[goal][j + 1])
        self.Jcur = float(inst.G[goal][j + 1] @ (self.PT @ self.ubar))
        self.g = self.E.T @ inst.F[j + 1] - self.B.T @ self.ubar
        self.Q = self.E.T @ inst.G[goal][j + 1] - self.B.T @ self.zbar
        r, m = self.B.shape
        self.Kbig = sp.bmat([[self.Acur, self.B], [self.B.T, self.D]]).tocsc()
        self.ch_big = SparseChol(self.Kbig, log=False)
        self.r, self.m = r, m

    def schur_solve(self, v):
        """S^{-1} v via the block system [[Acur, B],[B^T, D]][y; d] = [0; v]; S is never formed."""
        rhs = np.concatenate([np.zeros(self.r), v])
        return self.ch_big.solve(rhs)[self.r:]

    def exact_d(self):
        return self.schur_solve(self.g)

    def J_full(self):
        """J(u_{V_cur + W}) by a direct Galerkin solve in the enlarged space."""
        rhs = np.concatenate([self.PT.T @ self.inst.F[self.j + 1], self.E.T @ self.inst.F[self.j + 1]])
        x = self.ch_big.solve(rhs)
        u = self.PT @ x[:self.r] + self.E @ x[self.r:]
        return float(self.inst.G[self.goal][self.j + 1] @ u)

    def J_subset(self, M):
        """J(u_{V_cur + W_M}) by a direct (re-solved) Galerkin solve on [PT, E_M]."""
        M = np.asarray(M, int)
        if M.size == 0: return self.Jcur
        Bm = self.B[:, M]; Dm = self.D[M][:, M]
        K = sp.bmat([[self.Acur, Bm], [Bm.T, Dm]]).tocsc()
        rhs = np.concatenate([self.PT.T @ self.inst.F[self.j + 1], self.E[:, M].T @ self.inst.F[self.j + 1]])
        x = SparseChol(K, log=False).solve(rhs)
        u = self.PT @ x[:self.r] + self.E[:, M] @ x[self.r:]
        return float(self.inst.G[self.goal][self.j + 1] @ u)

    def S_dense(self, idx):
        """Dense S restricted to candidate indices idx (D_II - B_I^T Acur^{-1} B_I)."""
        idx = np.asarray(idx, int)
        BI = np.asarray(self.B[:, idx].todense())
        X = self.ch_cur.solve(BI)
        return np.asarray(self.D[idx][:, idx].todense()) - BI.T @ X

    def s_opt(self, pool, b, exactly=False):
        """Restricted subset optimum (protocol 4.1): argmin over M subset of pool, |M| <= b (or = b), of
        |J(u_{V_cur + W}) - J(u_{V_cur + W_M})|, the full-pair solution being the fixed comparison target.
        Uses the two-level identity J(u_{V+W_M}) - J(u_V) = Q_M^T S_MM^{-1} g_M.  Returns (error, subset)."""
        pool = np.asarray(pool, int)
        Sp = self.S_dense(pool); gp, Qp = self.g[pool], self.Q[pool]
        dfull = float(self.exact_d() @ self.Q)
        best = (np.inf, ())
        sizes = [b] if exactly else range(0, b + 1)
        for s in sizes:
            for comb in itertools.combinations(range(len(pool)), s):
                if s == 0:
                    inc = 0.0
                else:
                    c = list(comb); inc = float(Qp[c] @ np.linalg.solve(Sp[np.ix_(c, c)], gp[c]))
                err = abs(dfull - inc)
                if err < best[0] - 1e-300: best = (err, tuple(int(v) for v in pool[list(comb)]))
        return best

    def M_apply(self, x):
        return self.B.T @ self.ch_cur.solve(self.B @ x)

    def K_spectrum(self, nev=50, dense_max=4000, tol=1e-8, maxiter=5000, res_tol=None, orth_tol=1e-8):
        """Generalised eigenpairs of M w = lam D w, M = B^T Acur^{-1} B (eigenvalues = those of
        K_j = D^{-1/2} M D^{-1/2}); returned vectors are generalised (W^T D W = I), NOT whitened.

        status: 'complete' (all requested pairs validated), 'partial' (some validated pairs; ARPACK incomplete or
        some pairs failed validation) or 'failed'.  Only validated pairs are returned in lam / W."""
        m = self.m
        if m == 0 or self.r == 0:
            return dict(empty=True, status='empty')
        info = dict(empty=False)
        if m <= dense_max:
            res_tol = 1e-10 if res_tol is None else res_tol
            Bd = np.asarray(self.B.todense())
            X = self.ch_cur.solve(Bd)
            Mx = Bd.T @ X; Mx = 0.5 * (Mx + Mx.T)
            Dd = np.asarray(self.D.todense())
            try:
                lam, W = sla.eigh(Mx, Dd)
            except Exception as ex:                                    # noqa: BLE001
                return dict(empty=False, method='dense', status='failed', error=repr(ex))
            lam = lam[::-1]; W = W[:, ::-1]
            ok, res, orth = _validate_pairs(Mx, Dd, lam, W, res_tol, orth_tol)
            info.update(method='dense', requested=m, n_full=m)
        else:
            res_tol = 1e-6 if res_tol is None else res_tol
            chD = SparseChol(self.D, log=False)
            op = LinearOperator((m, m), matvec=self.M_apply, dtype=float)
            Minv = LinearOperator((m, m), matvec=lambda x: chD.solve(x), dtype=float)
            k = min(nev, m - 2)
            arpack_complete = True
            try:
                lam, W = eigsh(op, k=k, M=self.D, Minv=Minv, which='LA', tol=tol, maxiter=maxiter)
            except ArpackNoConvergence as ex:
                lam, W = np.asarray(ex.eigenvalues), np.asarray(ex.eigenvectors); arpack_complete = False
            order = np.argsort(lam)[::-1]; lam, W = lam[order], W[:, order]
            ok, res, orth = _validate_pairs(self.M_apply, self.D, lam, W, res_tol, orth_tol)
            info.update(method='eigsh', requested=k, n_full=m, arpack_complete=arpack_complete)
        # validated pairs only; if a non-validated pair precedes validated ones, the ordering is not certified
        n_ok_prefix = int(np.argmin(ok)) if not np.all(ok) else len(ok)
        lam_v, W_v, res_v = lam[:n_ok_prefix], W[:, :n_ok_prefix], res[:n_ok_prefix]
        orth_v = (float(np.max(np.abs(W_v.T @ (self.D @ W_v) - np.eye(n_ok_prefix)))) if n_ok_prefix else 0.0)
        complete = (n_ok_prefix == info['requested']) and orth_v <= orth_tol and info.get('arpack_complete', True)
        status = 'complete' if complete else ('partial' if n_ok_prefix > 0 else 'failed')
        info.update(status=status, converged=(status == 'complete'), lam=lam_v, V=W_v, res=res_v, orth=orth_v,
                    res_all=res, n_validated=n_ok_prefix, res_tol=res_tol)
        return info
