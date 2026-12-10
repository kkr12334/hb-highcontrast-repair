"""SA-1 timing and workflow harness (25 Oct 2026; protocol SA1_PROTOCOL_v2_1_2026-10-25.md, sections 4-6).

Regime F: one coefficient, one load, one goal, from scratch.  Every arm is charged (timed) for
  * operator assembly from the supplied L_k coefficient at every level it uses: direct elementwise P1 assembly for
    levels >= L_k; for levels < L_k the L_k operator is assembled and restricted by Galerkin products;
  * load and goal integration at the integration level Li = max(finest used level, L_k, mask level) and
    restriction by P^T to every coarser level it uses;
  * its setup (HB blocks, multigrid / AMG hierarchies, factorisations), its solves and its goal evaluation.
Excluded (common supplied input / geometry): the L_k coefficient array, mesh coordinates and connectivity, the
per-level element lists, the frozen mask element IDs, and the S-GEO region point cloud.
Timed passes run with sa_core instrumentation OFF; offline validation (algebraic errors, J histories) is separate.
"""
from __future__ import annotations
import os, sys, time, resource
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import sa_core as S                                                    # noqa: E402
from sa_core import NestedHierarchy, perforated_square, MeshHierarchy  # noqa: E402

LMAX = {'P0': 8, 'perf': 5}
LSTAR = {'P0': 9, 'perf': 6}
J0_DEFAULT = {'P0': 3, 'perf': 1}


def fam_key(family):
    return 'P0' if family == 'P0' else 'perf'


# ================================================================================================ geometry (untimed)
class Geometry:
    """Hierarchy, per-level element lists and keep masks, mask unions and the S-GEO point cloud.  Untimed."""

    def __init__(self, family, Ltop, spec=None, Lk=4, mask_level=None):
        self.family = family; self.fk = fam_key(family)
        self.Lk = Lk if family != 'P0' else 0
        self.mask_level = int(mask_level if mask_level is not None else (3 if family == 'P0' else self.Lk))
        self.Ltop = max(Ltop, self.Lk, self.mask_level)
        coarse = None if family == 'P0' else perforated_square(n=9)
        self.H = (NestedHierarchy(self.Ltop, domain='L') if family == 'P0' else NestedHierarchy(self.Ltop, coarse=coarse))
        mh = MeshHierarchy() if family == 'P0' else MeshHierarchy(*coarse)
        self.elem = {0: np.asarray(mh.elements, int)}
        for j in range(1, self.Ltop + 1):
            mh.refine_one_level(); self.elem[j] = np.asarray(mh.elements, int)
        assert np.array_equal(self.elem[self.Ltop], self.H.elem)
        assert np.allclose(np.asarray(mh.coords), self.H.coords)
        self.coords = self.H.coords
        self.keep = {}
        for j, el in self.elem.items():
            c = self.coords[el].mean(1)
            self.keep[j] = ~((c[:, 0] > 0.5) & (c[:, 1] > 0.5)) if family == 'P0' else np.ones(len(el), bool)
        nglob = len(self.coords)
        self.loc = {}
        for j in range(self.Ltop + 1):
            l = -np.ones(nglob, np.int64); l[self.H.nodes[j]] = np.arange(len(self.H.nodes[j])); self.loc[j] = l
        # frozen goal regions: element IDs at the mask level (as in sa_core.Instance)
        s = spec or S.SPECS[self.fk]
        self.spec = s
        mc = self.coords[self.elem[self.mask_level]].mean(1)

        def ids_of(rect):
            (x0, x1), (y0, y1) = rect
            sel = (mc[:, 0] > x0) & (mc[:, 0] < x1) & (mc[:, 1] > y0) & (mc[:, 1] < y1)
            if family == 'P0': sel &= ~((mc[:, 0] > 0.5) & (mc[:, 1] > 0.5))
            ids = np.nonzero(sel)[0]
            if len(ids) == 0: raise ValueError(f'empty goal region {rect}')
            return ids
        self.omega_ids, self.R_ids = ids_of(s['omega']), ids_of(s['R'])
        self.dvec = np.asarray(s['d'], float)
        # S-GEO region point cloud: vertices of the mask-level region elements (+ the re-entrant corner on P0)
        pts = self.coords[np.unique(self.elem[self.mask_level][np.concatenate([self.omega_ids, self.R_ids])])]
        if family == 'P0': pts = np.vstack([pts, [[0.5, 0.5]]])
        self.geo_tree = cKDTree(pts)
        self.coarsest = min(j for j in range(self.Ltop + 1) if len(self.H.nodes[j]) > 0)

    def with_spec(self, spec):
        """Shallow copy with different goal rectangles (same hierarchy; regions and S-GEO cloud rebuilt)."""
        import copy
        g = copy.copy(self)
        mc = self.coords[self.elem[self.mask_level]].mean(1)

        def ids_of(rect):
            (x0, x1), (y0, y1) = rect
            sel = (mc[:, 0] > x0) & (mc[:, 0] < x1) & (mc[:, 1] > y0) & (mc[:, 1] < y1)
            if self.family == 'P0': sel &= ~((mc[:, 0] > 0.5) & (mc[:, 1] > 0.5))
            ids = np.nonzero(sel)[0]
            if len(ids) == 0: raise ValueError(f'empty goal region {rect}')
            return ids
        g.omega_ids, g.R_ids = ids_of(spec['omega']), ids_of(spec['R'])
        g.dvec = np.asarray(spec['d'], float); g.spec = spec
        pts = self.coords[np.unique(self.elem[self.mask_level][np.concatenate([g.omega_ids, g.R_ids])])]
        if self.family == 'P0': pts = np.vstack([pts, [[0.5, 0.5]]])
        g.geo_tree = cKDTree(pts)
        return g

    def view(self, family):
        """The same mesh and goal regions for another family of the perforated set.  The family selects the load
        (protocol 1.3: P2 barriers carry f = 1[k >= 1/2]); it is NOT a cosmetic label (A1 amendment, 25 Oct)."""
        import copy
        if self.family not in PERF_FAMILIES or family not in PERF_FAMILIES:
            raise ValueError(f'view() only within {PERF_FAMILIES}, got {self.family!r} -> {family!r}')
        g = copy.copy(self); g.family = family
        return g


PERF_FAMILIES = ('channels', 'barriers', 'const')


def family_geometries(Ltop, spec=None, families=('channels', 'barriers')):
    """One mesh hierarchy, one family-correct geometry view per family.  Every driver obtains its geometry here and
    indexes it by the instance's family (A1 amendment: the drivers used a single channels geometry for barriers)."""
    base = Geometry(families[0], Ltop, spec=spec)
    return {f: base.view(f) for f in families}


def coefficient_family(a_Lk):
    """Family implied by a supplied coefficient array (protocol 1.2): channels = background 1 with values > 1;
    barriers = background 1 with values in (0, 1); const = all ones; P0 = no array."""
    if a_Lk is None:
        return 'P0'
    a = np.asarray(a_Lk); lo, hi = float(a.min()), float(a.max())
    if lo == 1.0 and hi == 1.0: return 'const'
    if lo == 1.0 and hi > 1.0: return 'channels'
    if hi == 1.0 and 0.0 < lo < 1.0: return 'barriers'
    raise ValueError(f'coefficient (min {lo:g}, max {hi:g}) matches no SA-1 family')


def check_family(G, a_Lk):
    """Hard guard at the load boundary: the geometry's family must be the coefficient's family."""
    f = coefficient_family(a_Lk)
    if f != G.family:
        raise ValueError(f'geometry family {G.family!r} does not match the coefficient family {f!r}: the load '
                         f'(protocol 1.3) would be wrong')


def load_check(G, a_Lk, goals=('a', 'b')):
    """Offline evidence for the records: the harness load and goal vectors at the integration level L_k against
    sa_core.Instance for the coefficient's own family (independent assembly path).  Relative 2-norm differences."""
    if G.family == 'P0':
        return dict(family='P0', skipped=True)
    fam = coefficient_family(a_Lk)
    Li = max(G.Lk, G.mask_level)
    inst = S.Instance(fam, Li, a_Lk=a_Lk, spec=G.spec)
    vec = integrate_level(G, Li, a_Lk, goals)
    rel = lambda x, y: float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))
    out = dict(family=G.family, coefficient_family=fam, level=Li, rel_F=rel(vec['F'], inst.F[Li]))
    for g in goals:
        out[f'rel_{g}'] = rel(vec[g], inst.G[g][Li])
    return out


# ================================================================================================ timed assembly
def _p1_local(xy):
    x, y = xy[..., 0], xy[..., 1]
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    gx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / det[:, None]
    gy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / det[:, None]
    return 0.5 * np.abs(det), gx, gy


def assemble_level(G, j, a_Lk):
    """Direct P1 stiffness at level j >= L_k (or any level for P0) on the interior nodes of level j."""
    el = G.elem[j]; keep = G.keep[j]
    a = np.ones(len(el)) if a_Lk is None else a_Lk[np.arange(len(el)) // 4 ** (j - G.Lk)]
    a = a * keep
    area, gx, gy = _p1_local(G.coords[el])
    Kloc = (a * area)[:, None, None] * (gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :])
    l = G.loc[j][el]
    I = np.repeat(l, 3, axis=1).ravel(); J = np.tile(l, (1, 3)).ravel(); V = Kloc.ravel()
    m = (I >= 0) & (J >= 0)
    n = len(G.H.nodes[j])
    return sp.csr_matrix((V[m], (I[m], J[m])), shape=(n, n)).tocsc()


def integrate_level(G, j, a_Lk, goals):
    """Load f and goal vectors at level j >= max(L_k, mask level), exact for P1 (elementwise)."""
    check_family(G, a_Lk)
    el = G.elem[j]; keep = G.keep[j]; n = len(G.H.nodes[j]); l = G.loc[j][el]
    a = np.ones(len(el)) if a_Lk is None else a_Lk[np.arange(len(el)) // 4 ** (j - G.Lk)]
    area, gx, gy = _p1_local(G.coords[el])
    fe = ((a >= 0.5) if G.family == 'barriers' else np.ones(len(el))) * keep

    def scatter(vals_e3):
        out = np.zeros(n); m = l >= 0
        np.add.at(out, l[m], vals_e3[m]); return out
    out = {'F': scatter(np.repeat((fe * area / 3.0)[:, None], 3, 1))}
    nsub = 4 ** (j - G.mask_level)
    anc = np.arange(len(el)) // nsub
    if 'a' in goals:
        om = np.isin(anc, G.omega_ids) & keep
        A_om = float(area[om].sum())
        out['a'] = scatter(np.repeat((om * area / 3.0 / A_om)[:, None], 3, 1))
    if 'b' in goals:
        Rm = np.isin(anc, G.R_ids) & keep
        A_R = float(area[Rm].sum())
        coef = -(a * area * Rm / A_R)
        out['b'] = scatter(coef[:, None] * (gx * G.dvec[0] + gy * G.dvec[1]))
    return out


class Levels:
    """Operators and vectors for the levels a method uses, built from the supplied coefficient (timed).
    Duck-types sa_core.Instance for SelectiveRun (attributes H, A, F, G)."""

    def __init__(self, G, a_Lk, levels, goals, clock=None):
        self.H = G.H; self.Lk = G.Lk
        levels = sorted(set(levels)); Lf = max(levels); lo = min(levels)
        t0 = time.perf_counter()
        A = {}
        direct = [j for j in levels if j >= G.Lk]
        for j in direct:
            A[j] = assemble_level(G, j, a_Lk)
        below = [j for j in levels if j < G.Lk]
        if below:
            Ak = A[G.Lk] if G.Lk in A else assemble_level(G, G.Lk, a_Lk)
            cur = Ak
            for k in range(G.Lk, lo, -1):
                P = G.H.P[k]; cur = (P.T @ cur @ P).tocsc()
                if k - 1 in below: A[k - 1] = cur
        t1 = time.perf_counter()
        Li = max(Lf, G.Lk, G.mask_level)
        vec = integrate_level(G, Li, a_Lk, goals)
        F = {Li: vec['F']}; Gv = {g: {Li: vec[g]} for g in goals}
        for k in range(Li, lo, -1):
            P = G.H.P[k]
            F[k - 1] = P.T @ F[k]
            for g in goals: Gv[g][k - 1] = P.T @ Gv[g][k]
        t2 = time.perf_counter()
        self.A, self.F, self.G = A, F, Gv
        self.t_assembly, self.t_integration = t1 - t0, t2 - t1
        self.Li = Li


# ================================================================================================ PCG and multigrid
def pcg(A, b, M, rtol, maxiter=2000, Gvec=None):
    """PCG from zero; stop when ||r|| <= rtol ||b||.  If Gvec is given, records G.x per iteration (offline only)."""
    x = np.zeros_like(b); r = b.copy(); nb = np.linalg.norm(b)
    hist = ([], []) if Gvec is not None else None             # (goal values, relative residuals) per iteration
    if nb == 0: return x, 0, True, hist
    z = M(r); p = z.copy(); rz = r @ z
    for it in range(1, maxiter + 1):
        Ap = A @ p; al = rz / (p @ Ap)
        x += al * p; r -= al * Ap
        rn = np.linalg.norm(r)
        if hist is not None: hist[0].append(float(Gvec @ x)); hist[1].append(float(rn / nb))
        if rn <= rtol * nb: return x, it, True, hist
        z = M(r); rzn = r @ z; p = z + (rzn / rz) * p; rz = rzn
    return x, maxiter, False, hist


class GMG:
    """V(1,1) cycle: symmetric Gauss-Seidel (forward pre-, backward post-smoothing), nodal P, Galerkin coarse
    operators on the same hierarchy, CHOLMOD at the coarsest level."""

    def __init__(self, A_fine, H, jf, jc):
        from pyamg.relaxation.relaxation import gauss_seidel
        self.gs = gauss_seidel
        self.A = {jf: sp.csr_matrix(A_fine)}
        for k in range(jf, jc, -1):
            P = H.P[k]; self.A[k - 1] = sp.csr_matrix(P.T @ self.A[k] @ P)
        self.P = {k: sp.csr_matrix(H.P[k]) for k in range(jc + 1, jf + 1)}
        self.R = {k: sp.csr_matrix(H.P[k].T) for k in range(jc + 1, jf + 1)}
        self.coarse = S.SparseChol(self.A[jc], log=False)
        self.jf, self.jc = jf, jc

    def vcycle(self, k, b):
        if k == self.jc: return self.coarse.solve(b)
        A = self.A[k]; x = np.zeros_like(b)
        self.gs(A, x, b, iterations=1, sweep='forward')
        r = b - A @ x
        x += self.P[k] @ self.vcycle(k - 1, self.R[k] @ r)
        self.gs(A, x, b, iterations=1, sweep='backward')
        return x

    def __call__(self, r):
        return self.vcycle(self.jf, r)


def amg_precond(A, cfg):
    import pyamg
    if cfg == 'a':
        ml = pyamg.smoothed_aggregation_solver(sp.csr_matrix(A))
    elif cfg == 'b':
        ml = pyamg.smoothed_aggregation_solver(sp.csr_matrix(A), strength=('symmetric', {'theta': 0.25}),
                                               presmoother=('gauss_seidel', {'sweep': 'symmetric'}),
                                               postsmoother=('gauss_seidel', {'sweep': 'symmetric'}))
    else:
        raise ValueError(cfg)
    Mop = ml.aspreconditioner(cycle='V')
    return (lambda r: Mop @ r), ml


# ================================================================================================ arms (timed)
def _rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_uniform(G, a_Lk, goal, arm, j, rtol=None, cfg=None, history=False):
    """U-CHOL / U-GMG / U-AMG at uniform level j."""
    t_start = time.perf_counter()
    jc = G.coarsest
    levels = [j] if arm != 'U-GMG' else [j]       # GMG coarse operators are Galerkin from A_j (charged below)
    LV = Levels(G, a_Lk, levels, (goal,))
    A, F, Gv = LV.A[j], LV.F[j], LV.G[goal][j]
    t0 = time.perf_counter(); rec = dict(arm=arm, level=j, rtol=rtol, cfg=cfg, n=A.shape[0])
    hist = None
    if arm == 'U-CHOL':
        ch = S.SparseChol(A, log=False); t1 = time.perf_counter()
        u = ch.solve(F); t2 = time.perf_counter()
        rec.update(t_setup=t1 - t0, t_solve=t2 - t1, iters=0, converged=True)
    elif arm == 'U-GMG':
        mg = GMG(A, G.H, j, jc); t1 = time.perf_counter()
        u, it, conv, hist = pcg(A, F, mg, rtol, Gvec=Gv if history else None); t2 = time.perf_counter()
        rec.update(t_setup=t1 - t0, t_solve=t2 - t1, iters=it, converged=conv, coarsest=jc)
    elif arm.startswith('U-AMG'):
        M, ml = amg_precond(A, cfg); t1 = time.perf_counter()
        u, it, conv, hist = pcg(A, F, M, rtol, Gvec=Gv if history else None); t2 = time.perf_counter()
        rec.update(t_setup=t1 - t0, t_solve=t2 - t1, iters=it, converged=conv,
                   amg_levels=len(ml.levels), amg_complexity=float(ml.operator_complexity()))
    else:
        raise ValueError(arm)
    t3 = time.perf_counter(); J = float(Gv @ u); t4 = time.perf_counter()
    rec.update(J=J, t_assembly=LV.t_assembly, t_integration=LV.t_integration, t_goal=t4 - t3,
               t_total=t4 - t_start, success=bool(rec['converged']), failure=None if rec['converged'] else 'maxiter',
               rss_mb=_rss_mb())
    if history and hist is not None: rec['J_hist'], rec['res_hist'] = hist
    return rec, u


def run_selective(G, a_Lk, goal, arm, j0, jstop, eps=None, rho=None, replay=None, dense_cap=8000, keep_run=False):
    """S-HB-G (rule goal), S-HB-E (energy), S-GEO, A-HB-WF (goal + refactor), S-HB-LA / A-HB-LA (replayed sets).
    Returns the record (and the run object if keep_run)."""
    t_start = time.perf_counter()
    LV = Levels(G, a_Lk, range(j0, jstop + 1), (goal,))
    kw = dict(goal=goal, j0=j0, dense_cap=dense_cap, ledger=True)
    if arm == 'S-HB-G':
        kw.update(rule='goal', eps=eps)
    elif arm == 'S-HB-E':
        kw.update(rule='energy', eps=eps)
    elif arm == 'A-HB-WF':
        kw.update(rule='goal', eps=eps, linalg='refactor')
    elif arm == 'S-GEO':
        tree = G.geo_tree
        kw.update(rule='geo', keep_fn=lambda j, d: np.nonzero(
            tree.query(G.coords[G.H.new[j + 1]], k=1, distance_upper_bound=rho * (1 + 1e-12))[0] <= rho)[0])
    elif arm in ('S-HB-LA', 'A-HB-LA'):
        kw.update(rule='geo', keep_fn=lambda j, d: np.asarray(replay[j - j0], int),
                  linalg='alg1' if arm == 'S-HB-LA' else 'refactor')
    else:
        raise ValueError(arm)
    run = S.SelectiveRun(LV, **kw).run_to(jstop)
    t3 = time.perf_counter()
    J = run.output() if run.succeeded(jstop) else float('nan')
    t4 = time.perf_counter()
    led = dict(run.led)
    rec = dict(arm=arm, j0=j0, jstop=jstop, eps=eps, rho=rho, J=J, success=run.succeeded(jstop), failure=run.failure,
               stopped_at=run.j, retained=run.n_retained(), keeps=[int(h['n_keep']) for h in run.history],
               n_cand=[int(h['n_cand']) for h in run.history], cg_steps=[int(h['cg_steps']) for h in run.history],
               max_dense_rows=int(run.max_dense_rows), factor_sizes=[int(v) for v in run.factor_sizes],
               t_assembly=LV.t_assembly, t_integration=LV.t_integration, t_goal=t4 - t3, ledger=led,
               t_total=t4 - t_start, rss_mb=_rss_mb())
    # accounting floor L_mand (protocol 5): all-candidate blocks, residuals, predictor, selection, coarse, assembly
    rec['L_mand'] = (LV.t_assembly + LV.t_integration + led.get('blocks_all', 0) + led.get('residuals', 0)
                     + led.get('predictor', 0) + led.get('selection', 0) + led.get('coarse', 0))
    if keep_run: return rec, run, LV
    return rec


def timed(fn, reps=5, **kw):
    """Run fn(**kw) reps times; returns the list of records (the solution of the last run is dropped)."""
    out = []
    for _ in range(reps):
        r = fn(**kw)
        out.append(r[0] if isinstance(r, tuple) else r)
    return out


def median_record(recs):
    t = np.array([r['t_total'] for r in recs])
    k = int(np.argsort(t)[len(t) // 2])
    m = dict(recs[k]); m['t_total_median'] = float(np.median(t)); m['t_total_reps'] = t.tolist()
    m['t_range'] = [float(t.min()), float(t.max())]
    # A1 amendment: keep every repetition's ledger, not only the median repetition's
    keys = ('t_total', 't_assembly', 't_integration', 't_setup', 't_solve', 't_goal', 'L_mand', 'ledger', 'iters',
            'success', 'J', 'retained', 'n')
    m['reps'] = [{q: r.get(q) for q in keys if q in r} for r in recs]
    if all('L_mand' in r for r in recs):
        lm = np.array([r['L_mand'] for r in recs]); m['L_mand_reps'] = lm.tolist()
        m['L_mand_range'] = [float(lm.min()), float(lm.max())]
    return m


# ================================================================================================ target (offline)
def discrete_target(G, a_Lk, Lstar, goals=('a', 'b')):
    """J* at L* by CHOLMOD with one step of iterative refinement; s_CS; algebraic-quality record."""
    LV = Levels(G, a_Lk, [Lstar], tuple(goals))
    A, F = LV.A[Lstar], LV.F[Lstar]
    ch = S.SparseChol(A, log=False)
    u = ch.solve(F); r = F - A @ u; du = ch.solve(r); u2 = u + du
    out = dict(Lstar=Lstar, n=A.shape[0], rel_residual=float(np.linalg.norm(F - A @ u2) / np.linalg.norm(F)))
    uA = float(np.sqrt(max(u2 @ (A @ u2), 0.0)))
    for g in goals:
        gv = LV.G[g][Lstar]; z = ch.solve(gv)
        scs = float(np.sqrt(max(gv @ z, 0.0)) * uA)
        J, J0 = float(gv @ u2), float(gv @ u)
        corr = abs(J - J0) / max(abs(J), 1e-2 * scs)
        out[g] = dict(J=J, s_cs=scs, refinement_correction=corr, inconclusive=bool(corr > 1e-6))
    return out


def e_J(J, tgt, goal):
    t = tgt[goal]
    return abs(J - t['J']) / max(abs(t['J']), 1e-2 * t['s_cs'])
