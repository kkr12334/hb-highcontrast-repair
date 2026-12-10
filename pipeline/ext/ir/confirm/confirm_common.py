"""Shared constants, identities and helpers of the two-level confirmation runner (protocol revision 1, 1 Nov 2026).

Frozen by CONFIRMATION_PROTOCOL_REV1_2026-11-01.md.  Every rule here is quoted from that document; a change needs a new
protocol revision and a new run identity.
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OFW = os.environ.get('OFW_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
IR = os.path.join(OFW, 'ext', 'ir')
for _p in (os.path.join(OFW, 'ext', 'sa'), IR, os.path.join(IR, 'cert'), os.path.join(IR, 'seed_audit'), HERE, OFW):
    if _p not in sys.path: sys.path.insert(0, _p)

import numpy as np                       # noqa: E402
import scipy.sparse as sp                # noqa: E402

PROTOCOL = 'CONFIRMATION_PROTOCOL_REV1_2026-11-01'
RUNNER_REVISION = 'confirm-rev1-2026-11-01'

# ------------------------------------------------------------------ design (protocol section 2)
CONTRASTS = (1e2, 1e4, 1e6, 1e8)
PAIRS = (1, 2, 3, 4)
MARGIN = {1e2: 16, 1e4: 24, 1e6: 32, 1e8: 48}
CONTROL_KEYS = [f'const|0|{j}|1' for j in PAIRS]
DEV_GERSHGORIN_MAX = 2.7751848835
EST_REPORT_THRESHOLD = 0.75

# ------------------------------------------------------------------ caps (protocol section 2.6; integer arithmetic)
R_MAX = 4
Q_COL_MAX = 32
Q_TOT_MAX = 64
S_REF = {(1, 16): 48568, (1, 24): 80837, (1, 32): 103697, (1, 48): 111534,
         (2, 16): 343666, (2, 24): 594676, (2, 32): 892599, (2, 48): 1534186,
         (3, 16): 1924444, (3, 24): 3632834, (3, 32): 5557728, (3, 48): 9898192}


def cap_S_limit(j, k):
    """floor(101 S / 100) in integer arithmetic."""
    return (101 * S_REF[(j, k)]) // 100


# ------------------------------------------------------------------ agreement check (protocol section 2.5(d))
AGREE_TOL = 1e-9
PROBE_SEED = 1


def probe_vectors(nH, nF):
    """Frozen generator: numpy default_rng(1); first x = standard_normal(nH) (coarse), then y = standard_normal(nF)
    (fine); no normalization."""
    rng = np.random.default_rng(PROBE_SEED)
    x = rng.standard_normal(nH); y = rng.standard_normal(nF)
    return x, y


def rel_discrepancy(test, ref):
    """||test - ref||_2 / ||ref||_2.  Returns (value, ok_flag_reason): a zero or nonfinite denominator, or a nonfinite
    value, is reported as a failure reason (the check then fails)."""
    test = np.asarray(test, dtype=float); ref = np.asarray(ref, dtype=float)
    if test.shape != ref.shape: return None, 'shape mismatch'
    if not (np.all(np.isfinite(test)) and np.all(np.isfinite(ref))): return None, 'nonfinite value'
    den = float(np.linalg.norm(ref))
    if not (den > 0 and math.isfinite(den)): return None, 'zero or nonfinite denominator'
    v = float(np.linalg.norm(test - ref)) / den
    if not math.isfinite(v): return None, 'nonfinite value'
    return v, None


def vec_sha(v):
    a = np.ascontiguousarray(np.asarray(v, dtype=np.float64))
    return hashlib.sha256(f'vec|{a.shape}|float64|'.encode() + a.tobytes()).hexdigest()


# ------------------------------------------------------------------ resource policy (protocol section 2.7, 3.5)
CASE_BUDGET_S = 7200.0
WATCHDOG_GRACE_S = 30.0
MEM_LIMIT_BYTES = 24 * 10 ** 9
SESSION_LIMIT_S = 43200.0             # Kaggle CPU session
PRESTART_ALLOWANCE_S = 600.0          # session time spent before the runner starts (install, kernel start)
EXPORT_MARGIN_S = 1200.0              # archive and output writing after the last case
MAX_EXECUTIONS = 3                    # one execution plus at most two after documented infrastructure loss


def may_start_case(elapsed_runner_s, budget_s=CASE_BUDGET_S):
    """A case starts only if its full budget plus grace fits before the export deadline (protocol 3.5)."""
    return PRESTART_ALLOWANCE_S + elapsed_runner_s + budget_s + WATCHDOG_GRACE_S <= SESSION_LIMIT_S - EXPORT_MARGIN_S


# ------------------------------------------------------------------ keys
def case_key(fam, seed, j, C):
    return f'{fam}|{int(seed)}|{int(j)}|{float(C):g}'


def parse_key(k):
    fam, s, j, C = k.split('|')
    return fam, int(s), int(j), float(C)


def mask_keys(fam, seed):
    return [case_key(fam, seed, j, C) for j in PAIRS for C in CONTRASTS]


# ------------------------------------------------------------------ canonical bytes and hashes
def canonical_bytes(obj):
    """Exact bytes hashed for manifests and identities: JSON, keys sorted, separators (',', ':'), ASCII only
    (ensure_ascii), UTF-8 encoded, no trailing newline.  Floats are not allowed in hashed manifests."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_obj(obj):
    return sha_bytes(canonical_bytes(obj))


def sha_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def canonical_sparse(M):
    """CSR copy with duplicates summed, explicit zeros removed and indices sorted (counting convention for support)."""
    C = sp.csr_matrix(M, copy=True); C.sum_duplicates(); C.eliminate_zeros(); C.sort_indices()
    return C


def support_count(M):
    """Exact count of nonzero stored entries: dense -> np.count_nonzero; sparse -> nnz after canonicalization."""
    if sp.issparse(M): return int(canonical_sparse(M).nnz)
    return int(np.count_nonzero(np.asarray(M)))


def source_hashes(paths):
    return {os.path.relpath(p, OFW).replace(os.sep, '/'): sha_file(p) for p in paths}


FROZEN_SOURCES = [os.path.join(OFW, 'ext', 'sa', f) for f in ('gateA_lib.py', 'gateA_dev.py', 'sa_core.py', 'sa_harness.py')] + \
                 [os.path.join(IR, f) for f in ('ir_core.py', 'ir_dev.py', 'run_guard.py')] + \
                 [os.path.join(IR, 'cert', f) for f in ('icc_cert.py', 'cert_cases.py')] + \
                 [os.path.join(IR, 'seed_audit', 'confirm_seed_registry.py')]
CONFIRM_SOURCES = [os.path.join(HERE, f) for f in ('confirm_common.py', 'confirm_inputs.py', 'confirm_scan.py',
                                                    'confirm_cases.py', 'confirm_time.py')]


def runtime_info():
    return dict(threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                cpu_count=os.cpu_count())


def versions():
    import icc_cert as IC
    v = IC.versions()
    try:
        import numpy.__config__ as nc
        cfg = nc.CONFIG if hasattr(nc, 'CONFIG') else None
        if cfg:
            bl = cfg.get('Build Dependencies', {}).get('blas', {})
            v['blas'] = dict(name=bl.get('name'), version=bl.get('version'))
    except Exception:                                                    # noqa: BLE001
        v['blas'] = None
    try:
        import sksparse
        v['scikit_sparse'] = getattr(sksparse, '__version__', None)
    except Exception:                                                    # noqa: BLE001
        v['scikit_sparse'] = None
    return v


def peak_rss_bytes():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:                                                    # noqa: BLE001
        return None


def write_jsonl_line(path, obj):
    line = json.dumps(obj, default=float, allow_nan=True) + '\n'
    with open(path, 'a') as fh:
        fh.write(line); fh.flush(); os.fsync(fh.fileno())
    return line


def read_jsonl(path):
    if not os.path.exists(path): return []
    return [json.loads(x) for x in open(path) if x.strip()]


# ------------------------------------------------------------------ outcomes (protocol section 2.8)
OUTCOMES = ('PASS', 'INCONCLUSIVE', 'CAP_EXCEEDED', 'CHECK_FAILED', 'RESOURCE_LIMIT', 'ERROR', 'MISSING')
PRECEDENCE = ('MISSING', 'ERROR', 'RESOURCE_LIMIT', 'CHECK_FAILED', 'CAP_EXCEEDED', 'INCONCLUSIVE')


def primary_outcome(conditions):
    """conditions: list of (OUTCOME, reason) observed among the evaluated stages.  Empty -> PASS."""
    for o in PRECEDENCE:
        for c, why in conditions:
            if c == o: return o, why
    return 'PASS', None
