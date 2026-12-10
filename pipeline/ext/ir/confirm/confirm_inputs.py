"""Coefficient inputs for the confirmation runner (protocol revision 1, section 1.1).

The masks and coefficients are computed exactly as gateA_lib.mask_of / gateA_dev.case_inputs compute them; only the
seed guard differs:
  mode 'confirmation'  confirm_seed_registry.assert_confirmation_seed(family, seed)  (registered ranges only)
  mode 'development'   gateA_lib.assert_development_seed(seed)                     (development seeds only)
Each mode refuses the other's seeds.  The shared core is gateA_lib._coefficient_Lk_cached (sa_core.coefficient_Lk with
the L_k hierarchy built once), drawn at the reference contrast (channels 1e2, barriers 1e-2).
"""
import confirm_common as K           # noqa: F401  (sets sys.path)
import gateA_lib as L
import gateA_dev as D
import confirm_seed_registry as REG

MODES = ('confirmation', 'development')
REFERENCE_CONTRAST = {'channels': 1e2, 'barriers': 1e-2}


def guard(fam, seed, mode):
    if mode == 'confirmation':
        REG.assert_confirmation_seed(fam, seed)
        L_ok = False
        try:
            L.assert_development_seed(seed); L_ok = True
        except SystemExit:
            pass
        if L_ok: raise SystemExit(f'seed {seed} would also pass the development guard: registry inconsistent')
    elif mode == 'development':
        L.assert_development_seed(seed)
        for lo, hi in REG.CONFIRMATION.values():
            if lo <= int(seed) <= hi: raise SystemExit(f'seed {seed} is a registered confirmation seed')
    else:
        raise SystemExit(f'unknown input mode {mode!r}')


def mask_of(fam, seed, mode):
    """High-region mask on L_k elements (channels: channel elements; barriers: background)."""
    guard(fam, seed, mode)
    a = L._coefficient_Lk_cached(fam, REFERENCE_CONTRAST[fam], seed)
    return (a != 1.0) if fam == 'channels' else (a == 1.0)


def case_inputs(fam, seed, C, mode):
    """(geometry view, mask, coefficient) for a case; fam 'const' is the shared constant control at C = 1."""
    if fam == 'const':
        if not (seed == 0 and float(C) == 1.0): raise SystemExit('the constant control is const|0|j|1 only')
        return D.case_inputs('const', 0, 1.0)
    G = L.view_for(fam, C)
    mask = mask_of(fam, seed, mode)
    return G, mask, L.coefficient(fam, mask, C)


def identity_hashes(mask, fam):
    """(mask_sha256 in the gateA_lib convention, band-set hash, complement hash)."""
    band, comp = REG.mask_identity_hashes(mask, fam)
    return L.mask_sha(mask), band, comp


def const_identity():
    """Mask identity of the constant control (the all-false mask)."""
    G, mask, a = D.case_inputs('const', 0, 1.0)
    return dict(mask_sha256=L.mask_sha(mask), n_elements=int(len(mask)), aligned={str(j): True for j in (1, 2, 3)})
