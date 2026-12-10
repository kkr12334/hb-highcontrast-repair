# The registered pipeline

The modules that Study B imports, in the folder layout the frozen code expects (`ext/ir/jh_c1_2026-11-30/_env.py`
puts this folder, `ext/sa`, `ext/ir`, `ext/ir/cert` and its own `_shim` on `sys.path`; `ext/ir/confirm/confirm_common.py`
adds `ext/ir/seed_audit`).

| path | content |
|---|---|
| `coarse_meshes.py`, `ofwno_core.py`, `oa_lifting.py`, `frozen_basis.py`, `grf_field.py` | meshes of the perforated square, the nested hierarchy and assembly |
| `ext/sa/` | coefficients, masks and the level structure (`gateA_lib.py`, `gateA_dev.py`, `sa_core.py`, `sa_harness.py`) and the tuning record they read |
| `ext/ir/cert/` | the verified certifier `icc_cert.py` (Rump's verified Cholesky test with a fixed ordering, CHOLMOD via cvxopt), the exact rational oracle, fixtures and the test suite `test_icc_cert.py` |
| `ext/ir/confirm/`, `ext/ir/seed_audit/` | the input layer of the registered study (masks by registered seed) and the seed registry |
| `ext/ir/jh_c1_2026-11-30/` | Study B: `jh.py` (J_H), `enclose.py` and `enclose_rev1.py` (exact objects and the transfer to the exact pair), `cert_jh.py` (registered runner), `recheck_enclosure_rev1.py`, `run_pilot.py`, `run_pilot_p4.py`, `test_enclose.py`, and `_shim/` (stand-ins for `sksparse` and `resource` that raise if called) |

Run the Study B scripts through the wrappers in `../study_b/`.
