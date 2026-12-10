"""Step 2: spectra of the standard split and CBS constants of J_H over C in [1, 1e8].

Reads counts.json (written by 01_counts.py before this script was run) and checks the
spectrum against it (checks K2-K7 of DESIGN.md). Writes spectrum.json.
Run from this folder:  python 02_spectrum.py
"""
import json, hashlib, datetime, os, platform
import numpy as np
import scipy
import scipy.linalg as sla
import geometry as geo
from hbseep import schur, harmonic_map, p_matrix, one_minus_gt2, gt2_direct

HERE = os.path.dirname(os.path.abspath(__file__))
CGRID = [10.0 ** (k / 4) for k in range(33)]
CHECK_C = (1.0, 1e4, 1e8)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def nullity(M, rtol=1e-10):
    w = np.linalg.eigvalsh(0.5 * (M + M.T))
    cut = rtol * abs(w).max()
    nz = w[w > cut]
    return int((w <= cut).sum()), float(cut), float(nz.min()) if nz.size else None, \
        float(np.abs(w[w <= cut]).max()) if (w <= cut).any() else None


def run_variant(mesh, with_lens, cnt, keep_all):
    d = cnt["d"]
    high = geo.high_set(mesh, with_lens)
    Gm = mesh.stiffness(high.astype(float))
    Alo = mesh.stiffness((~high).astype(float))
    P = mesh.P.toarray()
    J, jinfo = harmonic_map(mesh, Gm)
    # numerical dims (K5)
    pm = p_matrix(mesh, Gm)
    PGP = P.T @ (Gm @ P)
    nX, cutX, minX, maxzX = nullity(pm)
    nY, cutY, minY, maxzY = nullity(PGP)
    dims = dict(dimX_numerical=nX, dimY_numerical=nY, dimX_counts=cnt["dimX"], dimY_counts=cnt["dimY"],
                p_cutoff=cutX, p_smallest_nonzero=minX, p_largest_zero=maxzX,
                PGP_cutoff=cutY, PGP_smallest_nonzero=minY, PGP_largest_zero=maxzY,
                Gww_nullity_numerical=jinfo["Gww_nullity_numerical"],
                Gww_nullity_predicted=cnt["predicted_nullity_Gww"])
    rows = []
    for C in CGRID:
        A = (Alo + C * Gm).tocsc()
        S = schur(mesh, A)
        B = P.T @ (A @ P)
        B = 0.5 * (B + B.T)
        rho = sla.eigh(B, S, eigvals_only=True)            # primary: reversed pencil
        mu = np.sort(1.0 / rho)                            # mu_1 <= mu_2 <= ... (= 1 - lambda_k)
        mu_dir = np.sort(sla.eigh(S, B, eigvals_only=True))  # secondary: direct pencil
        K = min(d + 5, len(mu))
        relgap = np.abs(mu_dir[:K] - mu[:K]) / mu[:K]
        om = one_minus_gt2(S, A, J)
        row = dict(C=C, mu_first=mu[:K].tolist(), C_times_mu_first_d=(C * mu[:d]).tolist(),
                   mu_direct_first=mu_dir[:K].tolist(),
                   max_rel_diff_primary_vs_direct_first=float(relgap.max()),
                   gamma2_standard=float(1.0 - mu[0]), one_minus_gamma2_standard=float(mu[0]),
                   gt2_JH=float(1.0 - om), one_minus_gt2_JH=om,
                   n_mu_below_1em3=int((mu < 1e-3).sum()))
        if keep_all:
            row["mu_all"] = mu.tolist()
        if any(abs(C - c0) / c0 < 1e-12 for c0 in CHECK_C):
            row["gt2_JH_direct_formula"] = gt2_direct(mesh, A, J)
            row["gt2_std_direct_formula"] = gt2_direct(mesh, A, P)
        rows.append(row)
        print(f"C={C:9.3e}  gamma2_std={row['gamma2_standard']:.12f}  1-l_d={mu[d-1]:.4e}  "
              f"1-l_d+1={mu[d]:.4e}  gt2(JH)={row['gt2_JH']:.12f}  #mu<1e-3={row['n_mu_below_1em3']}  "
              f"dir/prim maxrel={relgap.max():.1e}")
    return dict(J_H_info=jinfo, dims=dims, rows=rows)


def checks(res, d):
    rows = res["rows"]
    Cs = np.array([r["C"] for r in rows])
    out = {}
    # K2
    n8 = rows[-1]["n_mu_below_1em3"]
    out["K2_count"] = {"n_below_1em3_at_1e8": n8, "d": d, "passed": bool(n8 == d)}
    # K3
    sel = (Cs >= 1e6 * (1 - 1e-12))
    CM = np.array([rows[i]["C_times_mu_first_d"] for i in np.where(sel)[0]])  # (nC, d)
    var = CM.max(axis=0) / CM.min(axis=0) - 1.0
    out["K3_rate"] = dict(C_range=[float(Cs[sel].min()), float(Cs[sel].max())],
                          max_over_k_of_maxmin_ratio_minus_1=float(var.max()),
                          per_k=var.tolist(), C_times_mu_at_1e8=rows[-1]["C_times_mu_first_d"],
                          passed=bool(var.max() < 1e-2))
    # K4
    i6 = int(np.argmin(abs(Cs - 1e6)))
    g6, g8 = rows[i6]["mu_first"][d], rows[-1]["mu_first"][d]
    out["K4_gap"] = dict(one_minus_lambda_dp1_at_1e6=g6, one_minus_lambda_dp1_at_1e8=g8,
                         rel_change=float(abs(g8 - g6) / g6),
                         passed=bool(g8 >= 1e-2 and abs(g8 - g6) / g6 < 1e-2))
    # K5
    dm = res["dims"]
    out["K5_dims"] = dict(passed=bool(dm["dimX_numerical"] == dm["dimX_counts"] and
                                      dm["dimY_numerical"] == dm["dimY_counts"]),
                          extra_Gww_nullity_matches=bool(dm["Gww_nullity_numerical"] ==
                                                         dm["Gww_nullity_predicted"]))
    # K6
    ji = res["J_H_info"]
    g = np.array([r["gt2_JH"] for r in rows])
    inc = np.diff(g)
    incs = [dict(C_from=float(Cs[i]), C_to=float(Cs[i + 1]), increase=float(inc[i]))
            for i in range(len(inc)) if inc[i] > 0]
    out["K6_JH"] = dict(residual_max_abs=ji["residual_max_abs"], G_max_abs=ji["G_max_abs"],
                        residual_passed=bool(ji["residual_max_abs"] <= 1e-12 * ji["G_max_abs"]),
                        max_increase=float(max(inc.max(), 0.0)), increases=incs,
                        monotone_passed=bool(inc.max() <= 1e-8),
                        total_decrease_1_to_1e8=float(g[0] - g[-1]))
    # K7
    k7 = []
    for r in rows:
        if "gt2_JH_direct_formula" in r:
            k7.append(dict(C=r["C"], JH_diff=abs(r["gt2_JH_direct_formula"] - r["gt2_JH"]),
                           std_diff=abs(r["gt2_std_direct_formula"] - r["gamma2_standard"])))
    out["K7_identity"] = dict(cases=k7, max_JH_diff=max(c["JH_diff"] for c in k7),
                              passed=bool(max(c["JH_diff"] for c in k7) <= 1e-8))
    return out


def main():
    cpath = os.path.join(HERE, 'counts.json')
    with open(cpath) as f:
        counts = json.load(f)
    mesh = geo.build_mesh()
    out = dict(what="Spectra of the standard HB split and CBS constants of J_H, seepage-inspired benchmark",
               created=datetime.datetime.now().isoformat(timespec='seconds'),
               counts_json_sha256=sha256(cpath), counts_json_created=counts["created"],
               environment=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__, machine=platform.machine(),
                                system=platform.system()),
               C_grid=CGRID, variants={})
    for name, with_lens, keep_all in (("main", True, True), ("control_no_lens", False, False)):
        cnt = counts["variants"][name]
        print(f"=== {name}: d = {cnt['d']} (from counts.json)")
        res = run_variant(mesh, with_lens, cnt, keep_all)
        res["d_from_counts"] = cnt["d"]
        res["checks"] = checks(res, cnt["d"])
        out["variants"][name] = res
        print(json.dumps(res["checks"], indent=1)[:3000])
    m, c = out["variants"]["main"], out["variants"]["control_no_lens"]
    out["control_check"] = dict(
        counts_equal=counts["control_counts_equal_main"],
        K2_same_d=bool(c["checks"]["K2_count"]["n_below_1em3_at_1e8"] ==
                       m["checks"]["K2_count"]["n_below_1em3_at_1e8"] == m["d_from_counts"]),
        gt2_JH_at_1_main=m["rows"][0]["gt2_JH"], gt2_JH_at_1_control=c["rows"][0]["gt2_JH"],
        gt2_JH_at_1e8_main=m["rows"][-1]["gt2_JH"], gt2_JH_at_1e8_control=c["rows"][-1]["gt2_JH"])
    with open(os.path.join(HERE, 'spectrum.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print("control:", out["control_check"])


if __name__ == '__main__':
    main()
