"""Step 1: combinatorial counts |Z|, n_f, n_c, d (Lemma B) from the meshes. No eigenvalues.

Writes counts.json. Run from this folder:  python 01_counts.py
"""
import json, hashlib, datetime, os
import numpy as np
import geometry as geo
from hbseep import counts

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def xy(mesh, v):
    return [round(float(mesh.xy[v, 0]), 10), round(float(mesh.xy[v, 1]), 10)]


def main():
    mesh = geo.build_mesh()
    wall, clay, lens = geo.masks(mesh)
    out = dict(
        what="Combinatorial counts for the seepage-inspired benchmark (no eigenvalues computed here)",
        created=datetime.datetime.now().isoformat(timespec='seconds'),
        DESIGN_md_sha256=sha256(os.path.join(HERE, 'DESIGN.md')),
        mesh=dict(domain=[geo.LX, geo.LY], coarse=[geo.NX, geo.NY], fine=[mesh.Mx, mesh.My],
                  H=mesh.H, h=mesh.h, n_fine_nodes=int(mesh.n), n_fine_triangles=int(len(mesh.tris)),
                  n_coarse_nodes=int(mesh.coarse.sum()),
                  n_dirichlet_fine_nodes=int(mesh.dir.sum()),
                  n_dirichlet_coarse_nodes=int((mesh.dir & mesh.coarse).sum()),
                  n_free_fine=int(mesh.free.sum()), n_free_coarse=int(mesh.nc),
                  n_free_detail=int(mesh.nw)),
        gamma_D="y = 1 and (x <= 0.6 or x >= 1.4); natural (no-flow) elsewhere",
        features=dict(
            wall=dict(cells=geo.WALL_CELLS, n_fine_triangles=int(wall.sum()),
                      x=[0.95, 1.05], y=[0.45, 1.0]),
            clay=dict(cells=geo.CLAY_CELLS, n_fine_triangles=int(clay.sum()),
                      x=[1.35, 1.65], y=[0.15, 0.35]),
            lens=dict(cell=list(geo.LENS_CELL), n_fine_triangles=int(lens.sum()),
                      vertices_xy=[xy(mesh, v) for v in mesh.tris[np.where(lens)[0][0]]])),
        variants={})
    # non-alignment of the feature edges with the coarse mesh
    edges = dict(wall_left=0.95, wall_right=1.05, wall_bottom=0.45, clay_left=1.35,
                 clay_right=1.65, clay_bottom=0.15, clay_top=0.35)
    out["feature_edges_on_coarse_lines"] = {k: bool(abs(v / mesh.H - round(v / mesh.H)) < 1e-12)
                                            for k, v in edges.items()}

    for name, with_lens in (("main", True), ("control_no_lens", False)):
        high = geo.high_set(mesh, with_lens)
        c = counts(mesh, high)
        Zxy = [xy(mesh, z) for z in c["Z"]]
        comps = []
        for fc in c["fine_components"]:
            fc = dict(fc)
            if fc["n_triangles"] <= 4:
                fc["vertices_xy"] = sorted(xy(mesh, v) for v in
                                           set(mesh.tris[fc["triangles"]].ravel().tolist()))
            del fc["triangles"]
            comps.append(fc)
        v = dict(n_high_triangles=int(high.sum()), nZ=c["nZ"], n_f=c["n_f"], n_c=c["n_c"],
                 d=c["d"], dimX=c["dimX"], dimY=c["dimY"], n_type0=c["n_type0"],
                 Z_node_ids=c["Z"], Z_xy=Zxy, fine_components=comps,
                 coarse_components=c["coarse_components"],
                 n_coarse_high_triangles=c["n_coarse_high_triangles"],
                 n_free_detail_not_in_high=c["n_free_detail_not_in_high"],
                 predicted_nullity_Gww=c["predicted_nullity_Gww"])
        if with_lens:
            # verify the lens is genuinely type-0
            lt = int(np.where(lens)[0][0])
            lv = [int(u) for u in mesh.tris[lt]]
            others = set(mesh.tris[high & ~lens].ravel().tolist())
            lens_comp = [fc for fc in c["fine_components"] if lt in fc["triangles"]]
            v["lens_check"] = dict(
                vertices_are_coarse=[bool(mesh.coarse[u]) for u in lv],
                vertices_on_gamma_D=[bool(mesh.dir[u]) for u in lv],
                vertices_shared_with_other_high_triangles=[u in others for u in lv],
                own_component_n_triangles=lens_comp[0]["n_triangles"],
                own_component_kind=lens_comp[0]["kind"],
                coarse_triangle_of_lens_xy=[xy(mesh, u) for u in
                                            mesh.coarse_tri_vertices(mesh.ctri[lt])],
                lens_coarse_triangle_vertices_in_Z=[u in set(c["Z"]) for u in
                                                    mesh.coarse_tri_vertices(mesh.ctri[lt])])
            ok = (not any(v["lens_check"]["vertices_are_coarse"]) and
                  not any(v["lens_check"]["vertices_on_gamma_D"]) and
                  not any(v["lens_check"]["vertices_shared_with_other_high_triangles"]) and
                  lens_comp[0]["n_triangles"] == 1 and lens_comp[0]["kind"] == "type0")
            v["lens_check"]["is_type0"] = bool(ok)
            assert ok
        out["variants"][name] = v
    m, k = out["variants"]["main"], out["variants"]["control_no_lens"]
    out["control_counts_equal_main"] = all(m[q] == k[q] for q in ("nZ", "n_f", "n_c", "d", "dimX", "dimY"))
    with open(os.path.join(HERE, 'counts.json'), 'w') as f:
        json.dump(out, f, indent=1)
    for name, v in out["variants"].items():
        print(f"{name}: |Z|={v['nZ']} n_f={v['n_f']} n_c={v['n_c']} d={v['d']} "
              f"dimX={v['dimX']} dimY={v['dimY']} type0={v['n_type0']}")
        print("   Z:", v["Z_xy"])
        print("   fine comps:", [(fc['kind'], fc['n_triangles']) for fc in v['fine_components']])
        print("   coarse comps:", v["coarse_components"])
    print("lens check:", out["variants"]["main"]["lens_check"])
    print("edges on coarse lines:", out["feature_edges_on_coarse_lines"])
    print("mesh:", out["mesh"])


if __name__ == '__main__':
    main()
