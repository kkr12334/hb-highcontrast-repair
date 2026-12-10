"""Level-0 mesh of the perforated unit square used in Paper 2 (Figure: domain), from coarse_meshes.perforated_square(n=9).
Usage: python3 -I make_domain_figure.py <dir containing coarse_meshes.py> <outdir>
Writes fig_domain.pdf, fig_domain.png and DOMAIN_DATA.json (node, element and free-node counts on levels 0-5)."""
import sys, os, json
from collections import Counter
sys.path.insert(0, sys.argv[1]); OUT = sys.argv[2]
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from coarse_meshes import perforated_square, mesh_quality
P, E = perforated_square(n=9)
ed = Counter()
for t in E:
    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): ed[tuple(sorted((int(a), int(b))))] += 1
bed = [e for e, c in ed.items() if c == 1]; bnodes = {i for e in bed for i in e}
V, Ed, F, B = len(P), len(ed), len(E), len(bed)
free = {0: V - len(bnodes)}
for L in range(1, 6):                       # red refinement: new node per edge, 4 children per triangle
    V, Ed, F, B = V + Ed, 2 * Ed + 3 * F, 4 * F, 2 * B
    free[L] = V - B                         # closed polygonal boundary: boundary nodes = boundary edges
nq = mesh_quality(P, E)
data = dict(level0_nodes=len(P), level0_elements=len(E), level0_boundary_nodes=len(bnodes), min_angle_deg=nq[2], free_nodes=free,
            holes=[[0.30, 0.32, 0.12], [0.68, 0.62, 0.15], [0.30, 0.72, 0.10]], generator='perforated_square(n=9, jitter=0.25, seed=0, min_angle_deg=15)')
json.dump(data, open(os.path.join(OUT, 'DOMAIN_DATA.json'), 'w'), indent=1)
fig, ax = plt.subplots(figsize=(2.9, 2.9))
ax.triplot(P[:, 0], P[:, 1], E, color='#52514e', lw=0.6)
for a, b in bed: ax.plot(P[[a, b], 0], P[[a, b], 1], color='#0b0b0b', lw=1.6)
ax.plot(P[sorted(bnodes), 0], P[sorted(bnodes), 1], 'o', ms=2.2, color='#0b0b0b')
fr = [i for i in range(len(P)) if i not in bnodes]
ax.plot(P[fr, 0], P[fr, 1], 'o', ms=3, mfc='white', mec='#2a78d6', mew=1.0)
ax.set_aspect('equal'); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.axis('off')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_domain.pdf')); fig.savefig(os.path.join(OUT, 'fig_domain.png'), dpi=150)
print(json.dumps(data))
