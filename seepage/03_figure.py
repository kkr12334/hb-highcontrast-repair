"""Step 3: fig_seepage.pdf from counts.json and spectrum.json (no new numbers are computed here,
except the mesh drawing, which is rebuilt from geometry.py).
Run from this folder:  python 03_figure.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import geometry as geo

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['CMU Serif', 'Computer Modern Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'cm', 'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4, 'pdf.fonttype': 42, 'axes.formatter.use_mathtext': True})

C_SOIL = '#f2e4c4'      # Omega_hi
C_LOW = '#8a8a86'       # Omega_lo
C_LENS = '#eda100'      # sand lens (part of Omega_hi), highlighted
C_Z = '#e34948'         # straddled nodes
C_TEND = '#2a78d6'      # k <= d
C_BOUND = '#eb6834'     # k > d
C_JH = '#6250d6'
C_STD = '#52514e'
C_MESH = '#b9b8b2'


def draw_section(ax, mesh, wall, clay, lens, Z, zoom=False):
    xy = mesh.xy
    ax.add_patch(plt.Rectangle((0, 0), geo.LX, geo.LY, facecolor=C_SOIL, edgecolor='none', zorder=0))
    low = wall | clay
    ax.add_collection(PolyCollection(xy[mesh.tris[low]], facecolors=C_LOW, edgecolors=C_LOW,
                                     linewidths=0.2, zorder=1))
    ax.add_collection(PolyCollection(xy[mesh.tris[lens]], facecolors=C_LENS, edgecolors='k',
                                     linewidths=0.5 if zoom else 0.3, zorder=3))
    segs = []
    if zoom:   # fine mesh
        fs = []
        for t in mesh.tris:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                fs.append([xy[t[a]], xy[t[b]]])
        ax.add_collection(LineCollection(fs, colors='white', linewidths=0.35, zorder=2, alpha=0.9))
    H = mesh.H
    for i in range(geo.NX + 1):
        segs.append([(i * H, 0), (i * H, geo.LY)])
    for j in range(geo.NY + 1):
        segs.append([(0, j * H), (geo.LX, j * H)])
    for i in range(geo.NX):
        for j in range(geo.NY):
            segs.append([(i * H, j * H), ((i + 1) * H, (j + 1) * H)])
    ax.add_collection(LineCollection(segs, colors='#3d3d3a' if zoom else C_MESH,
                                     linewidths=0.6 if zoom else 0.3, zorder=2))
    if zoom:
        cn = np.where(mesh.coarse)[0]
        ax.scatter(xy[cn, 0], xy[cn, 1], s=6, c='#3d3d3a', zorder=4, linewidths=0)
    ax.scatter(Z[:, 0], Z[:, 1], s=26 if zoom else 16, c=C_Z, edgecolors='white',
               linewidths=0.6, zorder=5, clip_on=zoom)  # main panel: top node sits on the frame


def main():
    counts = json.load(open(os.path.join(HERE, 'counts.json')))
    spec = json.load(open(os.path.join(HERE, 'spectrum.json')))
    cm, sm = counts['variants']['main'], spec['variants']['main']
    d = cm['d']
    assert sm['d_from_counts'] == d
    mesh = geo.build_mesh()
    wall, clay, lens = geo.masks(mesh)
    Z = np.array(cm['Z_xy'])

    fig = plt.figure(figsize=(6.5, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0], hspace=0.36, wspace=0.30,
                          left=0.075, right=0.985, top=0.885, bottom=0.07)
    # ---- (a) cross-section
    ax = fig.add_subplot(gs[0, :])
    draw_section(ax, mesh, wall, clay, lens, Z)
    for x0, x1 in ((0.0, 0.6), (1.4, 2.0)):
        ax.plot([x0, x1], [1, 1], color='k', lw=3.2, solid_capstyle='butt', zorder=6, clip_on=False)
    ax.set_xlim(0, geo.LX); ax.set_ylim(0, geo.LY)
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(0, 2.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel('$x$', labelpad=1); ax.set_ylabel('$y$', labelpad=1)
    ax.annotate('cutoff', xy=(1.05, 0.70), xytext=(1.17, 0.70), fontsize=7, va='center',
                arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
    ax.annotate('clay', xy=(1.65, 0.25), xytext=(1.76, 0.25), fontsize=7, va='center',
                arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
    # zoom inset on the clay and the lens
    axi = ax.inset_axes([0.04, 0.05, 0.52, 0.39], transform=ax.transData)
    draw_section(axi, mesh, wall, clay, lens, Z, zoom=True)
    axi.set_xlim(1.3, 1.7); axi.set_ylim(0.1, 0.4); axi.set_aspect('equal')
    axi.set_xticks([]); axi.set_yticks([])
    for s in axi.spines.values():
        s.set_linewidth(0.6)
    lc = np.array(counts['features']['lens']['vertices_xy']).mean(axis=0)
    axi.annotate('sand lens\n(type-0)', xy=(lc[0] + 0.004, lc[1] + 0.004), xytext=(1.305, 0.372),
                 fontsize=6.5, ha='left', va='center',
                 arrowprops=dict(arrowstyle='-', lw=0.5, color='k', shrinkA=0, shrinkB=1),
                 bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85), zorder=7)
    ax.indicate_inset_zoom(axi, edgecolor='k', linewidth=0.5, alpha=0.9)
    handles = [Line2D([0], [0], color='k', lw=3.2, label=r'$\Gamma_D$ (prescribed head)'),
               Patch(facecolor=C_SOIL, edgecolor='#999', lw=0.4, label=r'$\Omega_{\mathrm{hi}}$ (soil, lens)'),
               Patch(facecolor=C_LOW, edgecolor=C_LOW, label=r'$\Omega_{\mathrm{lo}}$ (cutoff, clay)'),
               Line2D([0], [0], marker='o', ls='none', ms=5, mfc=C_Z, mec='white', mew=0.6,
                      label=f'$Z$ ($|Z|={cm["nZ"]}$)'),
               Line2D([0], [0], color=C_MESH, lw=0.8, label='coarse mesh')]
    ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(1.0, 1.005), ncol=3,
              frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    ax.text(-0.06, 1.02, '(a)', transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')

    # ---- (b) 1 - lambda_k against C
    rows = sm['rows']
    C = np.array([r['C'] for r in rows])
    MU = np.array([r['mu_first'] for r in rows])    # columns k = 1..d+5
    axb = fig.add_subplot(gs[1, 0])
    for k in range(d + 3):
        tend = k < d
        axb.loglog(C, MU[:, k], color=C_TEND if tend else C_BOUND, lw=0.9 if tend else 1.2,
                   zorder=3 if tend else 4)
    ref = 0.5 * 10.0 / C
    m = C >= 10
    axb.loglog(C[m], ref[m] * 4, color='k', lw=0.6, ls='--', zorder=2)
    axb.text(3e5, 4 * 0.5 * 10 / 3e5 * 2.2, r'$\propto C^{-1}$', fontsize=7, rotation=0)
    axb.axhline(1e-3, color='#888', lw=0.5, ls=':', zorder=1)
    axb.text(1.6e6, 1.5e-3, 'threshold $10^{-3}$', fontsize=6.5, color='#52514e', ha='center', va='bottom')
    axb.set_xlim(1, 1e8); axb.set_ylim(1e-9, 2)
    axb.set_xticks(10.0 ** np.arange(0, 9, 2)); axb.set_yticks(10.0 ** np.arange(-8, 1, 2))
    axb.set_xlabel('contrast $C$', labelpad=1); axb.set_ylabel(r'$1-\lambda_k$', labelpad=1)
    axb.grid(True, which='major', color='#e6e5e0', lw=0.5, zorder=0)
    axb.legend(handles=[Line2D([0], [0], color=C_TEND, lw=0.9, label=f'$k=1,\\dots,{d}$ ($=d$)'),
                        Line2D([0], [0], color=C_BOUND, lw=1.2, label=f'$k={d+1},\\dots,{d+3}$')],
               loc='lower left', frameon=True, framealpha=0.95, edgecolor='none', borderpad=0.3)
    axb.text(-0.17, 1.03, '(b)', transform=axb.transAxes, fontsize=9, fontweight='bold', va='bottom')

    # ---- (c) gamma^2 of the standard split and gt^2 of J_H
    axc = fig.add_subplot(gs[1, 1])
    g_std = np.array([r['gamma2_standard'] for r in rows])
    g_jh = np.array([r['gt2_JH'] for r in rows])
    axc.semilogx(C, g_std, color=C_STD, lw=1.2, marker='o', ms=2.2, label=r'standard split, $\gamma^2_C$')
    axc.semilogx(C, g_jh, color=C_JH, lw=1.2, marker='s', ms=2.2,
                 label=r'$J_{\mathrm{H}}$, $\tilde\gamma^2_C(J_{\mathrm{H}})$')
    axc.set_xlim(1, 1e8); axc.set_ylim(0, 1.02)
    axc.set_xticks(10.0 ** np.arange(0, 9, 2))
    axc.set_xlabel('contrast $C$', labelpad=1); axc.set_ylabel('squared CBS constant', labelpad=1)
    axc.grid(True, which='major', color='#e6e5e0', lw=0.5, zorder=0)
    axc.legend(loc='center right', frameon=True, framealpha=0.95, edgecolor='none', borderpad=0.3)
    axc.text(-0.17, 1.03, '(c)', transform=axc.transAxes, fontsize=9, fontweight='bold', va='bottom')

    fig.savefig(os.path.join(HERE, 'fig_seepage.pdf'))
    fig.savefig(os.path.join(HERE, 'fig_seepage_preview.png'), dpi=220)
    print('written fig_seepage.pdf and fig_seepage_preview.png')


if __name__ == '__main__':
    main()
