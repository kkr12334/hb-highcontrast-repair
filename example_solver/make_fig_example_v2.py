"""Figure fig_example_v2.pdf from example_channel.json and example_jstar.json (adds J_*; no computation here)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'example_channel.json')))
ACC = '#d95926'          # single accent colour: the straddle defect (Z and its d modes)
GREY = '0.55'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
})

N = R['geometry']['N']; M = 2 * N
d = R['counts_own']['d']
sw = R['sweep']
C = np.array([r['C'] for r in sw])
MU = np.array([r['mu'] for r in sw])            # mu_k = 1 - lambda_k, increasing in k

fig = plt.figure(figsize=(6.5, 2.15))
PANEL = []
gs = fig.add_gridspec(1, 3, width_ratios=[0.78, 1, 1], wspace=0.42, left=0.015, right=0.985, bottom=0.19, top=0.93)

# (a) mask and straddled nodes ------------------------------------------------------------------
ax = fig.add_subplot(gs[0])
segs = []
for k in range(M + 1):
    segs += [[(k / M, 0), (k / M, 1)], [(0, k / M), (1, k / M)]]
for i in range(M):
    for j in range(M):
        segs.append([(i / M, j / M), ((i + 1) / M, (j + 1) / M)])
ax.add_collection(LineCollection(segs, colors='0.86', linewidths=0.3, zorder=1))
ax.add_collection(PolyCollection(R['geometry']['high_triangles'], facecolors='0.62', edgecolors='0.62',
                                 linewidths=0.2, zorder=2))
segs = []
for k in range(N + 1):
    segs += [[(k / N, 0), (k / N, 1)], [(0, k / N), (1, k / N)]]
for i in range(N):
    for j in range(N):
        segs.append([(i / N, j / N), ((i + 1) / N, (j + 1) / N)])
ax.add_collection(LineCollection(segs, colors='0.25', linewidths=0.5, zorder=3))
Z = np.array(R['geometry']['Z_xy'])
ax.plot(Z[:, 0], Z[:, 1], 'o', ms=4.2, mfc=ACC, mec='white', mew=0.6, zorder=5, clip_on=False)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(True); s.set_linewidth(0.9); s.set_color('k')
ax.legend(handles=[Patch(facecolor='0.62', edgecolor='0.62', label=r'$\Omega_{\mathrm{hi}}$'),
                   Line2D([], [], ls='', marker='o', ms=4.2, mfc=ACC, mec='white', mew=0.6,
                          label=r'$Z$ ($|Z|=%d$)' % len(Z))],
          loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, handlelength=1.0,
          columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2)
PANEL.append((ax, '(a)'))

# (b) 1 - lambda_k(K) against C ---------------------------------------------------------------
ax = fig.add_subplot(gs[1])
K = MU.shape[1]
for k in range(K - 1, -1, -1):
    bad = k < d
    ax.loglog(C, MU[:, k], color=ACC if bad else 'k', lw=1.0 if bad else 0.9, zorder=3 if bad else 2)
g = np.array([1e2, 1e7])
ax.loglog(g, 0.3 / g, ls=(0, (4, 2.5)), color=GREY, lw=0.8, zorder=1)
ax.text(10 ** 4.3, 0.3 / 10 ** 4.3 * 0.12, 'slope $-1$', color='0.35', fontsize=7, ha='right', va='top')
# direct labels (the eight curves form near-degenerate pairs because the geometry is point-symmetric)
ax.text(10 ** 5.0, MU[20, 3] * 4.0, r'$k=1,\dots,%d$' % d, color=ACC, fontsize=7, ha='left', va='bottom')
ax.text(10 ** 7.9, MU[-1, d] * 1.6, r'$k=%d,%d$' % (d + 1, d + 2), color='k', fontsize=7, ha='right', va='bottom')
ax.set_xlim(1, 1e8); ax.set_ylim(1e-9, 2)
ax.set_xticks([1, 1e2, 1e4, 1e6, 1e8])
ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
ax.set_xlabel(r'$C$', labelpad=1)
ax.set_ylabel(r'$1-\lambda_k(K)$', labelpad=1)
ax.minorticks_off()
PANEL.append((ax, '(b)'))

# (c) gamma~^2_C for the three maps -----------------------------------------------------------
ax = fig.add_subplot(gs[2])
gs_ = np.array([r['gamma2_std'] for r in sw]); gr = np.array([r['gamma2_JR'] for r in sw])
gh = np.array([r['gamma2_JH'] for r in sw])
ax.semilogx(C, gs_, color=ACC, lw=1.1, label=r'standard, $P$')
ax.semilogx(C, gr, color=GREY, lw=1.1, ls=(0, (4, 2)), label=r'explicit repair, $J_{\mathrm{R}}$')
ax.semilogx(C, gh, color='k', lw=1.1, label=r'component-harmonic, $J_{\mathrm{H}}$')
RS = json.load(open(os.path.join(HERE, 'example_jstar.json')))['sweep']
assert np.allclose([r['C'] for r in RS], C)
ax.semilogx(C, [r['gamma2_Jstar'] for r in RS], color='k', lw=1.1, ls=(0, (1, 1.5)), label=r'optimal member, $J_{*}$')
ax.set_xlim(1, 1e8); ax.set_ylim(0.0, 1.02)
ax.set_xticks([1, 1e2, 1e4, 1e6, 1e8]); ax.minorticks_off()
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel(r'$C$', labelpad=1)
ax.set_ylabel(r'$\tilde\gamma^{2}_{C}$', labelpad=2)
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.25), frameon=False, handlelength=2.0, borderaxespad=0.1,
          labelspacing=0.25)
PANEL.append((ax, '(c)'))

fig.canvas.draw()
for ax_, lab in PANEL:                          # panel letters on one baseline, at each axes' left edge
    bb = ax_.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(max(bb.x0, 0.0), 0.965, lab, ha='left', va='top', fontsize=8)
fig.savefig(os.path.join(HERE, 'fig_example_v2.pdf'))
fig.savefig(os.path.join(HERE, 'fig_example_v2_preview.png'), dpi=300)
print('written fig_example_v2.pdf')
