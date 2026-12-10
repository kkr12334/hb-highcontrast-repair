"""Step 5: Figure 4 (fig_spe10.pdf) and the summary table (SUMMARY.json, table_spe10.tex) from the stored records
PREDICTION.json, SPECTRUM.json, CONSTANTS.json and CERTIFICATE.jsonl. Only the mesh drawing is rebuilt (from the
data file and spe10lib). Usage: python 05_figure.py
Restyled after the runs (7 Dec 2026): fonts, colours and line styles of Figure 1 of the paper, and four decimals
in the table; no number changed (see DEVIATIONS.md).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import spe10_setup as U
import spe10lib as S

HERE = U.HERE
# Same settings as Figure 1 (numerics_2026-12-01/example_solver/make_fig_example_v2.py): STIX text and mathematics,
# which match the STIX Two body font of the paper and extract as Unicode.
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.formatter.use_mathtext': True})

# Colours of Figure 1: Omega_hi grey on a white low region, one accent colour for the straddle defect (Z, the d modes
# and the standard split), black for J_H and J_*.
ACC = '#d95926'
C_SAND = '0.62'         # Omega_hi, as in Figure 1
C_SHALE = 'white'       # Omega_lo
C_ISL = '#2a78d6'       # floating coarse-visible island, highlighted
C_Z = ACC
C_TEND = ACC            # k <= d
C_BOUND = 'k'           # k = d+1, ..., d+3
C_JH = 'k'
C_STD = ACC
C_JS = 'k'
C_MESH = '0.72'
C_FINE = '0.80'


def pyx(xy):
    """Plot coordinates: y (along the channels) horizontal, x vertical."""
    return np.stack([xy[..., 1], xy[..., 0]], -1)


def draw(ax, m, high, Z, island_tris, zoom=None):
    xy = m.xy.astype(float)
    ax.add_patch(plt.Rectangle((0, 0), DY_TOT, DX_TOT, facecolor=C_SHALE, edgecolor='none', zorder=0))
    ax.add_collection(PolyCollection(pyx(xy[m.tris[high]]), facecolors=C_SAND, edgecolors=C_SAND,
                                     linewidths=0.15, zorder=1))
    if len(island_tris):
        ax.add_collection(PolyCollection(pyx(xy[m.tris[island_tris]]), facecolors=C_ISL, edgecolors=C_ISL,
                                         linewidths=0.2, zorder=1.5))
    if zoom is not None:   # fine mesh
        (y0, y1), (x0, x1) = zoom
        sel = [t for t in range(len(m.tris)) if (xy[m.tris[t], 1].min() < y1 and xy[m.tris[t], 1].max() > y0 and
                                                  xy[m.tris[t], 0].min() < x1 and xy[m.tris[t], 0].max() > x0)]
        fs = []
        for t in sel:
            T = pyx(xy[m.tris[t]])
            fs += [[T[0], T[1]], [T[1], T[2]], [T[2], T[0]]]
        ax.add_collection(LineCollection(fs, colors=C_FINE, linewidths=0.35, zorder=2))
    segs = []
    HXc, HYc = 2 * S.DX, 2 * S.DY
    for I in range(m.Nx + 1):
        segs.append([(0, I * HXc), (DY_TOT, I * HXc)])
    for J in range(m.Ny + 1):
        segs.append([(J * HYc, 0), (J * HYc, DX_TOT)])
    for I in range(m.Nx):
        for J in range(m.Ny):
            segs.append([(J * HYc, I * HXc), ((J + 1) * HYc, (I + 1) * HXc)])
    ax.add_collection(LineCollection(segs, colors='#3d3d3a' if zoom else C_MESH,
                                     linewidths=0.6 if zoom else 0.12, zorder=2.5))
    if zoom is not None:
        cn = np.where(m.coarse)[0]
        P = pyx(xy[cn])
        ax.scatter(P[:, 0], P[:, 1], s=6, c='#3d3d3a', zorder=4, linewidths=0)
    PZ = pyx(xy[Z])
    ax.scatter(PZ[:, 0], PZ[:, 1], s=22 if zoom else 2.2, c=C_Z, edgecolors='white' if zoom else 'none',
               linewidths=0.6 if zoom else 0, zorder=5, clip_on=True)


def pick_island(m, high):
    """A floating coarse-visible fine component for the inset: the smallest one with at least two cells, ties by
    position (deterministic). Returns its triangles and a zoom window around it."""
    ht = np.nonzero(high)[0]
    flab, nfc = S._components(m.n, m.tris[high])
    best = None
    for k in range(nfc):
        tk = ht[flab == k]; vs = np.unique(m.tris[tk].ravel())
        if m.dir[vs].any() or not (m.coarse[vs] & m.free[vs]).any() or len(tk) < 4:
            continue
        key = (len(tk), float(m.xy[vs, 1].mean()))
        if best is None or key < best[0]:
            best = (key, tk, vs)
    _, tk, vs = best
    xc, yc = m.xy[vs, 0].mean(), m.xy[vs, 1].mean()
    hy, hx = 150.0, 100.0
    y0 = float(np.clip(yc - hy, 0, DY_TOT - 2 * hy)); x0 = float(np.clip(xc - hx, 0, DX_TOT - 2 * hx))
    return tk, ((y0, y0 + 2 * hy), (x0, x0 + 2 * hx))


def main():
    pred = U.prediction()
    spec = json.load(open(os.path.join(HERE, 'SPECTRUM.json')))
    cons = json.load(open(os.path.join(HERE, 'CONSTANTS.json')))
    cert = {}
    for line in open(os.path.join(HERE, 'CERTIFICATE.jsonl')):
        if line.strip():
            r = json.loads(line); cert[r['placement']] = r          # last row per placement wins
    Kx, _ = S.load_perm(U.DATA)
    m = S.Mesh()
    high = S.high_triangles(m, S.window(Kx, pred['layer'], 'A'), pred['threshold_mD'])
    cA = pred['A']; Z = np.array(cA['Z'])
    isl, zoom = pick_island(m, high)

    fig = plt.figure(figsize=(6.5, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1.0], hspace=0.34, wspace=0.30,
                          left=0.095, right=0.985, top=0.905, bottom=0.075)
    ax = fig.add_subplot(gs[0, :])
    draw(ax, m, high, Z, isl)
    for yy in (0, DY_TOT):
        ax.plot([yy, yy], [0, DX_TOT], color='k', lw=3.2, solid_capstyle='butt', zorder=6, clip_on=False)
    ax.set_xlim(0, DY_TOT); ax.set_ylim(0, DX_TOT); ax.set_aspect('equal')
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    ax.set_xticks(np.arange(0, DY_TOT + 1, 200)); ax.set_yticks(np.arange(0, DX_TOT + 1, 200))
    ax.set_xlabel('$y$ (ft)', labelpad=1); ax.set_ylabel('$x$ (ft)', labelpad=1)
    axi = ax.inset_axes([0.015, 0.03, 0.36, 0.40])
    draw(axi, m, high, Z, isl, zoom=zoom)
    axi.set_xlim(*zoom[0]); axi.set_ylim(*zoom[1]); axi.set_aspect('equal')
    axi.set_xticks([]); axi.set_yticks([])
    for s in axi.spines.values():
        s.set_visible(True); s.set_linewidth(0.6)
    ax.indicate_inset_zoom(axi, edgecolor='k', linewidth=0.5, alpha=0.9)
    handles = [Line2D([0], [0], color='k', lw=3.2, label=r'$\Gamma_D$ (prescribed pressure)'),
               Patch(facecolor=C_SAND, edgecolor='#999', lw=0.4, label=r'$\Omega_{\mathrm{hi}}$ (sand, $K_x\geq%g$ mD)' % pred['threshold_mD']),
               Patch(facecolor=C_SHALE, edgecolor='#999', lw=0.4, label=r'$\Omega_{\mathrm{lo}}$ (shale)'),
               Patch(facecolor=C_ISL, edgecolor=C_ISL, label='floating island (inset)'),
               Line2D([0], [0], marker='o', ls='none', ms=4, mfc=C_Z, mec='white', mew=0.5,
                      label=f'$Z$ ($|Z|={cA["nZ"]}$)'),
               Line2D([0], [0], color=C_MESH, lw=0.8, label='coarse mesh')]
    ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(1.0, 1.005), ncol=3,
              frameon=False, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    ax.text(-0.06, 1.02, '(a)', transform=ax.transAxes, fontsize=8, va='bottom')

    # (b) 1 - lambda_k against C, Placement A
    sA, sB = spec['placements']['A'], spec['placements']['B']
    d = sA['d']
    C = np.array([r['C'] for r in sA['rows']]); MU = np.array([r['mu'] for r in sA['rows']])
    axb = fig.add_subplot(gs[1, 0])
    for k in range(d):
        axb.loglog(C, MU[:, k], color=C_TEND, lw=0.35, alpha=0.30)
    for k in range(d, d + 3):
        axb.loglog(C, MU[:, k], color=C_BOUND, lw=1.0)
    axb.loglog([1e4, 1e8], [3e-3, 3e-7], color='0.35', lw=0.9, ls=(0, (4, 2.5)))
    axb.text(2.2e6, 4e-5, r'slope $-1$', fontsize=7, color='0.35')
    axb.axhline(1e-3, color='0.6', lw=0.5, ls=(0, (2, 2)))
    axb.set_xlabel('contrast $C$', labelpad=1); axb.set_ylabel(r'$1-\lambda_k$', labelpad=1)
    axb.legend(handles=[Line2D([0], [0], color=C_TEND, lw=1, label=f'$k\\leq d={d}$'),
                        Line2D([0], [0], color=C_BOUND, lw=1, label=f'$k=d+1,\\dots,d+3$')],
               loc='lower left', frameon=False, handlelength=1.4)
    axb.text(0.97, 0.96, f'B: $d={sB["d"]}$, confirmed', transform=axb.transAxes, ha='right', va='top', fontsize=7)
    axb.set_xticks([1, 1e2, 1e4, 1e6, 1e8])
    axb.text(-0.20, 1.02, '(b)', transform=axb.transAxes, fontsize=8, va='bottom')

    # (c) constants
    axc = fig.add_subplot(gs[1, 1])
    for p, ls in (('A', '-'), ('B', '--')):
        rows = cons['placements'][p]['rows']
        Cg = [r['C'] for r in rows]
        axc.semilogx(Cg, [r['gamma2_P'] for r in rows], color=C_STD, lw=1.0, ls=ls)
        axc.semilogx(Cg, [r['gt2_JH'] for r in rows], color=C_JH, lw=1.0, ls=ls)
        js = [(r['C'], r['gt2_Jstar']) for r in rows if 'gt2_Jstar' in r]
        axc.semilogx([a for a, _ in js], [b for _, b in js], ls='none', marker='o' if p == 'A' else 's', ms=3,
                     mfc='none' if p == 'B' else C_JS, mec=C_JS, mew=0.8, clip_on=False, zorder=5)
    thA = cert['A']['theta_exact']
    axc.axhline(thA, color='0.35', lw=0.6, ls=':')
    axc.text(3e7, thA + 0.015, r'certified, all $C\geq1$ (A)', fontsize=6.5, ha='right', va='bottom')
    axc.set_ylim(0, 1.02); axc.set_xticks([1, 1e2, 1e4, 1e6, 1e8])
    axc.set_xlabel('contrast $C$', labelpad=1); axc.set_ylabel('squared CBS constant', labelpad=1)
    axc.legend(handles=[Line2D([0], [0], color=C_STD, lw=1, label=r'standard split, $\gamma^2_C$'),
                        Line2D([0], [0], color=C_JH, lw=1, label=r'$\tilde\gamma^2_C(J_{\mathrm{H}})$'),
                        Line2D([0], [0], ls='none', marker='o', ms=3, mfc=C_JS, mec=C_JS,
                               label=r'$\tilde\gamma^2_C(J_*)$ at $C=1,10^8$'),
                        Line2D([0], [0], color='#555', lw=1, ls='--', label='Placement B')],
               loc='lower center', bbox_to_anchor=(0.56, 0.03), frameon=False, handlelength=1.6, borderaxespad=0.3)
    axc.text(-0.20, 1.02, '(c)', transform=axc.transAxes, fontsize=8, va='bottom')
    fig.savefig(os.path.join(HERE, 'fig_spe10.pdf'))
    fig.savefig(os.path.join(HERE, 'fig_spe10_preview.png'), dpi=200)

    # summary table
    summ = dict(layer=pred['layer'], threshold_mD=pred['threshold_mD'], island_triangles=[int(t) for t in isl],
                zoom_window_ft=dict(y=list(zoom[0]), x=list(zoom[1])), rows={})
    for p in ('A', 'B'):
        rows = cons['placements'][p]['rows']; pp = pred[p]
        summ['rows'][p] = dict(nZ=pp['nZ'], n_f=pp['n_f'], n_c=pp['n_c'], d=pp['d'], n_type0=pp['n_type0'],
                               gt2_1=rows[0]['gt2_JH'], gt2_1e8=rows[-1]['gt2_JH'],
                               gamma2_1=rows[0]['gamma2_P'], gamma2_1e8=rows[-1]['gamma2_P'],
                               theta_exact=cert[p]['theta_exact'], theta_stored=cert[p]['certified_stored'],
                               eta=cert[p]['eta'], rho=cert[p]['rho'], J_nnz=cert[p]['J_nnz'],
                               cert_seconds=cert[p]['seconds'], status=cert[p]['status'])
    big = large_rows()
    if big:
        summ['large'] = big
    json.dump(summ, open(os.path.join(HERE, 'SUMMARY.json'), 'w'), indent=1)
    up4 = lambda x: f'{np.ceil(x * 1e4) / 1e4:.4f}'                        # noqa: E731  (bounds rounded up)
    dn4 = lambda x: f'{np.floor(x * 1e4) / 1e4:.4f}'                       # noqa: E731  (estimates truncated)
    thou = lambda n: f'{n:,}'.replace(',', '{,}')                          # noqa: E731
    lines = [r'\begin{tabular}{lrrrrrrccc}', r'\toprule',
             r'placement & fine unknowns & $|Z|$ & $n_f$ & $n_c$ & $d$ & $n_{\mathrm{type\text{-}0}}$ & '
             r'$\gt^2_1(\JH)$ & $\gt^2_{10^8}(\JH)$ & certified, all $C\ge1$ \\', r'\midrule']
    for p in ('A', 'B'):
        r = summ['rows'][p]
        lines.append(f'{p} & ${thou((58 + 1) * (218 - 1))}$ & {r["nZ"]} & {r["n_f"]} & {r["n_c"]} & {r["d"]} & {r["n_type0"]} & '
                     f'{dn4(r["gt2_1"])} & {dn4(r["gt2_1e8"])} & {up4(r["theta_exact"])} \\\\')
    for p in ('A', 'B'):                                   # refined 9x9: Lanczos estimates, no certificate
        r = big.get(f'r9{p}') if big else None
        if r is None:
            continue
        g8 = dn4(r['gt2_1e8']) if r.get('gt2_1e8') is not None else '--'
        lines.append(f'{p}, $9\\times9$ & ${thou(r["n_fine_free"])}$ & ${thou(r["nZ"])}$ & {r["n_f"]} & {r["n_c"]} & '
                     f'${thou(r["d"])}$ & {r["n_type0"]} & {dn4(r["gt2_1"])} & {g8} & -- \\\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(HERE, 'table_spe10.tex'), 'w').write('\n'.join(lines) + '\n')
    print(json.dumps(summ['rows'], indent=1))


def large_rows():
    """Counts (PREDICTION_LARGE.json) and Lanczos estimates (LARGE.jsonl, last row per r, placement, C) of the refined
    meshes, if those records exist."""
    pj, lj = os.path.join(HERE, 'PREDICTION_LARGE.json'), os.path.join(HERE, 'LARGE.jsonl')
    if not (os.path.exists(pj) and os.path.exists(lj)):
        return {}
    cases = json.load(open(pj))['cases']; est = {}
    for line in open(lj):
        if line.strip():
            q = json.loads(line); est[(q['r'], q['placement'], q['C'])] = q
    out = {}
    for key, c in cases.items():
        r, p = c['r'], c['placement']
        e1, e8 = est.get((r, p, 1.0)), est.get((r, p, 1e8))
        if e1 is None:
            continue
        out[key] = dict(r=r, placement=p, n_fine_free=c['n_fine_free'], n_coarse_free=c['n_coarse_free'], nZ=c['nZ'],
                        n_f=c['n_f'], n_c=c['n_c'], d=c['d'], n_type0=c['n_type0'], largest_block=c['largest_block'],
                        gt2_1=e1['gt2'], gt2_1e8=e8['gt2'] if e8 else None, lanczos_s_1=e1['lanczos_s'],
                        ritz_residual_1=e1['ritz_residual_rel'], maxrss_GB=e1['maxrss_GB'])
    return out


DX_TOT, DY_TOT = S.DX * S.MX, S.DY * S.MY

if __name__ == '__main__':
    main()
