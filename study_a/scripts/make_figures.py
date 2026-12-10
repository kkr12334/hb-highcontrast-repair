"""Figures for Paper 2, each computed from stored records (no new numerical runs).
Usage: python3 -I make_figures.py <L1_CHECK json> <IR1_SPECTRA_KR1 json> <C archives dir> <T01 dir> <outdir>"""
import json, glob, sys, os, statistics as st
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
L1P, IRP, CDIR, TDIR, OUT = sys.argv[1:6]
COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']          # validated categorical order (dataviz reference palette)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 1.6, 'pdf.fonttype': 42})
log = {}
# ---- Figure 1: exactly d eigenvalues approach 1 at rate 1/C; lambda_{d+1} stays bounded (L1 sweep records)
L = json.load(open(L1P))['rows']
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
for ax, (fam, seed) in zip(axs, [('channels', 40001), ('barriers', 40002)]):
    dd = []
    for i, pair in enumerate([1, 2]):
        rr = sorted([r for r in L if r['family'] == fam and r['seed'] == seed and r['pair'] == pair],
                    key=lambda r: r['contrast'] if fam == 'channels' else 1 / r['contrast'])
        C = np.array([r['contrast'] if fam == 'channels' else 1 / r['contrast'] for r in rr])
        gd = np.array([1 - r['lam_d'] for r in rr]); g1 = np.array([1 - r['lam_d_plus_1'] for r in rr]); d = rr[0]['d']
        ax.loglog(C, gd, '-o', color=COL[2 * i], ms=4, label=f'pair {pair}: $1-\\lambda_d$'); dd.append(d)
        ax.loglog(C, g1, '--s', color=COL[2 * i + 1], ms=4, label=f'pair {pair}: $1-\\lambda_{{d+1}}$')
        log[f'fig1_{fam}_pair{pair}'] = dict(C=C.tolist(), one_minus_lam_d=gd.tolist(), one_minus_lam_d1=g1.tolist(), d=d)
    ax.loglog([10, 1e6], [2e-1, 2e-6], ':', color=INK2, lw=1); ax.text(3e4, 1.2e-4, 'slope $-1$', color=INK2, fontsize=8)
    ax.set_title(f'{fam} (mask {seed})', fontsize=9, color=INK); ax.set_xlabel('contrast $C$')
    ax.text(0.97, 0.95, f'$d={dd[0]}$ (pair 1), $d={dd[1]}$ (pair 2)', transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color=INK)
axs[0].set_ylabel('distance from 1')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, fontsize=7.5)
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(os.path.join(OUT, 'fig_count.pdf')); plt.close(fig)
# ---- Figure 2: island mask 44006 pair 2: fixed-radius patch vs island mode vs implicit Chebyshev (IR-1 records)
S = json.load(open(IRP))['rows']
rr = sorted([r for r in S if r['seed'] == 44006 and r['pair'] == 2], key=lambda r: r['C'])
C = [r['C'] for r in rr]; v = lambda r, k: r['v'][k]['gamma2']
sched = {100.0: 16, 1e4: 24, 1e6: 32, 1e8: 48}
series = [('standard HB split', [v(r, 'HB') for r in rr], '-o'),
          ('radius-2 patch correction', [v(r, 'LOD2-near') for r in rr], '-s'),
          ('implicit Chebyshev, fixed $k=16$', [v(r, 'IR-CHEB-G-16') for r in rr], '--^'),
          ('implicit Chebyshev, $k=16/24/32/48$', [v(r, f'IR-CHEB-G-{sched[r["C"]]}') for r in rr], '-D')]
fig, ax = plt.subplots(figsize=(4.6, 3.3))
for i, (lab, y, sty) in enumerate(series):
    ax.semilogx(C, y, sty, color=COL[i], ms=4, label=lab); log[f'fig2_{lab}'] = dict(C=C, gamma2=y)
ax.axhline(0.8, color=INK2, lw=0.8, ls=':'); ax.text(1.3e2, 0.82, 'gate 0.8', color=INK2, fontsize=8)
ax.set_xlabel('contrast $C$'); ax.set_ylabel(r'$\tilde\gamma^2$ (dense estimate)'); ax.set_ylim(-0.03, 1.05)
ax.set_title('barrier mask 44006, pair 2 (four coarse-visible islands)', fontsize=9, color=INK)
ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_island.pdf')); plt.close(fig)
# ---- Figure 3: certified upper bounds, all 1,440 primary cases (confirmation archives)
rows = []
for f in sorted(glob.glob(CDIR + '/C*/CONFIRM_OUT_C*/CONFIRM_C_C*.jsonl')):
    rows += [json.loads(l) for l in open(f) if l.strip()]
assert len(rows) == 1440
man = json.load(open(TDIR + '/CONFIRM_OUT_T01/CONFIRM_MANIFEST_confirmation.json'))
strat = {(m['family'], m['seed']): m['stratum'] for m in man['selected']}
SO = ['I0', 'I+', 'A']; rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(6.0, 2.8))
for si, s in enumerate(SO):
    for p in (1, 2, 3, 4):
        y = [r['certified_upper'] for r in rows if r['pair'] == p and strat[(r['family'], r['seed'])] == s]
        top = np.array([r['C'] == 1e8 for r in rows if r['pair'] == p and strat[(r['family'], r['seed'])] == s])
        x = p + (si - 1) * 0.25 + rng.uniform(-0.08, 0.08, len(y)); y = np.array(y)
        ax.semilogy(x[~top], y[~top], 'o', ms=2.2, color=COL[si], alpha=0.7, label=f'stratum {s}' if p == 1 else None)
        ax.semilogy(x[top], y[top], 'o', ms=2.6, mfc='none', mew=0.6, color=COL[si], alpha=0.8,
                    label=('$C=10^8$ (open markers)' if (p == 1 and si == 2) else None))
        log[f'fig3_{s}_pair{p}_C1e8'] = dict(n=int(top.sum()), max=float(y[top].max()), median=float(np.median(y[top])))
        y = y.tolist()
        log[f'fig3_{s}_pair{p}'] = dict(n=len(y), max=max(y), median=st.median(y))
ax.axhline(0.8, color=INK2, lw=0.8, ls=':'); ax.text(0.62, 0.95, 'gate 0.8', color=INK2, fontsize=8)
ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(['pair 1', 'pair 2', 'pair 3', 'pair 4 (R0)'])
ax.set_ylabel(r'certified bound on $\tilde\gamma^2$'); ax.legend(fontsize=7, loc='lower right', markerscale=2)
ax.set_title('all 1,440 primary cases; each point one (mask, pair, contrast)', fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_certified.pdf')); plt.close(fig)
# ---- Figure 4: one-field cost ratio, all 1,440 timed cases (T01 ledger)
T = [json.loads(l) for l in open(TDIR + '/CONFIRM_OUT_T01/CONFIRM_T_T01.jsonl')]; T = [r for r in T if r['family'] != 'const']
assert len(T) == 1440
fig, ax = plt.subplots(figsize=(6.0, 2.6))
for si, s in enumerate(SO):
    for p in (1, 2, 3, 4):
        y = [r['ratio_k1'] for r in T if r['pair'] == p and strat[(r['family'], r['seed'])] == s]
        x = p + (si - 1) * 0.25 + rng.uniform(-0.08, 0.08, len(y))
        ax.plot(x, y, 'o', ms=2.2, color=COL[si], alpha=0.7, label=f'stratum {s}' if p == 1 else None)
        ax.plot([p + (si - 1) * 0.25 - 0.1, p + (si - 1) * 0.25 + 0.1], [st.median(y)] * 2, color=INK, lw=1.4)
        log[f'fig4_{s}_pair{p}'] = dict(n=len(y), median=st.median(y))
ax.axhline(1.0, color=INK2, lw=0.8, ls=':')
ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(['pair 1', 'pair 2', 'pair 3', 'pair 4 (R0)'])
ax.set_ylabel('one-field ratio'); ax.legend(fontsize=7, loc='upper left', markerscale=2)
ax.set_title('setup + one analysis/synthesis, relative to an accuracy-matched GMG solve (bars: medians)', fontsize=8.5, color=INK)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'fig_cost.pdf')); plt.close(fig)
json.dump(log, open(os.path.join(OUT, 'FIGURE_DATA_2026-11-05.json'), 'w'), indent=1)
print('figures written; key values:')
for k in ['fig3_I0_pair4', 'fig3_A_pair3', 'fig4_A_pair3']: print(k, log[k])
