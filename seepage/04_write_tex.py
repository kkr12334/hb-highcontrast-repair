r"""Step 4: write sec_seepage_draft.tex; every number is read from counts.json / spectrum.json.
Uses the macros of Paper2_HB_NLAA/latex_2026-12-01/main.tex (\Ohi, \Olo, \gt, \JH, \TcH, \Th).
Run from this folder:  python 04_write_tex.py
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))


def sci(x, nd=1):
    m, e = f"{x:.{nd}e}".split('e')
    return f"{m}\\times10^{{{int(e)}}}"


def main():
    cnt = json.load(open(os.path.join(HERE, 'counts.json')))
    spec = json.load(open(os.path.join(HERE, 'spectrum.json')))
    cm, sm = cnt['variants']['main'], spec['variants']['main']
    ck = sm['checks']
    rows = sm['rows']
    d = cm['d']
    assert ck['K2_count']['passed'] and ck['K3_rate']['passed'] and ck['K4_gap']['passed']
    assert ck['K5_dims']['passed'] and ck['K6_JH']['monotone_passed'] and ck['K6_JH']['residual_passed']
    cmu = ck['K3_rate']['C_times_mu_at_1e8']
    zwall = sum(1 for x, y in cm['Z_xy'] if abs(x - 1.0) < 1e-12)
    zclay = cm['nZ'] - zwall
    v = dict(
        nZ=cm['nZ'], nf=cm['n_f'], nc=cm['n_c'], d=d, zwall=zwall, zclay=zclay,
        nfree=cnt['mesh']['n_free_coarse'],
        n8=ck['K2_count']['n_below_1em3_at_1e8'],
        cmin=f"{min(cmu):.2f}", cmax=f"{max(cmu):.2f}",
        k3=sci(ck['K3_rate']['max_over_k_of_maxmin_ratio_minus_1']),
        gap=f"{ck['K4_gap']['one_minus_lambda_dp1_at_1e8']:.3f}",
        g1=f"{rows[0]['gamma2_standard']:.3f}", om8=sci(rows[-1]['one_minus_gamma2_standard']),
        j1=f"{rows[0]['gt2_JH']:.3f}", j8=f"{rows[-1]['gt2_JH']:.3f}",
        res=sci(ck['K6_JH']['residual_max_abs']), ngrid=len(rows),
        ctrl='the same' if spec['control_check']['counts_equal'] and spec['control_check']['K2_same_d'] else 'DIFFERENT')
    tex = r"""\section{A seepage-inspired benchmark}\label{sec:seepage}

The cross-section $\Omega=(0,2)\times(0,1)$ has a prescribed head on the top edge for $x\le0.6$ and $x\ge1.4$ ($\Gamma_D$); the rest of the boundary, including the base of the structure $0.6<x<1.4$, is no-flow, so its nodes are unknowns. $\TcH$ has $20\times10$ squares cut along one diagonal; $\Th$ is its red refinement. Soil has conductivity $1$; a cutoff wall ($0.95\le x\le1.05$, depth $0.55$) and a clay lens ($[1.35,1.65]\times[0.15,0.35]$) have $1/C$, and all their edges cut coarse triangles. Hence $\Ohi$ is the complement of the low features: the cutoff is counted through it. A sand lens inside the clay, one fine triangle with no coarse vertex, is a type-0 component (Figure~\ref{fig:seepage}(a)).

Before any eigenvalue was computed, the meshes gave $|Z|=<nZ>$ ($<zwall>$ coarse nodes on the line $x=1$ inside the cutoff, among them the free node on the no-flow base, and $<zclay>$ inside the clay), $n_f=<nf>$, $n_c=<nc>$, hence $d=<d>$ of $<nfree>$ coarse unknowns. The lens leaves $d$ unchanged: its coarse triangle's vertices already lie in $Z$, and that triangle joins the anchored coarse component. Removing the lens gives <ctrl> counts and the same number of eigenvalues near one.

The spectrum confirms the count (Figure~\ref{fig:seepage}(b)). At $C=10^8$ exactly $<n8>$ values $1-\lambda_k$ lie below $10^{-3}$. For $k\le<d>$, $C(1-\lambda_k)$ lies in $[<cmin>,<cmax>]$ and varies by at most $<k3>$ (relative) for $10^6\le C\le10^8$, while $1-\lambda_{<d+1>}$ levels off at $<gap>$. The standard constant rises from $\gamma^2_1=<g1>$ to within $<om8>$ of one at $C=10^8$. For $\JH$ (residual $\max|G_{ww}(\JH)_f+G_{wc}|=<res>$), $\gt^2_C(\JH)$ falls from $<j1>$ at $C=1$ to $<j8>$ at $C=10^8$, and it does not increase anywhere on the <ngrid>-point grid (Figure~\ref{fig:seepage}(c)). These are binary64 values, not certificates; the geometry is illustrative, not calibrated, and not a registered mask.

\begin{figure}[t]
\centering\includegraphics[width=\textwidth]{fig/fig_seepage.pdf}
\caption{Seepage-inspired benchmark. (a) Cross-section, with $\Gamma_D$, $\Ohi$, $\Olo$, the coarse mesh and the straddled nodes $Z$; the inset shows the fine mesh around the type-0 sand lens. (b) $1-\lambda_k$ against $C$ for $k\le d+3$; the $d=<d>$ blue curves decay like $C^{-1}$. (c) $\gamma^2_C$ of the standard split and $\gt^2_C(\JH)$.}\label{fig:seepage}
\end{figure}
"""
    tex = tex.replace('<d+1>', str(d + 1))
    for k, val in v.items():
        tex = tex.replace(f'<{k}>', str(val))
    assert not re.search(r'<[a-z0-9+]+>', tex), "unfilled placeholder"
    with open(os.path.join(HERE, 'sec_seepage_draft.tex'), 'w', encoding='utf-8') as f:
        f.write(tex)
    body = tex.split(r'\begin{figure}')[0]
    words = len(re.sub(r'\$[^$]*\$', 'X', body).split())
    print(tex)
    print('approx. words in body (math counted as one word):', words)


if __name__ == '__main__':
    main()
