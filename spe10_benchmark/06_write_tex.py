"""Step 6: sec_spe10_draft.tex, the text of Section 10 with every number read from the stored records
(PREDICTION.json, SPECTRUM.json, CONSTANTS.json, CERTIFICATE.jsonl, SUMMARY.json). Usage: python 06_write_tex.py
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda f: json.load(open(os.path.join(HERE, f)))                     # noqa: E731
pred, spec, cons, summ = J('PREDICTION.json'), J('SPECTRUM.json'), J('CONSTANTS.json'), J('SUMMARY.json')
cert = {}
for line in open(os.path.join(HERE, 'CERTIFICATE.jsonl')):
    if line.strip():
        r = json.loads(line); cert[r['placement']] = r


def sci(x, nd=1):
    e = int(math.floor(math.log10(abs(x)))); m = x / 10 ** e
    return f'{m:.{nd}f}\\times10^{{{e}}}'


def tex_int(n):
    return f'{n:,}'.replace(',', '{,}')


def up(x, nd=4):
    return f'{math.ceil(x * 10 ** nd) / 10 ** nd:.{nd}f}'


def dn(x, nd=4):
    return f'{math.floor(x * 10 ** nd) / 10 ** nd:.{nd}f}'


def upsci(x, nd=1):
    e = int(math.floor(math.log10(abs(x)))); m = math.ceil(x / 10 ** e * 10 ** nd) / 10 ** nd
    return f'{m:.{nd}f}\\times10^{{{e}}}'


A, B = pred['A'], pred['B']
sA, sB = spec['placements']['A'], spec['placements']['B']
cA, cB = cons['placements']['A'], cons['placements']['B']
kA, kB = sA['checks'], sB['checks']
r0 = {p: cons['placements'][p]['rows'][0] for p in 'AB'}
r8 = {p: cons['placements'][p]['rows'][-1] for p in 'AB'}
slope_lo = min(kA['slope_min'], kB['slope_min']); slope_hi = max(kA['slope_max'], kB['slope_max'])
cmu_lo = min(kA['Cmu_min'], kB['Cmu_min']); cmu_hi = max(kA['Cmu_max'], kB['Cmu_max'])
cmu_var = max(kA['Cmu_relvar_max'], kB['Cmu_relvar_max'])
be = max(kA['backward_error_max'], kB['backward_error_max'])
gap = min(min(s['dimX_num']['smallest_nonzero'] / s['dimX_num']['largest_zero'],
              s['dimY_num']['smallest_nonzero'] / s['dimY_num']['largest_zero']) for s in (sA, sB))
std_dist = max(1 - r8[p]['gamma2_P'] for p in 'AB')
resid = max(cA['resid_max_abs'], cB['resid_max_abs'])
mono = cA['monotone_JH'] and cB['monotone_JH']
first_rung = all(cert[p]['attempts'][0]['certified'] for p in 'AB')
eta = max(cert[p]['eta'] for p in 'AB'); secs = max(cert[p]['seconds'] for p in 'AB')
add = max(cert[p]['theta_exact'] - cert[p]['certified_stored'] for p in 'AB')
mL = max(cons['placements'][p]['m'] * cons['placements'][p]['Lambda'] for p in 'AB')
diag = min(cons['placements'][p]['thm68_diag'] for p in 'AB')
shared = 57 * 217 / (58 * 218)
nnz = max(cert[p]['J_nnz'] for p in 'AB'); maxblk = max(cert[p]['max_block'] for p in 'AB'); nw = cert['A']['nF'] - cert['A']['nH']
exact_ok = all(cert[p][k] for p in 'AB' for k in ('stored_A1_exact', 'stored_G_exact', 'stored_Alo_exact',
                                                  'galerkin_equals_geometric_A1', 'galerkin_equals_geometric_G'))
assert exact_ok and mono and first_rung
assert all(s['checks'][k] for s in (sA, sB) for k in ('pass_i', 'pass_ii', 'pass_iii', 'pass_backward'))
assert sA['dimX_match'] and sA['dimY_match'] and sB['dimX_match'] and sB['dimY_match']

T = []
T.append(r'\section{An SPE10 benchmark: fluvial channels}\label{sec:spe10}')
T.append('')
T.append(
    r'We take the horizontal permeability $K_x$ of the Upper Ness part (layers 36--85) of SPE10 Model~2~\cite{ChristieBlunt2001}, '
    r'a fluvial formation of sand channels in shale, with cells of $20$ by $10$~ft. '
    r'A window of $58\times218$ cells of one layer is the domain $(0,1160)\times(0,2180)$~ft. Each cell is cut along one diagonal '
    r'into two right triangles ($\Th$), and $\TcH$ is the mesh of $2\times2$ cells, of which $\Th$ is the red refinement. '
    r'The pressure is prescribed on the ends $y=0$ and $y=2180$~ft ($\Gamma_D$), so that the flow runs along the channels, and the sides are no-flow: '
    r'$12{,}803$ fine and $3{,}240$ coarse unknowns, close to pair~3 of \S\ref{sec:certificate}. '
    r'The coefficient is the two-valued model of the field: $C$ on the sand $\Ohi=\{K_x\ge\tau\}$, $1$ on the shale, and both triangles of a cell take its value. '
    r'Placement~A is the window of cells $0$--$57$ by $0$--$217$; placement~B shifts it by one cell in each direction, which moves the coarse grid by half a coarse cell '
    rf'over the same field (${100 * shared:.0f}\%$ of the cells are shared). '
    r'All vertex coordinates are integers (in feet), so the stored binary64 matrices equal the exact forms and the exact Galerkin coarse forms equal the '
    r'geometric coarse P1 forms; both identities were checked in exact rational arithmetic.')
T.append('')
T.append(
    r'\paragraph{Selection before any spectrum} A protocol fixed before the permeability file was opened chose the layer and the threshold from the meshes alone: '
    r'the first candidate, taking the cutoffs $100$, $200$ and $500$~mD and the 80th percentile in turn and the layers in order, whose sand covers at most half '
    r'of the window, touches $\Gamma_D$ and gives no block of $G_{ww}$ larger than half of the detail nodes, with $|Z|\ge20$ on~A, clearly different $|Z|$ and $d$ on~A and~B, '
    r'and $n_f\ne n_c$. '
    rf'It is layer~{pred["layer"]} at $\tau={pred["threshold_mD"]:g}$~mD (${100 * A["high_frac"]:.0f}\%$ sand, {A["n_fine_components"]} fine components). '
    r'Every fine cell has exactly one coarse vertex, so cell-wise data on these meshes admit no type-0 component; that branch of Definition~\ref{def:JH} is exercised in Study~B. '
    r'The counts of Lemma~\ref{lem:B} (Table~\ref{tab:spe10}) were stored in a hashed record before any eigenvalue was computed; all three terms are active.')
T.append('')
T.append(
    r'\paragraph{Count} On both placements $\dim X$ and $\dim Y$ equal the numerical nullities of $p$ and of $P^{\top}GP$, '
    rf'with a gap of more than ${int(math.floor(math.log10(gap)))}$ orders of magnitude. '
    rf'At $C=10^8$ exactly $d$ values $1-\lambda_k$ lie below $10^{{-3}}$ (${A["d"]}$ on~A, ${B["d"]}$ on~B). '
    rf'For $k\le d$ the log--log slopes between $C=10^6$ and $10^8$ lie in $[{slope_lo:.5f},{slope_hi:.5f}]$, and $C(1-\lambda_k)$, between ${cmu_lo:.2f}$ and ${cmu_hi:.0f}$, '
    rf'varies by at most ${sci(cmu_var)}$ (relative), while $1-\lambda_{{d+1}}$ levels off at ${kA["mu_d1_at_1e8"]:.4f}$ on~A and ${kB["mu_d1_at_1e8"]:.4f}$ on~B '
    rf'(Figure~\ref{{fig:spe10}}(b); backward errors below ${upsci(be)}$). '
    rf'The half-cell shift changes $|Z|$ from ${A["nZ"]}$ to ${B["nZ"]}$ and $d$ from ${A["d"]}$ to ${B["d"]}$ on the same field: the count belongs to the coarse/fine incidence, '
    r'not to the coefficient alone.')
T.append('')
T.append(
    rf'\paragraph{{Repair and certificate}} The standard constant rises from $\gamma^2_1={r0["A"]["gamma2_P"]:.3f}$ to within ${upsci(std_dist)}$ of one at $C=10^8$. '
    rf'The explicit $\JH$ has ${nnz / 1e6:.2f}\times10^6$ nonzeros (the largest block of $G_{{ww}}$ has ${tex_int(maxblk)}$ of the ${tex_int(nw)}$ detail nodes), '
    + rf'and $\max|G_{{ww}}(\JH)_f+G_{{wc}}|\le{upsci(resid)}$. Its constant $\gt^2_C(\JH)$ falls from ${r0["A"]["gt2_JH"]:.3f}$ (A) and ${r0["B"]["gt2_JH"]:.3f}$ (B) '
    + (rf'at $C=1$ to ${r8["A"]["gt2_JH"]:.3f}$ on both at $C=10^8$, ' if f'{r8["A"]["gt2_JH"]:.3f}' == f'{r8["B"]["gt2_JH"]:.3f}'
       else rf'at $C=1$ to ${r8["A"]["gt2_JH"]:.3f}$ and ${r8["B"]["gt2_JH"]:.3f}$ at $C=10^8$, ')
    + rf'and it does not increase anywhere on the 33-point grid (Figure~\ref{{fig:spe10}}(c)); '
    rf'$J_*$ gives ${r0["A"]["gt2_Jstar"]:.3f}$ and ${r0["B"]["gt2_Jstar"]:.3f}$ at $C=1$ and at most ${upsci(max(r8[p]["gt2_Jstar"] for p in "AB"))}$ at $C=10^8$. '
    r'With the code of Study~B unchanged, the Rump test at $C=1$ succeeded at the first value tried on both placements, and the transfer of Lemma~\ref{lem:transfer} '
    rf'($\rho=0$, since the stored and exact forms coincide; $\eta\le{upsci(eta)}$) added at most ${upsci(add)}$. By Corollary~\ref{{cor:JH}}, '
    rf'$\gt^2_C(\JH)<{up(cert["A"]["theta_exact"])}$ on~A and $<{up(cert["B"]["theta_exact"])}$ on~B for every $C\ge1$, each from one computation of about '
    rf'${int(round(secs, -1))}$~s. '
    rf'Theorem~\ref{{thm:size}} is not informative here ($m\Lambda\approx{sci(mL, 0)}$, as for long bands), while the certified constants are close to those of separated '
    r'inclusions and short corridors in Table~\ref{tab:mesh}.')
big = summ.get('large', {})
if 'r9A' in big and 'r9B' in big:
    L9, L3 = (big['r9A'], big['r9B']), (big.get('r3A'), big.get('r3B'))
    tl = max(q['lanczos_s_1'] for q in L9); mem = max(q['maxrss_GB'] for q in L9)
    g8 = [q['gt2_1e8'] for q in L9]
    T.append('')
    T.append(
        r'\paragraph{About a million unknowns} Cutting each SPE10 cell into $9\times9$ cells puts the same field on '
        rf'${tex_int(L9[0]["n_fine_free"])}$ fine and ${tex_int(L9[0]["n_coarse_free"])}$ coarse unknowns; $9$ is odd, so half of the cell boundaries '
        r'still lie off the coarse grid lines. The counts, computed from the meshes and hashed before any eigenvalue under a second protocol, are '
        rf'$d=|Z|={tex_int(L9[0]["d"])}$ on~A and ${tex_int(L9[1]["d"])}$ on~B: the coarse mesh now separates the floating sand bodies, so $n_c=n_f$. '
        r'At this size they rest on Lemma~\ref{lem:B} and were not checked against the spectrum. '
        rf'With $\JH$ applied through factorisations of the blocks of $G_{{ww}}$ (the largest has ${tex_int(max(q["largest_block"] for q in L9))}$ detail nodes) '
        rf'and $S_C$ through sparse Cholesky factors, Lanczos gives $\gt^2_1(\JH)={dn(L9[0]["gt2_1"])}$ (A) and ${dn(L9[1]["gt2_1"])}$ (B), '
        rf'each in under ${int(math.ceil(tl / 60))}$~min and ${math.ceil(mem * 10) / 10:.1f}$~GB of memory'
        + ((rf', and $\gt^2_{{10^8}}(\JH)={dn(g8[0])}$ on both. ' if dn(g8[0]) == dn(g8[1])
            else rf', and $\gt^2_{{10^8}}(\JH)={dn(g8[0])}$ and ${dn(g8[1])}$. ') if None not in g8 else '. ')
        + r'By Theorem~\ref{thm:M} the value at $C=1$ is the worst case over all $C\ge1$, but these are binary64 Lanczos estimates (from below, truncated), '
        r'not certificates: the explicit $\JH$ that the certificate needs is dense on those blocks (\S\ref{sec:scope}). '
        + (rf'With $3\times3$ cells the constant is ${dn(L3[0]["gt2_1"])}$ and ${dn(L3[1]["gt2_1"])}$, so on this field it decreases as the '
           r'coefficient is resolved more finely, a case that Theorem~\ref{thm:size} does not cover. ' if None not in L3 else '')
        + r'This is one layer at two placements, not a registered study; the protocols, the predictions and all records are in the release.')
else:
    T[-1] += r' This is one layer at two placements, not a registered study; the protocol, the prediction and all records are in the release.'
T.append('')
T.append(r'\begin{table}[t]')
T.append(r'\caption{SPE10 benchmark, layer %d, $\tau=%g$~mD: counts predicted from the meshes, binary64 estimates of the constant of $\JH$ '
         r'(truncated; by Lanczos with $\JH$ applied implicitly for the $9\times9$ refinement), and the certified bound on $\gt^2_C(\JH)$, '
         r'valid for all $C\ge1$ (rounded up), all to four decimals.}\label{tab:spe10}'
         % (pred['layer'], pred['threshold_mD']))
T.append(r'\centering\small')
T.append(open(os.path.join(HERE, 'table_spe10.tex')).read().strip())
T.append(r'\end{table}')
T.append('')
T.append(r'\begin{figure}[t]')
T.append(r'\centering\includegraphics[width=\textwidth]{fig/fig_spe10.pdf}')
T.append(
    rf'\caption{{SPE10 benchmark, layer {pred["layer"]}, placement~A. (a) Sand $\Ohi$ ($K_x\ge{pred["threshold_mD"]:g}$~mD), shale $\Olo$, $\Gamma_D$, the coarse mesh and the straddled '
    r'nodes $Z$; the inset shows fine and coarse triangles around a floating coarse-visible island (counted in $n_f$). (b) $1-\lambda_k$ against $C$: '
    rf'the $d={A["d"]}$ blue curves decay like $C^{{-1}}$, the next three level off. (c) $\gamma^2_C$ of the standard split, $\gt^2_C(\JH)$ and $\gt^2_C(J_*)$ '
    r'(placement B dashed or open), and the certified bound for A.}\label{fig:spe10}')
T.append(r'\end{figure}')
open(os.path.join(HERE, 'sec_spe10_draft.tex'), 'w').write('\n'.join(T) + '\n')
print('\n'.join(T))
