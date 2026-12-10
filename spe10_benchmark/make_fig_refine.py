# Usage: python make_fig_refine.py ../paper/fig/fig_refine.pdf [preview.png]
"""Schematic of the refined SPE10-derived meshes (Section 10): a patch of 3 x 3 SPE10 cells cut into r x r fine cells,
the coarse mesh of 2 x 2 fine cells, and the SPE10 cell boundaries at fine indices k r. Style of Figure 1."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
})
ACC, HI = "#d95926", "0.62"
DX, DY = 20.0, 10.0          # SPE10 cell, ft
NC = 3                       # SPE10 cells per side of the patch


def panel(ax, r, title, i0=0, i1=None):
    """Fine indices i0..i1 in both directions; SPE10 cells of r x r fine cells; one sand cell [r, 2r]^2."""
    i1 = NC * r if i1 is None else i1
    hx, hy = DX / r, DY / r
    X = lambda i: i * hx                                                      # noqa: E731
    Y = lambda j: j * hy                                                      # noqa: E731
    s0, s1 = max(r, i0), min(2 * r, i1)                                      # sand cell, clipped to the frame
    ax.add_patch(Rectangle((X(s0), Y(s0)), X(s1) - X(s0), Y(s1) - Y(s0), facecolor=HI, edgecolor="none", zorder=0))
    for i in range(i0, i1 + 1):                                               # fine lines
        ax.plot([X(i)] * 2, [Y(i0), Y(i1)], color="0.78", lw=0.3, zorder=1)
        ax.plot([X(i0), X(i1)], [Y(i)] * 2, color="0.78", lw=0.3, zorder=1)
    for i in range(i0, i1):                                                   # fine diagonals
        for j in range(i0, i1):
            ax.plot([X(i), X(i + 1)], [Y(j), Y(j + 1)], color="0.78", lw=0.3, zorder=1)
    ev = [i for i in range(i0, i1 + 1) if i % 2 == 0]
    for i in ev:                                                              # coarse lines
        ax.plot([X(i)] * 2, [Y(i0), Y(i1)], color="k", lw=0.75, zorder=2)
        ax.plot([X(i0), X(i1)], [Y(i)] * 2, color="k", lw=0.75, zorder=2)
    for i in ev[:-1]:                                                         # coarse diagonals (clipped)
        for j in ev[:-1]:
            ax.plot([X(i), X(i + 2)], [Y(j), Y(j + 2)], color="k", lw=0.75, zorder=2)
    for k in range(NC + 1):                                                   # SPE10 cell boundaries
        if not i0 <= k * r <= i1:
            continue
        ls = "-" if (k * r) % 2 else (0, (3, 2))
        ax.plot([X(k * r)] * 2, [Y(i0), Y(i1)], color=ACC, lw=1.5, ls=ls, zorder=3, solid_capstyle="butt")
        ax.plot([X(i0), X(i1)], [Y(k * r)] * 2, color=ACC, lw=1.5, ls=ls, zorder=3, solid_capstyle="butt")
    pad = 0.02 * (X(i1) - X(i0))
    ax.set_xlim(X(i0) - pad, X(i1) + pad); ax.set_ylim(Y(i0) - pad / 2, Y(i1) + pad / 2)
    ax.set_aspect("equal")
    if i0 == 0:
        tx = ty = [k * r for k in range(NC + 1)]
    else:
        tx, ty = [4, 6, 8, 9, 10, 12, 14], [4, 9, 14]
    ax.set_xticks([X(t) for t in tx]); ax.set_xticklabels([str(t) for t in tx])
    ax.set_yticks([Y(t) for t in ty]); ax.set_yticklabels([str(t) for t in ty])
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        t = int(lab.get_text())
        if t % r == 0 and t % 2 == 1:
            lab.set_color(ACC)
    ax.set_xlabel("fine index $i$", labelpad=1); ax.set_ylabel("fine index $j$", labelpad=1)
    ax.tick_params(length=2, pad=1.5, width=0.6)
    ax.set_title(title, fontsize=8, loc="left", pad=3)


fig, axs = plt.subplots(1, 2, figsize=(6.5, 1.75))
panel(axs[0], 3, r"(a) $r=3$")
panel(axs[1], 9, r"(b) $r=9$, near the corner $(9,9)$ of the sand cell", 4, 14)
handles = [Line2D([], [], color="0.6", lw=0.6, label=r"$\mathcal{T}_h$"),
           Line2D([], [], color="k", lw=0.9, label=r"$\mathcal{T}_H$ ($H=2h$)"),
           Line2D([], [], color=ACC, lw=1.5, label=r"SPE10 cell boundary off the coarse lines ($kr$ odd)"),
           Line2D([], [], color=ACC, lw=1.5, ls=(0, (3, 2)), label=r"on a coarse line ($kr$ even)"),
           Patch(facecolor=HI, edgecolor="none", label="a sand cell")]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=7, handlelength=2.0,
           columnspacing=1.2, bbox_to_anchor=(0.5, 1.03))
fig.subplots_adjust(left=0.06, right=0.995, bottom=0.215, top=0.82, wspace=0.16)
fig.savefig(sys.argv[1])
if len(sys.argv) > 2:
    fig.savefig(sys.argv[2], dpi=200)
