"""Render every figure as a vector PDF with embedded TrueType fonts."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Linux Libertine O", "Libertine", "DejaVu Serif"],
    "font.size": 7.0, "axes.labelsize": 7.0, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6.0,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 2.6,
    "grid.linewidth": 0.4, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
})
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.paths import RES  # noqa: E402
from lib.paths import FIGS as OUT  # noqa: E402
os.makedirs(OUT, exist_ok=True)
CW = 3.33          # \columnwidth in inches for acmart sigconf
DSN = {"flight": "Flight", "stock": "Stock", "book": "Book"}
C = {"tcf": "#1f4e9c", "p1": "#e08214", "pinf": "#0b8043",
     "gbdt": "#b2182b", "wva": "#606060", "sp": "#7b3294", "vote": "#000000"}


def _style(ax, grid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, ls=":", lw=0.4, color="0.75", zorder=0)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------
def overview():
    fig, ax = plt.subplots(figsize=(CW, 1.60))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.35)
    ax.axis("off")
    BLUE, SAND, GREY = "#e6edf8", "#fcf1e2", "#eef2f8"

    def box(x, y, w, h, txt, fc=GREY, ec="#44546a", lw=0.7, fs=6.1):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, zorder=3, linespacing=1.25)

    def arrow(p, q, rad=0.0, color="#2d3748", lw=0.7):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5,
                                     lw=lw, color=color, zorder=1,
                                     connectionstyle="arc3,rad=%g" % rad))

    box(0.05, 3.15, 2.45, 0.85, "claims\n$(s,f,\\mathrm{raw})$")
    box(2.85, 3.15, 3.15, 0.85, "canonicalize $\\gamma_j$\n$\\rightarrow$ value bucket")
    box(6.35, 3.15, 3.30, 0.85, "weight each claim\nby $w_{s,j}^{\\,p}$", fc=BLUE)

    box(6.35, 1.75, 3.30, 0.85, "$\\sum$ over claims in\neach $(f,v)$ bucket", fc=BLUE)
    box(2.85, 1.75, 3.15, 0.85, "$\\max$ over buckets\nof fact $f$", fc=BLUE)
    box(0.05, 1.75, 2.45, 0.85, "publish $\\hat{y}_f$\nor abstain $\\bot$", fc=BLUE)

    box(0.05, 0.20, 2.45, 0.85, "adjudication\npool $\\mathcal{L}$", fc=SAND)
    box(2.85, 0.20, 3.15, 0.85, "Beta trust table\n$(\\alpha_{s,j},\\beta_{s,j})$", fc=SAND)
    box(6.35, 0.20, 3.30, 0.85, "cross-fit $p$ and\nposterior summary", fc=SAND)

    arrow((2.50, 3.58), (2.85, 3.58))
    arrow((6.00, 3.58), (6.35, 3.58))
    arrow((8.00, 3.15), (8.00, 2.60))
    arrow((6.35, 2.18), (6.00, 2.18))
    arrow((2.85, 2.18), (2.50, 2.18))
    arrow((2.50, 0.63), (2.85, 0.63))
    arrow((6.00, 0.63), (6.35, 0.63))
    ax.plot([9.65, 9.85, 9.85], [0.63, 0.63, 3.50], color="#2d3748", lw=0.7,
            zorder=1, solid_joinstyle="round")
    arrow((9.85, 3.50), (9.65, 3.50))
    arrow((1.28, 1.75), (1.28, 1.05), color="#9aa5b1")
    ax.text(1.43, 1.40, "new adjudications", fontsize=5.3, color="#66717d",
            ha="left", va="center", style="italic")
    ax.text(0.05, 4.22, "one associative pass over the claim stream",
            fontsize=5.6, color="#44546a", ha="left", va="center", style="italic")
    fig.savefig(f"{OUT}/fig_overview.pdf")
    plt.close(fig)
    print("fig_overview.pdf")


# --------------------------------------------------------------------------
def budget():
    d = pd.read_csv(f"{RES}/budget.csv")
    g = d.groupby(["dataset", "method", "budget"]).acc.agg(["mean", "std"]).reset_index()
    g = g.rename(columns={"mean": "acc"})
    dss = [x for x in ["flight", "stock"] if x in set(g.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(CW, 1.62))
    axes = np.atleast_1d(axes)
    series = [("TCF", C["tcf"], "s", "TCF (cross-fitted $p$)"),
              ("TCF (p=1)", C["p1"], "o", "$p=1$ (voting end)"),
              ("TCF (p=inf)", C["pinf"], "^", "$p=\\infty$ (authority end)"),
              ("GBDT-Fuse", C["gbdt"], "D", "GBDT-Fuse"),
              ("WeightedVote-a", C["wva"], "x", "WeightedVote-a"),
              ("SourcePriority", C["sp"], "v", "SourcePriority")]
    for ax, ds in zip(axes, dss):
        sub = g[g.dataset == ds]
        vt = float(sub[sub.method == "Voting"].acc.mean())
        ax.axhline(vt, color=C["vote"], ls=(0, (1, 1.6)), lw=0.8, zorder=1)
        for m, col, mk, lab in series:
            s2 = sub[(sub.method == m) & (sub.budget > 0)].sort_values("budget")
            if not len(s2):
                continue
            ax.plot(s2["budget"], s2["acc"], marker=mk, color=col, label=lab,
                    mfc="none" if mk in "ox" else col, mew=0.8, zorder=3)
            if m == "TCF":
                ax.fill_between(s2["budget"], s2["acc"] - s2["std"],
                                s2["acc"] + s2["std"], color=col, alpha=0.18,
                                lw=0, zorder=2)
        ax.set_xscale("log", base=2)
        xs = [10, 50, 200, 800]
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(x)) for x in xs])
        ax.set_xticks(sorted(sub[sub.budget > 0].budget.unique()), minor=True)
        ax.set_xlabel("adjudicated facts $B$")
        ax.set_title(DSN[ds], pad=2)
        _style(ax)
    axes[0].set_ylabel("accuracy")
    h, l = axes[0].get_legend_handles_labels()
    h = [plt.Line2D([], [], color=C["vote"], ls=(0, (1, 1.6)), lw=0.8)] + h
    l = ["Voting ($B=0$)"] + l
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=4,
               frameon=False, handlelength=1.5, columnspacing=1.0,
               handletextpad=0.4)
    fig.subplots_adjust(wspace=0.30)
    fig.savefig(f"{OUT}/fig_budget.pdf")
    plt.close(fig)
    print("fig_budget.pdf")


# --------------------------------------------------------------------------
def stream():
    d = pd.read_csv(f"{RES}/online_stream.csv")
    g = d.groupby(["dataset", "method", "t"]).acc.mean().reset_index()
    dss = [x for x in ["flight", "stock"] if x in set(g.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(CW, 1.55))
    axes = np.atleast_1d(axes)
    series = [("TCF (online)", C["tcf"], "s", "TCF (online count updates)"),
              ("GBDT-Fuse (cumulative)", C["gbdt"], "D", "GBDT-Fuse (daily refit)"),
              ("WeightedVote-a (frozen)", C["wva"], "x", "WeightedVote-a (frozen)"),
              ("Voting", C["p1"], "o", "Voting (corpus-level)"),
              ("CRH", C["pinf"], "^", "CRH (corpus-level)")]
    for ax, ds in zip(axes, dss):
        sub = g[g.dataset == ds]
        for m, col, mk, lab in series:
            s2 = sub[sub.method == m].sort_values("t")
            s2 = s2[np.isfinite(s2["acc"])]
            if not len(s2):
                continue
            ax.plot(s2["t"] + 1, s2["acc"], marker=mk, color=col, label=lab,
                    mfc="none" if mk in "oxD" else col, mew=0.7,
                    ms=2.6 if mk == "D" else 2.0,
                    ls="--" if m.startswith("GBDT") else "-",
                    zorder=4 if m.startswith("TCF") else 3)
        ax.set_xlabel("day")
        ax.set_title(DSN[ds], pad=2)
        _style(ax)
    axes[0].set_ylabel("accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=3,
               frameon=False, handlelength=1.8, columnspacing=1.0,
               handletextpad=0.4)
    fig.subplots_adjust(wspace=0.30)
    fig.savefig(f"{OUT}/fig_stream.pdf")
    plt.close(fig)
    print("fig_stream.pdf")


# --------------------------------------------------------------------------
def sweep():
    s = pd.read_csv(f"{RES}/sensitivity.csv")
    c = pd.read_csv(f"{RES}/coverage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(CW, 1.50))
    ps = s[s.knob == "p"].groupby(["dataset", "value"]).acc.mean().reset_index()
    cols = {"flight": C["tcf"], "stock": C["gbdt"], "book": C["pinf"]}
    mks = {"flight": "s", "stock": "D", "book": "^"}
    for ds in ["flight", "stock", "book"]:
        sub = ps[ps.dataset == ds].sort_values("value")
        if not len(sub):
            continue
        x = [32.0 if not np.isfinite(v) else float(v) for v in sub["value"]]
        axes[0].plot(x, sub["acc"], marker=mks[ds], color=cols[ds], label=DSN[ds])
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks([1, 2, 4, 8, 16, 32])
    axes[0].set_xticklabels(["1", "2", "4", "8", "16", "$\\infty$"])
    axes[0].set_xlabel("fixed exponent $p$")
    axes[0].set_ylabel("accuracy")
    _style(axes[0])

    cg = c.groupby(["dataset", "thr"]).agg(cvg=("coverage", "mean"),
                                           acc=("acc", "mean")).reset_index()
    for ds in ["flight", "stock", "book"]:
        sub = cg[cg.dataset == ds].sort_values("cvg")
        sub = sub[np.isfinite(sub["acc"])]
        if not len(sub):
            continue
        axes[1].plot(sub["cvg"], sub["acc"], marker=mks[ds], color=cols[ds],
                     label=DSN[ds])
    axes[1].set_xlabel("coverage")
    axes[1].set_ylabel("accuracy on covered")
    _style(axes[1])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3,
               frameon=False, handlelength=1.6, columnspacing=1.4)
    fig.subplots_adjust(wspace=0.46)
    fig.savefig(f"{OUT}/fig_sweep.pdf")
    plt.close(fig)
    print("fig_sweep.pdf")


# --------------------------------------------------------------------------
def dup_pk():
    """Accuracy of each fixed exponent against the number of exact copies."""
    d = pd.read_csv(f"{RES}/cam_pk.csv")
    g = d.groupby(["p", "k"]).acc.mean().reset_index()
    fig, ax = plt.subplots(figsize=(CW, 1.55))
    style = [(1.0, "#e08214", "o", "$p=1$"), (2.0, "#b2182b", "v", "$p=2$"),
             (4.0, "#7b3294", "D", "$p=4$"), (8.0, "#606060", "x", "$p=8$"),
             (16.0, "#0b8043", "^", "$p=16$"), (np.inf, "#000000", "s", "$p=\\infty$")]
    for p, col, mk, lab in style:
        s2 = g[g.p == p].sort_values("k")
        ax.plot(s2.k, s2.acc, marker=mk, color=col, label=lab,
                mfc="none" if mk in "oxD" else col, mew=0.8, ms=3.0, lw=1.0)
    s2 = g[g.p == -1.0].sort_values("k")
    ax.plot(s2.k, s2.acc, color="#1f4e9c", lw=1.5, ls=(0, (3, 1.5)),
            label="cross-fitted", zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("copies $k$ of one source")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.73, 0.955)
    _style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=7,
              frameon=False, handlelength=1.3, columnspacing=0.7,
              handletextpad=0.3, fontsize=5.8)
    fig.savefig(f"{OUT}/fig_dup.pdf")
    plt.close(fig)
    print("fig_dup.pdf")


if __name__ == "__main__":
    overview()
    if os.path.exists(f"{RES}/cam_pk.csv"):
        dup_pk()
    if os.path.exists(f"{RES}/budget.csv"):
        budget()
    if os.path.exists(f"{RES}/online_stream.csv"):
        stream()
    if os.path.exists(f"{RES}/sensitivity.csv") and os.path.exists(f"{RES}/coverage.csv"):
        sweep()
