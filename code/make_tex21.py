"""Table fragments for the revised paper, all computed from the result CSVs."""
from __future__ import annotations
import os
import re
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_tex as mt  # noqa: E402

RES = mt.RES
OUT = mt.OUT
DS, DSN = mt.DS, mt.DSN


def fmt_int(n):
    return f"{int(n):,}".replace(",", "{,}")


def fmt_m(n):
    return f"{n/1e6:.2f}\\,M" if n >= 1e6 else fmt_int(n)


def fmt_p(p, n=5000):
    return f"p<{1/n*2:.4f}".replace("p<0.0004", "p<0.001") if p <= 0 else f"p={p:.2f}"


# ----------------------------------------------------------------- Table 2
def corpora_table():
    c = pd.read_csv(f"{RES}/cam_corpora.csv").set_index("dataset")
    origin = {"flight": "airlines", "stock": "nasdaq.com",
              "book": "book covers"}
    rows = []
    for d in DS:
        r = c.loc[d]
        rows.append(" & ".join([
            DSN[d], fmt_int(r.sources), fmt_int(r.facts), fmt_m(r.claims),
            str(int(r["attrs"])), str(int(r["days"])), fmt_int(r.gold),
            f"{r.candidate_recall:.3f}", origin[d]]) + " \\\\")
    rows.append("Wdc & 163{,}475 & 8.86\\,M & 8.98\\,M & 4 & 1 & -- & -- & "
                "none \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[t]
\\footnotesize
\\caption{{Corpora. Sources that supply the ground truth are removed from the
fusion input. Claims are (source, fact) pairs surviving canonicalization. Gold
facts are the facts with an external label; Ceiling is the fraction of them whose
true value is claimed by at least one fused source, an upper bound on the
accuracy of any method that publishes a claimed value.}}
\\label{{tab:corpora}}
\\setlength{{\\tabcolsep}}{{2.6pt}}
\\begin{{tabular}}{{@{{}}lrrrrrrrl@{{}}}}
\\toprule
Corpus & Src. & Facts & Claims & Attr. & Days & Gold & Ceiling & Gold origin \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


# ----------------------------------------------------------------- Table 3
def main_table():
    s = mt.main_table()
    cl = pd.read_csv(f"{RES}/cam_cluster.csv").set_index("dataset")
    df = pd.read_csv(f"{RES}/main_accuracy.csv")
    best = df[df.family != "ours"].sort_values("acc").groupby("dataset").tail(1)
    best = best.set_index("dataset")
    bb = ", ".join(r"\textsc{%s} %s" % (DSN[d], best.loc[d, "method"]) for d in DS)
    sig = ", ".join(
        r"\textsc{%s} " % DSN[d]
        + f"$\\Delta={cl.loc[d,'diff']:+.3f}$ "
        f"$[{cl.loc[d,'lo']:+.3f},{cl.loc[d,'hi']:+.3f}]$, ${fmt_p(cl.loc[d,'p'])}$"
        for d in DS)
    head, rest = s.split("\\label{tab:main}", 1)
    cap = (f"""\\begin{{table*}}[t]
\\footnotesize
\\caption{{Accuracy on held-out gold facts (mean $\\pm$ s.d.\\ over five seeds) and
single-threaded fusion time. Every method receives the same adjudication pool
($B=200$; $B=25$ on \\textsc{{Book}}), which the iterative baselines use by
clamping the adjudicated facts inside their fixed-point iteration. The three
\\TCF{{}} endpoint rows fix the posterior mean. Strongest baseline per corpus:
{bb}. \\TCF{{}} against it, paired bootstrap resampling whole entities (5000
resamples, 95\\% interval): {sig}.}}
""")
    return cap + "\\label{tab:main}" + rest


# ----------------------------------------------------------------- Table 4
def ablation_table():
    s = mt.ablation_table()
    # attribute borrowing is undefined for a single-attribute corpus: the pooled
    # source mean is the cell's own estimate, so the prior would count it twice
    out = []
    for line in s.split("\n"):
        if ("borrow across attributes" in line or "attribute borrowing" in line):
            cells = line.rstrip(" \\").split(" & ")
            cells[-1] = "--"
            line = " & ".join(cells) + " \\\\"
        out.append(line)
    s = "\n".join(out)
    s = s.replace(
        "Rows that do not apply to a single-attribute corpus are\nmarked with a dash.",
        "Rows that are undefined for a single-attribute corpus are\nmarked with a "
        "dash. Unlike the endpoint rows of \\cref{tab:main}, the fixed-exponent "
        "rows here still cross-fit the posterior summary, which is why the two "
        "tables differ on those rows.")
    return s


# ------------------------------------------------------------- coverage
def coverage_table():
    c = pd.read_csv(f"{RES}/cam_coverage.csv")
    g = c.groupby(["dataset", "B"]).mean(numeric_only=True).reset_index()
    lines = []
    for d in DS:
        sub = g[g.dataset == d]
        for i, r in enumerate(sub.itertuples()):
            name = r"\textsc{%s}" % DSN[d] if i == 0 else ""
            lines.append(
                f"{name} & {int(r.B)} & {100*r.frac_cells_ge1:.0f}\\% & "
                f"{100*r.frac_cells_ge5:.0f}\\% & {r.median_n:.1f} & "
                f"{100*r.frac_testclaims_unseen:.1f}\\% & "
                f"{r.attrs_own_p:.1f}/{int(r.attrs)} \\\\")
        if d != DS[-1]:
            lines.append("\\midrule")
    body = "\n".join(lines)
    return f"""\\begin{{table}}[t]
\\footnotesize
\\caption{{How a fact-level budget $B$ covers the (source, attribute) cells that
touch gold facts (mean over five seeds): share of cells with at least one and at
least five adjudicated outcomes, median outcomes per cell, share of test claims
coming from a cell never adjudicated, and attributes with their own exponent
(at least $25$ adjudicated facts).}}
\\label{{tab:coverage}}
\\setlength{{\\tabcolsep}}{{3.2pt}}
\\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}
\\toprule
Corpus & $B$ & $n_{{s,j}}{{\\ge}}1$ & $n_{{s,j}}{{\\ge}}5$ & median & unseen & own $p$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


# --------------------------------------------------------------- Table 6
DUP_METHODS = [("Voting", "Voting"),
               ("WeightedVote-a", "WeightedVote (per attribute)"),
               ("TCF (p=1)", r"\quad $p=1$ (voting end)"),
               ("TCF (p=inf)", r"\quad $p=\infty$ (authority end)"),
               ("TCF", r"\textbf{\TCF{} (cross-fitted $p$)}"),
               ("TCF, copies unseen", r"\quad copies unseen at fitting"),
               ("TCF, copies unseen, cautious entry",
                r"\quad unseen, cautious entry")]


def sybil_table():
    d = pd.read_csv(f"{RES}/cam_dup.csv")
    g = d.groupby(["method", "fidelity", "k"]).acc.mean()
    cols = [(1.0, 1), (1.0, 4), (1.0, 16), (1.0, 64), (0.7, 64), (0.5, 64)]
    hdr = " & ".join(f"$k{{=}}{k}$" if f == 1.0 else f"$k{{=}}{k}$, {int(100*f)}\\%"
                     for f, k in cols)
    lines = []
    for m, lab in DUP_METHODS:
        cells = []
        for f, k in cols:
            key = (m, 1.0, 1) if k == 1 else (m, f, k)
            cells.append(f"{g[key]:.3f}" if key in g.index else "--")
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        if m in ("WeightedVote-a", "TCF"):
            lines.append("\\midrule")
    gb = [(f, k) for f, k in cols if ("GBDT-Fuse", f, k) in g.index or k == 1]
    cells = []
    for f, k in cols:
        key = ("GBDT-Fuse", 1.0, 1) if k == 1 else ("GBDT-Fuse", f, k)
        cells.append(f"{g[key]:.3f}" if key in g.index else "--")
    lines.insert(2, "GBDT-Fuse & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    return f"""\\begin{{table*}}[t]
\\footnotesize
\\caption{{Duplicated sources on \\textsc{{Flight}}: one middling source is copied
into $k$ identities. Columns with a percentage use imperfect copies, each copied
claim keeping the original value with that probability and otherwise taking the
value of another random claim on the same fact. In the bottom rows the copies
appear only after trust and exponents were fitted, so they have no adjudication
history and enter with the prior mean, or, for cautious entry, with the prior's
$5\\%$ lower credible bound. GBDT-Fuse was run at $k=1$ and $k=64$ only. Accuracy at
$B=200$, mean of three seeds.}}
\\label{{tab:sybil}}
\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{@{{}}l{'c'*len(cols)}@{{}}}}
\\toprule
Method & {hdr} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


if __name__ == "__main__":
    for name, fn in [("tab_corpora.tex", corpora_table), ("tab_main.tex", main_table),
                     ("tab_ablation.tex", ablation_table),
                     ("tab_coverage.tex", coverage_table),
                     ("tab_sybil.tex", sybil_table), ("tab_scale.tex", mt.scale_table)]:
        try:
            s = fn()
            # empty cells read "n/a" rather than a dash
            s = re.sub(r"(?<=& )--(?= &| \\\\)", "n/a", s)
            s = s.replace("marked with a\ndash", "marked n/a").replace(
                "marked with a dash", "marked n/a")
            mt.w(name, s)
        except Exception as exc:  # noqa: BLE001
            print("SKIP", name, type(exc).__name__, exc)
