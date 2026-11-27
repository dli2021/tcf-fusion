"""Emit LaTeX table and figure fragments from the result CSVs."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.paths import RES, ASSETS as OUT  # noqa: E402
DS = ["flight", "stock", "book"]
DSN = {"flight": "Flight", "stock": "Stock", "book": "Book"}


def w(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("wrote", name)


# --------------------------------------------------------------------------
def corpora_table():
    rows = [
        # name, sources, facts, claims, attrs, days, gold, gold origin
        ("Flight", "35", "205{,}206", "2.40\\,M", "6", "31", "16{,}207",
         "operating airlines"),
        ("Stock", "54", "168{,}000", "7.55\\,M", "8", "21", "16{,}739",
         "exchange site"),
        ("Book", "877", "1{,}263", "24{,}304", "1", "1", "100",
         "hand transcription"),
        ("Wdc", "163{,}475", "8.86\\,M", "8.98\\,M", "4", "1", "--",
         "throughput only"),
    ]
    body = "\n".join(
        " & ".join(r) + " \\\\" for r in rows)
    return f"""\\begin{{table}}[t]
\\footnotesize
\\caption{{Corpora. Sources that supply the ground truth are removed from the
fusion input, so no fused source can trivially reproduce a label. Claims are
(source, fact) pairs surviving canonicalization.}}
\\label{{tab:corpora}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lrrrrrrl@{{}}}}
\\toprule
Corpus & Src. & Facts & Claims & Attr. & Days & Gold & Gold origin \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


# --------------------------------------------------------------------------
ORDER = ["Voting", "TruthFinder", "Accu", "PopAccu", "Investment",
         "PooledInvest", "3-Estimates", "CRH", "CATD",
         "SourcePriority", "WeightedVote", "WeightedVote-a", "LogOdds-Vote",
         "GBDT-Fuse",
         "TCF (no adj.)", "TCF (p=1)", "TCF (p=inf)", "TCF"]
PRETTY = {"TCF (p=1)": "\\quad $p=1$ (voting end)",
          "TCF (p=inf)": "\\quad $p=\\infty$ (authority end)",
          "TCF (no adj.)": "\\quad no adjudication ($B=0$)",
          "TCF": "\\textbf{\\TCF{} (cross-fitted $p$)}",
          "WeightedVote-a": "WeightedVote (per attribute)",
          "WeightedVote": "WeightedVote (per source)",
          "LogOdds-Vote": "LogOdds-Vote (naive Bayes)"}


def main_table():
    df = pd.read_csv(f"{RES}/main_accuracy.csv")
    piv = df.pivot_table(index="method", columns="dataset",
                         values=["acc", "std", "secs", "pval"])
    lines = []
    fam_of = df.drop_duplicates("method").set_index("method")["family"].to_dict()
    prev_fam = None
    for m in ORDER:
        if m not in piv.index:
            continue
        fam = fam_of.get(m, "")
        if prev_fam is not None and fam != prev_fam:
            lines.append("\\midrule")
        prev_fam = fam
        cells = []
        for d in DS:
            a = piv[("acc", d)].get(m, np.nan)
            s = piv[("std", d)].get(m, np.nan)
            cells.append("--" if np.isnan(a) else f"{a:.3f}\\,\\tiny{{$\\pm${s:.3f}}}")
        for d in DS:
            t = piv[("secs", d)].get(m, np.nan)
            cells.append("--" if np.isnan(t) else
                         (f"{t:.2f}" if t >= 0.01 else "$<$0.01"))
        lab = PRETTY.get(m, m)
        lines.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    best = df[df.family != "ours"].sort_values("acc").groupby("dataset").tail(1)
    best = best.set_index("dataset")
    bb = ", ".join(r"\textsc{%s} %s" % (DSN[d], best.loc[d, "method"])
                   for d in DS if d in best.index)
    tcf = df[df.method == "TCF"].set_index("dataset")
    sig = ", ".join(
        r"\textsc{%s} " % DSN[d]
        + f"$\\Delta={tcf.loc[d,'diff_best']:+.3f}$ "
        f"$[{tcf.loc[d,'ci_lo']:+.3f},{tcf.loc[d,'ci_hi']:+.3f}]$, "
        f"$p={tcf.loc[d,'pval']:.2f}$" for d in DS if d in tcf.index)
    return f"""\\begin{{table*}}[t]
\\footnotesize
\\caption{{Accuracy (mean $\\pm$ s.d.\\ over five seeds) and single-threaded fusion
time. Every method receives the same adjudication pool ($B=200$; $B=25$ on
\\textsc{{Book}}), which the iterative baselines use by clamping the adjudicated
facts inside their fixed-point iteration. Strongest baseline per corpus:
{bb}. Paired bootstrap of \\TCF{{}} against it: {sig}.}}
\\label{{tab:main}}
\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{@{{}}l ccc ccc@{{}}}}
\\toprule
& \\multicolumn{{3}}{{c}}{{Accuracy}} & \\multicolumn{{3}}{{c}}{{Fusion time (s)}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(lr){{5-7}}
Method & \\textsc{{Flight}} & \\textsc{{Stock}} & \\textsc{{Book}}
       & \\textsc{{Flight}} & \\textsc{{Stock}} & \\textsc{{Book}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table*}}
"""


# --------------------------------------------------------------------------
ABL_ORDER = ["TCF (full)", "fixed p = 1", "fixed p = inf",
             "one exponent for all attributes", "trust per source only",
             "no summary cross-fit (mean)", "no summary cross-fit (LCB)",
             "borrow across attributes (kappa = 2)",
             "borrow across attributes (kappa = 8)"]
ABL_PRETTY = {
    "TCF (full)": r"\TCF{} (full)",
    "fixed p = 1": r"fixed $p=1$ (voting end)",
    "fixed p = inf": r"fixed $p=\infty$ (authority end)",
    "one exponent for all attributes": r"one exponent for all attributes",
    "trust per source only": r"trust per source, not per (source, attribute)",
    "no summary cross-fit (mean)": r"no summary cross-fit, forced mean",
    "no summary cross-fit (LCB)": r"no summary cross-fit, forced LCB",
    "borrow across attributes (kappa = 2)": r"borrow across attributes, $\kappa=2$",
    "borrow across attributes (kappa = 8)": r"borrow across attributes, $\kappa=8$",
}


def ablation_table():
    a = pd.read_csv(f"{RES}/ablation.csv")
    s = pd.read_csv(f"{RES}/sensitivity.csv")
    piv = a.pivot_table(index="variant", columns="dataset", values="acc")
    full = {d: piv.loc["TCF (full)", d] for d in DS if d in piv.columns}
    lines = []
    for v in ABL_ORDER:
        if v not in piv.index:
            continue
        cells = []
        for d in DS:
            if d not in piv.columns:
                cells.append("--")
                continue
            x = piv.loc[v, d]
            if np.isnan(x):
                cells.append("--")
            elif v == "TCF (full)":
                cells.append(f"{x:.3f}")
            else:
                cells.append(f"{x:.3f}\\,\\tiny{{({x-full[d]:+.3f})}}")
        lines.append(f"{ABL_PRETTY.get(v, v)} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    lines.append("\\multicolumn{4}{@{}l}{\\emph{Sensitivity: accuracy range over the swept values}} \\\\")
    knobs = [("prior", r"prior $a_0=b_0\in\{0.5,1,2,5,10\}$"),
             ("kappa", r"attribute borrowing $\kappa\in\{0,1,2,4,8\}$"),
             ("delta", r"credible level $\delta\in\{0.01,0.05,0.1,0.25\}$"),
             ("folds", r"cross-fitting folds $K\in\{2,3,5,10\}$")]
    for k, lbl in knobs:
        sub = s[s.knob == k]
        if not len(sub):
            continue
        cells = []
        for d in DS:
            q = sub[sub.dataset == d].groupby("value").acc.mean()
            cells.append("--" if not len(q) else f"{q.min():.3f}--{q.max():.3f}")
        lines.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(lines)
    return f"""\\begin{{table}}[t]
\\footnotesize
\\caption{{Ablations (difference from the full operator in parentheses) and
sensitivity ranges, mean over five seeds, at the same adjudication pool as
\\cref{{tab:main}}. Rows that do not apply to a single-attribute corpus are
marked with a dash.}}
\\label{{tab:ablation}}
\\setlength{{\\tabcolsep}}{{3.5pt}}
\\begin{{tabular}}{{@{{}}lccc@{{}}}}
\\toprule
Variant & \\textsc{{Flight}} & \\textsc{{Stock}} & \\textsc{{Book}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


# --------------------------------------------------------------------------
def scale_table():
    d = pd.read_csv(f"{RES}/scale.csv")
    th = d[d.kind == "throughput"]
    pa = d[d.kind == "partition"]
    tr = " & ".join(f"{r.claims/1e6:.1f}" for r in th.itertuples())
    ts = " & ".join(f"{r.secs:.2f}" for r in th.itertuples())
    tm = " & ".join(f"{r.mrows_s:.1f}" for r in th.itertuples())
    pp = " & ".join(f"{int(r.parts)}" for r in pa.itertuples())
    ps = " & ".join(f"{r.secs:.2f}" for r in pa.itertuples())
    pu = " & ".join(f"{r.speedup:.2f}$\\times$" for r in pa.itertuples())
    n = len(th)
    m = len(pa)
    return f"""\\begin{{table}}[t]
\\footnotesize
\\caption{{Fusion throughput on the real web product-offer corpus (no
replication) and partition scaling of the same pass on eight cores of one host.
Times are the median of three runs; partition times are the critical (slowest)
shard.}}
\\label{{tab:scale}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{@{{}}l{'c'*max(n,m)}@{{}}}}
\\toprule
Claims (M) & {tr} \\\\
Time (s) & {ts} \\\\
Throughput (M claims/s) & {tm} \\\\
\\midrule
Partitions & {pp} \\\\
Critical time (s) & {ps} \\\\
Speedup & {pu} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


# --------------------------------------------------------------------------
def budget_fig():
    d = pd.read_csv(f"{RES}/budget.csv")
    g = d.groupby(["dataset", "method", "budget"]).acc.mean().reset_index()
    series = [("TCF", "blue", "square*", "\\TCF{}"),
              ("TCF (p=1)", "orange", "o", "$p=1$"),
              ("TCF (p=inf)", "teal", "triangle*", "$p=\\infty$"),
              ("GBDT-Fuse", "red!70!black", "diamond*", "GBDT-Fuse"),
              ("WeightedVote-a", "black!55", "x", "WeightedVote-a"),
              ("SourcePriority", "violet", "pentagon", "SourcePriority")]
    out = ["\\begin{tikzpicture}"]
    for i, ds in enumerate(["flight", "stock"]):
        sub = g[g.dataset == ds]
        if not len(sub):
            continue
        vt = sub[sub.method == "Voting"].acc.mean()
        xs = sorted(sub.budget.unique())
        pos = "" if i == 0 else "at={(0,-3.15cm)},"
        lo = max(0.35, sub.acc.min() - 0.03)
        out.append(f"""\\begin{{axis}}[{pos}
  width=0.52\\columnwidth, height=3.0cm, scale only axis,
  xlabel={{adjudicated facts $B$}}, ylabel={{accuracy}},
  xmode=log, log basis x=2, xtick={{10,25,50,100,200,400,800}},
  xticklabels={{10,25,50,100,200,400,800}}, xmin=8, xmax=1000,
  ymin={lo:.2f}, ymax={min(1.0, sub.acc.max()+0.03):.2f},
  title={{\\textsc{{{DSN[ds]}}}}}, title style={{yshift=-1.2ex, font=\\scriptsize}},
  label style={{font=\\scriptsize}}, tick label style={{font=\\tiny}},
  legend style={{font=\\tiny, at={{(1.02,1.0)}}, anchor=north west,
                 draw=none, fill=none, row sep=-1pt}},
  grid=major, grid style={{dotted, black!25}},
]""")
        out.append(f"\\addplot[black, densely dotted, thick, mark=none, forget plot] "
                   f"coordinates {{(8,{vt:.4f})(1000,{vt:.4f})}};")
        for m, col, mk, lab in series:
            s2 = sub[(sub.method == m) & (sub.budget > 0)].sort_values("budget")
            if not len(s2):
                continue
            pts = "".join(f"({int(r.budget)},{r.acc:.4f})" for r in s2.itertuples())
            out.append(f"\\addplot[{col}, thick, mark={mk}, mark size=1.1pt] "
                       f"coordinates {{{pts}}};")
            if i == 0:
                out.append(f"\\addlegendentry{{{lab}}}")
        out.append("\\end{axis}")
    out.append("\\end{tikzpicture}")
    return "\n".join(out)


def stream_fig():
    d = pd.read_csv(f"{RES}/online_stream.csv")
    g = d.groupby(["dataset", "method", "t"]).agg(
        acc=("acc", "mean"), n=("n", "mean")).reset_index()
    series = [("TCF (online)", "blue", "square*", "\\TCF{} (online)"),
              ("GBDT-Fuse (cumulative)", "red!70!black", "diamond*", "GBDT-Fuse (daily refit)"),
              ("WeightedVote-a (frozen)", "black!55", "x", "WeightedVote-a (frozen)"),
              ("Voting", "orange", "o", "Voting"),
              ("CRH", "teal", "triangle*", "CRH")]
    out = ["\\begin{tikzpicture}"]
    for i, ds in enumerate(["flight", "stock"]):
        sub = g[g.dataset == ds]
        if not len(sub):
            continue
        pos = "" if i == 0 else "at={(0,-3.15cm)},"
        out.append(f"""\\begin{{axis}}[{pos}
  width=0.52\\columnwidth, height=3.0cm, scale only axis,
  xlabel={{day}}, ylabel={{accuracy}},
  xmin=0, xmax={int(sub.t.max())+1},
  ymin={max(0.3, sub.acc.min()-0.03):.2f}, ymax={min(1.0, sub.acc.max()+0.03):.2f},
  title={{\\textsc{{{DSN[ds]}}}}}, title style={{yshift=-1.2ex, font=\\scriptsize}},
  label style={{font=\\scriptsize}}, tick label style={{font=\\tiny}},
  legend style={{font=\\tiny, at={{(1.02,1.0)}}, anchor=north west,
                 draw=none, fill=none, row sep=-1pt}},
  grid=major, grid style={{dotted, black!25}},
]""")
        for m, col, mk, lab in series:
            s2 = sub[sub.method == m].sort_values("t")
            if not len(s2):
                continue
            pts = "".join(f"({int(r.t)},{r.acc:.4f})" for r in s2.itertuples()
                          if np.isfinite(r.acc))
            out.append(f"\\addplot[{col}, thick, mark={mk}, mark size=0.8pt] "
                       f"coordinates {{{pts}}};")
            if i == 0:
                out.append(f"\\addlegendentry{{{lab}}}")
        out.append("\\end{axis}")
    out.append("\\end{tikzpicture}")
    return "\n".join(out)


def sweep_fig():
    s = pd.read_csv(f"{RES}/sensitivity.csv")
    c = pd.read_csv(f"{RES}/coverage.csv")
    ps = s[s.knob == "p"].groupby(["dataset", "value"]).acc.mean().reset_index()
    out = ["\\begin{tikzpicture}"]
    out.append("""\\begin{axis}[
  width=0.40\\columnwidth, height=2.7cm, scale only axis,
  xlabel={exponent $p$}, ylabel={accuracy},
  xmode=log, log basis x=2, xtick={1,2,4,8,16,32},
  xticklabels={1,2,4,8,16,$\\infty$}, xmin=0.85, xmax=38,
  label style={font=\\scriptsize}, tick label style={font=\\tiny},
  legend style={font=\\tiny, at={(0.03,0.03)}, anchor=south west,
                draw=none, fill=none, row sep=-1pt},
  grid=major, grid style={dotted, black!25},
]""")
    for ds, col, mk in [("flight", "blue", "square*"), ("stock", "red!70!black", "diamond*"),
                        ("book", "teal", "triangle*")]:
        sub = ps[ps.dataset == ds].sort_values("value")
        if not len(sub):
            continue
        pts = "".join(f"({32 if not np.isfinite(r.value) else r.value:g},{r.acc:.4f})"
                      for r in sub.itertuples())
        out.append(f"\\addplot[{col}, thick, mark={mk}, mark size=1.1pt] "
                   f"coordinates {{{pts}}};")
        out.append(f"\\addlegendentry{{\\textsc{{{DSN[ds]}}}}}")
    out.append("\\end{axis}")
    cg = c.groupby(["dataset", "thr"]).agg(cov=("coverage", "mean"),
                                           acc=("acc", "mean")).reset_index()
    out.append("""\\begin{axis}[at={(0.52\\columnwidth,0)},
  width=0.40\\columnwidth, height=2.7cm, scale only axis,
  xlabel={coverage}, ylabel={accuracy},
  xmin=0.3, xmax=1.02,
  label style={font=\\scriptsize}, tick label style={font=\\tiny},
  grid=major, grid style={dotted, black!25},
]""")
    for ds, col, mk in [("flight", "blue", "square*"), ("stock", "red!70!black", "diamond*"),
                        ("book", "teal", "triangle*")]:
        sub = cg[cg.dataset == ds].sort_values("cov")
        if not len(sub):
            continue
        pts = "".join(f"({r.cov:.4f},{r.acc:.4f})" for r in sub.itertuples()
                      if np.isfinite(r.acc) and r.cov > 0.3)
        out.append(f"\\addplot[{col}, thick, mark={mk}, mark size=1.1pt] "
                   f"coordinates {{{pts}}};")
    out.append("\\end{axis}")
    out.append("\\end{tikzpicture}")
    return "\n".join(out)



# --------------------------------------------------------------------------


if __name__ == "__main__":
    w("tab_corpora.tex", corpora_table())
    if os.path.exists(f"{RES}/main_accuracy.csv"):
        w("tab_main.tex", main_table())
    if os.path.exists(f"{RES}/ablation.csv"):
        w("tab_ablation.tex", ablation_table())
    if os.path.exists(f"{RES}/scale.csv"):
        w("tab_scale.tex", scale_table())
    if os.path.exists(f"{RES}/budget.csv"):
        w("fig_budget.tex", budget_fig())
    if os.path.exists(f"{RES}/online_stream.csv"):
        w("fig_stream.tex", stream_fig())
    if os.path.exists(f"{RES}/sensitivity.csv"):
        w("fig_sweep.tex", sweep_fig())
