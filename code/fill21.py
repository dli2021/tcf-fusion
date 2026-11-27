"""Fill every @TOKEN@ of the working source from the result CSVs and inline the
table fragments, producing a single self-contained .tex.

Usage: python fill21.py <work.tex> <out.tex>
"""
from __future__ import annotations
import json
import os
import re
import sys
import numpy as np
import pandas as pd

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.paths import RES as R, ASSETS as PAPER  # noqa: E402
UNSUP = ["Voting", "TruthFinder", "Accu", "PopAccu", "Investment",
         "PooledInvest", "3-Estimates", "CRH", "CATD"]
DSN = {"flight": "Flight", "stock": "Stock", "book": "Book"}
T = {}


def f3(x):
    return f"{x:.3f}"


def pts(x):
    v = 100 * x
    return "0.0" if abs(v) < 0.05 else f"{v:.1f}"


def num(x, d=1):
    return f"{x:.{d}f}"


# ------------------------------------------------------------ main table
def main_numbers():
    m = pd.read_csv(f"{R}/main_accuracy.csv")
    cl = pd.read_csv(f"{R}/cam_cluster.csv").set_index("dataset")
    ceil = pd.read_csv(f"{R}/cam_corpora.csv").set_index("dataset")
    speeds = {}
    for ds, P in (("flight", "FL"), ("stock", "ST"), ("book", "BK")):
        g = m[m.dataset == ds].set_index("method")
        tcf = g.loc["TCF"]
        uns = g.loc[[u for u in UNSUP if u in g.index]]
        T[f"{P}_TCF"] = f3(tcf.acc)
        T[f"{P}_TCF2"] = f"{tcf.acc:.2f}"
        T[f"{P}_GAINU"] = pts(tcf.acc - uns.acc.max())
        T[f"{P}_VOTE"] = f"{g.loc['Voting'].acc:.2f}"
        T[f"{P}_NOADJ"] = f"{g.loc['TCF (no adj.)'].acc:.2f}"
        T[f"{P}_CEILPCT"] = f"{100 * tcf.acc / ceil.loc[ds, 'candidate_recall']:.0f}"
        T[f"{P}_GAIN_WV"] = pts(g.loc["WeightedVote"].acc - g.loc["Voting"].acc)
        T[f"{P}_GAIN_WVA"] = pts(g.loc["WeightedVote-a"].acc - g.loc["WeightedVote"].acc)
        T[f"{P}_GAIN_EXP"] = pts(tcf.acc - g.loc["WeightedVote-a"].acc)
        speeds[ds] = g.loc["GBDT-Fuse"].secs / tcf.secs
        c = cl.loc[ds]
        sig = c.lo > 0 or c.hi < 0
        if not sig:
            T[f"{P}_GBDT_VERDICT"] = "statistically indistinguishable"
        elif c["diff"] > 0:
            T[f"{P}_GBDT_VERDICT"] = "significantly less accurate"
        else:
            T[f"{P}_GBDT_VERDICT"] = f"{pts(-c['diff'])} points more accurate"
        T[f"{P}_BESTU"] = uns.acc.idxmax()
    lo, hi = min(speeds.values()), max(speeds.values())
    T["SPEED_RANGE"] = f"{lo:.1f} to {hi:.1f}"
    T["SPEED_SENTENCE"] = (
        f"{speeds['flight']:.1f}, {speeds['stock']:.1f}, and {speeds['book']:.1f} "
        "times faster than the learned fuser on the three corpora, including its "
        "own cross-fitting.")
    # unsupervised sentence
    parts = []
    for ds in ("flight", "stock", "book"):
        g = m[m.dataset == ds].set_index("method")
        v = g.loc["Voting"].acc
        better = [u for u in UNSUP[1:] if g.loc[u].acc > v + 0.0005]
        best = max(UNSUP[1:], key=lambda u: g.loc[u].acc)
        if not better:
            parts.append(f"on \\textsc{{{DSN[ds]}}} none of the eight beats voting "
                         f"({f3(v)})")
        else:
            parts.append(f"on \\textsc{{{DSN[ds]}}} {len(better)} of the eight beat "
                         f"voting ({f3(v)}), the best by "
                         f"{pts(g.loc[best].acc - v)} points ({best})")
    T["RQ1_UNSUP_SENTENCE"] = "; ".join(parts) + "."
    # vs strongest baseline
    vs = []
    for ds in ("flight", "stock", "book"):
        c = cl.loc[ds]
        sig = c.lo > 0 or c.hi < 0
        word = ("ahead" if c["diff"] > 0 else "behind") if sig else "level with no detectable difference"
        if sig:
            vs.append(f"{word} of {c.baseline} on \\textsc{{{DSN[ds]}}} by "
                      f"{pts(abs(c['diff']))} points")
        else:
            vs.append(f"level with {c.baseline} on \\textsc{{{DSN[ds]}}} (no "
                      "significant difference)")
    T["RQ1_VS_BEST_SENTENCE"] = ", ".join(vs[:-1]) + ", and " + vs[-1] + "."
    eight = []
    for ds in ("flight", "stock", "book"):
        g = m[m.dataset == ds].set_index("method")
        eight.append(g.loc["TCF"].acc - g.loc[UNSUP].acc.max())
    T["CONC_RANGE"] = f"{100*min(eight):.0f} to {100*max(eight):.0f}"


# ------------------------------------------------------------ budget
def budget_numbers():
    b = pd.read_csv(f"{R}/budget.csv")
    g = b.groupby(["dataset", "method", "budget"]).acc.agg(["mean", "std"])
    wins, tot, exc = 0, 0, []
    for ds, P in (("flight", "FL"), ("stock", "ST")):
        t = g.loc[(ds, "TCF")]["mean"]
        span = t.loc[800] - t.loc[0]
        T[f"{P}_R10"] = f"{100 * (t.loc[10] - t.loc[0]) / span:.0f}"
        T[f"{P}_R50"] = f"{100 * (t.loc[50] - t.loc[0]) / span:.0f}"
        sd = g.loc[(ds, "TCF")]["std"]
        T[f"{P}_SD10"] = f"{sd.loc[10]:.3f}"
        T[f"{P}_SD200"] = f"{sd.loc[200]:.3f}"
        T[f"{P}_TCF10"] = f3(t.loc[10])
        T[f"{P}_GBDT10"] = f"{g.loc[(ds, 'GBDT-Fuse', 10)]['mean']:.3f}"
        T[f"{P}_SP10"] = f"{g.loc[(ds, 'SourcePriority', 10)]['mean']:.3f}"
        p1 = g.loc[(ds, "TCF (p=1)")]["mean"]
        pi = g.loc[(ds, "TCF (p=inf)")]["mean"]
        T[f"{P}_P110"], T[f"{P}_PINF10"] = f3(p1.loc[10]), f3(pi.loc[10])
        T[f"{P}_P1800"], T[f"{P}_PINF800"] = f3(p1.loc[800]), f3(pi.loc[800])
        for bb in t.index:
            if bb == 0:
                continue
            tot += 1
            best_end = max(p1.loc[bb], pi.loc[bb])
            if t.loc[bb] >= best_end - 1e-9:
                wins += 1
            else:
                exc.append(f"\\textsc{{{DSN[ds]}}} at $B={bb}$, "
                           f"{best_end - t.loc[bb]:.3f} below the better endpoint")
    T["ENDPOINT_SENTENCE"] = (
        f"the cross-fitted operator is at or above the better endpoint at {wins} of "
        f"the {tot} labelled budgets" +
        ("" if not exc else ", the exception being " + "; ".join(exc)) + ".")


def coverage_numbers():
    c = pd.read_csv(f"{R}/cam_coverage.csv")
    g = c.groupby(["dataset", "B"]).mean(numeric_only=True)
    for ds, P in (("flight", "FL"), ("stock", "ST")):
        r = g.loc[(ds, 200)]
        T[f"{P}_COV200"] = f"{100 * r.frac_cells_ge1:.0f}"
        T[f"{P}_MED200"] = f"{r.median_n:.0f}"
        T[f"{P}_FALLBACK"] = f"{r['attrs'] - r['attrs_own_p']:.1f}"
    T["BK_UNCOV25"] = f"{100 * (1 - g.loc[('book', 25)].frac_cells_ge1):.0f}"


def stream_numbers():
    o = pd.read_csv(f"{R}/online_stream.csv")
    d = o.groupby(["dataset", "method", "t"]).apply(
        lambda x: np.average(x.acc, weights=x.n), include_groups=False).unstack(1)
    decay = []
    for ds, P in (("flight", "FL"), ("stock", "ST")):
        x = d.loc[ds]
        late = x[x.index >= x.index.max() * 0.5]
        # second-half means weighted like run_online's summary
        sub = o[(o.dataset == ds)]
        sub = sub[sub.t >= sub.t.max() * 0.5]
        mean = sub.groupby("method").apply(
            lambda y: np.average(y.acc, weights=y.n), include_groups=False)
        T[f"{P}_ON_TCF"] = f3(mean["TCF (online)"])
        T[f"{P}_ON_GBDT"] = f3(mean["GBDT-Fuse (cumulative)"])
        T[f"{P}_ON_FROZEN"] = f3(mean["WeightedVote-a (frozen)"])
        others = [c for c in x.columns if not c.startswith("TCF") and "GBDT" not in c]
        win = (x["TCF (online)"] >= x[others].max(1)).iloc[1:]
        T[f"{P}_ON_DAYS"] = f"{int(win.sum())} of {len(win)}"
        decay.append(abs(mean["TCF (online, decay)"] - mean["TCF (online)"]))
    T["DECAY_DIFF"] = f"{np.ceil(max(decay) * 1e4) / 1e4:.4f}"


def ablation_numbers():
    a = pd.read_csv(f"{R}/ablation.csv").groupby(["dataset", "variant"]).acc.mean()
    s = pd.read_csv(f"{R}/sensitivity.csv")

    def loss(ds, v):
        return pts(a.loc[(ds, "TCF (full)")] - a.loc[(ds, v)])
    T["ST_ABL_SRC"] = loss("stock", "trust per source only")
    T["ST_ABL_P1"] = loss("stock", "fixed p = 1")
    T["BK_ABL_P1"] = loss("book", "fixed p = 1")
    T["ST_ABL_PINF"] = loss("stock", "fixed p = inf")
    rng = {}
    for ds in ("flight", "stock", "book"):
        r = 0.0
        for k in ("prior", "delta", "folds") + (("kappa",) if ds != "book" else ()):
            q = s[(s.dataset == ds) & (s.knob == k)].groupby("value").acc.mean()
            r = max(r, q.max() - q.min())
        rng[ds] = r
    T["SENS_FS"] = pts(max(rng["flight"], rng["stock"]))
    T["SENS_BK"] = pts(rng["book"])
    # selected exponents
    ps = pd.read_csv(f"{R}/pselect.csv")
    fl = ps[ps.dataset == "flight"]
    sa = fl[fl.attr == "sched_arr"].p.replace(np.inf, 999).astype(int)
    cnt = sa.value_counts().sort_index()
    T["PSEL_FL_SCHEDARR"] = ", ".join(
        ("$\\infty$" if v == 999 else f"${v}$") + f" ({n}$\\times$)" for v, n in cnt.items())
    oth = fl[fl.attr != "sched_arr"].p
    T["PSEL_FL_HIGH"] = str(int((oth >= 8).sum()))
    # fixed-p oracle vs cross-fitted
    fp = s[s.knob == "p"].groupby(["dataset", "value"]).acc.mean()
    bk = fp.loc["book"]
    T["BK_BESTP"] = "\\infty" if not np.isfinite(bk.idxmax()) else f"{bk.idxmax():g}"
    T["BK_BESTP_ACC"] = f3(bk.max())
    T["BK_TCF"] = f3(a.loc[("book", "TCF (full)")])
    T["ST_XFIT_GAIN"] = pts(a.loc[("stock", "TCF (full)")] - fp.loc["stock"].max())
    gr = pd.read_csv(f"{R}/cam_grid.csv").groupby(["dataset", "grid"]).acc.mean()
    for ds, P in (("flight", "FL"), ("stock", "ST"), ("book", "BK")):
        dlt = gr.loc[(ds, "extended")] - gr.loc[(ds, "default")]
        T[f"GRID_{P}"] = f"${dlt:+.3f}$"


def case_numbers():
    d = pd.read_csv(f"{R}/casestudy_flight.csv", index_col=0)
    T["CASE_MEDSPREAD"] = f"{d.spread.median():.2f}"
    T["CASE_FRAC04"] = f"{100 * (d.spread > 0.4).mean():.0f}"
    keys = ["sched_dep", "sched_arr", "dep_gate", "arr_gate", "act_dep", "act_arr"]
    pretty = {"sched_dep": "scheduled departure", "sched_arr": "scheduled arrival",
              "dep_gate": "departure gate", "arr_gate": "arrival gate",
              "act_dep": "actual departure", "act_arr": "actual arrival"}
    top = d.sort_values("spread", ascending=False).iloc[0]
    hi = [k for k in keys if top[k] >= 0.8]
    lo = [k for k in keys if top[k] <= 0.3]

    def lst(ks):
        names = [pretty[k] for k in ks]
        vals = ", ".join(f"{top[k]:.2f}" for k in ks)
        return (", ".join(names[:-1]) + (" and " if len(names) > 1 else "")
                + names[-1]), vals
    a, av = lst(hi)
    b, bv = lst(lo) if lo else ("", "")
    T["CASE_SENTENCE"] = (f"$S_1$, a large flight tracker, is almost always right on "
                          f"the {a} ({av})" +
                          (f" but rarely agrees with the airline on the {b} ({bv}), a "
                           "pattern consistent with a time-zone or format convention "
                           "the canonicalizer cannot undo." if lo else "."))


def dup_numbers():
    d = pd.read_csv(f"{R}/cam_dup.csv").groupby(["method", "fidelity", "k"]).acc.mean()

    def at(m, k, f=1.0):
        return d.loc[(m, 1.0, 1)] if k == 1 else d.loc[(m, f, k)]
    T["DUP_LOSS_VOTE"] = pts(at("Voting", 1) - at("Voting", 64))
    T["DUP_LOSS_WVA"] = pts(at("WeightedVote-a", 1) - at("WeightedVote-a", 64))
    T["DUP_LOSS_P1"] = pts(at("TCF (p=1)", 1) - at("TCF (p=1)", 64))
    T["DUP_P1_LOSS"] = max(T["DUP_LOSS_VOTE"], T["DUP_LOSS_WVA"], T["DUP_LOSS_P1"],
                           key=float)
    dev = max(abs(at("TCF", k, f) - at("TCF", 1))
              for f in (1.0, 0.9, 0.7, 0.5) for k in (4, 16, 64)
              if (("TCF", f, k) in d.index))
    T["DUP_TCF_DEV"] = f"{dev:.3f}"
    T["DUP_GBDT64"] = f3(at("GBDT-Fuse", 64))
    T["DUP_UNSEEN64"] = f3(at("TCF, copies unseen", 64))
    T["DUP_CAUTIOUS64"] = f3(at("TCF, copies unseen, cautious entry", 64))


def scale_numbers():
    s = pd.read_csv(f"{R}/scale.csv")
    th = s[s.kind == "throughput"]
    T["THR_MAX"] = f"{th.mrows_s.iloc[-1]:.1f}"
    T["THR_LAST"] = f"{th.mrows_s.iloc[-1]:.1f}"
    T["THR_SECS"] = f"{th.secs.iloc[-1]:.2f}"
    pa = s[s.kind == "partition"]
    T["PART_SPEEDUP"] = f"{pa.speedup.iloc[-1]:.1f}"
    w = json.load(open(f"{R}/cam_wdc.json"))
    T["WDC_MULTI"] = f"{100 * w['multi_frac']:.1f}"


def pk_numbers():
    d = pd.read_csv(f"{R}/cam_pk.csv").groupby(["p", "k"]).acc.mean()

    def loss(p, k):
        return pts(d.loc[(p, 1)] - d.loc[(p, k)])
    T["PK_P1_K4"] = loss(1.0, 4)
    T["PK_P4_K32"] = loss(4.0, 32)
    T["PK_P8_K64"] = loss(8.0, 64)
    dev = max(abs(d.loc[(p, k)] - d.loc[(p, 1)]) for p in (16.0, np.inf)
              for k in (2, 4, 8, 16, 32, 64))
    T["PK_HIGH_DEV"] = f"{dev:.3f}"
    mac = json.load(open(f"{R}/cam_macro.json"))
    for ds, P in (("flight", "FL"), ("stock", "ST")):
        T[f"MAC_{P}_TCF"] = f3(mac[ds]["TCF"]["macro"])
        T[f"MAC_{P}_GBDT"] = f3(mac[ds]["GBDT-Fuse"]["macro"])
        T[f"MAC_{P}_TCFW"] = f3(mac[ds]["TCF"]["worst"])
        T[f"MAC_{P}_VOTEW"] = f3(mac[ds]["Voting"]["worst"])
    m = pd.read_csv(f"{R}/main_accuracy.csv")
    r = m[(m.dataset == "flight") & (m.method == "TCF")].iloc[0]
    T["FL_FACTBOOT"] = (f"$\\Delta={r.diff_best:+.3f}$, "
                        f"$[{r.ci_lo:+.3f},{r.ci_hi:+.3f}]$")


def example_table():
    e = json.load(open(f"{R}/cam_example.json"))
    # a tab in the stored caption is a \t that was eaten on the way in
    e["caption"] = e["caption"].replace(chr(9), chr(92) + "t")
    rows = []
    for r in e["rows"]:
        mark = "\\textbf{" + r["value"] + "}" if r["gold"] else r["value"]
        rows.append(f"{mark} & {r['sites']} & {r['n']} & {r['w1']:.2f} & "
                    f"{r['w2']:.2f} & {r['wsel']:.4f} \\\\")
    body = "\n".join(rows)
    pstr = "\\infty" if e["p"] == "inf" else e["p"]
    return f"""\\begin{{table}}[t]
\\footnotesize
\\caption{{{e['caption']} Scores are $W_p$ of \\cref{{eq:Wp}} with the trust
weights learned from $200$ adjudicated facts; bold is the airline's value.}}
\\label{{tab:example}}
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{@{{}}lp{{0.40\\columnwidth}}rrrr@{{}}}}
\\toprule
Value & Claiming sites (trust) & $n$ & $W_1$ & $W_2$ & $W_{{{pstr}}}$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def main(work, out):
    main_numbers(); budget_numbers(); coverage_numbers(); stream_numbers()
    ablation_numbers(); case_numbers(); dup_numbers(); scale_numbers()
    pk_numbers()
    tex = open(work, encoding="utf-8").read()
    tabs = {"TAB_CORPORA": "tab_corpora", "TAB_MAIN": "tab_main",
            "TAB_COVERAGE": "tab_coverage", "TAB_ABLATION": "tab_ablation",
            "TAB_CASE": "tab_case", "TAB_SYBIL": "tab_sybil", "TAB_SCALE": "tab_scale"}
    for k, f in tabs.items():
        T[k] = open(os.path.join(PAPER, f + ".tex"), encoding="utf-8").read().strip()
    T["EXAMPLE_TABLE"] = example_table().strip()
    # drop the working-source header comment
    tex = re.sub(r"\A(%[^\n]*\n)+", "%% " + os.path.basename(out) +
                 ": single self-contained source.\n", tex)
    for k, v in T.items():
        tex = tex.replace(f"@{k}@", v)
    left = sorted(set(re.findall(r"@[A-Z0-9_]+@", tex)))
    if left:
        raise SystemExit("unfilled tokens: " + " ".join(left))
    open(out, "w", encoding="utf-8", newline="\n").write(tex)
    json.dump({k: v for k, v in T.items() if not k.startswith(("TAB_", "EXAMPLE"))},
              open(os.path.join(PAPER, "numbers21.json"), "w"), indent=1)
    print("wrote", out, "with", len(T), "tokens")


if __name__ == "__main__":
    main(*sys.argv[1:3])
