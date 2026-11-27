"""LaTeX table: learned per-(source, attribute) trust on Flight, anonymized."""
from __future__ import annotations
import numpy as np
import pandas as pd

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.paths import RES, ASSETS  # noqa: E402
COLS = [("sched_dep", "s.dep"), ("sched_arr", "s.arr"),
        ("dep_gate", "d.gate"), ("arr_gate", "a.gate"),
        ("act_dep", "a.dep"), ("act_arr", "a.arr")]
KEYS = [c for c, _ in COLS]


def case_table(n_distinct=3):
    d = pd.read_csv(f"{RES}/casestudy_flight.csv", index_col=0)
    d = d.sort_values("spread", ascending=False)
    sig = {name: tuple(np.round(row[KEYS].values, 3)) for name, row in d.iterrows()}
    keep, seen = [], []
    for name in d.index:
        if sig[name] in seen:
            continue
        seen.append(sig[name])
        keep.append((name, False))
        if len(keep) >= n_distinct:
            break
    # add one exact mirror of the first kept source, if any
    first = keep[0][0]
    for name in d.index:
        if name != first and sig[name] == sig[first]:
            keep.append((name, True))
            break
    # and one low-spread source for contrast
    lo = d.sort_values("spread").index[0]
    if sig[lo] not in [sig[k] for k, _ in keep]:
        keep.append((lo, False))

    lines = []
    for i, (name, mirror) in enumerate(keep):
        row = d.loc[name]
        lab = "$S_%d$" % (i + 1)
        if mirror:
            lab = "$S_%d$\\,$^{\\dagger}$" % (i + 1)
        cells = ["%.2f" % row[c] for c in KEYS]
        lines.append(lab + " & " + " & ".join(cells)
                     + " & %.2f & %.0f\\,K \\\\" % (row["spread"],
                                                    row["claims"] / 1e3))
    body = "\n".join(lines)
    hdr = " & ".join(lbl for _, lbl in COLS)
    med = float(d.spread.median())
    f04 = float((d.spread > 0.4).mean())
    head = (
        "\\begin{table}[t]\n\\footnotesize\n"
        "\\caption{Learned trust (posterior mean, $B=200$, five seeds) for "
        "\\textsc{Flight} sites, anonymized. Columns are scheduled and actual "
        "departure and arrival and the two gates. Reliability is an "
        "attribute-level property: the median source varies by %.2f between its "
        "best and worst attribute and %.0f\\%% of sources vary by more than "
        "$0.4$. $^{\\dagger}$ marks a site whose trust vector is numerically "
        "identical to $S_1$, consistent with a mirror.}\n" % (med, 100 * f04) +
        "\\label{tab:case}\n"
        "\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}lcccccccr@{}}\n\\toprule\n"
        "Site & " + hdr + " & spread & claims \\\\\n\\midrule\n")
    foot = "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    return head + body + foot


if __name__ == "__main__":
    out = f"{ASSETS}/tab_case.tex"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(case_table())
    print("wrote tab_case.tex")
