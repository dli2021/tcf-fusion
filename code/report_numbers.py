"""Print every scalar quoted in the prose of the paper, computed from the result
files by the same functions that filled the paper.

Usage:  python report_numbers.py            (prints, and writes results/numbers.json)
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fill21 as F  # noqa: E402
from lib.paths import RES  # noqa: E402

STEPS = [("Accuracy, timing and clustered bootstrap (Table 4, abstract)", F.main_numbers),
         ("Adjudication budget (Figure 2)", F.budget_numbers),
         ("Per-cell coverage (Table 5)", F.coverage_numbers),
         ("Streaming (Figure 3)", F.stream_numbers),
         ("Ablations, sensitivity, exponent selection (Table 6, Figure 4)",
          F.ablation_numbers),
         ("Learned trust table (Table 7)", F.case_numbers),
         ("Duplicated sources (Table 8)", F.dup_numbers),
         ("Throughput (Table 9)", F.scale_numbers),
         ("Fixed exponent against copies (Figure 5)", F.pk_numbers)]


def main():
    out = {}
    for title, fn in STEPS:
        before = set(F.T)
        fn()
        new = [k for k in F.T if k not in before]
        print("\n" + title + "\n" + "-" * len(title))
        for k in new:
            print(f"  {k:<28} {F.T[k]}")
            out[k] = F.T[k]
    json.dump(out, open(os.path.join(RES, "numbers.json"), "w"), indent=1)
    print(f"\n{len(out)} numbers written to results/numbers.json")


if __name__ == "__main__":
    main()
