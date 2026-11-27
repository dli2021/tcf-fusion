"""Canonicalize the three labelled corpora and print the statistics of Table 3.

Reads the downloaded raw files from <root>/data/raw (see README) and writes the
claim and gold tables that every runner consumes into <root>/data/proc.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import datasets as ds  # noqa: E402
from lib.fusion import Problem  # noqa: E402
from lib.paths import PROC, RAW  # noqa: E402

LOADERS = [("flight", ds.load_flight), ("stock", ds.load_stock),
           ("book", ds.load_book)]
PRETTY = {"flight": "Flight", "stock": "Stock", "book": "Book"}
GOLD_ORIGIN = {"flight": "operating airlines", "stock": "exchange site",
               "book": "hand transcription"}


def main():
    if not os.path.isdir(RAW):
        raise SystemExit("raw corpora not found under %s; see README" % RAW)
    rows = []
    for name, load in LOADERS:
        claims, gold = load()
        claims.to_parquet(f"{PROC}/{name}_claims.parquet", index=False)
        gold.to_parquet(f"{PROC}/{name}_gold.parquet", index=False)
        P = Problem(claims, gold)
        n_claims = len(claims.drop_duplicates(["day", "obj", "attr", "src"]))
        rows.append(dict(
            corpus=PRETTY[name],
            sources=claims.src.nunique(),
            facts=len(claims.groupby(["day", "obj", "attr"])),
            claims=n_claims,
            attrs=claims.attr.nunique(),
            days=claims.day.nunique(),
            gold=P.G,
            gold_origin=GOLD_ORIGIN[name]))
        print("[%s] wrote %s_claims.parquet (%d rows) and %s_gold.parquet (%d rows)"
              % (name, name, len(claims), name, len(gold)), flush=True)

    t = pd.DataFrame(rows)
    print("\nTable 3 (the Wdc row is produced by prep_wdc.py):")
    print(t.to_string(index=False))
    t.to_csv(f"{PROC}/corpora_stats.csv", index=False)


if __name__ == "__main__":
    main()
