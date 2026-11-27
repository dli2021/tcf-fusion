"""Qualitative view of the learned trust table (per-source, per-attribute)."""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.fusion import Problem, source_stats
from lib.tcf import fit_trust

from lib.paths import PROC, RES  # noqa: E402


def main(ds="flight", B=200, seeds=5):
    P = Problem(pd.read_parquet(f"{PROC}/{ds}_claims.parquet"),
                pd.read_parquet(f"{PROC}/{ds}_gold.parquet"))
    W = np.zeros((P.S, P.A))
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        sel = rng.choice(P.G, size=min(B, P.G // 4), replace=False)
        w, _, _ = fit_trust(P, P.gold_fact[sel], kind="mean", kappa=0.0)
        W += w / seeds
    df = pd.DataFrame(W, index=P.sources, columns=P.attrs)
    df["mean"] = df.mean(axis=1)
    df["spread"] = df[list(P.attrs)].max(axis=1) - df[list(P.attrs)].min(axis=1)
    n_claims = pd.Series(P.src_nclaims, index=P.sources)
    df["claims"] = n_claims
    df = df.sort_values("spread", ascending=False)
    df.to_csv(f"{RES}/casestudy_{ds}.csv")
    pd.set_option("display.width", 250)
    print(df.round(3).head(12).to_string())
    print()
    print("largest per-attribute spread: %.3f (%s)" % (df.spread.iloc[0], df.index[0]))
    print("median spread: %.3f" % df.spread.median())
    print("fraction of sources with spread > 0.2: %.2f" % (df.spread > 0.2).mean())
    print("fraction with spread > 0.4: %.2f" % (df.spread > 0.4).mean())


if __name__ == "__main__":
    main(*(sys.argv[1:] or []))
