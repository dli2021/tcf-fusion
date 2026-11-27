"""RQ3: streaming evaluation under real source-quality drift.

Day t is predicted from evidence strictly earlier than day t.  After the
prediction, a small per-day adjudication budget is revealed and folded into the
trust state.  Baselines receive the same stream and the same budget.
"""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.fusion import (Problem, m_vote, m_crh, m_catd, m_accu, m_truthfinder,
                        m_weighted_vote_attr, m_gbdt)
from lib.online import online_tcf, online_static, online_batch_unsup

from lib.paths import PROC, RES  # noqa: E402


def load(name):
    c = pd.read_parquet(f"{PROC}/{name}_claims.parquet")
    g = pd.read_parquet(f"{PROC}/{name}_gold.parquet")
    return Problem(c, g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="flight,stock")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default="online")
    args = ap.parse_args()

    rows = []
    for ds in args.datasets.split(","):
        P = load(ds)
        print(f"[{ds}] days={len(P.days)} gold={P.G}", flush=True)
        for seed in range(args.seeds):
            runs = {}
            for nm, fn in [("Voting", m_vote), ("CRH", m_crh), ("CATD", m_catd),
                           ("Accu", m_accu), ("TruthFinder", m_truthfinder)]:
                runs[nm] = online_batch_unsup(P, fn)
            runs["WeightedVote-a (cumulative)"] = online_static(
                P, m_weighted_vote_attr, args.budget, seed, cumulative=True)
            runs["WeightedVote-a (frozen)"] = online_static(
                P, m_weighted_vote_attr, args.budget, seed, cumulative=False,
                warm_days=3)
            runs["GBDT-Fuse (cumulative)"] = online_static(
                P, m_gbdt, args.budget, seed, cumulative=True)
            r, st = online_tcf(P, args.budget, p="auto", seed=seed, kind="mean",
                               dual=False, lam_slow=0.0, lam_fast=0.7)
            runs["TCF (online)"] = r
            r, st = online_tcf(P, args.budget, p="auto", seed=seed, kind="mean",
                               dual=False, lam_slow=0.05, lam_fast=0.7)
            runs["TCF (online, decay)"] = r
            r, st = online_tcf(P, args.budget, p=1.0, seed=seed, kind="mean",
                               dual=False, lam_slow=0.0, lam_fast=0.7)
            runs["TCF (online, p=1)"] = r
            print(f"  seed {seed} done", flush=True)
            for nm, rr in runs.items():
                for d in rr:
                    rows.append(dict(dataset=ds, method=nm, seed=seed, **d))
    df = pd.DataFrame(rows)
    df.to_csv(f"{RES}/{args.tag}_stream.csv", index=False)
    piv = df.groupby(["dataset", "method"]).apply(
        lambda x: pd.Series(dict(
            overall=np.average(x.acc, weights=x.n),
            late=np.average(x[x.t >= x.t.max() * 0.5].acc,
                            weights=x[x.t >= x.t.max() * 0.5].n))),
        include_groups=False)
    print(piv.round(4).to_string())
    piv.to_csv(f"{RES}/{args.tag}_summary.csv")


if __name__ == "__main__":
    main()
