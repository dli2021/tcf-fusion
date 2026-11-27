"""Label efficiency: accuracy as a function of the adjudication budget."""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.fusion import (Problem, eval_vector, m_vote, m_crh, m_catd,
                        m_truthfinder, m_weighted_vote, m_weighted_vote_attr,
                        m_gbdt, m_source_priority, m_logodds_vote)
from lib.tcf import tcf

from lib.paths import PROC, RES  # noqa: E402
BUDGETS = [0, 10, 25, 50, 100, 200, 400, 800]


def load(name):
    return Problem(pd.read_parquet(f"{PROC}/{name}_claims.parquet"),
                   pd.read_parquet(f"{PROC}/{name}_gold.parquet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="flight,stock")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default="budget")
    args = ap.parse_args()
    rows, psel = [], []
    for ds in args.datasets.split(","):
        P = load(ds)
        vote_cache = m_vote(P)
        print("==", ds, flush=True)
        for B in BUDGETS:
            if B > P.G // 3:
                continue
            for seed in range(args.seeds):
                rng = np.random.default_rng(1000 + seed)
                vote_pred = vote_cache
                sel = rng.choice(P.G, size=max(B, 1), replace=False)
                lab = P.gold_fact[sel] if B else np.array([], dtype=np.int64)
                tmask = np.ones(P.G, dtype=bool)
                if B:
                    tmask[sel] = False
                res = {}
                # the unsupervised methods are flat in B (see Table 3), so
                # only plain voting is carried through the sweep as a reference
                res["Voting"] = vote_pred
                res["SourcePriority"] = m_source_priority(P, label_facts=lab)
                res["WeightedVote"] = m_weighted_vote(P, label_facts=lab)
                res["WeightedVote-a"] = m_weighted_vote_attr(P, label_facts=lab)
                # accuracy is only read on gold facts, so scoring is
                # restricted to them; this does not change the result
                res["GBDT-Fuse"] = m_gbdt(P, label_facts=lab, seed=seed,
                                          eval_facts=P.gold_fact)
                res["LogOdds-Vote"] = m_logodds_vote(P, label_facts=lab)
                pr, ex = tcf(P, label_facts=lab, kind="auto",
                             bootstrap=(B == 0), seed=seed, return_extra=True)
                res["TCF"] = pr
                psel.append(dict(dataset=ds, budget=B, seed=seed,
                                 kind=ex["kind"],
                                 p_med=float(np.median(ex["p_attr"])),
                                 p_geo=float(np.exp(np.mean(np.log(
                                     np.minimum(ex["p_attr"], 32.0)))))))
                res["TCF (p=1)"] = tcf(P, label_facts=lab, kind="mean", p=1.0,
                                       bootstrap=(B == 0), seed=seed)
                res["TCF (p=inf)"] = tcf(P, label_facts=lab, kind="mean",
                                         p=np.inf, bootstrap=(B == 0), seed=seed)
                for m, pred in res.items():
                    rows.append(dict(dataset=ds, budget=B, seed=seed, method=m,
                                     acc=float(eval_vector(P, pred)[tmask].mean())))
            cur = pd.DataFrame(rows)
            cur = cur[(cur.dataset == ds) & (cur.budget == B)]
            print("  B=%4d " % B + " ".join(
                "%s=%.4f" % (m, g.acc.mean()) for m, g in cur.groupby("method")),
                flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/{args.tag}.csv", index=False)
    pd.DataFrame(psel).to_csv(f"{RES}/{args.tag}_pselect.csv", index=False)
    print("written")


if __name__ == "__main__":
    main()
