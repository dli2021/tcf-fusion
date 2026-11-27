"""RQ1/RQ2: accuracy of every method on the externally-labelled corpora.

Protocol
    * Adjudication sample of B facts drawn at random from the gold facts.
    * Every supervised method and every iterative baseline receives exactly the
      same adjudicated facts (iterative baselines clamp them as known truth).
    * Evaluation is on the remaining gold facts, disjoint from the sample.
    * Several seeds; paired bootstrap over facts for CIs and a paired test
      against the strongest baseline.
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.fusion import (Problem, eval_vector, m_vote, m_truthfinder, m_accu,
                        m_popaccu, m_investment, m_pooled_investment,
                        m_three_estimates, m_crh, m_catd, m_source_priority,
                        m_weighted_vote, m_weighted_vote_attr, m_gbdt,
                        m_logodds_vote)
from lib.tcf import tcf

from lib.paths import PROC, RES  # noqa: E402

UNSUP = [
    ("Voting", m_vote),
    ("TruthFinder", m_truthfinder),
    ("Accu", m_accu),
    ("PopAccu", m_popaccu),
    ("Investment", m_investment),
    ("PooledInvest", m_pooled_investment),
    ("3-Estimates", m_three_estimates),
    ("CRH", m_crh),
    ("CATD", m_catd),
]
SUP = [
    ("SourcePriority", m_source_priority),
    ("WeightedVote", m_weighted_vote),
    ("WeightedVote-a", m_weighted_vote_attr),
    ("LogOdds-Vote", m_logodds_vote),
    ("GBDT-Fuse", m_gbdt),
]
OURS = [
    ("TCF (p=1)", dict(p=1.0, kind="mean")),
    ("TCF (p=inf)", dict(p=np.inf, kind="mean")),
    ("TCF (no adj.)", dict(p="auto", kind="mean", no_labels=True)),
    ("TCF", dict(p="auto", kind="auto")),
]


def load(name):
    c = pd.read_parquet(f"{PROC}/{name}_claims.parquet")
    g = pd.read_parquet(f"{PROC}/{name}_gold.parquet")
    return Problem(c, g)


def paired_bootstrap(a, b, n=5000, seed=0, chunk=250):
    """Memory-bounded paired bootstrap over facts."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m = len(d)
    boot = np.empty(n)
    done = 0
    while done < n:
        k = min(chunk, n - done)
        idx = rng.integers(0, m, size=(k, m))
        boot[done:done + k] = d[idx].mean(axis=1)
        done += k
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(p, 1.0))


def run(P, budget, seeds):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        sel = rng.choice(P.G, size=budget, replace=False)
        lab = P.gold_fact[sel]
        tmask = np.ones(P.G, dtype=bool)
        tmask[sel] = False
        for fam, lst in (("unsupervised", UNSUP), ("supervised", SUP)):
            for name, fn in lst:
                t0 = time.perf_counter()
                pred = fn(P, label_facts=lab, seed=seed)
                dt = time.perf_counter() - t0
                v = eval_vector(P, pred)[tmask]
                rows.append(dict(method=name, family=fam, seed=seed,
                                 acc=float(v.mean()), secs=dt, vec=v))
        for name, kw in OURS:
            kw = dict(kw)
            nl = kw.pop("no_labels", False)
            t0 = time.perf_counter()
            pred = tcf(P, label_facts=(None if nl else lab), seed=seed,
                       bootstrap=nl, **kw)
            dt = time.perf_counter() - t0
            v = eval_vector(P, pred)[tmask]
            rows.append(dict(method=name, family="ours", seed=seed,
                             acc=float(v.mean()), secs=dt, vec=v))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="flight,stock,book")
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    all_rows = []
    for ds in args.datasets.split(","):
        t0 = time.time()
        P = load(ds)
        print(f"[{ds}] sources={P.S} facts={P.F} candidates={P.C} "
              f"claims={P.n_claims} gold={P.G} attrs={P.A} days={len(P.days)} "
              f"({time.time()-t0:.1f}s)", flush=True)
        B = min(args.budget, P.G // 4)
        rows = run(P, B, range(args.seeds))
        by = {}
        for r in rows:
            by.setdefault(r["method"], []).append(r)
        summ = []
        for m, rs in by.items():
            summ.append(dict(dataset=ds, method=m, family=rs[0]["family"],
                             acc=float(np.mean([r["acc"] for r in rs])),
                             std=float(np.std([r["acc"] for r in rs])),
                             secs=float(np.mean([r["secs"] for r in rs])),
                             budget=B,
                             vec=np.concatenate([r["vec"] for r in rs])))
        best_base = max([s for s in summ if s["family"] != "ours"],
                        key=lambda s: s["acc"])
        ours = [s for s in summ if s["method"] == "TCF"][0]
        d, lo, hi, pv = paired_bootstrap(ours["vec"], best_base["vec"])
        print(f"  best baseline = {best_base['method']} {best_base['acc']:.4f} | "
              f"TCF {ours['acc']:.4f} | diff {d:+.4f} [{lo:+.4f},{hi:+.4f}] p={pv:.4g}",
              flush=True)
        for s in summ:
            s2 = {k: v for k, v in s.items() if k != "vec"}
            dd, l2, h2, p2 = paired_bootstrap(s["vec"], best_base["vec"])
            s2.update(diff_best=dd, ci_lo=l2, ci_hi=h2, pval=p2,
                      best_baseline=best_base["method"])
            all_rows.append(s2)
        for s in sorted(summ, key=lambda x: -x["acc"]):
            print(f"    {s['method']:>16s} {s['acc']:.4f} +-{s['std']:.4f} "
                  f"({s['secs']:.2f}s)", flush=True)
        np.save(f"{RES}/{args.tag}_{ds}_vecs.npy",
                {s['method']: s['vec'] for s in summ}, allow_pickle=True)
        pd.DataFrame([r for r in all_rows if r["dataset"] == ds]).to_csv(
            f"{RES}/{args.tag}_{ds}_accuracy.csv", index=False)
        del P, rows, summ, by
        import gc
        gc.collect()
    pd.DataFrame(all_rows).to_csv(f"{RES}/{args.tag}_accuracy.csv", index=False)
    print("written", f"{RES}/{args.tag}_accuracy.csv")


if __name__ == "__main__":
    main()
