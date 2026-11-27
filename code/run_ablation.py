"""Ablations, sensitivity and selective prediction."""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.fusion import Problem, eval_vector, source_stats, beta_summary
from lib.tcf import tcf, choose_p, margin, agg_score_perattr, hier_posterior

from lib.paths import PROC, RES  # noqa: E402


def load(name):
    return Problem(pd.read_parquet(f"{PROC}/{name}_claims.parquet"),
                   pd.read_parquet(f"{PROC}/{name}_gold.parquet"))


def source_level_trust(P, label_facts, kind="mean", delta=0.05, a0=2.0, b0=2.0):
    """One trust score per source, broadcast over attributes."""
    succ, fail = source_stats(P, label_facts)
    s, f = succ.sum(1, keepdims=True), fail.sum(1, keepdims=True)
    w = beta_summary(s + a0, f + b0, kind, delta)
    return np.repeat(w, P.A, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="flight,stock,book")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budget", type=int, default=200)
    args = ap.parse_args()
    abl, sens, cov, psel = [], [], [], []
    for ds in args.datasets.split(","):
        P = load(ds)
        B = min(args.budget, P.G // 4)
        print("==", ds, "B =", B, flush=True)
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            sel = rng.choice(P.G, size=B, replace=False)
            lab = P.gold_fact[sel]
            tmask = np.ones(P.G, dtype=bool)
            tmask[sel] = False

            def acc(pred):
                return float(eval_vector(P, pred)[tmask].mean())

            def add(v, a):
                abl.append(dict(dataset=ds, seed=seed, variant=v, acc=a))

            add("TCF (full)", acc(tcf(P, label_facts=lab, kind="auto", seed=seed)))
            add("fixed p = 1", acc(tcf(P, label_facts=lab, kind="auto", p=1.0,
                                       seed=seed)))
            add("fixed p = inf", acc(tcf(P, label_facts=lab, kind="auto",
                                         p=np.inf, seed=seed)))
            if P.A > 1:
                add("one exponent for all attributes",
                    acc(tcf(P, label_facts=lab, kind="auto", seed=seed,
                            min_per_attr=10 ** 9)))
                wg = source_level_trust(P, lab)
                pg = choose_p(P, lab, "mean", 0.05, 2.0, 2.0, False, seed=seed,
                              kappa=0.0)
                add("trust per source only",
                    acc(P.seg_argmax(agg_score_perattr(P, wg, pg))))
            add("no summary cross-fit (mean)",
                acc(tcf(P, label_facts=lab, kind="mean", seed=seed)))
            add("no summary cross-fit (LCB)",
                acc(tcf(P, label_facts=lab, kind="lcb", seed=seed)))
            add("borrow across attributes (kappa = 2)",
                acc(tcf(P, label_facts=lab, kind="auto", seed=seed, kappa=2.0)))
            add("borrow across attributes (kappa = 8)",
                acc(tcf(P, label_facts=lab, kind="auto", seed=seed, kappa=8.0)))

            for a0 in [0.5, 1.0, 2.0, 5.0, 10.0]:
                sens.append(dict(dataset=ds, seed=seed, knob="prior", value=a0,
                                 acc=acc(tcf(P, label_facts=lab, kind="auto",
                                             a0=a0, b0=a0, seed=seed))))
            for d in [0.01, 0.05, 0.1, 0.25]:
                sens.append(dict(dataset=ds, seed=seed, knob="delta", value=d,
                                 acc=acc(tcf(P, label_facts=lab, kind="lcb",
                                             delta=d, seed=seed))))
            for pp in [1.0, 2.0, 4.0, 8.0, 16.0, np.inf]:
                sens.append(dict(dataset=ds, seed=seed, knob="p", value=pp,
                                 acc=acc(tcf(P, label_facts=lab, kind="mean",
                                             p=pp))))
            for kk in [0.0, 1.0, 2.0, 4.0, 8.0]:
                sens.append(dict(dataset=ds, seed=seed, knob="kappa", value=kk,
                                 acc=acc(tcf(P, label_facts=lab, kind="auto",
                                             kappa=kk, seed=seed))))
            for kf in [2, 3, 5, 10]:
                sens.append(dict(dataset=ds, seed=seed, knob="folds", value=kf,
                                 acc=acc(tcf(P, label_facts=lab, kind="auto",
                                             seed=seed, folds=kf))))

            pred, ex = tcf(P, label_facts=lab, kind="auto", seed=seed,
                           return_extra=True)
            mg = margin(P, ex["score"], pred)
            ok = eval_vector(P, pred)[tmask]
            mgs = mg[P.gold_fact][tmask]
            for thr in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                keep = mgs >= thr
                cov.append(dict(dataset=ds, seed=seed, thr=thr,
                                coverage=float(keep.mean()),
                                acc=float(ok[keep].mean()) if keep.any() else np.nan))
            for a in range(P.A):
                psel.append(dict(dataset=ds, seed=seed, attr=P.attrs[a],
                                 p=float(ex["p_attr"][a]), kind=ex["kind"],
                                 kappa=float(ex["kappa"])))
        d = pd.DataFrame(abl)
        print(d[d.dataset == ds].groupby("variant").acc.mean().round(4).to_string(),
              flush=True)
        del P
        import gc
        gc.collect()
    pd.DataFrame(abl).to_csv(f"{RES}/ablation.csv", index=False)
    pd.DataFrame(sens).to_csv(f"{RES}/sensitivity.csv", index=False)
    pd.DataFrame(cov).to_csv(f"{RES}/coverage.csv", index=False)
    pd.DataFrame(psel).to_csv(f"{RES}/pselect.csv", index=False)
    print("written")


if __name__ == "__main__":
    main()
