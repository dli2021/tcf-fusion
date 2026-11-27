"""Additional analyses reported in the paper.

  coverage   per-(source, attribute) adjudication coverage at each budget, and
             how often an attribute gets its own exponent (Corollary 5.2(c))
  ceiling    candidate recall: fraction of gold facts whose true value is
             proposed by at least one fused source (upper bound on accuracy)
  grid       extended exponent grid {1,...,16,32,64,inf} at B = 200
  cluster    paired bootstrap clustered by entity (flight / symbol / ISBN)
  dup        duplication with imperfect copies and with copies unseen at
             fitting time (Flight)
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.fusion import (Problem, eval_vector, m_vote, m_weighted_vote_attr,
                        m_gbdt, source_stats, beta_summary)
from lib.tcf import tcf, agg_score_perattr, P_GRID

from lib.paths import PROC, RES  # noqa: E402


def load(name):
    return Problem(pd.read_parquet(f"{PROC}/{name}_claims.parquet"),
                   pd.read_parquet(f"{PROC}/{name}_gold.parquet"))


def split(P, B, seed):
    rng = np.random.default_rng(seed)
    sel = rng.choice(P.G, size=B, replace=False)
    tm = np.ones(P.G, dtype=bool)
    tm[sel] = False
    return P.gold_fact[sel], tm


# --------------------------------------------------------------- coverage
def coverage(dsets, seeds):
    rows = []
    for ds in dsets:
        P = load(ds)
        rel = np.zeros(P.S * P.A, dtype=bool)
        rel[np.unique(P.g_idx)] = True            # cells that ever touch gold
        budgets = [10, 25] if ds == "book" else [10, 50, 200, 800]
        for B in budgets:
            for seed in seeds:
                lab, tm = split(P, B, seed)
                succ, fail = source_stats(P, lab)
                n = (succ + fail).ravel()
                nr = n[rel]
                # test claims: claims on held-out gold facts
                test_facts = np.zeros(P.F, dtype=bool)
                test_facts[P.gold_fact[tm]] = True
                tc = test_facts[P.g_fact]
                ntc = n[P.g_idx[tc]]
                per_attr = np.bincount(P.fact_attr[lab], minlength=P.A)
                rows.append(dict(
                    dataset=ds, B=B, seed=seed, cells=int(rel.sum()),
                    frac_cells_ge1=float((nr >= 1).mean()),
                    frac_cells_ge5=float((nr >= 5).mean()),
                    median_n=float(np.median(nr)),
                    frac_testclaims_unseen=float((ntc == 0).mean()),
                    frac_testclaims_ge5=float((ntc >= 5).mean()),
                    attrs_own_p=int((per_attr >= 25).sum()), attrs=P.A))
        print(pd.DataFrame(rows)[lambda d: d.dataset == ds]
              .groupby("B").mean(numeric_only=True).round(3).to_string(), flush=True)
        del P
    pd.DataFrame(rows).to_csv(f"{RES}/cam_coverage.csv", index=False)


# ---------------------------------------------------------------- ceiling
def ceiling(dsets):
    rows = []
    for ds in dsets:
        P = load(ds)
        rows.append(dict(dataset=ds, gold=P.G, sources=P.S, facts=P.F,
                         claims=P.n_claims, attrs=P.A, days=len(P.days),
                         candidate_recall=float((P.gold_cand >= 0).mean()),
                         mean_candidates=float(P.rep[P.gold_fact].mean()),
                         mean_sources=float(np.bincount(
                             P.g_fact, minlength=P.F)[P.gold_fact].mean())))
        print(rows[-1], flush=True)
        del P
    pd.DataFrame(rows).to_csv(f"{RES}/cam_corpora.csv", index=False)


# ------------------------------------------------------------------- grid
def grid(dsets, seeds):
    big = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, np.inf)
    rows = []
    for ds in dsets:
        P = load(ds)
        B = min(200, P.G // 4)
        for seed in seeds:
            lab, tm = split(P, B, seed)
            for name, g in (("default", P_GRID), ("extended", big)):
                pred, ex = tcf(P, label_facts=lab, kind="auto", seed=seed,
                               grid=g, return_extra=True)
                rows.append(dict(dataset=ds, seed=seed, grid=name,
                                 acc=float(eval_vector(P, pred)[tm].mean()),
                                 n_mid=int(np.isin(ex["p_attr"], [32., 64.]).sum()),
                                 attrs=P.A))
        d = pd.DataFrame(rows)
        print(d[d.dataset == ds].groupby("grid")[["acc", "n_mid"]].mean(), flush=True)
        del P
    pd.DataFrame(rows).to_csv(f"{RES}/cam_grid.csv", index=False)


# ---------------------------------------------------------------- cluster
def cluster(dsets, seeds, n=5000):
    rows = []
    for ds in dsets:
        P = load(ds)
        acc = pd.read_csv(f"{RES}/main_accuracy.csv")
        acc = acc[acc.dataset == ds]
        best = acc.best_baseline.iloc[0]
        vecs = np.load(f"{RES}/main_{ds}_vecs.npy", allow_pickle=True).item()
        B = int(acc.budget.iloc[0])
        groups = []
        for seed in seeds:
            _, tm = split(P, B, seed)
            groups.append(seed * 10 ** 7 + P.fact_objcode[P.gold_fact[tm]])
        g = np.concatenate(groups)
        d = vecs["TCF"].astype(float) - vecs[best].astype(float)
        assert len(d) == len(g)
        ug, inv = np.unique(g, return_inverse=True)
        s = np.bincount(inv, weights=d)
        c = np.bincount(inv).astype(float)
        rng = np.random.default_rng(0)
        boot = np.empty(n)
        for i in range(n):
            pick = rng.integers(0, len(ug), len(ug))
            boot[i] = s[pick].sum() / c[pick].sum()
        lo, hi = np.percentile(boot, [2.5, 97.5])
        pv = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        rows.append(dict(dataset=ds, baseline=best, clusters=len(ug),
                         diff=float(d.mean()), lo=float(lo), hi=float(hi),
                         p=float(pv), resamples=n))
        print(rows[-1], flush=True)
        del P
    pd.DataFrame(rows).to_csv(f"{RES}/cam_cluster.csv", index=False)


# ------------------------------------------------------------ duplication
def pick_source(claims, gold, quantile=0.35):
    m = claims.merge(gold, on=["day", "obj", "attr"], suffixes=("", "_g"))
    a = m.assign(ok=(m.val == m.val_g)).groupby("src").ok.agg(["mean", "size"])
    a = a[a["size"] > a["size"].median()]
    return a.sort_values("mean").index[int(len(a) * quantile)], a


def make_copies(claims, src, k, fid, rng, groups):
    """k-1 copies of `src`; each copied claim keeps the original value with
    probability `fid`, otherwise takes the value of another random claim on the
    same fact (an imperfect, partially independent copy)."""
    if k <= 1:
        return claims
    base = claims[claims.src == src]
    key = list(zip(base.day, base.obj, base.attr))
    vals = claims.val.to_numpy()
    parts = [claims]
    for i in range(1, k):
        c = base.copy()
        v = c.val.to_numpy().copy()
        if fid < 1.0:
            flip = rng.random(len(c)) > fid
            for j in np.flatnonzero(flip):
                idx = groups[key[j]]
                v[j] = vals[idx[rng.integers(0, len(idx))]]
        c["val"] = v
        c["src"] = f"{src}__copy{i}"
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def predict_unseen(P_dup, P_ref, ex_ref, kind, entry=None):
    """Score the duplicated corpus with the trust table and exponents fitted on
    the clean corpus; copies have no history, so they enter with the prior
    summary (`kind`), or with the conservative entry weight `entry`."""
    prior = (float(entry) if entry is not None else
             float(beta_summary(np.array([2.0]), np.array([2.0]), kind, 0.05)[0]))
    w = np.full((P_dup.S, P_dup.A), prior)
    pos = {s: i for i, s in enumerate(P_ref.sources)}
    amap = [list(P_ref.attrs).index(a) for a in P_dup.attrs]
    for i, s in enumerate(P_dup.sources):
        if s in pos:
            w[i] = ex_ref["w"][pos[s], amap]
    p_attr = np.asarray(ex_ref["p_attr"])[amap]
    return P_dup.seg_argmax(agg_score_perattr(P_dup, w, p_attr))


def dup(seeds, ks=(1, 4, 16, 64), fids=(1.0, 0.9, 0.7, 0.5), gbdt=True):
    claims = pd.read_parquet(f"{PROC}/flight_claims.parquet")
    claims = claims.drop_duplicates(["day", "obj", "attr", "src"]).reset_index(drop=True)
    gold = pd.read_parquet(f"{PROC}/flight_gold.parquet")
    src, a = pick_source(claims, gold)
    print(f"copied source {src} acc={a.loc[src, 'mean']:.3f}", flush=True)
    groups = claims.groupby(["day", "obj", "attr"]).indices
    P0 = Problem(claims, gold)
    ref = {}
    for seed in seeds:
        lab, tm = split(P0, 200, seed)
        _, ex = tcf(P0, label_facts=lab, kind="auto", seed=seed,
                    return_extra=True)
        ref[seed] = (lab, tm, ex)
    rows = []
    for fid in fids:
        for k in ks:
            if k == 1 and fid != fids[0]:
                continue
            rng = np.random.default_rng(1000 + k)
            P = Problem(make_copies(claims, src, k, fid, rng, groups), gold)
            for seed in seeds:
                lab0, tm0, ex0 = ref[seed]
                # the same gold facts are adjudicated as on the clean corpus
                lab, tm = split(P, 200, seed)
                out = {
                    "Voting": m_vote(P),
                    "WeightedVote-a": m_weighted_vote_attr(P, label_facts=lab),
                    "TCF (p=1)": tcf(P, label_facts=lab, kind="mean", p=1.0),
                    "TCF (p=inf)": tcf(P, label_facts=lab, kind="mean", p=np.inf),
                    "TCF": tcf(P, label_facts=lab, kind="auto", seed=seed),
                    "TCF, copies unseen": predict_unseen(P, P0, ex0, ex0["kind"]),
                    # a new source enters at the 5% lower credible bound of the
                    # prior, i.e. it must earn trust before it can outvote
                    "TCF, copies unseen, cautious entry": predict_unseen(
                        P, P0, ex0, ex0["kind"],
                        entry=float(beta_summary(np.array([2.0]), np.array([2.0]),
                                                 "lcb", 0.05)[0])),
                }
                if gbdt and k in (1, 64):
                    out["GBDT-Fuse"] = m_gbdt(P, label_facts=lab, seed=seed,
                                              eval_facts=P.gold_fact)
                for m, pred in out.items():
                    rows.append(dict(k=k, fidelity=fid, seed=seed, method=m,
                                     acc=float(eval_vector(P, pred)[tm].mean())))
            cur = pd.DataFrame(rows)
            cur = cur[(cur.k == k) & (cur.fidelity == fid)].groupby("method").acc.mean()
            print(f"fid={fid} k={k:2d} " + "  ".join(f"{m}={v:.4f}"
                                                     for m, v in cur.items()), flush=True)
            del P
            pd.DataFrame(rows).to_csv(f"{RES}/cam_dup.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{RES}/cam_dup.csv", index=False)


# ---------------------------------------------------------- p versus k
def pk(seeds, ks=(1, 2, 4, 8, 16, 32, 64), ps=(1.0, 2.0, 4.0, 8.0, 16.0, np.inf)):
    """Accuracy of each fixed exponent as exact copies of one source grow:
    Proposition 2 predicts that larger exponents break down at larger k."""
    claims = pd.read_parquet(f"{PROC}/flight_claims.parquet")
    claims = claims.drop_duplicates(["day", "obj", "attr", "src"]).reset_index(drop=True)
    gold = pd.read_parquet(f"{PROC}/flight_gold.parquet")
    src, _ = pick_source(claims, gold)
    groups = claims.groupby(["day", "obj", "attr"]).indices
    rows = []
    for k in ks:
        P = Problem(make_copies(claims, src, k, 1.0, np.random.default_rng(k), groups), gold)
        for seed in seeds:
            lab, tm = split(P, 200, seed)
            for p in ps:
                pred = tcf(P, label_facts=lab, kind="mean", p=p)
                rows.append(dict(k=k, p=p, seed=seed, method="fixed",
                                 acc=float(eval_vector(P, pred)[tm].mean())))
            pred = tcf(P, label_facts=lab, kind="auto", seed=seed)
            rows.append(dict(k=k, p=-1.0, seed=seed, method="TCF",
                             acc=float(eval_vector(P, pred)[tm].mean())))
        d = pd.DataFrame(rows)
        print(k, d[d.k == k].groupby("p").acc.mean().round(4).to_dict(), flush=True)
        del P
    pd.DataFrame(rows).to_csv(f"{RES}/cam_pk.csv", index=False)


# ------------------------------------------------------------- macro
def macro(seeds):
    """Accuracy averaged per attribute (macro) and the worst attribute, from the
    per-fact correctness vectors saved by run_main.py."""
    import json
    out = {}
    for ds in ("flight", "stock"):
        P = load(ds)
        vecs = np.load(f"{RES}/main_{ds}_vecs.npy", allow_pickle=True).item()
        attrs = []
        for seed in seeds:
            _, tm = split(P, 200, seed)
            attrs.append(P.fact_attr[P.gold_fact[tm]])
        a = np.concatenate(attrs)
        res = {}
        for m in ("TCF", "GBDT-Fuse", "WeightedVote-a", "Voting"):
            per = pd.Series(vecs[m].astype(float)).groupby(a).mean()
            res[m] = dict(macro=float(per.mean()), worst=float(per.min()),
                          worst_attr=str(P.attrs[per.idxmin()]),
                          best=float(per.max()))
        out[ds] = res
        print(ds, json.dumps(res))
        del P
    json.dump(out, open(f"{RES}/cam_macro.json", "w"), indent=1)


# ----------------------------------------------------------------- wdc
def wdc():
    import json
    z = np.load(f"{PROC}/wdc_scale.npz")
    _, c = np.unique(z["fact"], return_counts=True)
    out = dict(facts=int(len(c)), claims=int(c.sum()),
               multi=int((c >= 2).sum()), multi_frac=float((c >= 2).mean()))
    json.dump(out, open(f"{RES}/cam_wdc.json", "w"), indent=1)
    print(out)


# ------------------------------------------------------------- example
def example(seed=0):
    """Pick a held-out Flight fact where voting and p = 1 fail but the
    cross-fitted operator is right, with a visible block of equal-trust sites."""
    import json
    claims = pd.read_parquet(f"{PROC}/flight_claims.parquet")
    gold = pd.read_parquet(f"{PROC}/flight_gold.parquet")
    P = Problem(claims, gold)
    lab, tm = split(P, 200, seed)
    vote = m_vote(P)
    p1 = tcf(P, label_facts=lab, kind="mean", p=1.0)
    pred, ex = tcf(P, label_facts=lab, kind="auto", seed=seed, return_extra=True)
    w, pa = ex["w"], ex["p_attr"]
    objs = pd.Categorical(claims.obj.astype(str)).categories
    times = {a for a in ("act_arr", "act_dep", "sched_arr", "sched_dep")}
    gf, gc = P.gold_fact[tm], P.gold_cand[tm]
    best = None
    for i in np.flatnonzero((vote[gf] != gc) & (p1[gf] != gc) & (pred[gf] == gc)
                            & (gc >= 0)):
        f = gf[i]
        a = P.fact_attr[f]
        if P.attrs[a] not in times or not (2 <= P.rep[f] <= 3):
            continue
        m = np.flatnonzero(P.cl_fact == f)
        rows, blk = [], 0
        for cc in range(P.fact_ptr[f], P.fact_ptr[f + 1]):
            ss = P.cl_src[m[P.cl_cand[m] == cc]]
            ws = np.round(w[ss, a], 2)
            vals, cnts = np.unique(ws, return_counts=True)
            blk = max(blk, int(cnts.max()))
            rows.append((cc, ss, ws))
        score = blk + 0.1 * len(m)
        if best is None or score > best[0]:
            best = (score, f, a, rows)
    _, f, a, rows = best
    p = pa[a]
    out = []
    for cc, ss, ws in rows:
        order = np.argsort(-ws)
        groups = {}
        for s, x in zip(ss[order], ws[order]):
            groups.setdefault(float(x), []).append(str(P.sources[s]))
        sites = "; ".join(f"{', '.join(v)} ({k:.2f})" for k, v in groups.items())
        wsel = float(np.sum(ws ** p)) if np.isfinite(p) else float(ws.max())
        val = str(P.value_names[P.cand_valcode[cc]]).split(" ")[-1]
        out.append(dict(value=val, sites=sites, n=int(len(ss)),
                        w1=float(np.sum(ws)), w2=float(np.sum(ws ** 2)),
                        wsel=wsel, gold=bool(cc == P.gold_by_fact[f])))
    name = {"act_arr": "Actual arrival", "act_dep": "Actual departure",
            "sched_arr": "Scheduled arrival", "sched_dep": "Scheduled departure"}
    flight = str(objs[P.fact_objcode[f]])
    day = str(P.days[P.fact_day[f]])
    cap = (f"One fact from \\textsc{{Flight}}: {name[P.attrs[a]].lower()} of "
           f"{flight.replace('-', ' ', 1).replace('-', ' to ', 1).replace('-', ' to ')} "
           f"on {day}, after canonicalization ($n$ = number of claiming sites).")
    e = dict(flight=flight, day=day, attr=str(P.attrs[a]),
             p=("inf" if not np.isfinite(p) else f"{p:g}"), rows=out, caption=cap)
    json.dump(e, open(f"{RES}/cam_example.json", "w"), indent=1)
    print(json.dumps(e, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--datasets", default="flight,stock,book")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    ds = args.datasets.split(",")
    sd = range(args.seeds)
    t0 = time.time()
    {"coverage": lambda: coverage(ds, sd), "ceiling": lambda: ceiling(ds),
     "grid": lambda: grid(ds, sd), "cluster": lambda: cluster(ds, sd),
     "dup": lambda: dup(range(min(args.seeds, 3))), "wdc": wdc,
     "example": example, "pk": lambda: pk(range(min(args.seeds, 3))), "macro": lambda: macro(sd)}[args.what]()
    print(f"done in {time.time() - t0:.0f}s")
