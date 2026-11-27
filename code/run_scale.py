"""Throughput and partition scaling of the fusion operator on a real web corpus.

Workload: the full WDC product-offer corpus (3M offers with their publishing
pay-level domain), expanded into one claim per (offer, attribute).  No
replication or bootstrap resampling is used.
"""
from __future__ import annotations
import argparse
import multiprocessing as mp
import os
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_wdc import pld
from lib import normalize as nz

from lib.paths import RES, PROC  # noqa: E402

CACHE = f"{PROC}/wdc_scale.npz"


def build():
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return z["fact"], z["src"], z["val"], int(z["S"]), int(z["A"])
    f = pq.ParquetFile(f"{RAW}/wdc_offers.parquet")
    facts, srcs, vals = [], [], []
    src_map, val_map = {}, {}
    attrs = ["title", "brand", "description", "price"]
    t0 = time.time()
    for b in f.iter_batches(batch_size=250_000):
        df = b.to_pandas()
        p = [pld(u) for u in df["url"].tolist()]
        cid = df["cluster_id"].to_numpy()
        for ai, a in enumerate(attrs):
            col = df[a].tolist()
            for k in range(len(df)):
                if p[k] is None:
                    continue
                v = col[k]
                v = nz.norm_number(v) if a == "price" else (
                    nz.norm_str(v) if isinstance(v, str) else None)
                if v is None:
                    continue
                s = src_map.setdefault(p[k], len(src_map))
                vv = val_map.setdefault(v, len(val_map))
                facts.append(cid[k] * 4 + ai)
                srcs.append(s)
                vals.append(vv)
        print(f"  {len(facts)} claims {time.time()-t0:.0f}s", flush=True)
    fact = np.asarray(facts, dtype=np.int64)
    src = np.asarray(srcs, dtype=np.int32)
    val = np.asarray(vals, dtype=np.int64)
    np.savez_compressed(CACHE, fact=fact, src=src, val=val,
                        S=len(src_map), A=4)
    return fact, src, val, len(src_map), 4


def prepare(fact, src, val, S, A, n=None, seed=0):
    """Sort claims into contiguous (fact, value) candidate buckets."""
    if n is not None and n < len(fact):
        fact, src, val = fact[:n], src[:n], val[:n]
    V = int(val.max()) + 1
    pair = fact * V + val
    ck, cc = np.unique(pair, return_inverse=True)
    cand_fact = ck // V
    fptr = np.r_[0, np.flatnonzero(np.diff(cand_fact)) + 1, len(ck)]
    return cc.astype(np.int64), src.astype(np.int64), len(ck), fptr, cand_fact


def reduce_once(cl_cand, cl_src, C, fptr, w, attr_of_cand, p=1.0):
    """The associative fusion reduction: bucketed power sum, then segment max."""
    ww = w[cl_src] ** p
    score = np.bincount(cl_cand, weights=ww, minlength=C)
    st = fptr[:-1]
    rep = np.diff(fptr)
    mx = np.maximum.reduceat(score, st)
    is_max = score == np.repeat(mx, rep)
    big = np.where(is_max, np.arange(C), np.iinfo(np.int64).max)
    return np.minimum.reduceat(big, st)


def _worker(args):
    cc, cs, C, fptr, w = args
    t0 = time.perf_counter()
    reduce_once(cc, cs, C, fptr, w, None)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="scale")
    args = ap.parse_args()
    fact, src, val, S, A = build()
    print(f"claims={len(fact)} facts={len(np.unique(fact))} "
          f"sources={S} attributes={A}", flush=True)
    rng = np.random.default_rng(0)
    w = rng.uniform(0.3, 0.99, size=S)

    rows = []
    for n in [1_000_000, 2_000_000, 5_000_000, len(fact)]:
        if n > len(fact):
            continue
        cc, cs, C, fptr, cf = prepare(fact, src, val, S, A, n)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            reduce_once(cc, cs, C, fptr, w, None)
            ts.append(time.perf_counter() - t0)
        t = float(np.median(ts))
        rows.append(dict(kind="throughput", claims=n, parts=1, secs=t,
                         mrows_s=n / t / 1e6))
        print(f"  n={n} {t:.2f}s {n/t/1e6:.2f}M claims/s", flush=True)

    # partition scaling: hash-partition by fact, reduce each shard, take the
    # critical (slowest) shard wall time
    cc, cs, C, fptr, cf = prepare(fact, src, val, S, A, min(len(fact), 10_000_000))
    n = len(cc)
    base = None
    for parts in [1, 2, 4, 8]:
        shards = []
        h = cf[cc] % parts
        for k in range(parts):
            m = h == k
            sub_cand = cc[m]
            uc, sc = np.unique(sub_cand, return_inverse=True)
            scf = cf[uc]
            sptr = np.r_[0, np.flatnonzero(np.diff(scf)) + 1, len(uc)]
            shards.append((sc.astype(np.int64), cs[m], len(uc), sptr, w))
        if parts == 1:
            t = _worker(shards[0])
            base = t
            crit = t
        else:
            with mp.Pool(parts) as pool:
                times = pool.map(_worker, shards)
            crit = max(times)
        rows.append(dict(kind="partition", claims=n, parts=parts, secs=crit,
                         speedup=base / crit))
        print(f"  parts={parts} critical={crit:.2f}s speedup={base/crit:.2f}x",
              flush=True)
    pd.DataFrame(rows).to_csv(f"{RES}/{args.tag}.csv", index=False)
    print("written")


if __name__ == "__main__":
    main()
