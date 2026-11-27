"""Prepare the WDC product-offer corpus with real pay-level-domain sources.

The public offer corpus ships the offer URL, so the source identifier is the
actual pay-level domain of the site that published the offer, not a bucket
proxy.  Output is the same claim table used for the other corpora.
"""
from __future__ import annotations
import os
import re
import sys
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import normalize as nz

from lib.paths import RAW, PROC as OUT  # noqa: E402

SRC = f"{RAW}/wdc_offers.parquet"

_HOST = re.compile(r"^[a-z]+://([^/?#]+)", re.I)
_CCTLD2 = {"co.uk", "com.au", "co.nz", "co.jp", "com.br", "co.za", "com.mx",
           "co.in", "com.tr", "com.cn", "co.kr", "com.tw", "com.sg", "co.il",
           "com.ar", "com.hk", "org.uk", "net.au", "com.pl", "com.ua"}


def pld(url):
    if not url:
        return None
    m = _HOST.match(url)
    host = (m.group(1) if m else url.split("/")[0]).lower()
    host = host.split("@")[-1].split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    if len(parts) < 2:
        return None
    if ".".join(parts[-2:]) in _CCTLD2 and len(parts) >= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def main():
    t0 = time.time()
    f = pq.ParquetFile(SRC)
    chunks = []
    for i, b in enumerate(f.iter_batches(batch_size=250_000)):
        df = b.to_pandas()
        df["src"] = [pld(u) for u in df["url"].tolist()]
        df = df[df["src"].notna()]
        chunks.append(df[["id", "cluster_id", "src", "title", "brand",
                          "description", "price", "priceCurrency"]])
        print(f"  batch {i} rows={len(df)} {time.time()-t0:.0f}s", flush=True)
    df = pd.concat(chunks, ignore_index=True)
    del chunks
    print(f"offers={len(df)} plds={df.src.nunique()} clusters={df.cluster_id.nunique()}",
          flush=True)

    # keep clusters with at least two distinct pay-level domains
    g = df.groupby("cluster_id")["src"].nunique()
    keep = set(g[g >= 2].index)
    df = df[df.cluster_id.isin(keep)]
    print(f"multi-source offers={len(df)} clusters={df.cluster_id.nunique()} "
          f"plds={df.src.nunique()} {time.time()-t0:.0f}s", flush=True)

    recs = []
    for attr, fn in [("title", nz.norm_str), ("brand", nz.norm_str),
                     ("description", nz.norm_str), ("price", nz.norm_number)]:
        v = [fn(x) if isinstance(x, str) else None for x in df[attr].tolist()]
        m = pd.DataFrame({"day": "", "obj": df["cluster_id"].astype(str).values,
                          "attr": attr, "src": df["src"].values, "val": v})
        m = m[m.val.notna()]
        if attr in ("title", "description"):       # bucket long text by a hash
            m["val"] = [str(hash(x) & 0xFFFFFFFFFFFF) for x in m.val]
        recs.append(m)
        print(f"  {attr}: {len(m)} claims", flush=True)
    claims = pd.concat(recs, ignore_index=True)
    claims.to_parquet(f"{OUT}/wdc_claims.parquet", index=False)
    stats = dict(offers=len(df), clusters=df.cluster_id.nunique(),
                 plds=df.src.nunique(), claims=len(claims))
    pd.DataFrame([stats]).to_csv(f"{OUT}/wdc_stats.csv", index=False)
    print(stats, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
