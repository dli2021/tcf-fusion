"""Loaders producing a uniform claim table.

Claim table columns
    day     : str  (temporal snapshot id; '' for static corpora)
    obj     : str  (entity key, e.g. flight number / stock symbol / ISBN / cluster)
    attr    : str  (attribute / field name)
    src     : str  (source identifier)
    val     : str  (canonicalized value bucket; None rows are dropped)

Gold table columns
    day, obj, attr, val   (canonicalized the same way)
"""
from __future__ import annotations
import glob
import os
import pandas as pd

from . import normalize as nz

from .paths import RAW

FLIGHT_ATTRS = ["sched_dep", "act_dep", "dep_gate", "sched_arr", "act_arr", "arr_gate"]
FLIGHT_NORM = {"sched_dep": nz.norm_datetime, "act_dep": nz.norm_datetime,
               "dep_gate": nz.norm_gate, "sched_arr": nz.norm_datetime,
               "act_arr": nz.norm_datetime, "arr_gate": nz.norm_gate}
# websites of the airlines that supplied the gold standard
FLIGHT_GOLD_SOURCES = {"aa", "ua", "CO"}

STOCK_ATTRS = ["change_pct", "last_price", "open_price", "change_amt", "volume",
               "today_high", "today_low", "prev_close", "wk52_high", "wk52_low",
               "shares_out", "pe", "market_cap", "yield", "dividend", "eps"]
# attributes used in the published protocol for the Stock corpus; the remaining
# ones are extremely sparse across the 55 sources.
STOCK_MAIN = ["change_pct", "last_price", "open_price", "change_amt", "volume",
              "today_high", "today_low", "prev_close"]
STOCK_GOLD_SOURCES = {"nasdaq-com"}


def _read_tsv(path, ncol):
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            p = line.split("\t")
            p = (p + [""] * ncol)[:ncol]
            rows.append(p)
    return rows


def load_flight(drop_gold_sources=True):
    claims, gold = [], []
    for f in sorted(glob.glob(os.path.join(RAW, "clean_flight/clean_flight/*-data.txt"))):
        day = os.path.basename(f)[:10]
        for p in _read_tsv(f, 8):
            src, obj = p[0].strip(), p[1].strip()
            if not src or not obj:
                continue
            if drop_gold_sources and src in FLIGHT_GOLD_SOURCES:
                continue
            for i, a in enumerate(FLIGHT_ATTRS):
                v = FLIGHT_NORM[a](p[2 + i])
                if v is not None:
                    claims.append((day, obj, a, src, v))
    for f in sorted(glob.glob(os.path.join(RAW, "flight_truth/flight_truth/*-truth.txt"))):
        day = os.path.basename(f)[:10]
        for p in _read_tsv(f, 7):
            obj = p[0].strip()
            if not obj:
                continue
            for i, a in enumerate(FLIGHT_ATTRS):
                v = FLIGHT_NORM[a](p[1 + i])
                if v is not None:
                    gold.append((day, obj, a, v))
    return (pd.DataFrame(claims, columns=["day", "obj", "attr", "src", "val"]),
            pd.DataFrame(gold, columns=["day", "obj", "attr", "val"]))


def load_stock(drop_gold_sources=True, attrs=None):
    attrs = attrs or STOCK_MAIN
    keep = {a: STOCK_ATTRS.index(a) for a in attrs}
    claims, gold = [], []
    for f in sorted(glob.glob(os.path.join(RAW, "clean_stock/clean_stock/stock-*.txt"))):
        day = os.path.basename(f)[6:16]
        for p in _read_tsv(f, 2 + len(STOCK_ATTRS)):
            src, obj = p[0].strip(), p[1].strip().lower()
            if not src or not obj:
                continue
            if drop_gold_sources and src in STOCK_GOLD_SOURCES:
                continue
            for a, i in keep.items():
                v = nz.norm_number(p[2 + i])
                if v is not None:
                    claims.append((day, obj, a, src, v))
    for f in sorted(glob.glob(os.path.join(RAW, "nasdaq_truth/nasdaq_truth/stock-*.txt"))):
        day = os.path.basename(f)[6:16]
        for p in _read_tsv(f, 1 + len(STOCK_ATTRS)):
            obj = p[0].strip().lower()
            if not obj:
                continue
            for a, i in keep.items():
                v = nz.norm_number(p[1 + i])
                if v is not None:
                    gold.append((day, obj, a, v))
    return (pd.DataFrame(claims, columns=["day", "obj", "attr", "src", "val"]),
            pd.DataFrame(gold, columns=["day", "obj", "attr", "val"]))


def load_book():
    claims, gold = [], []
    for p in _read_tsv(os.path.join(RAW, "book/book.txt"), 4):
        src, isbn, _title, authors = [x.strip() for x in p]
        if not src or not isbn:
            continue
        v = nz.author_set_key(nz.norm_author_set(authors))
        if v is not None:
            claims.append(("", isbn, "authors", src, v))
    for p in _read_tsv(os.path.join(RAW, "book_golden.txt"), 2):
        isbn, authors = p[0].strip(), p[1].strip()
        if not isbn:
            continue
        v = nz.author_set_key(nz.norm_author_set(authors))
        if v is not None:
            gold.append(("", isbn, "authors", v))
    return (pd.DataFrame(claims, columns=["day", "obj", "attr", "src", "val"]),
            pd.DataFrame(gold, columns=["day", "obj", "attr", "val"]))
