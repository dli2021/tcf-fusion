"""Filesystem layout for the artifact.

Everything is relative to the artifact root (the directory that contains this
package's parent).  Set the environment variables below to point the scripts at
data held elsewhere.

    TCF_ROOT     artifact root                       default: two levels up
    TCF_RAW      downloaded corpora                   default: <root>/data/raw
    TCF_PROC     canonicalized claim tables           default: <root>/data/proc
    TCF_RESULTS  result CSVs written by the runners   default: <root>/results
    TCF_ASSETS   generated tables and figures         default: <root>/paper_assets
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("TCF_ROOT",
                           Path(__file__).resolve().parents[2])).resolve()
RAW = str(Path(os.environ.get("TCF_RAW", ROOT / "data" / "raw")))
PROC = str(Path(os.environ.get("TCF_PROC", ROOT / "data" / "proc")))
RES = str(Path(os.environ.get("TCF_RESULTS", ROOT / "results")))
ASSETS = str(Path(os.environ.get("TCF_ASSETS", ROOT / "paper_assets")))
FIGS = str(Path(ASSETS) / "figs")

for _d in (PROC, RES, ASSETS, FIGS):
    os.makedirs(_d, exist_ok=True)
