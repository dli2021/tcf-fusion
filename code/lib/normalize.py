"""Field-level canonicalization functions (the map gamma_j in the paper)."""
from __future__ import annotations
import re
import unicodedata
import numpy as np
from functools import lru_cache
from datetime import datetime

# --------------------------------------------------------------------------
# generic
# --------------------------------------------------------------------------

@lru_cache(maxsize=1_000_000)
def nfkc(s):
    if s is None:
        return None
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else None


@lru_cache(maxsize=1_000_000)
def norm_str(s):
    s = nfkc(s)
    if s is None:
        return None
    s = s.lower()
    s = re.sub(r"[^0-9a-z]+", " ", s).strip()
    return s if s else None


# --------------------------------------------------------------------------
# flight: date-times and gates
# --------------------------------------------------------------------------

_TZ = re.compile(r"\b(?:EST|EDT|CST|CDT|MST|MDT|PST|PDT|AKST|HST|UTC|GMT|Z)\b", re.I)
_PAREN = re.compile(r"\([^)]*\)")
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_D_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_D_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_D_NAME = re.compile(
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s*(\d{1,2})(?:\s*,?\s*\d{4})?",
    re.I)
_T = re.compile(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\s*([ap])?", re.I)
# '01-Dec-2011' (day, month name, year) and '12-01-11' (month, day, two-digit
# year with dashes), both used by a few flight sources
_D_DMY = re.compile(
    r"\b(\d{1,2})-(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*-(\d{2,4})\b",
    re.I)
_D_MDY = re.compile(r"\b(\d{1,2})-(\d{1,2})-(\d{2})\b")


@lru_cache(maxsize=2_000_000)
def norm_datetime(s):
    """Canonicalize a flight date-time string to the bucket 'MM-DD HH:MM'.

    The 38 flight sources publish at least a dozen surface formats
    ('12/01/2011 01:55 PM', '2011-12-01 02:46PM EST', '3:04pDec 10',
    'Dec 01 - 1:55pm', 'December 8, 2011     08:00 PM').  The canonicalizer
    extracts (month, day) and (hour, minute, meridiem) and drops the year and
    the time-zone label, which is the comparison unit used by the published
    protocol for this corpus.
    """
    s = nfkc(s)
    if s is None:
        return None
    s = _PAREN.sub(" ", s)
    s = _TZ.sub(" ", s)
    mm = dd = None
    m = _D_ISO.search(s)
    if m:
        mm, dd = int(m.group(2)), int(m.group(3))
        s = s[:m.start()] + " " + s[m.end():]
    elif _D_DMY.search(s):
        m = _D_DMY.search(s)
        mm, dd = _MONTHS[m.group(2).lower()[:3]], int(m.group(1))
        s = s[:m.start()] + " " + s[m.end():]
    elif _D_MDY.search(s):
        m = _D_MDY.search(s)
        mm, dd = int(m.group(1)), int(m.group(2))
        s = s[:m.start()] + " " + s[m.end():]
    else:
        m = _D_SLASH.search(s)
        if m:
            mm, dd = int(m.group(1)), int(m.group(2))
            s = s[:m.start()] + " " + s[m.end():]
        else:
            m = _D_NAME.search(s)
            if m:
                mm, dd = _MONTHS[m.group(1).lower()[:3]], int(m.group(2))
                s = s[:m.start()] + " " + s[m.end():]
    t = _T.search(s)
    if t is None or mm is None or not (1 <= mm <= 12 and 1 <= dd <= 31):
        return None
    h, mi = int(t.group(1)), int(t.group(2))
    mer = (t.group(3) or "").lower()
    if mer == "p":
        h = h % 12 + 12
    elif mer == "a":
        h = h % 12
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return None
    return f"{mm:02d}-{dd:02d} {h:02d}:{mi:02d}"


@lru_cache(maxsize=1_000_000)
def norm_gate(s):
    s = nfkc(s)
    if s is None:
        return None
    s = s.upper()
    if s in {"N/A", "NA", "-", "--", "NOT AVAILABLE", "NONE", "TBD"}:
        return None
    s = re.sub(r"\b(GATE|TERMINAL|TERM|CONCOURSE)\b", " ", s)
    s = re.sub(r"[^0-9A-Z]+", "", s)
    return s if s else None


# --------------------------------------------------------------------------
# stock: numbers with $, %, commas, magnitude suffixes
# --------------------------------------------------------------------------

_MAG = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12,
        "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}


@lru_cache(maxsize=1_000_000)
def parse_number(s):
    """Parse a stock cell into a float; returns None when not numeric."""
    s = nfkc(s)
    if s is None:
        return None
    s = s.replace("−", "-")
    low = s.lower()
    if low in {"n/a", "na", "-", "--", "not available", "none", "unch", "unchanged"}:
        return None
    mag = 1.0
    for k, v in _MAG.items():
        if re.search(r"(?<![a-z])" + k + r"(?![a-z])", low):
            mag = v
            low = re.sub(r"(?<![a-z])" + k + r"(?![a-z])", "", low)
            break
    low = low.replace("$", "").replace("%", "").replace(",", "").replace("+", "")
    low = re.sub(r"[^0-9eE.\-]", "", low).strip()
    if low in {"", "-", ".", "-."}:
        return None
    try:
        return float(low) * mag
    except ValueError:
        return None


@lru_cache(maxsize=1_000_000)
def norm_number(s, ndigits=2):
    """Canonicalize a numeric stock cell to a fixed-precision string bucket."""
    v = parse_number(s)
    if v is None or not np.isfinite(v) or abs(v) > 1e18:
        return None
    if abs(v) >= 1e6:            # volumes / market caps / share counts
        return f"{round(v):d}"
    return f"{round(v, ndigits):.{ndigits}f}"


# --------------------------------------------------------------------------
# book: author lists
# --------------------------------------------------------------------------

_AUTH_NOISE = re.compile(
    r"\b(et al\.?|and others|editor|editors|ed\.|eds\.|jr\.?|sr\.?|phd|ph\.d\.|"
    r"m\.d\.|dr\.?|prof\.?|inc\.?|staff|not available|unknown|n/a|various)\b", re.I)


@lru_cache(maxsize=1_000_000)
def norm_author_set(s):
    """Canonicalize an author-list cell into a frozenset of surname tokens."""
    s = nfkc(s)
    if s is None:
        return None
    s = s.lower()
    if s.strip() in {"not available", "n/a", "na", "-", "unknown", ""}:
        return None
    s = _AUTH_NOISE.sub(" ", s)
    parts = re.split(r"[;/&|]| and |,\s*(?=[a-z]{2,}\s+[a-z])", s)
    out = set()
    for p in parts:
        p = re.sub(r"[^a-z\s.\-']", " ", p)
        p = re.sub(r"\s+", " ", p).strip(" .-'")
        if not p or len(p) < 2:
            continue
        toks = [t for t in p.split() if len(t) > 1 and "." not in t]
        if not toks:
            continue
        # surname heuristic: 'knuth, donald e.' -> first token; 'donald knuth' -> last
        out.add(toks[0] if "," in p else toks[-1])
    out = {t for t in out if len(t) > 1}
    return frozenset(out) if out else None


def author_set_key(fs):
    return "|".join(sorted(fs)) if fs else None
