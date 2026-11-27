"""Streaming evaluation: predict day t from evidence strictly before day t.

Trust state is a pair of exponentially weighted Beta posteriors per
(source, attribute):

    fast   decay lambda_f  (short memory, tracks recent behaviour)
    slow   decay lambda_s  (long memory, low variance)

The reported trust is the slow summary; when the fast summary drops
significantly below the slow one the slow state is reset to the fast one, so
stale evidence is discarded after a change point.
"""
from __future__ import annotations
import numpy as np

from .fusion import Problem, source_stats, trust_from_counts, eval_vector
from .tcf import agg_score_perattr, choose_p


class TrustState:
    def __init__(self, S, A, a0=2.0, b0=2.0, lam_fast=0.7, lam_slow=0.02,
                 dual=True, tau=0.15, n_min=4.0, kind="mean", delta=0.05,
                 kappa=0.0):
        self.a0, self.b0, self.kind, self.delta = a0, b0, kind, delta
        self.lam_fast, self.lam_slow, self.dual = lam_fast, lam_slow, dual
        self.tau, self.n_min = tau, n_min
        self.sf = np.zeros((S, A))
        self.ff = np.zeros((S, A))
        self.ss = np.zeros((S, A))
        self.fs = np.zeros((S, A))
        self.n_reset = 0

    def trust(self):
        return trust_from_counts(self.ss, self.fs, self.a0, self.b0,
                                 self.kind, self.delta)


    def update(self, succ, fail):
        gf, gs = np.exp(-self.lam_fast), np.exp(-self.lam_slow)
        self.sf, self.ff = self.sf * gf + succ, self.ff * gf + fail
        self.ss, self.fs = self.ss * gs + succ, self.fs * gs + fail
        if self.dual:
            nf = self.sf + self.ff
            ns = self.ss + self.fs
            mf = (self.sf + self.a0) / (nf + self.a0 + self.b0)
            ms = (self.ss + self.a0) / (ns + self.a0 + self.b0)
            hit = (nf >= self.n_min) & (ms - mf > self.tau)
            if hit.any():
                self.n_reset += int(hit.sum())
                self.ss = np.where(hit, self.sf, self.ss)
                self.fs = np.where(hit, self.ff, self.fs)


def day_order(P: Problem):
    return np.argsort(P.days)          # ISO day strings sort chronologically


def online_tcf(P: Problem, per_day_budget=20, p="auto", seed=0, warm=1,
               grid=None, reselect_every=5, **state_kw):
    """Online TCF: predict day t, then adjudicate a budget from day t."""
    rng = np.random.default_rng(seed)
    st = TrustState(P.S, P.A, **state_kw)
    p_attr = np.ones(P.A)
    seen_labels = []
    out = []
    for t in day_order(P):
        gsel = np.flatnonzero(P.fact_day[P.gold_fact] == t)
        w = st.trust()
        pred = P.seg_argmax(agg_score_perattr(P, w, p_attr))
        v = eval_vector(P, pred)
        acc = float(v[gsel].mean()) if len(gsel) else np.nan
        out.append(dict(day=P.days[t], t=int(t), acc=acc, n=len(gsel),
                        resets=st.n_reset))
        # adjudicate a budget on today's facts, then update the trust state
        cand = P.gold_fact[gsel]
        cand = cand[P.gold_by_fact[cand] >= 0]
        if len(cand):
            lab = rng.choice(cand, size=min(per_day_budget, len(cand)),
                             replace=False)
            seen_labels.append(lab)
            s, f = source_stats(P, lab)
            st.update(s, f)
            n_days = len(seen_labels)
            if p == "auto" and n_days >= warm and (
                    n_days <= 3 or n_days % reselect_every == 0):
                allb = np.concatenate(seen_labels)
                p_attr = choose_p(P, allb, st.kind, st.delta, st.a0, st.b0,
                                  False, grid or (1.0, 2.0, 4.0, 8.0, 16.0, np.inf),
                                  25, seed, 5, 0.0)
            elif p != "auto":
                p_attr = np.full(P.A, float(p))
    return out, st


def online_static(P: Problem, method, per_day_budget=20, seed=0, warm_days=3,
                  cumulative=True, **kw):
    """Baseline: a supervised method refitted on cumulative labels (no decay).

    `warm_days` days of adjudication are collected before the first prediction
    for the frozen-weight variant.
    """
    rng = np.random.default_rng(seed)
    labels = []
    out = []
    frozen = None
    for t in day_order(P):
        gsel = np.flatnonzero(P.fact_day[P.gold_fact] == t)
        lab = np.concatenate(labels) if labels else np.array([], dtype=np.int64)
        if not cumulative:
            if frozen is None and len(labels) >= warm_days:
                frozen = np.concatenate(labels)
            lab = frozen if frozen is not None else lab
        day_facts = P.gold_fact[gsel]
        pred = (method(P, label_facts=lab, seed=seed, eval_facts=day_facts)
                if len(lab) else None)
        acc = (float(eval_vector(P, pred)[gsel].mean())
               if pred is not None and len(gsel) else np.nan)
        out.append(dict(day=P.days[t], t=int(t), acc=acc, n=len(gsel)))
        cand = P.gold_fact[gsel]
        cand = cand[P.gold_by_fact[cand] >= 0]
        if len(cand):
            labels.append(rng.choice(cand, size=min(per_day_budget, len(cand)),
                                     replace=False))
    return out


def online_batch_unsup(P: Problem, method, **kw):
    """Baseline: an unsupervised method with no notion of time.

    These methods use no adjudication and no history, so their prediction for a
    day is the corpus-level fixed point; it is computed once and scored per day.
    """
    pred = method(P)
    v = eval_vector(P, pred)
    out = []
    for t in day_order(P):
        gsel = np.flatnonzero(P.fact_day[P.gold_fact] == t)
        acc = float(v[gsel].mean()) if len(gsel) else np.nan
        out.append(dict(day=P.days[t], t=int(t), acc=acc, n=len(gsel)))
    return out
