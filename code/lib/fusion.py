"""Fusion methods: classical truth-discovery baselines and the proposed operator.

Internal representation
-----------------------
A *fact* is a (day, obj, attr) triple that needs one canonical value.
A *candidate* is a (fact, canonicalized value) pair; candidates are grouped by
fact and contiguous, so every per-fact reduction is a segment reduction.
A *claim* is a (source, candidate) pair.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, chi2

_INTMAX = np.iinfo(np.int64).max


# --------------------------------------------------------------------------
# problem container
# --------------------------------------------------------------------------

class Problem:
    """Claim table indexed for segment reductions, built without wide string
    intermediates so that multi-million-claim corpora fit in modest memory."""

    def __init__(self, claims: pd.DataFrame, gold: pd.DataFrame):
        claims = claims.drop_duplicates(["day", "obj", "attr", "src"]).reset_index(drop=True)
        # categorical codes shared between claims and gold
        day_c = pd.Categorical(claims["day"].astype(str))
        obj_c = pd.Categorical(claims["obj"].astype(str))
        att_c = pd.Categorical(claims["attr"].astype(str))
        val_c = pd.Categorical(claims["val"].astype(str))
        n_obj, n_att, self.V = len(obj_c.categories), len(att_c.categories), len(val_c.categories)
        fk = ((day_c.codes.astype(np.int64) * n_obj + obj_c.codes) * n_att
              + att_c.codes)
        fkeys, fcodes = np.unique(fk, return_inverse=True)
        vcodes = val_c.codes.astype(np.int64)
        del fk

        pair = fcodes.astype(np.int64) * self.V + vcodes
        ckeys, ccodes = np.unique(pair, return_inverse=True)
        del pair, vcodes

        src_c = pd.Categorical(claims["src"].astype(str))
        self.sources = np.asarray(src_c.categories)
        self.S = len(self.sources)
        self.cl_cand = ccodes.astype(np.int64)
        self.cl_src = src_c.codes.astype(np.int64)
        del ccodes

        self.C, self.F = len(ckeys), len(fkeys)
        self.cand_fact = (ckeys // self.V).astype(np.int64)
        self.cand_valcode = (ckeys % self.V).astype(np.int64)
        self.value_names = np.asarray(val_c.categories)
        self.fact_ptr = np.searchsorted(self.cand_fact, np.arange(self.F + 1))
        self.rep = self.fact_ptr[1:] - self.fact_ptr[:-1]
        self.nz = self.rep > 0
        self.st_nz = self.fact_ptr[:-1][self.nz]
        self.rep_nz = self.rep[self.nz]
        self.fact_nz = np.where(self.nz)[0]

        # decompose the packed fact key back into day / obj / attr codes
        self.fact_attr = (fkeys % n_att).astype(np.int64)
        rest = fkeys // n_att
        self.fact_objcode = (rest % n_obj).astype(np.int64)
        self.fact_day = (rest // n_obj).astype(np.int64)
        self.days = np.asarray(day_c.categories)
        self.attrs = np.asarray(att_c.categories)
        self.A = n_att
        del rest

        # gold facts -> candidate id (or -1 when no source proposes the truth)
        gd = pd.Categorical(gold["day"].astype(str), categories=day_c.categories).codes
        go = pd.Categorical(gold["obj"].astype(str), categories=obj_c.categories).codes
        ga = pd.Categorical(gold["attr"].astype(str), categories=att_c.categories).codes
        gv = pd.Categorical(gold["val"].astype(str), categories=val_c.categories).codes
        okf = (gd >= 0) & (go >= 0) & (ga >= 0)
        gk = np.where(okf, (gd.astype(np.int64) * n_obj + go) * n_att + ga, -1)
        gf = np.searchsorted(fkeys, gk)
        okf &= (gf < self.F) & (fkeys[np.minimum(gf, self.F - 1)] == gk)
        gpair = np.where(okf & (gv >= 0), gf.astype(np.int64) * self.V + gv, -1)
        gc = np.searchsorted(ckeys, gpair)
        okc = (gv >= 0) & (gc < self.C) & (ckeys[np.minimum(gc, self.C - 1)] == gpair)
        self.gold_fact = gf[okf]
        self.gold_cand = np.where(okc[okf], gc[okf], -1)
        self.G = len(self.gold_fact)
        del fkeys, ckeys, gk, gpair, gc, gd, go, ga, gv

        self.n_claims = len(self.cl_src)
        self.src_nclaims = np.bincount(self.cl_src, minlength=self.S).astype(float)
        self._cand_attr = self.fact_attr[self.cand_fact]
        self.cl_fact = self.cand_fact[self.cl_cand]
        self._cl_attr = self._cand_attr[self.cl_cand]
        rng = np.random.default_rng(12345)
        self._tb = rng.random(self.C) * 1e-9        # deterministic tie-break

        # claims ordered by candidate, so per-candidate maxima are a segment
        # reduction rather than an unbuffered scatter
        self.cl_order = np.argsort(self.cl_cand, kind="stable")
        cs = self.cl_cand[self.cl_order]
        self.cand_cl_ptr = np.searchsorted(cs, np.arange(self.C + 1))

        self.gold_by_fact = np.full(self.F, -1, dtype=np.int64)
        self.gold_by_fact[self.gold_fact] = self.gold_cand

        # fast path: adjudicated facts are always gold facts, so trust fitting
        # and cross-fitted selection only ever touch this claim subset
        isg = np.zeros(self.F, dtype=bool)
        isg[self.gold_fact] = True
        gsel = isg[self.cl_fact]
        self.g_cl = np.flatnonzero(gsel)
        self.g_fact = self.cl_fact[gsel]
        self.g_src = self.cl_src[gsel]
        self.g_cand = self.cl_cand[gsel]
        self.g_attr = self._cl_attr[gsel]
        self.g_idx = self.g_src * self.A + self.fact_attr[self.g_fact]

    # ---- segment reductions -------------------------------------------
    def seg_sum(self, x):
        out = np.zeros(self.F)
        out[self.fact_nz] = np.add.reduceat(x, self.st_nz)
        return out

    def seg_max(self, x):
        out = np.full(self.F, -np.inf)
        out[self.fact_nz] = np.maximum.reduceat(x, self.st_nz)
        return out

    def seg_argmax(self, score):
        key = score + self._tb
        mx = np.maximum.reduceat(key, self.st_nz)
        is_max = key == np.repeat(mx, self.rep_nz)
        big = np.where(is_max, np.arange(self.C), _INTMAX)
        first = np.minimum.reduceat(big, self.st_nz)
        out = np.full(self.F, -1, dtype=np.int64)
        out[self.fact_nz] = first
        return out

    def cand_support(self):
        return np.bincount(self.cl_cand, minlength=self.C).astype(float)

    def cand_max(self, w_claim):
        """Per-candidate maximum of a claim-indexed array."""
        st = self.cand_cl_ptr[:-1]
        out = np.zeros(self.C)
        nz = self.cand_cl_ptr[1:] > st
        out[nz] = np.maximum.reduceat(w_claim[self.cl_order], st[nz])
        return out

    def weighted_support(self, w_claim):
        return np.bincount(self.cl_cand, weights=w_claim, minlength=self.C)

    def cand_attr(self):
        return self._cand_attr

    def norm_within_fact(self, x):
        den = np.repeat(np.add.reduceat(x, self.st_nz), self.rep_nz)
        out = np.zeros(self.C)
        out = x / np.maximum(den, 1e-300)
        return out


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def eval_vector(P: Problem, pred_cand):
    pc = pred_cand[P.gold_fact]
    return ((pc >= 0) & (pc == P.gold_cand)).astype(np.float64)


def evaluate(P: Problem, pred_cand, per_attr=False):
    ok = eval_vector(P, pred_cand)
    acc = float(ok.mean()) if len(ok) else float("nan")
    if not per_attr:
        return acc
    a = P.fact_attr[P.gold_fact]
    per = {P.attrs[k]: float(ok[a == k].mean()) for k in range(P.A) if (a == k).any()}
    return acc, per


# --------------------------------------------------------------------------
# unsupervised baselines
# --------------------------------------------------------------------------

def clamp(P, pred, label_facts):
    """Overwrite predictions on adjudicated facts with the adjudicated value.

    Used to give every iterative baseline the same supervision signal as the
    proposed operator: the adjudicated facts are treated as known truth inside
    the fixed-point iteration, so source weights are estimated with the labels.
    """
    if label_facts is None or len(label_facts) == 0:
        return pred
    lf = np.zeros(P.F, dtype=bool)
    lf[label_facts] = True
    lf &= P.gold_by_fact >= 0
    return np.where(lf, P.gold_by_fact, pred)


def m_vote(P, **kw):
    """Plain majority voting over canonicalized value buckets."""
    return P.seg_argmax(P.cand_support())


def m_truthfinder(P, iters=30, gamma=0.3, t0=0.9, tol=1e-6, label_facts=None, **kw):
    """TruthFinder (Yin, Han & Yu, TKDE 2008), similarity-free variant."""
    t = np.full(P.S, t0)
    conf = None
    for _ in range(iters):
        tau = -np.log(np.clip(1.0 - t, 1e-12, None))
        sigma = P.weighted_support(tau[P.cl_src])
        conf = 1.0 / (1.0 + np.exp(-gamma * sigma))
        conf = _clamp_score(P, conf, label_facts, boost=1.0)
        t_new = np.clip(np.bincount(P.cl_src, weights=conf[P.cl_cand], minlength=P.S)
                        / np.maximum(P.src_nclaims, 1.0), 1e-6, 1 - 1e-6)
        if np.max(np.abs(t_new - t)) < tol:
            t = t_new
            break
        t = t_new
    tau = -np.log(np.clip(1.0 - t, 1e-12, None))
    conf = 1.0 / (1.0 + np.exp(-gamma * P.weighted_support(tau[P.cl_src])))
    return clamp(P, P.seg_argmax(conf), label_facts)


def _clamp_score(P, score, label_facts, boost=1e6):
    if label_facts is None or len(label_facts) == 0:
        return score
    lf = np.zeros(P.F, dtype=bool)
    lf[label_facts] = True
    lf &= P.gold_by_fact >= 0
    out = np.where(lf[P.cand_fact], 0.0, score)
    gc = P.gold_by_fact[np.flatnonzero(lf)]
    out[gc] = boost
    return out


def _accu(P, iters=30, popularity=False, tol=1e-6, label_facts=None):
    """Accu / PopAccu (Dong et al., PVLDB 2009 / 2013)."""
    acc = np.full(P.S, 0.8)
    if popularity:
        n_false = np.maximum(P.rep[P.cand_fact] - 1, 1).astype(float)
    else:
        n_false = np.full(P.C, 100.0)
    log_n = np.log(n_false)
    sup = P.cand_support()
    prob = None
    for _ in range(iters):
        a = np.clip(acc, 0.5 + 1e-6, 1 - 1e-6)
        logw = np.log(a / (1.0 - a))
        score = P.weighted_support(logw[P.cl_src]) + sup * log_n
        mx = np.repeat(np.maximum.reduceat(score, P.st_nz), P.rep_nz)
        e = np.exp(np.clip(score - mx, -60, 0))
        den = np.repeat(np.add.reduceat(e, P.st_nz), P.rep_nz)
        prob = e / np.maximum(den, 1e-300)
        acc_new = np.bincount(P.cl_src, weights=prob[P.cl_cand], minlength=P.S) \
            / np.maximum(P.src_nclaims, 1.0)
        if np.max(np.abs(acc_new - acc)) < tol:
            acc = acc_new
            break
        acc = acc_new
    return clamp(P, P.seg_argmax(prob), label_facts), acc


def m_accu(P, label_facts=None, **kw):
    return _accu(P, popularity=False, label_facts=label_facts)[0]


def m_popaccu(P, label_facts=None, **kw):
    return _accu(P, popularity=True, label_facts=label_facts)[0]


def m_investment(P, iters=20, g=1.2, tol=1e-8, **kw):
    """Investment (Pasternack & Roth, COLING 2010)."""
    T = np.ones(P.S)
    n_s = np.maximum(P.src_nclaims, 1.0)
    for _ in range(iters):
        share = (T / n_s)[P.cl_src]
        H = P.weighted_support(share)
        B = np.power(np.maximum(H, 1e-12), g)
        ratio = B / np.maximum(H, 1e-12)
        T_new = np.bincount(P.cl_src, weights=share * ratio[P.cl_cand], minlength=P.S)
        T_new = T_new / max(T_new.mean(), 1e-12)
        if np.max(np.abs(T_new - T)) < tol:
            T = T_new
            break
        T = T_new
    H = P.weighted_support((T / n_s)[P.cl_src])
    return P.seg_argmax(H)


def m_pooled_investment(P, iters=20, g=1.4, tol=1e-8, **kw):
    """PooledInvestment (Pasternack & Roth, COLING 2010)."""
    T = np.ones(P.S)
    n_s = np.maximum(P.src_nclaims, 1.0)
    B = None
    for _ in range(iters):
        share = (T / n_s)[P.cl_src]
        H = P.weighted_support(share)
        Hg = np.power(np.maximum(H, 1e-12), g)
        den = np.repeat(np.add.reduceat(Hg, P.st_nz), P.rep_nz)
        tot = np.repeat(np.add.reduceat(H, P.st_nz), P.rep_nz)
        B = tot * Hg / np.maximum(den, 1e-300)
        ratio = B / np.maximum(H, 1e-12)
        T_new = np.bincount(P.cl_src, weights=share * ratio[P.cl_cand], minlength=P.S)
        T_new = T_new / max(T_new.mean(), 1e-12)
        if np.max(np.abs(T_new - T)) < tol:
            T = T_new
            break
        T = T_new
    return P.seg_argmax(B)


def m_three_estimates(P, iters=30, tol=1e-7, **kw):
    """3-Estimates (Galland, Abiteboul, Marian & Senellart, WSDM 2010).

    Fixed point over view confidence T, source error eps_s and fact
    difficulty eps_f, following the published update equations.
    """
    eps_s = np.full(P.S, 0.2)
    eps_f = np.full(P.F, 0.2)
    T = P.norm_within_fact(P.cand_support())
    cl_fact = P.cand_fact[P.cl_cand]
    n_f = np.maximum(np.bincount(cl_fact, minlength=P.F), 1).astype(float)
    for _ in range(iters):
        contrib = (1.0 - eps_s[P.cl_src]) * (1.0 - eps_f[cl_fact])
        T = P.norm_within_fact(P.weighted_support(contrib))
        err = 1.0 - T[P.cl_cand]
        es = np.bincount(P.cl_src, weights=err / np.maximum(eps_f[cl_fact], 1e-3),
                         minlength=P.S) / np.maximum(P.src_nclaims, 1.0)
        ef = np.bincount(cl_fact, weights=err / np.maximum(eps_s[P.cl_src], 1e-3),
                         minlength=P.F) / n_f
        es, ef = np.clip(es, 1e-3, 1 - 1e-3), np.clip(ef, 1e-3, 1 - 1e-3)
        if max(np.max(np.abs(es - eps_s)), np.max(np.abs(ef - eps_f))) < tol:
            eps_s, eps_f = es, ef
            break
        eps_s, eps_f = es, ef
    return P.seg_argmax(T)


def m_crh(P, iters=20, label_facts=None, **kw):
    """CRH (Li et al., SIGMOD 2014) with 0/1 loss on canonicalized buckets."""
    pred = clamp(P, m_vote(P), label_facts)
    w = np.ones(P.S)
    for _ in range(iters):
        agree = (P.cl_cand == pred[P.cand_fact[P.cl_cand]]).astype(float)
        loss = np.bincount(P.cl_src, weights=1.0 - agree, minlength=P.S)
        w_new = np.maximum(-np.log(np.maximum(loss, 1e-9) / max(loss.sum(), 1e-12)), 1e-6)
        pred_new = clamp(P, P.seg_argmax(P.weighted_support(w_new[P.cl_src])), label_facts)
        done = np.array_equal(pred_new, pred)
        w, pred = w_new, pred_new
        if done:
            break
    return pred


def m_catd(P, iters=20, alpha=0.05, label_facts=None, **kw):
    """CATD (Li et al., PVLDB 2015): chi-square confidence-aware source weights."""
    pred = clamp(P, m_vote(P), label_facts)
    n_s = np.maximum(P.src_nclaims, 1.0)
    chi = chi2.ppf(1 - alpha / 2, n_s)
    for _ in range(iters):
        agree = (P.cl_cand == pred[P.cand_fact[P.cl_cand]]).astype(float)
        loss = np.bincount(P.cl_src, weights=1.0 - agree, minlength=P.S)
        w = chi / np.maximum(loss, 1e-6)
        w = w / max(w.sum(), 1e-12) * P.S
        pred_new = clamp(P, P.seg_argmax(P.weighted_support(w[P.cl_src])), label_facts)
        done = np.array_equal(pred_new, pred)
        pred = pred_new
        if done:
            break
    return pred


# --------------------------------------------------------------------------
# supervised baselines
# --------------------------------------------------------------------------

def source_stats(P, label_facts, pseudo=None):
    """Per-(source, attribute) success / failure counts on adjudicated facts."""
    succ = np.zeros((P.S, P.A))
    fail = np.zeros((P.S, P.A))
    if label_facts is None or len(label_facts) == 0:
        return succ, fail
    truth = P.gold_by_fact if pseudo is None else pseudo
    lf = np.zeros(P.F, dtype=bool)
    lf[label_facts] = True
    lf &= truth >= 0
    if pseudo is None:
        sel = lf[P.g_fact]
        idx = P.g_idx[sel]
        hit = (P.g_cand[sel] == truth[P.g_fact[sel]]).astype(float)
    else:
        fc = P.cl_fact
        sel = lf[fc]
        idx = P.cl_src[sel] * P.A + P.fact_attr[fc[sel]]
        hit = (P.cl_cand[sel] == truth[fc[sel]]).astype(float)
    succ = np.bincount(idx, weights=hit, minlength=P.S * P.A).reshape(P.S, P.A)
    tot = np.bincount(idx, minlength=P.S * P.A).reshape(P.S, P.A).astype(float)
    return succ, tot - succ


def m_source_priority(P, label_facts=None, eval_facts=None, **kw):
    succ, fail = source_stats(P, label_facts)
    acc = (succ.sum(1) + 1.0) / (succ.sum(1) + fail.sum(1) + 2.0)
    rank = np.argsort(np.argsort(-acc)).astype(float)
    return P.seg_argmax(P.weighted_support(np.power(0.5, rank)[P.cl_src]))


def m_weighted_vote(P, label_facts=None, eval_facts=None, **kw):
    succ, fail = source_stats(P, label_facts)
    acc = (succ.sum(1) + 1.0) / (succ.sum(1) + fail.sum(1) + 2.0)
    return P.seg_argmax(P.weighted_support(acc[P.cl_src]))


def m_weighted_vote_attr(P, label_facts=None, eval_facts=None, **kw):
    succ, fail = source_stats(P, label_facts)
    acc = (succ + 1.0) / (succ + fail + 2.0)
    return P.seg_argmax(P.weighted_support(acc[P.cl_src, P._cl_attr]))


def m_gbdt(P, label_facts=None, seed=0, eval_facts=None, **kw):
    """Learning-to-fuse: gradient-boosted trees scoring every candidate."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    succ, fail = source_stats(P, label_facts)
    acc_sa = (succ + 1.0) / (succ + fail + 2.0)
    acc_s = (succ.sum(1) + 1.0) / (succ.sum(1) + fail.sum(1) + 2.0)
    n_sa = succ + fail

    sup = P.cand_support()
    tot = np.repeat(np.add.reduceat(sup, P.st_nz), P.rep_nz)
    ncand = np.repeat(P.rep_nz, P.rep_nz).astype(float)
    ca = P.cand_attr()
    wsa = acc_sa[P.cl_src, P._cl_attr]
    sum_sa = P.weighted_support(wsa)
    max_sa = P.cand_max(wsa)
    sum_s = P.weighted_support(acc_s[P.cl_src])
    sum_n = P.weighted_support(n_sa[P.cl_src, P._cl_attr])

    X = np.column_stack([sup, sup / np.maximum(tot, 1), ncand, sum_sa,
                         sum_sa / np.maximum(sup, 1), max_sa, sum_s,
                         sum_n / np.maximum(sup, 1), ca.astype(float)])
    lf = np.zeros(P.F, dtype=bool)
    if label_facts is not None:
        lf[label_facts] = True
    lf &= P.gold_by_fact >= 0
    tr = lf[P.cand_fact]
    y = (np.arange(P.C) == P.gold_by_fact[P.cand_fact]).astype(int)
    if tr.sum() < 20 or y[tr].sum() < 5:
        return m_weighted_vote_attr(P, label_facts)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                         random_state=seed)
    clf.fit(X[tr], y[tr])
    if eval_facts is None:
        return P.seg_argmax(clf.predict_proba(X)[:, 1])
    # streaming use: only the current day's facts need a decision
    keep = np.zeros(P.F, dtype=bool)
    keep[eval_facts] = True
    m = keep[P.cand_fact]
    score = np.zeros(P.C)
    if m.any():
        score[m] = clf.predict_proba(X[m])[:, 1]
    return P.seg_argmax(score)


# --------------------------------------------------------------------------
# proposed operator
# --------------------------------------------------------------------------

def beta_summary(a, b, kind="lcb", delta=0.05):
    if kind == "mean":
        return a / (a + b)
    if kind == "map":
        return np.where((a > 1) & (b > 1), (a - 1) / np.maximum(a + b - 2, 1e-9), a / (a + b))
    return beta_dist.ppf(delta, a, b)


def trust_from_counts(succ, fail, a0=2.0, b0=2.0, kind="lcb", delta=0.05):
    return beta_summary(succ + a0, fail + b0, kind=kind, delta=delta)


def tcf_score(P, w_table):
    return P.weighted_support(w_table[P.cl_src, P._cl_attr])


def m_tcf(P, label_facts=None, kind="lcb", delta=0.05, a0=2.0, b0=2.0,
          bootstrap=True, rounds=1, w_table=None, abstain=None,
          return_extra=False, **kw):
    """Trust-calibrated associative fusion (the proposed operator).

    Trust is a per-(source, attribute) Beta posterior summary.  Evidence comes
    from adjudicated facts (`label_facts`) and, when `bootstrap` is set, from
    self-supervised pseudo-labels produced by a plain-vote pass over the
    remaining facts.  No iteration to a fixed point is used.
    """
    if w_table is None:
        succ, fail = source_stats(P, label_facts)
        if bootstrap:
            lf = np.zeros(P.F, dtype=bool)
            if label_facts is not None:
                lf[label_facts] = True
            fc = P.cand_fact[P.cl_cand]
            keep = ~lf[fc]
            idx = P.cl_src[keep] * P.A + P.fact_attr[fc[keep]]
            pred = m_vote(P)
            ps = pt = None
            for _ in range(rounds):
                hit = (P.cl_cand[keep] == pred[fc[keep]]).astype(float)
                ps = np.bincount(idx, weights=hit, minlength=P.S * P.A).reshape(P.S, P.A)
                pt = np.bincount(idx, minlength=P.S * P.A).reshape(P.S, P.A).astype(float)
                w = trust_from_counts(succ + ps, fail + (pt - ps), a0, b0, kind, delta)
                pred = P.seg_argmax(tcf_score(P, w))
            succ, fail = succ + ps, fail + (pt - ps)
        w_table = trust_from_counts(succ, fail, a0, b0, kind, delta)
    score = tcf_score(P, w_table)
    pred = P.seg_argmax(score)
    if abstain is not None:
        tot = np.repeat(np.add.reduceat(score, P.st_nz), P.rep_nz)
        share = np.zeros(P.F)
        good = pred >= 0
        share[good] = score[pred[good]] / np.maximum(tot[pred[good]], 1e-12)
        pred = np.where(share >= abstain, pred, -1)
    if return_extra:
        return pred, w_table, score
    return pred


def tcf_margin(P, score, pred):
    """Normalized winning share used as the abstention / confidence signal."""
    tot = np.repeat(np.add.reduceat(score, P.st_nz), P.rep_nz)
    out = np.zeros(P.F)
    good = pred >= 0
    out[good] = score[pred[good]] / np.maximum(tot[pred[good]], 1e-12)
    return out


def m_logodds_vote(P, label_facts=None, eps=1e-3, **kw):
    """Naive-Bayes fusion: sum of log-odds of per-(source, attribute) accuracy.

    Under conditional independence of source claims this is the Bayes-optimal
    combination rule, so it is the natural strong competitor to the power-mean
    family at p = 1.
    """
    succ, fail = source_stats(P, label_facts)
    acc = np.clip((succ + 1.0) / (succ + fail + 2.0), eps, 1 - eps)
    lo = np.log(acc / (1.0 - acc))
    n_false = np.maximum(P.rep[P.cl_fact] - 1, 1).astype(float)
    score = P.weighted_support(lo[P.cl_src, P._cl_attr] + np.log(n_false))
    return P.seg_argmax(score)
