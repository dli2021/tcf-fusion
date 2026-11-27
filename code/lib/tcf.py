"""TCF: trust-calibrated associative claim fusion.

Aggregation operator
    W_p(k, j, v) = sum_{s in S(k,j,v)} w_{s,j}^p          (p finite)
    W_inf(k,j,v) = max_{s in S(k,j,v)} w_{s,j}
    y*(k,j)      = argmax_v W_p(k,j,v)   with a deterministic tie-break

p = 1 is trust-weighted value agreement, p -> inf is rank selection by the
most trusted claim.  Every member of the family is a sum (or max) reducer, so
the whole family shares one associative execution plan.

Trust w_{s,j} is a Beta/Bernoulli posterior summary per (source, attribute).
"""
from __future__ import annotations
import numpy as np
from .fusion import (Problem, source_stats, trust_from_counts,
                     beta_summary, m_vote)

_BIG = np.iinfo(np.int64).max

P_GRID = (1.0, 2.0, 4.0, 8.0, 16.0, np.inf)


# --------------------------------------------------------------------------
# trust table
# --------------------------------------------------------------------------

def hier_posterior(succ, fail, a0=2.0, b0=2.0, kappa=0.0):
    """Beta posterior counts for a (source, attribute) cell.

    With kappa = 0 this is the plain conjugate posterior under the weakly
    informative prior Beta(a0, b0), which is the default.  A positive kappa adds
    kappa pseudo-observations drawn from the source's own pooled reliability, so
    a thinly observed attribute borrows strength from the rest of that source;
    this variant is evaluated in the ablation.
    """
    if kappa <= 0:
        return a0 + succ, b0 + fail
    s_tot = succ.sum(1, keepdims=True)
    f_tot = fail.sum(1, keepdims=True)
    m = (s_tot + a0) / (s_tot + f_tot + a0 + b0)
    return a0 + kappa * m + succ, b0 + kappa * (1.0 - m) + fail


def fit_trust(P: Problem, label_facts, kind="lcb", delta=0.05, a0=2.0, b0=2.0,
              bootstrap=False, rounds=1, p=1.0, kappa=0.0):
    """Beta posterior summary per (source, attribute).

    `bootstrap` adds self-supervised pseudo-labels from a plain-vote pass over
    the unadjudicated facts, so the operator also runs with an empty budget.
    """
    succ, fail = source_stats(P, label_facts)
    if bootstrap:
        lf = np.zeros(P.F, dtype=bool)
        if label_facts is not None and len(label_facts):
            lf[label_facts] = True
        fc = P.cl_fact
        keep = ~lf[fc]
        idx = P.cl_src[keep] * P.A + P.fact_attr[fc[keep]]
        pred = m_vote(P)
        ps = pt = None
        for _ in range(rounds):
            hit = (P.cl_cand[keep] == pred[fc[keep]]).astype(float)
            ps = np.bincount(idx, weights=hit, minlength=P.S * P.A).reshape(P.S, P.A)
            pt = np.bincount(idx, minlength=P.S * P.A).reshape(P.S, P.A).astype(float)
            aa, bb = hier_posterior(succ + ps, fail + (pt - ps), a0, b0, kappa)
            w = beta_summary(aa, bb, kind, delta)
            pred = P.seg_argmax(agg_score(P, w, p))
        succ, fail = succ + ps, fail + (pt - ps)
    aa, bb = hier_posterior(succ, fail, a0, b0, kappa)
    return beta_summary(aa, bb, kind, delta), succ, fail


# --------------------------------------------------------------------------
# the aggregation operator
# --------------------------------------------------------------------------

def agg_score(P: Problem, w_table, p=1.0):
    """Power-mean trust mass per candidate (an associative reduction)."""
    w = w_table[P.cl_src, P._cl_attr]
    if np.isinf(p):
        return P.cand_max(w)
    return P.weighted_support(w ** p)


def agg_score_perattr(P: Problem, w_table, p_attr):
    """Aggregation with a per-attribute exponent."""
    w = w_table[P.cl_src, P._cl_attr]
    pv = np.asarray(p_attr, dtype=float)[P._cl_attr]
    fin = ~np.isinf(pv)
    out = np.zeros(P.C)
    if fin.any():
        out += np.bincount(P.cl_cand, weights=np.where(fin, w ** pv, 0.0),
                           minlength=P.C)
    if (~fin).any():
        out += P.cand_max(np.where(fin, 0.0, w))
    return out


def _sub_argmax(P: Problem, w_table, p, facts):
    """argmax restricted to the candidates of `facts` (cheap for small sets)."""
    ptr = P.fact_ptr
    lens = ptr[facts + 1] - ptr[facts]
    keep = lens > 0
    facts, lens = facts[keep], lens[keep]
    if len(facts) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    cidx = np.repeat(ptr[facts], lens) + (np.arange(lens.sum())
                                          - np.repeat(np.cumsum(lens) - lens, lens))
    mask = np.zeros(P.C, dtype=bool)
    mask[cidx] = True
    cl = mask[P.g_cand]
    w = w_table[P.g_src[cl], P.g_attr[cl]]
    cc = P.g_cand[cl]
    if np.isinf(p):
        sc = np.zeros(P.C)
        np.maximum.at(sc, cc, w)
    else:
        sc = np.bincount(cc, weights=w ** p, minlength=P.C)
    key = (sc + P._tb)[cidx]
    starts = np.cumsum(lens) - lens
    mx = np.repeat(np.maximum.reduceat(key, starts), lens)
    big = np.where(key == mx, np.arange(len(key)), _BIG)
    return facts, cidx[np.minimum.reduceat(big, starts)]


def choose_p(P: Problem, label_facts, kind="lcb", delta=0.05, a0=2.0, b0=2.0,
             bootstrap=False, grid=P_GRID, min_per_attr=25, seed=0, folds=5,
             kappa=0.0):
    """Cross-fitted per-attribute choice of the aggregation exponent.

    K-fold cross-fitting over the adjudication sample: the trust table is
    estimated on K-1 folds and every exponent on the grid is scored on the held
    out fold, so the exponent is never selected on the facts that produced the
    trust table it is evaluated with.  A per-attribute exponent is used only
    when that attribute has at least `min_per_attr` adjudicated facts;
    otherwise the corpus-level winner is used.  Ties are resolved toward the
    larger exponent, which is the redundancy-robust end of the family
    (Proposition 2).
    """
    out = np.ones(P.A)
    lf = np.asarray(label_facts)
    lf = lf[P.gold_by_fact[lf] >= 0]
    if len(lf) < 4:
        return out
    K = int(max(2, min(folds, len(lf))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(lf))
    parts = [lf[perm[k::K]] for k in range(K)]
    hits = np.zeros((P.A, len(grid)))
    glob = np.zeros(len(grid))
    for k in range(K):
        te = parts[k]
        tr = np.concatenate([parts[j] for j in range(K) if j != k])
        if len(te) == 0 or len(tr) == 0:
            continue
        w, _, _ = fit_trust(P, tr, kind, delta, a0, b0, bootstrap, kappa=kappa)
        for gi, p in enumerate(grid):
            f, c = _sub_argmax(P, w, p, te)
            ok = (c == P.gold_by_fact[f])
            glob[gi] += ok.sum()
            np.add.at(hits[:, gi], P.fact_attr[f], ok.astype(float))
    out[:] = grid[int(len(grid) - 1 - np.argmax(glob[::-1]))]
    n_per_attr = np.bincount(P.fact_attr[lf], minlength=P.A)
    for a in range(P.A):
        if n_per_attr[a] >= min_per_attr:
            out[a] = grid[int(len(grid) - 1 - np.argmax(hits[a][::-1]))]
    return out


# --------------------------------------------------------------------------
# batch entry point
# --------------------------------------------------------------------------

def choose_config(P: Problem, label_facts, kinds=("mean", "lcb"),
                  kappas=(0.0,), delta=0.05, a0=2.0, b0=2.0,
                  bootstrap=False, grid=P_GRID, min_per_attr=25, seed=0,
                  folds=5):
    """Cross-fit the three knobs of the operator.

    The posterior summary and the per-attribute exponent are selected by K-fold
    cross-fitting on the adjudication pool, so neither is tuned on evaluation
    data.  The shrinkage strength is left at its weakly informative default and
    its effect is reported as a sensitivity analysis.
    """
    lf = np.asarray(label_facts)
    lf = lf[P.gold_by_fact[lf] >= 0]
    if len(lf) < 4:
        return kinds[0], kappas[0], np.ones(P.A)
    K = int(max(2, min(folds, len(lf))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(lf))
    parts = [lf[perm[k::K]] for k in range(K)]
    best, best_cfg = -1.0, (kinds[0], kappas[0], np.ones(P.A))
    for kind in kinds:
        for kappa in kappas:
            p_attr = choose_p(P, lf, kind, delta, a0, b0, bootstrap, grid,
                              min_per_attr, seed, folds, kappa)
            hit = 0.0
            for k in range(K):
                te = parts[k]
                tr = np.concatenate([parts[j] for j in range(K) if j != k])
                if len(te) == 0 or len(tr) == 0:
                    continue
                w, _, _ = fit_trust(P, tr, kind, delta, a0, b0, bootstrap,
                                    kappa=kappa)
                for pv in np.unique(p_attr):
                    f = te[p_attr[P.fact_attr[te]] == pv]
                    if len(f) == 0:
                        continue
                    ff, c = _sub_argmax(P, w, pv, f)
                    hit += (c == P.gold_by_fact[ff]).sum()
            if hit > best:
                best, best_cfg = hit, (kind, kappa, p_attr)
    return best_cfg


def tcf(P: Problem, label_facts=None, kind="auto", delta=0.05, a0=2.0, b0=2.0,
        bootstrap=False, p="auto", abstain=None, min_per_attr=25, seed=0,
        w_table=None, grid=P_GRID, kappa=0.0, folds=5,
        return_extra=False, **kw):
    has_lab = label_facts is not None and len(label_facts) > 0
    if kind == "auto":
        if has_lab:
            kind, kappa, p_auto = choose_config(
                P, label_facts, ("mean", "lcb"), (kappa,), delta, a0, b0,
                bootstrap, grid, min_per_attr, seed, folds)
        else:
            kind, p_auto = "mean", np.ones(P.A)
    else:
        p_auto = None
    if w_table is None:
        w_table, succ, fail = fit_trust(P, label_facts, kind, delta, a0, b0,
                                        bootstrap, kappa=kappa)
    else:
        succ = fail = None
    if isinstance(p, str) and p == "auto":
        if p_auto is not None:
            p_attr = p_auto
        else:
            p_attr = (choose_p(P, label_facts, kind, delta, a0, b0, bootstrap,
                               grid, min_per_attr, seed, folds, kappa)
                      if has_lab else np.ones(P.A))
    else:
        p_attr = np.full(P.A, float(p))
    score = agg_score_perattr(P, w_table, p_attr)
    pred = P.seg_argmax(score)
    if abstain is not None:
        pred = np.where(margin(P, score, pred) >= abstain, pred, -1)
    if return_extra:
        return pred, dict(w=w_table, score=score, p_attr=p_attr, kind=kind,
                          kappa=kappa, succ=succ, fail=fail)
    return pred


def margin(P: Problem, score, pred):
    """Normalized winning share, used as the confidence / abstention signal."""
    tot = np.repeat(np.add.reduceat(score, P.st_nz), P.rep_nz)
    out = np.zeros(P.F)
    good = pred >= 0
    out[good] = score[pred[good]] / np.maximum(tot[pred[good]], 1e-12)
    return out
