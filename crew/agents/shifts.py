"""Shifts: has his normal changed? Bayesian online changepoint detection on his daily spending, delivery and evening series.

The method is Adams & MacKay (2007), "Bayesian Online Changepoint Detection": the series is a run of segments, each with its own
level and spread; after every day the posterior over the run length (how many days ago the current segment began) is updated with
a constant hazard (a new segment starts on any day with chance 1/HAZARD_DAYS) and, per run length, a normal-gamma model of the
segment (unknown mean and variance; Student-t predictive). The values are log(1 + AED) of settled days, so a big day weighs like a
day twice as big, not like a day 2,000 AED bigger. The prior: the series' own mean (weakly held, kappa 0.1), and as spread the
median variance of its 21-day stretches (a spread from within segments, not across them).

A change on day c is reported only when
* the run-length posterior puts at least 0.8 of its mass within 3 days of c (`prob`), at its most certain within the 120 days after
  c (the filter needs some days after a change to see it; a day's noise never gets near 0.8);
* at least 21 days lie on each side of it (up to the neighbouring changes);
* the level moved by at least 25% (the average AED a day after against before, `before` and `after`).
Neighbouring candidate days (within a week) count as one change, the most certain.
"""
import math

from .. import inputs, series
from ..runtime import Agent, register
from ..util import iso, today_of

OUT = "crew/shifts/latest.json"
NAMES = {"spend": "spendAed", "delivery": "deliveryAed", "evening": "eveningAed"}
HAZARD_DAYS = 120
MIN_SIDE, MASS_CUT, LEVEL_CUT, NEAR, WINDOW = 21, 0.8, 0.25, 3, 120
PRUNE = 1e-10
MAX_SHIFTS = 3


def _prior(xs):
    mu = sum(xs) / len(xs)
    vs = []
    for i in range(0, len(xs) - MIN_SIDE + 1, MIN_SIDE):
        w = xs[i:i + MIN_SIDE]
        m = sum(w) / len(w)
        vs.append(sum((v - m) ** 2 for v in w) / (len(w) - 1))
    vs.sort()
    var = vs[len(vs) // 2] if vs else 0.0
    if var <= 1e-6:
        var = max(1e-4, sum((v - mu) ** 2 for v in xs) / max(1, len(xs) - 1))
    return mu, var


def posteriors(xs, hazard=1.0 / HAZARD_DAYS, k0=0.1, a0=2.0):
    """Pure: after each value t, {run length r: P(the current segment is the last r values)} (Adams & MacKay, normal-gamma)."""
    mu0, var0 = _prior(xs)
    b0 = var0 * (a0 - 1)                # the prior's mean variance is var0
    lh, l1h, cut = math.log(hazard), math.log(1 - hazard), math.log(PRUNE)
    lg, log, log1p, exp, pi = math.lgamma, math.log, math.log1p, math.exp, math.pi

    def logpred(x, m, k, a, b):
        nu = 2 * a
        s2 = b * (k + 1) / (a * k)
        return lg((nu + 1) / 2) - lg(nu / 2) - 0.5 * log(nu * pi * s2) - (nu + 1) / 2 * log1p((x - m) ** 2 / (nu * s2))

    def fresh(x):
        return (k0 * mu0 + x) / (k0 + 1), k0 + 1, a0 + 0.5, b0 + k0 * (x - mu0) ** 2 / (2 * (k0 + 1))
    m, k, a, b = fresh(xs[0])
    R, P, M, K, A, B = [1], [0.0], [m], [k], [a], [b]
    out = [{1: 1.0}]
    for x in xs[1:]:
        grow = [p + logpred(x, m, k, a, b) + l1h for p, m, k, a, b in zip(P, M, K, A, B)]
        cp = lh + logpred(x, mu0, k0, a0, b0)          # a new segment starts here: chance h, predicted by the prior
        top = max(max(grow), cp)
        tot = top + log(sum(exp(v - top) for v in grow) + exp(cp - top))
        m, k, a, b = fresh(x)
        nR, nP, nM, nK, nA, nB = [1], [cp - tot], [m], [k], [a], [b]
        for r, g, m, k, a, b in zip(R, grow, M, K, A, B):
            v = g - tot
            if v < cut:
                continue
            nR.append(r + 1)
            nP.append(v)
            nM.append((k * m + x) / (k + 1))
            nK.append(k + 1)
            nA.append(a + 0.5)
            nB.append(b + k * (x - m) ** 2 / (2 * (k + 1)))
        R, P, M, K, A, B = nR, nP, nM, nK, nA, nB
        out.append({r: exp(p) for r, p in zip(R, P)})
    return out


def certainty(post, c, n):
    """How sure the filter gets that a segment began on index c: the most mass it puts within NEAR days of c, over the WINDOW days
    after c (from MIN_SIDE days on)."""
    best = 0.0
    for t in range(c + MIN_SIDE - 1, min(n - 1, c + WINDOW) + 1):
        hh, r0 = post[t], t - c + 1
        m = sum(hh.get(r, 0.0) for r in range(r0 - NEAR, r0 + NEAR + 1))
        if m > best:
            best = m
    return best


def find(values, days):
    """Pure: the shifts in one series, oldest first: [{day, before, after, prob}] (values in AED, days as ISO strings)."""
    n = len(values)
    if n < 2 * MIN_SIDE:
        return []
    post = posteriors([math.log1p(max(0.0, v)) for v in values])
    cands = [(c, certainty(post, c, n)) for c in range(MIN_SIDE, n - MIN_SIDE + 1)]
    groups = []
    for c, m in cands:
        if m < MASS_CUT:
            continue
        if groups and c - groups[-1][-1][0] <= 7:
            groups[-1].append((c, m))
        else:
            groups.append([(c, m)])
    picks = [max(g, key=lambda cm: cm[1]) for g in groups]
    out, last = [], 0
    for i, (c, m) in enumerate(picks):
        nxt = picks[i + 1][0] if i + 1 < len(picks) else n
        before, after = values[last:c], values[c:nxt]
        if len(before) < MIN_SIDE or len(after) < MIN_SIDE:
            continue
        b, a = sum(before) / len(before), sum(after) / len(after)
        if b > 0 and abs(a / b - 1) >= LEVEL_CUT:
            out.append({"day": days[c], "before": round(b, 2), "after": round(a, 2), "prob": round(m, 3)})
            last = c
    return out[-MAX_SHIFTS:]


def analyse(rows, today):
    rows = series.settled(rows, today)
    out = []
    for name, field in NAMES.items():
        vals, days = [r[field] for r in rows], [r["day"] for r in rows]
        for s in find(vals, days):
            out.append(dict({"name": name}, **s))
    return out


def run(ctx):
    summary, _profile, _latest = inputs.load(ctx.store)
    if not summary:
        ctx.store.put(OUT, {"at": iso(ctx.now), "series": [], "days": 0, "needs": "summary"})
        ctx.log("no_summary")
        return {"code": "no_summary"}
    rows = series.days(ctx.store, summary)
    today = today_of(summary, ctx.now)
    behind, quiet = inputs.stale(summary)
    if behind and quiet > 0:                  # the newest quiet days are probably bank emails not yet in, not a change
        rows = rows[:-quiet] if quiet < len(rows) else []
    found = analyse(rows, today)
    ctx.store.put(OUT, {"at": iso(ctx.now), "series": found, "days": len(series.settled(rows, today)), "needs": None,
                        "method": "Bayesian online changepoint detection (Adams & MacKay 2007), normal-gamma on log(1 + AED) of "
                                  "settled days; shown when 80%+ of the posterior is within 3 days of the change, 21+ days on "
                                  "each side and the level moved 25%+"})
    ctx.log("ok", days=len(rows), shifts=len(found))
    return {"code": "ok"}


register(Agent("shifts", every=360, budget=60, order=40, run=run, doc=__doc__))
