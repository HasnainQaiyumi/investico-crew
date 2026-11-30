"""Forecast: how much will this month's spending come to? Shown only when it beats the plain rule on his own past.

Two forecasters of the days ahead, each a Monte Carlo (PATHS futures) of the remaining days of the month:
* the baseline ('weekday average'): each day is a random draw from the same weekday in the last 8 weeks (its mean is the plain
  same-weekday average of the last 8 weeks);
* the model ('recent weeks weigh more, big one-offs capped'): the same weekday in the last 26 weeks, each week weighing half as much
  every HALF_WEEKS (8) weeks back, and every day capped at the 95th percentile of those 26 weeks, so one splurge does not lift every
  forecast for two months.
The exam is a rolling-origin backtest on his own settled days: from origins 7 days apart (so no two tests share a day), each
forecaster gives the total of the next 7 days using only the days before the origin; the typical miss is the mean absolute error of
those 7-day totals. The model is shown (`shown`, `model` names it) only with at least 30 origins and a smaller typical miss than the
baseline; otherwise the baseline's numbers are published and `note` says why. monthEnd = what is already spent this month (the
summary's days, today included) + the rest (tomorrow to the month's end), each as the 10/50/90% of the futures.

The learned forecaster (`python -m crew.ml forecast`, its own daily workflow) writes the same file with `by` "ml". While its copy
is younger than ML_FRESH_H hours and for this month, this agent leaves it in place (code `ml_fresh`); it is the fallback.

Scorecard (crew/forecast/scores.json, crew.scorecard): one prediction per month, whichever forecaster's copy is in the file: the
first one made on or after day KEEP_FROM (8) of the month (an earlier one stands only until then). Once every day of that month is
in the series and settled (never the trailing quiet days while the bank data looks behind), it is scored: the miss is |monthEnd p50 - the real total|, and a hit is a real total inside the 10-90%
range. A month whose days never all arrive is dropped after 4 months.
"""
import calendar
import random
from datetime import date, timedelta

from .. import inputs, scorecard, series
from ..runtime import Agent, register
from ..util import aed, iso, parse_day, parse_iso, today_of

OUT = "crew/forecast/latest.json"
PATHS = 5000
NAIVE_WEEKS, MODEL_WEEKS, HALF_WEEKS, CAP_Q = 8, 26, 8.0, 0.95
HORIZON, MIN_ORIGINS = 7, 30
REVISION = "f1"
ML_FRESH_H = 30           # hours a copy from the learned forecaster (crew/ml/forecast.py) is kept in place of this agent's own
KEEP_FROM, GIVE_UP_MONTHS = 8, 4
MODEL_NAME, NAIVE_NAME = "weekday, recent weeks weigh more, big one-offs capped", "weekday average"


def naive_pool(by, origin, wd):
    """The same weekday in the NAIVE_WEEKS weeks before origin: (values, None = equal weights)."""
    days = (origin - timedelta(days=k) for k in range(1, 7 * NAIVE_WEEKS + 1))
    return [by[d] for d in days if d.weekday() == wd and d in by], None


def _cap(by, origin):
    xs = sorted(v for d, v in by.items() if origin - timedelta(days=7 * MODEL_WEEKS) <= d < origin)
    return xs[min(len(xs) - 1, int(CAP_Q * len(xs)))] if xs else None


def model_pool(by, origin, wd, cap=None):
    cap = _cap(by, origin) if cap is None else cap
    xs, ws = [], []
    for k in range(1, 7 * MODEL_WEEKS + 1):
        d = origin - timedelta(days=k)
        if d in by and d.weekday() == wd:
            xs.append(min(by[d], cap))
            ws.append(0.5 ** (((k - 1) // 7) / HALF_WEEKS))
    return xs, ws


def point(pool):
    xs, ws = pool
    if not xs:
        return None
    if ws is None:
        return sum(xs) / len(xs)
    return sum(x * w for x, w in zip(xs, ws)) / sum(ws)


def exam(rows):
    """Pure: {n, maeModel, maeNaive, passed} from origins 7 days apart, each forecasting the next 7 days' total."""
    by = {date.fromisoformat(r["day"]): r["spendAed"] for r in rows}
    if not by:
        return {"n": 0, "maeModel": None, "maeNaive": None, "passed": False}
    first, last = min(by), max(by)
    errs_m, errs_n = [], []
    o = last - timedelta(days=HORIZON - 1)
    while o - timedelta(days=7 * NAIVE_WEEKS) >= first:
        target = [o + timedelta(days=i) for i in range(HORIZON)]
        if all(d in by for d in target):
            cap = _cap(by, o)
            fm = [point(model_pool(by, o, d.weekday(), cap)) for d in target]
            fn = [point(naive_pool(by, o, d.weekday())) for d in target]
            if None not in fm and None not in fn:
                actual = sum(by[d] for d in target)
                errs_m.append(abs(sum(fm) - actual))
                errs_n.append(abs(sum(fn) - actual))
        o -= timedelta(days=7)
    n = len(errs_m)
    if not n:
        return {"n": 0, "maeModel": None, "maeNaive": None, "passed": False}
    mm, mn = sum(errs_m) / n, sum(errs_n) / n
    return {"n": n, "maeModel": round(mm, 2), "maeNaive": round(mn, 2), "passed": n >= MIN_ORIGINS and mm < mn}


def rest_of_month(by, origin, days, use_model, paths, seed):
    """Pure: (p10, p50, p90) of the total over `days`, drawing each day from its weekday pool as of `origin`."""
    if not days:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    cap = _cap(by, origin)
    pools = {}
    for wd in range(7):
        pools[wd] = model_pool(by, origin, wd, cap) if use_model else naive_pool(by, origin, wd)
    tot = [0.0] * paths
    for d in days:
        xs, ws = pools[d.weekday()]
        if not xs:
            return None
        draws = rng.choices(xs, weights=ws, k=paths)
        tot = [a + b for a, b in zip(tot, draws)]
    tot.sort()
    return tuple(round(tot[min(paths - 1, int(q * paths))], 2) for q in (0.1, 0.5, 0.9))


def ml_fresh(doc, now, today):
    """True when the file holds the learned forecaster's copy, made within ML_FRESH_H hours, for this month."""
    if not isinstance(doc, dict) or doc.get("by") != "ml" or doc.get("month") != today.isoformat()[:7]:
        return False
    at = parse_iso(doc.get("at"))
    return at is not None and timedelta(0) <= now - at < timedelta(hours=ML_FRESH_H)


def _later_copy(old, new):
    """The forecast kept for a month: the first made on or after day KEEP_FROM replaces one made before it."""
    o, n = parse_day(old.get("made")), parse_day(new.get("made"))
    return bool(o and n and o.day < KEEP_FROM <= n.day)


def score(doc, latest, rows, today, now, lag=series.SETTLE_DAYS):
    """Record this month's forecast from the file (whoever made it) and score the months that are complete. Pure apart from `doc`.
    Returns (scored now, dropped now)."""
    me = (latest or {}).get("monthEnd") if isinstance(latest, dict) else None
    month = (latest or {}).get("month") if isinstance(latest, dict) else None
    if isinstance(me, dict) and all(isinstance(me.get(k), (int, float)) for k in ("p10", "p50", "p90")) and month == today.isoformat()[:7]:
        scorecard.record(doc, {"key": month, "at": iso(now), "made": today.isoformat(), "by": latest.get("by"),
                               "p10": me["p10"], "p50": me["p50"], "p90": me["p90"]}, _later_copy)
    by = {r["day"]: r["spendAed"] for r in series.settled(rows, today, lag)}

    def outcome(pr):
        m = str(pr.get("key"))
        try:
            y, mo = int(m[:4]), int(m[5:7])
        except ValueError:
            return scorecard.DROP
        if m >= today.isoformat()[:7]:
            return None
        n = calendar.monthrange(y, mo)[1]
        days = ["%04d-%02d-%02d" % (y, mo, d) for d in range(1, n + 1)]
        if not all(d in by for d in days):
            months_ago = (today.year - y) * 12 + today.month - mo
            return scorecard.DROP if months_ago > GIVE_UP_MONTHS else None
        actual = round(sum(by[d] for d in days), 2)
        return {"actual": actual, "miss": round(abs(pr["p50"] - actual), 2), "hit": pr["p10"] <= actual <= pr["p90"]}
    return scorecard.settle(doc, outcome)


def card_line(scored, n, hits):
    if not n:
        return "Month-end forecast: nothing to score yet; a whole month has to pass with every day in the bank data."
    miss = sum(p.get("miss") or 0 for p in scored) / n
    return ("Month-end forecast: over %d month%s its middle figure missed by about %s on average; the real total was inside its "
            "10-90%% range in %d of %d." % (n, "" if n == 1 else "s", aed(miss), hits, n))


def keep_score(ctx, summary, latest, today):
    doc = scorecard.load(ctx.store, "forecast")
    done, dropped = score(doc, latest, series.days(ctx.store, summary), today, ctx.now, series.lag_of(summary))
    sc = scorecard.card("forecast", doc, card_line, ctx.now)
    scorecard.save(ctx.store, "forecast", doc)
    return sc, done, dropped


def run(ctx):
    summary, _profile, _latest = inputs.load(ctx.store)
    kept = ctx.store.get(OUT)
    if ml_fresh(kept, ctx.now, today_of(summary, ctx.now)):
        done = dropped = 0
        if summary:
            _sc, done, dropped = keep_score(ctx, summary, kept, today_of(summary, ctx.now))
        ctx.log("ml_fresh", scored=done, dropped=dropped)
        return {"code": "ml_fresh"}
    if not summary:
        ctx.store.put(OUT, {"at": iso(ctx.now), "by": "tick", "model": None, "revision": REVISION, "monthEnd": None, "rest": None,
                            "exam": {"n": 0, "maeModel": None, "maeNaive": None, "passed": False}, "shown": False, "needs": "summary"})
        ctx.log("no_summary")
        return {"code": "no_summary"}
    today = today_of(summary, ctx.now)
    rows = series.days(ctx.store, summary)
    behind, quiet = inputs.stale(summary)
    settled = series.settled(rows[:-quiet] if behind and 0 < quiet < len(rows) else rows, today)
    ex = exam(settled)
    shown = bool(ex["passed"])
    origin = today - timedelta(days=series.SETTLE_DAYS)        # the first day not settled yet: the pools use the days before it
    by = {date.fromisoformat(r["day"]): r["spendAed"] for r in settled}
    end = date(today.year, today.month, calendar.monthrange(today.year, today.month)[1])
    ahead = [today + timedelta(days=i) for i in range(1, (end - today).days + 1)]
    q = rest_of_month(by, origin, ahead, shown, PATHS, "%s:%d" % (today.isoformat(), len(by)))
    spent = sum(r["spendAed"] for r in rows if r["day"][:7] == today.isoformat()[:7] and r["day"] <= today.isoformat())
    if q is None:
        rest = month_end = None
    else:
        rest = {"p10": q[0], "p50": q[1], "p90": q[2]}
        month_end = {k: round(spent + v, 2) for k, v in rest.items()}
    if shown:
        note = "The model beat the weekday average on %d past weeks of your own days, so its numbers are shown." % ex["n"]
    elif ex["n"] < MIN_ORIGINS:
        note = "Only %d past weeks to test on (30 needed), so the plain weekday average is shown." % ex["n"]
    else:
        note = "The model did not beat the plain weekday average on %d past weeks of your own days, so the average is shown." % ex["n"]
    doc = {"at": iso(ctx.now), "by": "tick", "month": today.isoformat()[:7], "model": MODEL_NAME if shown else NAIVE_NAME,
           "revision": REVISION, "monthEnd": month_end, "rest": rest, "exam": ex, "shown": shown, "note": note, "needs": None}
    doc["scorecard"], done, dropped = keep_score(ctx, summary, doc, today)
    ctx.store.put(OUT, doc)
    ctx.log("ok", origins=ex["n"], shown=shown, days=len(ahead), scored=done, dropped=dropped)
    return {"code": "ok"}


register(Agent("forecast", every=360, budget=60, order=45, run=run, doc=__doc__))
