"""Habits: his own normal, learned day by day, and the days that broke it.

Two kinds of memory:
* robust baselines from the last 26 weeks of the longer series (crew.series: the history agent's settled days plus the summary's
  own days): per weekday the median and a MAD-based spread (1.4826 x MAD), the same for evening
  and food-delivery spending. One big day barely moves a median, so a single splurge cannot hide the next one;
* a running memory that keeps learning when the summary's window slides: per weekday (and for evening and delivery) an
  exponentially weighted mean and variance, each day weighing half as much after HALF_LIFE_DAYS (60 days). A day is learned once
  (the state keeps the last day learned per series), so only settled days are learned: never today or the SETTLE_DAYS (2) days
  before it, which bank emails may still be filling in, and nothing at all while the data looks behind (the freshness gate,
  inputs.stale), because the tracker fills a day it has not heard about yet with zeros.

An anomaly is one of the last 14 days whose robust z, 0.6745 x (x - median) / MAD, is 3 or more away from zero against at least 8
comparison days (the same weekday when there are 8 of them, else every other day). A new day well above normal is posted once
on the board (level watch). The payday effect compares the payday and the 4 days after it (from real dates: a payday on the 31st
falls on the last day of a shorter month) with the other days. Every figure is computed from the summary's days.

Merchants (when the tracker's summary sends `merchants`: [{name, category, monthlyAed (the average of the last 3 complete months),
lastMonthAed, thisMonthAed, count3m}]): a merchant is flagged (board, level watch, kind 'merchant', once a month each) when
* this month's pace (thisMonthAed scaled to the whole month, from day PACE_FROM (7) on) or last month is 40% or more above its
  3-month average and at least 200 AED a month more; or
* it is new and recurring: it charged last month and again this month, and nothing in the two months before last (its 3-month
  average is last month's charge alone), at least 50 AED last month.
Merchant names go into the stored lines and `merchants` in the file; they are never printed (the logs carry counts only).

Scorecard (crew/habits/scores.json, crew.scorecard): each unusual day is recorded when first flagged, with the value that makes a
robust z of 3 against the same comparison days (`cut`). Seven days after that day, once late bank items have had time to arrive,
the day's value is read again from the longer series: a hit is a day that still stands out (still past `cut` the same way). A day
missing from the series by then is dropped.
"""
import calendar
import hashlib
import math
from datetime import date, timedelta

from .. import inputs, scorecard, series
from ..runtime import Agent, register
from ..util import WEEKDAYS, aed, has_num, iso, num, parse_day, today_of

OUT = "crew/habits/latest.json"
HALF_LIFE_DAYS = 60
SETTLE_DAYS = 2
RECENT_DAYS, MIN_COMPARE, Z_CUT = 14, 8, 3.0
WINDOW_DAYS = 182          # the robust baselines look back 26 weeks of the longer series (history + the summary's own days)
SERIES = {"day": "spendAed", "evening": "eveningAed", "delivery": "deliveryAed"}
BOARD_KIND = {"day": "spend_day", "evening": "evening", "delivery": "delivery"}
DRIFT, DRIFT_MIN_AED, PACE_FROM, NEW_MIN_AED = 1.4, 200.0, 7, 50.0
CONFIRM_DAYS = 7          # an unusual day is scored this many days later, once late bank items have had time to arrive


def median(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return None
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mad(xs, med=None):
    med = median(xs) if med is None else med
    return median([abs(x - med) for x in xs]) if xs else None


def robust_z(x, xs):
    """0.6745 x (x - median) / MAD. When over half the days are equal (MAD 0), the mean absolute deviation from the median is used
    instead (z = (x - median) / (1.2533 x meanAD)); None when every day is the same."""
    med = median(xs)
    m = mad(xs, med)
    if m:
        return 0.6745 * (x - med) / m
    mean_ad = sum(abs(v - med) for v in xs) / len(xs)
    return (x - med) / (1.253314 * mean_ad) if mean_ad else None


def z_cut(x, xs):
    """The value that makes a robust z of +-Z_CUT against xs, on x's side of the median (robust_z's own two cases), or None."""
    med = median(xs)
    m = mad(xs, med)
    sign = 1 if x >= med else -1
    if m:
        return med + sign * Z_CUT * m / 0.6745
    mean_ad = sum(abs(v - med) for v in xs) / len(xs)
    return med + sign * Z_CUT * 1.253314 * mean_ad if mean_ad else None


def _r2(x):
    return None if x is None else round(x, 2)


def days_of(summary):
    rows = []
    for d in summary.get("days") or []:
        if not isinstance(d, dict):
            continue
        day = parse_day(d.get("day"))
        if day:
            rows.append((day, {k: num(d.get(f)) for k, f in SERIES.items()}))
    rows.sort(key=lambda r: r[0])
    return rows


def ew_learn(state, key, day, x):
    """One day into the running memory of `key`: weights decay by half every HALF_LIFE_DAYS (West's weighted update)."""
    s = state.get(key) or {"w": 0.0, "mean": 0.0, "s": 0.0, "last": None}
    last = parse_day(s.get("last"))
    if last and day <= last:
        return False
    decay = 0.5 ** ((day - last).days / HALF_LIFE_DAYS) if last else 0.0
    w = s["w"] * decay + 1.0
    delta = x - s["mean"]
    mean = s["mean"] + delta / w
    sq = s["s"] * decay + delta * (x - mean)
    state[key] = {"w": w, "mean": mean, "s": max(0.0, sq), "last": day.isoformat()}
    return True


def ew_view(s):
    if not s or not s.get("w"):
        return None, None
    return round(s["mean"], 2), round(math.sqrt(s["s"] / s["w"]), 2)


def payday_on_or_before(d, pd):
    """The most recent payday on or before d, the day of the month clamped to the month's length."""
    p = date(d.year, d.month, min(pd, calendar.monthrange(d.year, d.month)[1]))
    if p <= d:
        return p
    y, m = (d.year, d.month - 1) if d.month > 1 else (d.year - 1, 12)
    return date(y, m, min(pd, calendar.monthrange(y, m)[1]))


def after_payday(d, pd):
    """d is the payday or one of the 4 days after it."""
    return 0 <= (d - payday_on_or_before(d, pd)).days <= 4


def analyse(summary, profile, state, today):
    """Pure: (latest, new_state, learned). `state` is the running memory {key: {w, mean, s, last}}."""
    rows = days_of(summary)
    state = {k: dict(v) for k, v in (state or {}).items() if isinstance(v, dict)}
    learned = 0
    settled = today - timedelta(days=SETTLE_DAYS)
    behind = inputs.stale(summary)[0]
    for day, v in rows:
        if behind or day >= settled:
            continue
        learned += ew_learn(state, "wd%d" % day.weekday(), day, v["day"])
        learned += ew_learn(state, "evening", day, v["evening"])
        learned += ew_learn(state, "delivery", day, v["delivery"])
    weekday = []
    for i, name in enumerate(WEEKDAYS):
        xs = [v["day"] for d, v in rows if d.weekday() == i and d < today]
        mean, sd = ew_view(state.get("wd%d" % i))
        med = median(xs)
        weekday.append({"day": name, "mean": mean, "sd": sd, "median": None if med is None else round(med, 2),
                        "robustSd": None if not xs else round(1.4826 * mad(xs), 2), "n": len(xs)})
    out = {"days": len(rows), "weekday": weekday, "halfLifeDays": HALF_LIFE_DAYS, "learning": "paused" if behind else "on"}
    for k in ("evening", "delivery"):
        mean, sd = ew_view(state.get(k))
        out[k] = {"mean": mean, "sd": sd}
    pd = inputs.pay_day(summary, profile)
    out["payday"] = None
    if pd:
        near = [v["day"] for d, v in rows if after_payday(d, pd) and d < today]
        other = [v["day"] for d, v in rows if not after_payday(d, pd) and d < today]
        if near and other:
            out["payday"] = {"after": round(sum(near) / len(near), 2), "other": round(sum(other) / len(other), 2)}
    anomalies = []
    recent = [r for r in rows if r[0] > today - timedelta(days=RECENT_DAYS) and r[0] <= today]
    for day, v in recent:
        for kind in SERIES:
            x = v[kind]
            if kind == "day":
                comp = [w["day"] for d, w in rows if d != day and d < today and d.weekday() == day.weekday()]
                same = len(comp) >= MIN_COMPARE
                if not same:
                    comp = [w["day"] for d, w in rows if d != day and d < today]
            else:
                comp, same = [w[kind] for d, w in rows if d != day and d < today], False
            if len(comp) < MIN_COMPARE:
                continue
            z = robust_z(x, comp)
            if z is None or abs(z) < Z_CUT:
                continue
            med = median(comp)
            anomalies.append({"day": day.isoformat(), "kind": kind, "aed": round(x, 2), "z": round(z, 2),
                              "median": round(med, 2), "sameWeekday": same, "cut": _r2(z_cut(x, comp))})
    out["anomalies"] = anomalies
    return out, state, learned


def line_for(a):
    """One plain sentence about an anomaly, with figures computed from it."""
    day = parse_day(a["day"])
    name = WEEKDAYS[day.weekday()]
    times = (" (about %s times your normal day)" % _times(a["aed"] / a["median"])) if a["median"] > 0 else \
        " (on a normal day it is close to nothing)"
    if a["kind"] == "day":
        usual = "your usual %s" % name if a.get("sameWeekday") else "your usual day"
        return "%s's spending (%s) was well above %s%s." % (name, a["day"], usual, times)
    what = "evening spending" if a["kind"] == "evening" else "food delivery"
    return "%s's %s (%s) was well above your usual%s." % (name, what, a["day"], times)


def _times(r):
    return ("%.1f" % r).rstrip("0").rstrip(".") if r < 10 else "%.0f" % r


def item_for(a, now):
    return {"id": "anomaly-%s-%s" % (a["kind"], a["day"]), "at": iso(now), "level": "watch", "kind": BOARD_KIND[a["kind"]],
            "line": line_for(a), "aedYear": None, "ttlH": 72}


def merchant_flags(summary, today):
    """Pure: the merchants whose spending broke their own 3-month habit, and the new recurring ones."""
    out = []
    n_days = calendar.monthrange(today.year, today.month)[1]
    for m in summary.get("merchants") or []:
        if not isinstance(m, dict) or not isinstance(m.get("name"), str) or not m["name"].strip():
            continue
        avg, last, this = (num(m.get(k)) if has_num(m.get(k)) else None for k in ("monthlyAed", "lastMonthAed", "thisMonthAed"))
        if avg is None or avg < 0:
            continue
        pace = round(this * n_days / today.day, 2) if this is not None and today.day >= PACE_FROM else None
        base = {"name": m["name"].strip()[:60], "category": str(m.get("category") or "")[:40] or None, "monthlyAed": round(avg, 2),
                "lastMonthAed": last, "thisMonthAed": this, "paceAed": pace}
        if last is not None and last >= NEW_MIN_AED and (this or 0) > 0 and avg * 3 - last < 1:
            out.append(dict(base, kind="new"))
        elif avg > 0 and pace is not None and pace >= DRIFT * avg and pace - avg >= DRIFT_MIN_AED:
            out.append(dict(base, kind="pace"))
        elif avg > 0 and last is not None and last >= DRIFT * avg and last - avg >= DRIFT_MIN_AED:
            out.append(dict(base, kind="last"))
    return out


def merchant_line(f):
    if f["kind"] == "new":
        return "%s is new and has charged you in each of the last two months (%s last month, %s so far this month)." % (
            f["name"], aed(f["lastMonthAed"]), aed(f["thisMonthAed"]))
    if f["kind"] == "pace":
        return ("%s: about %s this month at the pace so far, against about %s a month on average over the last 3 months." % (
            f["name"], aed(f["paceAed"]), aed(f["monthlyAed"])))
    return "%s: %s last month, against about %s a month on average over the last 3 months." % (
        f["name"], aed(f["lastMonthAed"]), aed(f["monthlyAed"]))


def merchant_item(f, today, now):
    h = hashlib.sha256(f["name"].lower().encode()).hexdigest()[:12]
    return {"id": "merchant-%s-%s" % (today.isoformat()[:7], h), "at": iso(now), "level": "watch", "kind": "merchant",
            "line": merchant_line(f), "aedYear": None, "ttlH": 24 * 7}


def score(doc, anomalies, rows, today, now, lag=series.SETTLE_DAYS):
    """Record newly flagged unusual days and score the ones CONFIRM_DAYS old. Pure apart from `doc`. (scored, dropped)."""
    for a in anomalies:
        if a.get("cut") is not None:
            scorecard.record(doc, {"key": "%s|%s" % (a["kind"], a["day"]), "at": iso(now), "made": today.isoformat(),
                                   "day": a["day"], "kind": a["kind"], "aed": a["aed"], "cut": a["cut"], "up": a["z"] > 0})
    vals = {r["day"]: r for r in rows}

    def outcome(pr):
        d = parse_day(pr.get("day"))
        if d is None or pr.get("kind") not in SERIES or not isinstance(pr.get("cut"), (int, float)):
            return scorecard.DROP
        if (today - d).days < max(CONFIRM_DAYS, lag + 1):      # not while the day is among the quiet days of lagging data
            return None
        r = vals.get(d.isoformat())
        if r is None:
            return scorecard.DROP
        now_x = round(num(r[SERIES[pr["kind"]]]), 2)
        still = now_x >= pr["cut"] if pr.get("up") else now_x <= pr["cut"]
        return {"later": now_x, "hit": bool(still)}
    return scorecard.settle(doc, outcome)


def card_line(scored, n, hits):
    if not n:
        return "Unusual days: nothing to score yet; a flagged day is checked again a week later."
    return "Unusual days: %d of %d still stood out a week later, once late bank items had arrived." % (hits, n)


def run(ctx):
    summary, profile, _latest = inputs.load(ctx.store)
    if not summary:
        ctx.store.put(OUT, {"at": iso(ctx.now), "days": 0, "weekday": [], "evening": None, "delivery": None, "payday": None,
                            "anomalies": [], "needs": "summary"})
        return {"code": "no_summary"}
    st = ctx.state({}) or {}
    today = today_of(summary, ctx.now)
    cut = (today - timedelta(days=WINDOW_DAYS)).isoformat()
    longer = dict(summary, days=[r for r in series.days(ctx.store, summary) if r["day"] >= cut])
    out, mem, learned = analyse(longer, profile, st.get("ew") or {}, today)
    out = dict({"at": iso(ctx.now)}, **out)
    flags = merchant_flags(summary, today)
    out["merchants"] = flags
    doc = scorecard.load(ctx.store, "habits")
    done, dropped = score(doc, out["anomalies"], series.days(ctx.store, summary), today, ctx.now, series.lag_of(summary))
    out["scorecard"] = scorecard.card("habits", doc, card_line, ctx.now)
    scorecard.save(ctx.store, "habits", doc)
    ctx.store.put(OUT, out)
    ctx.save_state({"ew": mem, "at": iso(ctx.now)})
    posted = 0
    for a in out["anomalies"]:
        if a["z"] >= Z_CUT and a["aed"] > 0 and ctx.post(item_for(a, ctx.now)) == "posted":
            posted += 1
    for f in flags:
        if ctx.post(merchant_item(f, today, ctx.now)) == "posted":
            posted += 1
    ctx.log("ok", days=out["days"], learned=learned, anomalies=len(out["anomalies"]), merchants=len(flags), posted=posted,
            scored=done, dropped=dropped)
    return {"code": "ok"}


register(Agent("habits", every=60, budget=60, order=20, run=run, doc=__doc__))
