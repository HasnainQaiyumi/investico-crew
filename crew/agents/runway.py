"""Runway: will his cash last until pay day? A Monte Carlo of the days left, from his own days.

Each of PATHS (20,000) futures starts from the summary's liquidAed and spends, on every day from tomorrow to the next pay day, the
spending of a random past day of the same weekday (a bootstrap of his settled days in the last 26 weeks of the longer series; a
weekday with fewer than 4 such days draws from all of them). On pay day the salary is added (only when the pay day falls inside
the window, which it does by construction, and only when the salary is known). Reported:
* pShort: the share of futures in which his cash goes below zero before the salary arrives;
* low: the lowest balance on the way, in the 1-in-10 bad future (p10) and the middle one (p50).
Card bills, transfers and income other than the salary are not modelled: it is his daily spending only (said in `method`).
needs: 'summary' without a liquid balance or with under 28 settled days; 'salary' when no pay day is known.

Scorecard (crew/runway/scores.json, crew.scorecard): each run keeps the day's lowest liquid-cash reading (120 days) and the first
prediction made for each pay day. Once that pay day has come, the prediction is scored against the readings: did the cash go below
zero between the day it was made and the pay day? It said 'short' when pShort was 0.5 or more; a hit is when that matched. A pay
day with no reading in the 3 days before it is never scored (dropped after 10 days), so a gap in the data is not counted.
"""
import calendar
import random
from datetime import date, timedelta

from .. import inputs, scorecard, series
from ..runtime import Agent, register
from ..util import has_num, iso, num, parse_day, today_of

OUT = "crew/runway/latest.json"
PATHS = 20000
WINDOW_DAYS, MIN_DAYS, MIN_WEEKDAY = 182, 28, 4
NEAR_DAYS, READINGS_DAYS, GIVE_UP_DAYS, SAY_SHORT = 3, 120, 10, 0.5


def next_payday(today, pd):
    """The next pay day after today (the day of the month clamped to the month's length)."""
    y, m = today.year, today.month
    for _ in range(3):
        d = date(y, m, min(pd, calendar.monthrange(y, m)[1]))
        if d > today:
            return d
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)
    return None


def pools(rows, today):
    """Per weekday, his settled days' spending in the last WINDOW_DAYS (a thin weekday borrows every day)."""
    cut = (today - timedelta(days=WINDOW_DAYS)).isoformat()
    recent = [r for r in series.settled(rows, today) if r["day"] >= cut]
    every = [r["spendAed"] for r in recent]
    out = {}
    for wd in range(7):
        xs = [r["spendAed"] for r in recent if date.fromisoformat(r["day"]).weekday() == wd]
        out[wd] = xs if len(xs) >= MIN_WEEKDAY else every
    return out, len(recent)


def simulate(liquid, days, pool_of, salary, paths, seed):
    """Pure: (pShort, low p10, low p50). `days` = the dates from tomorrow to pay day; the salary arrives on the last one."""
    rng = random.Random(seed)
    bal = [liquid] * paths
    low = [liquid] * paths
    for i, d in enumerate(days):
        if i == len(days) - 1 and salary:
            bal = [b + salary for b in bal]
        draws = rng.choices(pool_of[d.weekday()], k=paths)
        bal = [b - x for b, x in zip(bal, draws)]
        if i < len(days) - 1 or not salary:
            low = [lo if lo < b else b for lo, b in zip(low, bal)]
    short = sum(1 for lo in low if lo < 0) / paths
    s = sorted(low)
    return round(short, 4), round(s[int(0.1 * paths)]), round(s[paths // 2])


def score(doc, today, liquid, payday, p_short, now):
    """Pure apart from `doc`: keep today's lowest cash reading, record this pay day's first prediction, score the ones whose pay day
    has come. Returns (scored now, dropped now)."""
    ex = doc.setdefault("extra", {})
    rd = {k: v for k, v in (ex.get("readings") or {}).items() if parse_day(k) and isinstance(v, (int, float))}
    k = today.isoformat()
    rd[k] = round(min(liquid, rd.get(k, liquid)), 2)
    cut = (today - timedelta(days=READINGS_DAYS)).isoformat()
    ex["readings"] = {d: rd[d] for d in sorted(rd) if d >= cut}
    if payday and isinstance(p_short, (int, float)):
        scorecard.record(doc, {"key": payday.isoformat(), "at": iso(now), "made": k, "pShort": p_short})
    days = {parse_day(d): v for d, v in ex["readings"].items()}

    def outcome(pr):
        pd, made = parse_day(pr.get("key")), parse_day(pr.get("made"))
        if pd is None or made is None or not isinstance(pr.get("pShort"), (int, float)):
            return scorecard.DROP
        if today < pd:
            return None
        near = [v for d, v in days.items() if pd - timedelta(days=NEAR_DAYS) <= d < pd]
        if not near:
            return scorecard.DROP if (today - pd).days > GIVE_UP_DAYS else None
        short = min(v for d, v in days.items() if made <= d < pd) < 0
        said = pr["pShort"] >= SAY_SHORT
        return {"short": short, "said": said, "hit": short == said}
    return scorecard.settle(doc, outcome)


def card_line(scored, n, hits):
    if not n:
        return "Runway: nothing to score yet; a pay day has to pass with a cash reading in the 3 days before it."
    return ("Runway: right about running short in %d of %d pay periods (it says short at a 1-in-2 chance or more; your cash "
            "readings before each pay day decide)." % (hits, n))


def run(ctx):
    summary, profile, _latest = inputs.load(ctx.store)
    base = {"at": iso(ctx.now), "paths": 0, "payday": None, "daysLeft": None, "liquidAed": None, "pShort": None,
            "low": {"p10": None, "p50": None}, "needs": None,
            "method": "his own spending days by weekday (last 26 weeks), from his cash today to pay day; card bills and transfers "
                      "are not modelled; simulated, not a promise"}
    if not summary or not has_num(summary.get("liquidAed")):
        ctx.store.put(OUT, dict(base, needs="summary"))
        ctx.log("needs_summary")
        return {"code": "needs_summary"}
    today = today_of(summary, ctx.now)
    pd = inputs.pay_day(summary, profile)
    if not pd:
        ctx.store.put(OUT, dict(base, needs="salary"))
        ctx.log("needs_salary")
        return {"code": "needs_salary"}
    pool_of, n = pools(series.days(ctx.store, summary), today)
    if n < MIN_DAYS:
        ctx.store.put(OUT, dict(base, needs="summary"))
        ctx.log("needs_days", days=n)
        return {"code": "needs_summary"}
    payday = next_payday(today, pd)
    days = [today + timedelta(days=i) for i in range(1, (payday - today).days + 1)]
    inc = inputs.income(summary, profile)
    salary = num(inc.get("aed")) if inc.get("source") in inputs.SALARY_SOURCES else 0.0
    liquid = num(summary.get("liquidAed"))
    p, lo10, lo50 = simulate(liquid, days, pool_of, salary, PATHS, "%s:%s:%d" % (today.isoformat(), payday.isoformat(), round(liquid)))
    doc = scorecard.load(ctx.store, "runway")
    done, dropped = score(doc, today, liquid, payday, p, ctx.now)
    sc = scorecard.card("runway", doc, card_line, ctx.now)
    scorecard.save(ctx.store, "runway", doc)
    ctx.store.put(OUT, dict(base, paths=PATHS, payday=payday.isoformat(), daysLeft=len(days), liquidAed=round(liquid), pShort=p,
                            low={"p10": lo10, "p50": lo50}, scorecard=sc))
    ctx.log("ok", paths=PATHS, days=len(days), scored=done, dropped=dropped)
    return {"code": "ok"}


register(Agent("runway", every=60, budget=30, order=50, run=run, doc=__doc__))
