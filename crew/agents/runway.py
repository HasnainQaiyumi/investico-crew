"""Runway: will his cash last until pay day? A Monte Carlo of the days left, from his own days.

Each of PATHS (20,000) futures starts from the summary's liquidAed and spends, on every day from tomorrow to the next pay day, the
spending of a random past day of the same weekday (a bootstrap of his settled days in the last 26 weeks of the longer series; a
weekday with fewer than 4 such days draws from all of them). On pay day the salary is added (only when the pay day falls inside
the window, which it does by construction, and only when the salary is known). Reported:
* pShort: the share of futures in which his cash goes below zero before the salary arrives;
* low: the lowest balance on the way, in the 1-in-10 bad future (p10) and the middle one (p50).
Card bills, transfers and income other than the salary are not modelled: it is his daily spending only (said in `method`).
needs: 'summary' without a liquid balance or with under 28 settled days; 'salary' when no pay day is known.
"""
import calendar
import random
from datetime import date, timedelta

from .. import inputs, series
from ..runtime import Agent, register
from ..util import has_num, iso, num, today_of

OUT = "crew/runway/latest.json"
PATHS = 20000
WINDOW_DAYS, MIN_DAYS, MIN_WEEKDAY = 182, 28, 4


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
    salary = num(inc.get("aed")) if inc.get("source") in ("declared", "detected", "setup") else 0.0
    liquid = num(summary.get("liquidAed"))
    p, lo10, lo50 = simulate(liquid, days, pool_of, salary, PATHS, "%s:%s:%d" % (today.isoformat(), payday.isoformat(), round(liquid)))
    ctx.store.put(OUT, dict(base, paths=PATHS, payday=payday.isoformat(), daysLeft=len(days), liquidAed=round(liquid), pShort=p,
                            low={"p10": lo10, "p50": lo50}))
    ctx.log("ok", paths=PATHS, days=len(days))
    return {"code": "ok"}


register(Agent("runway", every=60, budget=30, order=50, run=run, doc=__doc__))
