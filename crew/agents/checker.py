"""Checker: did last month go the way his own monthly plan said? Plan against what the summary saw, line by line.

His plan is money/profile.json `plan` (salary, pay day, rent, food and travel a day, other spending a month, what he plans to invest
a month; typed in Knowledge). Planned spending a month = rent + a day x 30.4 + other. Two periods: the last complete calendar month
(`month`, `rows`) and the current month so far (`soFar`: {month, days, daysInMonth, rows}, its plan an even share of the month's).
The rows (planned, actual, gap = actual - planned, a plain line):
* spend: the tracker's own monthly spending (summary `flows[].spendAed`), else the month's days in the longer series (complete
  months only). Rent paid by bank transfer can count as a transfer in the tracker, which `method` says;
* invest: the change in the summary's `investedAed` over the month, from the checker's own readings (crew/checker/state.json keeps
  one per day for 70 days): the last reading of the month before against the last of the month, each within 3 days of the month's
  end (market moves included, which the line says). Without both readings: 'not seen' (actual null);
* transfers: money sent out (`flows[].sentOutAed`) and its share of his salary. No plan, no names;
* cards: what the cards that charge interest owed at the month's end against the end of the month before (the checker's own
  readings, each within 3 days of the end; else 'not seen'); for the month so far, now against the reading nearest a month ago
  (25 to 35 days back).
A board item (watch) goes up when, in the last complete month, he planned to invest, his invested total barely moved (within
FLAT x the planned amount either way) and the cards owe money, or spending was 25% or more over the plan. The invested total
includes market moves, so a total that fell or rose by more than that says nothing about what he put in (a falling month can hide
real investing, a rising one its absence): no flag then, and the flag's own line says only that the total did not grow, never
that nothing was invested. The same items go to the conductor through `flags`.
needs: 'summary' without a summary, 'plan' without a plan (the rows are still written, with planned null, so the readings build up).
"""
import calendar
from datetime import date, timedelta

from .. import inputs, series
from ..runtime import Agent, register
from ..util import aed, has_num, iso, num, today_of

OUT = "crew/checker/latest.json"
KEEP_DAYS, EDGE_DAYS = 70, 3
OVER = 1.25
FLAT = 0.1                 # the invested total 'barely moved': within 10% of the planned amount either way
MONTH_BACK = (25, 35)
METHOD = ("spending: the tracker's own monthly figure (else your settled days); rent paid by bank transfer may count as a transfer "
          "there; invested: the change in your invested total between the checker's own readings near each month's end, market "
          "moves included, so it cannot tell what you put in from what the market did; cards: the cards that charge interest, at "
          "each month's end (the month so far: now against about a month ago); the month so far is compared with an even share of "
          "the month's plan")


def month_of(d):
    return d.isoformat()[:7]


def prev_month(m):
    y, mo = int(m[:4]), int(m[5:7])
    return "%04d-%02d" % ((y, mo - 1) if mo > 1 else (y - 1, 12))


def month_end(m):
    y, mo = int(m[:4]), int(m[5:7])
    return date(y, mo, calendar.monthrange(y, mo)[1])


def month_name(m):
    return "%s %s" % (calendar.month_name[int(m[5:7])], m[:4])


def remember(obs, day, invested, owed):
    """Pure: the daily readings with today's added (the latest reading of a day wins), the last KEEP_DAYS days only."""
    out = {k: v for k, v in (obs or {}).items() if isinstance(v, dict)}
    rec = {}
    if invested is not None:
        rec["inv"] = round(invested, 2)
    rec["owed"] = round(owed, 2)
    out[day.isoformat()] = rec
    cut = (day - timedelta(days=KEEP_DAYS)).isoformat()
    return {k: out[k] for k in sorted(out) if k >= cut}


def reading_near(obs, end, field, within=EDGE_DAYS):
    """The latest reading of `field` on or before `end` and no more than `within` days before it, else None."""
    lo = (end - timedelta(days=within)).isoformat()
    for k in sorted(obs, reverse=True):
        if lo <= k <= end.isoformat() and has_num(obs[k].get(field)):
            return num(obs[k][field])
    return None


def reading_back(obs, today, field):
    """The reading nearest 30 days before today, 25 to 35 days back."""
    best = None
    for k, v in obs.items():
        try:
            age = (today - date.fromisoformat(k)).days
        except ValueError:
            continue
        if MONTH_BACK[0] <= age <= MONTH_BACK[1] and has_num(v.get(field)) and (best is None or abs(age - 30) < best[0]):
            best = (abs(age - 30), num(v[field]))
    return None if best is None else best[1]


def flow(summary, m):
    for f in summary.get("flows") or []:
        if isinstance(f, dict) and f.get("month") == m:
            return f
    return None


def spent(summary, rows, m, today):
    """The month's spending: the tracker's flow for it, else the days of the longer series (a complete month, or the month so far)."""
    f = flow(summary, m)
    if f is not None and has_num(f.get("spendAed")):
        return num(f["spendAed"])
    if m == month_of(today):
        xs = [r["spendAed"] for r in rows if r["day"][:7] == m]
        return sum(xs) if xs else None
    return series.monthly_totals(rows, today).get(m)


def _r(x):
    return None if x is None else round(x)


def rows_for(m, part, summary, rows, plan, salary, obs, today, owed_now, owed_back):
    """Pure: the four rows for month m. `part` is the share of the month counted (1 for a complete month). For the month so far
    the cards row is `owed_now` against `owed_back`; for a complete month it is the readings at its end and the month before's."""
    so_far = part < 1
    when = ("so far this month" if so_far else "in " + month_name(m))
    out = []
    # spend
    want = inputs.planned_spend(plan) * part if plan else None
    got = spent(summary, rows, m, today)
    if got is None:
        line = "Spending %s is not seen yet." % when
    elif want is None:
        line = "You spent about %s %s; add your monthly plan to compare it." % (aed(got), when)
    else:
        diff = got - want
        line = "You spent about %s %s, %s %s your plan of %s%s." % (
            aed(got), when, aed(abs(diff)), "over" if diff > 0 else "under", aed(want), " (an even share of the month's)" if so_far else "")
        if abs(diff) < 0.5:
            line = "You spent about %s %s, the same as your plan." % (aed(got), when)
    out.append({"kind": "spend", "planned": _r(want), "actual": _r(got), "gap": None if got is None or want is None else round(got - want),
                "line": line})
    # invest
    want = plan["investAed"] * part if plan else None
    end = today if so_far else month_end(m)
    start = reading_near(obs, month_end(prev_month(m)), "inv")
    stop = reading_near(obs, end, "inv")
    got = None if start is None or stop is None else stop - start
    if got is None:
        line = "What reached your investments %s is not seen yet (the checker needs a reading at each month's end)." % when
    else:
        verb = "went up by" if got > 0.5 else ("went down by" if got < -0.5 else "did not change")
        amt = (" " + aed(abs(got))) if abs(got) >= 0.5 else ""
        line = "Your invested total %s%s %s (market moves included)" % (verb, amt, when)
        line += (", against the %s your plan puts in." % aed(want)) if want else "."
    out.append({"kind": "invest", "planned": _r(want), "actual": _r(got), "gap": None if got is None or want is None else round(got - want),
                "line": line})
    # transfers
    f = flow(summary, m)
    sent = num(f.get("sentOutAed")) if f is not None and has_num(f.get("sentOutAed")) else None
    if sent is None:
        line = "Money sent out %s is not seen yet." % when
    elif salary:
        line = "About %d%% of your salary (%s) left as transfers %s." % (round(100 * sent / salary), aed(sent), when)
    else:
        line = "About %s left as transfers %s." % (aed(sent), when)
    out.append({"kind": "transfers", "planned": None, "actual": _r(sent), "gap": None, "line": line})
    # cards
    if so_far:
        owed, before = owed_now, owed_back
    else:
        owed, before = reading_near(obs, month_end(m), "owed"), reading_near(obs, month_end(prev_month(m)), "owed")
    at = "at the end of " + month_name(m)
    if owed is None:
        line = "What your cards owed %s is not seen yet (the checker needs a reading at each month's end)." % at
    elif owed <= 0:
        line = "No card is charging interest right now." if so_far else "No card was charging interest %s." % at
    elif before is None:
        line = ("Your cards that charge interest owe %s; a reading from a month ago is not kept yet." % aed(owed) if so_far else
                "Your cards that charge interest owed %s %s; the month before's end is not kept yet." % (aed(owed), at))
    else:
        d = owed - before
        more = ("%s more" % aed(d)) if d > 0.5 else ("%s less" % aed(-d)) if d < -0.5 else "no more and no less"
        line = ("Your cards that charge interest owe %s, %s than a month ago." % (aed(owed), more) if so_far else
                "Your cards that charge interest owed %s %s, %s than a month before." % (aed(owed), at, more))
    out.append({"kind": "cards", "planned": None, "actual": None if owed is None else round(owed),
                "gap": None if owed is None or before is None else round(owed - before), "line": line})
    return out


def flags_of(m, rows, plan, owed_now, card_cost):
    """Pure: the watch items for the last complete month."""
    by = {r["kind"]: r for r in rows}
    out = []
    inv = by.get("invest") or {}
    want = plan["investAed"] if plan else 0
    if want > 0 and inv.get("actual") is not None and abs(inv["actual"]) <= FLAT * want and owed_now > 0:
        out.append({"id": "checker-invest-" + m, "kind": "plan_invest", "level": "watch", "aedYear": round(card_cost) or None,
                    "line": "You planned to invest %s in %s, but your invested total barely moved (market moves included), so it may "
                            "not have gone in, and your cards still owe %s. If that money went to the cards, it matches the "
                            "strategist's order; if not, it is worth checking where it went." % (
                                aed(want), month_name(m), aed(owed_now))})
    sp = by.get("spend") or {}
    if sp.get("planned") and sp.get("actual") is not None and sp["actual"] >= OVER * sp["planned"]:
        out.append({"id": "checker-spend-" + m, "kind": "plan_spend", "level": "watch", "aedYear": None,
                    "line": "You spent %s in %s, %d%% over your plan of %s." % (
                        aed(sp["actual"]), month_name(m), round(100 * (sp["actual"] / sp["planned"] - 1)), aed(sp["planned"]))})
    return out


def check(summary, profile, rows, obs, today):
    """Pure: the file's body (without `at`)."""
    plan = inputs.plan_of(profile)
    inc = inputs.income(summary, profile)
    salary = num(inc.get("aed")) if inc.get("source") in inputs.SALARY_SOURCES else 0.0
    owed_now = inputs.card_debt(summary)
    owed_back = reading_back(obs, today, "owed")
    card_cost = sum(c for _o, c in inputs.interest_cards(summary))
    cur = month_of(today)
    last = prev_month(cur)
    dim = calendar.monthrange(today.year, today.month)[1]
    full = rows_for(last, 1.0, summary, rows, plan, salary, obs, today, owed_now, owed_back)
    part = rows_for(cur, today.day / dim, summary, rows, plan, salary, obs, today, owed_now, owed_back)
    return {"month": last, "rows": full, "soFar": {"month": cur, "days": today.day, "daysInMonth": dim, "rows": part},
            "flags": flags_of(last, full, plan, owed_now, card_cost), "needs": None if plan else "plan", "method": METHOD}


def run(ctx):
    summary, profile, _latest = inputs.load(ctx.store)
    if not summary:
        ctx.store.put(OUT, {"at": iso(ctx.now), "month": None, "rows": [], "soFar": None, "flags": [], "needs": "summary",
                            "method": METHOD})
        ctx.log("needs_summary")
        return {"code": "needs_summary"}
    today = today_of(summary, ctx.now)
    st = ctx.state({}) or {}
    inv = num(summary.get("investedAed")) if has_num(summary.get("investedAed")) else None
    obs = remember(st.get("obs") if isinstance(st, dict) else None, today, inv, inputs.card_debt(summary))
    ctx.save_state({"obs": obs})
    doc = dict(check(summary, profile, series.days(ctx.store, summary), obs, today), at=iso(ctx.now))
    ctx.store.put(OUT, doc)
    posted = 0
    for f in doc["flags"]:
        if ctx.post(dict(f, ttlH=24 * 14)) == "posted":
            posted += 1
    code = "needs_plan" if doc["needs"] else "ok"
    ctx.log(code, rows=len(doc["rows"]), flags=len(doc["flags"]), posted=posted, readings=len(obs))
    return {"code": code}


register(Agent("checker", every=360, budget=30, order=3, run=run, doc=__doc__))
