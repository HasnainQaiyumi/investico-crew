"""Coach: one concrete thing to do this week, worded the way that has worked for him, and an honest record of what it did.

The nudge. Once a week (the tracker's own day, ISO weeks; it stays the same all week) the coach reads the conductor's plan (the
focus first, then the next steps) and takes the first item it can turn into an action with a measurable target:
* a spending series (`delivery`, `evening`, or `spend` for kinds such as 'week', 'spend_day', a runway warning, a plan-spend gap, a
  spending shift): keep that series a fifth (CUT) under his usual week this week. His usual week comes from the habits agent's
  running memory (evening and delivery: its mean a day x 7; daily spending: the seven weekday means added up);
* a category ('category', or 'merchant' through the habits agent's merchant flag): the same, from the tracker's weekly totals
  (`weeks[].byCategory`, his usual week = the average of up to 8 complete weeks before it, at least 3);
* the cards ('cards', 'due', 'utilisation', or the strategist's or goals agent's step while cards charge interest): put the
  strategist's monthly amount for the cards (a week's share of it) on the costliest card, else pay more than the minimum.
Nothing it can measure: no nudge (null).

The styles, chosen by Thompson sampling: each style keeps Beta(1 + wins, 1 + tries - wins) and the style with the highest draw is
used, from a generator seeded by the week ('coach:<YYYY-Www>'), so a week's choice is reproducible. Each line uses only computed
figures:
* cost: what the habit costs in months to work optional, on the freedom agent's deterministic path (plain compounding at the
  stated 5% a year after inflation, no swings, his average month): spending the series a fifth less for good (lower spending and a
  lower target), or for the cards, the same path with their interest at zero;
* streak: his days in a row under his usual (the latest settled days; weeks for a category; for the cards, days in a row their debt
  did not grow, from the coach's own daily readings);
* plain: the action in one sentence.
A style it cannot fill with a figure falls back to plain, and the ledger records the style really used.

The learning loop. Knowledge writes coach/feedback.json {items: [{id, did, at}]} (his 'Did it' taps; the newest tap per id wins).
The effect is measured from history only, over the nudge's 7 days, once they are all settled (series: the 7 days from `since`, each
day in the longer series and before today - 2, or before the trailing quiet days while the bank data looks behind, so a gap is
never read as a cheap day; category: the first Monday week starting on or after `since`, in the tracker's weeks, once it ended
that many days ago; cards: the first daily debt reading 7+ days later). effect = that window / his usual - 1 (for the
cards, debt then / debt at the start - 1), so below zero is the right way for every kind. A nudge unmeasured after 28 days is
closed with effect null and never counted. A try is a nudge whose effect was measured; a win is a try where he tapped Did it AND
the effect is below zero. Arms are recomputed from the kept outcomes and the feedback on every run, so a late tap still counts.

crew/coach/latest.json: {at, nudge: {id, kind, style, line, since} | null, arms: [{style, tries, wins}], scorecards: [{agent, n,
hits, line}], ledger: [{id, at, kind, style, did, effect}] newest 30}. The scorecards are the runway's, forecast's, habits' and
strategist's own (crew.scorecard). Lines are stored for the app and never printed.
"""
import random
from datetime import date, timedelta

from .. import inputs, scorecard, series
from ..runtime import Agent, register
from ..util import aed, iso, num, parse_day, parse_iso, today_of
from . import freedom

OUT = "crew/coach/latest.json"
FEEDBACK = "coach/feedback.json"
HABITS, SHIFTS = "crew/habits/latest.json", "crew/shifts/latest.json"
STRATEGIST, GOALS = "crew/strategist/latest.json", "crew/goals/latest.json"
STYLES = ("cost", "streak", "plain")
CUT = 0.2
WINDOW, SETTLE, GIVE_UP_DAYS = 7, series.SETTLE_DAYS, 28
LEDGER_MAX, KEEP_MAX, READINGS_DAYS = 30, 200, 60
FRESH_H = 48
SERIES_FIELD = {"spend": "spendAed", "delivery": "deliveryAed", "evening": "eveningAed"}
WHAT = {"spend": "your daily spending", "delivery": "food delivery", "evening": "evening spending (6 pm to 3 am)"}
KIND_SERIES = {"delivery": "delivery", "evening": "evening", "week": "spend", "spend_day": "spend", "spend": "spend",
               "runway": "spend", "plan_spend": "spend", "myplan": "spend", "plan": "spend", "plan_check": "spend"}
CARD_KINDS = ("cards", "due", "utilisation", "card", "card_debt")
DEBT_STEP_KINDS = ("order", "goal")         # the strategist's or the goals agent's step: a card action while cards charge interest
WEEKS_A_MONTH = 30.4 / 7


# ---------- the bandit ----------

def arms_of(outcomes, feedback):
    """[{style, tries, wins}] from the kept outcomes [{id, style, effect}] and the feedback {id: did}."""
    out = {s: {"style": s, "tries": 0, "wins": 0} for s in STYLES}
    for o in outcomes:
        if o.get("style") not in out or not isinstance(o.get("effect"), (int, float)):
            continue
        a = out[o["style"]]
        a["tries"] += 1
        if feedback.get(o["id"]) is True and o["effect"] < 0:
            a["wins"] += 1
    return [out[s] for s in STYLES]


def choose(arms, seed):
    """Thompson sampling: one draw from Beta(1 + wins, 1 + tries - wins) per style, the highest wins. Reproducible for a seed."""
    rng = random.Random(seed)
    best, top = None, -1.0
    for a in arms:
        x = rng.betavariate(1 + a["wins"], 1 + max(0, a["tries"] - a["wins"]))
        if x > top:
            best, top = a["style"], x
    return best


def feedback_of(doc):
    """{id: did} from coach/feedback.json, the newest tap per id winning (newest 100 items)."""
    items = [i for i in ((doc or {}).get("items") or []) if isinstance(i, dict) and isinstance(i.get("id"), str)
             and isinstance(i.get("did"), bool)][-100:]
    items.sort(key=lambda i: parse_iso(i.get("at")).timestamp() if parse_iso(i.get("at")) else 0)
    return {i["id"]: i["did"] for i in items}


# ---------- what to nudge ----------

def week_id(d):
    y, w, _ = d.isocalendar()
    return "%d-W%02d" % (y, w)


def _fresh(doc, now, hours=FRESH_H):
    at = parse_iso((doc or {}).get("at")) if isinstance(doc, dict) else None
    return at is not None and timedelta(0) <= now - at <= timedelta(hours=hours)


def series_baseline(habits_doc, name):
    """His usual week of a series from the habits agent's running memory, or None."""
    if not isinstance(habits_doc, dict):
        return None
    if name == "spend":
        means = [w.get("mean") for w in habits_doc.get("weekday") or [] if isinstance(w, dict)]
        return round(sum(means), 2) if len(means) == 7 and all(isinstance(m, (int, float)) for m in means) else None
    m = (habits_doc.get(name) or {}).get("mean") if isinstance(habits_doc.get(name), dict) else None
    return round(m * 7, 2) if isinstance(m, (int, float)) else None


def _weeks(summary):
    out = {}
    for w in summary.get("weeks") or []:
        d = parse_day(w.get("start")) if isinstance(w, dict) else None
        if d and isinstance(w.get("byCategory"), dict):
            out[d] = {str(k): num(v) for k, v in w["byCategory"].items()}
    return out


def category_baseline(summary, cat, today, before=None):
    """The average of up to 8 complete weeks of a category before `before` (default today), at least 3, or None."""
    wk = _weeks(summary)
    end = before or today
    done = sorted(d for d in wk if d + timedelta(days=6) < min(end, today))[-8:]
    if len(done) < 3:
        return None
    return round(sum(wk[d].get(cat, 0.0) for d in done) / len(done), 2)


def card_week_amount(store, now):
    """A week's share of the strategist's monthly amount for the cards (else the goals split's), rounded to 10 AED, or None."""
    for path, get in ((STRATEGIST, lambda d: ((d.get("best") or {}).get("monthlyAed") or {}).get("cards")),
                      (GOALS, lambda d: (d.get("split") or {}).get("cards"))):
        d = store.get(path)
        if _fresh(d, now) and not d.get("needs"):
            v = get(d)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return max(10, int(round(v / WEEKS_A_MONTH / 10.0)) * 10)
    return None


def target_for(kind, store, summary, habits_doc, today, now, line=""):
    """The measurable target for a plan item's kind: {type, name, baseline, aim} or None. `line` is the plan item's own sentence:
    a merchant flag is matched to it by name (the flag the conductor chose), else the first flag."""
    debt = inputs.card_debt(summary)
    if kind in CARD_KINDS or (kind in DEBT_STEP_KINDS and debt > 0):
        if debt <= 0:
            return None
        return {"type": "cards", "name": "cards", "baseline": round(debt, 2), "aim": card_week_amount(store, now)}
    name = KIND_SERIES.get(kind)
    if kind == "shift":
        sh = store.get(SHIFTS)
        ss = [s for s in (sh or {}).get("series") or [] if isinstance(s, dict) and s.get("name") in SERIES_FIELD] \
            if _fresh(sh, now, 72) else []
        name = max(ss, key=lambda s: str(s.get("day")))["name"] if ss else None
    if name:
        b = series_baseline(habits_doc, name)
        return {"type": "series", "name": name, "baseline": b, "aim": round(b * (1 - CUT))} if b and b > 0 else None
    cat = None
    if kind == "merchant":
        flags = [f for f in (habits_doc or {}).get("merchants") or [] if isinstance(f, dict) and f.get("category")]
        named = [f for f in flags if isinstance(f.get("name"), str) and f["name"] and f["name"] in (line or "")]
        cat = (named or flags)[0]["category"] if flags else None
    elif kind == "category":
        cats = [c for c in summary.get("categories") or [] if isinstance(c, dict) and c.get("category")]
        cat = max(cats, key=lambda c: num(c.get("monthlyAed")))["category"] if cats else None
    if cat:
        b = category_baseline(summary, cat, today)
        return {"type": "category", "name": cat, "baseline": b, "aim": round(b * (1 - CUT))} if b and b > 0 else None
    return None


def pick_target(plan, store, summary, habits_doc, today, now):
    """(kind, target) for the first plan item (focus, then next) that can be measured, or (None, None)."""
    items = [(plan or {}).get("focus")] + list((plan or {}).get("next") or [])
    for it in items:
        if isinstance(it, dict) and isinstance(it.get("kind"), str):
            t = target_for(it["kind"], store, summary, habits_doc, today, now, it.get("line") if isinstance(it.get("line"), str) else "")
            if t:
                return it["kind"], t
    return None, None


# ---------- the words ----------

def action_line(t):
    if t["type"] == "cards":
        if t.get("aim"):
            return "This week, put %s extra on your costliest card." % aed(t["aim"])
        return "This week, pay more than the minimum on your costliest card."
    what = WHAT.get(t["name"], t["name"]) if t["type"] == "series" else t["name"]
    return "This week, keep %s under %s (your usual week is about %s)." % (what, aed(t["aim"]), aed(t["baseline"]))


def months_to_free(inp):
    """Months to work optional on the deterministic path (no swings, average months), or None when never within 45 years."""
    h = freedom.simulate(dict(inp, ratios=None), 1, "coach", vol=0)
    m = min(h)
    return None if m > freedom.MAX_MONTHS else m


def cost_months(t, summary, profile, latest, now):
    """How many months sooner work optional comes on the deterministic path without the habit, or None."""
    inp, _needs = freedom.plan_inputs(summary, profile, now, latest, rows=[], market=None)
    if inp is None:
        return None
    base = months_to_free(inp)
    if t["type"] == "cards":
        if not inp.get("debts"):
            return None
        better = months_to_free(dict(inp, debts=[[o, 0.0] for o, _r in inp["debts"]]))
    else:
        cut_m = t["baseline"] * CUT * WEEKS_A_MONTH
        spend = inp["spend"] - cut_m
        if spend <= 0:
            return None
        better = months_to_free(dict(inp, saving=inp["saving"] + cut_m, spend=spend, target=spend * 12 * 25))
    if base is None or better is None or base - better < 1:
        return None
    return base - better


def streak_of(t, rows, summary, readings, today, habits_doc):
    """Days (weeks for a category) in a row under his usual, ending at the latest settled one; None when it cannot be told."""
    if t["type"] == "series":
        field = SERIES_FIELD[t["name"]]
        means = [w.get("mean") for w in (habits_doc or {}).get("weekday") or []] if t["name"] == "spend" else None
        daily = t["baseline"] / 7
        n = 0
        for r in reversed(series.settled(rows, today)):
            usual = daily
            if means and len(means) == 7:
                m = means[date.fromisoformat(r["day"]).weekday()]
                usual = m if isinstance(m, (int, float)) else daily
            if r[field] > usual:
                break
            n += 1
        return n if rows else None
    if t["type"] == "category":
        wk = _weeks(summary)
        done = sorted((d for d in wk if d + timedelta(days=6 + SETTLE) < today), reverse=True)
        if not done:
            return None
        n = 0
        for d in done:
            if wk[d].get(t["name"], 0.0) > t["baseline"]:
                break
            n += 1
        return n
    ks = sorted(readings)
    if len(ks) < 2:
        return None
    n = 0
    for a, b in zip(reversed(ks[:-1]), reversed(ks[1:])):
        if readings[b] > readings[a] + 0.5:
            break
        n += (date.fromisoformat(b) - date.fromisoformat(a)).days
    return n


def phrase(style, t, *, months=None, streak=None):
    """(style really used, line)."""
    act = action_line(t)
    if style == "cost" and months:
        if t["type"] == "cards":
            return style, ("%s The interest your cards charge pushes work optional back by about %d months (a plain path at 5%% a "
                           "year after inflation, no swings, your average month)." % (act, months))
        return style, ("%s Spending a fifth less on it for good would bring work optional about %d months closer (a plain path "
                       "at 5%% a year after inflation, no swings, your average month)." % (act, months))
    if style == "streak" and streak is not None:
        unit = "weeks" if t["type"] == "category" else "days"
        if t["type"] == "cards":
            if streak:
                return style, "Your card debt has not grown for %d days in a row. Keep it going: %s" % (streak, act[0].lower() + act[1:])
            return style, "Start a run of days with your card debt going down: %s" % (act[0].lower() + act[1:])
        what = WHAT.get(t["name"], t["name"]) if t["type"] == "series" else t["name"]
        if streak:
            return style, "%d %s in a row under your usual %s. Keep it going: %s" % (
                streak, unit if streak != 1 else unit[:-1], what, act[0].lower() + act[1:])
        return style, "Start a run of %s under your usual %s: %s" % (unit, what, act[0].lower() + act[1:])
    return "plain", act


# ---------- measuring ----------

def measure(e, rows, summary, readings, today, lag=SETTLE):
    """The effect of a kept nudge, or None while its 7 days are not all settled (the days before today - lag; lag grows while
    the bank data looks behind). Never invented: from history only."""
    since = parse_day(e.get("since"))
    t = e.get("target") or {}
    b = t.get("baseline")
    if since is None or not isinstance(b, (int, float)) or b <= 0:
        return None
    if t.get("type") == "series" and t.get("name") in SERIES_FIELD:
        window = [(since + timedelta(days=i)).isoformat() for i in range(WINDOW)]
        settled = {r["day"]: r for r in series.settled(rows, today, lag)}
        if not all(d in settled for d in window):
            return None
        total = sum(settled[d][SERIES_FIELD[t["name"]]] for d in window)
        return round(total / b - 1, 3)
    if t.get("type") == "category":
        start = since + timedelta(days=(7 - since.weekday()) % 7)
        if start + timedelta(days=6 + lag) >= today:
            return None
        wk = _weeks(summary)
        if start not in wk:
            return None
        return round(wk[start].get(t["name"], 0.0) / b - 1, 3)
    if t.get("type") == "cards":
        later = sorted(k for k in readings if date.fromisoformat(k) >= since + timedelta(days=WINDOW))
        if not later:
            return None
        return round(readings[later[0]] / b - 1, 3)
    return None


# ---------- the run ----------

def step(state, *, plan, store, summary, profile, latest, habits_doc, rows, feedback, today, now):
    """One coach run on its state. Pure apart from reading `store` for the analysts' files. Returns (state, doc, counts)."""
    st = {"kept": [e for e in (state or {}).get("kept") or [] if isinstance(e, dict) and e.get("id")],
          "readings": {k: v for k, v in ((state or {}).get("readings") or {}).items() if parse_day(k) and isinstance(v, (int, float))}}
    debt = inputs.card_debt(summary)
    st["readings"][today.isoformat()] = round(debt, 2)
    cut = (today - timedelta(days=READINGS_DAYS)).isoformat()
    st["readings"] = {k: st["readings"][k] for k in sorted(st["readings"]) if k >= cut}
    measured = closed = 0
    for e in st["kept"]:
        if e.get("closed"):
            continue
        eff = measure(e, rows, summary, st["readings"], today, series.lag_of(summary))
        if eff is not None:
            e["effect"], e["closed"] = eff, True
            measured += 1
        elif (today - (parse_day(e.get("since")) or today)).days > GIVE_UP_DAYS:
            e["effect"], e["closed"] = None, True
            closed += 1
    arms = arms_of(st["kept"], feedback)
    wid = week_id(today)
    cur = next((e for e in st["kept"] if e.get("week") == wid), None)
    made = 0
    if cur is None:
        kind, t = pick_target(plan, store, summary, habits_doc, today, now)
        if t:
            style = choose(arms, "coach:" + wid)
            months = cost_months(t, summary, profile, latest, now) if style == "cost" else None
            streak = streak_of(t, rows, summary, st["readings"], today, habits_doc) if style == "streak" else None
            used, line = phrase(style, t, months=months, streak=streak)
            cur = {"id": "nudge-" + wid, "week": wid, "at": iso(now), "since": today.isoformat(), "kind": kind, "style": used,
                   "chosen": style, "line": line, "target": t, "effect": None, "closed": False}
            st["kept"] = (st["kept"] + [cur])[-KEEP_MAX:]
            made = 1
    nudge = None if cur is None else {k: cur[k] for k in ("id", "kind", "style", "line", "since")}
    ledger = [{"id": e["id"], "at": e["at"], "kind": e["kind"], "style": e["style"], "did": feedback.get(e["id"]),
               "effect": e.get("effect")} for e in reversed(st["kept"])][:LEDGER_MAX]
    doc = {"at": iso(now), "nudge": nudge, "arms": arms, "scorecards": [
        {k: sc[k] for k in ("agent", "n", "hits", "line")} for sc in scorecard.collect(store)], "ledger": ledger}
    return st, doc, {"measured": measured, "closed": closed, "made": made}


def run(ctx):
    summary, profile, latest = inputs.load(ctx.store)
    if not summary:
        ctx.store.put(OUT, {"at": iso(ctx.now), "nudge": None, "arms": arms_of([], {}), "scorecards": [
            {k: sc[k] for k in ("agent", "n", "hits", "line")} for sc in scorecard.collect(ctx.store)], "ledger": []})
        ctx.log("no_summary")
        return {"code": "no_summary"}
    today = today_of(summary, ctx.now)
    hb = ctx.store.get(HABITS)
    st, doc, n = step(ctx.state({}) or {}, plan=ctx.plan, store=ctx.store, summary=summary, profile=profile, latest=latest,
                      habits_doc=hb if _fresh(hb, ctx.now) else None, rows=series.days(ctx.store, summary),
                      feedback=feedback_of(ctx.store.get(FEEDBACK)), today=today, now=ctx.now)
    ctx.save_state(st)
    ctx.store.put(OUT, doc)
    ctx.log("ok", nudge=int(doc["nudge"] is not None), made=n["made"], measured=n["measured"], closed=n["closed"],
            tries=sum(a["tries"] for a in doc["arms"]), scores=len(doc["scorecards"]))
    return {"code": "ok"}


register(Agent("coach", every=360, budget=30, order=85, run=run, doc=__doc__))
