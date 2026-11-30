"""Reading the Knowledge app's money files (read-only for the crew) and the few rules both apps must agree on.

The rules mirror the Knowledge app's money.py so the crew and the app give the same middle answer:
* income: a declared salary (the tracker's), else a detected one, else the salary in his monthly plan (profile.plan.salaryAed),
  else the salary typed in Setup (profile.salary), else flows that cover at least half of what goes out;
* his monthly plan (profile.plan, typed in Knowledge): salary, pay day, rent, food and travel a day, other spending a month and
  what he plans to invest a month. Planned monthly spending = rent + a day x 30.4 + other;
* monthly saving: averages.keptAed when positive, else income minus spending minus money sent out;
* card debt: cards that still owe and are not paid in full (or, when not told, cost something over the last 12 months);
* cash pots filled before investing: the pots the companion app worked out (money/latest.json `pots`, every pot but the
  invested 'free' one, what is still missing of each); without them, an emergency fund of 6 months of spending and a family fund
  of 3 months (unless the profile's answer says the person would not cover a family emergency), filled from cash in that order.
"""
from .util import num

SUMMARY, LATEST, PROFILE = "money/summary.json", "money/latest.json", "money/profile.json"
FAMILY_YES = ("Most or all of it", "A fair share", "Not sure", None)     # the companion app's answer options that keep a family fund


def load(store):
    s = store.get(SUMMARY)
    p = store.get(PROFILE)
    latest = store.get(LATEST)
    return (s if isinstance(s, dict) and s else None, p if isinstance(p, dict) else {}, latest if isinstance(latest, dict) else {})


def clean_salary(raw):
    if not isinstance(raw, dict):
        return None
    try:
        a = float(raw.get("aed"))
        day = int(raw.get("payDay")) if raw.get("payDay") not in (None, "") else None
    except (TypeError, ValueError):
        return None
    if not (100 <= a <= 10_000_000) or (day is not None and not 1 <= day <= 31):
        return None
    return {"aed": a, "payDay": day}


DAYS_A_MONTH = 30.4
PLAN_FIELDS = ("salaryAed", "rentAed", "dailyAed", "otherAed", "investAed")


def plan_of(profile):
    """His monthly plan from money/profile.json `plan`, checked: {salaryAed, payDay, rentAed, dailyAed, otherAed, investAed, at},
    or None when there is none or it is not a sensible one (a salary of 100 AED to 10 million, every other figure 0 or more)."""
    raw = (profile or {}).get("plan")
    if not isinstance(raw, dict):
        return None
    out = {}
    for f in PLAN_FIELDS:
        v = raw.get(f, 0 if f != "salaryAed" else None)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v < 0 or v > 10_000_000:
            return None
        out[f] = float(v)
    if out["salaryAed"] < 100:
        return None
    pd = raw.get("payDay")
    out["payDay"] = pd if isinstance(pd, int) and not isinstance(pd, bool) and 1 <= pd <= 31 else None
    out["at"] = raw.get("at") if isinstance(raw.get("at"), str) else None
    return out


def planned_spend(plan):
    """Planned spending a month: rent + food and travel a day x 30.4 + other spending."""
    return plan["rentAed"] + plan["dailyAed"] * DAYS_A_MONTH + plan["otherAed"]


SALARY_SOURCES = ("declared", "detected", "plan", "setup")      # a salary, not flows


def income(summary, profile):
    """{aed, payDay, source} with source declared | detected | plan | setup | flows | None (that order of precedence)."""
    sal = summary.get("salary") or {}
    if num(sal.get("aed")) > 0:
        return {"aed": num(sal["aed"]), "payDay": sal.get("payDay"), "source": "declared"}
    det = summary.get("salaryDetected") or {}
    if isinstance(det, dict) and num(det.get("aed")) > 0:
        return {"aed": num(det["aed"]), "payDay": det.get("payDay"), "source": "detected"}
    pl = plan_of(profile)
    if pl:
        return {"aed": pl["salaryAed"], "payDay": pl["payDay"], "source": "plan"}
    st = clean_salary((profile or {}).get("salary"))
    if st:
        return {"aed": st["aed"], "payDay": st["payDay"], "source": "setup"}
    avg = summary.get("averages") or {}
    ins = [num(f.get("inAed")) for f in summary.get("flows") or [] if isinstance(f, dict) and num(f.get("inAed")) > 0]
    avg_in = num(avg.get("inAed")) or (sum(ins) / len(ins) if ins else 0.0)
    out_m = num(avg.get("spendAed")) + num(avg.get("sentOutAed"))
    if avg_in > 0 and avg_in >= 0.5 * out_m:
        return {"aed": avg_in, "payDay": None, "source": "flows"}
    return {"aed": None, "payDay": None, "source": None}


def pay_day(summary, profile):
    d = income(summary, profile).get("payDay") or (summary.get("payday") if isinstance(summary.get("payday"), int) else None)
    try:
        d = int(d) if d is not None else None
    except (TypeError, ValueError):
        return None
    return d if d and 1 <= d <= 31 else None


def monthly_saving(summary, profile):
    """What he keeps a month, or None when his income is unknown."""
    avg = summary.get("averages") or {}
    kept, spend, sent = num(avg.get("keptAed")), num(avg.get("spendAed")), num(avg.get("sentOutAed"))
    inc = income(summary, profile)
    if kept > 0:
        return kept
    if inc["source"] in SALARY_SOURCES:
        return inc["aed"] - spend - sent
    if inc["source"] == "flows":
        return kept if "keptAed" in avg else inc["aed"] - spend - sent
    return None


def interest_cards(summary):
    """[(owed, cost over the last 12 months)] for the cards that cost interest (the Knowledge rule: not paid in full, or not said and
    costing something). A card without its own cost12mAed gets a share of the summary's cardCost12mAed by what it owes."""
    every = [c for c in summary.get("cards") or [] if isinstance(c, dict)]
    cards = [c for c in every if num(c.get("owedAed")) > 0]
    total = num(summary.get("cardCost12mAed"))
    known = sum(num(c.get("cost12mAed")) for c in every if c.get("cost12mAed") is not None)
    unknown = [c for c in cards if c.get("cost12mAed") is None]
    pool = [c for c in unknown if c.get("paidInFull") is not True] or unknown
    left = max(0.0, total - known)
    pool_owed = sum(num(c.get("owedAed")) for c in pool)
    out = []
    for c in cards:
        cost = num(c.get("cost12mAed")) if c.get("cost12mAed") is not None else (
            left * num(c.get("owedAed")) / pool_owed if c in pool and pool_owed else 0.0)
        if c.get("paidInFull") is False or (c.get("paidInFull") is not True and cost > 0):
            out.append((num(c.get("owedAed")), cost))
    return out


def card_debt(summary):
    """What the cards that cost interest owe in all."""
    return sum(o for o, _c in interest_cards(summary))


MAX_CARD_RATE = 1.0     # a cost ratio above 100% a year usually means the balance was paid down lately; it is capped there


def card_rates(summary):
    """[(owed, yearly rate)] costliest first: the rate is what the card cost over the last 12 months divided by what it owes now (the
    observed cost ratio, never an advertised APR), capped at MAX_CARD_RATE."""
    out = [(o, min(MAX_CARD_RATE, c / o if o > 0 else 0.0)) for o, c in interest_cards(summary)]
    return sorted(out, key=lambda x: -x[1])


def pot_target(summary, profile, latest=None):
    """What the cash pots before investing add up to (the app's own pots when it sent them, else 6 + 3 months of spending)."""
    pots = [p for p in (latest or {}).get("pots") or [] if isinstance(p, dict) and p.get("id") != "free"]
    if pots:
        return sum(max(0.0, num(p.get("targetAed"))) for p in pots)
    a = (profile or {}).get("answers") or {}
    spend_m = num((summary.get("averages") or {}).get("spendAed"))
    return round(spend_m * 6) + (round(spend_m * 3) if a.get("family_risk") in FAMILY_YES else 0)


def pot_gap(summary, profile, latest=None):
    """Cash still needed for the pots that come before investing. The companion app's own pots when it sent them, else an emergency
    fund (6 months of spending) and a family fund (3 months), filled from liquid cash in that order."""
    pots = [p for p in (latest or {}).get("pots") or [] if isinstance(p, dict) and p.get("id") != "free"]
    if pots:
        return sum(max(0.0, num(p.get("targetAed")) - num(p.get("haveAed"))) for p in pots)
    a = (profile or {}).get("answers") or {}
    spend_m = num((summary.get("averages") or {}).get("spendAed"))
    targets = [round(spend_m * 6), round(spend_m * 3) if a.get("family_risk") in FAMILY_YES else 0]
    left, gap = num(summary.get("liquidAed")), 0.0
    for t in targets:
        if t <= 0:
            continue
        have = min(left, t)
        left -= have
        gap += t - have
    return gap


STALE_DAYS = 3


def stale(summary):
    """The freshness gate of the Knowledge app: (True when the bank data is probably behind, how many days it looks behind)."""
    fr = summary.get("freshness") if isinstance(summary.get("freshness"), dict) else None
    vals = [num(d.get("spendAed")) for d in summary.get("days") or [] if isinstance(d, dict)]
    quiet = 0
    for x in reversed(vals):
        if x > 0:
            break
        quiet += 1
    if fr:
        q = int(num(fr.get("quietDays"))) if fr.get("quietDays") is not None else quiet
        since = None if fr.get("daysSinceLast") is None else int(num(fr.get("daysSinceLast")))
        return (since is not None and since >= STALE_DAYS) or q >= STALE_DAYS, max(q, since or 0)
    before = vals[max(0, len(vals) - quiet - 30):len(vals) - quiet]
    return quiet >= STALE_DAYS and len(before) >= 14 and sum(before) / len(before) >= 20, quiet
