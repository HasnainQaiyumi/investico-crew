"""Goals: one monthly split of his spare money across all his goals at once, chosen on the same random futures.

The goals (each only when it applies):
* cards: the cards that charge interest cleared within CARDS_BY (12) months;
* cushion: the emergency fund, family: the family fund, wedding: the wedding pot (the companion app's own pots in
  money/latest.json `pots`, ids emergency / family / wedding, `targetAed` and `haveAed`; without them 6 and 3 months of spending
  and the wedding from the interview's answer), all kept in cash;
* free: work optional, invested + cash - card debt reaching 25 x a year of spending (the app's 'free' pot).
Dated goals: the cards (12 months from now) and the wedding, when the interview says it is within a year: then its month is 12
months after the profile was saved (`at`, else `saved`; without either, 12 months from today, and `method` says so). A date
already past leaves the wedding undated. The cushion, the family fund and work optional have no date: their pOnTime is null and
medianMonths says how long they take.

The splits (every split pays each card's interest first, so no balance grows; the shares are of what is left after it):
* a grid: a share of 0, 25, 50, 75 or 100% to each goal that applies (cards, cushion, family, wedding), at most 100% in all, the
  rest invested;
* the strategist's best order, as shares of its first month (crew/strategist/latest.json, when at most 12 hours old);
* 'yours' when he typed a monthly plan in Knowledge: the planned amount invested first, the rest to the pots in order, then cash.
What does not fit in a goal (the cards cleared, a pot full, the wedding passed) flows on in the order cards, cushion, family,
wedding, invested (crew.sim.share_out), so no money is left idle by a share. The futures are the shared engine's (crew.sim): real
market months redrawn in blocks when the market agent has them, his own month-to-month spending, a 3% chance a month of an
emergency costing a month of spending, card debt growing at its observed cost; bad months are paid from spare cash, then the
cushion, the family fund and the wedding pot, and only then borrowed (a breach). The wedding pot is spent in the wedding's month.

Choice: the split with the highest chance of meeting EVERY dated goal on time (pAll, rounded to whole percent so a sliver of luck
does not decide), then one that runs short of cash in at most 5% of futures over one that does not (the strategist's rule), then
the soonest work optional in the middle future, the smaller 90th percentile, the undated pots filled soonest (the sum of their
median months), and the smaller mean. Common random numbers: every
split walks the same futures, so a difference between two splits is the splits, not the luck of the draw. The futures accumulate
across runs up to CAP (futures x splits) and start again when the inputs change.
"""
import hashlib
import json
import random
import time
from datetime import datetime, timezone

from .. import inputs, series, sim
from ..runtime import Agent, register
from ..util import aed, iso, num, parse_iso, timedelta, today_of
from . import strategist
from .freedom import sig

OUT, STATE = "crew/goals/latest.json", "crew/goals/state.json"
STRATEGIST = "crew/strategist/latest.json"
CAP = 400_000
BATCH = 40
STEPS = 4                         # shares in quarters
CARDS_BY = 12
BREACH_MAX = 0.05
STRAT_FRESH_H = 12
MODEL = "g1"
NEVER = sim.MAX_MONTHS + 1
EXACT_MONTHS = 120                # months to a goal beyond 10 years are kept to the year (keeps the state small)
WEDDING_SOON = {"Within a year, modest": 50000, "Within a year, big": 100000}
POT_IDS = {"emergency": "cushion", "family": "family", "wedding": "wedding"}
NAMES = {"cards": "Clear the cards", "cushion": "Emergency fund", "family": "Family fund", "wedding": "Wedding",
         "free": "Work optional"}
SHORT = {"cards": "the cards", "cushion": "the emergency fund", "family": "the family fund", "wedding": "the wedding"}


def month_of(d):
    return "%04d-%02d" % (d.year, d.month)


def add_months(m, k):
    y, mo = int(m[:4]), int(m[5:7]) - 1 + k
    return "%04d-%02d" % (y + mo // 12, mo % 12 + 1)


def months_between(a, b):
    return (int(b[:4]) - int(a[:4])) * 12 + int(b[5:7]) - int(a[5:7])


def profile_time(profile):
    """When the profile was saved: `at` (ISO) or `saved` (seconds since 1970), else None."""
    t = parse_iso((profile or {}).get("at"))
    if t:
        return t
    s = (profile or {}).get("saved")
    if isinstance(s, (int, float)) and not isinstance(s, bool) and 1e9 < s < 1e11:
        return datetime.fromtimestamp(s, timezone.utc)
    return None


def wedding_of(profile, now_month, now):
    """(target, by 'YYYY-MM' or None, note): a wedding within a year from the interview, dated 12 months after the profile was
    saved. note: None, 'undated' (no time saved with the answer: counted from today) or 'passed' (that month is behind us)."""
    a = ((profile or {}).get("answers") or {}).get("wedding")
    if a not in WEDDING_SOON:
        return 0, None, None
    t = profile_time(profile)
    by = add_months(month_of(t or now), 12)
    if months_between(now_month, by) <= 0:
        return WEDDING_SOON[a], None, "passed"
    return WEDDING_SOON[a], by, None if t else "undated"


def pots_of(summary, profile, latest):
    """{cushion, family, wedding} targets and what each holds, from the app's pots, else the app's own rules."""
    tg, hv = {}, {}
    for p in (latest or {}).get("pots") or []:
        if isinstance(p, dict) and p.get("id") in POT_IDS:
            k = POT_IDS[p["id"]]
            tg[k] = max(0.0, num(p.get("targetAed", p.get("target"))))
            hv[k] = max(0.0, num(p.get("haveAed")))
    if tg:
        return tg, hv, "app"
    spend_m = num((summary.get("averages") or {}).get("spendAed"))
    a = (profile or {}).get("answers") or {}
    tg = {"cushion": round(spend_m * 6), "family": round(spend_m * 3) if a.get("family_risk") in inputs.FAMILY_YES else 0,
          "wedding": WEDDING_SOON.get(a.get("wedding"), 0)}
    return tg, None, "rules"


def strategist_shares(doc, now, inp):
    """The strategist's best order as shares of the spare money after the cards' interest, or None when it is not fresh."""
    at = parse_iso((doc or {}).get("at")) if isinstance(doc, dict) else None
    best = (doc or {}).get("best") if isinstance(doc, dict) else None
    if at is None or now - at > timedelta(hours=STRAT_FRESH_H) or doc.get("needs") or not isinstance(best, dict):
        return None
    m = best.get("monthlyAed") or {}
    if not all(isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool) for k in ("cards", "cushion", "invest")):
        return None
    interest = sum(o * r / 12 for o, r in inp["debts"])
    xs = inp["saving"] - interest
    if xs <= 0:
        return None
    c = max(0.0, m["cards"] - min(m["cards"], interest)) / xs
    k = max(0.0, m["cushion"]) / xs
    c, k = min(1.0, c), min(1.0, k)
    k = min(k, 1.0 - c)
    return [round(c, 2), round(k, 2)]


def plan_inputs(summary, profile, now, latest=None, rows=None, market=None, strat=None):
    base, needs = strategist.plan_inputs(summary, profile, now, latest, rows, market)
    if base is None:
        return None, needs
    nm = month_of(today_of(summary, now))
    tg, hv, src = pots_of(summary, profile, latest)
    _wt, by, note = wedding_of(profile, nm, now)
    if not tg.get("wedding"):
        by, note = None, None          # no wedding pot: nothing to date
    free_t = next((num(p.get("targetAed")) for p in (latest or {}).get("pots") or []
                   if isinstance(p, dict) and p.get("id") == "free" and num(p.get("targetAed")) > 0), None)
    inp = dict(base, model=MODEL, month=nm,
               targets={k: sig(tg.get(k) or 0) for k in sim.POTS},
               have=None if hv is None else {k: sig(hv.get(k) or 0) for k in sim.POTS},
               weddingBy=by, weddingAt=months_between(nm, by) if by else None, weddingNote=note, cardsBy=CARDS_BY,
               potsFrom=src)
    if free_t:
        inp["target"] = sig(free_t)
    inp["strat"] = strategist_shares(strat, now, inp)
    return inp, None


def inputs_hash(inp):
    return hashlib.sha256(json.dumps(inp, sort_keys=True).encode()).hexdigest()[:16]


def goal_world(inp):
    w = strategist.world_of(inp)
    return sim.GoalWorld(w, inp["targets"], inp.get("have"), inp.get("weddingAt"), inp.get("cardsBy", CARDS_BY))


def present(inp):
    """The goals that apply, in order."""
    out = ["cards"] if inp["debts"] else []
    out += [k for k in sim.POTS if (inp["targets"].get(k) or 0) > 0]
    return out


def _pct(x):
    return "%d%%" % round(x * 100)


def split_name(sh):
    bits = ["%s to %s" % (_pct(v), SHORT[k]) for k, v in sh.items() if v > 0]
    rest = 1 - sum(sh.values())
    if not bits:
        return "Everything invested (after the cards' interest)"
    return ", ".join(bits) + (", %s invested" % _pct(rest) if rest > 1e-9 else "") + " (what does not fit flows on)"


def splits(inp):
    gl = [k for k in present(inp) if k != "free"]
    out = []

    def rec(i, left, cur):
        if i == len(gl):
            sh = {k: q / STEPS for k, q in cur.items()}
            sid = "g" + "".join("%s%d" % (k[:2], round(v * 100)) for k, v in sh.items() if v > 0)
            out.append(sim.Split(sid, split_name(sh), **{k: v for k, v in sh.items()}))
            return
        for q in range(left + 1):
            rec(i + 1, left - q, dict(cur, **{gl[i]: q}))
    rec(0, STEPS, {})
    if inp.get("strat"):
        c, k = inp["strat"]
        out.append(sim.Split("strategist", "The strategist's best order: %s on top to the cards, %s to the cash pots in order, "
                             "the rest invested" % (_pct(c), _pct(k)), cards=c, cushion=k))
    if inp.get("yours") is not None:
        what = ("invest %s every month first" % aed(inp["yours"])) if inp["yours"] > 0 else "invest nothing"
        out.append(sim.Split("yours", "Your plan: %s, the rest to the cash pots in order, then cash" % what,
                             fixed=inp["yours"], rest_cash=True, excess=False))
    return out


def _bucket(m):
    """Months as kept in the state: exact up to EXACT_MONTHS, then rounded up to the year; None -> NEVER."""
    if m is None:
        return NEVER
    return m if m <= EXACT_MONTHS else min(NEVER - 1, -(-m // 12) * 12)


def blank(sps, h):
    return {"inputsHash": h, "paths": 0, "res": {p.id: empty_res() for p in sps}}


def empty_res():
    return {"hist": {g: {} for g in sim.GOALS}, "on": {"cards": 0, "wedding": 0}, "all": 0, "breach": 0}


def batch(market, g, sps, n, seed, dated):
    """n common futures, every split on each: {split id: {hist: {goal: {months: count}}, on, all, breach}}."""
    rng = random.Random(seed)
    out = {p.id: empty_res() for p in sps}
    cb, wat = g.cards_by, g.wedding_at
    for _ in range(n):
        f = sim.future(market, g.w, rng)
        for p in sps:
            res, br = sim.walk_goals(f, g, p)
            r = out[p.id]
            for gid, m in zip(sim.GOALS, res):
                k = _bucket(m)
                hg = r["hist"][gid]
                hg[k] = hg.get(k, 0) + 1
            ok_c = res[0] is not None and res[0] <= cb
            ok_w = res[3] is not None and wat is not None and res[3] <= wat
            r["on"]["cards"] += ok_c
            r["on"]["wedding"] += ok_w
            r["all"] += all((ok_c if d == "cards" else ok_w) for d in dated)
            r["breach"] += br
    return out


def dated_goals(inp):
    out = ["cards"] if inp["debts"] else []
    if inp.get("weddingAt") and (inp["targets"].get("wedding") or 0) > 0:
        out.append("wedding")
    return out


def _merge_res(r, got):
    for gid in sim.GOALS:
        r["hist"][gid] = {str(k): v for k, v in sorted(sim.merge(r["hist"].get(gid), got["hist"][gid]).items())}
    for k in ("cards", "wedding"):
        r["on"][k] = int(r["on"].get(k, 0)) + got["on"][k]
    r["all"] = int(r["all"]) + got["all"]
    r["breach"] = int(r["breach"]) + got["breach"]


def step(state, inp, h, budget_s, market, clock=time.monotonic):
    """Add batches until the time is used up or CAP simulated futures (futures x splits) are done. Returns (state, added)."""
    sps = splits(inp)
    if not state or state.get("inputsHash") != h:
        state = blank(sps, h)
    g = goal_world(inp)
    dated = dated_goals(inp)
    cap_paths = max(1, CAP // len(sps))
    paths, added = int(state.get("paths") or 0), 0
    t0, per = clock(), None
    while paths < cap_paths:
        n = min(BATCH, cap_paths - paths)
        if per is not None and (clock() - t0) + per * 1.3 > budget_s:
            break
        s = clock()
        got = batch(market, g, sps, n, "%s:%d" % (h, paths), dated)
        for pid, r in got.items():
            _merge_res(state["res"].setdefault(pid, empty_res()), r)
        paths, added = paths + n, added + n
        per = max(per or 0.0, clock() - s)
        if clock() - t0 > budget_s:
            break
    state["paths"] = paths
    return state, added


def summary_of(r, n, dated):
    """Per split: pOnTime per dated goal, pAll, breach, free quantiles and each goal's median months."""
    q, reached = sim.quantiles(r["hist"].get("free"))
    med = {gid: sim.quantiles(r["hist"].get(gid))[0]["p50"] for gid in sim.GOALS}     # over every future: None if under half get there
    on = {k: round(int(r["on"].get(k, 0)) / n, 4) for k in dated}
    return {"pAll": round(int(r["all"]) / n, 4) if dated else None, "breach": round(int(r["breach"]) / n, 4), "free": q,
            "reached": reached, "median": med, "on": on, "mean": strategist.mean_months(r["hist"].get("free"))}


def ranked(state, inp):
    sps = splits(inp)
    n = max(1, int(state["paths"]))
    dated = dated_goals(inp)
    rows = [(p, summary_of(state["res"].get(p.id) or empty_res(), n, dated)) for p in sps]
    undated = [k for k in present(inp) if k in ("cushion", "family") or (k == "wedding" and "wedding" not in dated)]

    def key(row):
        _p, s = row
        unsafe = s["breach"] > BREACH_MAX
        pots = sum(s["median"].get(k) if s["median"].get(k) is not None else NEVER for k in undated)
        return (-round(s["pAll"] or 0, 2), unsafe, s["breach"] if unsafe else 0, s["free"]["p50"] or NEVER,
                s["free"]["p90"] or NEVER, pots, round(s["mean"], 6), s["breach"])
    return sorted(rows, key=key)


def goals_list(inp, s):
    out = []
    by = {"cards": add_months(inp["month"], inp.get("cardsBy", CARDS_BY)), "wedding": inp.get("weddingBy")}
    owed = sum(o for o, _r in inp["debts"])
    for gid in present(inp) + ["free"]:
        target = owed if gid == "cards" else inp["target"] if gid == "free" else inp["targets"][gid]
        d = by.get(gid) if gid in s["on"] else None
        out.append({"id": gid, "name": NAMES[gid], "targetAed": round(target), "by": d,
                    "pOnTime": s["on"].get(gid) if d else None,
                    "medianMonths": s["free"]["p50"] if gid == "free" else s["median"].get(gid)})
    return out


def report(state, inp, now, market):
    g = goal_world(inp)
    rows = ranked(state, inp)
    best, s = rows[0]
    compare, seen = [], set()
    for p, r in rows[:5] + [x for x in rows if x[0].id in ("strategist", "yours", "g")]:
        if p.id in seen:
            continue
        seen.add(p.id)
        compare.append({"id": p.id, "name": p.name, "split": sim.first_split(g, p), "pAll": r["pAll"], "breach": r["breach"],
                        "freeMedianMonths": r["free"]["p50"], "pOnTime": r["on"]})
    return {"at": iso(now), "paths": state["paths"], "splits": len(rows), "method": method_of(inp, market),
            "inputsHash": state["inputsHash"], "goals": goals_list(inp, s), "split": sim.first_split(g, best),
            "best": {"id": best.id, "name": best.name, "pAll": s["pAll"], "breach": s["breach"], "freeMonths": s["free"],
                     "reached": s["reached"]},
            "compare": compare, "needs": None}


def method_of(inp, market):
    bits = ["market: " + market.method(),
            "spending: " + ("each month drawn from your own month-to-month pattern (%d months)" % len(inp["ratios"])
                            if inp.get("ratios") else "your average month every month (not enough complete months yet)"),
            "cards: growing at what each cost you over the last 12 months until paid, their interest always paid first; dated: "
            "clear within %d months" % inp.get("cardsBy", CARDS_BY) if inp["debts"] else "cards: none charging interest",
            "pots: %s, kept in cash; bad months are paid from spare cash, then the emergency fund, the family fund and the wedding "
            "pot, and only then borrowed" % ("the companion app's own pots" if inp.get("potsFrom") == "app" else
                                             "6 months of spending, 3 for the family fund, the wedding from your interview"),
            "emergencies: a %d%% chance each month of one extra month of spending" % round(sim.SHOCK_P * 100)]
    if inp.get("weddingBy"):
        bits.append("wedding: its pot is spent in %s, and what it lacks then comes from the other pots or is borrowed%s" % (
            inp["weddingBy"], " (no time was saved with your answer, so counted from today)" if inp.get("weddingNote") == "undated"
            else ""))
    elif (inp["targets"].get("wedding") or 0) > 0:
        bits.append("wedding: no date (%s), so it is filled like a pot and not spent" % (
            "the month your interview gave has passed" if inp.get("weddingNote") == "passed" else "not within a year"))
    bits += ["every split pays the cards' interest first and sees the same futures; chosen by the chance of meeting every dated "
             "goal on time, then running short of cash in at most 5% of futures, then the soonest work optional",
             "simulated from history, not a promise"]
    return "; ".join(bits)


def empty(now, needs, market):
    return {"at": iso(now), "paths": 0, "splits": 0, "method": market.method(), "inputsHash": None, "goals": [], "split": None,
            "best": None, "compare": [], "needs": needs}


def run(ctx):
    summary, profile, latest = inputs.load(ctx.store)
    market = sim.load_market(ctx.store)
    rows = series.days(ctx.store, summary) if summary else None
    inp, needs = plan_inputs(summary, profile, ctx.now, latest, rows, market, ctx.store.get(STRATEGIST))
    if inp is None:
        ctx.store.put(OUT, empty(ctx.now, needs, market))
        ctx.log("needs_" + needs)
        return {"code": "needs_" + needs}
    h = inputs_hash(inp)
    st = ctx.store.get(STATE)
    reset = not st or st.get("inputsHash") != h
    sps = splits(inp)
    full = not reset and int(st.get("paths") or 0) >= max(1, CAP // len(sps))
    added = 0
    if not full:
        st, added = step(st, inp, h, max(1.0, ctx.time_left() * 0.85 - 3), market)
    ctx.store.put(STATE, st)
    ctx.store.put(OUT, report(st, inp, ctx.now, market))
    code = "full" if full else ("reset" if reset else "ok")
    ctx.log(code, added=added, paths=st["paths"], splits=len(sps), dated=len(dated_goals(inp)))
    return {"code": code}


register(Agent("goals", every=60, budget=240, order=62, run=run, doc=__doc__))
