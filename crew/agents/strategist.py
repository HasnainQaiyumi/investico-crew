"""Strategist: which way of splitting his spare money each month gets him to work optional soonest without running out of cash.

Every plan is walked through the SAME random futures (common random numbers: one seeded batch of futures, every plan on each), on
the shared engine (crew.sim): real market months redrawn in blocks from history when the market agent has them (else the stated
lognormal assumption), his own month-to-month spending, card debt growing at what it cost him over the last 12 months, cash earning
the T-bill return, and a 3% chance each month of an emergency costing an extra month of spending.

The plans (every plan pays each card's interest first, so no balance grows; 'to the cards' is what goes on top):
* a grid: a share of the spare money on top to the cards (0, 25, 50, 75 or 100%; only 100% when there is no card debt) x a cash
  cushion kept before investing (0, 1, 3 or 6 months of spending) x the rest invested once the cushion is full;
* 'cards first, then the cash pots, then invest' (the companion app's order, costliest card first, its pots as the cushion);
* 'what you do now': no extra on the cards, everything else kept in cash;
* 'invest everything, ignore the cards' (their interest still paid, no cushion);
* 'yours', only when he has typed a monthly plan in Knowledge (money/profile.json `plan`): invest the planned amount every month
  from the first (at most what is left after spending and the cards' interest), the cards get only their interest, the rest stays
  in cash, his cash today untouched. best.soonerThanYours (and each compare row's) = yours' median months minus that plan's.
Cash above a plan's cushion at the start is used like a month's spare money.

Work optional: what he owns (invested + cash) minus card debt reaches 25 times a year of spending (the companion app's yardstick).
Breach (running short of cash): in the first 10 years, something had to be borrowed: a month (an emergency month included) that
the month's saving and his cash together could not pay. Having no cash while a card owes, or an emergency the month's saving pays,
is not a breach. Score: the median months to work optional among the plans whose breach chance is at most 5%, ties
broken by the smaller 90th percentile; when no plan is that safe, the one with the lowest breach chance (and it says so).

The futures accumulate across runs (batches of BATCH), up to 1,000,000 simulated futures in all (futures x plans), and start again
when the inputs change (rounded to 3 significant figures and hashed, the market history included). Affordability: the best plan
again on AFF_PATHS common futures with a one-off spend now (5,000 to 100,000 AED), how many months later the middle future gets
there and how the breach chance changes. Everything is computed; it is labelled 'simulated from history, not a promise'.

Scorecard (crew/strategist/scores.json, crew.scorecard; not in latest.json, whose keys are pinned by the app): every plan rests on
what he keeps a month. Each run records, for the coming month, the saving the plans assumed (the first record for that month
stands). Once that month is over and the tracker's monthly flows hold it, it is scored: what he kept (keptAed, else in - spending -
sent out, else in - out) against the assumption; a hit is within a quarter of it. A month the flows never show is dropped after 4.
"""
import hashlib
import json
import random
import time

from .. import inputs, scorecard, series, sim
from ..runtime import Agent, register
from ..util import aed, has_num, iso, num, today_of
from .freedom import sig

OUT, STATE = "crew/strategist/latest.json", "crew/strategist/state.json"
CAP = 1_000_000
BATCH = 100
AFF_AMOUNTS = (5000, 10000, 25000, 50000, 100000)
AFF_PATHS = 2000
BREACH_MAX = 0.05
SHARES, CUSHIONS = (0, 25, 50, 75, 100), (0, 1, 3, 6)
MODEL = "s3"                      # part of the hash: a change to the model starts the futures again
NEVER = sim.MAX_MONTHS + 1
SCORE_TOL, GIVE_UP_MONTHS = 0.25, 4


def plan_inputs(summary, profile, now, latest=None, rows=None, market=None):
    if not summary:
        return None, "summary"
    spend_m = num((summary.get("averages") or {}).get("spendAed"))
    if spend_m <= 0:
        return None, "summary"
    saving = inputs.monthly_saving(summary, profile)
    if saving is None:
        return None, "salary"
    if saving <= 0:
        return None, "surplus"
    ratios, _src = series.spend_ratios(rows if rows is not None else series.merged(None, summary), today_of(summary, now), summary)
    mine = inputs.plan_of(profile)
    return {"invested": sig(num(summary.get("investedAed"))), "cash": sig(max(0.0, num(summary.get("liquidAed")))),
            "spend": sig(spend_m), "saving": sig(saving), "target": sig(spend_m * 12 * 25),
            "debts": [[sig(o), round(r, 3)] for o, r in inputs.card_rates(summary)],
            "pots": sig(inputs.pot_target(summary, profile, latest)), "ratios": ratios, "shock": sim.SHOCK_P,
            "market": (market or sim.Market()).ident, "model": MODEL,
            "yours": sig(mine["investAed"]) if mine else None}, None


def inputs_hash(inp):
    return hashlib.sha256(json.dumps(inp, sort_keys=True).encode()).hexdigest()[:16]


def world_of(inp):
    return sim.World(inp["invested"], inp["cash"], inp["spend"], inp["saving"], inp["target"],
                     [(o, r / 12) for o, r in inp["debts"]], inp.get("ratios"), inp.get("shock", sim.SHOCK_P))


def policies(inp):
    S = inp["spend"]
    shares = SHARES if inp["debts"] else (100,)
    out = []
    for a in shares:
        for k in CUSHIONS:
            cards = ("%d%% of the spare money on top to the cards, " % a) if inp["debts"] else ""
            if inp["debts"] and a == 0:
                cards = "nothing extra on the cards, "
            name = "%s%s, then invest the rest" % (cards, "no cash cushion" if k == 0 else "a %d-month cash cushion" % k)
            out.append(sim.Plan("c%d-k%d" % (a, k), name[0].upper() + name[1:], share=a / 100, cushion=k * S))
    out.append(sim.Plan("avalanche", "Cards first (costliest first), then the cash pots, then invest", share=1.0, cushion=inp["pots"]))
    out.append(sim.Plan("now", "What you do now: nothing extra on the cards, everything else kept in cash", share=0.0,
                        cushion=sim.INF, invest=False))
    out.append(sim.Plan("all_in", "Invest everything, ignore the cards (their interest still paid)", share=0.0, cushion=0.0))
    if inp.get("yours") is not None:
        what = ("invest %s every month from now" % aed(inp["yours"])) if inp["yours"] > 0 else "invest nothing, keep what you save in cash"
        out.append(sim.Plan("yours", "Your plan: %s, pay the cards only their interest" % what,
                            share=0.0, cushion=sim.INF, invest=True, excess=False, fixed=inp["yours"]))
    return out


def blank(pols, h):
    return {"inputsHash": h, "paths": 0, "res": {p.id: {"hist": {}, "breach": 0, "clear": {}} for p in pols}}


def batch(market, w, pols, n, seed):
    """n common futures, every plan on each: {plan id: {hist, breach, clear}}."""
    rng = random.Random(seed)
    out = {p.id: [{}, 0, {}] for p in pols}
    walk, fut = sim.walk, sim.future
    for _ in range(n):
        f = fut(market, w, rng)
        for p in pols:
            m, b, c = walk(f, w, p)
            r = out[p.id]
            k = NEVER if m is None else m
            r[0][k] = r[0].get(k, 0) + 1
            r[1] += b
            if c is not None:
                r[2][c] = r[2].get(c, 0) + 1
    return out


def step(state, inp, h, budget_s, market, clock=time.monotonic):
    """Add batches until the time is used up or CAP simulated futures (futures x plans) are done. Returns (state, added futures)."""
    pols = policies(inp)
    if not state or state.get("inputsHash") != h:
        state = blank(pols, h)
    w = world_of(inp)
    cap_paths = max(1, CAP // len(pols))
    paths, added = int(state.get("paths") or 0), 0
    res = state["res"]
    t0, per = clock(), None
    while paths < cap_paths:
        n = min(BATCH, cap_paths - paths)
        if per is not None and (clock() - t0) + per * 1.3 > budget_s:
            break
        s = clock()
        got = batch(market, w, pols, n, "%s:%d" % (h, paths))
        for pid, (hist, br, clear) in got.items():
            r = res.setdefault(pid, {"hist": {}, "breach": 0, "clear": {}})
            r["hist"] = {str(k): v for k, v in sorted(sim.merge(r["hist"], hist).items())}
            r["breach"] = int(r["breach"]) + br
            r["clear"] = {str(k): v for k, v in sorted(sim.merge(r["clear"], clear).items())}
        paths, added = paths + n, added + n
        per = max(per or 0.0, clock() - s)
        if clock() - t0 > budget_s:
            break
    state["paths"] = paths
    return state, added


def scored(state, pols):
    """[(plan, quantiles, reached, breach share, months until the cards are clear)] best first."""
    n = max(1, int(state["paths"]))
    rows = []
    for p in pols:
        r = state["res"].get(p.id) or {"hist": {}, "breach": 0, "clear": {}}
        q, reached = sim.quantiles(r["hist"])
        rows.append((p, q, reached, round(int(r["breach"]) / n, 4), sim.median_of(r["clear"])))

    means = {p.id: mean_months((state["res"].get(p.id) or {}).get("hist")) for p in pols}

    def key(row):
        p, q, _r, b, _c = row
        return (b > BREACH_MAX, b if b > BREACH_MAX else 0, q["p50"] or NEVER, q["p90"] or NEVER, round(means[p.id], 6), b, -p.share)
    return sorted(rows, key=key)       # ties on the median and p90: the smaller mean, the safer plan, then more on the cards


def mean_months(hist):
    """The average months over all futures ('never' counted as 541): a finer tie-break than whole-month quantiles."""
    hist = {int(k): int(v) for k, v in (hist or {}).items()}
    n = sum(hist.values())
    return sum(k * v for k, v in hist.items()) / n if n else NEVER


def affordability(market, inp, h, plan, paths=None):
    """The plan with a one-off spend now on `paths` common futures: months later (middle future) and breach change."""
    paths = paths or AFF_PATHS
    w = world_of(inp)
    rng = random.Random("%s:aff" % h)
    amounts = (0,) + AFF_AMOUNTS
    hist = {a: {} for a in amounts}
    br = {a: 0 for a in amounts}
    for _ in range(paths):
        f = sim.future(market, w, rng)
        for a in amounts:
            m, b, _c = sim.walk(f, w, plan, oneoff=a)
            k = NEVER if m is None else m
            hist[a][k] = hist[a].get(k, 0) + 1
            br[a] += b
    base = sim.quantiles(hist[0])[0]["p50"]
    out = []
    for a in AFF_AMOUNTS:
        mid = sim.quantiles(hist[a])[0]["p50"]
        out.append({"aed": a, "monthsLater": None if mid is None or base is None else mid - base,
                    "breachDelta": round((br[a] - br[0]) / paths, 4)})
    return out


def first_month(w, p):
    """Where the average month's spare money goes under the plan in the first month: {cards, cushion, invest}."""
    x, C = w.s, w.C0
    D = sum(o for o, _r in w.debts)
    if p.excess and C > p.cushion:
        ex, C = C - p.cushion, p.cushion
        D -= min(D, p.share * ex)
    cards = 0.0
    if D > 0:
        interest = sum(o * r for o, r in w.debts) * (D / sum(o for o, _r in w.debts))
        cards = min(x, interest) + p.share * max(0.0, x - interest)
        cards = min(cards, D + interest)
        x -= cards
    if p.fixed is not None:
        invest = min(x, p.fixed)
        return {"cards": round(cards), "cushion": round(x - invest), "invest": round(invest)}
    cushion = min(max(0.0, p.cushion - C), x)
    x -= cushion
    invest = x if p.invest else 0.0
    if not p.invest:
        cushion += x
    return {"cards": round(cards), "cushion": round(cushion), "invest": round(invest)}


def _months(m):
    if m == 1:
        return "about a month"
    return "about %d months" % m if m < 24 else "about %s years" % ("%.1f" % (m / 12)).rstrip("0").rstrip(".")


def steps_of(p, w, split, clear_m, q, reached, breach, paths, safe, sooner=None, yours=None):
    S = w.S
    many = len(w.debts) > 1
    out = []
    owed = sum(o for o, _r in w.debts)
    extra = max(0.0, w.C0 - p.cushion) if p.excess else 0.0
    lump = min(owed, p.share * extra) if p.share > 0 else 0.0
    spare = "your cash" if p.cushion <= 0 else "the cash above your cushion"
    if w.debts:
        interest = sum(o * r for o, r in w.debts)
        if p.id == "now" or p.share == 0:
            out.append("Pay each card's interest (about %s a month) so the balance does not grow, without paying it down." % aed(interest))
        elif lump >= owed - 0.5:
            out.append("Clear the card%s now with %s of %s." % ("s" if many else "", aed(owed), spare))
        else:
            if lump > 0:
                out.append("Put %s of %s on the %s now." % (aed(lump), spare, "costliest card" if many else "card"))
            clear = " (%s)" % _months(clear_m) if clear_m else ""
            out.append("Put about %s a month on %s until %s clear%s%s." % (
                aed(split["cards"]), "the costliest card" if many else "the card", "they are" if many else "it is", clear,
                ", then the next costliest" if many else ""))
    if p.id == "now":
        out.append("Keep everything else you save in cash, as now.")
    elif p.fixed is not None:
        out.append("Invest about %s a month, as your plan says, and keep the rest of what you save in cash." % aed(split["invest"]))
    else:
        if p.cushion > 0:
            k = p.cushion / S if S else 0
            have = " (you already have it)" if w.C0 >= p.cushion else ""
            kk = ("%.1f" % k).rstrip("0").rstrip(".")
            out.append("Keep a cash cushion of about %s month%s of spending (%s)%s; after an emergency, refill it first." % (
                kk, "" if kk == "1" else "s", aed(p.cushion), have))
        if p.invest and extra - lump >= 1:
            out.append("Invest the other %s of %s now." % (aed(extra - lump), spare) if lump > 0 else
                       "Invest %s of %s now." % (aed(extra), spare))
        rest = "Invest the rest every month"
        if split["invest"] > 0:
            rest += " (about %s a month to start)" % aed(split["invest"])
        elif w.debts and p.share > 0:
            rest += " once the cards are clear"
        out.append(rest + ".")
    if sooner and p.id != "yours":
        what = "your own plan (investing first while the cards charge interest)" if w.debts and (yours or 0) > 0 else "your own plan"
        out.append(("%s sooner than %s, in the middle future." % (_months(sooner).capitalize(), what)) if sooner > 0 else
                   "%s later than your own plan in the middle future, but it runs short of cash less often." % _months(-sooner).capitalize())
    mid = q.get("p50")
    tail = ("the middle one in %s" % _months(mid)) if mid else "but the middle one does not within 45 years"
    out.append("Simulated from history, not a promise: %d%% of %s futures reach work optional within 45 years, %s; %d%% ran short "
               "of cash in the first 10 years." % (round((reached or 0) * 100), format(paths, ","), tail, round(breach * 100)))
    if not safe:
        out.append("No plan kept the chance of running short of cash at 5% or less; this one has the lowest.")
    return out


def report(state, inp, now, market, aff):
    pols = policies(inp)
    w = world_of(inp)
    ranked = scored(state, pols)
    p, q, reached, breach, clear_m = ranked[0]
    safe = breach <= BREACH_MAX
    split = first_month(w, p)
    yours = next((r for r in ranked if r[0].id == "yours"), None)

    def vs_yours(mid):
        """Months sooner than his own plan (negative: later), or None when either middle future never gets there."""
        y = yours[1]["p50"] if yours else None
        return None if y is None or mid is None else y - mid
    sooner = vs_yours(q["p50"])
    best = {"id": p.id, "name": p.name, "steps": steps_of(p, w, split, clear_m, q, reached, breach, state["paths"], safe, sooner,
                                                     inp.get("yours")),
            "monthlyAed": split, "cardsClearMonths": clear_m, "months": q, "reached": reached, "breach": breach,
            "soonerThanYours": sooner}
    seen, compare = set(), []
    for row in ranked[:5] + [r for r in ranked if r[0].id in ("now", "all_in", "yours")]:
        if row[0].id in seen:
            continue
        seen.add(row[0].id)
        compare.append({"id": row[0].id, "name": row[0].name, "p50": row[1]["p50"], "reached": row[2], "breach": row[3],
                        "soonerThanYours": vs_yours(row[1]["p50"])})
    return {"at": iso(now), "paths": state["paths"], "policies": len(pols), "method": method_of(inp, market),
            "inputsHash": state["inputsHash"], "best": best, "compare": compare, "affordability": aff, "needs": None}


def method_of(inp, market):
    return "; ".join([
        "market: " + market.method(),
        "spending: " + ("each month drawn from your own month-to-month pattern (%d months)" % len(inp["ratios"])
                        if inp.get("ratios") else "your average month every month (not enough complete months yet)"),
        "cards: " + ("growing at what each cost you over the last 12 months until paid, interest always paid first; "
                     "anything borrowed goes on the costliest card" if inp["debts"] else
                     "none costing interest, so anything borrowed is counted interest-free (no rate is invented), which makes "
                     "months later for a spend beyond your cash a lower bound"),
        "emergencies: a %d%% chance each month of one extra month of spending" % round(sim.SHOCK_P * 100),
        "every plan sees the same futures; work optional = invested + cash - card debt reaches 25 x a year of spending; "
        "ran short of cash = in the first 10 years, a month (emergencies included) that saving and cash could not pay without "
        "borrowing, or a one-off spend bigger than your cash",
        "simulated from history, not a promise"])


def empty(now, needs, market):
    return {"at": iso(now), "paths": 0, "policies": 0, "method": market.method(), "inputsHash": None, "best": None, "compare": [],
            "affordability": [], "needs": needs}


def _next_month(today):
    return "%04d-%02d" % ((today.year, today.month + 1) if today.month < 12 else (today.year + 1, 1))


def kept_of(flow):
    """What a month's flow says he kept, or None."""
    if has_num(flow.get("keptAed")):
        return num(flow["keptAed"])
    if not has_num(flow.get("inAed")):
        return None
    if has_num(flow.get("spendAed")):
        return num(flow["inAed"]) - num(flow["spendAed"]) - num(flow.get("sentOutAed"))
    if has_num(flow.get("outAed")):
        return num(flow["inAed"]) - num(flow["outAed"])
    return None


def score(doc, saving, summary, today, now):
    """Record next month's assumed saving and score the months the flows now show. Pure apart from `doc`. (scored, dropped)."""
    if isinstance(saving, (int, float)) and saving > 0:
        scorecard.record(doc, {"key": _next_month(today), "at": iso(now), "made": today.isoformat(), "savingAed": round(saving, 2)})
    flows = {str(f.get("month"))[:7]: f for f in summary.get("flows") or [] if isinstance(f, dict) and f.get("month")}

    def outcome(pr):
        m = str(pr.get("key"))
        if m >= today.isoformat()[:7]:
            return None
        k = kept_of(flows[m]) if m in flows else None
        if k is None:
            try:
                ago = (today.year - int(m[:4])) * 12 + today.month - int(m[5:7])
            except ValueError:
                return scorecard.DROP
            return scorecard.DROP if ago > GIVE_UP_MONTHS else None
        a = pr["savingAed"]
        return {"keptAed": round(k, 2), "hit": abs(k - a) <= SCORE_TOL * abs(a)}
    return scorecard.settle(doc, outcome)


def card_line(scored, n, hits):
    if not n:
        return "Saving assumed by the plans: nothing to score yet; a whole month has to pass with its totals in the tracker."
    return ("Saving assumed by the plans: in %d of %d months what you kept was within a quarter of what they assumed (lately "
            "about %s a month)." % (hits, n, aed(scored[-1]["savingAed"])))


def run(ctx):
    summary, profile, latest = inputs.load(ctx.store)
    market = sim.load_market(ctx.store)
    rows = series.days(ctx.store, summary) if summary else None
    inp, needs = plan_inputs(summary, profile, ctx.now, latest, rows, market)
    if inp is None:
        ctx.store.put(OUT, empty(ctx.now, needs, market))
        ctx.log("needs_" + needs)
        return {"code": "needs_" + needs}
    h = inputs_hash(inp)
    st = ctx.store.get(STATE)
    reset = not st or st.get("inputsHash") != h
    pols = policies(inp)
    full = not reset and int(st.get("paths") or 0) >= max(1, CAP // len(pols))
    added = 0
    if not full:
        st, added = step(st, inp, h, max(1.0, ctx.time_left() * 0.85 - 3), market)
    best_id = scored(st, pols)[0][0].id
    aff = st.get("aff") if isinstance(st.get("aff"), dict) and st["aff"].get("best") == best_id else None
    if aff is None:
        plan = next(p for p in pols if p.id == best_id)
        aff = {"best": best_id, "rows": affordability(market, inp, h, plan)}
        st["aff"] = aff
    ctx.store.put(STATE, st)
    ctx.store.put(OUT, report(st, inp, ctx.now, market, aff["rows"]))
    doc = scorecard.load(ctx.store, "strategist")
    done, dropped = score(doc, inp["saving"], summary, today_of(summary, ctx.now), ctx.now)
    scorecard.card("strategist", doc, card_line, ctx.now)
    scorecard.save(ctx.store, "strategist", doc)
    code = "full" if full else ("reset" if reset else "ok")
    ctx.log(code, added=added, paths=st["paths"], policies=len(pols), boot=int(market.kind == "bootstrap"), scored=done,
            dropped=dropped)
    return {"code": code}


register(Agent("strategist", every=60, budget=300, order=60, run=run, doc=__doc__))
