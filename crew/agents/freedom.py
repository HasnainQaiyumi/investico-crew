"""Freedom: the path to work optional, worked out with more and more random futures, tick after tick.

The companion app's model (money.freedom_sim), run on the crew's shared engine (crew.sim):
* the pot is invested in shares; each month it grows by that month's real (after inflation) return and the monthly saving is added,
  except during the first months, when saving first clears the card debt and fills the cash pots (no investing in a month that still
  paid a card or a pot: the app's fill months = ceil((card debt + pot gap) / monthly saving));
* the target is 25 times a year of spending (the common '4% rule' yardstick); a future is followed for at most 45 years (540
  months), and one still short of the target then never reached it.
What the shared engine adds (each said in `method`):
* the market: with the market agent's real monthly history, a stationary block bootstrap of it (US stocks, blocks of about 12
  months, so crashes are kept); without it, the app's assumption of 5% a year after inflation and 15% yearly swings, as monthly
  log-returns (mu = ln(1.05)/12 - 0.15^2/24, sd = 0.15/sqrt(12)); with no swings the answer is plain compounding, the app's;
* his spending each month drawn from his own month-to-month pattern (from the longer daily series, else the monthly flows);
* card debt grows at the cost it showed over the last 12 months until it is paid.

The definition of the answer is the app's: p10 / p50 / p90 are taken over the futures that DO reach the target, `reached` is their
share of all futures, and p90 is None when 10% or more never reach it (the app's yearsBad rule).

The futures accumulate: each run adds as many paths as fit in its time (chunks of 2,000) to a histogram of months-to-target
(plus a 'never' bucket). The inputs are rounded to 3 significant figures and hashed (`inputsHash`, which also names the market
history); when they change, the histogram starts again. After 1,000,000 paths it stops adding until the inputs change.

Also reported: ages when the profile gives an age or a birth year, and the standard error of the median from the order statistics
of the reaching paths (half the gap between the paths ranked n/2 - sqrt(n)/2 and n/2 + sqrt(n)/2, a binomial approximation, read
with the paths spread evenly inside each month; no bootstrap).
"""
import hashlib
import json
import math
import random
import time

from .. import inputs, series, sim
from ..runtime import Agent, register
from ..util import age_from, iso, num, today_of

OUT, STATE = "crew/freedom/latest.json", "crew/freedom/state.json"
SIM_RETURN, SIM_VOL = 0.05, 0.15
MAX_MONTHS = 540              # 45 years, the app's SIM_YEARS; a path still short of the target then counts as 'never'
CHUNK, CAP = 2000, 1_000_000
MODEL = "v4"                  # part of the hash: a change to the model starts the histogram again


def sig(x, n=3):
    """x rounded to n significant figures (0 stays 0), so small daily drift in the summary keeps the same inputs."""
    x = float(x)
    if not x:
        return 0.0
    return float(round(x, n - 1 - math.floor(math.log10(abs(x)))))


def plan_inputs(summary, profile, now, latest=None, rows=None, market=None):
    """The rounded inputs of the simulation, or (None, needs) when it cannot run. `rows` is the longer daily series (for his
    month-to-month spending pattern) and `market` the shared engine's market (it names itself in the hash)."""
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
    inp = {"invested": sig(num(summary.get("investedAed"))), "saving": sig(saving), "target": sig(spend_m * 12 * 25),
           "gap": sig(inputs.card_debt(summary) + inputs.pot_gap(summary, profile, latest)),
           "age": age_from(profile, now), "ret": SIM_RETURN, "vol": SIM_VOL, "model": MODEL, "spend": sig(spend_m),
           "debts": [[sig(o), round(r, 3)] for o, r in inputs.card_rates(summary)], "ratios": ratios,
           "market": (market or sim.Market()).ident}
    return inp, None


def inputs_hash(inp):
    return hashlib.sha256(json.dumps(inp, sort_keys=True).encode()).hexdigest()[:16]


def world_plan(inp):
    """The engine's world and the app's plan for these inputs: cards (at their observed cost) and the cash pots first, then all in."""
    debts = [(o, r / 12) for o, r in inp.get("debts") or []]
    pots = max(0.0, inp["gap"] - sum(o for o, _r in debts))
    w = sim.World(inp["invested"], 0.0, inp.get("spend") or 0.0, inp["saving"], inp["target"], debts, inp.get("ratios"))
    p = sim.Plan("knowledge", "cards and cash pots first, then invest everything", share=1.0, cushion=pots, invest=True,
                 count_cash=False, whole=True, excess=False)
    return w, p


def simulate(inp, paths, seed, vol=None, market=None):
    """`paths` random futures; returns a histogram {months: count} with MAX_MONTHS + 1 meaning 'never'. Without a market (or with
    `vol` given) the lognormal assumption; vol=0 is plain compounding."""
    if market is None or vol is not None:
        market = sim.Market(None, inp.get("ret", SIM_RETURN), SIM_VOL if vol is None else vol)
    w, p = world_plan(inp)
    rng = random.Random(seed)
    hist = {}
    for _ in range(paths):
        m, _b, _c = sim.walk(sim.future(market, w, rng), w, p)
        k = MAX_MONTHS + 1 if m is None else m
        hist[k] = hist.get(k, 0) + 1
    return hist


def merge(a, b):
    out = {int(k): int(v) for k, v in (a or {}).items()}
    for k, v in b.items():
        out[int(k)] = out.get(int(k), 0) + int(v)
    return out


def at_rank(hist, r):
    """The months of the path ranked r (0-based) when the paths are sorted; None for 'never'."""
    seen = 0
    for k in sorted(hist):
        seen += hist[k]
        if r < seen:
            return None if k > MAX_MONTHS else k
    return None


def at_rank_smooth(hist, r):
    """Like at_rank, but spread evenly inside each month (bucket k covers k - 0.5 to k + 0.5), so the standard error of the median
    is not stuck at whole months. None for 'never'."""
    seen = 0
    for k in sorted(hist):
        c = hist[k]
        if r < seen + c:
            return None if k > MAX_MONTHS else k - 0.5 + (r - seen + 0.5) / c
        seen += c
    return None


def summary_of(hist):
    """({p10, p50, p90, reached}, se): quantiles over the paths that reach the target, as the app's freedom_sim takes them."""
    n = sum(hist.values())
    ok = {k: v for k, v in hist.items() if k <= MAX_MONTHS}
    m = sum(ok.values())
    if not m:
        return {"p10": None, "p50": None, "p90": None, "reached": 0.0 if n else None}, None
    q = {"p%d" % int(p * 100): at_rank(ok, min(m - 1, int(p * m))) for p in (0.1, 0.5, 0.9)}
    if n - m >= n * 0.1:
        q["p90"] = None                       # 1 in 10 or more never get there: there is no 'bad but reached' future to show
    q["reached"] = round(m / n, 3)
    h = math.sqrt(m) / 2
    lo, hi = at_rank_smooth(ok, max(0, math.floor(m / 2 - h))), at_rank_smooth(ok, min(m - 1, math.ceil(m / 2 + h)))
    se = None if lo is None or hi is None else round((hi - lo) / 2, 3)
    return q, se


def step(state, inp, h, budget_s, clock=time.monotonic, vol=None, market=None):
    """Add chunks of paths until the time is used up or the cap is reached. Pure apart from the clock. Returns (state, added)."""
    if not state or state.get("inputsHash") != h:
        state = {"inputsHash": h, "paths": 0, "hist": {}}
    hist = {int(k): v for k, v in (state.get("hist") or {}).items()}
    paths, added = int(state.get("paths") or 0), 0
    t0, per = clock(), None
    while paths < CAP:
        n = min(CHUNK, CAP - paths)
        if per is not None and (clock() - t0) + per * 1.3 > budget_s:
            break
        s = clock()
        hist = merge(hist, simulate(inp, n, "%s:%d" % (h, paths), vol, market))
        paths, added = paths + n, added + n
        per = max(per or 0.0, clock() - s)
        if clock() - t0 > budget_s:
            break
    return {"inputsHash": h, "paths": paths, "hist": {str(k): v for k, v in sorted(hist.items())}}, added


def report(state, inp, now, market=None):
    q, se = summary_of({int(k): v for k, v in state["hist"].items()})
    reached = q.pop("reached")
    age = inp.get("age")
    ages = None
    if age:
        ages = {k: (None if v is None else round(age + v / 12)) for k, v in q.items()}
    return {"at": iso(now), "paths": state["paths"], "inputsHash": state["inputsHash"], "months": q, "reached": reached,
            "age": ages, "se": se,
            "needs": None, "targetAed": inp["target"], "monthlyInvestAed": inp["saving"],
            "assumption": assumption_of(market),
            "method": method_of(inp, market)}


def assumption_of(market):
    """One line on the market the run used: the stated lognormal assumption, or the real history it redrew."""
    m = market or sim.Market()
    if m.kind == "bootstrap":
        return ("real monthly US stock returns after inflation from %s to %s, redrawn in blocks of about %d months; card debt "
                "and cash pots first" % (m.span[0], m.span[1], sim.MEAN_BLOCK))
    return ("%d%% a year after inflation on average, %d%% yearly swings, monthly; card debt and cash pots first"
            % (round(m.ret * 100), round(m.vol * 100)))


def method_of(inp, market):
    m = market or sim.Market()
    bits = ["market: " + m.method(),
            "spending: " + ("each month drawn from your own month-to-month pattern (%d months)" % len(inp["ratios"])
                            if inp.get("ratios") else "your average month every month (not enough complete months yet)"),
            "cards: " + ("paid first, growing at what they cost you over the last 12 months" if inp.get("debts") else "none costing interest"),
            "cash pots filled before investing; simulated from history and stated assumptions, not a promise"]
    return "; ".join(bits)


def run(ctx):
    summary, profile, latest = inputs.load(ctx.store)
    market = sim.load_market(ctx.store)
    rows = series.days(ctx.store, summary) if summary else None
    inp, needs = plan_inputs(summary, profile, ctx.now, latest, rows, market)
    if inp is None:
        ctx.store.put(OUT, {"at": iso(ctx.now), "paths": 0, "inputsHash": None, "months": {"p10": None, "p50": None, "p90": None},
                            "reached": None, "age": None, "se": None, "needs": needs, "method": market.method()})
        ctx.log("needs_" + needs)
        return {"code": "needs_" + needs}
    h = inputs_hash(inp)
    st = ctx.store.get(STATE)
    reset = not st or st.get("inputsHash") != h
    if not reset and int(st.get("paths") or 0) >= CAP:
        ctx.store.put(OUT, report(st, inp, ctx.now, market))
        ctx.log("full", paths=int(st["paths"]))
        return {"code": "full"}
    st, added = step(st, inp, h, max(1.0, ctx.time_left() - 3), market=market)
    ctx.store.put(STATE, st)
    ctx.store.put(OUT, report(st, inp, ctx.now, market))
    ctx.log("reset" if reset else "ok", added=added, paths=st["paths"], boot=int(market.kind == "bootstrap"))
    return {"code": "reset" if reset else "ok"}


register(Agent("freedom", every=15, budget=600, order=30, run=run, doc=__doc__))
