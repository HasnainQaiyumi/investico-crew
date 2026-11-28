"""Freedom: the path to work optional, worked out with more and more random futures, tick after tick.

The same model as the Knowledge app's freedom simulator (money.freedom_sim), so both give the same middle answer:
* real (after inflation) returns of a world share fund: 5% a year on average, 15% yearly swings, as monthly log-returns
  (mu = ln(1.05)/12 - 0.15^2/24, sd = 0.15/sqrt(12)), so the average growth is 5% a year;
* each month the pot grows by exp(N(mu, sd)) and the monthly saving is added, except during the first months, when saving first
  clears the card debt and fills the cash pots (fill months = ceil((card debt + pot gap) / monthly saving));
* the target is 25 times a year of spending (the common '4% rule' yardstick).

* like the app, a future is followed for at most 45 years (540 months); one still short of the target then never reached it.

The definition of the answer is the app's too: p10 / p50 / p90 are taken over the futures that DO reach the target, `reached` is
their share of all futures, and p90 is None when 10% or more never reach it (the app's yearsBad rule). So for a slow saver the
middle age is the middle of the futures that get there, and `reached` says how many do.

The futures can accumulate: each run adds as many paths as fit in its time (chunks of 2,000) to a histogram of months-to-target
(plus a 'never' bucket). The inputs are rounded to 3 significant figures and hashed (`inputsHash`); when they change, the
histogram starts again, which with real data is often every summary read, so most answers come from one run's paths (already
tens of thousands or more). After 1,000,000 paths it stops adding until the inputs change.

Also reported: ages when the profile gives an age or a birth year, and the standard error of the median from the order statistics
of the reaching paths (half the gap between the paths ranked n/2 - sqrt(n)/2 and n/2 + sqrt(n)/2, a binomial approximation, read
with the paths spread evenly inside each month; no bootstrap).
"""
import hashlib
import json
import math
import random
import time

from .. import inputs
from ..runtime import Agent, register
from ..util import age_from, iso, num

OUT, STATE = "crew/freedom/latest.json", "crew/freedom/state.json"
SIM_RETURN, SIM_VOL = 0.05, 0.15
MAX_MONTHS = 540              # 45 years, the app's SIM_YEARS; a path still short of the target then counts as 'never'
CHUNK, CAP = 2000, 1_000_000
MODEL = "v2"                  # part of the hash: a change to the model starts the histogram again


def sig(x, n=3):
    """x rounded to n significant figures (0 stays 0), so small daily drift in the summary keeps the same inputs."""
    x = float(x)
    if not x:
        return 0.0
    return float(round(x, n - 1 - math.floor(math.log10(abs(x)))))


def plan_inputs(summary, profile, now, latest=None):
    """The rounded inputs of the simulation, or (None, needs) when it cannot run."""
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
    inp = {"invested": sig(num(summary.get("investedAed"))), "saving": sig(saving), "target": sig(spend_m * 12 * 25),
           "gap": sig(inputs.card_debt(summary) + inputs.pot_gap(summary, profile, latest)),
           "age": age_from(profile, now), "ret": SIM_RETURN, "vol": SIM_VOL, "model": MODEL}
    return inp, None


def inputs_hash(inp):
    return hashlib.sha256(json.dumps(inp, sort_keys=True).encode()).hexdigest()[:16]


def simulate(inp, paths, seed, vol=None):
    """`paths` random futures; returns a histogram {months: count} with MAX_MONTHS + 1 meaning 'never'."""
    vol = SIM_VOL if vol is None else vol
    rng = random.Random(seed)
    mu = math.log(1 + inp["ret"]) / 12 - (vol ** 2) / 24
    sd = vol / math.sqrt(12)
    save, target = inp["saving"], inp["target"]
    fill = math.ceil(inp["gap"] / save) if inp["gap"] > 0 and save > 0 else 0
    gauss, exp = rng.gauss, math.exp
    hist = {}
    for _ in range(paths):
        v, m = inp["invested"], 0
        while v < target and m < MAX_MONTHS:
            v = v * exp(gauss(mu, sd)) + (save if m >= fill else 0.0)
            m += 1
        k = m if v >= target else MAX_MONTHS + 1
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


def step(state, inp, h, budget_s, clock=time.monotonic, vol=None):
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
        hist = merge(hist, simulate(inp, n, "%s:%d" % (h, paths), vol))
        paths, added = paths + n, added + n
        per = max(per or 0.0, clock() - s)
        if clock() - t0 > budget_s:
            break
    return {"inputsHash": h, "paths": paths, "hist": {str(k): v for k, v in sorted(hist.items())}}, added


def report(state, inp, now):
    q, se = summary_of({int(k): v for k, v in state["hist"].items()})
    reached = q.pop("reached")
    age = inp.get("age")
    ages = None
    if age:
        ages = {k: (None if v is None else round(age + v / 12)) for k, v in q.items()}
    return {"at": iso(now), "paths": state["paths"], "inputsHash": state["inputsHash"], "months": q, "reached": reached,
            "age": ages, "se": se,
            "needs": None, "targetAed": inp["target"], "monthlyInvestAed": inp["saving"],
            "assumption": "%d%% a year after inflation on average, %d%% yearly swings, monthly; card debt and cash pots first"
                          % (round(SIM_RETURN * 100), round(SIM_VOL * 100))}


def run(ctx):
    summary, profile, latest = inputs.load(ctx.store)
    inp, needs = plan_inputs(summary, profile, ctx.now, latest)
    if inp is None:
        ctx.store.put(OUT, {"at": iso(ctx.now), "paths": 0, "inputsHash": None, "months": {"p10": None, "p50": None, "p90": None},
                            "reached": None, "age": None, "se": None, "needs": needs})
        ctx.log("needs_" + needs)
        return {"code": "needs_" + needs}
    h = inputs_hash(inp)
    st = ctx.store.get(STATE)
    reset = not st or st.get("inputsHash") != h
    if not reset and int(st.get("paths") or 0) >= CAP:
        ctx.store.put(OUT, report(st, inp, ctx.now))
        ctx.log("full", paths=int(st["paths"]))
        return {"code": "full"}
    st, added = step(st, inp, h, max(1.0, ctx.time_left() - 3))
    ctx.store.put(STATE, st)
    ctx.store.put(OUT, report(st, inp, ctx.now))
    ctx.log("reset" if reset else "ok", added=added, paths=st["paths"])
    return {"code": "reset" if reset else "ok"}


register(Agent("freedom", every=15, budget=600, order=30, run=run, doc=__doc__))
