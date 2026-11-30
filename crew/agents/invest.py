"""Invest: what to buy this month, in which funds, toward a target mix that fits his answers. It never places an order: it only
writes crew/invest/latest.json for him to read (the companion app reads IBKR read-only and never trades either).

The funds: Irish-domiciled UCITS ETFs listed on the London Stock Exchange in US dollars, accumulating (dividends stay inside the
fund), each checked to have Yahoo prices in USD (Nov 2026):
* stocks: VWRA.L, Vanguard FTSE All-World UCITS ETF (USD, accumulating): shares of large and mid companies worldwide;
* bonds: AGGU.L, iShares Core Global Aggregate Bond UCITS ETF (USD hedged, accumulating): government and company bonds worldwide;
* cash: IB01.L, iShares USD Treasury Bond 0-1yr UCITS ETF (accumulating): US Treasury bills, close to cash.
These are examples of broad, cheap funds, not a recommendation of a product.

The target mix is a rule table from the interview (money/profile.json `answers`), never a forecast:

    horizon (when he expects to need it)    not loss-averse     loss-averse       (stocks / bonds / cash)
    Within 2 years                          30 / 30 / 40        20 / 30 / 50
    In 3 to 7 years                         70 / 25 / 5         60 / 30 / 10
    In 10+ years                            90 / 10 / 0         80 / 15 / 5
    A mix of all three, or not answered     70 / 25 / 5         60 / 30 / 10

Loss-averse: any of 'Losing 1,000 AED hurts more', 'The sure 1,000 AED', or 'Sell to stop the bleeding' after a bad month.

This month's amount (investAed): the monthly plan's investAed (money/profile.json `plan`), capped by what the goals agent's best
split leaves for investing (crew/goals/latest.json `split.invest`, at most 12 hours old); without it, by the strategist's best
first month; without either, by what he keeps a month. While cards that charge interest owe money, nothing is bought (needs
'cards': the strategist's order clears them first) unless the goals split gives investing money anyway.
The buys: the amount in dirhams and in US dollars (the peg, 3.6725 AED a dollar) split by the target mix; with holdings
(invest/holdings.json, a read-only IBKR snapshot Knowledge may write: [{symbol, units, valueUsd}]) the money goes to the funds
furthest below their target share (top-ups only, never a sale), and drift says each fund's share now against its target. Units are
whole units at the last price (what is left over waits for next month); `fraction` is the same money as a fraction of a unit,
for an account that allows fractional shares (check it on the order screen).
Prices: Yahoo's chart API (keyless, 20 s each), at most once a day; a failed download keeps the last price, and a fund never priced
leaves its units null (needs 'prices'). The agent runs hourly but only works when its inputs change or its prices are a day old.
Logs: counts and codes only.
"""
import hashlib
import json
import math
import urllib.request

from .. import inputs
from ..runtime import Agent, register
from ..util import aed, iso, num, parse_iso, timedelta, today_of

OUT, STATE = "crew/invest/latest.json", "crew/invest/state.json"
HOLDINGS = "invest/holdings.json"
GOALS, STRATEGIST = "crew/goals/latest.json", "crew/strategist/latest.json"
PEG = 3.6725
UA = "Mozilla/5.0 (compatible; crew-invest/1.0)"
TIMEOUT, MAX_BYTES = 20, 500_000
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/%s?range=5d&interval=1d"
PRICE_EVERY_H, FRESH_H = 24, 12
LOG_NEEDS = {"cards": "debt"}     # the public log says 'debt', never a word about his cards
FUNDS = (
    ("stocks", "VWRA.L", "Vanguard FTSE All-World UCITS ETF (USD, accumulating)",
     "shares of large and mid-sized companies all over the world, in one cheap fund"),
    ("bonds", "AGGU.L", "iShares Core Global Aggregate Bond UCITS ETF (USD hedged, accumulating)",
     "government and company bonds worldwide, hedged to dollars: steadier than shares"),
    ("cash", "IB01.L", "iShares USD Treasury Bond 0-1yr UCITS ETF (accumulating)",
     "US Treasury bills that mature within a year: close to cash, earning the bill rate"),
)
LOSS_AVERSE = {"loss": "Losing 1,000 AED hurts more", "sure": "The sure 1,000 AED", "fall": "Sell to stop the bleeding"}
MIX = {   # horizon answer -> (not loss-averse, loss-averse), each (stocks, bonds, cash) in percent
    "Within 2 years": ((30, 30, 40), (20, 30, 50)),
    "In 3 to 7 years": ((70, 25, 5), (60, 30, 10)),
    "In 10+ years": ((90, 10, 0), (80, 15, 5)),
    None: ((70, 25, 5), (60, 30, 10)),
}


class PriceError(Exception):
    pass


def fetch(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise PriceError("too large")
    return body


def price_of(body):
    """(price in USD, time ISO) from a Yahoo chart answer; refuses anything not priced in US dollars."""
    from datetime import datetime, timezone
    try:
        res = json.loads(body)["chart"]["result"][0]
        meta = res.get("meta") or {}
    except (KeyError, IndexError, TypeError, ValueError):
        raise PriceError("bad chart")
    if meta.get("currency") != "USD":
        raise PriceError("not usd")
    p, t = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if not (isinstance(p, (int, float)) and p == p and p > 0):
        closes = [c for c in ((res.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
                  if isinstance(c, (int, float)) and c == c and c > 0]
        ts = res.get("timestamp") or []
        if not closes or not ts:
            raise PriceError("no price")
        p, t = closes[-1], ts[-1]
    at = datetime.fromtimestamp(int(t), timezone.utc).replace(microsecond=0).isoformat() if isinstance(t, (int, float)) else None
    return round(float(p), 4), at


def loss_averse(answers):
    return any((answers or {}).get(k) == v for k, v in LOSS_AVERSE.items())


def target_mix(profile):
    """[(role, ticker, name, why, share)] from the rule table, and the rule in words."""
    a = (profile or {}).get("answers") or {}
    h = a.get("horizon") if a.get("horizon") in MIX else None
    la = loss_averse(a)
    mix = MIX[h][1 if la else 0]
    rule = "%s, %s: %d / %d / %d (stocks / bonds / cash)" % (
        ("horizon '%s'" % h) if h else "no single horizon answered", "loss-averse" if la else "not loss-averse", *mix)
    return [(role, t, n, w, s / 100) for (role, t, n, w), s in zip(FUNDS, mix)], rule


def base_symbol(sym):
    s = str(sym or "").upper().strip()
    for sep in (":", " "):
        s = s.split(sep)[0]
    return s[:-2] if s.endswith(".L") else s


def holdings_of(doc, prices):
    """({ticker: value in USD} for our funds, how many other holdings, seen?) from invest/holdings.json."""
    rows = doc.get("holdings") if isinstance(doc, dict) else doc
    if not isinstance(rows, list):
        return {}, 0, False
    ours = {base_symbol(t): t for _r, t, _n, _w in FUNDS}
    out, other, seen = {}, 0, False
    for r in rows:
        if not isinstance(r, dict) or not r.get("symbol"):
            continue
        seen = True
        t = ours.get(base_symbol(r["symbol"]))
        if t is None:
            other += 1
            continue
        v = r.get("valueUsd")
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v >= 0):
            u, p = r.get("units"), (prices.get(t) or {}).get("usd")
            v = num(u) * p if p and isinstance(u, (int, float)) and not isinstance(u, bool) else None
        if v is not None:
            out[t] = out.get(t, 0.0) + float(v)
    return out, other, seen


def allocate(amount_usd, target, held):
    """Pure: {ticker: USD to buy}. Without holdings, by the target shares. With them, toward the target after the money goes in:
    each fund's shortfall below its share of (what is held + the new money), the money shared by shortfall (never a sale)."""
    if amount_usd <= 0:
        return {t: 0.0 for _r, t, _n, _w, _s in target}
    total = sum(held.get(t, 0.0) for _r, t, _n, _w, _s in target) + amount_usd
    short = {t: max(0.0, s * total - held.get(t, 0.0)) for _r, t, _n, _w, s in target}
    tot = sum(short.values())
    if not held or tot <= 0:
        return {t: amount_usd * s for _r, t, _n, _w, s in target}
    return {t: amount_usd * short[t] / tot for t in short}


def _fresh(doc, now, hours):
    at = parse_iso((doc or {}).get("at")) if isinstance(doc, dict) else None
    return at is not None and now - at <= timedelta(hours=hours) and not doc.get("needs")


def cap_of(store, now, summary, profile):
    """(the most this month's investing can be, where it comes from, the goals split's investing or None)."""
    g = store.get(GOALS)
    if _fresh(g, now, FRESH_H) and isinstance(g.get("split"), dict) and isinstance(g["split"].get("invest"), (int, float)):
        return max(0.0, float(g["split"]["invest"])), "goals", max(0.0, float(g["split"]["invest"]))
    s = store.get(STRATEGIST)
    m = ((s or {}).get("best") or {}).get("monthlyAed") if isinstance(s, dict) else None
    if _fresh(s, now, FRESH_H) and isinstance(m, dict) and isinstance(m.get("invest"), (int, float)):
        return max(0.0, float(m["invest"])), "strategist", None
    k = inputs.monthly_saving(summary, profile) if summary else None
    return (max(0.0, k), "saving", None) if k is not None else (None, None, None)


def build(now, month, plan, summary, profile, cap, cap_src, goals_inv, prices, hold_doc):
    """Pure apart from its inputs: the crew/invest/latest.json document."""
    target, rule = target_mix(profile)
    held, other, seen = holdings_of(hold_doc, prices)
    debt = inputs.card_debt(summary) if summary else 0.0
    tgt = [{"ticker": t, "name": n, "role": r, "share": s, "why": w} for r, t, n, w, s in target]
    tot = sum(held.values())
    drift = [{"ticker": t, "now": round(held.get(t, 0.0) / tot, 4), "target": s} for _r, t, _n, _w, s in target] if tot > 0 else []
    doc = {"at": iso(now), "month": month, "investAed": None, "target": tgt, "buys": [], "holdingsSeen": seen, "drift": drift,
           "method": method_of(rule, cap_src, other), "needs": None, "line": ""}
    if not plan:
        doc.update(needs="plan", line="Type how much you plan to invest a month in Setup (your monthly plan) and I will split it "
                                      "into this month's buys.")
        return doc
    amount = plan["investAed"] if cap is None else min(plan["investAed"], cap)
    amount = max(0.0, round(amount, 2))
    doc["investAed"] = round(amount)
    if debt > 0 and not goals_inv:
        doc.update(investAed=0, needs="cards", line="Your cards still charge interest, so investing starts when the cards are clear "
                                                    "(the strategist's order pays them first).")
        return doc
    if amount <= 0:
        doc["line"] = "Nothing to invest this month: your goals take all of this month's spare money first."
        return doc
    usd = amount / PEG
    split = allocate(usd, target, held)
    missing = False
    for r, t, n, _w, _s in target:
        u = split.get(t, 0.0)
        if u < 0.005:
            continue
        p = prices.get(t) or {}
        pu = p.get("usd")
        missing = missing or not pu
        doc["buys"].append({"ticker": t, "name": n, "role": r, "aed": round(u * PEG, 2), "usd": round(u, 2), "priceUsd": pu,
                            "priceAt": p.get("at"), "units": math.floor(u / pu) if pu else None,
                            "fraction": round(u / pu, 4) if pu else None})
    if missing:
        doc["needs"] = "prices"
    parts = ", ".join("%s in %s" % (aed(b["aed"]), b["ticker"]) for b in doc["buys"])
    doc["line"] = "This month: invest %s (%s USD): %s%s." % (
        aed(amount), format(round(usd), ","), parts,
        "; the cards still owe, but your goals split gives investing this much" if debt > 0 else "")
    return doc


def method_of(rule, cap_src, other):
    src = {"goals": "capped by what the goals agent's best split leaves for investing",
           "strategist": "capped by the strategist's best first month (no fresh goals split)",
           "saving": "capped by what you keep a month (no fresh goals split or strategy)"}.get(cap_src, "not capped (no figures yet)")
    bits = ["target mix: a rule table from your answers (%s), not a forecast" % rule,
            "amount: your monthly plan's investing, %s" % src,
            "US dollars at the peg of %s AED; whole units at the last Yahoo price, the rest waits for next month" % PEG,
            "with holdings, the money tops up the funds furthest below their share; nothing is ever sold",
            "it never places an order"]
    if other:
        bits.append("%d other holding%s not counted in the mix" % (other, "" if other == 1 else "s"))
    return "; ".join(bits)


def refresh_prices(ctx, st, tickers):
    """Fetch each ticker (keeping the last price on failure). Returns (ok, failed)."""
    prices = st.setdefault("prices", {})
    ok = bad = 0
    for t in tickers:
        if ctx.time_left() < 4:
            bad += 1
            continue
        try:
            p, at = price_of(fetch(YAHOO % t, timeout=min(TIMEOUT, max(3, ctx.time_left() - 1))))
            prices[t] = {"usd": p, "at": at, "fetched": iso(ctx.now)}
            ok += 1
        except Exception:  # noqa: BLE001 (the last price stays; only counts are logged)
            bad += 1
    if ok:
        st["fetched"] = iso(ctx.now)       # a run where every download failed tries again on the next hourly run
    return ok, bad


def run(ctx):
    summary, profile, _latest = inputs.load(ctx.store)
    plan = inputs.plan_of(profile)
    month = today_of(summary, ctx.now).isoformat()[:7]
    cap, cap_src, goals_inv = cap_of(ctx.store, ctx.now, summary, profile)
    hold_doc = ctx.store.get(HOLDINGS)
    st = ctx.store.get(STATE) or {}
    debt = inputs.card_debt(summary) if summary else 0.0
    key = {"month": month, "plan": plan and round(plan["investAed"]), "cap": None if cap is None else round(cap), "src": cap_src,
           "goals": None if goals_inv is None else round(goals_inv), "debt": debt > 0, "mix": target_mix(profile)[1],
           "hold": hold_doc}
    h = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    fetched = parse_iso(st.get("fetched"))
    stale = fetched is None or ctx.now - fetched >= timedelta(hours=PRICE_EVERY_H) or st.get("month") != month
    if not stale and st.get("hash") == h and ctx.store.get(OUT):
        ctx.log("same")
        return {"code": "same"}
    ok = bad = 0
    wants = bool(plan) and (debt <= 0 or goals_inv) or hold_doc is not None
    if wants and (stale or any(t not in (st.get("prices") or {}) for _r, t, _n, _w in FUNDS)):
        ok, bad = refresh_prices(ctx, st, [t for _r, t, _n, _w in FUNDS])
    doc = build(ctx.now, month, plan, summary, profile, cap, cap_src, goals_inv, st.get("prices") or {}, hold_doc)
    st.update(hash=h, month=month)
    ctx.store.put(STATE, st)
    ctx.store.put(OUT, doc)
    code = doc["needs"] and "needs_" + LOG_NEEDS.get(doc["needs"], doc["needs"]) or "ok"
    ctx.log(code, buys=len(doc["buys"]), priced=ok, failed=bad, held=int(doc["holdingsSeen"]))
    return {"code": code}


register(Agent("invest", every=60, budget=90, order=64, run=run, doc=__doc__))
