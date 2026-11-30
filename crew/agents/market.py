"""Market: real monthly returns after inflation, refreshed once a week from free sources with no key, for the simulations.

crew/market/returns.json = {at, source, months: [{m, stocks, bonds, cash, infl}], from, to}, every return real (after US inflation):
    real = (1 + nominal) / (1 + inflation) - 1.
Sources (all keyless, read with urllib, 20 s each, a plain User-Agent):
* stocks: Yahoo's chart API, monthly, adjusted close (dividends reinvested) of VFINX, Vanguard's S&P 500 index fund (from 1985);
* bonds: the same for VBMFX, Vanguard's total US bond market index fund (from late 1986);
* cash: ^IRX, the 13-week US Treasury bill yield, a month earning a twelfth of the yield at the end of the month before; when
  ^IRX fails, BIL (a 1-3 month T-bill fund, from 2007, a shorter window);
* inflation: US CPI (CPIAUCSL) from FRED's keyless CSV.
Yahoo gives quarterly rows for range=max, so the request names the whole span (period1=0) to get monthly rows. The month still
running is left out. The window is the longest run of consecutive months that every source has and whose values are plausible
(stocks within +-35% a month, bonds +-12%, cash -0.5% to +2%, inflation +-3%); fewer than 10 years is refused.
If any download or check fails, the last copy is kept and the agent asks again in 6 hours instead of a week. Without any copy the
simulations fall back to their stated lognormal assumption (5% a year after inflation, 15% swings) and say so. Logs: counts and
codes only (the figures are public market data, but the rule is the same everywhere).
"""
import csv
import os
import io
import json
import time
import urllib.request
from datetime import datetime, timezone

from ..runtime import Agent, register
from ..util import iso

OUT = "crew/market/returns.json"
UA = "Mozilla/5.0 (compatible; crew-market/1.0)"
TIMEOUT, MAX_BYTES = 20, 4_000_000
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=1mo&period1=0&period2=%d&events=div%%2Csplit"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
# FRED times out from GitHub's runners (30 Nov 2026: every run failed, so no market history was ever kept). A copy of the same
# official series (US CPI-U, public data) ships with the code; the live file is used when it answers, else this copy.
CPI_COPY = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "cpi_us.csv")
STOCKS, BONDS, CASH, CASH_FUND = "VFINX", "VBMFX", "^IRX", "BIL"
RANGE = {"stocks": (-0.35, 0.35), "bonds": (-0.12, 0.12), "cash": (-0.005, 0.02), "infl": (-0.03, 0.03)}
MIN_MONTHS = 120
RETRY_MIN = 360


class MarketError(Exception):
    pass


def fetch(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise MarketError("too large")
    return body


def month_of(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m")


def prev_month(m):
    y, mo = int(m[:4]), int(m[5:7])
    return "%04d-%02d" % ((y, mo - 1) if mo > 1 else (y - 1, 12))


def yahoo_levels(body, adjusted=True):
    """{YYYY-MM: level} from a Yahoo chart answer (the last row of each month), refusing anything that is not monthly."""
    try:
        res = json.loads(body)["chart"]["result"][0]
        if (res.get("meta") or {}).get("dataGranularity") not in (None, "1mo"):
            raise MarketError("not monthly")
        ts = res["timestamp"]
        ind = res["indicators"]
        vals = (ind.get("adjclose") or [{}])[0].get("adjclose") if adjusted else None
        vals = vals or ind["quote"][0]["close"]
    except (KeyError, IndexError, TypeError, ValueError):
        raise MarketError("bad chart")
    out = {}
    for t, v in zip(ts, vals):
        if isinstance(v, (int, float)) and v == v and v > 0:
            out[month_of(t)] = float(v)
    if len(out) < 24:
        raise MarketError("too short")
    return out


def cpi_levels(body):
    """{YYYY-MM: CPI} from FRED's CSV (its first column is the date, the second the value; '.' means missing)."""
    out = {}
    rows = csv.reader(io.StringIO(body.decode("utf-8", "replace")))
    for row in rows:
        if len(row) < 2:
            continue
        try:
            v = float(row[1])
        except ValueError:
            continue
        if len(row[0]) >= 7 and row[0][4] == "-" and v > 0:
            out[row[0][:7]] = v
    if len(out) < 24:
        raise MarketError("bad cpi")
    return out


def changes(levels):
    """{month: level / level of the month before - 1}, only where the month before is there."""
    return {m: v / levels[prev_month(m)] - 1 for m, v in levels.items() if prev_month(m) in levels}


def bill_returns(yields):
    """A month earns a twelfth of the T-bill yield (in percent a year) at the end of the month before."""
    return {m: yields[prev_month(m)] / 100 / 12 for m in yields if prev_month(m) in yields}


def build(stocks, bonds, cash, infl, before):
    """Pure: the rows of the longest window of consecutive, plausible months before month `before` that all four series have."""
    months = sorted(m for m in stocks if m < before and m in bonds and m in cash and m in infl)
    best, cur = [], []
    for m in months:
        row = {"stocks": stocks[m], "bonds": bonds[m], "cash": cash[m], "infl": infl[m]}
        ok = all(RANGE[k][0] <= v <= RANGE[k][1] for k, v in row.items())
        if not ok or (cur and prev_month(m) != cur[-1]["m"]):
            if len(cur) >= len(best):
                best = cur
            cur = []
        if ok:
            cur.append(dict(row, m=m))
    if len(cur) >= len(best):
        best = cur
    out = []
    for r in best:
        i = 1 + r["infl"]
        out.append({"m": r["m"], "stocks": round((1 + r["stocks"]) / i - 1, 6), "bonds": round((1 + r["bonds"]) / i - 1, 6),
                    "cash": round((1 + r["cash"]) / i - 1, 6), "infl": round(r["infl"], 6)})
    return out


def gather(now, get=None, time_left=None):
    """Download and check everything. Returns (rows, sources) or raises. With `time_left` (a function giving the seconds left),
    each download waits at most what is left, minus a moment, and none starts with under 3 seconds."""
    raw = get or fetch

    def get(url):
        if time_left is None:
            return raw(url)
        left = time_left() - 1
        if left < 3:
            raise MarketError("no time")
        return raw(url, timeout=min(TIMEOUT, left))
    end = int(time.time()) + 86400
    stocks = changes(yahoo_levels(get(YAHOO % (STOCKS, end))))
    bonds = changes(yahoo_levels(get(YAHOO % (BONDS, end))))
    try:
        cash, cash_src = bill_returns(yahoo_levels(get(YAHOO % ("%5EIRX", end)), adjusted=False)), "Yahoo ^IRX (13-week T-bill yield / 12)"
    except Exception:  # noqa: BLE001 (the shorter T-bill fund instead)
        cash, cash_src = changes(yahoo_levels(get(YAHOO % (CASH_FUND, end)))), "Yahoo BIL (adjusted close, 1-3 month T-bills)"
    try:
        infl, cpi_src = changes(cpi_levels(get(FRED))), "FRED CPIAUCSL (US consumer prices)"
    except Exception:  # noqa: BLE001 (FRED often refuses cloud runners: the copy that ships with the code)
        with open(CPI_COPY, "rb") as fh:
            levels = cpi_levels(fh.read())
        infl, cpi_src = changes(levels), "FRED CPIAUCSL (US consumer prices), stored copy to %s" % max(levels)
    rows = build(stocks, bonds, cash, infl, now.strftime("%Y-%m"))
    if len(rows) < MIN_MONTHS:
        raise MarketError("short window")
    src = ["Yahoo VFINX (adjusted close, S&P 500 index fund)", "Yahoo VBMFX (adjusted close, total US bond index fund)", cash_src, cpi_src]
    return rows, src


def run(ctx):
    try:
        rows, src = gather(ctx.now, time_left=ctx.time_left)
    except Exception as e:  # noqa: BLE001 (the last copy stays; only the error's type is logged)
        kept = ctx.store.get(OUT)
        n = len((kept or {}).get("months") or []) if isinstance(kept, dict) else 0
        ctx.log("fetch_failed:" + type(e).__name__[:24], kept=n)
        return {"code": "fetch_failed", "next_in": RETRY_MIN}
    ctx.store.put(OUT, {"at": iso(ctx.now), "source": src, "months": rows, "from": rows[0]["m"], "to": rows[-1]["m"]})
    ctx.log("ok", months=len(rows))
    return {"code": "ok"}


register(Agent("market", every=10080, budget=120, order=4, run=run, doc=__doc__))
