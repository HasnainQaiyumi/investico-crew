"""The longer daily series every agent prefers over the summary's own window.

crew/history/daily.json (kept by the history agent: settled days, up to 3 years) merged with the summary's `days` (newer, and the
only source for the last few days, which bank emails may still be filling in). On a day both have, the summary wins. A row:
{day, spendAed, deliveryAed, eveningAed, count}.
"""
from datetime import timedelta

from .util import num, parse_day

HISTORY = "crew/history/daily.json"
FIELDS = ("spendAed", "deliveryAed", "eveningAed")
SETTLE_DAYS = 2           # today and the 2 days before it are not settled yet (the habits agent's rule too)


def clean_row(d):
    """One day in the history's shape, or None when it has no real date."""
    if not isinstance(d, dict):
        return None
    day = parse_day(d.get("day"))
    if not day:
        return None
    row = {"day": day.isoformat()}
    for f in FIELDS:
        row[f] = round(max(0.0, num(d.get(f))), 2)
    row["count"] = max(0, int(num(d.get("count"))))
    return row


def merged(history, summary):
    """History days, then the summary's days on top, sorted by day."""
    by = {}
    for d in (history or {}).get("days") or []:
        r = clean_row(d)
        if r:
            by[r["day"]] = r
    for d in (summary or {}).get("days") or []:
        r = clean_row(d)
        if r:
            by[r["day"]] = r
    return [by[k] for k in sorted(by)]


def days(store, summary=None):
    h = store.get(HISTORY)
    return merged(h if isinstance(h, dict) else None, summary)


def settled(rows, today, lag=SETTLE_DAYS):
    """Only the days before today - lag (SETTLE_DAYS by default)."""
    cut = (today - timedelta(days=lag)).isoformat()
    return [r for r in rows if r["day"] < cut]


def lag_of(summary):
    """How many of the latest days are not known yet: SETTLE_DAYS, or the trailing quiet days while the bank data looks behind
    (inputs.stale), so a gap in the data is never read as a day of no spending."""
    from . import inputs
    behind, quiet = inputs.stale(summary or {})
    return max(SETTLE_DAYS, quiet if behind else 0)


def monthly_totals(rows, today):
    """{YYYY-MM: total spend} for complete calendar months before today's month (every day of the month present)."""
    import calendar
    by, n = {}, {}
    for r in rows:
        m = r["day"][:7]
        by[m] = by.get(m, 0.0) + r["spendAed"]
        n[m] = n.get(m, 0) + 1
    out = {}
    for m, tot in by.items():
        y, mo = int(m[:4]), int(m[5:7])
        if m < today.isoformat()[:7] and n[m] == calendar.monthrange(y, mo)[1]:
            out[m] = tot
    return out


MIN_MONTHS = 6


def spend_ratios(rows, today, summary=None):
    """His own month-to-month spending pattern, as ratios to his average month (they average exactly 1), so a simulation can draw a
    month's spending as (average) x (one of these). From complete months of the daily series when there are MIN_MONTHS of them, else
    from the summary's monthly flows (outAed), else None (every month is the average). Rounded to 3 decimals.
    Returns (ratios or None, source: 'days' | 'flows' | None)."""
    vals, src = [v for _m, v in sorted(monthly_totals(rows, today).items())], "days"
    if len(vals) < MIN_MONTHS:
        vals = [num(f.get("outAed")) for f in (summary or {}).get("flows") or [] if isinstance(f, dict) and num(f.get("outAed")) > 0]
        src = "flows"
    if len(vals) < MIN_MONTHS:
        return None, None
    mean = sum(vals) / len(vals)
    if mean <= 0:
        return None, None
    rs = [round(v / mean, 3) for v in vals]
    return (rs, src) if max(rs) - min(rs) > 1e-9 else (None, None)
