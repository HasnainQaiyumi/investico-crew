"""History: a growing memory of his settled days, so every other agent can look back up to 3 years, not just the summary's window.

crew/history/daily.json = {since, days: [{day, spendAed, deliveryAed, eveningAed, count}]}. Each run merges the summary's days:
* only settled days: never today or the SETTLE_DAYS (2) days before it, which bank emails may still be filling in;
* while the bank data looks behind (inputs.stale), the trailing quiet days are left out (the tracker fills a day it has not heard
  about yet with zeros);
* a day already kept is replaced only when the summary's value differs (banks add late items), so a quiet re-read writes nothing;
* days older than 3 years (MAX_DAYS) are dropped.
Every agent reads the longer series through crew.series (history plus the summary's own days on top).
"""
from datetime import timedelta

from .. import inputs, series
from ..runtime import Agent, register
from ..util import today_of

OUT = series.HISTORY
MAX_DAYS = 3 * 365 + 1


def merge(hist, summary, today):
    """Pure: (new document, added, replaced, dropped)."""
    rows = {}
    for d in (hist or {}).get("days") or []:
        r = series.clean_row(d)
        if r:
            rows[r["day"]] = r
    incoming = sorted((r for r in (series.clean_row(d) for d in summary.get("days") or []) if r), key=lambda r: r["day"])
    behind, quiet = inputs.stale(summary)
    if behind and quiet > 0:
        incoming = incoming[:-quiet] if quiet < len(incoming) else []
    incoming = series.settled(incoming, today)
    added = replaced = 0
    for r in incoming:
        old = rows.get(r["day"])
        if old is None:
            added += 1
        elif old != r:
            replaced += 1
        else:
            continue
        rows[r["day"]] = r
    floor = (today - timedelta(days=MAX_DAYS)).isoformat()
    keep = [rows[k] for k in sorted(rows) if k >= floor]
    dropped = len(rows) - len(keep)
    return {"since": keep[0]["day"] if keep else None, "days": keep}, added, replaced, dropped


def run(ctx):
    summary, _profile, _latest = inputs.load(ctx.store)
    if not summary:
        ctx.log("no_summary")
        return {"code": "no_summary"}
    old = ctx.store.get(OUT)
    doc, added, replaced, dropped = merge(old if isinstance(old, dict) else None, summary, today_of(summary, ctx.now))
    if added or replaced or dropped or not isinstance(old, dict):
        ctx.store.put(OUT, doc)
    ctx.log("ok", days=len(doc["days"]), added=added, replaced=replaced, dropped=dropped)
    return {"code": "ok"}


register(Agent("history", every=60, budget=30, order=2, run=run, doc=__doc__))
