"""Watcher: keeps the summary fresh and says the few things that cannot wait.

1. When MONEY_SUMMARY_URL (https) and MONEY_AGENT_TOKEN (32+ characters) are set, it first reads a fresh summary itself (Bearer
   token, 20 s) and saves it to money/summary.json only when its `asOf` is newer than the kept one: the same file, same shape,
   that the Knowledge app keeps, so nothing there breaks.
2. Checks, each posted once (the id names the kind, the day and the card's position, never its name):
   * a card due within 2 days that still owes and was not paid in full: urgent (kind 'due', as in the Knowledge app);
   * a card using more than 80% of its limit: watch (kind 'utilisation', once a week);
   * the bank data looks behind (the tracker's freshness says 3+ days since the newest spend or 3+ quiet days, or, without it,
     3+ quiet days after 30 busy ones): note (kind 'data');
   * the habits agent's unusual days (the same ids as the habits agent, so each is said once).
`fresh` in crew/watcher/latest.json: the kept summary's asOf is at most 6 hours old.
"""
import json
import os
import urllib.request
from datetime import timedelta

from .. import inputs
from ..runtime import Agent, register
from ..util import aed, iso, num, parse_day, parse_iso, today_of
from .habits import OUT as HABITS_OUT, Z_CUT, item_for as anomaly_item

OUT = "crew/watcher/latest.json"
DUE_DAYS, UTIL_CUT, STALE_DAYS, FRESH_H = 2, 0.80, 3, 6


def fetch_summary(url, token, timeout=20):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token, "User-Agent": "crew-watcher",
                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode())
    if not isinstance(obj, dict) or not ("averages" in obj or "days" in obj):
        raise ValueError("not a summary")
    return obj


def newer(new, old):
    a, b = parse_iso((new or {}).get("asOf")), parse_iso((old or {}).get("asOf"))
    return a is not None and (b is None or a > b)


def stale(summary):
    """The freshness gate of the Knowledge app: True when the bank data is probably behind."""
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


def checks(summary, habits, today, now):
    """Pure: the board items this summary (and the habits agent's file) call for."""
    items = []
    cards = [c for c in summary.get("cards") or [] if isinstance(c, dict)]
    for i, c in enumerate(cards):
        owed = num(c.get("owedAed"))
        due = parse_day(c.get("dueDate"))
        name = str(c.get("name") or "A card")[:40]
        if owed > 0 and due and 0 <= (due - today).days <= DUE_DAYS and c.get("paidInFull") is not True:
            when = "today" if due == today else "tomorrow" if (due - today).days == 1 else "on " + due.isoformat()
            cost = c.get("cost12mAed")
            items.append({"id": "due-%s-%d" % (due.isoformat(), i), "at": iso(now), "level": "urgent", "kind": "due",
                          "line": "%s: %s is due %s, and the last statement was not paid in full." % (name, aed(owed), when),
                          "aedYear": round(num(cost)) if cost is not None else None, "ttlH": 72})
        limit = num(c.get("limitAed"))
        if limit > 0 and owed / limit > UTIL_CUT:
            wk = "%d-W%02d" % today.isocalendar()[:2]
            items.append({"id": "util-%s-%d" % (wk, i), "at": iso(now), "level": "watch", "kind": "utilisation",
                          "line": "%s is using %d%% of its limit (%s of %s). Above 80%% a card gets expensive to carry." % (
                              name, round(owed / limit * 100), aed(owed), aed(limit)),
                          "aedYear": None, "ttlH": 168})
    is_stale, n = stale(summary)
    if is_stale:
        items.append({"id": "data-%s" % today.isoformat(), "at": iso(now), "level": "note", "kind": "data",
                      "line": "Your newest spending is %d days old: the latest bank emails or texts may not have arrived yet." % n,
                      "aedYear": None, "ttlH": 30})
    for a in (habits or {}).get("anomalies") or []:
        if isinstance(a, dict) and num(a.get("z")) >= Z_CUT and num(a.get("aed")) > 0 and a.get("kind") in ("day", "evening", "delivery"):
            items.append(anomaly_item(a, now))
    return items


def run(ctx):
    url, tok = os.environ.get("MONEY_SUMMARY_URL", "").strip(), os.environ.get("MONEY_AGENT_TOKEN", "").strip()
    fetched = 0
    if url.startswith("https://") and len(tok) >= 32:
        try:
            new = fetch_summary(url, tok, timeout=min(20, max(3, ctx.time_left() - 5)))
            old = ctx.store.get(inputs.SUMMARY)
            if newer(new, old):
                ctx.store.put(inputs.SUMMARY, new)
                fetched = 1
            else:
                fetched = 0
        except Exception as e:  # noqa: BLE001 (the kept summary is used; only the error's type is logged)
            ctx.log("fetch_failed:" + type(e).__name__[:24])
    summary, _profile, _latest = inputs.load(ctx.store)
    if not summary:
        ctx.store.put(OUT, {"at": iso(ctx.now), "summaryAt": None, "fresh": False, "new": []})
        ctx.log("no_summary", fetched=fetched)
        return {"code": "no_summary"}
    at = parse_iso(summary.get("asOf"))
    habits = ctx.store.get(HABITS_OUT)
    items = checks(summary, habits, today_of(summary, ctx.now), ctx.now)
    for it in items:
        ctx.post(it)
    ctx.store.put(OUT, {"at": iso(ctx.now), "summaryAt": iso(at) if at else None,
                        "fresh": bool(at and ctx.now - at <= timedelta(hours=FRESH_H)), "new": list(ctx.posted)})
    ctx.log("ok", fetched=fetched, checked=len(items), posted=len(ctx.posted))
    return {"code": "ok"}


register(Agent("watcher", every=60, budget=40, order=10, run=run, doc=__doc__))
