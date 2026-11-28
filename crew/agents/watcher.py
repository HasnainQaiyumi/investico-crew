"""Watcher: keeps the summary fresh and says the few things that cannot wait.

1. When MONEY_SUMMARY_URL (https) and MONEY_AGENT_TOKEN (32+ characters) are set, it first reads a fresh summary itself (Bearer
   token, 20 s) and saves it to money/summary.json only when its `asOf` is newer than the kept one: the same file, same shape,
   that the Knowledge app keeps, so nothing there breaks.
2. Checks, each posted once (the id names the kind, the day and the card's position, never its name):
   * a card due within 2 days that still owes and was not marked paid in full: urgent (kind 'due', as in the Knowledge app). The
     line says the last statement was not paid in full only when the tracker says so (paidInFull false); with no flag it just
     asks for a full payment. It names the due date (never 'tomorrow', which would go stale) and expires at the end of that day;
   * a card using more than 80% of its limit: watch (kind 'utilisation', once a week);
   * the bank data looks behind (the tracker's freshness says 3+ days since the newest spend or 3+ quiet days, or, without it,
     3+ quiet days after 30 busy ones): note (kind 'data').
   Unusual days are posted by the habits agent alone, so one analysis is never counted as two agreeing agents.
The fetch refuses redirects (the token must never follow one to another host or to plain http) and reads at most 2 MB.
`fresh` in crew/watcher/latest.json: the kept summary's asOf is at most 6 hours old.
"""
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

from .. import inputs
from ..runtime import Agent, register
from ..store import NO_CHANGE
from ..util import aed, iso, num, parse_day, parse_iso, today_of

OUT = "crew/watcher/latest.json"
DUE_DAYS, UTIL_CUT, FRESH_H = 2, 0.80, 6
STALE_DAYS, stale = inputs.STALE_DAYS, inputs.stale       # the freshness gate lives in inputs (habits uses it too)
MAX_BYTES = 2_000_000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: urllib would otherwise copy the Authorization header to wherever it points, http included."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)


_OPENER = urllib.request.build_opener(NoRedirect)


def fetch_summary(url, token, timeout=20, opener=None):
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token, "User-Agent": "crew-watcher",
                                               "Accept": "application/json"})
    with (opener or _OPENER).open(req, timeout=timeout) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "json" not in ctype:
            raise ValueError("not json")
        body = r.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError("too large")
    obj = json.loads(body.decode())
    if not isinstance(obj, dict) or not ("averages" in obj or "days" in obj):
        raise ValueError("not a summary")
    return obj


def newer(new, old):
    a, b = parse_iso((new or {}).get("asOf")), parse_iso((old or {}).get("asOf"))
    return a is not None and (b is None or a > b)


def checks(summary, today, now):
    """Pure: the board items this summary calls for."""
    items = []
    cards = [c for c in summary.get("cards") or [] if isinstance(c, dict)]
    for i, c in enumerate(cards):
        owed = num(c.get("owedAed"))
        due = parse_day(c.get("dueDate"))
        name = str(c.get("name") or "A card")[:40]
        if owed > 0 and due and 0 <= (due - today).days <= DUE_DAYS and c.get("paidInFull") is not True:
            unpaid = c.get("paidInFull") is False
            cost = c.get("cost12mAed")
            line = "%s: %s is due on %s" % (name, aed(owed), due.isoformat()) + (
                ", and the last statement was not paid in full, so interest is running." if unpaid else
                ". Pay it in full to keep it free.")
            items.append({"id": "due-%s-%d" % (due.isoformat(), i), "at": iso(now), "level": "urgent", "kind": "due",
                          "line": line, "aedYear": round(num(cost)) if cost is not None else None,
                          "ttlH": until_end_of(due, now)})
        limit = num(c.get("limitAed"))
        if limit > 0 and owed / limit > UTIL_CUT:
            wk = "%d-W%02d" % today.isocalendar()[:2]
            items.append({"id": "util-%s-%d" % (wk, i), "at": iso(now), "level": "watch", "kind": "utilisation",
                          "line": "%s is using %d%% of its limit (%s of %s); a nearly full card leaves little room for an emergency." % (
                              name, round(owed / limit * 100), aed(owed), aed(limit)),
                          "aedYear": None, "ttlH": 168})
    is_stale, n = stale(summary)
    if is_stale:
        items.append({"id": "data-%s" % today.isoformat(), "at": iso(now), "level": "note", "kind": "data",
                      "line": "Your newest spending is %d days old: the latest bank emails or texts may not have arrived yet." % n,
                      "aedYear": None, "ttlH": 30})
    return items


def until_end_of(day, now):
    """Hours from now to the end of `day` (UTC; Dubai's day ends 4 hours earlier, so it never outlives the due date by more), at
    least 1."""
    end = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(days=1)
    return max(1.0, round((end - now).total_seconds() / 3600, 2))


def run(ctx):
    url, tok = os.environ.get("MONEY_SUMMARY_URL", "").strip(), os.environ.get("MONEY_AGENT_TOKEN", "").strip()
    fetched = 0
    if url.startswith("https://") and len(tok) >= 32:
        try:
            new = fetch_summary(url, tok, timeout=min(20, max(3, ctx.time_left() - 5)))
            box = {"saved": 0}

            def keep_newer(old):           # compared inside the compare-and-swap: the app may save a newer read meanwhile
                if not newer(new, old):
                    return NO_CHANGE
                box["saved"] = 1
                return new
            ctx.store.update(inputs.SUMMARY, keep_newer)
            fetched = box["saved"]
        except Exception as e:  # noqa: BLE001 (the kept summary is used; only the error's type is logged)
            ctx.log("fetch_failed:" + type(e).__name__[:24])
    summary, _profile, _latest = inputs.load(ctx.store)
    if not summary:
        ctx.store.put(OUT, {"at": iso(ctx.now), "summaryAt": None, "fresh": False, "new": []})
        ctx.log("no_summary", fetched=fetched)
        return {"code": "no_summary"}
    at = parse_iso(summary.get("asOf"))
    items = checks(summary, today_of(summary, ctx.now), ctx.now)
    for it in items:
        ctx.post(it)
    ctx.store.put(OUT, {"at": iso(ctx.now), "summaryAt": iso(at) if at else None,
                        "fresh": bool(at and ctx.now - at <= timedelta(hours=FRESH_H)), "new": list(ctx.posted)})
    ctx.log("ok", fetched=fetched, checked=len(items), posted=len(ctx.posted))
    return {"code": "ok"}


register(Agent("watcher", every=60, budget=40, order=10, run=run, doc=__doc__))
