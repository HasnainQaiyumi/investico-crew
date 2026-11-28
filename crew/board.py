"""The shared notice board (crew/board.json): what each agent noticed, newest first.

An item: {id, agent, at, level, kind, line, aedYear, ttlH}. At most 100 items are kept and an item disappears once `at + ttlH` has
passed. An id is posted once: ids already seen (crew/seen.json, newest 500) are never posted again, so a card due on a given day
or an unusual day is said once even after its item expired. Lines are plain sentences about the owner's own totals; they are stored,
never printed.
"""
import re

from .store import NO_CHANGE
from .util import iso, parse_iso, timedelta

BOARD = "crew/board.json"
SEEN = "crew/seen.json"
LEVELS = {"urgent": 3, "watch": 2, "note": 1, "ok": 0}
MAX_ITEMS, MAX_SEEN = 100, 500
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


def expired(item, now):
    at = parse_iso(item.get("at"))
    try:
        ttl = float(item.get("ttlH"))
    except (TypeError, ValueError):
        return True
    return at is None or at + timedelta(hours=ttl) <= now


def live(board, now):
    return [i for i in (board or {}).get("items") or [] if isinstance(i, dict) and not expired(i, now)]


def clean_item(item, agent, now):
    """A board item in the contract's shape, or None when it is not one."""
    if not isinstance(item, dict) or not _ID.match(str(item.get("id") or "")):
        return None
    level = item.get("level")
    line = item.get("line")
    kind = str(item.get("kind") or "")
    if level not in LEVELS or not isinstance(line, str) or not line.strip() or not re.match(r"^[a-z0-9_]{1,32}$", kind):
        return None
    a = item.get("aedYear")
    a = round(float(a)) if isinstance(a, (int, float)) and not isinstance(a, bool) and a == a else None
    try:
        ttl = max(1.0, min(24 * 30.0, float(item.get("ttlH", 48))))
    except (TypeError, ValueError):
        ttl = 48.0
    return {"id": item["id"], "agent": agent, "at": item.get("at") or iso(now), "level": level, "kind": kind,
            "line": line.strip()[:300], "aedYear": a, "ttlH": ttl}


def post(store, item, agent, now, plan=None):
    """Put one item on the board. Returns 'posted', 'seen' (this id was posted before), 'focus' (the plan's focus already has a live
    item of this kind: skipped so the board does not repeat it) or 'bad'."""
    it = clean_item(item, agent, now)
    if not it:
        return "bad"
    seen = store.get(SEEN) or {}
    if it["id"] in (seen.get("ids") or []):
        return "seen"
    focus = ((plan or {}).get("focus") or {}).get("kind")
    box = {"r": "posted"}

    def fn(board):
        items = live(board, now)
        if any(i.get("id") == it["id"] for i in items):
            box["r"] = "seen"
            return NO_CHANGE
        if focus and it["kind"] == focus and it["level"] != "urgent" and any(i.get("kind") == focus for i in items):
            box["r"] = "focus"
            return NO_CHANGE
        items = sorted([it] + items, key=lambda i: i.get("at") or "", reverse=True)[:MAX_ITEMS]
        return {"items": items}
    store.update(BOARD, fn, {"items": []})
    if box["r"] == "posted":
        store.update(SEEN, lambda s: {"ids": ([it["id"]] + [x for x in (s or {}).get("ids") or [] if x != it["id"]])[:MAX_SEEN]},
                     {"ids": []})
    return box["r"]


def prune(store, now):
    """Drop expired items (the conductor does this on each run)."""
    def fn(board):
        items = (board or {}).get("items") or []
        keep = live(board, now)
        return NO_CHANGE if len(keep) == len(items) else {"items": keep}
    store.update(BOARD, fn, {"items": []})
