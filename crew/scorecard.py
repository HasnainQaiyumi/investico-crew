"""Scorecards: an agent keeps what it predicted, with the time, and later scores it against what history recorded.

Each agent that predicts keeps crew/<agent>/scores.json:

    {predictions: [{key, at, made, ...}],     # waiting for the outcome (newest MAX_PENDING)
     scored:      [{key, at, made, ..., hit, ...}],   # outcome known (newest MAX_SCORED)
     scorecard:   {agent, n, hits, line, at}}

A prediction is recorded once per key (a pay day, a month, an unusual day) and never edited by hindsight: only a rule the agent
states (the forecast keeps its first copy made on or after day 8 of the month) may replace a pending one before its outcome is
known. `settle` asks the agent for each pending prediction's outcome: None (not known yet), DROP (it can never be scored: the data
it needs never arrived; dropped, not counted) or a dict merged into the prediction (it must hold `hit`). The coach collects every
agent's scorecard into crew/coach/latest.json. Lines are plain sentences stored for the app, never printed.
"""
from .util import iso

PATH = "crew/%s/scores.json"
AGENTS = ("runway", "forecast", "habits", "strategist")
MAX_PENDING, MAX_SCORED = 60, 60
DROP = "drop"


def load(store, agent):
    d = store.get(PATH % agent)
    if not isinstance(d, dict):
        d = {}
    return {"predictions": [p for p in d.get("predictions") or [] if isinstance(p, dict) and p.get("key")],
            "scored": [p for p in d.get("scored") or [] if isinstance(p, dict) and p.get("key")],
            "scorecard": d.get("scorecard") if isinstance(d.get("scorecard"), dict) else None,
            **({"extra": d["extra"]} if isinstance(d.get("extra"), dict) else {})}


def record(doc, pred, replace=None):
    """Add `pred` (it has `key`) unless that key is already pending or scored. `replace(old, new)` -> True swaps a pending one.
    Returns True when the prediction was kept."""
    key = pred["key"]
    if any(p["key"] == key for p in doc["scored"]):
        return False
    for i, p in enumerate(doc["predictions"]):
        if p["key"] == key:
            if replace and replace(p, pred):
                doc["predictions"][i] = pred
                return True
            return False
    doc["predictions"] = (doc["predictions"] + [pred])[-MAX_PENDING:]
    return True


def settle(doc, outcome):
    """Score every pending prediction whose outcome is known. Returns (scored now, dropped now)."""
    keep, done, dropped = [], 0, 0
    for p in doc["predictions"]:
        r = outcome(p)
        if r is None:
            keep.append(p)
        elif r == DROP:
            dropped += 1
        else:
            doc["scored"].append(dict(p, **r))
            done += 1
    doc["predictions"] = keep
    doc["scored"] = doc["scored"][-MAX_SCORED:]
    return done, dropped


def card(agent, doc, line, now):
    """The scorecard {agent, n, hits, line, at} over the scored predictions; `line(scored, n, hits)` words it."""
    sc = doc["scored"]
    n, hits = len(sc), sum(1 for p in sc if p.get("hit") is True)
    doc["scorecard"] = {"agent": agent, "n": n, "hits": hits, "line": line(sc, n, hits), "at": iso(now)}
    return doc["scorecard"]


def save(store, agent, doc):
    store.put(PATH % agent, doc)


def collect(store):
    """Every agent's scorecard, in AGENTS order (only the ones that exist), in the contract's shape."""
    out = []
    for a in AGENTS:
        sc = load(store, a).get("scorecard")
        if sc and isinstance(sc.get("line"), str):
            out.append({"agent": a, "n": int(sc.get("n") or 0), "hits": int(sc.get("hits") or 0), "line": sc["line"],
                        "at": sc.get("at")})
    return out
