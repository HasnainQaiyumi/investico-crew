"""Conductor: turns everything the crew (and the Knowledge app's money agent) noticed into one focus and up to three next steps.

Sources: the live board items (each from an agent) and money/latest.json `triage` (source 'knowledge'), the latter only while
its `made` is at most TRIAGE_MAX_H (12) hours old: older lines (its own 'due tomorrow' among them) may no longer be true, so they
are left out and the plan says so in `skipped`. Items are grouped by `kind` and ranked the way the app triages: by level first
(urgent, watch, note), and only within a level by

    log10(10 + money at stake a year)  x  (1 + 0.5 x (agree - 1))

using the highest level and the largest yearly figure in the group. `agree` counts independent evidence: the watcher's 'due' and
'data' items apply the app's own rules to the same summary, so next to the app's item of that kind they are not a second voice.
'ok' items never become a focus. The plan (crew/plan.json) is what keeps the crew aligned: every agent gets it as ctx.plan,
and the board skips a non-urgent post of the focus's kind while one is already live.
"""
import math

from .. import board as board_mod
from .. import inputs
from ..runtime import PLAN, Agent, register
from ..util import aed, iso, parse_iso, timedelta

WEIGHT = board_mod.LEVELS
TRIAGE_MAX_H = 12
MIRRORS = {"due": {"watcher"}, "data": {"watcher"}}     # kind -> crew agents that apply the app's own rule for that kind


def triage_of(latest, now):
    """(the app's triage, or None, and why it was left out: None | 'old' | 'undated')."""
    if not isinstance(latest, dict) or not latest.get("triage"):
        return None, None
    made = parse_iso(latest.get("made"))
    if made is None:
        return None, "undated"
    if now - made > timedelta(hours=TRIAGE_MAX_H):
        return None, "old"
    return latest["triage"], None


def signals(board_items, triage):
    out = []
    for i in board_items:
        out.append({"kind": i.get("kind"), "level": i.get("level"), "line": i.get("line"), "aedYear": i.get("aedYear"),
                    "source": i.get("agent")})
    for t in triage or []:
        if isinstance(t, dict) and t.get("kind") and t.get("level") in WEIGHT and isinstance(t.get("line"), str):
            out.append({"kind": t["kind"], "level": t["level"], "line": t["line"], "aedYear": t.get("aedYear"), "source": "knowledge"})
    return out


def _money(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and x > 0 else 0.0


def rank(sigs):
    """Pure: [{kind, score, agree, level, aedYear, line, agent, sources}] best first, 'ok' left out."""
    groups = {}
    for s in sigs:
        if WEIGHT.get(s.get("level"), 0) <= 0 or not s.get("kind"):
            continue
        groups.setdefault(s["kind"], []).append(s)
    out = []
    for kind, g in groups.items():
        sources = sorted({s["source"] for s in g if s.get("source")})
        voices = set(sources) - (MIRRORS.get(kind, set()) if "knowledge" in sources else set())
        agree = max(1, len(voices))
        w = max(WEIGHT[s["level"]] for s in g)
        money = max(_money(s.get("aedYear")) for s in g)
        best = max(g, key=lambda s: (WEIGHT[s["level"]], _money(s.get("aedYear")), s.get("source") == "knowledge"))
        score = math.log10(10 + money) * (1 + 0.5 * (agree - 1))
        out.append({"kind": kind, "score": round(score, 4), "agree": agree, "level": best["level"], "aedYear": money or None,
                    "line": best["line"], "agent": best["source"], "sources": sources})
    out.sort(key=lambda r: (-WEIGHT[r["level"]], -r["score"], r["kind"]))     # level first, as the app triages; score within it
    return out


def why(r):
    bits = ["%d agents agree" % r["agree"] if r["agree"] > 1 else "1 agent flagged it"]
    if r.get("aedYear"):
        bits.append("costs about %s a year" % aed(r["aedYear"]))
    return "; ".join(bits)


def make_plan(ranked, now, skipped=None):
    skip = ["knowledge:" + skipped] if skipped else []
    if not ranked:
        return {"at": iso(now), "focus": {"kind": "calm", "line": "Nothing needs you right now.", "why": "No agent flagged anything."},
                "next": [], "agree": 0, "sources": [], "skipped": skip}
    top = ranked[0]
    return {"at": iso(now), "focus": {"kind": top["kind"], "line": top["line"], "why": why(top)},
            "next": [{"kind": r["kind"], "line": r["line"], "agent": r["agent"]} for r in ranked[1:4]],
            "agree": top["agree"], "sources": sorted({s for r in ranked for s in r["sources"]}), "skipped": skip}


def run(ctx):
    board_mod.prune(ctx.store, ctx.now)
    items = board_mod.live(ctx.store.get(board_mod.BOARD), ctx.now)
    triage, skipped = triage_of(ctx.store.get(inputs.LATEST), ctx.now)
    ranked = rank(signals(items, triage))
    plan = make_plan(ranked, ctx.now, skipped)
    ctx.store.put(PLAN, plan)
    ctx.log("ok", signals=len(items), kinds=len(ranked), agree=plan["agree"], next=len(plan["next"]))
    return {"code": "ok"}


register(Agent("conductor", every=30, budget=30, order=80, run=run, doc=__doc__))
