"""Conductor: turns everything the crew (and the Knowledge app's money agent) noticed into one focus and up to three next steps.

Sources: the live board items (each from an agent) and money/latest.json `triage` (source 'knowledge'). Items are grouped by
`kind`. A kind's score is

    level weight (urgent 3, watch 2, note 1, ok 0)  x  log10(10 + money at stake a year)  x  (1 + 0.5 x (agree - 1))

using the highest level and the largest yearly figure in the group, where `agree` is how many different sources point at that
kind. 'ok' items never become a focus. The plan (crew/plan.json) is what keeps the crew aligned: every agent gets it as ctx.plan,
and the board skips a non-urgent post of the focus's kind while one is already live.
"""
import math

from .. import board as board_mod
from .. import inputs
from ..runtime import PLAN, Agent, register
from ..util import aed, iso

WEIGHT = board_mod.LEVELS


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
        agree = len(sources)
        w = max(WEIGHT[s["level"]] for s in g)
        money = max(_money(s.get("aedYear")) for s in g)
        best = max(g, key=lambda s: (WEIGHT[s["level"]], _money(s.get("aedYear")), s.get("source") == "knowledge"))
        score = w * math.log10(10 + money) * (1 + 0.5 * (agree - 1))
        out.append({"kind": kind, "score": round(score, 4), "agree": agree, "level": best["level"], "aedYear": money or None,
                    "line": best["line"], "agent": best["source"], "sources": sources})
    out.sort(key=lambda r: (-r["score"], r["kind"]))
    return out


def why(r):
    bits = ["%d agents agree" % r["agree"] if r["agree"] > 1 else "1 agent flagged it"]
    if r.get("aedYear"):
        bits.append("costs about %s a year" % aed(r["aedYear"]))
    return "; ".join(bits)


def make_plan(ranked, now):
    if not ranked:
        return {"at": iso(now), "focus": {"kind": "calm", "line": "Nothing needs you right now.", "why": "No agent flagged anything."},
                "next": [], "agree": 0, "sources": []}
    top = ranked[0]
    return {"at": iso(now), "focus": {"kind": top["kind"], "line": top["line"], "why": why(top)},
            "next": [{"kind": r["kind"], "line": r["line"], "agent": r["agent"]} for r in ranked[1:4]],
            "agree": top["agree"], "sources": sorted({s for r in ranked for s in r["sources"]})}


def run(ctx):
    board_mod.prune(ctx.store, ctx.now)
    items = board_mod.live(ctx.store.get(board_mod.BOARD), ctx.now)
    latest = ctx.store.get(inputs.LATEST) or {}
    ranked = rank(signals(items, latest.get("triage") if isinstance(latest, dict) else None))
    plan = make_plan(ranked, ctx.now)
    ctx.store.put(PLAN, plan)
    ctx.log("ok", signals=len(items), kinds=len(ranked), agree=plan["agree"], next=len(plan["next"]))
    return {"code": "ok"}


register(Agent("conductor", every=30, budget=30, order=80, run=run, doc=__doc__))
