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

Three analysts are read from their own files (each only while fresh, FRESH_H): the runway (kind 'runway': a 20% or higher chance
the cash runs out before pay day is watch, 50% or higher urgent), the shifts (kind 'shift': a change in the last SHIFT_DAYS days,
watch when the level went up, note when it went down; money at stake = the extra a day x 365) and the strategist (kind 'order',
level note, its first step). The checker's `flags` join too (kinds 'plan_invest' and 'plan_spend', watch: planned investing that
does not show in his invested total while the cards owe, or a month 25%+ over his spending plan), the same items it posts on the
board. The app's own plan check (triage kind 'plan', or 'myplan' in newer copies; one item for all its rows) is read through its rows (money/latest.json
`plan.rows`): each large row becomes a signal of the checker's kind for it (a spend row 'plan_spend', an invest row 'plan_invest',
with that row's own line), so the two plan checks count as two voices on one finding; without a large row it stays its own kind
('plan_check'). Two more join the scoring: the goals agent's least likely dated goal under its best split (kind 'goal': watch when it is on
time in under half the futures, note under 9 in 10, else ok and left out) and the investing agent's buy list for the month (kind 'invest', note; not while it
waits for the cards to be clear or for a plan). When nothing is urgent, the strategist's first step is the focus and the top item
moves to the next steps: the plan to work optional is the thing to do when nothing is on fire.
"""
import math

from .. import board as board_mod
from .. import inputs
from ..runtime import PLAN, Agent, register
from ..util import aed, iso, parse_day, parse_iso, timedelta

WEIGHT = board_mod.LEVELS
TRIAGE_MAX_H = 12
MIRRORS = {"due": {"watcher"}, "data": {"watcher"}}     # kind -> crew agents that apply the app's own rule for that kind
RUNWAY, SHIFTS, STRATEGIST = "crew/runway/latest.json", "crew/shifts/latest.json", "crew/strategist/latest.json"
CHECKER, GOALS, INVEST = "crew/checker/latest.json", "crew/goals/latest.json", "crew/invest/latest.json"
FRESH_H = {RUNWAY: 6, SHIFTS: 36, STRATEGIST: 12, CHECKER: 18, GOALS: 12, INVEST: 36}
GOAL_WATCH = 0.5                 # a dated goal met on time in under half the futures, even with the best split, is watch
GOAL_OK = 0.9                    # on time in 9 of 10 or more: 'ok', nothing to do (never a focus)
CHECKER_KINDS = ("plan_invest", "plan_spend")
ROW_KIND = {"spend": "plan_spend", "invest": "plan_invest"}     # the app's plan-check rows -> the checker's kinds
KNOWLEDGE_PLAN = ("plan", "myplan")                            # the app's plan-check triage kind (renamed 'myplan' there)
ORDER = "order"                                                 # the strategist's first step (never 'plan': the app uses that)
SHORT_WATCH, SHORT_URGENT, SHIFT_DAYS = 0.2, 0.5, 60
WHAT = {"spend": "daily spending", "delivery": "food delivery", "evening": "evening spending"}


def _fresh(doc, path, now):
    at = parse_iso((doc or {}).get("at")) if isinstance(doc, dict) else None
    return at is not None and now - at <= timedelta(hours=FRESH_H[path])


def analyst_signals(store, now):
    """Signals from the runway, shifts and strategist files (pure apart from reading the store)."""
    out = []
    rw = store.get(RUNWAY)
    if _fresh(rw, RUNWAY, now) and not rw.get("needs") and isinstance(rw.get("pShort"), (int, float)) and rw["pShort"] >= SHORT_WATCH:
        p = rw["pShort"]
        out.append({"kind": "runway", "level": "urgent" if p >= SHORT_URGENT else "watch", "aedYear": None, "source": "runway",
                    "line": "In about %d of 10 simulated futures your cash runs out before pay day (%s), from your own spending days."
                            % (max(1, round(p * 10)), rw.get("payday"))})
    sh = store.get(SHIFTS)
    if _fresh(sh, SHIFTS, now):
        for s in sh.get("series") or []:
            d = parse_day(s.get("day")) if isinstance(s, dict) else None
            if not d or (now.date() - d).days > SHIFT_DAYS or s.get("name") not in WHAT:
                continue
            b, a = float(s.get("before") or 0), float(s.get("after") or 0)
            up = a > b
            out.append({"kind": "shift", "level": "watch" if up else "note", "aedYear": round((a - b) * 365) if up else None,
                        "source": "shifts", "line": "Your %s changed around %s: from about %s to about %s a day." % (
                            WHAT[s["name"]], d.isoformat(), aed(b), aed(a))})
    ck = store.get(CHECKER)
    if _fresh(ck, CHECKER, now):
        for f in ck.get("flags") or []:
            if isinstance(f, dict) and f.get("kind") in CHECKER_KINDS and f.get("level") in WEIGHT and isinstance(f.get("line"), str):
                out.append({"kind": f["kind"], "level": f["level"], "aedYear": f.get("aedYear"), "source": "checker", "line": f["line"]})
    out += goal_signals(store.get(GOALS), now) + invest_signals(store.get(INVEST), now)
    st = store.get(STRATEGIST)
    best = (st or {}).get("best") if isinstance(st, dict) else None
    if _fresh(st, STRATEGIST, now) and isinstance(best, dict) and best.get("steps"):
        out.append({"kind": ORDER, "level": "note", "aedYear": None, "source": "strategist", "line": str(best["steps"][0]),
                    "why": "the strategist compared %d plans on %s of the same simulated futures" % (
                        int(st.get("policies") or 0), format(int(st.get("paths") or 0), ","))})
    return out


def _share(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1


def goal_signals(doc, now):
    """The goals agent's least likely dated goal (with its best split), kind 'goal': watch under GOAL_WATCH, else note."""
    if not _fresh(doc, GOALS, now) or doc.get("needs"):
        return []
    dated = [g for g in doc.get("goals") or [] if isinstance(g, dict) and _share(g.get("pOnTime")) and isinstance(g.get("by"), str)
             and isinstance(g.get("name"), str) and isinstance(g.get("targetAed"), (int, float))]
    if not dated:
        return []
    g = min(dated, key=lambda x: x["pOnTime"])
    p = g["pOnTime"]
    return [{"kind": "goal", "level": "watch" if p < GOAL_WATCH else "note" if p < GOAL_OK else "ok", "aedYear": None,
             "source": "goals",
             "line": "%s (%s by %s): on time in about %d of 10 simulated futures, %s the best split of your spare money." % (
                 g["name"], aed(g["targetAed"]), g["by"], round(p * 10), "even with" if p < GOAL_WATCH else "with"),
             "why": "the goals agent tried %d splits of your spare money on %s of the same simulated futures" % (
                 int(doc.get("splits") or 0), format(int(doc.get("paths") or 0), ","))}]


def invest_signals(doc, now):
    """The investing agent's buy list for the month, kind 'invest', note (not while it waits for the cards or a plan)."""
    if not _fresh(doc, INVEST, now) or doc.get("needs") not in (None, "prices") or not doc.get("buys"):
        return []
    if not isinstance(doc.get("line"), str) or not doc["line"]:
        return []
    return [{"kind": "invest", "level": "note", "aedYear": None, "source": "invest", "line": doc["line"],
             "why": "this month's investing from your plan, split by the target mix for your answers"}]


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


def plan_rows_of(latest):
    """The app's plan-check rows (money/latest.json `plan.rows`), or []."""
    pl = latest.get("plan") if isinstance(latest, dict) else None
    rows = pl.get("rows") if isinstance(pl, dict) else None
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def knowledge_signal(t, plan_rows=()):
    """The app's triage item as conductor signals. Its one 'plan' item becomes a signal per large row, of the checker's kind for
    that row and with that row's line, so it agrees with the checker's item on the same finding; without one, kind 'plan_check'."""
    base = {"level": t["level"], "aedYear": t.get("aedYear"), "source": "knowledge"}
    if t["kind"] not in KNOWLEDGE_PLAN:
        return [dict(base, kind=t["kind"], line=t["line"])]
    out = [dict(base, kind=ROW_KIND[r["kind"]], line=r["line"]) for r in plan_rows
           if r.get("large") is True and r.get("kind") in ROW_KIND and isinstance(r.get("line"), str) and r["line"]]
    return out or [dict(base, kind="plan_check", line=t["line"])]


def signals(board_items, triage, extra=None, plan_rows=()):
    out = []
    for i in board_items:
        out.append({"kind": i.get("kind"), "level": i.get("level"), "line": i.get("line"), "aedYear": i.get("aedYear"),
                    "source": i.get("agent")})
    out += [x for x in extra or [] if isinstance(x, dict)]
    for t in triage or []:
        if isinstance(t, dict) and t.get("kind") and t.get("level") in WEIGHT and isinstance(t.get("line"), str):
            out += knowledge_signal(t, plan_rows)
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
                    "line": best["line"], "agent": best["source"], "sources": sources, "why": best.get("why")})
    out.sort(key=lambda r: (-WEIGHT[r["level"]], -r["score"], r["kind"]))     # level first, as the app triages; score within it
    return out


def why(r):
    if r.get("why"):
        return r["why"]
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
    plan = next((r for r in ranked if r["kind"] == ORDER), None)
    if plan is not None and top["level"] != "urgent":
        top = plan                       # nothing is on fire: the strategist's first step is the thing to do
    rest = [r for r in ranked if r is not top]
    return {"at": iso(now), "focus": {"kind": top["kind"], "line": top["line"], "why": why(top)},
            "next": [{"kind": r["kind"], "line": r["line"], "agent": r["agent"]} for r in rest[:3]],
            "agree": top["agree"], "sources": sorted({s for r in ranked for s in r["sources"]}), "skipped": skip}


def run(ctx):
    board_mod.prune(ctx.store, ctx.now)
    items = board_mod.live(ctx.store.get(board_mod.BOARD), ctx.now)
    latest = ctx.store.get(inputs.LATEST)
    triage, skipped = triage_of(latest, ctx.now)
    ranked = rank(signals(items, triage, analyst_signals(ctx.store, ctx.now), plan_rows_of(latest) if triage else ()))
    plan = make_plan(ranked, ctx.now, skipped)
    ctx.store.put(PLAN, plan)
    ctx.log("ok", signals=len(items), kinds=len(ranked), agree=plan["agree"], next=len(plan["next"]))
    return {"code": "ok"}


register(Agent("conductor", every=30, budget=30, order=80, run=run, doc=__doc__))
