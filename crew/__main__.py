"""python -m crew tick | forever | status

  tick     run whatever is due once, under the lease   [--budget 600] [--host github|oracle|vercel|local] [--local DIR] [--force AGENT]
                                                         [--early money]  (also run the money agents now: new transactions arrived)
  forever  tick, sleep until the next agent is due, repeat   [--host oracle] [--budget 600] [--local DIR]
  status   what the crew did, in counts only             [--local DIR]

The store is Turso when INVESTICO_TURSO_URL and INVESTICO_TURSO_TOKEN are set, or a folder of JSON files with --local DIR.
Without either the command says so in one line and exits 0 (a fork without secrets does nothing).
"""
import argparse
import sys
from datetime import timezone

from . import runtime
from .runtime import say
from .store import StoreError, from_env


def _store(args):
    st = from_env(args.local)
    if st is None:
        say("no_store", "set INVESTICO_TURSO_URL and INVESTICO_TURSO_TOKEN, or pass --local DIR; nothing to do")
    return st


def _when(s):
    """A stored time as a safe token (minutes, UTC), or 'now'; never the stored text itself."""
    from .util import parse_iso
    t = parse_iso(s)
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ") if t else "now"


def status(store, out=None):
    from .board import BOARD, live
    from .util import utcnow
    now = utcnow()
    runs = store.get(runtime.RUNS) or {}
    for a in runtime.agents():
        r = (runs.get("agents") or {}).get(a.id) or {}
        say("agent", a.id, "every=%d" % a.every, "ok=%s" % ("-" if not r else int(bool(r.get("ok")))),
            "code=" + runtime.safe_code(r.get("code") or "never"), "ms=%d" % int(r.get("ms") or 0), "fails=%d" % int(r.get("fails") or 0),
            "next=" + _when(r.get("next")), out=out)
    h = store.get("crew/health.json") or {}
    say("health", "ok=%s" % ("-" if not h else int(bool(h.get("ok")))), "late=%d" % len(h.get("late") or []),
        "failing=%d" % len(h.get("failing") or []), "ticks24h=%d" % int(h.get("ticks24h") or 0), out=out)
    items = live(store.get(BOARD), now)
    by = {lv: sum(1 for i in items if i.get("level") == lv) for lv in ("urgent", "watch", "note", "ok")}
    say("board", "items=%d" % len(items), *("%s=%d" % kv for kv in by.items()), out=out)
    p = store.get(runtime.PLAN) or {}
    say("plan", "focus=%d" % int(bool(p.get("focus"))), "agree=%d" % int(p.get("agree") or 0), "next=%d" % len(p.get("next") or []),
        "sources=%d" % len(p.get("sources") or []), out=out)
    f = store.get("crew/freedom/latest.json") or {}
    say("freedom", "paths=%d" % int(f.get("paths") or 0), "needs=" + runtime.safe_code(f.get("needs") or "none"), out=out)
    hb = store.get("crew/habits/latest.json") or {}
    say("habits", "days=%d" % int(hb.get("days") or 0), "anomalies=%d" % len(hb.get("anomalies") or []), out=out)

    def doc(path):
        d = store.get(path)
        return d if isinstance(d, dict) else {}
    say("history", "days=%d" % len(doc("crew/history/daily.json").get("days") or []), out=out)
    say("market", "months=%d" % len(doc("crew/market/returns.json").get("months") or []), out=out)
    sg = doc("crew/strategist/latest.json")
    say("strategist", "paths=%d" % int(sg.get("paths") or 0), "policies=%d" % int(sg.get("policies") or 0),
        "needs=" + runtime.safe_code(sg.get("needs") or "none"), out=out)
    rw = doc("crew/runway/latest.json")
    say("runway", "paths=%d" % int(rw.get("paths") or 0), "needs=" + runtime.safe_code(rw.get("needs") or "none"), out=out)
    say("shifts", "found=%d" % len(doc("crew/shifts/latest.json").get("series") or []), out=out)
    gl = doc("crew/goals/latest.json")
    say("goals", "paths=%d" % int(gl.get("paths") or 0), "splits=%d" % int(gl.get("splits") or 0),
        "goals=%d" % len(gl.get("goals") or []), "needs=" + runtime.safe_code(gl.get("needs") or "none"), out=out)
    iv = doc("crew/invest/latest.json")
    say("invest", "buys=%d" % len(iv.get("buys") or []), "held=%d" % int(bool(iv.get("holdingsSeen"))),
        "needs=" + runtime.safe_code({"cards": "debt"}.get(iv.get("needs"), iv.get("needs")) or "none"), out=out)
    co = doc("crew/coach/latest.json")
    say("coach", "nudge=%d" % int(bool(co.get("nudge"))), "tries=%d" % sum(int((a or {}).get("tries") or 0) for a in co.get("arms") or []
                                                                       if isinstance(a, dict)),
        "scores=%d" % len(co.get("scorecards") or []), out=out)
    fc = doc("crew/forecast/latest.json")
    say("forecast", "origins=%d" % int((fc.get("exam") or {}).get("n") or 0), "shown=%d" % int(bool(fc.get("shown"))), out=out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m crew")
    ap.add_argument("cmd", choices=["tick", "forever", "status"])
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--host", choices=list(runtime.HOSTS), default="local")
    ap.add_argument("--local", default=None, help="a folder of JSON files instead of Turso")
    ap.add_argument("--force", default=None, help="run this agent now, due or not")
    ap.add_argument("--early", default=None, choices=["money"], help="money: run the money agents now (new transactions arrived)")
    args = ap.parse_args(argv)
    if args.force and args.force not in {a.id for a in runtime.agents()}:
        say("unknown_agent")
        return 2
    try:
        if args.cmd == "forever":
            if from_env(args.local) is None:
                _store(args)
                return 0
            return runtime.forever(lambda: from_env(args.local), args.host, max(60, args.budget))
        st = _store(args)
        if st is None:
            return 0
        if args.cmd == "tick":
            force = set(runtime.MONEY_EARLY if args.early == "money" else ()) | ({args.force} if args.force else set())
            runtime.tick(st, args.host, max(10, args.budget), force=force or None)
        else:
            status(st)
        return 0
    except StoreError:
        say("store_error")       # the message could name a path; the type is enough in a public log
        return 1
    except Exception as e:  # noqa: BLE001 (no traceback: its message could quote a stored value, and the log is public)
        say("error", runtime.safe_code(type(e).__name__))
        return 1


if __name__ == "__main__":
    sys.exit(main())
