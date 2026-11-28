"""Supervisor: checks the crew itself, last in every tick it is due.

late = an agent that has not run within twice its own interval (or never ran; the interval its last run record names when that is
longer, as for the forecast, whose daily ML job records itself with every=1440); failing = 3 or more failed runs in a row.
crew/health.json: {at, ok, late, failing, host, ticks24h}. On the GitHub host it also writes `.keepalive` (today's date only) in
the repository's working tree once a calendar month and sets `keepalive=true` in $GITHUB_OUTPUT, so the workflow commits it:
GitHub turns off scheduled workflows in a repository with no commits for 60 days.
"""
import os
from datetime import timedelta
from pathlib import Path

from ..runtime import RUNS, Agent, agents, register
from ..util import iso, parse_iso

OUT = "crew/health.json"


def health(runs, registry, now, host):
    recs = (runs or {}).get("agents") or {}
    late, failing = [], []
    for a in registry:
        r = recs.get(a.id) or {}
        at = parse_iso(r.get("at"))
        every = a.every
        if isinstance(r.get("every"), int) and not isinstance(r.get("every"), bool):
            every = max(every, min(r["every"], 7 * 1440))
        if a.id != "supervisor" and (at is None or now - at > timedelta(minutes=2 * every)):
            late.append(a.id)
        if int(r.get("fails") or 0) >= 3:
            failing.append(a.id)
    cut = now - timedelta(hours=24)
    ticks = sum(1 for t in (runs or {}).get("ticks") or [] if (parse_iso(t) or cut) > cut) + 1   # + the tick running now
    return {"at": iso(now), "ok": not late and not failing, "late": late, "failing": failing, "host": host, "ticks24h": ticks}


def keepalive(now, root=None, out_file=None):
    """Write .keepalive (a date only) when it is missing or from an earlier month. Returns True when it was written."""
    root = Path(root or os.environ.get("GITHUB_WORKSPACE") or os.getcwd())
    f = root / ".keepalive"
    try:
        old = f.read_text().strip()
    except OSError:
        old = ""
    if old[:7] == now.date().isoformat()[:7]:
        return False
    f.write_text(now.date().isoformat() + "\n")
    out_file = out_file or os.environ.get("GITHUB_OUTPUT")
    if out_file:
        with open(out_file, "a") as fh:
            fh.write("keepalive=true\n")
    return True


def run(ctx):
    h = health(ctx.store.get(RUNS), agents(), ctx.now, ctx.host)
    ctx.store.put(OUT, h)
    kept = keepalive(ctx.now) if ctx.host == "github" else False
    ctx.log("ok" if h["ok"] else "attention", late=len(h["late"]), failing=len(h["failing"]), ticks24h=h["ticks24h"], keepalive=kept)
    return {"code": "ok" if h["ok"] else "attention"}


register(Agent("supervisor", every=15, budget=15, order=90, run=run, doc=__doc__))
