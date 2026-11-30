"""The crew's engine: a registry of agents, one tick (run whatever is due under a lease), and a forever loop.

A tick:
1. takes the lease crew/lock.json with a compare-and-swap (lease = budget + 60 s). If another live holder has it, the tick ends
   quietly: two hosts never run the crew at the same moment;
2. runs every due agent in order (analysts first, then the conductor, the supervisor last), each inside try/except with its own
   time budget in ctx.deadline;
3. records each run in crew/runs.json and gives the lease back.

Logs carry only agent ids, durations, counts and short status codes (the repository and its logs are public): never an amount, a
line of text, a merchant or anything read from the store. An error is logged by its type name only.
"""
import os
import random
import re
import sys
import time
from pathlib import Path

from . import board as board_mod
from .util import iso, parse_iso, timedelta, utcnow

RUNS, LOCK, PLAN = "crew/runs.json", "crew/lock.json", "crew/plan.json"
SUMMARY = "money/summary.json"
# Run early, due or not, when new money data arrives (a 'money-changed' dispatch, or forever mode seeing the summary's version
# change): history first so the others read the new days, the conductor so the plan reflects them, the coach last.
MONEY_EARLY = ("history", "watcher", "checker", "habits", "runway", "conductor", "coach")
POLL_S = 60
HOSTS = ("github", "oracle", "vercel", "local")
SLACK_S = 120          # an agent counts as due this long before its time, so a 15-minute schedule never skips a 15-minute agent
TAIL_RESERVE_S = 20    # seconds kept back for each of the conductor and the supervisor still to come (5% of a small budget)
_CODE = re.compile(r"^[A-Za-z0-9_.:-]{1,40}$")


class Agent:
    def __init__(self, id, every, budget, order, run, doc=""):
        self.id, self.every, self.budget, self.order, self.run, self.doc = id, every, budget, order, run, doc


REGISTRY = {}


def register(agent):
    REGISTRY[agent.id] = agent
    return agent


def agents():
    from . import agents as _a  # noqa: F401  (importing the package registers every agent)
    return sorted(REGISTRY.values(), key=lambda a: a.order)


def say(*parts, out=None):
    """The only way the crew prints. Every part must already be a safe token (id, code, k=v count)."""
    print("crew " + " ".join(str(p) for p in parts), file=out or sys.stdout, flush=True)


def _safe_counts(counts):
    bits = []
    for k, v in counts.items():
        if not re.match(r"^[a-zA-Z0-9_]{1,24}$", str(k)):
            continue
        if isinstance(v, bool):
            bits.append("%s=%d" % (k, v))
        elif isinstance(v, int):
            bits.append("%s=%d" % (k, v))
        elif isinstance(v, float) and v == v:
            bits.append("%s=%.0f" % (k, v))      # durations and counts only; never fractional money
    return bits


def safe_code(code):
    code = str(code or "ok")
    return code if _CODE.match(code) else "bad_code"


class Ctx:
    """What an agent gets: the store, the time, the host, its deadline, the conductor's plan, a logger and the board."""

    def __init__(self, store, now, host, deadline, plan, agent_id, out=None):
        self.store, self.now, self.host, self.deadline, self.plan, self.agent = store, now, host, deadline, plan, agent_id
        self.posted, self._out = [], out

    def time_left(self):
        return self.deadline - time.monotonic()

    def log(self, code, **counts):
        say(self.agent, safe_code(code), *_safe_counts(counts), out=self._out)

    def state(self, default=None):
        return self.store.get("crew/%s/state.json" % self.agent, default)

    def save_state(self, obj):
        self.store.put("crew/%s/state.json" % self.agent, obj)

    def post(self, item):
        r = board_mod.post(self.store, item, self.agent, self.now, self.plan)
        if r == "posted":
            self.posted.append(item["id"])
        return r


def next_in(res, every):
    """Minutes until the agent's next run: its interval, or sooner when its result asks for it with `next_in` (a weekly agent whose
    download failed asks again in 6 hours). Never later than the interval, never under a minute."""
    n = res.get("next_in") if isinstance(res, dict) else None
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n == n:
        return max(1, min(every, int(n)))
    return every


def _due(rec, agent, now):
    nxt = parse_iso((rec or {}).get("next"))
    return nxt is None or now >= nxt - timedelta(seconds=min(SLACK_S, agent.every * 60 * 0.2))


def take_lease(store, holder, now, seconds):
    cur, ver = store.get_ver(LOCK)
    if isinstance(cur, dict) and cur.get("holder") != holder:
        until = parse_iso(cur.get("until"))
        if until and until > now:
            return False
    return store.put(LOCK, {"holder": holder, "until": iso(now + timedelta(seconds=seconds))}, expect_ver=ver)


def release_lease(store, holder, now):
    cur, ver = store.get_ver(LOCK)
    if isinstance(cur, dict) and cur.get("holder") == holder:
        store.put(LOCK, {"holder": holder, "until": iso(min(now, utcnow()) - timedelta(seconds=1))}, expect_ver=ver)


def tick(store, host="local", budget_s=600, force=None, now=None, out=None, only=None, agent_list=None):
    """Run every due agent once (plus `force`: one agent id or several, due or not). Returns {"ran": [ids], "busy": bool,
    "skipped": [ids]}."""
    if host not in HOSTS:
        raise ValueError("unknown host")
    forced = {force} if isinstance(force, str) else set(force or ())
    t0 = time.monotonic()
    fixed = now
    now = now or utcnow()
    holder = "%s-%08x" % (host, random.getrandbits(32))
    if not take_lease(store, holder, now, budget_s + 60):
        say("tick", "busy", out=out)
        return {"ran": [], "busy": True, "skipped": []}
    ran, skipped = [], []
    try:
        runs = store.get(RUNS) or {}
        recs = dict(runs.get("agents") or {})
        plan = store.get(PLAN)
        todo = [a for a in (agent_list if agent_list is not None else agents()) if (only is None or a.id in only) and (a.id in forced or _due(recs.get(a.id), a, now))]
        for i, a in enumerate(todo):
            later_tail = sum(1 for b in todo[i + 1:] if b.id in ("conductor", "supervisor"))
            left = budget_s - (time.monotonic() - t0) - min(TAIL_RESERVE_S, budget_s * 0.05) * later_tail
            if left < 3:
                skipped.append(a.id)
                say(a.id, "no_time", out=out)
                continue
            limit = min(a.budget, left)
            ctx = Ctx(store, fixed or utcnow(), host, time.monotonic() + limit, plan, a.id, out)
            s = time.monotonic()
            res = {}
            try:
                res = a.run(ctx) or {}
                ok, code = True, safe_code(res.get("code", "ok"))
            except Exception as e:  # noqa: BLE001 (one agent failing never stops the others; only the error's type is logged)
                ok, code = False, safe_code("err:" + type(e).__name__)[:40]
            ms = int((time.monotonic() - s) * 1000)
            prev = recs.get(a.id) or {}
            rec = {"at": iso(ctx.now), "ms": ms, "ok": ok, "code": code, "every": a.every,
                   "next": iso(ctx.now + timedelta(minutes=next_in(res, a.every))), "fails": 0 if ok else int(prev.get("fails") or 0) + 1}
            recs[a.id] = rec
            ran.append(a.id)
            say(a.id, "done" if ok else "failed", "code=" + code, "ms=%d" % ms, "posted=%d" % len(ctx.posted), out=out)
            _record(store, host, now, a.id, rec)
            if a.id == "conductor":
                plan = store.get(PLAN)
        say("tick", "end", "host=" + host, "ran=%d" % len(ran), "skipped=%d" % len(skipped),
            "ms=%d" % int((time.monotonic() - t0) * 1000), out=out)
        return {"ran": ran, "busy": False, "skipped": skipped}
    finally:
        try:
            _record(store, host, now, None, None)       # one tick noted, even when nothing was due
            release_lease(store, holder, now)
        except Exception as e:  # noqa: BLE001 (the lease runs out on its own)
            say("tick", "release_failed", "err=" + safe_code(type(e).__name__), out=out)


def _record(store, host, now, agent_id, rec):
    def fn(runs):
        runs = dict(runs or {})
        ag = dict(runs.get("agents") or {})
        if agent_id:
            ag[agent_id] = rec
        else:   # the end of a tick: remember it for the supervisor's 24-hour count
            cut = now - timedelta(hours=24)
            ticks = [t for t in runs.get("ticks") or [] if (parse_iso(t) or now) > cut]
            runs["ticks"] = (ticks + [iso(now)])[-200:]
        runs.update(agents=ag, host=host, at=iso(now))
        return runs
    store.update(RUNS, fn, {})


def _code_stamp():
    root = Path(__file__).resolve().parent
    return max((p.stat().st_mtime for p in root.rglob("*.py")), default=0)


def _summary_ver(store):
    """The money summary's version in the store (0 when absent), or None when the store cannot be read."""
    try:
        return store.ver(SUMMARY)
    except Exception:  # noqa: BLE001 (a failed poll is simply tried again a minute later)
        return None


def forever(make_store, host="oracle", budget_s=600, exit_on_code_change=True, out=None, max_ticks=None, sleep=time.sleep,
            poll_s=POLL_S):
    """Tick, then sleep until the next agent is due (at least 60 s, at most 15 minutes). While it sleeps it looks at the money
    summary's version every `poll_s` seconds (one small read); when it changed (new transactions), it wakes at once and runs the
    money agents (MONEY_EARLY) due or not, under the same lease, so a tick on another host is never doubled: when the lease is
    taken it tries again at the next poll. Its own writes to the summary (the watcher's refresh) do not wake it: the version is
    read again after every tick. With `exit_on_code_change` the loop ends when a file of the crew changes on disk (after a git
    pull), so systemd starts it again on the new code."""
    stamp, n, seen, early, store = _code_stamp(), 0, None, False, None
    while max_ticks is None or n < max_ticks:
        n += 1
        wait = 60
        try:
            store = make_store()
            res = tick(store, host, budget_s, out=out, force=MONEY_EARLY if early else None)
            if not res["busy"]:
                early = False
                seen = _summary_ver(store)
            elif seen is None:              # another host holds the lease from the start: watch for changes from now on
                seen = _summary_ver(store)
            runs = store.get(RUNS) or {}
            nexts = [parse_iso(r.get("next")) for r in (runs.get("agents") or {}).values() if isinstance(r, dict)]
            nexts = [x for x in nexts if x]
            wait = (min(nexts) - utcnow()).total_seconds() if nexts else 60
            if res["busy"] and early:
                wait = poll_s
        except Exception as e:  # noqa: BLE001 (the store was unreachable: try again in a minute)
            say("forever", "tick_failed", "err=" + safe_code(type(e).__name__), out=out)
            wait = 60
        wait = max(poll_s if early else 60, min(900, wait))
        say("forever", "sleep", "s=%d" % wait, out=out)
        if max_ticks is not None and n >= max_ticks:
            break
        slept = 0.0
        while slept < wait:
            nap = min(poll_s, wait - slept)
            sleep(nap)
            slept += nap
            if exit_on_code_change and _code_stamp() != stamp:
                say("forever", "code_changed", out=out)
                return 3
            v = _summary_ver(store) if store is not None and not early else None
            if v is not None and seen is not None and v != seen:
                seen, early = v, True
                say("forever", "money_changed", out=out)
                break
            if early:
                break
    return 0


def env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")
