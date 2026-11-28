"""The spending forecaster with a learned model: Amazon Chronos-Bolt (small, 47.7M parameters, Apache-2.0), CPU only.

`python -m crew.ml forecast` runs it in its own workflow (.github/workflows/forecast.yml), never inside the main tick, which stays
standard library only. torch and chronos are imported only inside `load_model`, so this module imports anywhere.

What it does, once a day:
1. reads his settled days (crew/history/daily.json with the summary's own days on top, `crew.series.days`; without the history,
   the summary's days alone);
2. sits the model and the plain rule through the same exam as the tick's forecast agent: a rolling-origin backtest on his own
   settled days, origins 7 days apart (no two tests share a day), each forecasting the total of the next 7 days from the days
   before the origin only; the typical miss is the mean absolute error (MAE) of those 7-day totals. The plain rule is the same
   weekday average of the last 8 weeks (`crew.agents.forecast.naive_pool`, the tick's own baseline). Both sides are scored by the
   same kind of point, their mean 7-day total (the model's is the sum of each day's mean from its quantiles), so neither gets the
   head start a median has on skewed spending;
3. publishes the model's numbers (`shown` true, `model` "chronos-bolt-small") only with 30+ origins and a smaller typical miss
   than the plain rule. Otherwise the plain rule's numbers go out with `model` "weekday average" and `shown` false, and `note`
   says why. A forecast that has not passed is never shown;
4. writes crew/forecast/latest.json (the same file the tick's forecast agent writes, with `by` "ml"), its own run memory in
   crew/forecast/ml.json and a run record under the agent id `forecast` in crew/runs.json (`every` 1440 minutes, `next` in 30
   hours, so the tick's forecast agent steps aside while this job keeps running and takes over by itself when it stops).

Sums: Chronos-Bolt gives quantiles per day (10%, 20% ... 90%), not sample paths, and the quantiles of a sum are not the sums of
the quantiles. So a total is drawn as PATHS futures in which each day is drawn from its own quantiles, independently of the
other days (linear between the quantiles, straight-line tails to 0% and 100%, never below zero). Days that move together would
make the real range wider than this; the exam reports how often the 10-90% range of a 7-day total held the real total
(`exam.cover80`, about 0.8 when the range is right), so that is measured, not assumed.

It runs under the crew's lease (crew/lock.json): if a tick holds it, the job waits up to 2 minutes, then ends quietly.
Logs: counts, the model/plain-rule miss ratio to two decimals, durations and short codes; never an amount.
"""
import calendar
import hashlib
import math
import os
import random
import time
import warnings
from datetime import date, timedelta

from .. import inputs, series
from ..agents import forecast as base
from ..runtime import RUNS, release_lease, safe_code, say, take_lease
from ..util import iso, today_of, utcnow

OUT = base.OUT
STATE = "crew/forecast/ml.json"
AGENT = "forecast"
REPO = "amazon/chronos-bolt-small"
REVISION = "772f3d25d38aec6d914c8949dab4462e2d46f5d8"          # the exact Hugging Face commit (2025-11-21)
FILES = {                                                     # what that commit holds, checked before the weights are loaded
    "model.safetensors": ("sha256", "06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd"),
    "config.json": ("git-sha1", "d8f9b65552d4d211e28d332ad5666484092bbf77"),
}
PARAMETERS = 47_718_016
MODEL_NAME, NAIVE_NAME = "chronos-bolt-small", base.NAIVE_NAME
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
KX = [0.0] + LEVELS + [1.0]
HORIZON, MIN_ORIGINS = base.HORIZON, base.MIN_ORIGINS
CONTEXT_DAYS = 1096           # three years, the history's cap (Chronos-Bolt reads up to 2,048 steps)
PATHS, EXAM_PATHS = 5000, 2000
BATCH = 32
EVERY_MIN, NEXT_H = 1440, base.ML_FRESH_H
LEASE_WAIT_S, LEASE_POLL_S, LEASE_S = 120, 10, 900


# ---------------------------------------------------------------- pure parts (tested with a stand-in model, no torch)

def _knots(qs):
    """The day's quantiles as the 11 knots of an inverse CDF at KX: sorted (a model's quantiles can cross), never below zero, with
    straight-line tails (the slope of the last step carried on to 0% and 100%)."""
    q = sorted(max(0.0, float(x)) for x in qs)
    return [max(0.0, q[0] - (q[1] - q[0]))] + q + [q[-1] + (q[-1] - q[-2])]


def _inv(ys, u):
    i = min(len(KX) - 2, int(u * 10))
    t = (u - KX[i]) / (KX[i + 1] - KX[i])
    return ys[i] + t * (ys[i + 1] - ys[i])


def _mean(ys):
    """The mean of a day drawn from its knots: the area under the piecewise-linear inverse CDF (exact, no draws)."""
    return sum((ys[i] + ys[i + 1]) / 2 * (KX[i + 1] - KX[i]) for i in range(len(KX) - 1))


def sum_mean(day_qs):
    """The expected total over the days (the sum of each day's mean): the model's point forecast in the exam."""
    return sum(_mean(_knots(q)) for q in day_qs)


def sum_quantiles(day_qs, paths, seed):
    """(p10, p50, p90) of the total over the days: `paths` futures, each day drawn from its own quantiles, days independent."""
    if not day_qs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    ks = [_knots(q) for q in day_qs]
    tot = sorted(sum(_inv(k, rng.random()) for k in ks) for _ in range(paths))
    return tuple(tot[min(paths - 1, int(p * paths))] for p in (0.1, 0.5, 0.9))


def by_day(rows):
    return {date.fromisoformat(r["day"]): r["spendAed"] for r in rows}


def context(by, origin):
    """The days before `origin` (never the origin or later), oldest first, at most CONTEXT_DAYS; None for a missing day."""
    if not by:
        return []
    start = max(min(by), origin - timedelta(days=CONTEXT_DAYS))
    return [by.get(start + timedelta(days=i)) for i in range((origin - start).days)]


def exam_origins(by):
    """The tick agent's origins: 7 days apart from the last settled week back, each with 8 weeks before it, every target day known
    and a plain-rule pool for each of its weekdays."""
    if not by:
        return []
    first, last = min(by), max(by)
    out, o = [], last - timedelta(days=HORIZON - 1)
    while o - timedelta(days=7 * base.NAIVE_WEEKS) >= first:
        target = [o + timedelta(days=i) for i in range(HORIZON)]
        if all(d in by for d in target) and all(base.naive_pool(by, o, d.weekday())[0] for d in target):
            out.append(o)
        o -= timedelta(days=7)
    return out


def predict(model, contexts, horizon):
    """model.quantiles in batches, checked: one row per context, `horizon` days each, one finite value per level."""
    out = []
    for i in range(0, len(contexts), BATCH):
        chunk = contexts[i:i + BATCH]
        q = model.quantiles(chunk, horizon)
        if len(q) != len(chunk) or any(len(r) != horizon or any(len(d) != len(LEVELS) for d in r) for r in q):
            raise ValueError("model_shape")
        if any(not math.isfinite(x) for r in q for d in r for x in d):
            raise ValueError("model_nan")
        out.extend(q)
    return out


def naive_total(by, origin, days):
    return sum(base.point(base.naive_pool(by, origin, d.weekday())) for d in days)


def exam(by, model, paths=EXAM_PATHS):
    """{n, maeModel, maeNaive, ratio, cover80, coverNaive80, passed}: the model and the plain rule on the same origins."""
    origins = exam_origins(by)
    empty = {"n": 0, "maeModel": None, "maeNaive": None, "ratio": None, "cover80": None, "coverNaive80": None, "passed": False}
    if not origins:
        return empty
    qs = predict(model, [context(by, o) for o in origins], HORIZON)
    em, en, cm, cn = [], [], 0, 0
    for o, q in zip(origins, qs):
        target = [o + timedelta(days=i) for i in range(HORIZON)]
        actual = sum(by[d] for d in target)
        lo, _mid, hi = sum_quantiles(q, paths, "exam:%s" % o.isoformat())
        nl, _nm, nh = base.rest_of_month(by, o, target, False, paths, "exam-naive:%s" % o.isoformat())
        em.append(abs(sum_mean(q) - actual))           # both sides scored by their mean, as the tick agent scores the rule
        en.append(abs(naive_total(by, o, target) - actual))
        cm += lo <= actual <= hi
        cn += nl <= actual <= nh
    n = len(em)
    mm, mn = sum(em) / n, sum(en) / n
    return {"n": n, "maeModel": round(mm, 2), "maeNaive": round(mn, 2), "ratio": round(mm / mn, 2) if mn > 0 else None,
            "cover80": round(cm / n, 2), "coverNaive80": round(cn / n, 2), "passed": n >= MIN_ORIGINS and mm < mn}


def _band(q):
    return None if q is None else {"p10": round(q[0], 2), "p50": round(q[1], 2), "p90": round(q[2], 2)}


def _naive_daily(by, origin, days):
    out = []
    for d in days:
        xs = sorted(base.naive_pool(by, origin, d.weekday())[0])
        if not xs:
            return None
        out.append({"day": d.isoformat(), **{k: round(xs[min(len(xs) - 1, int(p * len(xs)))], 2)
                                             for k, p in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9))}})
    return out


def method(shown, ex=None):
    if shown:
        held = ""
        if ex and ex.get("n") and ex.get("cover80") is not None:
            held = (" On %d past weeks it held the real 7-day total %d times (%d%%; 80%% would be right)."
                    % (ex["n"], round(ex["cover80"] * ex["n"]), round(100 * ex["cover80"])))
        return ("Amazon Chronos-Bolt small (%s parameters, Hugging Face revision %s), daily 10-90%% quantiles from up to three years "
                "of your settled days. It gives quantiles, not sample paths, so each total is %s futures in which every day is drawn "
                "from its own quantiles independently (linear between them, straight-line tails, never below zero); days that move "
                "together would make the real range wider, and exam.cover80 says how often the 10-90%% range held on your past "
                "weeks. In the exam both it and the weekday average are scored by their mean 7-day total."
                % ("{:,}".format(PARAMETERS), REVISION[:12], "{:,}".format(PATHS))) + held
    return ("The plain rule: each day ahead drawn from the same weekday in your last 8 weeks (%s futures). The learned model "
            "(Chronos-Bolt small) was examined on the same weeks and is not shown." % "{:,}".format(PATHS))


def forecast_doc(rows, summary, model, now, paths=PATHS, exam_paths=EXAM_PATHS):
    """Pure: the document for crew/forecast/latest.json, from his rows, the summary (may be None) and a model."""
    today = today_of(summary, now)
    head = {"at": iso(now), "by": "ml", "month": today.isoformat()[:7], "examined": REPO, "revision": REVISION,
            "parameters": PARAMETERS}
    behind, quiet = inputs.stale(summary) if summary else (False, 0)
    settled = series.settled(rows[:-quiet] if behind and 0 < quiet < len(rows) else rows, today)
    by = by_day(settled)
    if not by:
        return dict(head, model=None, monthEnd=None, rest=None, next7=None, daily=None, shown=False, needs="summary",
                    exam={"n": 0, "maeModel": None, "maeNaive": None, "ratio": None, "cover80": None, "coverNaive80": None,
                          "passed": False}, note="No settled days yet.", method=method(False))
    ex = exam(by, model, exam_paths)
    shown = bool(ex["passed"])
    origin = today - timedelta(days=series.SETTLE_DAYS)        # the first day not settled yet: everything uses the days before it
    end = date(today.year, today.month, calendar.monthrange(today.year, today.month)[1])
    ahead = [today + timedelta(days=i) for i in range(1, (end - today).days + 1)]
    week = [today + timedelta(days=i) for i in range(1, 8)]
    spans = sorted(set(ahead) | set(week))
    seed = "%s:%d" % (today.isoformat(), len(by))
    if shown:
        horizon = (spans[-1] - origin).days + 1
        q = predict(model, [context(by, origin)], horizon)[0]
        day_q = {origin + timedelta(days=i): q[i] for i in range(horizon)}
        rest = sum_quantiles([day_q[d] for d in ahead], paths, "rest:" + seed)
        nxt = sum_quantiles([day_q[d] for d in week], paths, "week:" + seed)
        daily = []
        for d in spans:
            k = sorted(max(0.0, x) for x in day_q[d])
            daily.append({"day": d.isoformat(), "p10": round(k[0], 2), "p50": round(k[4], 2), "p90": round(k[8], 2)})
    else:
        rest = base.rest_of_month(by, origin, ahead, False, paths, seed)
        nxt = base.rest_of_month(by, origin, week, False, paths, "week:" + seed)
        daily = _naive_daily(by, origin, spans)
    spent = sum(r["spendAed"] for r in rows if r["day"][:7] == today.isoformat()[:7] and r["day"] <= today.isoformat())
    rest_b = _band(rest)
    month_end = None if rest_b is None else {k: round(spent + v, 2) for k, v in rest_b.items()}
    if shown:
        note = ("Chronos-Bolt beat the weekday average on %d past weeks of your own days (its typical miss was %d%% of the "
                "average's), so its numbers are shown." % (ex["n"], round(100 * ex["ratio"])))
    elif ex["n"] < MIN_ORIGINS:
        note = "Only %d past weeks to test on (30 needed), so the plain weekday average is shown." % ex["n"]
    else:
        note = ("Chronos-Bolt did not beat the plain weekday average on %d past weeks of your own days, so the average is shown."
                % ex["n"])
    return dict(head, model=MODEL_NAME if shown else NAIVE_NAME, monthEnd=month_end, rest=rest_b, next7=_band(nxt), daily=daily,
                exam=ex, shown=shown, note=note, method=method(shown, ex), needs=None)


# ---------------------------------------------------------------- the job: lease, store, run record

def _record(store, now, ok, code, ms):
    """The run under agent id `forecast` in crew/runs.json (only that entry changes) and the job's own memory in STATE."""
    st = store.get(STATE)
    prev = int(st.get("fails") or 0) if isinstance(st, dict) else 0
    fails = 0 if ok else prev + 1
    store.put(STATE, {"at": iso(now), "ok": ok, "code": code, "ms": ms, "fails": fails})

    def fn(runs):
        runs = dict(runs or {})
        ag = dict(runs.get("agents") or {})
        # after a failure the tick's own forecast agent is due at once (it keeps a fresh copy of ours and replaces an old one)
        ag[AGENT] = {"at": iso(now), "ms": ms, "ok": ok, "code": code, "every": EVERY_MIN, "by": "ml",
                     "next": iso(now + (timedelta(hours=NEXT_H) if ok else timedelta(0))), "fails": fails}
        runs["agents"] = ag
        return runs
    store.update(RUNS, fn, {})
    return fails


def lease(store, holder, now_fn=utcnow, wait_s=LEASE_WAIT_S, poll_s=LEASE_POLL_S, sleep=time.sleep, seconds=LEASE_S):
    waited = 0
    while not take_lease(store, holder, now_fn(), seconds):
        if waited >= wait_s:
            return False
        sleep(poll_s)
        waited += poll_s
    return True


def job(store, model, now=None, out=None, wait_s=LEASE_WAIT_S, sleep=time.sleep, model_error=None):
    """Take the lease (or end quietly after wait_s), forecast, write, record, give the lease back. Returns the run's code.
    `model_error`: the type name of a failed model load; the run is then recorded as failed and nothing is published."""
    holder = "ml-%08x" % random.getrandbits(32)
    now_fn = (lambda: now) if now else utcnow
    if not lease(store, holder, now_fn, wait_s, sleep=sleep):
        say("ml", "forecast", "busy", out=out)
        return "busy"
    t0, at = time.monotonic(), now_fn()
    ok, code, counts = True, "ok", []
    try:
        if model_error:
            ok, code = False, safe_code("err:model:" + model_error)[:40]
        else:
            summary, _p, _l = inputs.load(store)
            doc = forecast_doc(series.days(store, summary), summary, model, at)
            store.put(OUT, doc)
            ex = doc["exam"]
            code = "no_data" if doc.get("needs") else "ok"
            counts = ["origins=%d" % int(ex["n"]), "shown=%d" % int(bool(doc["shown"])), "days=%d" % len(doc.get("daily") or [])]
            if isinstance(ex.get("ratio"), (int, float)):
                counts.append("ratio=%.2f" % ex["ratio"])                           # model miss / plain-rule miss: relative only
            if isinstance(ex.get("cover80"), (int, float)):
                counts.append("cover80=%.2f" % ex["cover80"])
    except Exception as e:  # noqa: BLE001 (the type only: a message could quote a stored value, and the log is public)
        ok, code = False, safe_code("err:" + type(e).__name__)[:40]
    ms = int((time.monotonic() - t0) * 1000)
    try:
        fails = _record(store, at, ok, code, ms)
    finally:
        release_lease(store, holder, at)
    say("ml", "forecast", "done" if ok else "failed", "code=" + code, *counts, "ms=%d" % ms, "fails=%d" % fails, out=out)
    return code


# ---------------------------------------------------------------- the real model (only here are torch and chronos imported)

def _git_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify(folder):
    """Raise unless every file in FILES matches the pinned commit's hash."""
    for name, (kind, want) in FILES.items():
        with open(os.path.join(folder, name), "rb") as fh:
            data = fh.read()
        got = hashlib.sha256(data).hexdigest() if kind == "sha256" else _git_sha1(data)
        if got != want:
            raise ValueError("model_file_changed")


def _quiet_hub():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


def model_dir(download=False):
    """The pinned snapshot in the Hugging Face cache (downloaded when asked), checked against FILES."""
    _quiet_hub()
    from huggingface_hub import snapshot_download
    try:
        d = snapshot_download(REPO, revision=REVISION, allow_patterns=list(FILES), local_files_only=True)
        verify(d)
        return d
    except Exception:  # noqa: BLE001 (not in the cache yet, or a damaged copy: download it when allowed)
        if not download:
            raise
    d = snapshot_download(REPO, revision=REVISION, allow_patterns=list(FILES), force_download=True)
    verify(d)
    return d


class Chronos:
    """The adapter the job talks to: quantiles(contexts, horizon) -> [batch][horizon][LEVELS], plain floats."""
    name = MODEL_NAME

    def __init__(self, pipeline):
        self.p = pipeline

    def quantiles(self, contexts, horizon):
        import torch
        ts = [torch.tensor([math.nan if v is None else float(v) for v in c] or [math.nan], dtype=torch.float32) for c in contexts]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q, _mean = self.p.predict_quantiles(ts, prediction_length=horizon, quantile_levels=LEVELS)
        return q.tolist()


def load_model(download=False):
    d = model_dir(download)
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = BaseChronosPipeline.from_pretrained(d, device_map="cpu", dtype=torch.float32)
    return Chronos(p)
