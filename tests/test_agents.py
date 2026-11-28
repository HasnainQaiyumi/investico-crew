import io
import json
import math
import os
import tempfile
import time
import unittest
from datetime import timedelta
from unittest import mock

from crew import board as B
from crew import inputs, runtime as R
from crew.agents import conductor, freedom, habits, supervisor, watcher
from crew.store import LocalStore
from fixtures import LATEST, NOW, PROFILE, TODAY, days, summary


def ctx_for(st, agent, plan=None, budget=5):
    return R.Ctx(st, NOW, "local", time.monotonic() + budget, plan, agent, io.StringIO())


def seed(st, s=None, profile=PROFILE, latest=LATEST):
    st.put(inputs.SUMMARY, summary() if s is None else s)
    st.put(inputs.PROFILE, profile)
    st.put(inputs.LATEST, latest)


class HabitsTest(unittest.TestCase):
    def test_robust_z(self):
        xs = [1, 2, 3, 4, 5, 6, 7, 8, 9]                     # median 5, MAD 2
        self.assertAlmostEqual(habits.robust_z(20, xs), 0.6745 * 15 / 2)
        self.assertIsNone(habits.robust_z(5, [5] * 10))     # nothing varies: no z
        z = habits.robust_z(50, [10] * 8 + [12, 14])        # MAD 0: falls back to the mean absolute deviation
        self.assertGreater(z, 3)

    def test_anomaly_found_and_posted_once(self):
        spike_day = TODAY - timedelta(days=3)               # a Saturday? whatever weekday: compared with the same weekday
        st = LocalStore(tempfile.mkdtemp())
        seed(st, summary(days=days(70, spikes={spike_day: 1000.0})))
        habits.run(ctx_for(st, "habits"))
        out = st.get(habits.OUT)
        an = [a for a in out["anomalies"] if a["kind"] == "day"]
        self.assertEqual([a["day"] for a in an], [spike_day.isoformat()])
        self.assertTrue(an[0]["sameWeekday"])
        self.assertGreaterEqual(an[0]["z"], 3)
        items = B.live(st.get(B.BOARD), NOW)
        self.assertEqual(len(items), 1)
        it = items[0]
        self.assertEqual((it["kind"], it["level"], it["agent"]), ("spend_day", "watch", "habits"))
        ratio = 1000.0 / an[0]["median"]
        self.assertIn("about %s times" % habits._times(ratio), it["line"])
        habits.run(ctx_for(st, "habits"))
        self.assertEqual(len(B.live(st.get(B.BOARD), NOW)), 1)                 # the same day is said once
        self.assertEqual(len(out["weekday"]), 7)
        self.assertEqual(out["payday"]["after"] > 0, True)

    def test_too_few_comparison_days_means_no_claim(self):
        s = summary(days=days(7, spikes={TODAY: 5000.0}))
        out, _st, _n = habits.analyse(s, PROFILE, {}, TODAY)
        self.assertEqual(out["anomalies"], [])

    def test_running_memory_survives_a_sliding_window(self):
        full = days(140)
        first, second = {"days": full[:70]}, {"days": full[30:]}           # the window slides by 70 days, 40 overlap
        _o, st1, n1 = habits.analyse(first, {}, {}, TODAY + timedelta(days=1))
        _o, st2, n2 = habits.analyse(second, {}, st1, TODAY + timedelta(days=1))
        self.assertEqual(n1, 70 * 3)
        self.assertEqual(n2, 70 * 3)                         # only the 70 new days are learned; the overlap is not counted twice
        _o, once, _n = habits.analyse({"days": full}, {}, {}, TODAY + timedelta(days=1))
        for k in once:
            self.assertAlmostEqual(once[k]["mean"], st2[k]["mean"], places=9)
            self.assertAlmostEqual(once[k]["s"], st2[k]["s"], places=6)

    def test_running_memory_weighs_recent_days_more(self):
        st = {}
        start = TODAY - timedelta(days=140)
        for w in range(20):
            habits.ew_learn(st, "wd0", start + timedelta(days=7 * w), 100.0 if w < 10 else 200.0)
        mean, sd = habits.ew_view(st["wd0"])
        self.assertTrue(150 < mean < 200, mean)              # half-life 60 days: the newer level weighs more
        self.assertGreater(sd, 0)
        self.assertFalse(habits.ew_learn(st, "wd0", start, 999.0))   # an old day is never learned again

    def test_today_is_not_learned(self):
        _o, st, n = habits.analyse(summary(), PROFILE, {}, TODAY)
        self.assertEqual(n, 69 * 3)


class FreedomTest(unittest.TestCase):
    INP = {"invested": 20000, "saving": 9000, "target": 2_700_000, "gap": 0, "age": 32, "ret": 0.05, "vol": 0.15, "model": "v1"}

    @staticmethod
    def plain_months(inp):
        v, m = inp["invested"], 0
        fill = math.ceil(inp["gap"] / inp["saving"]) if inp["gap"] > 0 else 0
        g = 1.05 ** (1 / 12)
        while v < inp["target"]:
            v = v * g + (inp["saving"] if m >= fill else 0.0)
            m += 1
        return m

    def test_no_swings_equals_plain_compounding(self):
        for gap in (0, 90_000):
            inp = dict(self.INP, gap=gap)
            hist = freedom.simulate(inp, 50, "s", vol=0.0)
            self.assertEqual(hist, {self.plain_months(inp): 50})

    def test_middle_matches_the_knowledge_app(self):
        hist = freedom.simulate(self.INP, 4000, "k")
        q, se = freedom.summary_of(hist)
        self.assertTrue(15.5 * 12 <= q["p50"] <= 18 * 12, q)                # the app's own test: about 17 years
        self.assertLess(q["p10"], q["p50"])
        self.assertLess(q["p50"], q["p90"])
        self.assertTrue(0 < se < 3, se)
        later = freedom.summary_of(freedom.simulate(dict(self.INP, gap=90_000), 4000, "k"))[0]
        self.assertGreater(later["p50"], q["p50"])                          # filling the cash pots first takes longer

    def test_accumulates_resets_and_stops_at_the_cap(self):
        h = freedom.inputs_hash(self.INP)
        st, added = freedom.step(None, self.INP, h, 1e-6)                   # a tiny budget: exactly one chunk per run
        self.assertEqual((st["paths"], added), (freedom.CHUNK, freedom.CHUNK))
        st, _ = freedom.step(st, self.INP, h, 1e-6)
        self.assertEqual(st["paths"], 2 * freedom.CHUNK)
        self.assertEqual(sum(st["hist"].values()), 2 * freedom.CHUNK)
        direct = freedom.merge(freedom.simulate(self.INP, freedom.CHUNK, "%s:0" % h),
                               freedom.simulate(self.INP, freedom.CHUNK, "%s:%d" % (h, freedom.CHUNK)))
        self.assertEqual({int(k): v for k, v in st["hist"].items()}, direct)    # reproducible: seeds follow the path count
        other = dict(self.INP, saving=9500)
        st2, _ = freedom.step(st, other, freedom.inputs_hash(other), 1e-6)
        self.assertEqual(st2["paths"], freedom.CHUNK)                       # new inputs: the histogram starts again
        with mock.patch.object(freedom, "CAP", 2 * freedom.CHUNK + 500):
            st3, a3 = freedom.step(st, self.INP, h, 1e-6)
            self.assertEqual((st3["paths"], a3), (2 * freedom.CHUNK + 500, 500))
            st4, a4 = freedom.step(st3, self.INP, h, 10)
            self.assertEqual((st4["paths"], a4), (st3["paths"], 0))

    def test_run_writes_the_contract_and_needs(self):
        st = LocalStore(tempfile.mkdtemp())
        with mock.patch.object(freedom, "CAP", 4000):
            seed(st)
            self.assertEqual(freedom.run(ctx_for(st, "freedom", budget=1))["code"], "reset")
            out = st.get(freedom.OUT)
            self.assertEqual(set(out) >= {"at", "paths", "inputsHash", "months", "age", "se", "needs"}, True)
            self.assertIsNone(out["needs"])
            self.assertEqual(out["age"]["p50"], round(30 + out["months"]["p50"] / 12))
            for _ in range(3):
                code = freedom.run(ctx_for(st, "freedom", budget=1))["code"]
            self.assertEqual(code, "full")
            self.assertEqual(st.get(freedom.OUT)["paths"], 4000)
        s = summary(averages={"spendAed": 6000}, salary=None, flows=[])
        seed(st, s, profile={})
        freedom.run(ctx_for(st, "freedom"))
        self.assertEqual(st.get(freedom.OUT)["needs"], "salary")
        seed(st, summary(averages={"spendAed": 6000, "keptAed": 0, "inAed": 6000}, salary={"aed": 6000}), profile={})
        freedom.run(ctx_for(st, "freedom"))
        self.assertEqual(st.get(freedom.OUT)["needs"], "surplus")
        st.delete(inputs.SUMMARY)
        freedom.run(ctx_for(st, "freedom"))
        self.assertEqual(st.get(freedom.OUT)["needs"], "summary")

    def test_inputs_follow_the_knowledge_rules(self):
        inp, needs = freedom.plan_inputs(summary(), PROFILE, NOW)
        self.assertIsNone(needs)
        self.assertEqual(inp["saving"], 9000)                               # keptAed first
        self.assertEqual(inp["target"], 1_800_000)                          # 25 x 12 x 6,000
        # card debt 4,000 (Card A, not paid in full; Card B is paid in full) + pots 36,000 + 18,000 - 30,000 cash
        self.assertEqual(inp["gap"], 4000 + 24000)
        s = summary(averages={"spendAed": 6000, "sentOutAed": 1000}, salary=None)
        self.assertEqual(freedom.plan_inputs(s, PROFILE, NOW)[0]["saving"], 20000 - 6000 - 1000)   # the salary typed in Setup
        pots = {"pots": [{"id": "emergency", "targetAed": 36000, "haveAed": 30000}, {"id": "other", "targetAed": 5000, "haveAed": 0},
                         {"id": "free", "targetAed": 1_800_000, "haveAed": 20000}]}
        self.assertEqual(freedom.plan_inputs(summary(), PROFILE, NOW, pots)[0]["gap"], 4000 + 6000 + 5000)   # the app's own pots win


class WatcherTest(unittest.TestCase):
    def test_checks(self):
        items = watcher.checks(summary(), None, TODAY, NOW)
        kinds = {i["kind"]: i for i in items}
        self.assertEqual(set(kinds), {"due", "utilisation"})
        self.assertEqual(kinds["due"]["level"], "urgent")
        self.assertEqual(kinds["due"]["id"], "due-2026-03-11-0")
        self.assertIn("4,000 AED is due tomorrow", kinds["due"]["line"])
        self.assertIn("90%", kinds["utilisation"]["line"])
        stale = summary(freshness={"daysSinceLast": 5, "quietDays": 5})
        self.assertIn("data", {i["kind"] for i in watcher.checks(stale, None, TODAY, NOW)})
        paid = summary(cards=[{"owedAed": 4000, "dueDate": "2026-03-11", "paidInFull": True, "limitAed": 50000}])
        self.assertEqual(watcher.checks(paid, None, TODAY, NOW), [])
        hb = {"anomalies": [{"day": "2026-03-09", "kind": "evening", "aed": 300.0, "z": 4.2, "median": 20.0, "sameWeekday": False},
                            {"day": "2026-03-08", "kind": "day", "aed": 5.0, "z": -3.5, "median": 100.0, "sameWeekday": True}]}
        got = [i for i in watcher.checks(summary(cards=[]), hb, TODAY, NOW)]
        self.assertEqual([i["id"] for i in got], ["anomaly-evening-2026-03-09"])     # a quiet day is not a warning

    def test_fetch_saves_only_a_newer_summary(self):
        st = LocalStore(tempfile.mkdtemp())
        seed(st)
        env = {"MONEY_SUMMARY_URL": "https://tracker.example/api/summary", "MONEY_AGENT_TOKEN": "t" * 40}
        newer = summary(asOf="2026-03-10T11:00:00+00:00", liquidAed=1)
        with mock.patch.dict(os.environ, env), mock.patch.object(watcher, "fetch_summary", return_value=newer) as f:
            watcher.run(ctx_for(st, "watcher"))
            self.assertEqual(f.call_args[0][:2], (env["MONEY_SUMMARY_URL"], env["MONEY_AGENT_TOKEN"]))
        self.assertEqual(st.get(inputs.SUMMARY)["liquidAed"], 1)
        older = summary(asOf="2026-03-01T00:00:00+00:00", liquidAed=2)
        with mock.patch.dict(os.environ, env), mock.patch.object(watcher, "fetch_summary", return_value=older):
            watcher.run(ctx_for(st, "watcher"))
        self.assertEqual(st.get(inputs.SUMMARY)["liquidAed"], 1)
        with mock.patch.dict(os.environ, env), mock.patch.object(watcher, "fetch_summary", side_effect=OSError("boom")):
            self.assertEqual(watcher.run(ctx_for(st, "watcher"))["code"], "ok")      # a failed read keeps the kept summary
        out = st.get(watcher.OUT)
        self.assertEqual(out["summaryAt"], "2026-03-10T11:00:00+00:00")
        self.assertTrue(out["fresh"])
        self.assertEqual(out["new"], [])                                          # already posted on the first run

    def test_focus_is_not_repeated(self):
        st = LocalStore(tempfile.mkdtemp())
        plan = {"focus": {"kind": "utilisation"}}
        first = {"id": "util-x-1", "level": "watch", "kind": "utilisation", "line": "One.", "ttlH": 24}
        second = dict(first, id="util-y-1", line="Two.")
        self.assertEqual(B.post(st, first, "watcher", NOW, plan), "posted")
        self.assertEqual(B.post(st, second, "watcher", NOW, plan), "focus")
        self.assertEqual(B.post(st, first, "watcher", NOW, None), "seen")
        self.assertEqual(B.post(st, dict(second, level="urgent"), "watcher", NOW, plan), "posted")   # urgent always gets through
        self.assertEqual(B.post(st, {"id": "bad id!", "level": "watch", "kind": "x", "line": "x"}, "w", NOW), "bad")


class ConductorTest(unittest.TestCase):
    def test_ranking_and_agreement(self):
        board = [{"kind": "evening", "level": "watch", "line": "Tuesday evening was high.", "aedYear": None, "agent": "habits"},
                 {"kind": "due", "level": "urgent", "line": "A card is due tomorrow.", "aedYear": 600, "agent": "watcher"}]
        ranked = conductor.rank(conductor.signals(board, LATEST["triage"]))
        by = {r["kind"]: r for r in ranked}
        self.assertNotIn("subs", by)                                             # 'ok' never becomes a focus
        self.assertEqual(by["evening"]["agree"], 2)
        self.assertEqual(by["evening"]["sources"], ["habits", "knowledge"])
        self.assertAlmostEqual(by["evening"]["score"], round(2 * math.log10(10) * 1.5, 4))
        self.assertAlmostEqual(by["cards"]["score"], round(3 * math.log10(610), 4))
        plan = conductor.make_plan(ranked, NOW)
        self.assertEqual(plan["focus"]["kind"], ranked[0]["kind"])
        self.assertLessEqual(len(plan["next"]), 3)
        self.assertEqual(plan["sources"], ["habits", "knowledge", "watcher"])
        ev = conductor.why(by["evening"])
        self.assertEqual(ev, "2 agents agree")
        self.assertEqual(conductor.why(by["cards"]), "1 agent flagged it; costs about 600 AED a year")

    def test_agreement_lifts_a_kind(self):
        one = [{"kind": "a", "level": "watch", "line": "x", "aedYear": 100, "source": "s1"}]
        two = [{"kind": "b", "level": "watch", "line": "y", "aedYear": 100, "source": "s1"},
               {"kind": "b", "level": "watch", "line": "y", "aedYear": None, "source": "s2"}]
        self.assertEqual(conductor.rank(one + two)[0]["kind"], "b")

    def test_run_writes_plan_and_calm(self):
        st = LocalStore(tempfile.mkdtemp())
        conductor.run(ctx_for(st, "conductor"))
        self.assertEqual(st.get(R.PLAN)["focus"]["kind"], "calm")
        st.put(inputs.LATEST, LATEST)
        conductor.run(ctx_for(st, "conductor"))
        p = st.get(R.PLAN)
        self.assertEqual(p["focus"]["kind"], "cards")
        self.assertEqual(p["agree"], 1)


class SupervisorTest(unittest.TestCase):
    def test_late_and_failing(self):
        runs = {"agents": {"watcher": {"at": (NOW - timedelta(minutes=30)).isoformat(), "fails": 3},
                           "habits": {"at": (NOW - timedelta(minutes=110)).isoformat(), "fails": 0},
                           "freedom": {"at": (NOW - timedelta(minutes=40)).isoformat(), "fails": 0},
                           "conductor": {"at": (NOW - timedelta(minutes=5)).isoformat(), "fails": 0}},
                "ticks": [(NOW - timedelta(hours=h)).isoformat() for h in (1, 2, 30)]}
        h = supervisor.health(runs, R.agents(), NOW, "github")
        self.assertEqual(h["late"], ["freedom"])
        self.assertEqual(h["failing"], ["watcher"])
        self.assertFalse(h["ok"])
        self.assertEqual(h["ticks24h"], 3)                    # two in the last day plus the one running now

    def test_keepalive_once_a_month(self):
        d = tempfile.mkdtemp()
        outf = os.path.join(d, "out.txt")
        self.assertTrue(supervisor.keepalive(NOW, d, outf))
        self.assertFalse(supervisor.keepalive(NOW + timedelta(days=5), d, outf))
        self.assertTrue(supervisor.keepalive(NOW + timedelta(days=31), d, outf))
        with open(os.path.join(d, ".keepalive")) as f:
            self.assertEqual(f.read(), (NOW + timedelta(days=31)).date().isoformat() + "\n")
        with open(outf) as f:
            self.assertEqual(f.read(), "keepalive=true\n" * 2)


class FullTickTest(unittest.TestCase):
    def test_whole_crew_in_one_tick_writes_the_contract(self):
        st = LocalStore(tempfile.mkdtemp())
        seed(st)
        with mock.patch.object(freedom, "CAP", 4000):
            res = R.tick(st, "local", 20, now=NOW, out=io.StringIO())
        self.assertEqual(res["ran"], ["watcher", "habits", "freedom", "conductor", "supervisor"])
        runs = st.get(R.RUNS)
        self.assertEqual(set(runs), {"agents", "host", "at", "ticks"})
        for rec in runs["agents"].values():
            self.assertEqual(set(rec), {"at", "ms", "ok", "code", "every", "next", "fails"})
            self.assertTrue(rec["ok"], rec)
        self.assertEqual(set(st.get("crew/health.json")), {"at", "ok", "late", "failing", "host", "ticks24h"})
        self.assertEqual(set(st.get(R.PLAN)), {"at", "focus", "next", "agree", "sources"})
        for it in st.get(B.BOARD)["items"]:
            self.assertEqual(set(it), {"id", "agent", "at", "level", "kind", "line", "aedYear", "ttlH"})
        self.assertEqual(set(st.get(watcher.OUT)), {"at", "summaryAt", "fresh", "new"})
        self.assertTrue({"at", "days", "weekday", "evening", "delivery", "payday", "anomalies"} <= set(st.get(habits.OUT)))
        json.dumps(st.get(freedom.OUT))


if __name__ == "__main__":
    unittest.main()
