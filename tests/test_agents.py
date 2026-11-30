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
        self.assertEqual(n2, 68 * 3)                         # only the new settled days are learned; the overlap is not counted twice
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

    def test_today_and_unsettled_days_are_not_learned(self):
        _o, st, n = habits.analyse(summary(), PROFILE, {}, TODAY)
        self.assertEqual(n, 67 * 3)                          # not today, not the 2 days before it

    def test_late_bank_data_is_learned_once_it_arrives(self):
        rows = days(60, base=100.0, evening=20.0, delivery=10.0)
        for r in rows:                                          # a flat 100 a day, so the right mean is exactly 100
            r["spendAed"] = 100.0
        lagged = [dict(r, spendAed=0.0) if i >= 57 else r for i, r in enumerate(rows)]   # three quiet days: emails behind
        _o, st, n = habits.analyse({"days": lagged}, {}, {}, TODAY + timedelta(days=1))
        self.assertEqual(n, 0)                                  # the data looks behind: nothing is learned
        self.assertEqual(_o["learning"], "paused")
        out, st, n = habits.analyse({"days": rows}, {}, st, TODAY + timedelta(days=1))
        self.assertEqual(out["learning"], "on")
        self.assertEqual(n, 58 * 3)
        for i in range(7):
            self.assertAlmostEqual(habits.ew_view(st["wd%d" % i])[0], 100.0)       # the corrected days, not the zeros

    def test_payday_window_uses_real_dates(self):
        from datetime import date
        a = habits.after_payday
        self.assertEqual([a(date(2026, 12, d), 28) for d in (1, 2, 3)], [True, True, False])     # after a 30-day November
        self.assertEqual([a(date(2026, 3, d), 28) for d in (4, 5)], [True, False])               # after February
        self.assertTrue(a(date(2026, 2, 28), 31))                                                # paid on the last day of February
        self.assertTrue(a(date(2026, 12, 4), 30))
        self.assertFalse(a(date(2026, 12, 5), 30))
        self.assertFalse(a(date(2026, 12, 9), 10))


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

    def test_slow_saver_matches_the_knowledge_app(self):
        # Knowledge's money.freedom_sim(0, 1000, 1_500_000, 30) with 10,000 paths: reached 59.5%, yearsMid 36.1 (433 months),
        # yearsGood 27.7, yearsBad None. The crew must give the same answer (quantiles over the futures that get there).
        inp = dict(self.INP, invested=0, saving=1000, target=1_500_000, gap=0, age=30)
        q, se = freedom.summary_of(freedom.simulate(inp, 4000, "slow"))
        self.assertTrue(0.55 <= q["reached"] <= 0.65, q)
        self.assertTrue(420 <= q["p50"] <= 445, q)
        self.assertTrue(320 <= q["p10"] <= 345, q)
        self.assertIsNone(q["p90"])                                         # 10%+ never reach it within 45 years
        self.assertIsNotNone(se)
        never = {freedom.MAX_MONTHS + 1: 10}
        self.assertEqual(freedom.summary_of(never)[0], {"p10": None, "p50": None, "p90": None, "reached": 0.0})

    def test_inputs_are_rounded_to_significant_figures(self):
        self.assertEqual(freedom.sig(8642), 8640.0)
        self.assertEqual(freedom.sig(1_834_567), 1_830_000.0)
        self.assertEqual(freedom.sig(0), 0.0)
        a = freedom.plan_inputs(summary(investedAed=123_400), PROFILE, NOW)[0]
        b = freedom.plan_inputs(summary(investedAed=123_420), PROFILE, NOW)[0]
        self.assertEqual(freedom.inputs_hash(a), freedom.inputs_hash(b))   # small drift keeps the histogram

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
        items = watcher.checks(summary(), TODAY, NOW)
        kinds = {i["kind"]: i for i in items}
        self.assertEqual(set(kinds), {"due", "utilisation"})
        self.assertEqual(kinds["due"]["level"], "urgent")
        self.assertEqual(kinds["due"]["id"], "due-2026-03-11-0")
        self.assertIn("4,000 AED is due on 2026-03-11, and the last statement was not paid in full", kinds["due"]["line"])
        self.assertNotIn("tomorrow", kinds["due"]["line"])                     # a frozen 'tomorrow' would go stale
        self.assertEqual(kinds["due"]["ttlH"], 36)                             # gone at the end of the due day
        self.assertIn("90%", kinds["utilisation"]["line"])
        self.assertNotIn("expensive", kinds["utilisation"]["line"])
        stale = summary(freshness={"daysSinceLast": 5, "quietDays": 5})
        self.assertIn("data", {i["kind"] for i in watcher.checks(stale, TODAY, NOW)})
        paid = summary(cards=[{"owedAed": 4000, "dueDate": "2026-03-11", "paidInFull": True, "limitAed": 50000}])
        self.assertEqual(watcher.checks(paid, TODAY, NOW), [])
        unknown = summary(cards=[{"name": "Card C", "owedAed": 4000, "dueDate": "2026-03-11", "paidInFull": None, "limitAed": 50000}])
        due = watcher.checks(unknown, TODAY, NOW)[0]
        self.assertEqual(due["level"], "urgent")
        self.assertNotIn("not paid in full", due["line"])                       # no flag: no claim about the last statement
        self.assertIn("Pay it in full to keep it free", due["line"])
        self.assertEqual(watcher.until_end_of(TODAY, NOW), 12)
        self.assertEqual(watcher.until_end_of(TODAY - timedelta(days=1), NOW), 1.0)

    def test_fetch_refuses_redirects_and_keeps_the_token_home(self):
        import http.server
        import threading
        got = []

        class Elsewhere(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                got.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"averages": {}}')

            def log_message(self, *a):
                pass

        other = http.server.HTTPServer(("127.0.0.1", 0), Elsewhere)

        class Redirector(Elsewhere):
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:%d/steal" % other.server_port)
                self.end_headers()

        first = http.server.HTTPServer(("127.0.0.1", 0), Redirector)
        big = {"n": 0}

        class Big(Elsewhere):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"days": "' + b"x" * (watcher.MAX_BYTES + 10) + b'"}')
                big["n"] += 1

        third = http.server.HTTPServer(("127.0.0.1", 0), Big)
        for srv in (other, first, third):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with self.assertRaises(Exception):
                watcher.fetch_summary("http://127.0.0.1:%d/summary" % first.server_port, "t" * 40, timeout=5)
            self.assertEqual(got, [])                                        # the redirect was never followed
            with self.assertRaises(ValueError):
                watcher.fetch_summary("http://127.0.0.1:%d/summary" % third.server_port, "t" * 40, timeout=5)
            self.assertEqual(big["n"], 1)
            self.assertEqual(watcher.fetch_summary("http://127.0.0.1:%d/ok" % other.server_port, "t" * 40, timeout=5),
                             {"averages": {}})
            self.assertEqual(got, ["Bearer " + "t" * 40])
        finally:
            for srv in (other, first, third):
                srv.shutdown()
                srv.server_close()

    def test_watcher_no_longer_reposts_habits_anomalies(self):
        st = LocalStore(tempfile.mkdtemp())
        seed(st, summary(cards=[]))
        st.put(habits.OUT, {"anomalies": [{"day": "2026-03-09", "kind": "evening", "aed": 300.0, "z": 4.2, "median": 20.0,
                                           "sameWeekday": False}]})
        watcher.run(ctx_for(st, "watcher"))
        self.assertEqual([i for i in B.live(st.get(B.BOARD), NOW) if i["agent"] == "watcher" and i["kind"] == "evening"], [])

    def test_fetch_saves_only_a_newer_summary(self):
        st = LocalStore(tempfile.mkdtemp())
        seed(st)
        env = {"MONEY_SUMMARY_URL": "https://tracker.example/api/summary", "MONEY_AGENT_TOKEN": "t" * 40}
        newer = summary(asOf="2026-03-10T11:00:00+00:00", liquidAed=1)
        real_update = st.update

        def racing_update(path, fn, default=None):          # the app saves a still newer read between our fetch and our write
            if path == inputs.SUMMARY:
                st.put(inputs.SUMMARY, summary(asOf="2026-03-10T11:30:00+00:00", liquidAed=3))
            return real_update(path, fn, default)
        with mock.patch.dict(os.environ, env), mock.patch.object(watcher, "fetch_summary", return_value=newer), \
                mock.patch.object(st, "update", side_effect=racing_update):
            watcher.run(ctx_for(st, "watcher"))
        self.assertEqual(st.get(inputs.SUMMARY)["liquidAed"], 3)                  # the newer one is kept
        seed(st)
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
        self.assertAlmostEqual(by["evening"]["score"], round(math.log10(10) * 1.5, 4))
        self.assertAlmostEqual(by["cards"]["score"], round(math.log10(610), 4))
        self.assertEqual([r["level"] for r in ranked], ["urgent", "urgent", "watch"])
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

    def test_level_comes_before_money(self):
        sigs = [{"kind": "delivery", "level": "watch", "line": "d", "aedYear": 6000, "source": "knowledge"},
                {"kind": "delivery", "level": "watch", "line": "d", "aedYear": None, "source": "habits"},
                {"kind": "due", "level": "urgent", "line": "c", "aedYear": 0, "source": "watcher"},
                {"kind": "cards", "level": "urgent", "line": "i", "aedYear": 1000, "source": "knowledge"}]
        ranked = conductor.rank(sigs)
        self.assertEqual([r["kind"] for r in ranked], ["cards", "due", "delivery"])     # an urgent item with no money beats a watch

    def test_mirrored_rules_are_not_a_second_voice(self):
        sigs = [{"kind": "due", "level": "urgent", "line": "a", "aedYear": None, "source": "knowledge"},
                {"kind": "due", "level": "urgent", "line": "b", "aedYear": None, "source": "watcher"},
                {"kind": "data", "level": "note", "line": "c", "aedYear": None, "source": "watcher"}]
        by = {r["kind"]: r for r in conductor.rank(sigs)}
        self.assertEqual(by["due"]["agree"], 1)                  # the watcher applies the app's own rule to the same summary
        self.assertEqual(by["due"]["sources"], ["knowledge", "watcher"])
        self.assertEqual(by["data"]["agree"], 1)
        self.assertEqual(conductor.why(by["due"]), "1 agent flagged it")

    def test_old_knowledge_triage_is_left_out(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.LATEST, dict(LATEST, made=(NOW - timedelta(hours=20)).isoformat()))
        conductor.run(ctx_for(st, "conductor"))
        p = st.get(R.PLAN)
        self.assertEqual(p["focus"]["kind"], "calm")
        self.assertEqual(p["skipped"], ["knowledge:old"])
        st.put(inputs.LATEST, {k: v for k, v in LATEST.items() if k != "made"})
        conductor.run(ctx_for(st, "conductor"))
        self.assertEqual(st.get(R.PLAN)["skipped"], ["knowledge:undated"])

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
                           "conductor": {"at": (NOW - timedelta(minutes=5)).isoformat(), "fails": 0},
                           **{a: {"at": (NOW - timedelta(minutes=10)).isoformat(), "fails": 0}
                              for a in ("history", "checker", "market", "shifts", "forecast", "runway", "strategist", "goals", "invest",
                                        "coach")}},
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


def small_crew():
    """The whole crew with small path counts and no network, so a full tick takes seconds."""
    import contextlib
    from crew.agents import forecast, goals, invest, market, runway, strategist
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.object(goals, "CAP", 72 * 40))
    stack.enter_context(mock.patch.object(invest, "fetch", side_effect=OSError("offline")))
    stack.enter_context(mock.patch.object(freedom, "CAP", 4000))
    stack.enter_context(mock.patch.object(strategist, "CAP", 23 * 100))
    stack.enter_context(mock.patch.object(strategist, "AFF_PATHS", 50))
    stack.enter_context(mock.patch.object(runway, "PATHS", 1000))
    stack.enter_context(mock.patch.object(forecast, "PATHS", 500))
    stack.enter_context(mock.patch.object(market, "fetch", side_effect=OSError("offline")))
    return stack


class FullTickTest(unittest.TestCase):
    def test_whole_crew_in_one_tick_writes_the_contract(self):
        st = LocalStore(tempfile.mkdtemp())
        seed(st)
        with small_crew():
            res = R.tick(st, "local", 60, now=NOW, out=io.StringIO())
        self.assertEqual(res["ran"], ["history", "checker", "market", "watcher", "habits", "freedom", "shifts", "forecast", "runway",
                                      "strategist", "goals", "invest", "conductor", "coach", "supervisor"])
        runs = st.get(R.RUNS)
        self.assertEqual(set(runs), {"agents", "host", "at", "ticks"})
        for rec in runs["agents"].values():
            self.assertEqual(set(rec), {"at", "ms", "ok", "code", "every", "next", "fails"})
            self.assertTrue(rec["ok"], rec)
        self.assertEqual(runs["agents"]["market"]["code"], "fetch_failed")         # offline in tests: it says so and asks again soon
        self.assertEqual(set(st.get("crew/health.json")), {"at", "ok", "late", "failing", "host", "ticks24h"})
        self.assertEqual(set(st.get(R.PLAN)), {"at", "focus", "next", "agree", "sources", "skipped"})
        for it in st.get(B.BOARD)["items"]:
            self.assertEqual(set(it), {"id", "agent", "at", "level", "kind", "line", "aedYear", "ttlH"})
        self.assertEqual(set(st.get(watcher.OUT)), {"at", "summaryAt", "fresh", "new"})
        self.assertTrue({"at", "days", "weekday", "evening", "delivery", "payday", "anomalies"} <= set(st.get(habits.OUT)))
        json.dumps(st.get(freedom.OUT))
        self.assertEqual(set(st.get("crew/history/daily.json")), {"since", "days"})
        self.assertIsNone(st.get("crew/market/returns.json"))
        sg = st.get("crew/strategist/latest.json")
        self.assertIsNone(sg["needs"])
        self.assertIn("assumption", sg["method"])                                   # no market history: it says so
        self.assertEqual(len(sg["affordability"]), 5)
        self.assertTrue({"at", "paths", "payday", "daysLeft", "liquidAed", "pShort", "low", "needs"} <= set(st.get("crew/runway/latest.json")))
        self.assertEqual(set(st.get("crew/shifts/latest.json")) >= {"at", "series"}, True)
        self.assertTrue({"at", "model", "revision", "monthEnd", "rest", "exam", "shown"} <= set(st.get("crew/forecast/latest.json")))
        self.assertEqual(st.get(R.PLAN)["focus"]["kind"], "cards")                 # the app's urgent item still comes first


if __name__ == "__main__":
    unittest.main()
