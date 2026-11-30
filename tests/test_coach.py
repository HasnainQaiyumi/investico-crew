"""The coach (nudges, Thompson sampling, the effect ledger), the agents' scorecards and the habits agent's merchant drift.
Synthetic, made-up round numbers only."""
import io
import random
import tempfile
import time
import unittest
from collections import Counter
from datetime import date, timedelta

from crew import board as B
from crew import inputs, scorecard
from crew import runtime as R
from crew.agents import coach, forecast, habits, runway, strategist
from crew.store import LocalStore
from fixtures import NOW, PROFILE, TODAY, days, summary


def ctx_for(st, agent, plan=None, now=NOW):
    return R.Ctx(st, now, "local", time.monotonic() + 10, plan, agent, io.StringIO())


HABITS_DOC = {"at": NOW.isoformat(), "weekday": [{"day": d, "mean": 100.0} for d in range(7)],
              "delivery": {"mean": 10.0, "sd": 1.0}, "evening": {"mean": 20.0, "sd": 2.0}, "merchants": []}


def flat(n, end, spend=100.0, delivery=10.0, evening=20.0):
    return [{"day": (end - timedelta(days=n - 1 - i)).isoformat(), "spendAed": spend, "deliveryAed": delivery, "eveningAed": evening,
             "count": 1} for i in range(n)]


class BanditTest(unittest.TestCase):
    def test_converges_to_the_better_style_on_synthetic_feedback(self):
        p_win = {"cost": 0.7, "streak": 0.3, "plain": 0.2}
        rng = random.Random(7)
        outcomes, feedback, picks = [], {}, []
        for w in range(300):
            arms = coach.arms_of(outcomes, feedback)
            style = coach.choose(arms, "coach:week-%d" % w)
            picks.append(style)
            nid = "n%d" % w
            won = rng.random() < p_win[style]
            outcomes.append({"id": nid, "style": style, "effect": -0.1 if won else 0.1})
            feedback[nid] = True
        late = Counter(picks[-100:])
        self.assertGreater(late["cost"], 70, late)
        arms = {a["style"]: a for a in coach.arms_of(outcomes, feedback)}
        self.assertEqual(sum(a["tries"] for a in arms.values()), 300)
        self.assertGreater(arms["cost"]["tries"], arms["plain"]["tries"])

    def test_the_draw_is_reproducible_for_a_week(self):
        arms = [{"style": "cost", "tries": 3, "wins": 1}, {"style": "streak", "tries": 2, "wins": 1},
                {"style": "plain", "tries": 4, "wins": 2}]
        self.assertEqual(len({coach.choose(arms, "coach:2026-W11") for _ in range(20)}), 1)

    def test_a_win_needs_did_it_and_an_effect_the_right_way(self):
        out = [{"id": "a", "style": "cost", "effect": -0.2}, {"id": "b", "style": "cost", "effect": 0.3},
               {"id": "c", "style": "cost", "effect": -0.2}, {"id": "d", "style": "plain", "effect": None}]
        arms = {a["style"]: a for a in coach.arms_of(out, {"a": True, "b": True, "c": False, "d": True})}
        self.assertEqual((arms["cost"]["tries"], arms["cost"]["wins"]), (3, 1))
        self.assertEqual(arms["plain"]["tries"], 0)                    # no measured effect: not a try at all

    def test_newest_tap_wins(self):
        fb = coach.feedback_of({"items": [{"id": "x", "did": True, "at": "2026-03-02T00:00:00+00:00"},
                                          {"id": "x", "did": False, "at": "2026-03-01T00:00:00+00:00"},
                                          {"id": 5, "did": True}, {"id": "y", "did": "yes"}]})
        self.assertEqual(fb, {"x": True})


class CoachStepTest(unittest.TestCase):
    def setUp(self):
        self.st = LocalStore(tempfile.mkdtemp())

    def run_step(self, state, today, rows, feedback=None, plan=None, s=None):
        s = s or summary(today=today.isoformat(), days=[])
        return coach.step(state, plan=plan or {"focus": {"kind": "delivery", "line": "x"}, "next": []}, store=self.st, summary=s,
                          profile=PROFILE, latest={}, habits_doc=HABITS_DOC, rows=rows, feedback=feedback or {}, today=today,
                          now=NOW)

    def test_nudge_from_the_focus_with_a_measurable_target(self):
        rows = flat(60, TODAY - timedelta(days=1))
        st, doc, n = self.run_step({}, TODAY, rows)
        nd = doc["nudge"]
        self.assertEqual(set(nd), {"id", "kind", "style", "line", "since"})
        self.assertEqual((nd["kind"], nd["since"]), ("delivery", TODAY.isoformat()))
        self.assertIn(nd["style"], coach.STYLES)
        self.assertIn("56 AED", nd["line"])                           # a fifth under his usual week of 70 AED
        self.assertIn("70 AED", nd["line"])
        self.assertEqual(n["made"], 1)
        self.assertEqual(set(doc), {"at", "nudge", "arms", "scorecards", "ledger"})
        self.assertEqual(set(doc["ledger"][0]), {"id", "at", "kind", "style", "did", "effect"})
        st2, doc2, n2 = self.run_step(st, TODAY + timedelta(days=2), rows)   # same week: the same nudge, not a new one
        self.assertEqual(doc2["nudge"]["id"], nd["id"])
        self.assertEqual(n2["made"], 0)

    def test_falls_through_to_the_next_step_and_to_none(self):
        rows = flat(60, TODAY)
        plan = {"focus": {"kind": "subs", "line": "x"}, "next": [{"kind": "evening", "line": "y"}]}
        _st, doc, _n = self.run_step({}, TODAY, rows, plan=plan)
        self.assertEqual(doc["nudge"]["kind"], "evening")
        _st, doc, _n = self.run_step({}, TODAY, rows, plan={"focus": {"kind": "income", "line": "x"}, "next": []})
        self.assertIsNone(doc["nudge"])

    def test_no_effect_is_claimed_before_seven_settled_days(self):
        since = date(2026, 3, 9)                                       # a Monday
        st, _doc, _n = self.run_step({}, since, flat(60, since - timedelta(days=1)))
        e = st["kept"][0]
        for later in range(1, 9):                                      # the window ends since+6, settled only from since+9
            today = since + timedelta(days=later)
            rows = flat(60 + later, today, delivery=5.0)
            st, doc, n = self.run_step(st, today, rows)
            self.assertIsNone(st["kept"][0]["effect"], later)
            self.assertEqual(n["measured"], 0)
        today = since + timedelta(days=9)
        st, doc, n = self.run_step(st, today, flat(69, today, delivery=5.0), feedback={e["id"]: True})
        self.assertEqual(n["measured"], 1)
        self.assertEqual(st["kept"][0]["effect"], -0.5)               # 35 AED against his usual 70
        self.assertTrue(st["kept"][0]["closed"])
        led = {x["id"]: x for x in doc["ledger"]}[e["id"]]
        self.assertEqual((led["did"], led["effect"]), (True, -0.5))
        arms = {a["style"]: a for a in doc["arms"]}
        self.assertEqual((arms[e["style"]]["tries"], arms[e["style"]]["wins"]), (1, 1))

    def test_lagging_bank_data_is_never_read_as_cheap_days(self):
        since = date(2026, 3, 9)
        st, _doc, _n = self.run_step({}, since, flat(60, since - timedelta(days=1)))
        today = since + timedelta(days=10)
        rows = [dict(r, deliveryAed=0.0) if r["day"] >= (today - timedelta(days=5)).isoformat() else r
                for r in flat(70, today, delivery=10.0)]
        behind = summary(today=today.isoformat(), days=[], freshness={"daysSinceLast": 5, "quietDays": 5})
        st, _doc, n = self.run_step(st, today, rows, s=behind)
        self.assertEqual(n["measured"], 0)                             # its last days are the quiet ones: not known yet
        st, _doc, n = self.run_step(st, today, rows)                   # the same days once the bank data is not behind
        self.assertEqual(n["measured"], 1)

    def test_a_missing_day_means_no_effect_and_it_gives_up_after_four_weeks(self):
        since = TODAY
        st, _doc, _n = self.run_step({}, since, flat(60, since))
        rows = [r for r in flat(90, since + timedelta(days=40)) if r["day"] != (since + timedelta(days=3)).isoformat()]
        st, doc, n = self.run_step(st, since + timedelta(days=20), rows)
        self.assertIsNone(st["kept"][0]["effect"])
        st, doc, n = self.run_step(st, since + timedelta(days=29), rows)
        self.assertEqual(n["closed"], 1)
        self.assertTrue(st["kept"][0]["closed"])
        self.assertIsNone(st["kept"][0]["effect"])
        self.assertEqual(sum(a["tries"] for a in coach.arms_of(st["kept"][:1], {})), 0)   # closed unmeasured: never a try

    def test_ledger_is_capped(self):
        st = {}
        for w in range(40):
            today = TODAY + timedelta(days=7 * w)
            st, doc, _n = self.run_step(st, today, flat(60, today))
        self.assertEqual(len(doc["ledger"]), coach.LEDGER_MAX)
        self.assertEqual(doc["ledger"][0]["id"], "nudge-" + coach.week_id(TODAY + timedelta(days=7 * 39)))
        self.assertEqual(len(st["kept"]), 40)

    def test_category_target_and_its_week(self):
        mon = date(2026, 2, 2)
        weeks = [{"start": (mon + timedelta(days=7 * i)).isoformat(), "byCategory": {"Dining": 400.0}} for i in range(5)]
        s = summary(today="2026-03-04", days=[], weeks=weeks, categories=[{"category": "Dining", "monthlyAed": 1700}])
        today = date(2026, 3, 4)                                       # a Wednesday: its week starts next Monday, 9 March
        st, doc, _n = self.run_step({}, today, flat(60, today), plan={"focus": {"kind": "category", "line": "x"}, "next": []}, s=s)
        t = st["kept"][0]["target"]
        self.assertEqual((t["type"], t["name"], t["baseline"], t["aim"]), ("category", "Dining", 400.0, 320))
        s2 = dict(s, weeks=weeks + [{"start": "2026-03-09", "byCategory": {"Dining": 300.0}}])
        st, doc, n = self.run_step(st, date(2026, 3, 17), flat(60, date(2026, 3, 17)), s=s2)
        self.assertEqual(n["measured"], 0)                             # the week ended 15 March: not settled on the 17th
        st, doc, n = self.run_step(st, date(2026, 3, 18), flat(60, date(2026, 3, 18)), s=s2)
        self.assertEqual(st["kept"][0]["effect"], -0.25)

    def test_merchant_target_is_the_flag_the_plan_names(self):
        mon = date(2026, 2, 2)
        weeks = [{"start": (mon + timedelta(days=7 * i)).isoformat(), "byCategory": {"Dining": 400.0, "Shops": 200.0}}
                 for i in range(5)]
        s = summary(today="2026-03-04", days=[], weeks=weeks)
        hd = dict(HABITS_DOC, merchants=[{"name": "Alpha Cafe", "category": "Dining"}, {"name": "Beta Store", "category": "Shops"}])
        today = date(2026, 3, 4)
        for line, cat in (("Beta Store: 600 AED last month", "Shops"), ("something else", "Dining")):
            st, _doc, _n = coach.step({}, plan={"focus": {"kind": "merchant", "line": line}, "next": []}, store=self.st, summary=s,
                                      profile=PROFILE, latest={}, habits_doc=hd, rows=flat(60, today), feedback={}, today=today,
                                      now=NOW)
            self.assertEqual(st["kept"][0]["target"]["name"], cat)

    def test_cards_target_measured_from_its_own_debt_readings(self):
        s = summary(today=TODAY.isoformat(), days=[])
        debt = inputs.card_debt(s)
        self.assertGreater(debt, 0)
        st, doc, _n = self.run_step({}, TODAY, flat(60, TODAY), plan={"focus": {"kind": "cards", "line": "x"}, "next": []}, s=s)
        self.assertEqual(st["kept"][0]["target"]["type"], "cards")
        self.assertIn("costliest card", doc["nudge"]["line"])
        for k in range(1, 8):
            day = TODAY + timedelta(days=k)
            cards = [dict(c, owedAed=c["owedAed"] / 2) for c in s["cards"]]
            st, doc, n = self.run_step(st, day, flat(60, day), s=summary(today=day.isoformat(), days=[], cards=cards))
        self.assertEqual(st["kept"][0]["effect"], -0.5)

    def test_phrases_use_only_computed_figures(self):
        t = {"type": "series", "name": "delivery", "baseline": 700.0, "aim": 560}
        self.assertEqual(coach.phrase("plain", t), ("plain", "This week, keep food delivery under 560 AED (your usual week is about "
                                                             "700 AED)."))
        style, line = coach.phrase("cost", t, months=7)
        self.assertEqual(style, "cost")
        self.assertIn("about 7 months closer", line)
        self.assertEqual(coach.phrase("cost", t, months=None)[0], "plain")          # no figure: plain, recorded as plain
        self.assertIn("4 days in a row", coach.phrase("streak", t, streak=4)[1])
        self.assertIn("Start a run", coach.phrase("streak", t, streak=0)[1])

    def test_cost_months_on_the_plain_path(self):
        s = summary()
        t = {"type": "series", "name": "delivery", "baseline": 700.0, "aim": 560}
        m = coach.cost_months(t, s, PROFILE, {}, NOW)
        self.assertIsInstance(m, int)
        self.assertGreater(m, 0)
        self.assertEqual(m, coach.cost_months(t, s, PROFILE, {}, NOW))              # deterministic
        cards = coach.cost_months({"type": "cards", "baseline": 4000.0, "aim": None}, s, PROFILE, {}, NOW)
        self.assertTrue(cards is None or cards >= 1)

    def test_streak_counts_settled_days_under_usual(self):
        rows = flat(30, TODAY, delivery=5.0)
        rows[-6]["deliveryAed"] = 50.0                                 # the 6th day from the end broke it
        t = {"type": "series", "name": "delivery", "baseline": 70.0, "aim": 56}
        self.assertEqual(coach.streak_of(t, rows, {}, {}, TODAY, HABITS_DOC), 2)    # the last 3 days are not settled


class CoachRunTest(unittest.TestCase):
    def test_run_writes_the_contract_and_collects_scorecards(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.SUMMARY, summary())
        st.put(inputs.PROFILE, PROFILE)
        st.put(habits.OUT, HABITS_DOC)
        st.put("coach/feedback.json", {"items": [{"id": "nudge-x", "did": True, "at": NOW.isoformat()}]})
        for a in scorecard.AGENTS:
            doc = scorecard.load(st, a)
            scorecard.card(a, doc, lambda sc, n, h: "made up line", NOW)
            scorecard.save(st, a, doc)
        coach.run(ctx_for(st, "coach", plan={"focus": {"kind": "evening", "line": "x"}, "next": []}))
        out = st.get(coach.OUT)
        self.assertEqual(set(out), {"at", "nudge", "arms", "scorecards", "ledger"})
        self.assertEqual([s["agent"] for s in out["scorecards"]], list(scorecard.AGENTS))
        for s in out["scorecards"]:
            self.assertEqual(set(s), {"agent", "n", "hits", "line"})
        self.assertEqual([a["style"] for a in out["arms"]], list(coach.STYLES))
        self.assertEqual(out["nudge"]["kind"], "evening")


class ScorecardTest(unittest.TestCase):
    def test_runway_scores_a_pay_day_from_cash_readings(self):
        doc = scorecard.load(LocalStore(tempfile.mkdtemp()), "runway")
        pd = date(2026, 3, 25)
        for k, liquid in enumerate([500.0, 300.0, 100.0, -50.0, 200.0]):
            day = date(2026, 3, 20 + k)
            runway.score(doc, day, liquid, pd, 0.8 if k == 0 else 0.1, NOW)
        self.assertEqual(len(doc["predictions"]), 1)                      # one prediction per pay day: the first
        self.assertEqual(doc["predictions"][0]["pShort"], 0.8)
        runway.score(doc, pd, 2000.0, date(2026, 4, 25), 0.1, NOW)
        self.assertEqual(len(doc["scored"]), 1)
        s = doc["scored"][0]
        self.assertEqual((s["short"], s["said"], s["hit"]), (True, True, True))
        sc = scorecard.card("runway", doc, runway.card_line, NOW)
        self.assertEqual((sc["n"], sc["hits"]), (1, 1))

    def test_runway_drops_a_pay_day_with_no_reading_near_it(self):
        doc = scorecard.load(LocalStore(tempfile.mkdtemp()), "runway")
        runway.score(doc, date(2026, 3, 1), 500.0, date(2026, 3, 25), 0.1, NOW)
        runway.score(doc, date(2026, 3, 26), 500.0, date(2026, 4, 25), 0.1, NOW)
        self.assertEqual(len(doc["scored"]), 0)
        self.assertEqual(len(doc["predictions"]), 2)                      # still waiting (it may be filled in); dropped after 10 days
        runway.score(doc, date(2026, 4, 6), 500.0, date(2026, 4, 25), 0.1, NOW)
        self.assertEqual([p["key"] for p in doc["predictions"]], ["2026-04-25"])

    def test_forecast_scores_a_complete_month(self):
        doc = scorecard.load(LocalStore(tempfile.mkdtemp()), "forecast")
        early = {"month": "2026-02", "by": "tick", "monthEnd": {"p10": 2000, "p50": 2900, "p90": 3500}}
        forecast.score(doc, early, [], date(2026, 2, 3), NOW)
        later = {"month": "2026-02", "by": "ml", "monthEnd": {"p10": 2500, "p50": 2700, "p90": 2900}}
        forecast.score(doc, later, [], date(2026, 2, 10), NOW)          # the first copy from day 8 on replaces the early one
        forecast.score(doc, dict(later, monthEnd={"p10": 0, "p50": 1, "p90": 2}), [], date(2026, 2, 12), NOW)
        self.assertEqual(doc["predictions"][0]["p50"], 2700)
        rows = flat(28, date(2026, 2, 28))                                # 28 days x 100 AED = 2,800 AED
        forecast.score(doc, None, rows[:-1], date(2026, 3, 10), NOW)
        self.assertEqual(len(doc["scored"]), 0)                           # a day missing: not scored
        forecast.score(doc, None, rows, date(2026, 3, 10), NOW)
        s = doc["scored"][0]
        self.assertEqual((s["actual"], s["miss"], s["hit"]), (2800.0, 100.0, True))
        self.assertIn("100 AED", scorecard.card("forecast", doc, forecast.card_line, NOW)["line"])

    def test_habits_unusual_day_confirmed_or_not_once_late_items_arrive(self):
        doc = scorecard.load(LocalStore(tempfile.mkdtemp()), "habits")
        hi = {"day": "2026-03-01", "kind": "day", "aed": 900.0, "z": 8.0, "cut": 400.0}
        lo = {"day": "2026-03-02", "kind": "day", "aed": 0.0, "z": -4.0, "cut": 20.0}
        habits.score(doc, [hi, lo], [], date(2026, 3, 3), NOW)
        self.assertEqual(len(doc["predictions"]), 2)
        habits.score(doc, [hi, lo], [], date(2026, 3, 5), NOW)
        self.assertEqual(len(doc["predictions"]), 2)                      # recorded once, not again
        rows = [{"day": "2026-03-01", "spendAed": 880.0, "deliveryAed": 0, "eveningAed": 0, "count": 1},
                {"day": "2026-03-02", "spendAed": 95.0, "deliveryAed": 0, "eveningAed": 0, "count": 1}]
        habits.score(doc, [], rows, date(2026, 3, 9), NOW)
        got = {p["day"]: p["hit"] for p in doc["scored"]}
        self.assertEqual(got, {"2026-03-01": True, "2026-03-02": False})   # the zero day was late items, not a real low

    def test_habits_anomaly_carries_its_cut(self):
        xs = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        cut = habits.z_cut(20, xs)
        self.assertAlmostEqual(habits.robust_z(cut, xs), habits.Z_CUT)

    def test_strategist_saving_checked_against_the_month(self):
        doc = scorecard.load(LocalStore(tempfile.mkdtemp()), "strategist")
        strategist.score(doc, 9000, summary(flows=[]), date(2026, 1, 20), NOW)
        strategist.score(doc, 1, summary(flows=[]), date(2026, 1, 25), NOW)   # the first record for the month stands
        self.assertEqual(doc["predictions"][0]["savingAed"], 9000)
        flows = [{"month": "2026-02", "inAed": 20000, "spendAed": 9000, "sentOutAed": 2000}]
        strategist.score(doc, 9000, summary(flows=flows), date(2026, 3, 2), NOW)
        self.assertEqual((doc["scored"][0]["keptAed"], doc["scored"][0]["hit"]), (9000.0, True))


class MerchantTest(unittest.TestCase):
    def test_pace_last_month_and_new_recurring(self):
        ms = [{"name": "Pace Place", "category": "Dining", "monthlyAed": 500, "lastMonthAed": 500, "thisMonthAed": 400, "count3m": 9},
              {"name": "Last Shop", "category": "Shops", "monthlyAed": 600, "lastMonthAed": 900, "thisMonthAed": 0, "count3m": 6},
              {"name": "New Box", "category": "Subs", "monthlyAed": 30, "lastMonthAed": 90, "thisMonthAed": 90, "count3m": 1},
              {"name": "Small Rise", "category": "Dining", "monthlyAed": 100, "lastMonthAed": 200, "thisMonthAed": 50, "count3m": 4},
              {"name": "Steady", "category": "Dining", "monthlyAed": 500, "lastMonthAed": 520, "thisMonthAed": 160, "count3m": 9}]
        flags = {f["name"]: f["kind"] for f in habits.merchant_flags({"merchants": ms}, TODAY)}
        self.assertEqual(flags, {"Pace Place": "pace", "Last Shop": "last", "New Box": "new"})   # 10 March: 400 -> 1,240 a month
        early = {f["name"] for f in habits.merchant_flags({"merchants": ms}, date(2026, 3, 3))}
        self.assertNotIn("Pace Place", early)                              # too early in the month for a pace

    def test_posted_once_as_watch_and_kept_in_the_file(self):
        st = LocalStore(tempfile.mkdtemp())
        ms = [{"name": "Pace Place", "category": "Dining", "monthlyAed": 500, "lastMonthAed": 500, "thisMonthAed": 400}]
        st.put(inputs.SUMMARY, summary(merchants=ms))
        st.put(inputs.PROFILE, PROFILE)
        habits.run(ctx_for(st, "habits"))
        habits.run(ctx_for(st, "habits"))
        items = [i for i in B.live(st.get(B.BOARD), NOW) if i["kind"] == "merchant"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["level"], "watch")
        self.assertIn("Pace Place", items[0]["line"])
        self.assertNotIn("Pace", items[0]["id"])
        self.assertEqual(st.get(habits.OUT)["merchants"][0]["kind"], "pace")


if __name__ == "__main__":
    unittest.main()
