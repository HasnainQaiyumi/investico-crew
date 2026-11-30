"""His monthly plan: how inputs read it, the checker's rows, the strategist's 'yours' policy and the conductor. Made-up round numbers."""
import io
import random
import tempfile
import time
import unittest

from crew import board as B
from crew import inputs, sim
from crew import runtime as R
from crew.agents import checker, conductor, strategist
from crew.store import LocalStore
from fixtures import NOW, TODAY, summary

PLAN = {"salaryAed": 20000, "payDay": 25, "rentAed": 3000, "dailyAed": 100, "otherAed": 2000, "investAed": 5000,
        "at": "2026-03-01T00:00:00+00:00"}
FLOWS = [{"month": "2026-02", "inAed": 20000, "spendAed": 9000, "sentOutAed": 2000, "keptAed": 9000},
         {"month": "2026-03", "inAed": 0, "spendAed": 2000, "sentOutAed": 500, "keptAed": 0}]
OBS = {"2026-01-31": {"inv": 20000, "owed": 4000}, "2026-02-08": {"inv": 20000, "owed": 3000},
       "2026-02-28": {"inv": 20000, "owed": 4000}, "2026-03-10": {"inv": 20000, "owed": 4000}}


def ctx_for(st, agent, budget=5):
    return R.Ctx(st, NOW, "local", time.monotonic() + budget, None, agent, io.StringIO())


class PlanInputsTest(unittest.TestCase):
    def test_income_precedence(self):
        prof = {"plan": PLAN, "salary": {"aed": 15000, "payDay": 1}}
        self.assertEqual(inputs.income(summary(), prof)["source"], "declared")
        s = summary(salary=None, salaryDetected={"aed": 18000, "payDay": 27})
        self.assertEqual(inputs.income(s, prof)["source"], "detected")
        s = summary(salary=None, salaryDetected=None)
        self.assertEqual(inputs.income(s, prof), {"aed": 20000.0, "payDay": 25, "source": "plan"})
        self.assertEqual(inputs.income(s, {"salary": {"aed": 15000, "payDay": 1}})["source"], "setup")
        self.assertEqual(inputs.pay_day(s, prof), 25)
        self.assertEqual(inputs.monthly_saving(dict(s, averages={"spendAed": 6000, "sentOutAed": 1000}), prof), 13000)

    def test_planned_spending_and_bad_plans(self):
        self.assertAlmostEqual(inputs.planned_spend(inputs.plan_of({"plan": PLAN})), 3000 + 100 * 30.4 + 2000)
        for bad in ({}, {"plan": "x"}, {"plan": dict(PLAN, salaryAed=50)}, {"plan": dict(PLAN, rentAed=-1)},
                    {"plan": dict(PLAN, investAed="5000")}, {"plan": dict(PLAN, dailyAed=True)}):
            self.assertIsNone(inputs.plan_of(bad), bad)
        self.assertIsNone(inputs.plan_of({"plan": dict(PLAN, payDay=40)})["payDay"])
        self.assertEqual(inputs.plan_of({"plan": {"salaryAed": 20000}})["investAed"], 0.0)       # a missing figure counts as 0


class CheckerRowsTest(unittest.TestCase):
    def rows(self, s=None, obs=None, profile=None):
        s = s or summary(flows=FLOWS)
        return checker.check(s, {"plan": PLAN} if profile is None else profile, [], OBS if obs is None else obs, TODAY)

    def test_last_month_against_the_plan(self):
        doc = self.rows()
        self.assertEqual(doc["month"], "2026-02")
        self.assertIsNone(doc["needs"])
        by = {r["kind"]: r for r in doc["rows"]}
        self.assertEqual([r["kind"] for r in doc["rows"]], ["spend", "invest", "transfers", "cards"])
        self.assertEqual((by["spend"]["planned"], by["spend"]["actual"], by["spend"]["gap"]), (8040, 9000, 960))
        self.assertIn("over your plan", by["spend"]["line"])
        self.assertEqual((by["invest"]["planned"], by["invest"]["actual"], by["invest"]["gap"]), (5000, 0, -5000))
        self.assertIn("market moves included", by["invest"]["line"])
        self.assertEqual(by["transfers"]["actual"], 2000)
        self.assertIn("About 10% of your salary", by["transfers"]["line"])
        self.assertEqual((by["cards"]["actual"], by["cards"]["gap"]), (4000, 0))           # Card A only, at Feb's end against Jan's
        self.assertIn("at the end of February 2026", by["cards"]["line"])
        for r in doc["rows"]:
            self.assertEqual(set(r), {"kind", "planned", "actual", "gap", "line"})
        so = doc["soFar"]
        self.assertEqual((so["month"], so["days"], so["daysInMonth"]), ("2026-03", 10, 31))
        sp = so["rows"][0]
        self.assertEqual((sp["planned"], sp["actual"]), (round(8040 * 10 / 31), 2000))
        self.assertEqual((so["rows"][3]["actual"], so["rows"][3]["gap"]), (4000, 1000))  # the month so far: now against Feb 8
        self.assertEqual([f["kind"] for f in doc["flags"]], ["plan_invest"])              # 9,000 is not 25% over 8,040
        self.assertEqual(doc["flags"][0]["aedYear"], 600)                                  # what the cards cost over 12 months

    def test_spending_well_over_the_plan_is_flagged(self):
        flows = [dict(FLOWS[0], spendAed=11000), FLOWS[1]]
        doc = self.rows(summary(flows=flows), obs={**OBS, "2026-02-28": {"inv": 26000, "owed": 4000}})
        self.assertEqual([f["kind"] for f in doc["flags"]], ["plan_spend"])               # invested 6,000: no invest flag
        self.assertIn("37% over", doc["flags"][0]["line"])

    def test_card_row_is_the_month_end_not_today(self):
        obs = {"2026-01-31": {"inv": 20000, "owed": 6000}, "2026-02-27": {"inv": 20000, "owed": 5000},
               "2026-03-10": {"inv": 20000, "owed": 4000}}
        cards = self.rows(obs=obs)["rows"][3]
        self.assertEqual((cards["actual"], cards["gap"]), (5000, -1000))
        self.assertIn("1,000 AED less than a month before", cards["line"])
        cards = self.rows(obs={"2026-03-10": {"inv": 20000, "owed": 4000}})["rows"][3]
        self.assertIsNone(cards["actual"])
        self.assertIn("not seen", cards["line"])

    def test_invest_flag_only_when_the_market_cannot_explain_it(self):
        def inv_flags(start, stop):
            obs = {**OBS, "2026-01-31": {"inv": start, "owed": 4000}, "2026-02-28": {"inv": stop, "owed": 4000}}
            return [f for f in self.rows(obs=obs)["flags"] if f["kind"] == "plan_invest"]
        # he invested 5,000 but the market fell about 6%: the total went down 1,000. Not a claim that nothing went in.
        self.assertEqual(inv_flags(100000, 99000), [])
        doc = self.rows(obs={**OBS, "2026-01-31": {"inv": 100000, "owed": 4000}, "2026-02-28": {"inv": 99000, "owed": 4000}})
        inv = doc["rows"][1]
        self.assertEqual(inv["actual"], -1000)
        self.assertIn("went down by 1,000 AED", inv["line"])
        self.assertIn("market moves included", inv["line"])
        self.assertEqual(inv_flags(100000, 112000), [])                                    # a big rise: no flag either way
        self.assertEqual(inv_flags(100000, 80000), [])                                     # a big fall: no flag
        flat = inv_flags(100000, 100300)                                                   # barely moved: worth a look
        self.assertEqual(len(flat), 1)
        self.assertIn("barely moved", flat[0]["line"])
        self.assertIn("may not have gone in", flat[0]["line"])
        self.assertNotIn("nothing reached", flat[0]["line"])

    def test_not_seen_and_needs(self):
        doc = self.rows(obs={"2026-03-10": {"inv": 20000, "owed": 4000}})
        inv = doc["rows"][1]
        self.assertIsNone(inv["actual"])
        self.assertIn("not seen", inv["line"])
        self.assertIsNone(doc["rows"][3]["gap"])
        self.assertEqual(doc["flags"], [])
        doc = self.rows(profile={})
        self.assertEqual(doc["needs"], "plan")
        self.assertIsNone(doc["rows"][0]["planned"])
        self.assertEqual(doc["flags"], [])
        nothing_owed = summary(flows=FLOWS, cards=[])
        self.assertEqual(self.rows(nothing_owed)["flags"], [])                             # no card debt: no invest flag
        no_flow = self.rows(summary(flows=[]))["rows"]
        self.assertIsNone(no_flow[2]["actual"])

    def test_readings_kept_for_seventy_days(self):
        obs = checker.remember({"2025-12-01": {"inv": 1, "owed": 1}, "2026-03-09": {"inv": 1, "owed": 2}}, TODAY, 5.0, 3.0)
        self.assertEqual(sorted(obs), ["2026-03-09", "2026-03-10"])
        self.assertEqual(obs["2026-03-10"], {"inv": 5.0, "owed": 3.0})
        self.assertEqual(checker.remember(None, TODAY, None, 0.0)["2026-03-10"], {"owed": 0.0})


class CheckerRunTest(unittest.TestCase):
    def test_run_writes_posts_and_the_conductor_scores_it(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.SUMMARY, summary(flows=FLOWS))
        st.put(inputs.PROFILE, {"plan": PLAN})
        st.put("crew/checker/state.json", {"obs": OBS})
        self.assertEqual(checker.run(ctx_for(st, "checker"))["code"], "ok")
        out = st.get(checker.OUT)
        self.assertEqual(set(out), {"at", "month", "rows", "soFar", "flags", "needs", "method"})
        items = st.get(B.BOARD)["items"]
        self.assertEqual([(i["kind"], i["level"]) for i in items], [("plan_invest", "watch")])
        self.assertEqual(checker.run(ctx_for(st, "checker"))["code"], "ok")
        self.assertEqual(len(st.get(B.BOARD)["items"]), 1)                                 # said once
        sig = [s for s in conductor.analyst_signals(st, NOW) if s["source"] == "checker"]
        self.assertEqual([s["kind"] for s in sig], ["plan_invest"])
        ranked = conductor.rank(conductor.signals(B.live(st.get(B.BOARD), NOW), None, sig))
        self.assertEqual(ranked[0]["kind"], "plan_invest")
        self.assertEqual(ranked[0]["agree"], 1)                                            # the board item and the file: one voice
        st.put(inputs.PROFILE, {})
        self.assertEqual(checker.run(ctx_for(st, "checker"))["code"], "needs_plan")
        st.delete(inputs.SUMMARY)
        self.assertEqual(checker.run(ctx_for(st, "checker"))["code"], "needs_summary")


class ConductorPlanKindsTest(unittest.TestCase):
    """The app's plan check (triage kind 'plan'), the strategist's first step and the checker's flags."""
    def test_two_plan_checks_agree_and_the_strategist_stays_apart(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(conductor.CHECKER, {"at": NOW.isoformat(), "flags": [
            {"kind": "plan_spend", "level": "watch", "aedYear": None, "line": "You spent 9,000 AED in October 2026, 30% over your plan."}]})
        st.put(conductor.STRATEGIST, {"at": NOW.isoformat(), "paths": 1000, "policies": 23,
                                      "best": {"steps": ["Put about 1,000 AED a month on the card until it is clear."]}})
        rows = [{"kind": "spend", "large": True, "gap": 2000, "line": "You planned to spend about 7,000 AED a month; your cards and accounts show about 9,000 AED."},
                {"kind": "invest", "large": False, "gap": -100, "line": "You planned to invest 5,000 AED a month; ..."}]
        triage = [{"kind": "plan", "level": "watch", "aedYear": None, "line": "You spent 9,000 AED in October against your plan..."}]
        ranked = conductor.rank(conductor.signals([], triage, conductor.analyst_signals(st, NOW), rows))
        by = {r["kind"]: r for r in ranked}
        self.assertNotIn("plan", by)
        self.assertEqual(by["plan_spend"]["agree"], 2)
        self.assertEqual(by["plan_spend"]["sources"], ["checker", "knowledge"])
        self.assertEqual(by["order"]["agree"], 1)
        self.assertEqual(by["order"]["sources"], ["strategist"])
        self.assertNotIn("plan_invest", by)                                                 # a row that is not large adds nothing
        plan = conductor.make_plan(ranked, NOW)
        self.assertEqual(plan["focus"]["kind"], "order")                                  # nothing urgent: the strategist's step
        self.assertEqual([n["kind"] for n in plan["next"]], ["plan_spend"])

    def test_plan_item_without_rows_keeps_its_own_kind(self):
        triage = [{"kind": "plan", "level": "note", "aedYear": None, "line": "Your plan vs what happened."}]
        self.assertEqual([s["kind"] for s in conductor.signals([], triage)], ["plan_check"])
        self.assertEqual([s["kind"] for s in conductor.signals([], [dict(triage[0], kind="myplan")])], ["plan_check"])
        self.assertEqual(conductor.plan_rows_of({"plan": {"rows": [{"kind": "spend"}, "x"]}}), [{"kind": "spend"}])
        self.assertEqual(conductor.plan_rows_of({"plan": None}), [])

    def test_run_reads_the_rows_from_latest(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.LATEST, {"made": NOW.isoformat(), "triage": [{"kind": "plan", "level": "watch", "aedYear": None, "line": "x"}],
                               "plan": {"rows": [{"kind": "invest", "large": True, "line": "You planned to invest 5,000 AED a month."}]}})
        conductor.run(ctx_for(st, "conductor"))
        p = st.get(R.PLAN)
        self.assertEqual(p["focus"]["kind"], "plan_invest")
        self.assertEqual(p["focus"]["line"], "You planned to invest 5,000 AED a month.")


INP = {"invested": 0.0, "cash": 0.0, "spend": 6000.0, "saving": 4000.0, "target": 1_800_000.0, "debts": [[20000.0, 0.18]],
       "pots": 0.0, "ratios": None, "shock": 0.03, "market": "logn:0.05:0.15", "model": "t", "yours": 4000.0}


class YoursPolicyTest(unittest.TestCase):
    def test_yours_is_a_policy_only_with_a_plan(self):
        self.assertIn("yours", [p.id for p in strategist.policies(INP)])
        self.assertNotIn("yours", [p.id for p in strategist.policies(dict(INP, yours=None))])
        prof = {"plan": PLAN}
        inp, _ = strategist.plan_inputs(summary(), prof, NOW)
        self.assertEqual(inp["yours"], 5000.0)
        self.assertIsNone(strategist.plan_inputs(summary(), {}, NOW)[0]["yours"])

    def test_invests_the_fixed_amount_capped_and_keeps_the_rest_in_cash(self):
        m = sim.Market(None, vol=0.0, ret=0.0)
        w = sim.World(0, 0, 6000, 3000, 2000, [])
        p = sim.Plan("yours", "", share=0.0, cushion=sim.INF, excess=False, fixed=1000)
        self.assertEqual(sim.walk(sim.future(m, w, random.Random(1)), w, p)[0], 1)           # 1,000 invested + 2,000 cash
        w = sim.World(0, 0, 6000, 3000, 10**9, [])
        self.assertEqual(strategist.first_month(w, p), {"cards": 0, "cushion": 2000, "invest": 1000})
        big = sim.Plan("yours", "", share=0.0, cushion=sim.INF, excess=False, fixed=5000)
        self.assertEqual(strategist.first_month(w, big), {"cards": 0, "cushion": 0, "invest": 3000})
        wd = sim.World(0, 0, 6000, 3000, 10**9, [(12000, 0.12 / 12)])
        self.assertEqual(strategist.first_month(wd, big), {"cards": 120, "cushion": 0, "invest": 2880})   # interest only on the card

    def test_investing_first_with_an_expensive_card_loses_to_avalanche_in_the_median(self):
        pols = [p for p in strategist.policies(INP) if p.id in ("avalanche", "yours")]
        got = strategist.batch(sim.Market(), strategist.world_of(INP), pols, 400, "same-futures")
        q = {pid: sim.quantiles(r[0])[0]["p50"] for pid, r in got.items()}
        self.assertLess(q["avalanche"], q["yours"])
        again = strategist.batch(sim.Market(), strategist.world_of(INP), pols, 400, "same-futures")
        self.assertEqual(got, again)                                                          # the same futures for both

    def test_a_plan_that_invests_nothing(self):
        names = {p.id: p.name for p in strategist.policies(dict(INP, yours=0.0))}
        self.assertIn("invest nothing", names["yours"])
        self.assertNotIn("0 AED", names["yours"])
        h = strategist.inputs_hash(dict(INP, yours=0.0))
        st, _ = strategist.step(None, dict(INP, yours=0.0), h, 1e-6, sim.Market())
        rep = strategist.report(st, dict(INP, yours=0.0), NOW, sim.Market(), [])
        self.assertFalse(any("investing first" in s for s in rep["best"]["steps"]))
        self.assertGreater(rep["best"]["soonerThanYours"], 0)
        self.assertTrue(any("sooner than your own plan, in the middle future" in s for s in rep["best"]["steps"]))

    def test_report_says_how_much_sooner_than_yours(self):
        h = strategist.inputs_hash(INP)
        st, _ = strategist.step(None, INP, h, 1e-6, sim.Market())
        st, _ = strategist.step(st, INP, h, 1e-6, sim.Market())
        rep = strategist.report(st, INP, NOW, sim.Market(), [])
        ids = [c["id"] for c in rep["compare"]]
        self.assertIn("yours", ids)
        yours = next(c for c in rep["compare"] if c["id"] == "yours")
        self.assertEqual(yours["soonerThanYours"], 0)
        best = rep["best"]
        self.assertNotEqual(best["id"], "yours")
        self.assertEqual(best["soonerThanYours"], yours["p50"] - best["months"]["p50"])
        self.assertGreater(best["soonerThanYours"], 0)
        self.assertTrue(any("months sooner than your own plan (investing first while the cards charge interest)" in s for s in best["steps"]))
        for c in rep["compare"]:
            self.assertIn("soonerThanYours", c)


if __name__ == "__main__":
    unittest.main()
