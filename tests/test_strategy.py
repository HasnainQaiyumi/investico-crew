"""The shared engine (crew.sim), the strategist and the upgraded freedom agent, on made-up round numbers."""
import io
import json
import random
import tempfile
import time
import unittest
from unittest import mock

from crew import inputs, sim
from crew import runtime as R
from crew.agents import freedom, strategist
from crew.store import LocalStore
from fixtures import LATEST, NOW, PROFILE, returns_doc, summary


def ctx_for(st, agent, budget=5):
    return R.Ctx(st, NOW, "local", time.monotonic() + budget, None, agent, io.StringIO())


def seed(st, s=None, profile=PROFILE, latest=LATEST):
    st.put(inputs.SUMMARY, summary() if s is None else s)
    st.put(inputs.PROFILE, profile)
    st.put(inputs.LATEST, latest)


INP = {"invested": 20000.0, "cash": 2000.0, "spend": 6000.0, "saving": 3000.0, "target": 1_800_000.0,
       "debts": [[10000.0, 0.3], [5000.0, 0.1]], "pots": 54000.0, "ratios": [0.8, 1.0, 1.2], "shock": 0.03,
       "market": "logn:0.05:0.15", "model": "s1"}


class EngineTest(unittest.TestCase):
    def test_bootstrap_keeps_the_sample_mean_on_average(self):
        doc = returns_doc(240)
        m = sim.Market(doc["months"])
        mean = sum(r["stocks"] for r in doc["months"]) / 240
        w = sim.World(0, 0, 1, 1, 1)
        rng = random.Random(4)
        got = []
        for _ in range(400):
            f = sim.future(m, w, rng)
            f.grow(sim.MAX_MONTHS)
            got.extend(g - 1 for g in f.gs)
        self.assertEqual(len(got), 400 * sim.MAX_MONTHS)
        self.assertAlmostEqual(sum(got) / len(got), mean, delta=0.0006)        # the made-up mean is 0.005 a month
        cash = sum(r["cash"] for r in doc["months"]) / 240
        self.assertAlmostEqual(sum(sum(sim.future(m, w, rng).gc) - 48 for _ in range(200)) / (200 * 48), cash, places=9)

    def test_blocks_are_kept_together(self):
        doc = returns_doc(240)
        m = sim.Market(doc["months"])
        f = sim.future(m, sim.World(0, 0, 1, 1, 1), random.Random(9))
        f.grow(sim.MAX_MONTHS)
        index = {round(1 + r["stocks"], 9): i for i, r in enumerate(doc["months"][:6])}
        steps = [(index[round(b, 9)] - index[round(a, 9)]) % 6 for a, b in zip(f.gs, f.gs[1:])]
        jumps = sum(1 for d in steps if d != 1)
        self.assertTrue(20 < jumps < 70, jumps)        # about one new block in 12 months (5/6 of the jumps are visible)

    def test_a_future_is_the_same_whoever_walks_it_first(self):
        m, w = sim.Market(returns_doc()["months"]), strategist.world_of(INP)
        slow, fast = sim.Plan("slow", "", 0, sim.INF, invest=False), sim.Plan("fast", "", 1.0, 0.0)
        a = sim.future(m, w, random.Random(1))
        b = sim.future(m, w, random.Random(1))
        ra = (sim.walk(a, w, slow), sim.walk(a, w, fast))
        rb = (sim.walk(b, w, fast), sim.walk(b, w, slow))
        self.assertEqual(ra, rb[::-1])
        n = min(len(a.gs), len(b.gs))
        self.assertEqual(a.gs[:n], b.gs[:n])

    def test_common_random_numbers_identical_plans_score_the_same(self):
        pols = [sim.Plan("x", "x", 0.5, 18000), sim.Plan("y", "y", 0.5, 18000), sim.Plan("z", "z", 1.0, 0)]
        got = strategist.batch(sim.Market(), strategist.world_of(INP), pols, 60, "crn")
        self.assertEqual(got["x"], got["y"])
        self.assertNotEqual(got["x"], got["z"])
        p = strategist.policies(INP)
        ids = [q.id for q in p]
        self.assertIn("c0-k0", ids)
        res = strategist.batch(sim.Market(), strategist.world_of(INP), p, 40, "crn2")
        self.assertEqual(res["c0-k0"], res["all_in"])               # the same plan under two names: the same answer, exactly

    def test_card_interest_and_a_one_off_spend_cost_months(self):
        w0 = sim.World(0, 0, 6000, 3000, 300_000, [(20000, 0.0)])
        w1 = sim.World(0, 0, 6000, 3000, 300_000, [(20000, 0.3 / 12)])
        p = sim.Plan("a", "", 1.0, 0.0)
        m = sim.Market(None, vol=0.0)
        r0 = sim.walk(sim.future(m, w0, random.Random(1)), w0, p)
        r1 = sim.walk(sim.future(m, w1, random.Random(1)), w1, p)
        self.assertEqual(r0[2], 7)                                    # 20,000 at 3,000 a month, no interest
        self.assertGreater(r1[2], r0[2])                              # 30% a year makes it take longer
        self.assertGreater(r1[0], r0[0])
        later = sim.walk(sim.future(m, w0, random.Random(1)), w0, p, oneoff=30000)
        self.assertGreater(later[0], r0[0])

    def test_breach_rules(self):
        m = sim.Market(None, vol=0.0)
        w = sim.World(0, 0, 6000, 3000, 10**9, [(1000, 0.01)])
        self.assertFalse(sim.walk(sim.future(m, w, random.Random(1)), w, sim.Plan("n", "", 0, 0))[1])    # no cash, a card, all paid
        w = sim.World(0, 0, 6000, 9000, 10**9, [(4000, 0.0125)], shock_p=0.5)
        self.assertFalse(sim.walk(sim.future(m, w, random.Random(1)), w, sim.Plan("e", "", 0, 0))[1])    # saving pays emergencies
        w = sim.World(0, 1000, 6000, 3000, 10**9, [])
        self.assertTrue(sim.walk(sim.future(m, w, random.Random(1)), w, sim.Plan("o", "", 1, 0), oneoff=5000)[1])  # spend > cash
        w = sim.World(0, 30000, 6000, 3000, 10**9, [], shock_p=0.0)
        self.assertFalse(sim.walk(sim.future(m, w, random.Random(1)), w, sim.Plan("c", "", 1, 18000))[1])
        w = sim.World(0, 0, 6000, 3000, 10**9, [], shock_p=0.5)
        self.assertTrue(sim.walk(sim.future(m, w, random.Random(1)), w, sim.Plan("z", "", 1, 0))[1])     # an emergency with no cash

    def test_quantiles_count_never(self):
        q, reached = sim.quantiles({"100": 6, str(sim.MAX_MONTHS + 1): 4})
        self.assertEqual((q["p10"], q["p50"], q["p90"], reached), (100, 100, None, 0.6))


class StrategistTest(unittest.TestCase):
    def test_accumulates_resets_and_stops_at_the_cap(self):
        h = strategist.inputs_hash(INP)
        m = sim.Market()
        st, added = strategist.step(None, INP, h, 1e-6, m)
        self.assertEqual((st["paths"], added), (strategist.BATCH, strategist.BATCH))
        st, _ = strategist.step(st, INP, h, 1e-6, m)
        self.assertEqual(st["paths"], 2 * strategist.BATCH)
        direct = strategist.batch(m, strategist.world_of(INP), strategist.policies(INP), strategist.BATCH, "%s:%d" % (h, strategist.BATCH))
        first = strategist.batch(m, strategist.world_of(INP), strategist.policies(INP), strategist.BATCH, "%s:0" % h)
        self.assertEqual({int(k): v for k, v in st["res"]["avalanche"]["hist"].items()},
                         sim.merge(first["avalanche"][0], direct["avalanche"][0]))        # reproducible: seeds follow the path count
        other = dict(INP, saving=3500.0)
        st2, _ = strategist.step(st, other, strategist.inputs_hash(other), 1e-6, m)
        self.assertEqual(st2["paths"], strategist.BATCH)                                    # new inputs: start again
        npol = len(strategist.policies(INP))
        with mock.patch.object(strategist, "CAP", npol * (2 * strategist.BATCH + 30)):
            st3, a3 = strategist.step(st, INP, h, 10, m)
            self.assertEqual((st3["paths"], a3), (2 * strategist.BATCH + 30, 30))
            self.assertLessEqual(st3["paths"] * npol, strategist.CAP)
            st4, a4 = strategist.step(st3, INP, h, 10, m)
            self.assertEqual(a4, 0)

    def test_the_real_cap_is_a_million_futures(self):
        self.assertEqual(strategist.CAP, 1_000_000)
        self.assertLessEqual((strategist.CAP // len(strategist.policies(INP))) * len(strategist.policies(INP)), 1_000_000)

    def test_affordability_is_monotone(self):
        pol = next(p for p in strategist.policies(INP) if p.id == "avalanche")
        rows = strategist.affordability(sim.Market(), INP, "h", pol, paths=150)
        self.assertEqual([r["aed"] for r in rows], [5000, 10000, 25000, 50000, 100000])
        later = [r["monthsLater"] for r in rows]
        self.assertTrue(all(x is not None and x >= 0 for x in later), later)
        self.assertEqual(later, sorted(later))
        self.assertGreater(later[-1], later[0])
        self.assertTrue(all(r["breachDelta"] >= -0.02 for r in rows))

    def test_best_plan_respects_the_breach_limit_and_reads_plainly(self):
        h = strategist.inputs_hash(INP)
        st, _ = strategist.step(None, INP, h, 1e-6, sim.Market())
        st, _ = strategist.step(st, INP, h, 1e-6, sim.Market())
        rep = strategist.report(st, INP, NOW, sim.Market(), [])
        best = rep["best"]
        safe = [c for c in rep["compare"] if c["breach"] <= strategist.BREACH_MAX]
        if safe:
            self.assertLessEqual(best["breach"], strategist.BREACH_MAX)
        self.assertNotEqual(best["id"], "all_in")          # no cushion: an emergency bigger than a month's saving must be borrowed
        ids = [c["id"] for c in rep["compare"]]
        self.assertIn("now", ids)
        self.assertIn("all_in", ids)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(best), {"id", "name", "steps", "monthlyAed", "cardsClearMonths", "months", "reached", "breach",
                                     "soonerThanYours"})
        self.assertEqual(set(best["monthlyAed"]), {"cards", "cushion", "invest"})
        text = " ".join(best["steps"])
        self.assertIn("not a promise", text)
        for bad in ("None", "nan", "inf"):
            self.assertNotIn(bad, text)
        self.assertIn("simulated from history, not a promise", rep["method"])

    def test_run_writes_the_contract_and_needs(self):
        st = LocalStore(tempfile.mkdtemp())
        seed(st)
        st.put(sim.RETURNS, returns_doc())
        with mock.patch.object(strategist, "AFF_PATHS", 40), mock.patch.object(strategist, "CAP", 23 * 200):
            self.assertEqual(strategist.run(ctx_for(st, "strategist", budget=2))["code"], "reset")
            out = st.get(strategist.OUT)
            self.assertEqual(set(out), {"at", "paths", "policies", "method", "inputsHash", "best", "compare", "affordability",
                                        "needs"})
            self.assertIsNone(out["needs"])
            self.assertIn("stationary block bootstrap", out["method"])
            self.assertEqual(len(out["affordability"]), 5)
            for _ in range(60):
                code = strategist.run(ctx_for(st, "strategist", budget=2))["code"]
                if code == "full":
                    break
            self.assertEqual(code, "full")
            self.assertLessEqual(st.get(strategist.OUT)["paths"] * st.get(strategist.OUT)["policies"], 23 * 200)
            json.dumps(st.get(strategist.STATE))
        seed(st, summary(averages={"spendAed": 6000}, salary=None, flows=[]), profile={})
        strategist.run(ctx_for(st, "strategist"))
        self.assertEqual(st.get(strategist.OUT)["needs"], "salary")
        seed(st, summary(averages={"spendAed": 6000, "keptAed": 0, "inAed": 6000}, salary={"aed": 6000}), profile={})
        strategist.run(ctx_for(st, "strategist"))
        self.assertEqual(st.get(strategist.OUT)["needs"], "surplus")
        st.delete(inputs.SUMMARY)
        strategist.run(ctx_for(st, "strategist"))
        self.assertEqual(st.get(strategist.OUT)["needs"], "summary")

    def test_without_card_debt_the_grid_only_varies_the_cushion(self):
        inp = dict(INP, debts=[])
        ids = [p.id for p in strategist.policies(inp)]
        self.assertEqual(len(ids), 4 + 3)
        self.assertEqual(len(strategist.policies(INP)), 20 + 3)


class FreedomEngineTest(unittest.TestCase):
    def test_method_says_which_market(self):
        st = LocalStore(tempfile.mkdtemp())
        seed(st)
        with mock.patch.object(freedom, "CAP", 4000):
            freedom.run(ctx_for(st, "freedom", budget=1))
            self.assertIn("assumption of 5% a year", st.get(freedom.OUT)["method"])
            st.put(sim.RETURNS, returns_doc())
            self.assertEqual(freedom.run(ctx_for(st, "freedom", budget=1))["code"], "reset")     # a new market starts again
            self.assertIn("stationary block bootstrap", st.get(freedom.OUT)["method"])
            self.assertIn("real monthly US stock returns", st.get(freedom.OUT)["assumption"])   # no 5%/15% claim beside it
            self.assertNotIn("15% yearly swings", st.get(freedom.OUT)["assumption"])

    def test_card_cost_and_spending_swings_enter_the_inputs(self):
        inp, _ = freedom.plan_inputs(summary(), PROFILE, NOW)
        self.assertEqual(inp["debts"], [[4000.0, 0.15]])                 # 600 over 12 months on 4,000 owed
        self.assertIsNone(inp["ratios"])                                 # 70 days: not 6 complete months yet
        slow = dict(inp, debts=[[4000.0, 0.9]], gap=inp["gap"])
        fast_h = freedom.simulate(dict(inp, debts=[[4000.0, 0.0]]), 1, "a", vol=0.0)
        slow_h = freedom.simulate(slow, 1, "a", vol=0.0)
        self.assertGreaterEqual(min(slow_h), min(fast_h))


if __name__ == "__main__":
    unittest.main()
