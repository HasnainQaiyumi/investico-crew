"""The multi-goal optimizer (crew.sim walk_goals, the goals agent), the investing agent and their conductor signals, on made-up
round numbers and stand-in prices (no network)."""
import io
import json
import random
import tempfile
import time
import unittest
from datetime import timedelta
from unittest import mock

from crew import inputs, sim
from crew import runtime as R
from crew.agents import conductor, goals, invest
from crew.store import LocalStore
from fixtures import LATEST, NOW, PROFILE, returns_doc, summary


def ctx_for(st, agent, budget=5):
    return R.Ctx(st, NOW, "local", time.monotonic() + budget, None, agent, io.StringIO())


WEDDING_PROFILE = dict(PROFILE, answers={"family_risk": "Not sure", "wedding": "Within a year, modest"},
                       at=(NOW - timedelta(days=60)).isoformat())
PLAN = {"salaryAed": 20000, "payDay": 10, "rentAed": 3000, "dailyAed": 50, "otherAed": 1000, "investAed": 2000,
        "at": NOW.isoformat()}


def world(cash=10000.0, debts=((10000.0, 0.02),), saving=5000.0, ratios=(0.8, 1.0, 1.2), shock=0.03):
    return sim.World(20000, cash, 6000, saving, 1_800_000, list(debts), list(ratios) if ratios else None, shock)


def gworld(**kw):
    wat = kw.pop("wedding_at", 10)
    tg = kw.pop("targets", {"cushion": 36000, "family": 18000, "wedding": 50000})
    return sim.GoalWorld(world(**kw), tg, None, wat, 12)


def run_splits(g, splits, n=120, seed="mono", market=None):
    dated = ["cards", "wedding"] if g.w.debts else ["wedding"]
    return goals.batch(market or sim.Market(), g, splits, n, seed, dated)


def p_on(res, goal, n):
    return res["on"][goal] / n


def median(res, goal):
    return sim.quantiles(res["hist"][goal])[0]["p50"]


class ShareOutTest(unittest.TestCase):
    def test_each_place_takes_its_share_and_the_rest_flows_on_in_order(self):
        sp = sim.Split("a", "", cards=0.5, cushion=0.25)
        c, got, inv, cash = sim.share_out(1000, sp, 200, [100, 1000, 1000])
        self.assertEqual((c, got, inv, cash), (200, [100, 450, 0.0], 250, 0.0))        # cards full -> cushion full -> family
        c, got, inv, cash = sim.share_out(1000, sp, 0, [0, 0, 0])
        self.assertEqual((c, got, inv), (0.0, [0.0, 0.0, 0.0], 1000))                     # nowhere to go: all invested
        mine = sim.Split("y", "", fixed=300, rest_cash=True)
        self.assertEqual(sim.share_out(1000, mine, 500, [200, 100, 0]), (0.0, [200, 100, 0.0], 300, 400))
        self.assertEqual(sim.share_out(100, mine, 0, [0, 0, 0]), (0.0, [0.0, 0.0, 0.0], 100, 0.0))

    def test_first_split_pays_interest_first(self):
        g = gworld()
        s = sim.first_split(g, sim.Split("c", "", cards=1.0))
        self.assertEqual(s["cards"], 5000)                                   # 200 interest + all the rest on top
        s = sim.first_split(g, sim.Split("i", ""))
        self.assertEqual((s["cards"], s["invest"]), (200, 4800))
        self.assertEqual(sum(s.values()), 5000)


class OptimizerTest(unittest.TestCase):
    def test_more_money_to_a_goal_never_lowers_its_own_chance(self):
        g = gworld(saving=7000.0)                                            # enough that the wedding is sometimes on time
        n = 120
        for goal, kw in (("cards", "cards"), ("wedding", "wedding")):
            sps = [sim.Split("s%d" % q, "", **{kw: q / 4, "cushion": 0.0}) for q in range(4)]
            res = run_splits(g, sps, n)
            ps = [p_on(res[p.id], goal, n) for p in sps]
            self.assertEqual(ps, sorted(ps), (goal, ps))
            self.assertGreater(ps[-1], ps[0], goal)
        for goal in ("cushion", "family"):
            sps = [sim.Split("s%d" % q, "", **{goal: q / 4}) for q in range(4)]
            res = run_splits(g, sps, n)
            ms = [median(res[p.id], goal) or sim.MAX_MONTHS + 1 for p in sps]
            self.assertEqual(ms, sorted(ms, reverse=True), (goal, ms))

    def test_common_random_numbers(self):
        g = gworld()
        a, b, c = sim.Split("a", "", cards=0.25, wedding=0.5), sim.Split("b", "", cards=0.25, wedding=0.5), sim.Split("c", "")
        res = run_splits(g, [a, b, c], 80, market=sim.Market(returns_doc()["months"]))
        self.assertEqual(res["a"], res["b"])                                 # the same split under two names: exactly the same
        self.assertNotEqual(res["a"], res["c"])
        again = run_splits(g, [c, a], 80, market=sim.Market(returns_doc()["months"]))
        self.assertEqual(again["a"], res["a"])                               # the order of the splits does not change the futures

    def test_an_unsaved_wedding_is_paid_from_the_pots_or_borrowed(self):
        g = gworld(cash=0.0, debts=(), saving=3000.0, ratios=None, shock=0.0)
        m = sim.Market(None, vol=0.0)
        res, breached = sim.walk_goals(sim.future(m, g.w, random.Random(1)), g, sim.Split("i", ""))
        self.assertIsNone(res[3])
        self.assertTrue(breached)                                            # 50,000 due in month 10 with nothing saved
        res, breached = sim.walk_goals(sim.future(m, g.w, random.Random(1)), g, sim.Split("w", "", wedding=1.0))
        self.assertIsNone(res[3])                                            # 3,000 x 10 is not 50,000 either
        self.assertTrue(breached)
        g = gworld(cash=0.0, debts=(), saving=6000.0, ratios=None, shock=0.0)
        res, breached = sim.walk_goals(sim.future(m, g.w, random.Random(1)), g, sim.Split("w", "", wedding=1.0))
        self.assertEqual(res[3], 9)                                          # 6,000 a month: 54,000 by month 9
        self.assertFalse(breached)
        self.assertEqual(res[0], 0)                                          # no card debt: clear from the start

    def test_no_card_interest_free_months_and_plain_compounding(self):
        g = sim.GoalWorld(sim.World(0, 0, 1000, 1000, 12000, []), {}, None, None, 12)
        res, br = sim.walk_goals(sim.future(sim.Market(None, vol=0.0), g.w, random.Random(1)), g, sim.Split("i", ""))
        self.assertEqual(res[4], 12)                                         # 0% after inflation is not exactly flat: lognormal
        self.assertFalse(br)                                                 # with no swings is ln(1.05)/12 a month, so 12 or fewer
        self.assertEqual(res[:4], [0, None, None, None])


class GoalsAgentTest(unittest.TestCase):
    def test_inputs_dates_and_targets(self):
        inp, needs = goals.plan_inputs(summary(), WEDDING_PROFILE, NOW, LATEST)
        self.assertIsNone(needs)
        self.assertEqual(inp["targets"], {"cushion": 36000.0, "family": 18000.0, "wedding": 50000.0})
        self.assertEqual((inp["weddingBy"], inp["weddingAt"]), ("2027-01", 10))       # saved Jan 2026: 12 months later
        prof = dict(WEDDING_PROFILE, at=None, saved=int((NOW - timedelta(days=400)).timestamp()))
        inp, _ = goals.plan_inputs(summary(), prof, NOW, LATEST)
        self.assertIsNone(inp["weddingBy"])                                  # that month has passed: undated
        self.assertEqual(inp["weddingNote"], "passed")
        latest = dict(LATEST, pots=[{"id": "emergency", "targetAed": 30000, "haveAed": 30000},
                                    {"id": "wedding", "targetAed": 40000, "haveAed": 0},
                                    {"id": "free", "targetAed": 2_000_000, "haveAed": 20000}])
        inp, _ = goals.plan_inputs(summary(), dict(PROFILE, answers={"wedding": "1 to 3 years away"}), NOW, latest)
        self.assertEqual(inp["targets"], {"cushion": 30000.0, "family": 0.0, "wedding": 40000.0})
        self.assertIsNone(inp["weddingBy"])
        self.assertEqual(inp["target"], 2_000_000.0)
        self.assertEqual(goals.dated_goals(inp), ["cards"])

    def test_report_contract_and_undated_goals(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.SUMMARY, summary())
        st.put(inputs.PROFILE, dict(WEDDING_PROFILE, plan=PLAN))
        st.put(inputs.LATEST, LATEST)
        st.put(goals.STRATEGIST, {"at": NOW.isoformat(), "needs": None,
                                  "best": {"monthlyAed": {"cards": 4550, "cushion": 4450, "invest": 0}}})
        with mock.patch.object(goals, "CAP", 72 * 30):
            self.assertEqual(goals.run(ctx_for(st, "goals"))["code"], "reset")
        out = st.get(goals.OUT)
        self.assertTrue({"at", "paths", "method", "inputsHash", "goals", "split", "compare", "needs"} <= set(out))
        self.assertIsNone(out["needs"])
        self.assertEqual(set(out["split"]), {"cards", "cushion", "family", "wedding", "invest"})
        self.assertAlmostEqual(sum(out["split"].values()), 9000, delta=3)
        by = {g["id"]: g for g in out["goals"]}
        self.assertEqual(list(by), ["cards", "cushion", "family", "wedding", "free"])
        for g in out["goals"]:
            self.assertEqual(set(g), {"id", "name", "targetAed", "by", "pOnTime", "medianMonths"})
        for gid in ("cushion", "family", "free"):
            self.assertIsNone(by[gid]["by"])
            self.assertIsNone(by[gid]["pOnTime"])                            # a goal with no date has no on-time chance
        self.assertEqual(by["cards"]["by"], "2027-03")
        self.assertTrue(0 <= by["wedding"]["pOnTime"] <= 1)
        ids = [c["id"] for c in out["compare"]]
        self.assertIn("strategist", ids)
        self.assertIn("yours", ids)
        self.assertIn("g", ids)
        for c in out["compare"]:
            self.assertTrue(0 <= c["pAll"] <= 1)
        top = out["compare"][0]["pAll"]
        self.assertTrue(all(round(c["pAll"], 2) <= round(top, 2) for c in out["compare"]))
        self.assertIn("not a promise", out["method"])
        self.assertIn("spent in 2027-01", out["method"])
        json.dumps(st.get(goals.STATE))
        st.delete(inputs.SUMMARY)
        goals.run(ctx_for(st, "goals"))
        self.assertEqual(st.get(goals.OUT)["needs"], "summary")

    def test_without_dated_goals_pall_is_null_and_work_optional_decides(self):
        inp, _ = goals.plan_inputs(summary(cards=[]), PROFILE, NOW, LATEST)
        self.assertEqual(goals.dated_goals(inp), [])
        st, _ = goals.step(None, inp, "h", 1e-6, sim.Market())
        rows = goals.ranked(st, inp)
        self.assertIsNone(rows[0][1]["pAll"])
        rep = goals.report(st, inp, NOW, sim.Market())
        self.assertTrue(all(g["pOnTime"] is None for g in rep["goals"]))


def chart(price, ccy="USD"):
    return json.dumps({"chart": {"result": [{"meta": {"currency": ccy, "regularMarketPrice": price, "regularMarketTime": 1772000000},
                                             "timestamp": [1772000000], "indicators": {"quote": [{"close": [price]}]}}]}}).encode()


PRICES = {"VWRA.L": 200.0, "AGGU.L": 5.0, "IB01.L": 100.0}


def stand_in(url, timeout=20):
    for t, p in PRICES.items():
        if "/chart/%s?" % t in url:
            return chart(p)
    raise OSError("unknown")


def goals_doc(invest_aed, needs=None):
    return {"at": NOW.isoformat(), "needs": needs, "split": {"cards": 0, "cushion": 0, "family": 0, "wedding": 0,
                                                             "invest": invest_aed}, "goals": []}


class InvestTest(unittest.TestCase):
    def test_mix_table(self):
        mix = lambda a: [x[4] for x in invest.target_mix({"answers": a})[0]]            # noqa: E731
        self.assertEqual(mix({"horizon": "In 3 to 7 years", "loss": "Losing 1,000 AED hurts more"}), [0.6, 0.3, 0.1])
        self.assertEqual(mix({"horizon": "In 10+ years"}), [0.9, 0.1, 0.0])
        self.assertEqual(mix({"horizon": "Within 2 years", "fall": "Sell to stop the bleeding"}), [0.2, 0.3, 0.5])
        self.assertEqual(mix({}), [0.7, 0.25, 0.05])
        for a in ({}, {"horizon": "Within 2 years"}, {"horizon": "In 10+ years", "sure": "The sure 1,000 AED"}):
            self.assertAlmostEqual(sum(mix(a)), 1.0)

    def test_allocate_tops_up_without_selling(self):
        tgt = invest.target_mix({"answers": {"horizon": "In 3 to 7 years", "loss": "Losing 1,000 AED hurts more"}})[0]
        plain = invest.allocate(1000, tgt, {})
        self.assertEqual({k: round(v, 6) for k, v in plain.items()}, {"VWRA.L": 600, "AGGU.L": 300, "IB01.L": 100})
        got = invest.allocate(1000, tgt, {"VWRA.L": 9000, "AGGU.L": 0, "IB01.L": 1000})      # far too much in shares
        self.assertAlmostEqual(sum(got.values()), 1000)
        self.assertTrue(all(v >= 0 for v in got.values()))
        self.assertEqual(got["VWRA.L"], 0)                                   # above its share: no top-up, and never a sale
        self.assertGreater(got["AGGU.L"], got["IB01.L"])

    def test_price_of_refuses_other_currencies(self):
        self.assertEqual(invest.price_of(chart(180.5))[0], 180.5)
        with self.assertRaises(invest.PriceError):
            invest.price_of(chart(180.5, "GBp"))

    def _store(self, s=None, profile=None, goals_inv=None):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.SUMMARY, summary() if s is None else s)
        st.put(inputs.PROFILE, profile if profile is not None else
               dict(PROFILE, answers={"horizon": "In 3 to 7 years", "loss": "Losing 1,000 AED hurts more"}, plan=PLAN))
        if goals_inv is not None:
            st.put(invest.GOALS, goals_doc(goals_inv))
        return st

    def test_cards_first_unless_the_goals_split_invests(self):
        st = self._store()                                                   # the fixture's card charges interest
        with mock.patch.object(invest, "fetch", side_effect=stand_in) as f:
            self.assertEqual(invest.run(ctx_for(st, "invest"))["code"], "needs_debt")
            self.assertEqual(f.call_count, 0)                                # nothing to price while it waits for the cards
        out = st.get(invest.OUT)
        self.assertEqual((out["needs"], out["buys"], out["investAed"]), ("cards", [], 0))
        self.assertIn("cards are clear", out["line"])
        self.assertEqual([t["share"] for t in out["target"]], [0.6, 0.3, 0.1])
        st.put(invest.GOALS, goals_doc(1500))
        with mock.patch.object(invest, "fetch", side_effect=stand_in):
            self.assertEqual(invest.run(ctx_for(st, "invest"))["code"], "ok")
        out = st.get(invest.OUT)
        self.assertIsNone(out["needs"])
        self.assertEqual(out["investAed"], 1500)                             # the plan's 2,000 capped by the goals split's 1,500
        self.assertEqual([b["ticker"] for b in out["buys"]], ["VWRA.L", "AGGU.L", "IB01.L"])
        b = out["buys"][0]
        self.assertEqual(set(b), {"ticker", "name", "role", "aed", "usd", "priceUsd", "priceAt", "units", "fraction"})
        self.assertAlmostEqual(b["aed"], 900, places=1)
        self.assertAlmostEqual(b["usd"], 900 / 3.6725, places=1)
        self.assertEqual((b["priceUsd"], b["units"]), (200.0, 1))            # 245 USD buys one whole unit at 200
        self.assertEqual(out["buys"][1]["units"], 24)                        # 450 AED = 122.5 USD at 5 USD
        self.assertFalse(out["holdingsSeen"])
        self.assertEqual(out["drift"], [])
        self.assertIn("never places an order", out["method"])

    def test_plan_cap_holdings_drift_and_kept_prices(self):
        st = self._store(s=summary(cards=[]), goals_inv=9000)
        st.put(invest.HOLDINGS, [{"symbol": "VWRA", "units": 10, "valueUsd": 2000}, {"symbol": "AGGU.L", "units": 0},
                                 {"symbol": "OTHER", "valueUsd": 50}])
        with mock.patch.object(invest, "fetch", side_effect=stand_in):
            invest.run(ctx_for(st, "invest"))
        out = st.get(invest.OUT)
        self.assertEqual(out["investAed"], 2000)                             # the plan's amount, under the cap
        self.assertTrue(out["holdingsSeen"])
        self.assertEqual({d["ticker"]: d["now"] for d in out["drift"]}, {"VWRA.L": 1.0, "AGGU.L": 0.0, "IB01.L": 0.0})
        self.assertNotIn("VWRA.L", [b["ticker"] for b in out["buys"]])       # already above its share: top-ups elsewhere
        self.assertIn("1 other holding", out["method"])
        with mock.patch.object(invest, "fetch", side_effect=stand_in) as f:
            self.assertEqual(invest.run(ctx_for(st, "invest"))["code"], "same")     # nothing changed, prices a minute old
            self.assertEqual(f.call_count, 0)
        later = R.Ctx(st, NOW + timedelta(hours=25), "local", time.monotonic() + 5, None, "invest", io.StringIO())
        with mock.patch.object(invest, "fetch", side_effect=OSError("offline")):
            invest.run(later)
        self.assertEqual(st.get(invest.OUT)["buys"][0]["priceUsd"], 5.0)    # a failed download keeps the last prices

    def test_needs_plan_and_prices(self):
        st = self._store(s=summary(cards=[]), profile=dict(PROFILE, answers={}))
        with mock.patch.object(invest, "fetch", side_effect=stand_in):
            self.assertEqual(invest.run(ctx_for(st, "invest"))["code"], "needs_plan")
        self.assertEqual((st.get(invest.OUT)["needs"], st.get(invest.OUT)["buys"]), ("plan", []))
        st = self._store(s=summary(cards=[]))
        with mock.patch.object(invest, "fetch", side_effect=OSError("offline")):
            self.assertEqual(invest.run(ctx_for(st, "invest"))["code"], "needs_prices")
        out = st.get(invest.OUT)
        self.assertTrue(out["buys"])
        self.assertTrue(all(b["units"] is None and b["priceUsd"] is None for b in out["buys"]))

    def test_only_reads_price_charts(self):
        st = self._store(s=summary(cards=[]))
        seen = []

        def spy(url, timeout=20):
            seen.append(url)
            return stand_in(url)
        with mock.patch.object(invest, "fetch", side_effect=spy):
            invest.run(ctx_for(st, "invest"))
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(u.startswith("https://query1.finance.yahoo.com/v8/finance/chart/") for u in seen))


class ConductorSignalsTest(unittest.TestCase):
    def test_goal_and_invest_join_the_scoring(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(conductor.GOALS, {"at": NOW.isoformat(), "needs": None, "paths": 100, "splits": 37, "goals": [
            {"id": "cards", "name": "Clear the cards", "targetAed": 4000, "by": "2027-03", "pOnTime": 0.9, "medianMonths": 2},
            {"id": "wedding", "name": "Wedding", "targetAed": 50000, "by": "2027-01", "pOnTime": 0.3, "medianMonths": None},
            {"id": "cushion", "name": "Emergency fund", "targetAed": 36000, "by": None, "pOnTime": None, "medianMonths": 5}]})
        st.put(conductor.INVEST, {"at": NOW.isoformat(), "needs": None, "buys": [{"ticker": "VWRA.L"}],
                                  "line": "This month: invest 1,000 AED."})
        sig = {s["kind"]: s for s in conductor.analyst_signals(st, NOW)}
        self.assertEqual(sig["goal"]["level"], "watch")
        self.assertIn("Wedding", sig["goal"]["line"])
        self.assertIn("3 of 10", sig["goal"]["line"])
        self.assertEqual((sig["invest"]["level"], sig["invest"]["line"]), ("note", "This month: invest 1,000 AED."))
        safe = dict(st.get(conductor.GOALS), goals=[dict(g, pOnTime=0.95) for g in st.get(conductor.GOALS)["goals"]
                                                    if g["by"]])
        self.assertEqual(conductor.goal_signals(safe, NOW)[0]["level"], "ok")          # on time in 9 of 10 or more: nothing to do
        st.put(conductor.INVEST, {"at": NOW.isoformat(), "needs": "cards", "buys": [], "line": "x"})
        old = dict(st.get(conductor.GOALS), at=(NOW - timedelta(hours=13)).isoformat())
        st.put(conductor.GOALS, old)
        kinds = {s["kind"] for s in conductor.analyst_signals(st, NOW)}
        self.assertNotIn("invest", kinds)
        self.assertNotIn("goal", kinds)


if __name__ == "__main__":
    unittest.main()
