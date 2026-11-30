"""History, market, runway, shifts, forecast, and the conductor reading them: synthetic series with made-up round numbers."""
import io
import json
import random
import tempfile
import time
import unittest
from datetime import date, timedelta
from unittest import mock

from crew import inputs, series
from crew import runtime as R
from crew.agents import conductor, forecast, history, market, runway, shifts
from crew.store import LocalStore
from fixtures import NOW, PROFILE, TODAY, days, summary


def ctx_for(st, agent, budget=5, plan=None):
    return R.Ctx(st, NOW, "local", time.monotonic() + budget, plan, agent, io.StringIO())


def flat_rows(n, end, value=100.0):
    return [{"day": (end - timedelta(days=n - 1 - i)).isoformat(), "spendAed": value, "deliveryAed": 10.0, "eveningAed": 20.0,
             "count": 2} for i in range(n)]


class HistoryTest(unittest.TestCase):
    def test_keeps_settled_days_and_replaces_only_changed_ones(self):
        s = summary(days=days(30))
        doc, added, replaced, dropped = history.merge(None, s, TODAY)
        self.assertEqual((added, replaced, dropped), (27, 0, 0))                      # not today, not the 2 days before it
        self.assertEqual(doc["days"][-1]["day"], (TODAY - timedelta(days=3)).isoformat())
        self.assertEqual(doc["since"], (TODAY - timedelta(days=29)).isoformat())
        self.assertEqual(set(doc["days"][0]), {"day", "spendAed", "deliveryAed", "eveningAed", "count"})
        again = history.merge(doc, s, TODAY)
        self.assertEqual(again[1:], (0, 0, 0))                                        # the same read writes nothing new
        late = [dict(d) for d in s["days"]]
        late[5]["spendAed"] += 40.0                                                   # a bank adds a late item
        doc2, added, replaced, _ = history.merge(doc, dict(s, days=late), TODAY)
        self.assertEqual((added, replaced), (0, 1))
        self.assertEqual(doc2["days"][5]["spendAed"], round(late[5]["spendAed"], 2))

    def test_window_slides_memory_grows_and_is_capped(self):
        st = LocalStore(tempfile.mkdtemp())
        first = summary(days=days(70, end=TODAY - timedelta(days=100)))
        st.put(inputs.SUMMARY, first)
        history.run(ctx_for(st, "history"))
        st.put(inputs.SUMMARY, summary())
        history.run(ctx_for(st, "history"))
        kept = st.get(history.OUT)["days"]
        self.assertEqual(len(kept), 70 + 67)
        rows = series.days(st, summary())
        self.assertEqual(len(rows), 70 + 70)                                        # history plus the summary's last days
        old = {"days": flat_rows(1200, TODAY - timedelta(days=3))}
        doc, _a, _r, dropped = history.merge(old, summary(days=[]), TODAY)
        self.assertEqual(len(doc["days"]), history.MAX_DAYS - 2)
        self.assertGreater(dropped, 0)

    def test_quiet_trailing_days_are_not_kept_while_the_data_is_behind(self):
        rows = days(40)
        for r in rows[-6:]:
            r["spendAed"] = 0.0
        s = summary(days=rows, freshness={"daysSinceLast": 6, "quietDays": 6})
        doc, added, _r, _d = history.merge(None, s, TODAY)
        self.assertEqual(added, 34)
        self.assertTrue(all(d["spendAed"] > 0 for d in doc["days"]))

    def test_summary_wins_on_a_shared_day(self):
        h = {"days": flat_rows(5, TODAY, 100.0)}
        s = {"days": flat_rows(2, TODAY, 300.0)}
        got = series.merged(h, s)
        self.assertEqual([r["spendAed"] for r in got], [100.0, 100.0, 100.0, 300.0, 300.0])

    def test_spend_ratios_from_complete_months(self):
        rows = flat_rows(240, TODAY - timedelta(days=1))
        for r in rows:
            if r["day"][5:7] in ("01", "02"):
                r["spendAed"] = 200.0
        ratios, src = series.spend_ratios(rows, TODAY, None)
        self.assertEqual(src, "days")
        self.assertAlmostEqual(sum(ratios) / len(ratios), 1.0, places=2)
        self.assertGreater(max(ratios), 1.3)
        self.assertEqual(series.spend_ratios([], TODAY, {"flows": [{"outAed": 5000}] * 8}), (None, None))   # every month the same
        ratios, src = series.spend_ratios(flat_rows(40, TODAY), TODAY, {"flows": [{"outAed": 4000}, {"outAed": 6000}] * 4})
        self.assertEqual((ratios, src), ([0.8, 1.2] * 4, "flows"))


def chart(levels, gran="1mo"):
    ts = [int(date(2000 + i // 12, i % 12 + 1, 1).strftime("%s")) + 18000 for i in range(len(levels))]
    return json.dumps({"chart": {"result": [{"meta": {"dataGranularity": gran}, "timestamp": ts,
                                             "indicators": {"quote": [{"close": levels}], "adjclose": [{"adjclose": levels}]}}]}}).encode()


def fake_sources(n=200, fail=(), bad_month=None):
    stocks = [100 * 1.01 ** i for i in range(n)]
    if bad_month is not None:
        stocks = [v * (2.0 if i >= bad_month else 1.0) for i, v in enumerate(stocks)]       # one impossible +100% month
    bonds = [50 * 1.002 ** i for i in range(n)]
    irx = [2.4] * n
    cpi = "observation_date,CPIAUCSL\n" + "\n".join("%04d-%02d-01,%.4f" % (2000 + i // 12, i % 12 + 1, 100 * 1.001 ** i) for i in range(n))

    def get(url, timeout=None):
        for key in fail:
            if key in url:
                raise OSError("down")
        if "fred" in url:
            return cpi.encode()
        if "VFINX" in url:
            return chart(stocks)
        if "VBMFX" in url:
            return chart(bonds)
        if "IRX" in url:
            return chart(irx)
        if "BIL" in url:
            return chart([80 * 1.0015 ** i for i in range(n)])
        raise OSError("unknown")
    return get


class MarketTest(unittest.TestCase):
    def test_builds_real_returns(self):
        rows, src = market.gather(NOW, fake_sources())
        self.assertEqual(len(rows), 199)                                         # the first month has no month before it
        r = rows[10]
        self.assertAlmostEqual(r["stocks"], 1.01 / 1.001 - 1, places=6)
        self.assertAlmostEqual(r["bonds"], 1.002 / 1.001 - 1, places=6)
        self.assertAlmostEqual(r["cash"], 1.002 / 1.001 - 1, places=6)            # 2.4% a year / 12 = 0.2% a month
        self.assertAlmostEqual(r["infl"], 0.001, places=6)
        self.assertIn("IRX", src[2])

    def test_refuses_quarterly_rows_and_short_or_broken_windows(self):
        with self.assertRaises(market.MarketError):
            market.yahoo_levels(chart([1.0] * 40, gran="3mo"))
        rows, _ = market.gather(NOW, fake_sources(bad_month=150))
        self.assertEqual((rows[0]["m"], len(rows)), ("2000-02", 149))           # the window stops before the impossible month
        with self.assertRaises(market.MarketError):
            market.gather(NOW, fake_sources(n=100))                               # under 10 years
        rows, src = market.gather(NOW, fake_sources(fail=("IRX",)))
        self.assertIn("BIL", src[2])

    def test_fred_refusing_uses_the_stored_copy_of_the_same_series(self):
        # 30 Nov 2026: FRED timed out from every GitHub runner, so no market history was ever kept
        rows, src = market.gather(NOW, fake_sources(fail=("fred",)))
        self.assertIn("stored copy", src[3])
        self.assertGreaterEqual(len(rows), market.MIN_MONTHS)

    def test_failure_keeps_the_last_copy_and_asks_again_in_six_hours(self):
        st = LocalStore(tempfile.mkdtemp())
        with mock.patch.object(market, "fetch", fake_sources()):
            R.tick(st, "local", 30, now=NOW, out=io.StringIO(), agent_list=[R.REGISTRY["market"]])
        kept = st.get(market.OUT)
        self.assertEqual(len(kept["months"]), 199)
        self.assertEqual(set(kept), {"at", "source", "months", "from", "to"})
        self.assertEqual(st.get(R.RUNS)["agents"]["market"]["next"], (NOW + timedelta(minutes=10080)).isoformat())
        later = NOW + timedelta(days=8)
        with mock.patch.object(market, "fetch", fake_sources(fail=("VFINX",))):
            R.tick(st, "local", 30, now=later, out=io.StringIO(), agent_list=[R.REGISTRY["market"]])
        self.assertEqual(st.get(market.OUT), kept)
        rec = st.get(R.RUNS)["agents"]["market"]
        self.assertEqual((rec["code"], rec["next"]), ("fetch_failed", (later + timedelta(minutes=360)).isoformat()))

    def test_next_in_is_clamped(self):
        self.assertEqual(R.next_in({"next_in": 360}, 10080), 360)
        self.assertEqual(R.next_in({"next_in": 99999}, 60), 60)
        self.assertEqual(R.next_in({"next_in": 0}, 60), 1)
        self.assertEqual(R.next_in({"next_in": "soon"}, 60), 60)
        self.assertEqual(R.next_in(None, 60), 60)


class RunwayTest(unittest.TestCase):
    def test_paths_are_exact_on_a_flat_pool(self):
        pool = {wd: [100.0] for wd in range(7)}
        d = [TODAY + timedelta(days=i) for i in range(1, 16)]
        self.assertEqual(runway.simulate(2000.0, d, pool, 20000.0, 500, "s"), (0.0, 600, 600))        # 14 days before pay day
        self.assertEqual(runway.simulate(1000.0, d, pool, 20000.0, 500, "s"), (1.0, -400, -400))
        self.assertEqual(runway.simulate(1000.0, d, pool, 0.0, 500, "s")[1:], (-500, -500))          # no salary: the last day too

    def test_next_payday(self):
        self.assertEqual(runway.next_payday(date(2026, 1, 31), 31), date(2026, 2, 28))
        self.assertEqual(runway.next_payday(date(2026, 3, 10), 10), date(2026, 4, 10))
        self.assertEqual(runway.next_payday(date(2026, 12, 20), 5), date(2027, 1, 5))

    def test_run_contract_and_needs(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.SUMMARY, summary(liquidAed=3000))
        st.put(inputs.PROFILE, PROFILE)
        with mock.patch.object(runway, "PATHS", 2000):
            runway.run(ctx_for(st, "runway"))
        out = st.get(runway.OUT)
        self.assertTrue({"at", "paths", "payday", "daysLeft", "liquidAed", "pShort", "low", "needs"} <= set(out))
        self.assertEqual((out["payday"], out["daysLeft"], out["needs"]), ("2026-04-10", 31, None))
        self.assertGreater(out["pShort"], 0.9)                         # about 100 a day (twice on Saturdays) for a month on 3,000
        self.assertLess(out["low"]["p10"], out["low"]["p50"] + 1)
        st.put(inputs.SUMMARY, summary(liquidAed=30000))
        with mock.patch.object(runway, "PATHS", 2000):
            runway.run(ctx_for(st, "runway"))
        self.assertEqual(st.get(runway.OUT)["pShort"], 0.0)
        st.put(inputs.SUMMARY, summary(salary=None, payday=None))
        st.put(inputs.PROFILE, {})
        runway.run(ctx_for(st, "runway"))
        self.assertEqual(st.get(runway.OUT)["needs"], "salary")
        s = summary()
        del s["liquidAed"]
        st.put(inputs.SUMMARY, s)
        runway.run(ctx_for(st, "runway"))
        self.assertEqual(st.get(runway.OUT)["needs"], "summary")


def iso_days(n, start=date(2024, 1, 1)):
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


class ShiftsTest(unittest.TestCase):
    def test_a_known_change_is_found_within_three_days(self):
        for seed_, at, n, lift in ((1, 200, 400, 1.7), (2, 150, 300, 0.6), (3, 90, 200, 2.0)):
            rng = random.Random(seed_)
            vals = [100 * rng.lognormvariate(0, 0.35) for _ in range(at)] + [100 * lift * rng.lognormvariate(0, 0.35) for _ in range(n - at)]
            ds = iso_days(n)
            got = shifts.find(vals, ds)
            self.assertEqual(len(got), 1, (seed_, got))
            moved = abs((date.fromisoformat(got[0]["day"]) - date.fromisoformat(ds[at])).days)
            self.assertLessEqual(moved, 3, (seed_, got))
            self.assertGreaterEqual(got[0]["prob"], 0.8)
            self.assertEqual(got[0]["after"] > got[0]["before"], lift > 1)

    def test_a_stationary_series_has_no_shift(self):
        for seed_ in (4, 5, 6):
            rng = random.Random(seed_)
            weekly = [(200 if i % 7 == 5 else 100) * rng.lognormvariate(0, 0.45) for i in range(730)]
            self.assertEqual(shifts.find(weekly, iso_days(730)), [], seed_)
        rng = random.Random(7)
        zeros = [(rng.random() < 0.4) * rng.uniform(20, 80) for _ in range(500)]
        self.assertEqual(shifts.find(zeros, iso_days(500)), [])

    def test_small_or_too_recent_changes_are_not_reported(self):
        rng = random.Random(8)
        small = [100 * rng.lognormvariate(0, 0.05) for _ in range(200)] + [115 * rng.lognormvariate(0, 0.05) for _ in range(200)]
        self.assertEqual(shifts.find(small, iso_days(400)), [])              # certain, but only 15%
        recent = [100 * rng.lognormvariate(0, 0.3) for _ in range(300)] + [200 * rng.lognormvariate(0, 0.3) for _ in range(12)]
        self.assertEqual(shifts.find(recent, iso_days(312)), [])            # under 21 days after it

    def test_run_writes_the_contract(self):
        st = LocalStore(tempfile.mkdtemp())
        rows = flat_rows(160, TODAY)
        rng = random.Random(9)
        for i, r in enumerate(rows):
            r["deliveryAed"] = round((40 if i >= 80 else 15) * rng.lognormvariate(0, 0.3), 2)
            r["spendAed"] = round(100 * rng.lognormvariate(0, 0.3), 2)
            r["eveningAed"] = round(20 * rng.lognormvariate(0, 0.3), 2)
        st.put(inputs.SUMMARY, summary(days=rows))
        shifts.run(ctx_for(st, "shifts"))
        out = st.get(shifts.OUT)
        self.assertEqual([s["name"] for s in out["series"]], ["delivery"])
        self.assertEqual(set(out["series"][0]), {"name", "day", "before", "after", "prob"})
        self.assertLessEqual(abs((date.fromisoformat(out["series"][0]["day"]) - date.fromisoformat(rows[80]["day"])).days), 3)


def spend_rows(n, end, level_after=None, change_at=None, seed_=1):
    rng = random.Random(seed_)
    out = []
    for i in range(n):
        d = end - timedelta(days=n - 1 - i)
        base = (200.0 if d.weekday() == 5 else 100.0) * (level_after if change_at is not None and i >= change_at else 1.0)
        v = base * rng.lognormvariate(0, 0.4) + (2000.0 if rng.random() < 0.02 else 0.0)
        out.append({"day": d.isoformat(), "spendAed": round(v, 2), "deliveryAed": 10.0, "eveningAed": 20.0, "count": 2})
    return out


class ForecastTest(unittest.TestCase):
    def test_exam_counts_origins_and_compares(self):
        ex = forecast.exam(spend_rows(500, TODAY, 1.4, 300))
        self.assertGreaterEqual(ex["n"], 30)
        self.assertEqual(ex["n"], len(range(0, 500 - 56 - 6, 7)))
        self.assertTrue(ex["passed"])
        self.assertLess(ex["maeModel"], ex["maeNaive"])
        short = forecast.exam(spend_rows(120, TODAY))
        self.assertLess(short["n"], 30)
        self.assertFalse(short["passed"])

    def test_the_backtest_never_sees_the_days_it_forecasts(self):
        rows = spend_rows(300, TODAY)
        by = {date.fromisoformat(r["day"]): r["spendAed"] for r in rows}
        o = TODAY - timedelta(days=60)
        before = forecast.point(forecast.model_pool(by, o, 2))
        later = {d: (v * 50 if d >= o else v) for d, v in by.items()}
        self.assertEqual(forecast.point(forecast.model_pool(later, o, 2)), before)
        self.assertEqual(forecast.naive_pool(later, o, 2), forecast.naive_pool(by, o, 2))

    def test_rest_of_month_on_a_flat_pool(self):
        by = {d: 100.0 for d in (TODAY - timedelta(days=k) for k in range(1, 200))}
        ahead = [TODAY + timedelta(days=i) for i in range(1, 6)]
        self.assertEqual(forecast.rest_of_month(by, TODAY, ahead, True, 300, "x"), (500.0, 500.0, 500.0))
        self.assertEqual(forecast.rest_of_month(by, TODAY, [], True, 300, "x"), (0.0, 0.0, 0.0))

    def test_run_shows_the_model_only_when_it_passed(self):
        st = LocalStore(tempfile.mkdtemp())
        st.put(inputs.SUMMARY, summary(days=spend_rows(60, TODAY)))
        with mock.patch.object(forecast, "PATHS", 500):
            forecast.run(ctx_for(st, "forecast"))
            out = st.get(forecast.OUT)
            self.assertTrue({"at", "model", "revision", "monthEnd", "rest", "exam", "shown"} <= set(out))
            self.assertFalse(out["shown"])
            self.assertEqual(out["model"], "weekday average")
            self.assertIn("30 needed", out["note"])
            spent = sum(r["spendAed"] for r in spend_rows(60, TODAY) if r["day"][:7] == "2026-03")
            self.assertAlmostEqual(out["monthEnd"]["p50"], round(spent + out["rest"]["p50"], 2), places=1)
            self.assertLessEqual(out["rest"]["p10"], out["rest"]["p50"])
            self.assertLessEqual(out["rest"]["p50"], out["rest"]["p90"])
            st.put(series.HISTORY, {"days": spend_rows(500, TODAY - timedelta(days=60), 1.4, 300)})
            forecast.run(ctx_for(st, "forecast"))
            out = st.get(forecast.OUT)
            self.assertTrue(out["shown"])
            self.assertEqual(out["model"], forecast.MODEL_NAME)


class ConductorAnalystsTest(unittest.TestCase):
    def setUp(self):
        self.st = LocalStore(tempfile.mkdtemp())
        self.st.put(conductor.STRATEGIST, {"at": NOW.isoformat(), "paths": 4000, "policies": 23,
                                           "best": {"steps": ["Put about 1,000 AED a month on the card until it is clear."]}})

    def plan(self):
        conductor.run(ctx_for(self.st, "conductor"))
        return self.st.get(R.PLAN)

    def test_strategist_step_is_the_focus_when_nothing_is_urgent(self):
        self.st.put(conductor.SHIFTS, {"at": NOW.isoformat(), "series": [
            {"name": "delivery", "day": (TODAY - timedelta(days=30)).isoformat(), "before": 10.0, "after": 30.0, "prob": 0.9},
            {"name": "spend", "day": (TODAY - timedelta(days=400)).isoformat(), "before": 100.0, "after": 200.0, "prob": 0.9}]})
        p = self.plan()
        self.assertEqual(p["focus"]["kind"], "order")
        self.assertIn("1,000 AED a month", p["focus"]["line"])
        self.assertIn("23 plans", p["focus"]["why"])
        self.assertEqual([n["kind"] for n in p["next"]], ["shift"])           # the old shift is left out
        self.assertIn("food delivery", p["next"][0]["line"])

    def test_urgent_runway_comes_first(self):
        self.st.put(conductor.RUNWAY, {"at": NOW.isoformat(), "pShort": 0.6, "payday": "2026-04-10", "needs": None})
        p = self.plan()
        self.assertEqual(p["focus"]["kind"], "runway")
        self.assertIn("6 of 10", p["focus"]["line"])
        self.assertIn("order", [n["kind"] for n in p["next"]])
        self.st.put(conductor.RUNWAY, {"at": NOW.isoformat(), "pShort": 0.3, "payday": "2026-04-10", "needs": None})
        r = {x["kind"]: x for x in conductor.analyst_signals(self.st, NOW)}
        self.assertEqual(r["runway"]["level"], "watch")
        self.st.put(conductor.RUNWAY, {"at": NOW.isoformat(), "pShort": 0.1, "payday": "2026-04-10", "needs": None})
        self.assertNotIn("runway", {x["kind"] for x in conductor.analyst_signals(self.st, NOW)})

    def test_stale_analyst_files_are_ignored(self):
        old = (NOW - timedelta(hours=40)).isoformat()
        self.st.put(conductor.STRATEGIST, {"at": old, "best": {"steps": ["x"]}})
        self.st.put(conductor.RUNWAY, {"at": old, "pShort": 0.9, "payday": "2026-04-10"})
        self.assertEqual(conductor.analyst_signals(self.st, NOW), [])
        self.assertEqual(self.plan()["focus"]["kind"], "calm")


if __name__ == "__main__":
    unittest.main()
