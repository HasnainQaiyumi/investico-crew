"""The learned spending forecaster (crew/ml/forecast.py) with stand-in models: no torch, no network, made-up round numbers."""
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from crew import inputs, runtime as R, series
from crew.agents import forecast as base, supervisor
from crew.ml import forecast as fc
from crew.store import LocalStore
from test_analysts import ctx_for, spend_rows

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
TODAY = date(2026, 3, 10)


class Oracle:
    """Knows every real day: each quantile is the true value (a perfect model), so it must win the exam."""
    def __init__(self, by):
        self.by, self.first, self.seen = by, min(by), []

    def quantiles(self, contexts, horizon):
        out = []
        for c in contexts:
            self.seen.append(list(c))
            origin = self.first + timedelta(days=len(c))
            out.append([[float(self.by.get(origin + timedelta(days=i), 100.0))] * 9 for i in range(horizon)])
        return out


class Flat:
    """Always the same value for every quantile of every day."""
    def __init__(self, v):
        self.v = v

    def quantiles(self, contexts, horizon):
        return [[[self.v] * 9 for _ in range(horizon)] for _ in contexts]


class SkewedOracle(Oracle):
    """Right-skewed quantiles whose MEAN is the true value (the median sits well below it): it is perfect only when scored by
    its mean, as the plain rule is."""
    SHAPE = [10.0, 20.0, 30.0, 40.0, 50.0, 70.0, 100.0, 150.0, 300.0]

    def quantiles(self, contexts, horizon):
        m = fc._mean(fc._knots(self.SHAPE))
        return [[[x * d[0] / m for x in self.SHAPE] for d in row] for row in super().quantiles(contexts, horizon)]


class Broken:
    def quantiles(self, contexts, horizon):
        return [[[1.0] * 9 for _ in range(horizon - 1)] for _ in contexts]


def by_of(rows):
    return {date.fromisoformat(r["day"]): r["spendAed"] for r in rows}


class ImportTest(unittest.TestCase):
    def test_the_job_imports_without_torch(self):
        code = ("import sys; import crew.ml, crew.ml.forecast, crew.ml.__main__; "
                "bad = [m for m in ('torch', 'chronos', 'transformers', 'huggingface_hub', 'numpy') if m in sys.modules]; "
                "print(bad); sys.exit(1 if bad else 0)")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_main_tick_never_imports_the_ml_job(self):
        r = subprocess.run([sys.executable, "-c", "import sys; from crew import runtime; runtime.agents(); "
                            "sys.exit(1 if 'crew.ml.forecast' in sys.modules else 0)"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class SumTest(unittest.TestCase):
    def test_flat_quantiles_sum_exactly(self):
        self.assertEqual(fc.sum_quantiles([[50.0] * 9] * 4, 500, "x"), (200.0, 200.0, 200.0))
        self.assertEqual(fc.sum_quantiles([], 500, "x"), (0.0, 0.0, 0.0))

    def test_spread_quantiles_keep_order_and_never_go_below_zero(self):
        q = [0.0, 5.0, 10.0, 20.0, 40.0, 60.0, 90.0, 150.0, 300.0]
        lo, mid, hi = fc.sum_quantiles([q] * 10, 4000, "x")
        self.assertLessEqual(lo, mid)
        self.assertLessEqual(mid, hi)
        self.assertGreaterEqual(lo, 0.0)
        # independent days: the middle of the sum lies above the sum of the medians for a right-skewed day, below the sum of the 90%s
        self.assertGreater(mid, 10 * 40.0)
        self.assertLess(hi, 10 * 300.0)
        ks = fc._knots([30.0, 10.0, 20.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])       # crossing quantiles are sorted
        self.assertEqual(ks[1:4], [10.0, 20.0, 30.0])
        self.assertEqual((ks[0], ks[-1]), (0.0, 100.0))

    def test_same_seed_same_answer(self):
        q = [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]] * 3
        self.assertEqual(fc.sum_quantiles(q, 300, "s"), fc.sum_quantiles(q, 300, "s"))


class ExamTest(unittest.TestCase):
    def test_same_origins_and_baseline_as_the_tick_agent(self):
        rows = spend_rows(500, TODAY, 1.4, 300)
        by = by_of(rows)
        ex = fc.exam(by, Flat(100.0), 200)
        ref = base.exam(rows)
        self.assertEqual(ex["n"], ref["n"])
        self.assertEqual(ex["maeNaive"], ref["maeNaive"])        # the plain rule is the tick agent's, number for number
        self.assertGreaterEqual(ex["n"], 30)

    def test_contexts_hold_only_days_before_each_origin(self):
        rows = spend_rows(300, TODAY)
        by = by_of(rows)
        m = Oracle(by)
        fc.exam(by, m, 100)
        origins = fc.exam_origins(by)
        self.assertEqual(len(m.seen), len(origins))
        first = min(by)
        for o, c in zip(origins, m.seen):
            self.assertEqual(len(c), (o - first).days)
            self.assertEqual(c[-1], by[o - timedelta(days=1)])
        o = origins[3]
        later = {d: (v * 50 if d >= o else v) for d, v in by.items()}
        self.assertEqual(fc.context(later, o), fc.context(by, o))

    def test_perfect_model_passes_and_a_bad_one_does_not(self):
        by = by_of(spend_rows(500, TODAY))
        good = fc.exam(by, Oracle(by), 200)
        self.assertTrue(good["passed"])
        self.assertEqual(good["maeModel"], 0.0)
        self.assertEqual(good["cover80"], 1.0)
        self.assertEqual(good["ratio"], 0.0)
        bad = fc.exam(by, Flat(0.0), 200)
        self.assertFalse(bad["passed"])
        self.assertGreater(bad["ratio"], 1.0)
        self.assertEqual(bad["cover80"], 0.0)

    def test_both_sides_are_scored_by_their_mean(self):
        self.assertAlmostEqual(fc.sum_mean([[50.0] * 9] * 4), 200.0)
        q = SkewedOracle.SHAPE
        self.assertGreater(fc.sum_mean([q] * 7), fc.sum_quantiles([q] * 7, 4000, "m")[1])     # skewed: mean above the median
        by = by_of(spend_rows(500, TODAY))
        ex = fc.exam(by, SkewedOracle(by), 200)
        self.assertLess(ex["maeModel"], 0.01)          # its mean is the truth; scored by its median it would miss every week
        self.assertTrue(ex["passed"])

    def test_too_few_origins_never_pass(self):
        by = by_of(spend_rows(120, TODAY))
        ex = fc.exam(by, Oracle(by), 100)
        self.assertLess(ex["n"], 30)
        self.assertFalse(ex["passed"])
        self.assertEqual(fc.exam({}, Oracle({TODAY: 1.0}), 100)["n"], 0)

    def test_a_model_that_answers_the_wrong_shape_is_refused(self):
        by = by_of(spend_rows(200, TODAY))
        with self.assertRaises(ValueError):
            fc.exam(by, Broken(), 100)
        with self.assertRaises(ValueError):
            fc.exam(by, Flat(float("nan")), 100)


class DocTest(unittest.TestCase):
    def summary(self, rows, today=TODAY):
        return {"today": today.isoformat(), "days": rows[-60:], "freshness": {"daysSinceLast": 0, "quietDays": 0}}

    def test_shown_only_when_the_model_won_and_month_end_adds_what_is_spent(self):
        rows = spend_rows(500, TODAY)
        s = self.summary(rows)
        good = fc.forecast_doc(rows, s, Oracle(by_of(series.settled(rows, TODAY))), NOW, 400, 100)
        self.assertTrue(good["shown"])
        self.assertEqual(good["model"], "chronos-bolt-small")
        self.assertEqual((good["by"], good["month"], good["revision"]), ("ml", "2026-03", fc.REVISION))
        spent = sum(r["spendAed"] for r in rows if r["day"][:7] == "2026-03")
        for k in ("p10", "p50", "p90"):
            self.assertAlmostEqual(good["monthEnd"][k], round(spent + good["rest"][k], 2), places=2)
        self.assertEqual(len(good["daily"]), 21)              # 11 to 31 March; the next 7 days are inside it
        self.assertIn("independently", good["method"])
        self.assertIn("beat the weekday average", good["note"])
        bad = fc.forecast_doc(rows, s, Flat(0.0), NOW, 400, 100)
        self.assertFalse(bad["shown"])
        self.assertEqual(bad["model"], "weekday average")
        self.assertIn("did not beat", bad["note"])
        settled = by_of(series.settled(rows, TODAY))
        origin = TODAY - timedelta(days=series.SETTLE_DAYS)
        ahead = [TODAY + timedelta(days=i) for i in range(1, 22)]
        want = base.rest_of_month(settled, origin, ahead, False, 400, "%s:%d" % (TODAY.isoformat(), len(settled)))
        self.assertEqual(tuple(bad["rest"][k] for k in ("p10", "p50", "p90")), want)   # the plain rule's own numbers

    def test_the_month_s_last_day_has_nothing_left(self):
        end = date(2026, 3, 31)
        rows = spend_rows(400, end)
        d = fc.forecast_doc(rows, self.summary(rows, end), Flat(0.0), datetime(2026, 3, 31, 12, tzinfo=timezone.utc), 300, 100)
        self.assertEqual(d["rest"], {"p10": 0.0, "p50": 0.0, "p90": 0.0})
        self.assertEqual(d["monthEnd"]["p50"], round(sum(r["spendAed"] for r in rows if r["day"][:7] == "2026-03"), 2))
        self.assertIsNotNone(d["next7"])

    def test_no_days_needs_a_summary(self):
        d = fc.forecast_doc([], None, Flat(1.0), NOW)
        self.assertEqual(d["needs"], "summary")
        self.assertFalse(d["shown"])


class JobTest(unittest.TestCase):
    def setUp(self):
        self.st = LocalStore(tempfile.mkdtemp())
        self.rows = spend_rows(500, TODAY)
        self.st.put(inputs.SUMMARY, {"today": TODAY.isoformat(), "days": self.rows[-60:],
                                     "freshness": {"daysSinceLast": 0, "quietDays": 0}})
        self.st.put(series.HISTORY, {"days": self.rows[:-3]})

    def test_writes_the_forecast_and_a_run_record_and_gives_the_lease_back(self):
        out = io.StringIO()
        model = Oracle(by_of(series.settled(self.rows, TODAY)))
        self.assertEqual(fc.job(self.st, model, now=NOW, out=out), "ok")
        doc = self.st.get(fc.OUT)
        self.assertTrue(doc["shown"])
        rec = self.st.get(R.RUNS)["agents"]["forecast"]
        self.assertEqual((rec["ok"], rec["every"], rec["by"], rec["fails"]), (True, 1440, "ml", 0))
        self.assertEqual(rec["next"], (NOW + timedelta(hours=30)).isoformat())
        self.assertTrue(R.take_lease(self.st, "someone-else", NOW, 60))           # given back
        line = out.getvalue().strip()
        self.assertRegex(line, r"^crew ml forecast done code=ok origins=\d+ shown=1 days=\d+ ratio=0\.00 cover80=1\.00 ms=\d+ fails=0$")

    def test_waits_for_a_busy_lease_then_ends_quietly(self):
        self.assertTrue(R.take_lease(self.st, "tick-1", NOW, 600))
        slept, out = [], io.StringIO()
        code = fc.job(self.st, Flat(1.0), now=NOW, out=out, wait_s=120, sleep=slept.append)
        self.assertEqual(code, "busy")
        self.assertEqual(sum(slept), 120)
        self.assertIsNone(self.st.get(fc.OUT))
        self.assertIsNone(self.st.get(R.RUNS))
        self.assertEqual(out.getvalue().strip(), "crew ml forecast busy")

    def test_a_model_that_did_not_load_is_a_failed_run_and_publishes_nothing(self):
        out = io.StringIO()
        for i in (1, 2):
            self.assertEqual(fc.job(self.st, None, now=NOW, out=out, model_error="OSError"), "err:model:OSError")
            rec = self.st.get(R.RUNS)["agents"]["forecast"]
            self.assertEqual((rec["ok"], rec["fails"], rec["next"]), (False, i, NOW.isoformat()))
        self.assertIsNone(self.st.get(fc.OUT))
        self.assertEqual(fc.job(self.st, Flat(1.0), now=NOW, out=out), "ok")
        self.assertEqual(self.st.get(R.RUNS)["agents"]["forecast"]["fails"], 0)

    def test_the_tick_agent_steps_aside_while_the_ml_copy_is_fresh(self):
        fc.job(self.st, Oracle(by_of(series.settled(self.rows, TODAY))), now=NOW - timedelta(hours=20), out=io.StringIO())
        ml_doc = self.st.get(fc.OUT)
        self.assertEqual(base.run(ctx_for(self.st, "forecast")), {"code": "ml_fresh"})
        self.assertEqual(self.st.get(fc.OUT), ml_doc)
        agent = R.REGISTRY["forecast"]
        self.assertFalse(R._due(self.st.get(R.RUNS)["agents"]["forecast"], agent, NOW))   # next is 30 hours after the ML run
        h = supervisor.health(self.st.get(R.RUNS), [agent], NOW, "local")
        self.assertNotIn("forecast", h["late"])                                         # 20 hours is fine for a daily job
        h = supervisor.health(self.st.get(R.RUNS), [agent], NOW + timedelta(hours=40), "local")
        self.assertIn("forecast", h["late"])
        old = dict(ml_doc, at=(NOW - timedelta(hours=31)).isoformat())
        self.st.put(fc.OUT, old)
        self.assertEqual(base.run(ctx_for(self.st, "forecast")), {"code": "ok"})          # too old: the tick's own forecast
        self.assertEqual(self.st.get(fc.OUT)["by"], "tick")
        self.st.put(fc.OUT, dict(ml_doc, month="2026-02"))
        self.assertEqual(base.run(ctx_for(self.st, "forecast")), {"code": "ok"})          # last month's copy is replaced too

    def test_prints_no_amount(self):
        rows = [dict(r, spendAed=7777.0 + i % 3) for i, r in enumerate(self.rows)]
        self.st.put(series.HISTORY, {"days": rows[:-3]})
        self.st.put(inputs.SUMMARY, {"today": TODAY.isoformat(), "days": rows[-60:]})
        out = io.StringIO()
        fc.job(self.st, Flat(31337.0), now=NOW, out=out)
        text = out.getvalue()
        for mark in ("7777", "7,777", "31337", "31,337", "AED"):
            self.assertNotIn(mark, text)
        self.assertRegex(text.strip(), r"^crew ml forecast done( [A-Za-z0-9_.:=-]+)*$")

    def test_cli_without_a_store_says_one_line_and_exits_0(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("INVESTICO_TURSO")}
        r = subprocess.run([sys.executable, "-m", "crew.ml", "forecast"], cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(len(r.stdout.strip().splitlines()), 1)
        self.assertIn("nothing to do", r.stdout)


class PinsTest(unittest.TestCase):
    def test_hash_helpers_and_a_changed_file_is_refused(self):
        self.assertEqual(fc._git_sha1(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")
        d = tempfile.mkdtemp()
        for name in fc.FILES:
            Path(d, name).write_bytes(b"not the model")
        with self.assertRaises(ValueError):
            fc.verify(d)

    def test_requirements_and_workflow_pin_the_same_model(self):
        req = (ROOT / "crew/ml/requirements.txt").read_text()
        trq = (ROOT / "crew/ml/requirements-torch.txt").read_text()
        names = set()
        for text in (req, trq):
            for entry in re.sub(r"\\\n\s*", " ", text).splitlines():
                entry = entry.strip()
                if not entry or entry.startswith("#"):
                    continue
                self.assertRegex(entry, r"^[A-Za-z0-9_.\-]+==[A-Za-z0-9_.+\-]+(\s+--hash=sha256:[0-9a-f]{64})+$", entry)  # pin + hash
                names.add(entry.split("==")[0].lower())
        self.assertTrue({"chronos-forecasting", "torch", "transformers", "huggingface-hub"} <= names)
        self.assertNotIn("torch==", req)                                                 # torch only from its own index
        self.assertRegex(trq, r"torch==[0-9.]+\+cpu")
        self.assertIn(fc.REVISION, req)
        wf = (ROOT / ".github/workflows/forecast.yml").read_text()
        self.assertIn("17 2 * * *", wf)
        self.assertIn("workflow_dispatch", wf)
        self.assertIn("contents: read", wf)
        self.assertIn("timeout-minutes: 30", wf)
        self.assertIn("requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu", wf)
        self.assertNotIn("--extra-index-url", wf)
        self.assertEqual(wf.count("--require-hashes"), 2)
        self.assertIn(fc.REVISION, wf)                                                   # the weights cache is keyed by it
        self.assertIn("HF_HOME: ${{ github.workspace }}/.hf", wf)                          # the weights go where the cache looks
        self.assertRegex(wf, r"path: \.hf/hub\n")
        self.assertNotIn("upload-artifact", wf)
        for uses in re.findall(r"uses: (\S+)", wf):
            self.assertRegex(uses, r"@[0-9a-f]{40}$", uses)                              # actions pinned to a commit


if __name__ == "__main__":
    unittest.main()
