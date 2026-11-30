"""The repository and its logs are public: a whole tick and the status command must print no amount, merchant or line of text."""
import contextlib
import io
import os
import tempfile
import unittest
from datetime import timedelta
from unittest import mock

from crew import __main__ as cli, inputs, runtime as R
from crew.agents import watcher
from crew.store import LocalStore
from fixtures import NOW, TODAY, days, returns_doc, summary
from test_agents import small_crew

MARKS = ["ZQXV", "Zebrafish Bistro", "Quokka Gym", "Card Wombat", "23456", "23,456", "4321", "4,321", "6123", "6,123", "7777", "7,777",
         "31337", "31,337", "8642", "8,642", "about", "AED", "due", "limit", "Thursday", "Tuesday", "spending", "cushion", "card",
         "futures", "pay day", "promise", "planned", "transfers", "market moves", "Your plan", "sooner"]


class PrivacyTest(unittest.TestCase):
    def test_nothing_personal_reaches_stdout_or_stderr(self):
        d = tempfile.mkdtemp()
        st = LocalStore(d)
        s = summary(
            salary={"aed": 23456, "payDay": 10},
            averages={"months": 3, "inAed": 23456, "spendAed": 6123, "sentOutAed": 777, "keptAed": 8642},
            liquidAed=31337, investedAed=4321,
            flows=[{"month": "2026-02", "inAed": 23456, "spendAed": 31337, "sentOutAed": 7777, "keptAed": 0},
                   {"month": "2026-03", "inAed": 0, "spendAed": 6123, "sentOutAed": 8642, "keptAed": 0}],
            cards=[{"name": "Card Wombat ZQXV", "owedAed": 4321, "limitAed": 5000, "dueDate": (TODAY + timedelta(days=1)).isoformat(),
                    "paidInFull": False, "cost12mAed": 7777}],
            categories=[{"category": "Zebrafish Bistro", "monthlyAed": 7777}],
            recurring=[{"name": "Quokka Gym", "monthlyAed": 4321}],
            days=days(70, spikes={TODAY - timedelta(days=2): 7777.0}),
            freshness={"daysSinceLast": 6, "quietDays": 6},
            merchants=[{"name": "Zebrafish Bistro", "category": "Quokka Gym", "monthlyAed": 4321, "lastMonthAed": 7777,
                        "thisMonthAed": 6123, "count3m": 9},
                       {"name": "Card Wombat ZQXV", "category": "Quokka Gym", "monthlyAed": 31337 / 3, "lastMonthAed": 31337,
                        "thisMonthAed": 4321, "count3m": 2}],
            weeks=[{"start": (TODAY - timedelta(days=TODAY.weekday() + 7 * k)).isoformat(), "byCategory": {"Quokka Gym": 8642}}
                   for k in range(1, 9)])
        st.put(inputs.SUMMARY, s)
        st.put(inputs.PROFILE, {"answers": {}, "age": 33,
                                "plan": {"salaryAed": 23456, "payDay": 10, "rentAed": 4321, "dailyAed": 77, "otherAed": 6123,
                                         "investAed": 8642, "at": "2026-03-01T00:00:00+00:00"}})
        st.put("crew/checker/state.json", {"obs": {"2026-01-31": {"inv": 31337, "owed": 4321},
                                                    "2026-02-28": {"inv": 31337, "owed": 7777}}})
        st.put(inputs.LATEST, {"triage": [{"kind": "cards", "level": "urgent", "aedYear": 7777,
                                           "line": "Card Wombat ZQXV cost 7,777 AED in interest."}]})
        out, err = io.StringIO(), io.StringIO()
        env = {"MONEY_SUMMARY_URL": "https://zqxv.example/summary", "MONEY_AGENT_TOKEN": "z" * 40}
        hist = days(400, end=TODAY - timedelta(days=60), spikes={TODAY - timedelta(days=200): 31337.0})
        for i, r in enumerate(hist):
            r["deliveryAed"] = 8642.0 if i > 250 else 12.0          # a distinctive change for the shifts agent to find
        st.put("crew/history/daily.json", {"since": hist[0]["day"], "days": hist})
        st.put("crew/market/returns.json", returns_doc())
        st.put("coach/feedback.json", {"items": [{"id": "nudge-ZQXV", "did": True, "at": NOW.isoformat()}]})
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), small_crew(), \
                mock.patch.dict(os.environ, env), mock.patch.object(watcher, "fetch_summary", side_effect=ValueError("ZQXV 23456")):
            R.tick(st, "local", 60, now=NOW)
            cli.main(["status", "--local", d])
        text = out.getvalue() + err.getvalue()
        self.assertIn("crew tick end", text)
        self.assertGreater(len(st.get("crew/board.json")["items"]), 1)      # the tick really posted lines (stored, not printed)
        for m in MARKS:
            self.assertNotIn(m, text, m)
        self.assertTrue(st.get("crew/shifts/latest.json")["series"])              # the new agents really worked on the data
        self.assertGreater(st.get("crew/strategist/latest.json")["paths"], 0)
        self.assertIsNotNone(st.get("crew/runway/latest.json")["pShort"])
        ck = st.get("crew/checker/latest.json")                                     # the checker read the plan and flagged both
        self.assertEqual(sorted(f["kind"] for f in ck["flags"]), ["plan_invest", "plan_spend"])
        self.assertIn("yours", [c["id"] for c in st.get("crew/strategist/latest.json")["compare"]])
        self.assertEqual(len(st.get("crew/habits/latest.json")["merchants"]), 2)     # both merchants flagged (stored, not printed)
        self.assertTrue(any(i["kind"] == "merchant" for i in st.get("crew/board.json")["items"]))
        co = st.get("crew/coach/latest.json")
        self.assertIsNotNone(co["nudge"])
        self.assertEqual(len(co["scorecards"]), 4)
        for line in text.splitlines():                                             # every line is 'crew <id> <code> k=n...'
            self.assertRegex(line, r"^crew [a-z_]+( [A-Za-z0-9_.:=-]+)*$")
        self.assertNotIn("z" * 40, text)


    def test_a_damaged_store_prints_no_traceback_or_value(self):
        d = tempfile.mkdtemp()
        st = LocalStore(d)
        st.put(R.RUNS, {"agents": {"watcher": {"ms": "ZQXV 23456 AED", "next": "ZQXV 4321"}}})
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["status", "--local", d])
        text = out.getvalue() + err.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("crew error ValueError", text)
        self.assertNotIn("Traceback", text)
        for m in ("ZQXV", "23456", "4321", "AED"):
            self.assertNotIn(m, text, m)
        st.put(R.RUNS, {"agents": {"watcher": {"ms": 5, "next": "ZQXV 4321"}}})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["status", "--local", d]), 0)
        self.assertNotIn("ZQXV", out.getvalue())
        self.assertIn("next=now", out.getvalue())


if __name__ == "__main__":
    unittest.main()
