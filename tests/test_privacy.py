"""The repository and its logs are public: a whole tick and the status command must print no amount, merchant or line of text."""
import contextlib
import io
import os
import tempfile
import unittest
from datetime import timedelta
from unittest import mock

from crew import __main__ as cli, inputs, runtime as R
from crew.agents import freedom, watcher
from crew.store import LocalStore
from fixtures import NOW, TODAY, days, summary

MARKS = ["ZQXV", "Zebrafish Bistro", "Quokka Gym", "Card Wombat", "23456", "23,456", "4321", "4,321", "6123", "6,123", "7777", "7,777",
         "31337", "31,337", "8642", "8,642", "about", "AED", "due", "limit", "Thursday", "Tuesday", "spending"]


class PrivacyTest(unittest.TestCase):
    def test_nothing_personal_reaches_stdout_or_stderr(self):
        d = tempfile.mkdtemp()
        st = LocalStore(d)
        s = summary(
            salary={"aed": 23456, "payDay": 10},
            averages={"months": 3, "inAed": 23456, "spendAed": 6123, "sentOutAed": 777, "keptAed": 8642},
            liquidAed=31337, investedAed=4321,
            cards=[{"name": "Card Wombat ZQXV", "owedAed": 4321, "limitAed": 5000, "dueDate": (TODAY + timedelta(days=1)).isoformat(),
                    "paidInFull": False, "cost12mAed": 7777}],
            categories=[{"category": "Zebrafish Bistro", "monthlyAed": 7777}],
            recurring=[{"name": "Quokka Gym", "monthlyAed": 4321}],
            days=days(70, spikes={TODAY - timedelta(days=2): 7777.0}),
            freshness={"daysSinceLast": 6, "quietDays": 6})
        st.put(inputs.SUMMARY, s)
        st.put(inputs.PROFILE, {"answers": {}, "age": 33})
        st.put(inputs.LATEST, {"triage": [{"kind": "cards", "level": "urgent", "aedYear": 7777,
                                           "line": "Card Wombat ZQXV cost 7,777 AED in interest."}]})
        out, err = io.StringIO(), io.StringIO()
        env = {"MONEY_SUMMARY_URL": "https://zqxv.example/summary", "MONEY_AGENT_TOKEN": "z" * 40}
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.object(freedom, "CAP", 4000), \
                mock.patch.dict(os.environ, env), mock.patch.object(watcher, "fetch_summary", side_effect=ValueError("ZQXV 23456")):
            R.tick(st, "local", 20, now=NOW)
            cli.main(["status", "--local", d])
        text = out.getvalue() + err.getvalue()
        self.assertIn("crew tick end", text)
        self.assertGreater(len(st.get("crew/board.json")["items"]), 1)      # the tick really posted lines (stored, not printed)
        for m in MARKS:
            self.assertNotIn(m, text, m)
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
