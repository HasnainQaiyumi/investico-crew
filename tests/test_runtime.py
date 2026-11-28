import io
import tempfile
import threading
import time
import unittest
from datetime import timedelta

from crew import runtime as R
from crew.store import LocalStore, TursoStore
from crew.util import iso
from fake_turso import FakeTurso
from fixtures import NOW


def slow_agent(seen, pause=0.4):
    def run(ctx):
        seen.append(ctx.host)
        time.sleep(pause)
        return {"code": "ok"}
    return R.Agent("slow", every=15, budget=10, order=1, run=run)


class LeaseTest(unittest.TestCase):
    def two_ticks_at_once(self, make):
        seen, results = [], []
        agent = slow_agent(seen)

        def go(host):
            results.append(R.tick(make(), host, 30, now=NOW, out=io.StringIO(), agent_list=[agent]))
        ts = [threading.Thread(target=go, args=(h,)) for h in ("github", "oracle")]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(len(seen), 1, "exactly one host ran the agent")
        self.assertEqual(sorted(r["busy"] for r in results), [False, True])

    def test_lease_local(self):
        d = tempfile.mkdtemp()
        self.two_ticks_at_once(lambda: LocalStore(d))

    def test_lease_turso(self):
        db = FakeTurso()
        self.addCleanup(db.stop)
        self.two_ticks_at_once(lambda: TursoStore(db.url, "test-token-1"))

    def test_live_lease_of_another_holder_blocks_and_expired_one_does_not(self):
        st = LocalStore(tempfile.mkdtemp())
        seen = []
        agent = slow_agent(seen, 0)
        st.put(R.LOCK, {"holder": "oracle-1", "until": iso(NOW + timedelta(minutes=5))})
        self.assertTrue(R.tick(st, "github", 30, now=NOW, out=io.StringIO(), agent_list=[agent])["busy"])
        st.put(R.LOCK, {"holder": "oracle-1", "until": iso(NOW - timedelta(seconds=1))})
        self.assertFalse(R.tick(st, "github", 30, now=NOW, out=io.StringIO(), agent_list=[agent])["busy"])
        self.assertEqual(len(seen), 1)
        self.assertLessEqual(st.get(R.LOCK)["until"], iso(NOW))                 # given back at the end


class TickTest(unittest.TestCase):
    def setUp(self):
        self.st = LocalStore(tempfile.mkdtemp())

    def test_due_order_failures_and_records(self):
        order = []

        def mk(id, every, n, fail=False):
            def run(ctx):
                order.append(id)
                if fail:
                    raise ValueError("secret 12345 must never be logged")
                ctx.log("ok", items=2)
                return {"code": "ok"}
            return R.Agent(id, every, 10, n, run)
        ags = [mk("b", 30, 2), mk("a", 15, 1), mk("bad", 15, 3, fail=True)]
        ags.sort(key=lambda a: a.order)
        out = io.StringIO()
        R.tick(self.st, "local", 30, now=NOW, out=out, agent_list=ags)
        self.assertEqual(order, ["a", "b", "bad"])
        runs = self.st.get(R.RUNS)
        self.assertEqual(runs["agents"]["bad"]["code"], "err:ValueError")
        self.assertEqual(runs["agents"]["bad"]["fails"], 1)
        self.assertTrue(runs["agents"]["a"]["ok"])
        self.assertEqual(runs["agents"]["a"]["next"], iso(NOW + timedelta(minutes=15)))
        self.assertNotIn("12345", out.getvalue())
        self.assertNotIn("secret", out.getvalue())
        # 10 minutes later nothing is due; 15 minutes later only the 15-minute agents (the failing one fails again)
        order.clear()
        R.tick(self.st, "local", 30, now=NOW + timedelta(minutes=10), out=io.StringIO(), agent_list=ags)
        self.assertEqual(order, [])
        R.tick(self.st, "local", 30, now=NOW + timedelta(minutes=15), out=io.StringIO(), agent_list=ags)
        self.assertEqual(order, ["a", "bad"])
        self.assertEqual(self.st.get(R.RUNS)["agents"]["bad"]["fails"], 2)
        order.clear()
        R.tick(self.st, "local", 30, now=NOW + timedelta(minutes=16), force="b", out=io.StringIO(), agent_list=ags)
        self.assertEqual(order, ["b"])
        self.assertEqual(len(self.st.get(R.RUNS)["ticks"]), 4)

    def test_log_takes_only_counts_and_codes(self):
        out = io.StringIO()
        ctx = R.Ctx(self.st, NOW, "local", time.monotonic() + 5, None, "x", out)
        ctx.log("ok", n=3, ms=12.7, flag=True, line="Card A owes 4,000 AED", money=None)
        ctx.log("Not a code!")
        self.assertEqual(out.getvalue().splitlines(), ["crew x ok n=3 ms=13 flag=1", "crew x bad_code"])

    def test_forever_sleeps_between_ticks(self):
        naps = []
        ag = R.Agent("z", 15, 5, 1, lambda ctx: {"code": "ok"})
        old = R.REGISTRY.copy()
        R.REGISTRY.clear()
        R.REGISTRY["z"] = ag
        orig = R.agents
        R.agents = lambda: [ag]
        try:
            rc = R.forever(lambda: self.st, "oracle", 30, exit_on_code_change=False, out=io.StringIO(), max_ticks=2, sleep=naps.append)
        finally:
            R.agents = orig
            R.REGISTRY.clear()
            R.REGISTRY.update(old)
        self.assertEqual(rc, 0)
        self.assertEqual(len(naps), 1)
        self.assertTrue(60 <= naps[0] <= 900)


if __name__ == "__main__":
    unittest.main()
