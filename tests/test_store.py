import os
import tempfile
import threading
import unittest

from crew import store as S
from fake_turso import FakeTurso


class Common:
    """The same behaviour from both stores."""

    def make(self):
        raise NotImplementedError

    def test_roundtrip_versions_and_list(self):
        st = self.make()
        self.assertEqual(st.get("crew/a.json", "none"), "none")
        self.assertEqual(st.get_ver("crew/a.json"), (None, 0))
        self.assertTrue(st.put("crew/a.json", {"n": 1}))
        self.assertEqual(st.get_ver("crew/a.json"), ({"n": 1}, 1))
        st.put("crew/b.json", [1, 2])
        st.put("crew/deep/c.json", 3)
        self.assertEqual(st.list("crew"), ["a.json", "b.json"])
        self.assertEqual(st.update("crew/a.json", lambda d: {"n": d["n"] + 1}), {"n": 2})
        self.assertEqual(st.get_ver("crew/a.json")[1], 2)
        self.assertEqual(st.update("crew/a.json", lambda d: S.NO_CHANGE), {"n": 2})
        self.assertEqual(st.get_ver("crew/a.json")[1], 2)            # NO_CHANGE wrote nothing
        st.delete("crew/b.json")
        self.assertEqual(st.list("crew"), ["a.json"])

    def test_compare_and_swap(self):
        st = self.make()
        self.assertTrue(st.put("crew/lock.json", {"h": "a"}, expect_ver=0))
        self.assertFalse(st.put("crew/lock.json", {"h": "b"}, expect_ver=0))      # already there
        _obj, ver = st.get_ver("crew/lock.json")
        self.assertTrue(st.put("crew/lock.json", {"h": "c"}, expect_ver=ver))
        self.assertFalse(st.put("crew/lock.json", {"h": "d"}, expect_ver=ver))    # someone wrote in between
        self.assertEqual(st.get("crew/lock.json"), {"h": "c"})

    def test_concurrent_updates_do_not_lose_writes(self):
        a, b = self.make(), self.make_second()
        a.put("crew/count.json", {"n": 0})

        def bump(st):
            for _ in range(10):
                st.update("crew/count.json", lambda d: {"n": d["n"] + 1}, {"n": 0})
        ts = [threading.Thread(target=bump, args=(st,)) for st in (a, b, a, b)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(a.get("crew/count.json"), {"n": 40})

    def test_bad_paths_are_refused(self):
        st = self.make()
        for p in ("../x.json", "crew/../x.json", "crew/a b.json", "", "crew/./x"):
            with self.assertRaises(S.StoreError):
                st.put(p, 1)


class LocalStoreTest(Common, unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def make(self):
        return S.LocalStore(self.dir)

    make_second = make

    def test_hand_copied_file_reads_as_version_one(self):
        os.makedirs(os.path.join(self.dir, "money"))
        with open(os.path.join(self.dir, "money", "summary.json"), "w") as f:
            f.write('{"asOf": "2026-01-01"}')
        self.assertEqual(self.make().get_ver("money/summary.json"), ({"asOf": "2026-01-01"}, 1))


class TursoStoreTest(Common, unittest.TestCase):
    def setUp(self):
        self.db = FakeTurso()
        self.addCleanup(self.db.stop)

    def make(self):
        return S.TursoStore(self.db.url, "test-token-1")

    make_second = make

    def test_same_table_and_url_rules(self):
        st = self.make()
        st.put("x/y.json", {"k": 1})
        cols = [r[1] for r in self.db.db.execute("PRAGMA table_info(kv)").fetchall()]
        self.assertEqual(cols, ["path", "body", "ver", "updated"])
        self.assertEqual(self.db.db.execute("SELECT ver FROM kv WHERE path='x/y.json'").fetchone()[0], 1)
        self.assertEqual(S.TursoStore("libsql://my-db.example.io/", "t").url, "https://my-db.example.io/v2/pipeline")

    def test_bad_token_never_echoed(self):
        bad = S.TursoStore(self.db.url, "BADTOKEN-zz9q")
        with self.assertRaises(S.StoreError) as cm:
            bad.get("crew/a.json")
        self.assertNotIn("BADTOKEN-zz9q", str(cm.exception))

    def test_from_env(self):
        os.environ.update(INVESTICO_TURSO_URL=self.db.url, INVESTICO_TURSO_TOKEN="test-token-1")
        try:
            self.assertEqual(S.from_env().kind, "turso")
            self.assertEqual(S.from_env(tempfile.mkdtemp()).kind, "local")       # --local wins
        finally:
            os.environ.pop("INVESTICO_TURSO_URL"), os.environ.pop("INVESTICO_TURSO_TOKEN")
        self.assertIsNone(S.from_env())


if __name__ == "__main__":
    unittest.main()
