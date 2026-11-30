"""Where the crew keeps everything: JSON documents in one key-value table.

Two stores with the same small API:

* ``TursoStore``: a Turso (libSQL) database over its plain HTTPS ``/v2/pipeline`` API. It uses the same table as the
  Knowledge app, ``kv(path PRIMARY KEY, body, ver, updated)``, and every write is a compare-and-swap on ``ver``, so two
  hosts (or two copies of one host) can never silently overwrite each other.
* ``LocalStore``: a folder of JSON files, for tests and ``--local`` runs. Versions live in a ``.ver`` file next to each
  document and writes are serialised with a file lock, so the compare-and-swap behaves the same way.

API (both stores)::

    get(path, default=None)            -> the document, or default
    get_ver(path)                      -> (document or None, ver)   ver 0 means "not there"
    ver(path)                          -> ver only (a small read: forever mode polls the money summary's version with it)
    put(path, obj, expect_ver=None)    -> bool   expect_ver None: always write; 0: only if absent; n: only if still n
    update(path, fn, default=None)     -> the new document (fn(old) -> new; return NO_CHANGE to write nothing)
    delete(path), list(dir)

Nothing here ever prints or returns the token, and errors say what went wrong without echoing any stored content.
"""
import fcntl
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MAX_BYTES = 900_000          # the same limit the Knowledge app keeps (one record stays under 900 KB)
NO_CHANGE = object()         # returned by an update() function: keep the document as it is, write nothing


class StoreError(Exception):
    pass


def safe_path(path):
    """Paths use only letters, digits, - _ . and /, with no empty, '.' or '..' parts."""
    parts = [p for p in str(path).split("/") if p]
    if not parts or any(p in (".", "..") or not all(c.isalnum() or c in "-_." for c in p) for p in parts):
        raise StoreError("bad storage path")
    return "/".join(parts)


def _encode(obj):
    data = json.dumps(obj, ensure_ascii=False)
    if len(data.encode()) > MAX_BYTES:
        raise StoreError("too large to store")
    return data


class LocalStore:
    """A folder of JSON files. Each document's version sits in '<file>.ver'; a missing .ver for an existing file counts as 1, so
    files copied in by hand (a fixture summary, say) are read like any other."""
    kind = "local"

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._tlock = threading.Lock()

    def _file(self, path):
        return self.root / safe_path(path)

    def _locked(self):
        store = self

        class _L:
            def __enter__(self):
                store._tlock.acquire()
                self.fd = os.open(store.root / ".lock", os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(self.fd, fcntl.LOCK_EX)

            def __exit__(self, *a):
                fcntl.flock(self.fd, fcntl.LOCK_UN)
                os.close(self.fd)
                store._tlock.release()
        return _L()

    def _read(self, path):
        f = self._file(path)
        if not f.exists():
            return None, 0
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            raise StoreError("stored file is damaged: " + safe_path(path))
        v = f.with_name(f.name + ".ver")
        try:
            ver = int(v.read_text().strip()) if v.exists() else 1
        except ValueError:
            ver = 1
        return obj, ver

    def _write(self, path, data, ver):
        f = self._file(path)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp")
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, f)
        vt = f.with_name(f.name + ".ver.tmp")
        vt.write_text(str(ver))
        os.replace(vt, f.with_name(f.name + ".ver"))

    def get_ver(self, path):
        with self._locked():
            return self._read(path)

    def get(self, path, default=None):
        obj, ver = self.get_ver(path)
        return default if not ver else obj

    def ver(self, path):
        with self._locked():
            f = self._file(path)
            if not f.exists():
                return 0
            v = f.with_name(f.name + ".ver")
            try:
                return int(v.read_text().strip()) if v.exists() else 1
            except ValueError:
                return 1

    def put(self, path, obj, expect_ver=None):
        data = _encode(obj)
        with self._locked():
            _cur, ver = self._read(path)
            if expect_ver is not None and ver != expect_ver:
                return False
            self._write(path, data, ver + 1)
            return True

    def update(self, path, fn, default=None):
        with self._locked():
            cur, ver = self._read(path)
            new = fn(default if not ver else cur)
            if new is NO_CHANGE:
                return cur if ver else default
            self._write(path, _encode(new), ver + 1)
            return new

    def delete(self, path):
        with self._locked():
            f = self._file(path)
            for p in (f, f.with_name(f.name + ".ver")):
                if p.exists():
                    p.unlink()

    def list(self, d):
        base = self._file(d)
        if not base.is_dir():
            return []
        return sorted(p.name for p in base.iterdir() if p.is_file() and not p.name.endswith((".ver", ".tmp")))


class TursoStore:
    """The same table and SQL as the Knowledge app's TursoStore: kv(path TEXT PRIMARY KEY, body TEXT NOT NULL, ver INTEGER NOT NULL
    DEFAULT 1, updated INTEGER NOT NULL). An insert starts at ver 1; every update is 'UPDATE ... SET ver = ver + 1 WHERE path = ? AND
    ver = ?', and update() re-reads with a short random back-off when someone else wrote first."""
    kind = "turso"

    def __init__(self, url, token, timeout=20):
        if not url or not token:
            raise StoreError("a Turso database URL and token are required")
        u = url.strip().rstrip("/")
        self.url = ("https://" + u.split("://", 1)[1] if "://" in u and not u.startswith("http") else u) + "/v2/pipeline"
        self._token = token.strip()
        self._ready = False
        self.timeout = timeout

    def _exec(self, *stmts):
        """Run SQL statements in one round trip. Each stmt is (sql, [args]). Returns one result dict per statement."""
        init = not self._ready
        if init:
            stmts = (("CREATE TABLE IF NOT EXISTS kv (path TEXT PRIMARY KEY, body TEXT NOT NULL, ver INTEGER NOT NULL DEFAULT 1, "
                      "updated INTEGER NOT NULL)", []),) + stmts

        def arg(v):
            return {"type": "integer", "value": str(v)} if isinstance(v, int) else {"type": "text", "value": v}
        body = {"requests": [{"type": "execute", "stmt": {"sql": sql, "args": [arg(a) for a in args]}} for sql, args in stmts]
                + [{"type": "close"}]}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": "Bearer " + self._token, "Content-Type": "application/json",
                                              "User-Agent": "crew-store"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise StoreError({401: "the database rejected the token", 404: "database not found"}.get(e.code, "database error %s" % e.code))
        except Exception as e:  # noqa: BLE001 (network trouble of any kind: one plain line, never the URL or token)
            raise StoreError("database unreachable (%s)" % type(e).__name__)
        res = []
        for item in out.get("results", [])[:len(stmts)]:
            if item.get("type") != "ok":
                raise StoreError("the database refused a statement")
            res.append((item.get("response") or {}).get("result") or {})
        if len(res) != len(stmts):
            raise StoreError("the database gave an incomplete answer")
        if init:
            self._ready, res = True, res[1:]
        return res

    def get_ver(self, path):
        rows = self._exec(("SELECT body, ver FROM kv WHERE path = ?", [safe_path(path)]))[0].get("rows") or []
        if not rows:
            return None, 0
        try:
            return json.loads(rows[0][0]["value"]), int(rows[0][1]["value"])
        except ValueError:
            raise StoreError("stored file is damaged: " + safe_path(path))

    def get(self, path, default=None):
        obj, ver = self.get_ver(path)
        return default if not ver else obj

    def ver(self, path):
        rows = self._exec(("SELECT ver FROM kv WHERE path = ?", [safe_path(path)]))[0].get("rows") or []
        try:
            return int(rows[0][0]["value"]) if rows else 0
        except (KeyError, IndexError, TypeError, ValueError):
            raise StoreError("the database gave an odd answer")

    def _cas(self, path, data, ver):
        now = int(time.time())
        if ver:
            r = self._exec(("UPDATE kv SET body = ?, ver = ver + 1, updated = ? WHERE path = ? AND ver = ?", [data, now, path, ver]))[0]
        else:
            r = self._exec(("INSERT OR IGNORE INTO kv (path, body, ver, updated) VALUES (?, ?, 1, ?)", [path, data, now]))[0]
        return int(r.get("affected_row_count") or 0) == 1

    def put(self, path, obj, expect_ver=None):
        path = safe_path(path)
        if expect_ver is None:
            self.update(path, lambda _old: obj)
            return True
        return self._cas(path, _encode(obj), int(expect_ver))

    def update(self, path, fn, default=None):
        path = safe_path(path)
        for attempt in range(25):
            if attempt:   # someone else wrote first: wait a random moment so writers stop colliding, then re-read
                time.sleep(random.uniform(0, 0.03) * min(attempt, 8))
            cur, ver = self.get_ver(path)
            new = fn(default if not ver else cur)
            if new is NO_CHANGE:
                return cur if ver else default
            if self._cas(path, _encode(new), ver):
                return new
        raise StoreError("could not save after retries (the record kept changing)")

    def delete(self, path):
        self._exec(("DELETE FROM kv WHERE path = ?", [safe_path(path)]))

    def list(self, d):
        d = safe_path(d)
        rows = self._exec(("SELECT path FROM kv WHERE substr(path, 1, ?) = ?", [len(d) + 1, d + "/"]))[0].get("rows") or []
        return sorted(n for n in (r[0]["value"][len(d) + 1:] for r in rows) if n and "/" not in n)


def from_env(local_dir=None):
    """A TursoStore when INVESTICO_TURSO_URL and INVESTICO_TURSO_TOKEN are set (and no local folder was asked for), else a LocalStore
    on `local_dir`, else None (nothing configured)."""
    if local_dir:
        return LocalStore(local_dir)
    url, tok = os.environ.get("INVESTICO_TURSO_URL", "").strip(), os.environ.get("INVESTICO_TURSO_TOKEN", "").strip()
    if url and tok:
        return TursoStore(url, tok)
    return None
