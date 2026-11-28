"""A tiny stand-in for Turso's /v2/pipeline endpoint, backed by a real in-memory SQLite database that runs the real SQL
(the same fake the Knowledge app tests its store with)."""
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeTurso:
    def __init__(self, token="test-token-1"):
        fake = self
        self.db, self.lock, self.calls = sqlite3.connect(":memory:", check_same_thread=False), threading.Lock(), 0

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.headers.get("Authorization") != "Bearer " + token or self.path != "/v2/pipeline":
                    self.send_response(401 if self.path == "/v2/pipeline" else 404)
                    self.end_headers()
                    return
                out = []
                with fake.lock:
                    fake.calls += 1
                    for r in body["requests"]:
                        if r["type"] == "close":
                            out.append({"type": "ok", "response": {"type": "close"}})
                            continue
                        try:
                            args = [int(a["value"]) if a["type"] == "integer" else a["value"] for a in r["stmt"].get("args", [])]
                            cur = fake.db.execute(r["stmt"]["sql"], args)
                            rows = [[{"type": "integer", "value": str(v)} if isinstance(v, int) else {"type": "text", "value": v}
                                     for v in row] for row in cur.fetchall()]
                            fake.db.commit()
                            out.append({"type": "ok", "response": {"type": "execute",
                                                                    "result": {"rows": rows, "affected_row_count": max(cur.rowcount, 0)}}})
                        except Exception as e:  # noqa: BLE001
                            out.append({"type": "error", "error": {"message": str(e)}})
                raw = json.dumps({"results": out}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.db.close()
