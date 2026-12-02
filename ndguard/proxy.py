"""ndguard proxy (phase P5): an OpenAI-compatible reverse proxy in front of a llama.cpp server; the agent needs no code change.

    python -m ndguard proxy --upstream http://127.0.0.1:8080 --port 8090 --canary canary.json --switch adb --adb-serial SER \\
        --start-cmd "..." --stop-cmd "..." --server-log /data/local/tmp/llm/logs/npu.log
Point the agent's base URL at http://127.0.0.1:8090. POST /v1/chat/completions is counted: before every BLOCK-th request the guard runs the
canary pair (and the switch, if the pair differs); the request itself is forwarded byte for byte. Every other path is forwarded unchanged.
GET /ndguard/status returns the guard's state. All forwards are serialized under one lock (a llama-server with one slot serves one request
at a time anyway), so no request is in flight during a restart; a request that arrives during a restart waits, so give the agent a client
timeout longer than a restart (we allow 300 s).
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .guard import NoFixInBuild, SwitchFailed
from .wrapper import GuardedClient

CHAT = "/v1/chat/completions"


def make_server(upstream: str, client: GuardedClient, port: int = 0, host: str = "127.0.0.1", timeout_s: float = 300.0) -> ThreadingHTTPServer:
    upstream = upstream.rstrip("/")
    lock = client._lock

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)

        def _forward(self, method: str, data: bytes | None) -> None:
            r = urllib.request.Request(upstream + self.path, data=data, method=method,
                                       headers={"Content-Type": self.headers.get("Content-Type", "application/json")} if data is not None else {})
            try:
                with urllib.request.urlopen(r, timeout=timeout_s) as f:
                    self._send(f.status, f.read(), f.headers.get("Content-Type", "application/json"))
            except urllib.error.HTTPError as e:
                self._send(e.code, e.read())
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                self._send(502, json.dumps({"error": f"upstream: {e}"}).encode())

        def do_GET(self):
            if self.path == "/ndguard/status":
                self._send(200, json.dumps(client.status()).encode())
            else:
                with lock:
                    self._forward("GET", None)

        def do_POST(self):
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            with lock:
                if self.path == CHAT:
                    try:
                        client._check_if_due()
                    except (NoFixInBuild, SwitchFailed) as e:      # strict mode: refuse the request, say why
                        self._send(503, json.dumps({"error": f"ndguard: {e}"}).encode())
                        return
                    client.calls += 1
                self._forward("POST", data)

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    return srv


def serve_in_thread(srv: ThreadingHTTPServer) -> threading.Thread:
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return t
