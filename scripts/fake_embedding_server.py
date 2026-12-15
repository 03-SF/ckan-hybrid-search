"""Local stand-in for a remote embedding provider (provider B).

Serves the same spaCy model over HTTP so the provider swap can be tested
without any external service. Requires FAKE_PROVIDER_KEY in the env.

    FAKE_PROVIDER_KEY=test-key python scripts/fake_embedding_server.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(encoder, api_key: str, delay_s: float = 0.0, mode: str = "ok"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output quiet; no query logging
            pass

        def _send(self, code: int, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self._send(200 if self.path == "/health" else 404, b"{}")

        def do_POST(self):  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {api_key}":
                return self._send(401, b'{"error":"unauthorized"}')
            n = int(self.headers.get("Content-Length", 0))
            text = json.loads(self.rfile.read(n) or b"{}").get("text", "")
            if delay_s:
                time.sleep(delay_s)
            if mode == "malformed":
                return self._send(200, b"[not valid json")
            if mode == "json_list":
                return self._send(200, b"[0.1, 0.2]")
            vec = encoder.encode(text).tolist()
            body = {"vector": vec, "model_id": encoder.model_id}
            return self._send(200, json.dumps(body).encode())

    return Handler


def serve(encoder, api_key: str, port: int = 0, delay_s: float = 0.0, mode: str = "ok"):
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(encoder, api_key, delay_s, mode))


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from hybrid_search.ai.embedding import SpacyVectorEncoder

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    key = os.environ["FAKE_PROVIDER_KEY"]
    srv = serve(SpacyVectorEncoder(), key, a.port)
    print(f"fake provider on http://127.0.0.1:{a.port}")
    srv.serve_forever()
