"""Capture one complete live run (UI screenshots + logs) for the report.

    python scripts/capture_run_evidence.py
Writes reports/run_evidence/*.png, run_log.jsonl and feedback.sqlite3.
"""

from __future__ import annotations

import shutil
import socket
import sys
import threading
from dataclasses import replace
from pathlib import Path

from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "reports" / "run_evidence"

from hybrid_search.bootstrap import build_coordinator  # noqa: E402
from hybrid_search.config.settings import Settings  # noqa: E402
from hybrid_search.web.app import create_app  # noqa: E402


def closed_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start(app):
    srv = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    base = replace(
        Settings.from_env({}),
        log_path=str(OUT / "run_log.jsonl"),
        feedback_db=str(OUT / "feedback.sqlite3"),
        hmac_secret="evidence-run-secret",
    )
    srv1, url1 = start(create_app(build_coordinator(base)))
    broken = replace(
        base, provider="http", remote_url=f"http://127.0.0.1:{closed_port()}", remote_api_key="x"
    )
    srv2, url2 = start(create_app(build_coordinator(broken)))
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1100, "height": 1250})
        shots = [
            ("01_hybrid_results", f"{url1}/search?q=is+it+safe+to+swim+at+the+beach&mode=hybrid"),
            (
                "02_conventional_same_query",
                f"{url1}/search?q=is+it+safe+to+swim+at+the+beach&mode=conventional",
            ),
            ("03_low_confidence_review", f"{url1}/search?q=how+noisy+is+my+street&mode=hybrid"),
            ("04_validation_error", f"{url1}/search?q=%3Cscript%3Ealert(1)%3C/script%3E"),
            ("05_fallback_provider_down", f"{url2}/search?q=recreational+water+enterococci&mode=hybrid"),
        ]
        for name, u in shots:
            pg.goto(u)
            pg.screenshot(path=str(OUT / f"{name}.png"), full_page=False)
        pg.goto(f"{url1}/review")
        pg.screenshot(path=str(OUT / "06_review_denied_public.png"))
        rp = b.new_page(
            viewport={"width": 1100, "height": 900}, extra_http_headers={"X-Demo-Role": "reviewer"}
        )
        rp.goto(f"{url1}/review")
        rp.screenshot(path=str(OUT / "07_review_queue_reviewer.png"))
        b.close()
    srv1.shutdown()
    srv2.shutdown()
    print("saved", sorted(x.name for x in OUT.iterdir()))


if __name__ == "__main__":
    main()
