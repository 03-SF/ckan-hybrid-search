"""Group G - performance, concurrency, secrets, access control. REQ: R8, R15."""

import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hybrid_search.ai.mock_adapter import MockRetriever
from hybrid_search.web.app import create_app
from tests.conftest import read_log

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "nf_tests"


@pytest.mark.slow
def test_tc31_response_time_target(real_coord):
    all_q = json.loads((ROOT / "data/queries.json").read_text())
    qs = [q["text"] for q in all_q if q["group"] != "identifier"]
    real_coord.search({"q": "warm up"})
    times = []
    for i in range(100):
        t0 = time.perf_counter()
        real_coord.search({"q": qs[i % len(qs)]})
        times.append((time.perf_counter() - t0) * 1000)
    p95 = sorted(times)[94]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tc31_latency.json").write_text(
        json.dumps(
            {
                "n": 100,
                "p50_ms": statistics.median(times),
                "p95_ms": p95,
                "max_ms": max(times),
                "target_p95_ms": 2000,
            },
            indent=1,
        )
    )
    assert p95 < 2000


@pytest.mark.slow
def test_tc32_concurrent_users(real_coord):
    qs = [
        "salty soil on farms",
        "river water levels",
        "germs in sea water",
        "loud traffic sounds near homes",
    ] * 5
    seq = {q: [i.package_id for i in real_coord.search({"q": q}).results] for q in set(qs)}
    with ThreadPoolExecutor(max_workers=20) as ex:
        resps = list(ex.map(lambda q: (q, real_coord.search({"q": q})), qs))
    ids = [r.request_id for _, r in resps]
    assert len(ids) == len(set(ids)) == 20  # nothing lost or duplicated
    errors = sum(1 for _, r in resps if r.fallback)
    mismatches = sum(1 for q, r in resps if [i.package_id for i in r.results] != seq[q])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tc32_concurrency.json").write_text(
        json.dumps(
            {"requests": 20, "workers": 20, "fallbacks": errors, "result_mismatches": mismatches}, indent=1
        )
    )
    assert errors <= 1 and mismatches <= errors


def test_tc33_no_secrets_in_repository():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/secret_scan.py"), "--history"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_tc34_access_control(make_coord, settings):
    app = create_app(make_coord(MockRetriever()))
    c = app.test_client()
    assert c.get("/review").status_code == 403
    assert c.get("/admin/logs", headers={"X-Demo-Role": "public"}).status_code == 403
    assert c.post("/review/1", data={"decision": "accepted"}).status_code == 403
    assert sum(1 for e in read_log(settings.log_path) if e["event"] == "access_denied") == 3
    assert c.get("/review", headers={"X-Demo-Role": "reviewer"}).status_code == 200
