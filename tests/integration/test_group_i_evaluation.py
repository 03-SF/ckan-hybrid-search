"""Group I - evaluation harness. REQ: R10."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.slow


def _run(out):
    subprocess.run(
        [
            sys.executable,
            "evaluation/run_evaluation.py",
            "--split",
            "test",
            "--seed",
            "2026",
            "--repeats",
            "1",
            "--out",
            str(out),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return json.loads((out / "summary.json").read_text())


def test_tc38_and_tc39_baseline_and_ai_same_test_set_reproducible(tmp_path):
    a = _run(tmp_path / "a")
    rows = (tmp_path / "a" / "per_query.csv").read_text().splitlines()[1:]
    n_test = sum(1 for q in json.loads((ROOT / "data/queries.json").read_text()) if q["split"] == "test")
    assert len(rows) == 4 * n_test  # every method, every query
    for m in ("conventional", "synonym", "embedding", "hybrid"):
        assert 0.0 <= a["summary"][m]["ndcg10"] <= 1.0 and 0.0 <= a["summary"][m]["p5"] <= 1.0
    b = _run(tmp_path / "b")
    assert a["summary"] == b["summary"] and a["stats"] == b["stats"]  # TC-39
