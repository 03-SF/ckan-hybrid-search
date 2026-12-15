"""End-to-end through the command line with the real model (TC-15 variant)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _cli(tmp_path, *args, extra_env=None):
    env = {
        **os.environ,
        "HYBRID_LOG_PATH": str(tmp_path / "s.log"),
        "HYBRID_FEEDBACK_DB": str(tmp_path / "f.db"),
        **(extra_env or {}),
    }
    return subprocess.run(
        [sys.executable, "-m", "hybrid_search.cli", *args], cwd=ROOT, env=env, capture_output=True, text=True
    )


@pytest.mark.slow
def test_cli_hybrid_end_to_end(tmp_path):
    r = _cli(tmp_path, "is it safe to swim at the beach", "--json")
    out = json.loads(r.stdout)
    assert r.returncode == 0 and out["mode_used"] == "hybrid" and out["results"]
    assert (tmp_path / "s.log").exists() and (tmp_path / "f.db").exists()


def test_cli_ai_disabled_and_invalid_input(tmp_path):
    r = _cli(tmp_path, "enterococci", extra_env={"HYBRID_AI_ENABLED": "false"})
    assert r.returncode == 0 and "mode used: conventional" in r.stdout
    r = _cli(tmp_path, "<script>x</script>", extra_env={"HYBRID_AI_ENABLED": "false"})
    assert r.returncode == 2 and "Invalid input" in r.stdout


def test_cli_mock_provider_by_configuration(tmp_path):
    r = _cli(tmp_path, "enterococci", extra_env={"HYBRID_PROVIDER": "mock"})
    assert r.returncode == 0 and "model: mock-1" in r.stdout
