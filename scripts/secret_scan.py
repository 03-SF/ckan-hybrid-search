"""Small secret scanner for the repository and (optionally) its git history.

Flags: private keys, AWS/GitHub/OpenAI-style tokens and high-entropy values
assigned to key/secret/token/password names. Exit code 1 if anything found.

    python scripts/secret_scan.py --history
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

PATTERNS = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    "openai_style": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
}
ASSIGN = re.compile(r"(?i)(api[_-]?key|secret|token|password|passwd)\s*[:=]\s*['\"]?([A-Za-z0-9_\-+/=]{16,})")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "htmlcov", "reports", "logs"}


def entropy(s: str) -> float:
    c = Counter(s)
    return -sum(n / len(s) * math.log2(n / len(s)) for n in c.values())


def scan_text(text: str, where: str) -> list[str]:
    hits = []
    for name, pat in PATTERNS.items():
        hits += [f"{where}: {name}" for _ in pat.finditer(text)]
    for m in ASSIGN.finditer(text):
        v = m.group(2)
        if re.search(r"[A-Za-z]", v) and re.search(r"\d", v) and entropy(v) >= 3.5:
            hits.append(f"{where}: high-entropy value for '{m.group(1)}'")
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", action="store_true")
    a = ap.parse_args()
    root = Path(".")
    hits: list[str] = []
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
    if ".env" in tracked:
        hits.append(".env is tracked by git")
    for p in root.rglob("*"):
        if p.is_file() and not (set(p.parts) & SKIP_DIRS) and p.suffix not in {".png", ".sqlite3", ".pyc"}:
            try:
                hits += scan_text(p.read_text(encoding="utf-8"), str(p))
            except UnicodeDecodeError:
                continue
    if a.history:
        log = subprocess.run(["git", "log", "-p", "--all"], capture_output=True, text=True).stdout
        hits += scan_text(log, "git-history")
    for h in hits:
        print("FOUND", h)
    print(f"secret scan: {len(hits)} finding(s); history={'yes' if a.history else 'no'}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
