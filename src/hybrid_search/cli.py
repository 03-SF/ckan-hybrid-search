"""Command line entry point.

python -m hybrid_search.cli "is it safe to swim at the beach"
python -m hybrid_search.cli "river water levels" --mode conventional --org mwu
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from hybrid_search.bootstrap import build_coordinator
from hybrid_search.config.settings import Settings, load_dotenv
from hybrid_search.rules.query_validator import ValidationError
from hybrid_search.services.coordinator import SearchUnavailableError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CKAN hybrid dataset search prototype")
    ap.add_argument("query")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "conventional"])
    ap.add_argument("--org", default="")
    ap.add_argument("--format", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    load_dotenv()
    coord = build_coordinator(Settings.from_env())
    try:
        resp = coord.search(
            {"q": args.query, "mode": args.mode, "filters": {"organization": args.org, "format": args.format}}
        )
    except ValidationError as exc:
        print(f"Invalid input - {exc.field}: {exc.message}")
        return 2
    except SearchUnavailableError:
        print("Search is unavailable. Please try again later.")
        return 3
    if args.json:
        print(json.dumps(asdict(resp), indent=2))
        return 0
    print(
        f"request {resp.request_id} | mode used: {resp.mode_used} | fallback: {resp.fallback}"
        f" ({resp.fallback_reason}) | model: {resp.model_version} | {resp.latency_ms:.1f} ms"
    )
    if resp.notice:
        print("NOTICE:", resp.notice)
    for i, it in enumerate(resp.results, 1):
        sim = f" sim={it.similarity:.3f}" if it.similarity is not None else ""
        print(f"{i:2d}. [{it.label}]{sim} {it.package_id} {it.title}")
    for it in resp.review_candidates:
        print(f"    review: {it.package_id} sim={it.similarity:.3f} {it.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
