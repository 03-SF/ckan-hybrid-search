# CKAN hybrid dataset search: Assignments 3 and 4 prototype

CSE325 Software Construction and Development, Assignment 3.
Group: Sumrun Fatima (FA23-BSE-091) and Sidra Zubair (FA23-BSE-102), BSE-7B.

This prototype implements the design from Assignments 1 and 2. It adds a hybrid
(keyword + embedding) search to an environmental CKAN catalogue. The AI part is a
pretrained word-vector model (spaCy `en_core_web_md` 3.8.0, run locally). The AI sits
behind a replaceable interface, and the system falls back to conventional keyword search
whenever the AI fails, times out, returns invalid output, or is switched off.

> **Data notice.** `data/corpus.json` is a seeded *synthetic* CKAN-style snapshot
> (300 records, 134 queries). The build environment could not reach the DataVic API.
> All results in `reports/` were measured on this synthetic data. They do not show
> how the system would perform on DataVic. See the report, section 7.

## Folder structure

```
src/hybrid_search/
  ai/            AI component: interface.py (contract), embedding.py, local_adapter.py,
                 http_adapter.py (provider B), mock_adapter.py, factory.py
  rules/         Deterministic business rules: query_validator, candidate_gate,
                 rank_fusion (RRF), review_policy (confidence threshold),
                 output_validator, privacy
  data_access/   repository (package_show stand-in), lexical_search (CKAN dismax/BM25),
                 feedback_store (SQLite: search_event, review_queue, search_feedback)
  config/        settings.py: all configuration from environment variables
  services/      coordinator.py: orchestration, timeout, fallback, logging
  web/           Flask UI (stand-in for the CKAN templates)
  bootstrap.py   composition root; cli.py: command-line entry point
data/            generate_corpus.py (seeded generator), corpus.json, queries.json, synonyms.json
evaluation/      metrics.py, run_evaluation.py, supplementary_analysis.py
scripts/         fake_embedding_server.py, secret_scan.py, import_graph.py, capture_run_evidence.py
tests/           unit/ integration/ system/ ai/ failure/ nonfunctional/  (TC-01..TC-39)
reports/         test runs, coverage, lint, evaluation results, run evidence (screenshots, logs)
```

## Setup (Python 3.11 to 3.13; results were produced with 3.13.18)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt  # exact versions; includes the model wheel from GitHub
pip install -e .
cp .env.example .env                 # optional; defaults work without it
```

## Run

```bash
python -m hybrid_search.cli "is it safe to swim at the beach"          # hybrid
python -m hybrid_search.cli "is it safe to swim at the beach" --mode conventional
python -m hybrid_search.cli "river water levels" --org mwu --json
HYBRID_AI_ENABLED=false python -m hybrid_search.cli "enterococci"      # feature flag off
python -m hybrid_search.web.app        # UI at http://127.0.0.1:5000
```

Reviewer pages (`/review`, `/admin/logs`) need the demo header `X-Demo-Role: reviewer`.
This header is a stand-in for CKAN authentication.

**Switch provider (no code change):**
```bash
FAKE_PROVIDER_KEY=my-local-key python scripts/fake_embedding_server.py --port 8765 &
HYBRID_PROVIDER=http HYBRID_REMOTE_URL=http://127.0.0.1:8765 HYBRID_REMOTE_API_KEY=my-local-key \
  python -m hybrid_search.cli "germs in sea water"
HYBRID_PROVIDER=mock python -m hybrid_search.cli "enterococci"
```

## Test, lint, evaluate

```bash
pytest -v --cov=hybrid_search --cov-branch          # 83 tests (TC-01..TC-39 + extras)
pytest -m "not slow"                                # fast subset without the real model
ruff check src tests scripts evaluation data && ruff format --check src tests scripts evaluation data
radon cc -s -a src && radon mi -s src
python scripts/secret_scan.py --history
python data/generate_corpus.py --seed 2026          # regenerates identical corpus/queries
python evaluation/run_evaluation.py --tune          # dev split only
python evaluation/run_evaluation.py --split test --seed 2026 --repeats 3 --out reports/eval
python evaluation/supplementary_analysis.py
```

The rankings and metrics are deterministic for a fixed seed and fixed versions (TC-39).
Latency figures depend on the machine.

## Configuration and secrets

Configuration is read only from `HYBRID_*` environment variables (see `.env.example`).
`.env` is git-ignored. The remote API key is never logged and is hidden from `repr()`.
Raw queries are not logged. Only an HMAC of each query is stored.

## Contribution and version history

Commits are authored by the group, with Claude (Anthropic) credited as co-author
(`Co-authored-by` trailer) where it was used as a coding assistant. The AI tool declaration
is in the Assignment 3 and 4 reports. The history was rewritten on 18 Dec 2026 to set the
author fields; older reports and result files quote the earlier commit IDs. Old -> new IDs
are listed in `docs/commit_id_map.md`.

## Third-party components

spaCy and en_core_web_md (MIT), NLTK Snowball stemmer (Apache 2.0), NumPy (BSD), Flask
(BSD), pytest, pytest-cov, ruff, radon. The CKAN search defaults were taken from CKAN 2.12.1
`ckan/lib/search/query.py` and `ckan/config/solr/schema.xml` (AGPL; read for reference only, not copied).

## Assignment 4: V0 / V1 / V2 comparison

Tags: `a3-final` (V1, the Assignment 3 submission) and `a4-final` (V2).
V2 changes the semantic module: `ai/calibrated_adapter.py` scores each record by how far it
stands out from the query's own similarity distribution (tanh(z/2), threshold 0.40).
Switch back to V1 behaviour with `HYBRID_CALIBRATION=none HYBRID_CONFIDENCE_THRESHOLD=0.55`.

```bash
python data/a4_make_test_set.py                     # 30 new cases -> data/a4_test_set.json
git worktree add ../a3-final a3-final               # V0 and V1 code exactly as submitted
python evaluation/a4_compare.py --a3 ../a3-final --runs 3
#   -> reports/a4/results.csv (case, version, run, output, pass, P@5, fallback, response time)
#   -> reports/a4/summary.json
pytest -v                                           # 91 tests: A3 suite + TC-40..TC-47 (tests/a4)
```

Pass rule and acceptance criteria (written before the runs): `docs/a4/evaluation_plan.md`.
Prompts and unedited tool outputs: `docs/a4/prompt.md`, `raw_output.py`, `prompt2.md`, `raw_output2.py`.
