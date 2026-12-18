# A4 Q2(a): prompt 2 given to the code-generation tool (after attempt 1 was rejected)

Tool: Claude Opus 5.5 (claude-opus-5-5), same session, 18 December 2026.
Attempt 1 (SIF weighting, docs/a4/prompt.md) did not beat V1 on the development split
(reports/a4/dev_sif_ablation.txt), so it was rejected. The answer to this prompt was
saved unedited as docs/a4/raw_output2.py.

---

In the Python project ckan-hybrid-search, src/hybrid_search/ai/local_adapter.py has
LocalEmbeddingRetriever.retrieve(query, depth). It returns a SemanticResult whose candidates
hold raw cosine similarities. The coordinator accepts a semantic-only candidate when its
similarity is >= 0.55 (rules/review_policy.py).
The Assignment 3 error analysis (report Section 6.3) found:
type 5, queries with no answer ("stock market prices", "space station orbit") still reach
raw similarities of 0.55-0.65 with many records, so 4 of 7 returned results;
type 3, some real queries ("how noisy is my street") have correct records below 0.55.
So a raw cosine value means different things for different queries.
Write a new class CalibratedEmbeddingRetriever with the same interface as
LocalEmbeddingRetriever (constructor (encoder, index), model_version attribute,
health(), retrieve(query, depth) -> SemanticResult). It must compute the query's cosine
similarity to every indexed record, and then score each record by how far it stands out
from that query's own similarity distribution: z = (sim - mean) / std. The score returned
in SemanticCandidate.similarity must stay within [-1, 1], with higher meaning better, so the
existing output validator and threshold rule keep working. Map z into that range with a
documented monotonic function and one parameter. Keep the raw cosine and z for each
candidate in SemanticResult.extra for logging. Keep: determinism, ID tie-break, the
"no_vector" SemanticError for queries without known words, a model_version that differs
from LocalEmbeddingRetriever's. Handle std = 0. numpy only.
Return only the code, with docstrings.
