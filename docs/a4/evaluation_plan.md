# Assignment 4: evaluation plan (written before any A4 run)

Committed before V2 was written and before V0, V1 or V2 were run on the new test set.
The commit timestamp is the evidence for this order.

## Module under test
Semantic retrieval module (`src/hybrid_search/ai/`: `SemanticRetriever` interface,
`SpacyVectorEncoder`, `VectorIndex`, `LocalEmbeddingRetriever`). Its output reaches users through
the hybrid coordinator. Requirements: R3, R6, R10, R11, R16.

## Versions
| Version | Definition | How it is run |
|---|---|---|
| V0 | Traditional: CKAN-default dismax BM25 keyword search (no AI) | `mode=conventional` on the a3-final code |
| V1 | AI module as submitted in A3 (mean-pooled spaCy vectors, threshold 0.55) inside the hybrid | code at tag `a3-final` |
| V2 | AI module after the A4 improvement, inside the same hybrid | code at tag `a4-final` |

## Pass rule for one output (search module)
* Case with accepted concepts: the case passes when **at least one record with label 2**
  (accepted concept, public, active, matching the filters) is in the **top 5** ranked results.
  k = 5 because users look at the first screen of results, and A3 P@5 used the same depth.
* No-answer case (no accepted concept): the case passes when the **ranked top 5 is empty**.
  "Pending review" suggestions are not ranked results and do not count.

Measures: pass rate (all, common, rare, difficult), P@5 (labels 1 and 2 count as relevant,
as in A3), consistency across 3 runs, fallback count, median and slowest response time,
and estimated cost per 1,000 requests.

## Acceptance criteria for V2 (minimums)
| Criterion | Minimum | Reason |
|---|---|---|
| Overall pass rate | >= 80 % (24/30), and not lower than V1 or V0 | A3 hybrid MRR@10 was 0.815, so a correct record near the top for about 4 in 5 needs is the level already claimed |
| No regression on common cases | 0 common cases where V0 passes and V2 fails | carries the A3 rule "no loss on exact-term queries" (R10) to the new set |
| Difficult cases | >= 3 of 5 | the A3 weakness was no-answer false positives (4/7); the improvement must show here |
| Mean P@5 | not lower than V1 | the change must not buy pass rate by showing fewer relevant records |
| Consistency | 100 % of cases have the same pass/fail in all 3 runs | inference is designed to be deterministic (R4, TC-26) |
| Response time | median <= 50 ms and slowest <= 1,000 ms per request, measured end to end in the coordinator | 1,000 ms is the R6 semantic deadline; A3 measured p95 of about 5 ms, so 50 ms leaves room for a heavier encoder |
| Cost | $0 API cost per 1,000 requests | R9: inference stays local |

V2 is adopted only if every criterion is met. If only some are met, the decision is
"hybrid" or "investigate further", as Q4 requires.
