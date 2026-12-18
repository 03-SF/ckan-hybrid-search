# Commit ID map (history rewritten 18 Dec 2026 to set author fields)

Content of every commit is unchanged; only author/committer name and e-mail and a Co-authored-by line changed.

| Old ID | New ID | Commit |
|---|---|---|
| 87e45cb | bc1cc24 | A4 report figure |
| 0f7a34b | d28e963 | A4 Q3: results.csv and summary for V0/V1/V2 on the new test set; README run steps; cause evidence |
| 5b90d87 | b52e2c5 | A4 Q3: evaluation script for V0/V1/V2 on the new test set |
| 3cd4a11 | 08da25c | A4 Q2(b,c): A3 suite rerun on V2 (fixtures use configured module; TC-16/18 made threshold-relative); new tests TC-40..TC-47; fix D-05 (one corrupted vector poisoned all calibrated scores) |
| 1595950 | b1884c2 | A4 Q2(a): integrate edited calibrated retriever (E5, E6) as V2; dev-tuned scale 2.0, threshold 0.40 |
| 0e9e250 | 167c4e5 | A4 Q2(a) attempt 2: record prompt 2 and unedited raw tool output (per-query z-score calibration) |
| 983f8d9 | 6aec547 | A4 Q2(a) attempt 1: integrate edited SIF encoder (E1-E4) as optional HYBRID_ENCODER=sif; rejected on dev split (best 0.613 vs V1 0.615, no-answer FP 3/3); default stays mean |
| 2501993 | 2d66740 | A4 Q2(a): record prompt and unedited raw tool output (SIF encoder) |
| 8028672 | e3d4436 | A4 Q1: new 30-case test set and pass rule/acceptance criteria (written before any A4 run) |
| 25f537f | 76d7bca | Report figures (metrics, groups, threshold) and as-built architecture diagram |
| bc466ff | 1998d5c | README with setup, run, test and evaluation instructions |
| ad17609 | 823565b | Lint fixes in evidence script |
| 8d4a637 | 1ddbec0 | Run evidence capture (UI screenshots + log), import-graph analysis, supplementary analysis; review template formatting |
| 57ec8b5 | 695f89e | Add data-access/config/CLI tests; final test run with branch coverage (83 passed) |
| 3758f58 | 370f761 | Refactor coordinator.search (CC 40 -> small helpers); split Flask routes; apply ruff lint+format; rename exceptions with Error suffix (N818) |
| c9722af | dd8278e | Fix D-03: plural folding in embedding preprocessing (v2) for TC-27 sensitivity; re-tune on dev split (threshold kept 0.55) |
| 96195d2 | 8c995bf | Fix D-01 (no_vector shown as outage notice, TC-30), D-02 (HTTP adapter misclassified non-object JSON as incompatible_index, TC-11), test fixture ignored empty repository |
| a8cfb7d | d790b07 | Add test suite TC-01..TC-39, evaluation harness, secret scanner; first run: 2 failed (TC-27, TC-30) |
| b7f0f33 | 403a109 | Initial prototype: data generator, AI adapters, business rules, BM25 (CKAN dismax defaults), coordinator, CLI, Flask UI |

Tags: a3-final = 25f537f -> 76d7bca. a4-final points to the commit that adds this file (V2 code unchanged since 3cd4a11 / 08da25c).
