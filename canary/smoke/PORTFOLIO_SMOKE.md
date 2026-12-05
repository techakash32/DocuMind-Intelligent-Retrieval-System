# DocuMind: portfolio summary (generated)

> **PRE-REGISTRATION NOT INTACT: the verdicts below are EXPLORATORY, not confirmatory.**
> - pre-registration was never sealed (`bench seal`): every verdict is exploratory

> **DRAFT: incomplete run; missing H1, H2, H2b, H3, H4, H5, H5p, H6, router_audit.json (run `eval lexicon-ablate`), model revisions (run `lock-models` BEFORE the test run so run_meta records them).**

## Provenance

- split hash: `n/a` (dev ? / test ?)
- pre-registration sealed: NO; no full test run recorded yet
- text embedder `all-MiniLM-L6-v2`, clip `open_clip:ViT-B-32:laion2b_s34b_b79k`, vision `ollama:qwen3.5:4b:structured`, LLM `qwen2.5:7b`
- model revisions: `{}`  (NOT LOCKED: run `lock-models`)
- decoding: temperature 0, seed 0 on the answerer, VLM and judge; low variance, not bit-identical (Ollama on a GPU is not bit-exact)
- prompts: recorded; no seal to compare with

## Pre-registered verdicts

| hypothesis | status | key numbers |
|---|---|---|
| H1: Dense retrieval beats BM25 on paraphrase-hard queries | NOT RUN | |
| H2: Uniform RRF fusion beats the best single channel on the hard split | NOT RUN | |
| H2b: Plain RRF underperforms CLIP alone on pixel-only queries | NOT RUN | |
| H3: The VLM binds chart labels to values far better than Tesseract | NOT RUN | |
| H4: The VLM's accuracy gain is worth its latency | NOT RUN | |
| H5: Guardrail operating point (descriptive; no pass/fail) | NOT RUN | |
| H5p: The evidence gate discriminates answerable from unanswerable queries (AUC) | NOT RUN | |
| H6: The LLM judge is trustworthy | NOT RUN | |


## Held-out test split (single pass)

| metric | value |
|---|---|
| evidence hit@k | 100.0% [51-100] |
| complete evidence@k | 100.0% [51-100] |
| answer accuracy | 25.0% [5-70] |
| citation correct | 100.0% [44-100] |
| abstained on unanswerable | 100.0% [21-100] |
| false abstention | 25.0% [5-70] |

Failure taxonomy (test): G2_wrong_answer 2, A2_over_abstention 1, ok 1, correct_abstention 1

Test results are descriptive: the test split is too small to confirm small effects (see the power table in the pre-registration).

## Cost (test pass)

- 5 queries; wall time 0.2 min total, 2.14s mean, 4.22s p95 per query
- LLM tokens: 967 prompt / 19 output
- image extraction: 2 images, 33.1s, 1244 tokens
- index: 0.0 MB

## Pitch (generated from verdict clauses; never hand-written)

> [DRAFT] [EXPLORATORY] DocuMind v2 is a multimodal RAG system whose evaluation harness is the deliverable (held-out test numbers unavailable in this draft). (H1: not yet run.) (H2: not yet run.) (H2b: not yet run.) (H3: not yet run.) (H4: not yet run.) (H5: not yet run.) (H5p: not yet run.) (H6: not yet run.) Not every pre-registered hypothesis has been run yet, so no pass/non-pass summary is claimed. Metrics are on a synthetic corpus whose queries and router lexicon were written by the same author; the router sensitivity range has not been measured.
