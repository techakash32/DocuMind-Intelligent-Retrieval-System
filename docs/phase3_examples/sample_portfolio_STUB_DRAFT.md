# DocuMind: portfolio summary (generated)

> **STAND-IN MODELS: pipeline sample only. Every number below is invalid as a result. Do not quote.**

## Provenance

- split hash: `ac0e3c7559137a1b046d1bf2748e23c2bab8d280d0a19cfaa5a516cf1fe47569` (dev 192 / test 128)
- pre-registration sealed: 2026-11-22T06:45:42+00:00; exactly one full test run recorded (as pre-registered)
- text embedder `hash-512`, clip `stub-clip-512`, vision `tesseract`, LLM `extractive-baseline`
- model revisions: `{}`  (NOT LOCKED: run `lock-models`)

## Pre-registered verdicts

| hypothesis | status | key numbers |
|---|---|---|
| H1: Dense retrieval beats BM25 on paraphrase-hard queries | **FAIL** | diff -21.4 pts [-35.7, -7.1], n=42 |
| H2: Uniform RRF fusion beats the best single channel on the hard split | **INCONCLUSIVE** | diff -4.8 pts [-19.0, 9.5], n=42 |
| H2b: Plain RRF underperforms CLIP alone on pixel-only queries | **PASS** | diff +45.8 pts [25.0, 66.7], n=24 |
| H3: The VLM binds chart labels to values far better than Tesseract | NOT RUN | |
| H4: The VLM's accuracy gain is worth its latency | NOT RUN | |
| H5: The guardrail abstains on unanswerable queries without over-abstaining | **FAIL** | abstain 33% / false-abstain 2% |
| H6: The LLM judge is trustworthy | NOT RUN | |

- **H1.** A dense channel did not beat BM25 on paraphrase-hard queries: the paired 95% CI for the difference was [-35.7, -7.1] pts (dev, n=42), which rules out the pre-set +10-pt effect. The finding is that dense adds nothing on this corpus.
- **H2.** Uniform RRF differed from the best single channel (bm25) by -4.8 pts [-19.0, 9.5] on paraphrase-hard queries (dev, n=42); at this sample size the comparison could only detect gains of roughly 28 pts or more, so no claim is made about fusion in either direction.
- **H2b.** On pixel-only queries, CLIP alone beat plain RRF by 45.8 pts [25.0, 66.7] (dev, n=24, adjusted p=0.004): uniform RRF is the wrong fusion for this workload because text channels outvote the one visual channel. Per-modality attribution therefore motivated a query-type router.
- **H5.** No acceptable operating point: at the cost-chosen dev threshold the gate abstained on 33% of unanswerable queries (n=12) and wrongly refused 2% of answerable ones (n=180); the full operating curve is reported with a recommended point rather than a tuned bar.

## Held-out test split (single pass)

| metric | value |
|---|---|
| evidence hit@k | 90.0% [83-94] |
| complete evidence@k | 87.5% [80-92] |
| answer accuracy | 29.2% [22-38] |
| citation correct | 58.8% [50-67] |
| abstained on unanswerable | 12.5% [2-47] |
| false abstention | 0.8% [0-5] |

Failure taxonomy (test): G2_wrong_answer 47, ok 35, V1_vision_extraction_miss 23, R5_ranked_below_cutoff 9, A1_unsupported_answer 7, R3_partial_retrieval 3, R1_missed_evidence 3, correct_abstention 1

Test results are descriptive: the test split is too small to confirm small effects (see the power table in the pre-registration).

## Cost (test pass)

- 128 queries; wall time 0.0 min total, 0.00s mean, 0.00s p95 per query
- LLM tokens: 0 prompt / 0 output
- image extraction: 35 images, 11.8s, 0 tokens
- index: 0.7 MB

## Fusion tuning (dev, nested CV)

- selected fusion: **global** (H2b PASS; router nested hit beats tuned global: False)
- global: nested hit@5 91% vs untuned default 89% (+2.2 pts, p=0.289, selection stable across folds: False; grid 90)
- router: nested hit@5 91% vs untuned default 89% (+1.7 pts, p=0.250, selection stable across folds: True; grid 48)

## Pitch

(withheld: the run is incomplete; missing H3, H4, H6)
