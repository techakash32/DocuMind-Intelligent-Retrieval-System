# DocuMind: portfolio summary (generated)

## Provenance

- split hash: `ac0e3c7559137a1b046d1bf2748e23c2bab8d280d0a19cfaa5a516cf1fe47569` (dev 192 / test 128)
- pre-registration sealed: 2026-12-04T08:45:26+00:00; exactly one full test run recorded (as pre-registered)
- text embedder `all-MiniLM-L6-v2`, clip `open_clip:ViT-B-32:laion2b_s34b_b79k`, vision `ollama:qwen3.5:4b:structured`, LLM `qwen2.5:7b`
- model revisions: `{"laion/CLIP-ViT-B-32-laion2B-s34B-b79K": "1a25a446712ba5ee05982a381eed697ef9b435cf", "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}`
- decoding: temperature 0, seed 0 on the answerer, VLM and judge; low variance, not bit-identical (Ollama on a GPU is not bit-exact)
- prompts: recorded; equal to the sealed hashes

## Pre-registered verdicts

| hypothesis | status | key numbers |
|---|---|---|
| H1: Dense retrieval beats BM25 on paraphrase-hard queries | **PASS** | diff +38.1 pts [21.4, 54.8], n=42 |
| H2: Uniform RRF fusion beats the best single channel on the hard split | **FAIL** | diff -9.5 pts [-21.4, 0.0], n=42 |
| H2b: Plain RRF underperforms CLIP alone on pixel-only queries | **PASS** | diff +87.5 pts [75.0, 100.0], n=24 |
| H3: The VLM binds chart labels to values far better than Tesseract | **PASS** | VLM 100% vs Tesseract 0%, n=27 |
| H4: The VLM's accuracy gain is worth its latency | **PASS** | gain +66 pts at 35x latency |
| H5: Guardrail operating point (descriptive; no pass/fail) | **DESCRIPTIVE** | abstain 42% / false-abstain 2% (descriptive) |
| H5p: The evidence gate discriminates answerable from unanswerable queries (AUC) | **PASS** | AUC 0.84 [0.68, 0.95] |
| H6: The LLM judge is trustworthy | **INCONCLUSIVE** | kappa_w 0.47 |

- **H1.** On paraphrase-hard queries a dense channel beat BM25 by 38.1 pts [21.4, 54.8] (dev, n=42, adjusted p=0.001); BM25 reached 60% and dense 98%.
- **H2.** Uniform RRF did not beat the best single channel (dense) on paraphrase-hard queries: the paired 95% CI [-21.4, 0.0] pts (dev, n=42) rules out a +5-pt gain.
- **H2b.** On pixel-only queries, CLIP alone beat plain RRF by 87.5 pts [75.0, 100.0] (dev, n=24, adjusted p=0.000): uniform RRF is the wrong fusion for this workload because text channels outvote the one visual channel. Per-modality attribution therefore motivated a query-type router, whose claim is scoped to queries that name a visual (router recall by group: conflict 0.00, lexical 0.44, visual_only 1.00).
- **H3.** On chart images the structured VLM bound 100% of labels to values (Wilson [88, 100], dev, n=27) against 0% for Tesseract (adjusted p=0.000).
- **H4.** The structured VLM raised label-value binding by 66 pts at 35x Tesseract's per-image latency (17.1s vs 0.49s), inside the pre-set trade-off; charts and screenshots are routed to the VLM.
- **H5.** At the cost-chosen operating point (hallucination weighted 3x abstention) the gate abstained on 42% of unanswerable queries (Wilson [19, 68], n=12) and wrongly refused 2% of answerable ones (Wilson [1, 5], n=180), dev; no pass/fail claim was registered for this point because the sample cannot resolve one.
- **H5p.** The evidence gate separated answerable from unanswerable queries with AUC 0.84 [0.68, 0.95] (dev, n_unanswerable=12), clearing the pre-set 0.80 bar.
- **H6.** The LLM judge's quadratic-weighted kappa was 0.47 [0.26, 0.67] (n=60); the interval overlaps the pre-set 0.60 bar, so the judge is not adopted and human grades on the sheet remain the primary accuracy metric.

H6 sheet: n=60 graded rows, 11 query types (min 4, max 6 per type; stratified by query type, equal allocation (round-robin), seeded shuffle of row order; opaque row ids). The pooled kappa is over this stratified design; per-type kappa is underpowered and NOT reported (per-type exact agreement is in judge_calibration.md).

H3 by chart population (Wilson): visual_only: 100% [61-100], n=6; conflict: 100% [61-100], n=6; lexical: 100% [80-100], n=15

## Held-out test split (single pass)

| metric | value |
|---|---|
| evidence hit@k | 100.0% [97-100] |
| complete evidence@k | 96.7% [92-99] |
| answer accuracy | 69.2% [60-77] |
| citation correct | 93.9% [88-97] |
| abstained on unanswerable | 100.0% [68-100] |
| false abstention | 5.0% [2-10] |

Failure taxonomy (test): ok 77, G2_wrong_answer 28, correct_abstention 8, G4_wrong_citation 6, A2_over_abstention 6, G1_hallucination 2, G3_incomplete_answer 1

Test results are descriptive: the test split is too small to confirm small effects (see the power table in the pre-registration).

## Router sensitivity (lexicon ablation)

- classifier F1 0.77 (precision 0.97, recall 0.63); leave-one-keyword-out range [0.59, 0.77]; random same-size lexicons mean 0.25 (5-95%: 0.00-0.57)
- simulated router gain over plain RRF across lexicon perturbations: +11.7 to +18.3 pts (null with random lexicons: -16.1 to +5.0)

## Cost (test pass)

- 128 queries; wall time 217.3 min total, 101.87s mean, 16.47s p95 per query
- LLM tokens: 76785 prompt / 2671 output
- image extraction: 35 images, 1073.9s, 31270 tokens
- index: 0.6 MB

## Fusion tuning (dev, nested CV)

- selected fusion: **global** (global kept: router - global = -1.7 pts < margin 3.0; paired p=0.250 >= 0.05)
- global: nested hit@5 100% vs untuned default 91% (+8.9 pts, p=0.000, selection stable: False; grid 90)
- router: nested hit@5 98% vs untuned default 91% (+7.2 pts, p=0.000, selection stable: False; grid 48)

## Pitch (generated from verdict clauses; never hand-written)

> DocuMind v2 is a multimodal RAG system whose evaluation harness is the deliverable. On a 128-query benchmark with a frozen dev/test split (hash ac0e3c75) and pre-registered hypotheses, it reports per-query-type retrieval metrics with confidence intervals and paired significance tests; on the held-out test split it reached 100% evidence hit@5 [97, 100] and 69% answer accuracy [60, 77]. On paraphrase-hard queries a dense channel beat BM25 by 38.1 pts [21.4, 54.8] (dev, n=42, adjusted p=0.001); BM25 reached 60% and dense 98%. Uniform RRF did not beat the best single channel (dense) on paraphrase-hard queries: the paired 95% CI [-21.4, 0.0] pts (dev, n=42) rules out a +5-pt gain. On pixel-only queries, CLIP alone beat plain RRF by 87.5 pts [75.0, 100.0] (dev, n=24, adjusted p=0.000): uniform RRF is the wrong fusion for this workload because text channels outvote the one visual channel. Per-modality attribution therefore motivated a query-type router, whose claim is scoped to queries that name a visual (router recall by group: conflict 0.00, lexical 0.44, visual_only 1.00). On chart images the structured VLM bound 100% of labels to values (Wilson [88, 100], dev, n=27) against 0% for Tesseract (adjusted p=0.000). The structured VLM raised label-value binding by 66 pts at 35x Tesseract's per-image latency (17.1s vs 0.49s), inside the pre-set trade-off; charts and screenshots are routed to the VLM. At the cost-chosen operating point (hallucination weighted 3x abstention) the gate abstained on 42% of unanswerable queries (Wilson [19, 68], n=12) and wrongly refused 2% of answerable ones (Wilson [1, 5], n=180), dev; no pass/fail claim was registered for this point because the sample cannot resolve one. The evidence gate separated answerable from unanswerable queries with AUC 0.84 [0.68, 0.95] (dev, n_unanswerable=12), clearing the pre-set 0.80 bar. The LLM judge's quadratic-weighted kappa was 0.47 [0.26, 0.67] (n=60); the interval overlaps the pre-set 0.60 bar, so the judge is not adopted and human grades on the sheet remain the primary accuracy metric. Every failure is attributed to the earliest pipeline stage that caused it; 2 pre-registered hypothesis(es) did not pass (H2, H6) and are reported as such. Metrics are on a synthetic corpus whose queries and router lexicon were written by the same author; under lexicon perturbation the router classifier's F1 ranged [0.59, 0.77] (random same-size lexicons averaged 0.25).
