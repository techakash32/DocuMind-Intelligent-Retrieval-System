# Phase 3 pre-registration

Written and sealed BEFORE any real-model result exists. Rendered from `documind/evaluation/prereg.py`, the same code that issues verdicts.

- split: `ac0e3c7559137a1b...` (seed 42, dev 192 / test 128)
- benchmark files: `benchmark.jsonl` `1312856de6c0...`, `paraphrase_hard.jsonl` `af6f7c8d2baf...`
- cost ratio for the guardrail: hallucination = 3x abstention. Visual-intent lexicon (router): chart, graph, plot, bar, bars, screenshot, screen, figure, image, picture, photo, diagram, stamp, stamped, signature, signed, handwriting, handwritten, ticked, checkbox, logo, icon, drawn
- ALL tuning (fusion weights, router weights, gate threshold, routing rule) uses the dev split only. The test split is run ONCE (`eval run --split test`, full).
- A second full test run, a post-seal edit to this file or the benchmark, or a changed split voids the pre-registration; `report build` says so.

## Verdict rules

PASS = observed effect >= minimum AND paired 95% CI excludes 0 AND adjusted p < .05, where adjusted p = min(1, 4p) (Bonferroni over the FIXED family H1, H2, H2b, H3; chosen over Holm because decisions are sequential and a verdict must not change when later results arrive). FAIL = the paired CI upper bound is below the minimum effect (effect ruled out). INCONCLUSIVE = neither. Absence of significance is never reported as absence of effect.

## Hypotheses

### H1: Dense retrieval beats BM25 on paraphrase-hard queries
- test: paired exact McNemar on hit@5, group=paraphrase_hard, dev split: dense vs bm25
- bar: dense hit@5 exceeds BM25 by >= 10 pts (the plan's 58% vs 48%), paired CI excludes 0, adjusted p < .05
- permitted sentence by outcome:
  - **PASS**: On paraphrase-hard queries a dense channel beat BM25 by {diff:.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}, adjusted p={p_adj:.3f}); BM25 reached {b_rate:.0f}% and dense {a_rate:.0f}%.
  - **FAIL**: A dense channel did not beat BM25 on paraphrase-hard queries: the paired 95% CI for the difference was [{lo:.1f}, {hi:.1f}] pts (dev, n={n}), which rules out the pre-set +{min_effect:.0f}-pt effect. The finding is that dense adds nothing on this corpus.
  - **INCONCLUSIVE**: The dense-vs-BM25 difference on paraphrase-hard queries was {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}); the data neither confirm nor rule out the pre-set +{min_effect:.0f}-pt effect (underpowered).

### H2: Uniform RRF fusion beats the best single channel on the hard split
- test: paired exact McNemar on hit@5, group=paraphrase_hard, dev: fused (plain RRF k=60) vs the best single channel chosen on dev
- bar: fused exceeds best single channel by >= 5 pts, paired CI excludes 0, adjusted p < .05. EXPECTED INCONCLUSIVE at this n (power ~5% for +5 pts); a PASS is only observable if the true effect is large
- permitted sentence by outcome:
  - **PASS**: On paraphrase-hard queries, RRF fusion beat the best single channel ({best}) by {diff:.1f} pts [{lo:.1f}, {hi:.1f}], adjusted p={p_adj:.3f} (dev, n={n}); on lexical queries fused vs BM25 differed by {lex_diff:+.1f} pts, so fusion is justified by the hard split, not the easy one.
  - **FAIL**: Uniform RRF did not beat the best single channel ({best}) on paraphrase-hard queries: the paired 95% CI [{lo:.1f}, {hi:.1f}] pts (dev, n={n}) rules out a +{min_effect:.0f}-pt gain.
  - **INCONCLUSIVE**: Uniform RRF differed from the best single channel ({best}) by {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] on paraphrase-hard queries (dev, n={n}); at this sample size the comparison could only detect gains of roughly {mde:.0f} pts or more, so no claim is made about fusion in either direction.

### H2b: Plain RRF underperforms CLIP alone on pixel-only queries
- test: paired exact McNemar on hit@5, group=visual_only, dev, pixel-only index (no caption, no OCR, no heading path): clip vs fused
- bar: CLIP alone exceeds fused by >= 5 pts, paired CI excludes 0, adjusted p < .05. H2b is measured on the worst-case pixel-only index, so it is a DIAGNOSTIC that makes the router a candidate; the router is SELECTED only if H2b PASSES AND its nested-CV dev hit@5 on the DEPLOYMENT index (captions + VLM text kept) exceeds the tuned global config's
- permitted sentence by outcome:
  - **PASS**: On pixel-only queries, CLIP alone beat plain RRF by {diff:.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}, adjusted p={p_adj:.3f}): uniform RRF is the wrong fusion for this workload because text channels outvote the one visual channel. Per-modality attribution therefore motivated a query-type router.
  - **FAIL**: Plain RRF did not underperform CLIP alone on pixel-only queries (paired 95% CI [{lo:.1f}, {hi:.1f}] pts, dev, n={n}); uniform RRF is retained.
  - **INCONCLUSIVE**: On pixel-only queries CLIP alone differed from plain RRF by {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}); the data neither confirm nor rule out the pre-set effect, so uniform RRF is retained by default and the router is not adopted.

### H3: The VLM binds chart labels to values far better than Tesseract
- test: chart images, dev: binding_ok of vlm-structured vs tesseract (paired exact McNemar) and absolute binding rate
- bar: vlm-structured binding >= 70% on dev charts AND better than Tesseract with adjusted p < .05. FAIL if the Wilson upper bound is below 70%
- permitted sentence by outcome:
  - **PASS**: On chart images the structured VLM bound {a_rate:.0f}% of labels to values (Wilson [{wlo:.0f}, {whi:.0f}], dev, n={n}) against {b_rate:.0f}% for Tesseract (adjusted p={p_adj:.3f}).
  - **FAIL**: The structured VLM bound only {a_rate:.0f}% of chart labels to values (Wilson upper bound {whi:.0f}% < 70%, dev, n={n}) against {b_rate:.0f}% for Tesseract; the VLM's cost is not justified for charts and chart-value questions remain a documented failure mode.
  - **INCONCLUSIVE**: The structured VLM bound {a_rate:.0f}% of chart labels (Wilson [{wlo:.0f}, {whi:.0f}], dev, n={n}) against {b_rate:.0f}% for Tesseract; the evidence does not settle whether it clears the 70% bar.

### H4: The VLM's accuracy gain is worth its latency
- test: overall binding_ok gain (vlm-structured minus tesseract) and mean per-image latency ratio, dev gradable queries
- bar: binding gain >= 30 pts AND latency ratio <= 40x (point estimates; the measured ratio is reported either way)
- permitted sentence by outcome:
  - **PASS**: The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s), inside the pre-set trade-off; charts and screenshots are routed to the VLM.
  - **FAIL**: The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s), outside the pre-set trade-off (>= 30 pts at <= 40x); the routing decision is reported with the measured numbers and no adoption claim.
  - **INCONCLUSIVE**: The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s).

### H5: The guardrail abstains on unanswerable queries without over-abstaining
- test: dev operating point chosen by minimum expected cost (hallucination 3x abstention); report unanswerable-abstention and false-abstention
- bar: unanswerable abstention >= 70% AND answerable false-abstention <= 15% at the cost-chosen dev point (point estimates; FAIL only if a Wilson interval excludes the bar)
- permitted sentence by outcome:
  - **PASS**: At the cost-chosen operating point (hallucination weighted {cost_h:.0f}x abstention) the gate abstained on {abs_unans:.0f}% of unanswerable queries (n={n_un}) and wrongly refused {false_abs:.0f}% of answerable ones (n={n_ans}), dev.
  - **FAIL**: No acceptable operating point: at the cost-chosen dev threshold the gate abstained on {abs_unans:.0f}% of unanswerable queries (n={n_un}) and wrongly refused {false_abs:.0f}% of answerable ones (n={n_ans}); the full operating curve is reported with a recommended point rather than a tuned bar.
  - **INCONCLUSIVE**: At the cost-chosen dev point the gate abstained on {abs_unans:.0f}% of unanswerable queries (n={n_un}) and wrongly refused {false_abs:.0f}% of answerable ones (n={n_ans}); with this few unanswerable queries the interval is too wide to confirm or refute the bar.

### H6: The LLM judge is trustworthy
- test: quadratic-weighted Cohen's kappa of judge vs your blind grades on the 60-row sheet
- bar: kappa_quadratic >= 0.60 (point estimate, bar fixed in advance). The rubric is NOT tightened and the judge NOT re-run if it fails
- permitted sentence by outcome:
  - **PASS**: The LLM judge reached quadratic-weighted kappa {kappa:.2f} [{klo:.2f}, {khi:.2f}] against blind human grades (n={n}), meeting the pre-set 0.60 bar.
  - **FAIL**: The LLM judge did not reach the pre-set kappa >= 0.60 bar (measured {kappa:.2f} [{klo:.2f}, {khi:.2f}], n={n}), so human grades on the sheet are the primary accuracy metric and the judge is reported as a failed calibration.

## Power (what n can decide)

Exact McNemar, alpha .05, 80% power. d = assumed share of queries where exactly one system hits (assumed, not observed).

| comparison | dev n | MDE at d=0.2 | d=0.4 | d=0.6 | power for the pre-set effect (d=0.4) |
|---|---|---|---|---|---|
| H1 dense vs BM25 (paraphrase_hard) | 42 | 20 pts | 28 pts | 35 pts | 12% |
| H2 fused vs best single (paraphrase_hard) | 42 | 20 pts | 28 pts | 35 pts | 5% |
| H2b CLIP vs fused (visual_only, pixel-only) | 24 | > d | 36 pts | 44 pts | 3% |
| H3 VLM vs Tesseract (chart images) | 27 | > d | 34 pts | 42 pts | 100% |

**Consequences registered in advance.** (1) H2 (+5 pts) is expected to be INCONCLUSIVE; a PASS would require a large true effect, and any significant result at this n likely overstates it (winner's curse). (2) H1, H2b, H3 can only confirm large effects; plausible here, since BM25 sits near 48% and the stand-in run hints at a large CLIP/RRF gap. (3) Templated queries from the same family/system are not independent; McNemar p-values are therefore somewhat optimistic. (4) The test split (~40% of n) cannot confirm small effects at all; test results are descriptive, with intervals.


