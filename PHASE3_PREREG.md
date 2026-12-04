# Phase 3/4 pre-registration

Written and sealed BEFORE any real-model result exists. Rendered from `documind/evaluation/prereg.py`, the same code that issues verdicts.

- split: `ac0e3c7559137a1b...` (seed 42, dev 192 / test 128)
- benchmark files: `benchmark.jsonl` `1312856de6c0...`, `paraphrase_hard.jsonl` `af6f7c8d2baf...`
- cost ratio for the guardrail: hallucination = 3x abstention. Visual-intent lexicon (router): chart, graph, plot, bar, bars, screenshot, screen, figure, image, picture, photo, diagram, stamp, stamped, signature, signed, handwriting, handwritten, ticked, checkbox, logo, icon, drawn
- ALL tuning (fusion weights, router weights, gate threshold, routing rule) uses the dev split only. The test split is run ONCE (`eval run --split test`, full).
- The canary (`canary/`) is a separate fixed set outside the benchmark; it never touches dev or test.
- A second full test run, a post-seal edit to this file, the benchmark, the split or the sealed sentences voids the pre-registration; `report build` refuses (or labels EXPLORATORY with `--exploratory`).

## Verdict rules

PASS = observed effect >= minimum AND paired 95% CI excludes 0 AND adjusted p < .05, where adjusted p = min(1, 4p) (Bonferroni over the FIXED family H1, H2, H2b, H3; chosen over Holm because decisions are sequential and a verdict must not change when later results arrive). FAIL = the paired CI upper bound is below the minimum effect (effect ruled out). INCONCLUSIVE = neither. DESCRIPTIVE = reported with intervals, no test registered. Absence of significance is never reported as absence of effect.

## Hypotheses

### H1: Dense retrieval beats BM25 on paraphrase-hard queries
- test: paired exact McNemar on hit@5, group=paraphrase_hard, dev split: dense vs bm25
- bar: dense hit@5 exceeds BM25 by >= 10 pts (the plan's 58% vs 48%), paired CI excludes 0, adjusted p < .05

### H2: Uniform RRF fusion beats the best single channel on the hard split
- test: paired exact McNemar on hit@5, group=paraphrase_hard, dev: fused (plain RRF k=60) vs the best single channel chosen on dev
- bar: fused exceeds best single channel by >= 5 pts, paired CI excludes 0, adjusted p < .05. EXPECTED INCONCLUSIVE at this n (power ~5% for +5 pts); a PASS is only observable if the true effect is large

### H2b: Plain RRF underperforms CLIP alone on pixel-only queries
- test: paired exact McNemar on hit@5, group=visual_only, dev, pixel-only index (no caption, no OCR, no heading path): clip vs fused
- bar: CLIP alone exceeds fused by >= 5 pts, paired CI excludes 0, adjusted p < .05. H2b is measured on the worst-case pixel-only index, so it is a DIAGNOSTIC that makes the router a candidate; the router is SELECTED only if H2b PASSES AND its nested-CV dev hit@5 on the DEPLOYMENT index (captions + VLM text kept) exceeds the tuned global config's

### H3: The VLM binds chart labels to values far better than Tesseract
- test: chart images, dev: binding_ok of vlm-structured vs tesseract (paired exact McNemar) and absolute binding rate
- bar: vlm-structured binding >= 70% on dev charts AND better than Tesseract with adjusted p < .05. FAIL if the Wilson upper bound is below 70%

### H4: The VLM's accuracy gain is worth its latency
- test: overall binding_ok gain (vlm-structured minus tesseract) and mean per-image latency ratio, dev gradable queries
- bar: binding gain >= 30 pts AND latency ratio <= 40x (point estimates; the measured ratio is reported either way)

### H5: Guardrail operating point (descriptive; no pass/fail)
- test: dev operating point chosen by minimum expected cost (hallucination 3x abstention): unanswerable abstention and false abstention with Wilson intervals
- bar: NONE BY DESIGN: with ~12 dev / ~8 test unanswerable queries a binary bar cannot be resolved (a Wilson lower bound above 70% needs 12/12). Reported as estimates with intervals; see H5p for the testable claim

### H5p: The evidence gate discriminates answerable from unanswerable queries (AUC)
- test: gate probability, answerable vs unanswerable, dev: AUC with bootstrap 95% CI
- bar: AUC >= 0.80 AND bootstrap lower bound >= 0.65 (PASS); upper bound < 0.80 (FAIL); otherwise INCONCLUSIVE. Not in the paired-test family

### H6: The LLM judge is trustworthy
- test: quadratic-weighted Cohen's kappa of judge vs your blind grades on the 60-row sheet, with its bootstrap 95% CI
- bar: PASS: the kappa CI lower bound >= 0.60. FAIL: the CI upper bound < 0.60. INCONCLUSIVE: the interval overlaps 0.60. The judge is ADOPTED as the primary metric only on PASS; on FAIL or INCONCLUSIVE human grades are primary. The rubric is NOT tightened and the judge NOT re-run. At n=60 the CI half-width is about 0.14, so a borderline judge is expected to be INCONCLUSIVE

## Power (what n can decide; computed BEFORE the seal)

`powered` = at least 80% power at the PLANNING effect, which is an assumption fixed here, before real data. Paired rows assume discordance d=0.4.

| id | n | test | pre-set min effect | power at min | planning effect (assumed) | power at planning | powered | allowance |
|---|---|---|---|---|---|---|---|---|
| H1 | 42 | paired exact McNemar | 0.1 | 12% | 0.25 | 68% | **NO** | n=42 cannot resolve a 10-point effect; INCONCLUSIVE is the pre-registered expectation and is reported with its interval |
| H2 | 42 | paired exact McNemar | 0.05 | 5% | 0.05 | 5% | **NO** | same: n=42 is too few for the effect size; reported with its interval, not as pass or fail |
| H2b | 24 | paired exact McNemar | 0.05 | 3% | 0.4 | 96% | yes |  |
| H3 | 27 | VLM>=70% and paired vs Tesseract | 0.7 | 99% | 0.8 | 99% | yes |  |
| H5 | 12 | DESCRIPTIVE (no pass/fail): Wilson intervals only | - | - | - | - | yes |  |
| H5p | 12 | gate AUC >= .80 with bootstrap lower bound >= .65 | 0.8 | 54% | 0.9 | 96% | yes |  |
| H6 | 60 | kappa CI lower bound >= 0.60 (PASS) / upper < 0.60 (FAIL) / else INCONCLUSIVE | 0.6 | 3% | 0.85 | 92% | yes |  |

- H3: assumes true VLM binding 0.85, Tesseract 0.05
- H5: n_unanswerable=12; a binary bar cannot be resolved (12/12 abstentions would be needed for a Wilson lower bound above 70%)
- H5p: n_answerable=180, n_unanswerable=12. Power by (bar, true AUC): bar 0.80: 0.80=53%, 0.85=82%, 0.90=97%, 0.95=100%; bar 0.90: 0.80=8%, 0.85=26%, 0.90=56%, 0.95=94%
- H6: CI half-width about +/-0.14 at n=60. P(PASS) at true kappa 0.60/0.75/0.85/0.95 = 3% / 49% / 92% / 100%; P(INCONCLUSIVE) = 93% / 51% / 8% / 0%. A merely adequate judge (kappa about 0.75) is expected to be INCONCLUSIVE; only a clearly good one passes

**Consequences registered in advance.** (1) Underpowered hypotheses are listed above with the reason they were allowed; their expected outcome is INCONCLUSIVE and a significant result at that n likely overstates the effect (winner's curse). (2) Templated queries from the same family/system are not independent; McNemar p-values are somewhat optimistic. (3) The test split (~40% of n) cannot confirm small effects; test results are descriptive, with intervals.

## Permitted sentences (sealed verbatim)

```
[H1/PASS] On paraphrase-hard queries a dense channel beat BM25 by {diff:.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}, adjusted p={p_adj:.3f}); BM25 reached {b_rate:.0f}% and dense {a_rate:.0f}%.
[H1/FAIL] A dense channel did not beat BM25 on paraphrase-hard queries: the paired 95% CI for the difference was [{lo:.1f}, {hi:.1f}] pts (dev, n={n}), which rules out the pre-set +{min_effect:.0f}-pt effect. The finding is that dense adds nothing on this corpus.
[H1/INCONCLUSIVE] The dense-vs-BM25 difference on paraphrase-hard queries was {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}); the data neither confirm nor rule out the pre-set +{min_effect:.0f}-pt effect (underpowered).
[H2/PASS] On paraphrase-hard queries, RRF fusion beat the best single channel ({best}) by {diff:.1f} pts [{lo:.1f}, {hi:.1f}], adjusted p={p_adj:.3f} (dev, n={n}); on lexical queries fused vs BM25 differed by {lex_diff:+.1f} pts, so fusion is justified by the hard split, not the easy one.
[H2/FAIL] Uniform RRF did not beat the best single channel ({best}) on paraphrase-hard queries: the paired 95% CI [{lo:.1f}, {hi:.1f}] pts (dev, n={n}) rules out a +{min_effect:.0f}-pt gain.
[H2/INCONCLUSIVE] Uniform RRF differed from the best single channel ({best}) by {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] on paraphrase-hard queries (dev, n={n}); at this sample size the comparison could only detect gains of roughly {mde:.0f} pts or more, so no claim is made about fusion in either direction.
[H2b/PASS] On pixel-only queries, CLIP alone beat plain RRF by {diff:.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}, adjusted p={p_adj:.3f}): uniform RRF is the wrong fusion for this workload because text channels outvote the one visual channel. Per-modality attribution therefore motivated a query-type router, whose claim is scoped to queries that name a visual (router recall by group: {scope_note}).
[H2b/FAIL] Plain RRF did not underperform CLIP alone on pixel-only queries (paired 95% CI [{lo:.1f}, {hi:.1f}] pts, dev, n={n}); uniform RRF is retained.
[H2b/INCONCLUSIVE] On pixel-only queries CLIP alone differed from plain RRF by {diff:+.1f} pts [{lo:.1f}, {hi:.1f}] (dev, n={n}); the data neither confirm nor rule out the pre-set effect, so uniform RRF is retained by default and the router is not adopted.
[H2b/UNTESTABLE] H2b could not be tested: the keyword router fired on only {recall:.0%} of the visual-only image queries (pre-set floor {floor:.0%}), so the router is not adopted and uniform fusion is retained. Router recall by group: {scope_note}.
[H3/PASS] On chart images the structured VLM bound {a_rate:.0f}% of labels to values (Wilson [{wlo:.0f}, {whi:.0f}], dev, n={n}) against {b_rate:.0f}% for Tesseract (adjusted p={p_adj:.3f}).{pop_note}
[H3/FAIL] The structured VLM bound only {a_rate:.0f}% of chart labels to values (Wilson upper bound {whi:.0f}% < 70%, dev, n={n}) against {b_rate:.0f}% for Tesseract; the VLM's cost is not justified for charts and chart-value questions remain a documented failure mode.{pop_note}
[H3/INCONCLUSIVE] The structured VLM bound {a_rate:.0f}% of chart labels (Wilson [{wlo:.0f}, {whi:.0f}], dev, n={n}) against {b_rate:.0f}% for Tesseract; the evidence does not settle whether it clears the 70% bar.{pop_note}
[H4/PASS] The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s), inside the pre-set trade-off; charts and screenshots are routed to the VLM.
[H4/FAIL] The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s), outside the pre-set trade-off (>= 30 pts at <= 40x); the routing decision is reported with the measured numbers and no adoption claim.
[H4/INCONCLUSIVE] The structured VLM raised label-value binding by {gain:.0f} pts at {ratio:.0f}x Tesseract's per-image latency ({vlm_s:.1f}s vs {tess_s:.2f}s).
[H5/DESCRIPTIVE] At the cost-chosen operating point (hallucination weighted {cost_h:.0f}x abstention) the gate abstained on {abs_unans:.0f}% of unanswerable queries (Wilson [{ulo:.0f}, {uhi:.0f}], n={n_un}) and wrongly refused {false_abs:.0f}% of answerable ones (Wilson [{flo:.0f}, {fhi:.0f}], n={n_ans}), dev; no pass/fail claim was registered for this point because the sample cannot resolve one.
[H5p/PASS] The evidence gate separated answerable from unanswerable queries with AUC {auc:.2f} [{lo:.2f}, {hi:.2f}] (dev, n_unanswerable={n_un}), clearing the pre-set 0.80 bar.
[H5p/FAIL] The evidence gate's AUC was {auc:.2f} [{lo:.2f}, {hi:.2f}] (dev, n_unanswerable={n_un}); the interval rules out the pre-set 0.80 bar, so the guardrail is not adequate as built.
[H5p/INCONCLUSIVE] The evidence gate's AUC was {auc:.2f} [{lo:.2f}, {hi:.2f}] (dev, n_unanswerable={n_un}); with so few unanswerable queries the interval is too wide to confirm or refute the 0.80 bar.
[H6/PASS] The LLM judge reached quadratic-weighted kappa {kappa:.2f} [{klo:.2f}, {khi:.2f}] against blind human grades (n={n}); the interval lies above the pre-set 0.60 bar, so the judge is adopted as the primary accuracy metric.
[H6/FAIL] The LLM judge's quadratic-weighted kappa was {kappa:.2f} [{klo:.2f}, {khi:.2f}] (n={n}); the interval lies below the pre-set 0.60 bar, so the judge is rejected and human grades on the sheet are the primary accuracy metric.
[H6/INCONCLUSIVE] The LLM judge's quadratic-weighted kappa was {kappa:.2f} [{klo:.2f}, {khi:.2f}] (n={n}); the interval overlaps the pre-set 0.60 bar, so the judge is not adopted and human grades on the sheet remain the primary accuracy metric.
[CAVEAT] Metrics are on a synthetic corpus whose queries and router lexicon were written by the same author; under lexicon perturbation the router classifier's F1 ranged [{f1_lo:.2f}, {f1_hi:.2f}] (random same-size lexicons averaged {null_f1:.2f}).
```


