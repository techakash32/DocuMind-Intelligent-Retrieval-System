# Phase 5: close the prereg, then stop building

> **No further tooling is added until the real-model gate opens (`python -m documind gate-check`). While it is closed, the next action is to run, not to build.**

The plan's premise ("the router is dead on the population H2b was written for") did not survive measurement, but it pointed at a real prereg flaw
and several real gaps. This phase fixes those, builds the last small tooling layer, and makes "stop building" a mechanical gate.
`python scripts/rehearse_protocol.py` now asserts 35 guarantees; the suite has 139 tests. No real-model result exists in this repository.

## Where the plan was wrong (each checked against the repo before building)
| plan claim | what the repo shows |
|---|---|
| **#1** CI baselines can't match Phase 2: the hard set grew to 70+40+10 | CI builds the **default** corpus (no `--hard-*` flags): the hard set is still 50 text queries, identical to Phase 2, and baselines matched (98.3% / 68.8%, regenerated and unchanged). The *real* gap: the **extended** corpus your frozen split binds to had **no baseline**, and baselines had no composition fingerprint (default hard 80 queries / 68.8% vs extended 120 queries / 73.3% would have compared silently). Fixed below. |
| **#2** router recall is 0.00 on the population H2b is about, so adoption is unfalsifiable | H2b is evaluated on `visual_only`; router recall there is **1.00** (24/24). The 0.00-recall groups are the main revenue charts and the conflict queries. H2b adoption *is* falsifiable. |
| **#2 fix** add chart vocabulary (`axis plot spine legend series scale`) | Measured: chart recall **0.00 -> 0.00**. The queries read "Which region had the highest revenue in Q1 FY25?"; they never say "chart". A corpus-derived lexicon fixes conflicts (0 -> 1.00) but charts stay 0.00 ("revenue", "region" also occur in text documents). |
| **#3** diagnose whether chart queries are mis-ranked or overridden by text keywords | The classifier is a pure **any-match**; there is no scoring, so (b) and (c) cannot occur. Recall 0 means no lexicon word occurs in any chart query. 15 of 23 words never fire on any query; the only false positive is `screen`. |
| **#4** set the H5' bar to AUC 0.90 to make it decisive | Backwards. Power at true AUC 0.90 is **98% with bar 0.80 and 51% with bar 0.90**; at true 0.85 it is 80% vs 25%. Raising the bar to the expected effect halves the power there. Bar stays 0.80; the grid is now printed in the power table. |
| **#5** H6: PASS = kappa >= 0.6, FAIL = kappa < 0.6, INCONCLUSIVE = CI overlaps 0.6 | Internally inconsistent (PASS and FAIL cover every point value, leaving INCONCLUSIVE empty). Implemented by CI: PASS lower >= 0.6, FAIL upper < 0.6, else INCONCLUSIVE; the judge is adopted only on PASS. Power: P(PASS) = 3% / 49% / 92% / 100% at true kappa 0.60 / 0.75 / 0.85 / 0.95, so an adequate judge (0.75) is expected to be INCONCLUSIVE. |
| **#6** the pitch can quote a per-type delta row | The portfolio never reads a delta artifact. A regression test now pins that. |
| **#7** put the lexicon range in the pitch, not the limits | Already there (the sealed CAVEAT clause carries the F1 range). |

## The real prereg flaw (not the one the plan named), now fixed
The router was adopted if `router_nested_hit > global_nested_hit` as **point estimates**: a one-query edge adopted it. Adoption now requires ALL of:
H2b PASS; recall floor >= 0.5 on `visual_only` (else H2b is **UNTESTABLE**); router beats the tuned global by **>= 3.0 pts** with a paired exact test p < .05 on the
deployment index. Every failed condition is recorded in `fusion_tuned.json`. The router claim is **scoped**: groups where it never fires are reported as out of scope.
Rehearsal on stand-ins: `global kept: router - global = -0.6 pts < margin 3.0; paired p=1.000`.

## Built
| item | command / module |
|---|---|
| router confusion matrix, candidate lexicons, recall floor, scope | `eval router-confusion`, `eval router-audit` (now `by_group`, floor, scope) |
| adoption rule (margin + paired test + floor), H2b `UNTESTABLE` | `evaluation/tuning.py`, `prereg.py` |
| H6 CI-based three states; H5' bar grid; H5 note | `prereg.py`, `power.py` |
| structural citation ceiling (no LLM) | `eval citation-structure`, `evaluation/citation_structure.py` |
| answer-side chunking harness (dev; real LLM needed for results) | `eval chunking-answer-ablation` |
| cost-ratio sensitivity: break-even ratios and stable interval | `eval gate-utility` |
| baselines bound to the benchmark SHA-256; CI refuses a mismatch; extended-composition baselines + CI step | `bench revalidate-baselines`, `scripts/check_regression.py --benchmark` |
| the "stop building" gate | `documind gate-check`; `eval run --split test` with real models refuses while it is closed |

## REAL results (model-free) in `results/measured_offline/phase5/`
**Structural ceiling of citation correctness** (BM25-only, no LLM, dev, 180 answerable queries): the top-ranked chunk contains the gold evidence for
**layout 75.0%** vs **fixed 62.2%** (+12.8 pts [+6, +20], Holm p = 0.003). Size is not the explanation: `fixed@250` (median chunk 244 chars, same as layout's 229) scores 54.4%
(layout +20.6 pts, p < 0.0001). Wrong-document pointers: 15% (layout) vs 31% (fixed). Likely mechanism: the heading-path prefix, which in this synthetic corpus names the entity.
That is corpus-dependent. Semantic-chunking rows used a stand-in embedder and are excluded from claims.

**Router:** recall 1.00 on `visual_only`/screenshot, 0.00 on charts/conflicts; plan's augmentation changes nothing; caption-derived words lift conflicts to 1.00, charts stay at 0.00.
**Power (extended split):** H1 68% and H2 5% underpowered (need recorded reasons to seal); H2b 96%, H3 99%, H5' 97% (at true AUC 0.90), H6 92% (at true kappa 0.85) powered at their assumed effects.
**Baselines:** default-composition baselines regenerated with fingerprints, values unchanged; extended-composition baselines created.
The stand-in `gate-utility` curve (hash features, 12 unanswerable queries) shows the recommended threshold changes at ratios near 2.25, 4.25 and 7.75, i.e. the ratio-3 point is stable only
over a narrow band: expect the same fragility on real scores, because it comes from having 12 unanswerable queries.

## Pre-flight hardening (done before the first real run; none of it is a new component)
| # | What changed | Where |
|---|---|---|
| 1 | **Determinism pinned.** Every Ollama call (answerer, VLM, judge) goes through one client that forces `temperature=0` (a non-zero value raises) and a fixed seed (`DOCUMIND_SEED`, default 0). Each run records the options actually sent. Claim to make: *low variance, not bit-identical* (Ollama on a GPU is not bit-exact). The canary measures a repeat (`determinism_repeat`). | `documind/determinism.py`, `llm.py` |
| 2 | **Prompt hashes sealed.** `bench seal` records hashes of the answerer system prompt, context formatting, VLM caption prompt, VLM structured prompt, VLM output rendering, judge rubric, judge I/O + parser, router lexicon and decoding options. `report build`, `gate-check`, `eval run --split test` and `eval judge-run` refuse on a mismatch; each test run records its hashes, and `kappa.json` records the judge's. | `evaluation/prompt_seal.py` |
| 3 | **Canary -> `report build` smoke.** The real canary now pushes its own 5 queries through the real run loop, the same artifact writers (`runs.py`), the judge-sheet sampler and `build_portfolio`; it fails on a crash, a schema gap, NaN/None/`{`, or a wrong NOT RUN count. The gate requires this check to have passed. | `evaluation/smoke.py`, `runs.py` |
| 4 | **Judge sheet decided and locked** (below). | `evaluation/judge.py` |
| 5 | **A second test run refuses.** `eval run --split test` into a different `--out` once the ledger has an entry exits with REFUSING; `--exploratory` overrides and flags the ledger entry. Resuming the SAME `--out` of the single interrupted pass is allowed. `--split all` (the old default) can no longer spend the test set silently: it needs `--allow-test` and is logged as exploratory. | `split.py`, `cli.py` |
| 6 | **Failure policy.** A query that raises is logged to `<out>/failures.jsonl` and the run continues; resume skips only successful traces, so failed queries are re-attempted; 5 consecutive failures abort (stack is down); a half-written last line is dropped. A run with failures exits 2, is marked incomplete, and `report build` will not make a final report from it. Vision extraction errors are recorded, and the test pass refuses to start on a degraded index (not spent). | `runner.py`, `vision.py` |
| 7 | **n=0 / n=1 types.** Probing found `KeyError: 'lo'` on n=0 and a **FAIL** verdict from a single query (collapsed CI). Now n=0 -> NOT RUN; n<10 (`MIN_N_VERDICT`) -> INCONCLUSIVE only, flagged in the table. | `prereg.py` |
| 8 | **Order enforced:** canary (real + smoke) -> `lock-models` -> real dev run -> `bench seal` -> test. `lock-models` refuses without a passing real canary; the seal records the lock hash, the canary result and the dev run; the gate refuses a seal written earlier than any of them. | `real_gate.py`, `cli.py` |
| 9 | **Judge sheet blinding** verified and tightened (below). | `judge.py` |

## The real-model gate (what "stop building" means mechanically)
`gate-check` is OPEN only when ALL hold, in this order: a canary that **passed against real models** and includes the passing `report_build_smoke`; `models.lock.json` exists; a real-model **dev** run with a live LLM exists under
`reports/`; the seal is intact (prereg, sealed sentences, prompt hashes, split git blob, benchmark hashes, lock hash) **and was written after the three items above**; the test ledger is empty.

## Judge sheet: decisions (made before grading)
- **Stratified by query type, equal allocation** (round-robin; a sparse type gives all it has, the rest goes to the others), seeded shuffle. A random 60 over ~9 types leaves some types with 0-2 rows. Preview the allocation on a dev run first: `eval judge-sheet --run reports\dev_real --n 60 --dry-run`.
- Consequences, stated up front: the pooled kappa is over a design-weighted sample; **per-type kappa is underpowered and is not reported** (per-type exact agreement with a Wilson interval is, in `judge_calibration.md`). H1, H2 and H6 are expected INCONCLUSIVE at this n; that is what the power table said.
- **Blind:** columns are `row_id, question, reference, answer, cited_passages, human_answer, human_citations`. No model names, scores, channels, type or qid (qids are sequential by type and `h...` marks the hard split, so they leaked). The row-id mapping lives in `sample_key.json`.
- **Locked:** `sheet_manifest.json` stores the method, seed, per-type counts and a hash of the non-grade columns. Re-export is refused once the sheet exists (and always once any grade is entered). `judge-kappa` refuses if a row was added, removed, edited or re-ordered.
- The calibration report now states the H6 rule as pre-registered (CI-based PASS / FAIL / INCONCLUSIVE); it previously said "kappa >= bar" on the point estimate.

## Canary failure runbook
The first real canary will fail on something. Do what the row says; do not do the "Don't". Printed by `documind canary` on failure (a test keeps this table and the code in sync). **A VLM prompt, parser, answerer prompt or judge rubric change is allowed only BEFORE `bench seal`** (all are hashed); after the seal it means re-sealing, which is possible only while the test set is untouched.

| check | Do / Don't |
|---|---|
| `text_embedder_dim` | Do: revert the model or rebuild the index so dims/embedder match. Don't: pad/truncate vectors to make it fit. |
| `clip_unit_norm_and_dim` | Do: fix CLIP preprocessing (RGB, 224px, normalise) or the tower pairing. Don't: re-normalise outputs downstream to hide it. |
| `clip_color_binding` | Do: check channel order (BGR vs RGB) and the image/text tower pairing. Don't: skip the check because 2/3 colours matched once. |
| `fusion_total_order` | Do: fix the constant-score / empty-channel edge case in fusion.py. Don't: add epsilon noise to scores. |
| `vlm_json_extraction` | Do: strip markdown fences / prose in parse_vision_json, raise the token limit, or change the VLM prompt. Don't: lower the canary's expected value ('42'). A VLM prompt or parser change is only allowed BEFORE `bench seal` (the seal hashes both); after it, you must re-seal while the test set is untouched. |
| `llm_citation_format` | Do: tighten the answerer prompt or switch the answering model. Don't: relax the [n] regex. Prompt edits are allowed only BEFORE `bench seal`. |
| `judge_labels` | Do: use a model that follows the JSON rubric (or fix the rubric) BEFORE `bench seal`; the rubric hash is sealed. Don't: edit the rubric after you have seen judge output on the test sample. |
| `stage_timing` | Do: `ollama ps`, warm the model (run the canary twice), close other GPU users. Don't: raise LIMITS to make it pass; a cold model hides in the dev run as a 4x slowdown. |
| `report_build_smoke` | Do: read canary/smoke/PORTFOLIO_SMOKE.md and the failing message, fix the writer or the report builder (a real trace carried something the stand-ins never did). Don't: patch the canary's expectations. |
| `clip` | Informational: no CLIP was configured, so the pixel-channel checks were skipped. The REAL canary must run with `--embedders real`. |
| `determinism_repeat` | Informational: an identical repeat is not guaranteed on a GPU. If answers differ a lot at temperature 0, the seed or sampling options are not reaching Ollama. |
| `canary_queries_info` | Informational: queries that did not behave as expected are retrieval/VLM quality signals, not canary failures. |

## Runtime estimate (fill in from the canary, then trust it)
Phase 2 only measured Tesseract (0.40 s/image); there is no real-VLM or real-LLM timing in the repo, so I will not invent one. Formula, with the canary's `stage_timing` supplying the inputs:

`ingest = n_images x t_vlm` (once; `CachedVision` reuses it for dev and test)  +  `run = n_queries x (t_embed + t_llm)`,  where `t_llm = prompt_eval + 150 tokens / tok_per_s`.

Planning example, **assumptions to be replaced by your canary numbers**: 35 images x 8-25 s = 5-15 min one-time; ~180 test queries x 6-15 s = 18-45 min; dev run similar. Budget 2x. If the canary's per-query time is 4x the estimate, the model is cold or the GPU is shared: fix that before the dev run (`ollama ps`, run the canary twice). Each Ollama call has a 600 s timeout, so a dead server costs at most 5 x 10 min before the run aborts itself.

## Run order (PowerShell)
```powershell
python -m documind eval make-corpus --hard-systems 8 --hard-tables 20 --hard-forms 10 --hard-charts 10 ; python -m documind eval validate
python -m documind bench revalidate-baselines --tag extended_ --corpus data\synth\corpus
python -m documind bench split ; python -m documind bench power        # read the H1 / H2 / H5' / H6 rows aloud: H1, H2, H6 are expected INCONCLUSIVE at this n
python -m documind canary --embedders real --vision vlm-structured --llm ollama --judge-model <m> --out canary   # must pass; else the runbook. Includes the report-build smoke
python -m documind lock-models                                   # AFTER the canary, BEFORE the seal
python -m documind eval run --embedders real --with-hard --vision vlm-structured --llm ollama --split dev --limit 20 --out reports\dev_real
python -m documind eval judge-sheet --run reports\dev_real --n 60 --dry-run    # preview the per-type allocation
python -m documind bench prereg-write ; python -m documind bench seal ; git add bench PHASE3_PREREG.md ; git commit -m "seal"   # snapshot commit first
python -m documind eval router-audit --with-hard ; python -m documind eval router-confusion --with-hard     # BEFORE tune-fusion
# ... dev experiments from PHASE3/4 (fusion-matrix x2, vision-ablate, tune-fusion, calibrate-gate, gate-utility, qto-cv, overlap-regress, lexicon-ablate, chunking-answer-ablation)
python -m documind gate-check                                   # must say OPEN. If CLOSED: run what it lists; do not build.
python -m documind eval run ... --split test ...                # the ONE test pass. If it reports FAILED queries: re-run the SAME command
python -m documind eval judge-sheet --run reports\test_real --n 60 ; # grade human_answer / human_citations ; then judge-run, judge-kappa, report build
```
Note: the seal now comes after the 20-query dev run (plumbing only) and before the dev *experiments* (fusion-matrix, vision-ablate, ...), because those produce the H1-H3 verdicts: sealing after them would mean the hypotheses were registered after the data.

## Limits that remain
- The structural citation advantage and every router number come from a synthetic corpus written by one author. QTO-CV, the overlap regression, the simulated router gain and the answer-side ablation give decisive numbers only after the real run.
- The router's measurable benefit is bounded by the words the author chose (F1 range [0.59, 0.77]); the chart population is out of its scope by construction. Handling charts that never say "chart" needs an evidence-based router (route when the best text match is an image chunk). That is a new component, deliberately not built here.
- `bench power` planning effects are assumptions fixed in the seal; the seal is tamper-evident, not tamper-proof.
