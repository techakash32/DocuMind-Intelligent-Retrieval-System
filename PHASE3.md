# Phase 3: pre-register, then run

> Phase 4 (PHASE4.md) adds the canary, `bench power` before the seal, H5 -> descriptive + H5', and the git-blob seal gate; its run order supersedes the one below.

Everything that can be built without real models is built and **rehearsed end to end on stand-ins**
(`python scripts/rehearse_protocol.py`: 16 integrity assertions, also run in CI). What remains is one real run on your machine.
No real-model result exists in this repository.

## What was built (maps to the plan's 3.1-3.5)
| plan | built | where |
|---|---|---|
| 3.1 freeze split | seeded split stratified by (type, anchor presence), bound to the benchmark files' SHA-256; loading verifies hashes; **only the requested split is run** | `evaluation/split.py`, `bench split` |
| 3.2 hypotheses + rules | hypotheses, bars, three-state verdict rules and permitted sentences defined **once in code**; the pre-registration document is rendered from it and sealed by hash | `evaluation/prereg.py`, `bench prereg-write`, `bench seal` |
| 3.3a strict report | every number in the pitch is a template slot; a missing value raises and lists all missing slots; refuses stand-in runs, unlocked models, and incomplete runs | `evaluation/report_build.py`, `report build` |
| 3.3b nested CV | outer 5-fold over dev, grid searched on train folds only, pooled held-out estimate vs untuned default, selection stability; global grid (90) and router grid (48) | `evaluation/tuning.py`, `eval tune-fusion` |
| 3.3c gate calibration | dev-only fit; full operating curve; threshold chosen by expected cost (hallucination 3x abstention, set in advance) | `calibrate_gate_dev`, `eval calibrate-gate` |
| 3.3d cost | per-query wall time, LLM tokens, per-image VLM latency/tokens, index bytes -> `cost.json` and the report | `eval run` |
| 3.3e lock in header | revisions + split hash + seal status + ledger status in the report header; a real run without locked models is refused | `report build` |
| "step 4 happens once" | every command that reads the test split writes `bench/test_runs.jsonl`; a second full test run, a post-seal edit, or a changed benchmark/split marks every verdict EXPLORATORY | `split.py`, `report_build.integrity` |

## Corrections to the plan (found by checking its own arithmetic)
1. **The H1/H2 pass bars were unreachable.** "CI disjoint from BM25's 48% [35-61]" cannot be met at ~42 queries (a 58% estimate has a Wilson interval near [43, 72]). Replaced by a paired exact test plus a minimum effect.
2. **H2 is underpowered by design.** At 42 dev queries the minimum detectable gain is ~28 pts; power for the plan's +5 pts is **5%**, for +10 pts 12%. H2 is registered as *expected INCONCLUSIVE*; a significant result at this n would likely overstate the effect (winner's curse).
3. **Binary pass/fail was wrong.** Added INCONCLUSIVE ("not significant" is not "false"), with its own pre-registered sentence. FAIL requires the paired CI to *rule out* the minimum effect.
4. **Step order broke the plan's own rule.** The router decision depends on H2b, which the plan computed *after* the test run. Reordered: dev ablations -> tuning -> seal-protected single test pass.
5. **H2b measures the wrong regime to choose a deployment config.** It uses a pixel-only index; deployment keeps captions and VLM text. H2b is now a *diagnostic* that makes the router a candidate; the router is adopted only if it also beats the tuned global config in nested CV on the **deployment index**. (In the rehearsal this guard flipped the decision from router to global.)
6. **Holm is order-dependent**, so an early verdict could change when later results arrive. Verdicts use Bonferroni over the **fixed** family of 4 (p_adj = min(1, 4p)).
7. **Split size.** 120/80 of 200 ignores the hard queries H1-H3 depend on. Frozen 60/40 over all queries (320 with the extended generator flags below).
8. **Inner CV omitted deliberately.** Candidates have no fitted parameters, so an inner loop equals plain argmax on the training fold; the outer held-out loop is what removes selection optimism.

## Run on your machine (PowerShell), in this order
```powershell
pip install -r requirements.txt open_clip_torch
python -m documind doctor                                   # all [ok]; vision model must report 'vision'
python scripts\rehearse_protocol.py                         # machinery self-check, ~1 min

# 0. extended benchmark: more queries = more power (70 hard-text, 40 visual-only, 10 conflict)
python -m documind eval make-corpus --hard-systems 8 --hard-tables 20 --hard-forms 10 --hard-charts 10
python -m documind eval validate

# 1. freeze, register, seal. Commit each file when told.
python -m documind bench split
python -m documind bench prereg-write                        # READ the power table; edit nothing after sealing
python -m documind bench seal
git add bench PHASE3_PREREG.md; git commit -m "freeze split v1, seal pre-registration"

# 2. DEV ONLY (deployment flags = the flags of the final run)
$D = "--embedders real --with-hard"
python -m documind eval fusion-matrix $D.Split(' ') --vision vlm-structured --split dev --out reports\fusion_dev
python -m documind eval fusion-matrix $D.Split(' ') --vision none --no-alt --split dev --out reports\fusion_pixel_dev   # H2b evidence
python -m documind eval vision-ablate --split dev --backends tesseract,vlm-structured --out reports\vision            # H3, H4
python -m documind eval tune-fusion --embedders real --with-hard --vision vlm-structured --out reports\fusion_tuned.json
python -m documind eval calibrate-gate --embedders real --with-hard --vision vlm-structured --out reports\dev_real
python -m documind lock-models                               # then commit models.lock.json

# 3. THE ONE TEST PASS (do not repeat it; a re-run voids the pre-registration and the report says so)
python -m documind eval run --embedders real --with-hard --vision vlm-structured --llm ollama --split test --config reports\fusion_tuned.json --gate reports\dev_real\gate.json --out reports\test_real --archive final_test

# 4. judge (H6): grade the blind sheet BEFORE looking at judge output
python -m documind eval judge-sample --run reports\test_real --n 60
python -m documind eval judge-run --run reports\test_real --which sample --model <different model if you have one>
python -m documind eval judge-kappa --run reports\test_real

# 5. generated summary: errors out rather than printing a number it wasn't given
python -m documind report build --runs reports --out PORTFOLIO.md
```
`report build --draft` shows which artifacts are still missing. A stand-in run is refused unless `--allow-stub` (bannered sample only).
A `--limit 20` smoke of step 3 should use a **different** `--out` and `--split dev`: any `--split test` full run counts against the ledger.

## What the rehearsal proves, and does not
It proves: dev commands execute zero test queries; tuning refuses without the H2b evidence; a test pass is logged once; re-sealing/re-splitting after
the test set is touched is refused; a second full test run, a post-seal edit, or a changed benchmark is detected; the report refuses incomplete, stand-in
and unlocked runs and never emits an unmeasured number. It does **not** prove any model result, and the ledger/seal are tamper-*evident* (committed hashes,
git history), not tamper-*proof*: you could delete `bench/test_runs.jsonl`. Commit it.

## Limits registered in advance
- The router's visual-intent lexicon is fixed in the pre-registration but is written by the same author as the synthetic queries; real users may not say "chart" or "stamp". Router gains on this benchmark are optimistic.
- Templated queries from one family/system are not independent, so McNemar p-values are somewhat optimistic; the test split (~40% of n) can only be descriptive.
- H5 rests on 12 dev unanswerable queries: expect INCONCLUSIVE unless the gate is clearly good or clearly bad.
- The judge shares a model with the answerer unless you pass `--model`.
