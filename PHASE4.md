# Phase 4: run-safe, and honest about your own benchmark

> PHASE5.md refines the router adoption rule, H6 language and baselines, and adds the real-model gate; its run order supersedes this one where they differ.

Everything here builds and tests without a model download. The real-model run is still your step. `python scripts/rehearse_protocol.py`
now asserts **35 guarantees** on stand-ins (also in CI); results below marked REAL are model-free and measured here.

## What was built
| plan | built | where |
|---|---|---|
| 4.1 canary | 8 checks with remediation messages, a dedicated corpus under `canary/`, injectable components; each check is tested against a deliberately broken fake (BGR-flipping CLIP, unnormalised CLIP, mismatched dims, NaN RRF, truncated VLM JSON, uncited answers, a judge that ignores the rubric, a cold VLM) | `canary.py`, `documind canary` |
| 4.2 power gate | `bench power` (all 7 hypotheses incl. H5, H5', H6), recorded allowances, `seal` refuses an underpowered hypothesis with no reason | `evaluation/power.py`, `bench power / seal` |
| 4.3 router audit + lexicon ablation | classifier P/R/F1 vs ground truth; A leave-one-out, B random same-size, C model expansion (keywords only) | `evaluation/router_audit.py` |
| 4.4 QTO-CV | leave one query type out; tuned vs best single on unseen types | `eval qto-cv` |
| 4.5 overlap regression | hit ~ overlap + type + channel + channel x overlap, cluster-robust by query | `eval overlap-regress` |
| 4.6 delta vs stand-in | paired per metric and per type, bootstrap CI + exact McNemar, pre-registered overestimate verdict | `eval delta` |
| 4.7 judge ergonomics | blind sheet; `judge-kappa` refuses ungraded rows; the 10 worst disagreements with their queries | `eval judge-sheet / judge-kappa` |
| 4.8 seal as a gate | split git-blob hash sealed; `report build` verifies working tree AND `git ls-files -s`, and that the sealed sentences equal the code; a second test run makes the build REFUSE; `scripts/check_seal.py` fails CI | `report_build.integrity`, `scripts/check_seal.py` |
| 4.9 compositional pitch | the pitch is always generated from verdict clauses + a fixed caveat carrying the lexicon range; incomplete runs are stamped DRAFT and never claim a non-pass count | `report_build.py` |

## REAL results (model-free) in `results/measured_offline/phase4/`
- **Router classifier** (dev, 192 queries): precision **0.97**, recall **0.63**, F1 **0.77**. Recall is **1.00** on screenshot and visual-only queries and **0.00** on chart and conflict queries.
- **Lexicon ablation:** leave-one-keyword-out F1 range **[0.59, 0.77]**; `screenshot` alone is worth 0.18 F1; "chart" and "graph" contribute nothing (no query says them). 300 random same-size lexicons score F1 **0.25** [0.00-0.57].
  The router's measurable benefit here rests on three words the author chose. Whatever gain the real run shows, report it *with this range*.
- **Overlap regression, BM25 only:** hit rate rises steeply with lexical overlap (+9.5 log-odds per SD, p < .001). Fusion/dense coefficients in the rehearsal use stand-in dense retrieval and mean nothing.
- **Power, extended frozen split:** H1 68% at its assumed +25-pt effect (**underpowered**), H2 5% (**underpowered**), H2b 96% (at an assumed +40 pts), H3 99%, H5' 96% at true AUC 0.90 (but only 54% at true AUC 0.80), H6 96% at true kappa 0.75 and **47% at the 0.60 bar**.

## Corrections to the plan
1. **"Any delta < -15 flags the stand-in" is broken.** Simulated with no true difference between runs, it fires **47-98%** of the time (11 slices of 6-42 queries; discordance 0.1-0.3); requiring a per-slice CI excluding 0 still fires 4-62%. The verdict now uses the **overall** answerable slice only (point < -15 AND CI upper bound < 0; false-flag rate 0-1.5%); per-type rows are informational and marked "noisy".
2. **H5 cannot be resolved as a binary bar** (12 dev / 8 test unanswerable). It is registered as DESCRIPTIVE (Wilson intervals, no pass/fail), with H5' (gate AUC >= 0.80, bootstrap lower bound >= 0.65) as the testable claim.
3. **H3 pools three chart populations** here (revenue charts, headcount charts, ledger charts), not "40 original + 10 hard". The verdict is pooled; per-population Wilson rates are always printed and a heterogeneity flag is added to the sentence.
4. **The canary's own query design leaked gate behaviour.** First stand-in run: the citation check "failed" because two extra words ("Cite your source") were out-of-vocabulary, so the gate abstained before format could be tested. The citation check now uses a permissive gate; abstention behaviour is reported separately as information.
5. **A reproducibility bug found by a test:** the git-blob helper ran `git` in the process directory instead of the file's directory, so the committed-state check silently found nothing when run from elsewhere. Fixed, with a regression test.
6. **A misleading draft claim found by a test:** with nothing run, the draft pitch said "0 hypothesis(es) did not pass". A pitch now claims a non-pass count only if every hypothesis has run.
7. **Formats differ from the plan's examples:** citations are `[n]` (not `[src:N]`), judge labels are `correct/partial/wrong`, and the blind sheet keeps the gold reference and the cited passages (a human cannot grade correctness without them); it hides every model label, score and rule grade.
8. **`bench power` planning effects are assumptions** (defaults H1 +25, H2 +5, H2b +40 pts). An assumption can be chosen to make a hypothesis look powered, so they are written into the sealed pre-registration and the table also shows power at the minimum effect.

## Run order (PowerShell). New steps in bold relative to PHASE3.md
```powershell
python -m documind doctor
python scripts\rehearse_protocol.py
python -m documind eval make-corpus --hard-systems 8 --hard-tables 20 --hard-forms 10 --hard-charts 10 ; python -m documind eval validate
python -m documind bench split
python -m documind bench power                          # READ THE TABLE. Underpowered rows must be fixed or explicitly allowed:
#   python -m documind bench power --allow-underpowered H1="..." --allow-underpowered H2="..."
python -m documind bench prereg-write ; python -m documind bench seal
git add bench PHASE3_PREREG.md ; git commit -m "freeze split, seal pre-registration"     # the git blob is part of the seal
python -m documind canary --embedders real --vision vlm-structured --llm ollama --judge-model <m> --out canary   # must PASS before any dev run
# dev (deployment flags = final-run flags): fusion-matrix x2, vision-ablate, tune-fusion, calibrate-gate, lock-models   (see PHASE3.md)
python -m documind eval router-audit --with-hard ; python -m documind eval lexicon-ablate --with-hard --expand-model <a different local model>
python -m documind eval qto-cv --embedders real --with-hard --vision vlm-structured
python -m documind eval overlap-regress --with-hard
python -m documind eval run ... --split test ...               # the ONE test pass
python -m documind eval run --embedders stub ... --split dev --out reports\standin_dev ; python -m documind eval delta --a reports\standin_dev --b reports\real_dev
python -m documind eval judge-sheet --run reports\test_real ; (grade) ; judge-run ; judge-kappa
python -m documind report build                                # refuses on any integrity violation; --exploratory to override (labelled)
```

## Limits that remain (named, not folded in)
- **Synthetic corpus, one author.** QTO-CV and the overlap regression bound how much of a fusion gain is type structure or lexical overlap; they cannot say what real documents would show. That is a Phase 5 / scale-up problem (real documents, licensing, queries written by someone other than the lexicon author).
- **The canary is a smoke test.** Solid-colour squares are a weak detector of subtle preprocessing bugs; the thresholds are crude. It lowers the chance of a silent failure during the expensive run; it does not eliminate it.
- **The seal is tamper-evident, not tamper-proof.** You can still re-seal before the first test run (and could do so after peeking at dev results); the seal time and git history show it. Commit `bench/` immediately after each step.
- Simulated router gain (`lexicon-ablate` with a pixel matrix), QTO-CV and the overlap regression give decisive numbers only after the real run.
