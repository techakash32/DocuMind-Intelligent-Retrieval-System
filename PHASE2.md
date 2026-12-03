# Phase 2: from built to validated

Status of each Phase 2 item, what was built, what was **measured here**, and what **you must run** on your machine.
Nothing below claims a real-model result; the build environment could not download models or run Ollama.

| item | built and tested | measured offline (real) | requires your machine |
|---|---|---|---|
| 2.1 real-model validation | `--embedders real\|stub`, `--text-model` (BGE query prefix handled), open_clip embedder, `lock-models`, `eval delta` | none (needs weights) | run the commands below |
| 2.2 paraphrase-hard split | 80-query generator, overlap rule enforced at build time, visual-only + conflict queries, `--no-alt` pixel-only mode, `fusion-matrix` | **BM25 collapses on hard queries** (below) | dense / CLIP / fused columns |
| 2.3 Tesseract vs VLM | structured-JSON VLM backend, latency/token accounting, router, `vision-ablate` | **Tesseract baseline** (below) | VLM / structured / routed rows |
| 2.4 judge + kappa | rubric, blind human sheet, judge runner, kappa with CI, pre-set decision rule | tooling tested (fake server) | **you grade 60 answers**; run the judge |
| 2.5 statistics | Wilson, exact McNemar, paired bootstrap, Holm, kappa; wired into reports | used in every table below | none |
| 2.6 reproducibility | revision lock, `results/` archive, CI + regression gate, `.dockerignore`, healthcheck | gate verified to **fail** on a real regression | push to GitHub to see CI run |

## Measured offline (all numbers from `results/measured_offline/`)

**BM25 on the lexical vs paraphrase-hard benchmark** (the fix for "BM25 saturates"; BM25 is a real algorithm here):
lexical **100% [98-100]** hit@5 (n=180) vs paraphrase-hard text **48% [35-61]** (n=50). Lexical queries share 3.35 content tokens
with their evidence on average; hard queries share 0.02 once declared anchors are excluded.

**Tesseract extraction** (70 gradable image queries, 0.40 s/image mean, 0 tokens):
values present in extracted text **84% [74-91]** but label-bound **26% [17-37]**; charts **0% [0-9]** (n=40), forms 70% (n=10), screenshots 55% (n=20).
Tesseract reads the numbers; it cannot tell you which bar they belong to. That 84 vs 26 gap is what the VLM must close.

**Chunking, BM25-only** (`chunking_bm25.md`): fixed@800 vs layout@800 is **not** significant (-2.3 pts [-7,+2], Holm p=0.84). Layout's
benefit is **robustness to chunk size**: layout@400 matches layout@800 while fixed@400 loses 20.8 pts (p<0.0001) with 20% of gold evidence fragmented.

## Things the measurements corrected (kept here deliberately)
1. **A flattering metric.** My first binding check (label within 40 characters of value) scored Tesseract **100%** on charts, contradicting the raw
   text (`18.7 / 16.4 / 15.3 / 5.3 / NA EMEA APAC LATAM`). It measured proximity, not binding. The strict check (adjacent on one line) gives 0%.
2. **A leaking "pixel-only" mode.** `--no-alt` still let BM25 find images through the heading-path prefix (100% on visual-only with all captions
   and OCR removed, which is impossible). Fixed, with a regression test; BM25 now scores 0% there.
3. **The plan's rule "<=1 shared token" is unsatisfiable** for entity-anchored queries ("battery of the Aurora X200"). Implemented as <=1 shared
   *non-anchor* token; anchors are declared per query and stored in `meta.anchors`.
4. **Placeholder numbers in the plan** ("18/20 vs 4/20", "40x", "kappa 0.71", "p=0.003", "+14 points") are illustrations. None may enter a blurb until measured.

## Hypotheses recorded before the real runs (direction only)
H1 on lexical queries fused is not better than BM25. H2 on paraphrase-hard, a real dense channel beats BM25 and fused beats BM25.
H3 on charts, `vlm-structured` binds more labels than Tesseract. H4 the VLM costs far more latency per image than Tesseract.
H5 on pixel-only queries plain RRF underperforms CLIP alone (two text channels outvote one visual channel; the stub run hints at it: fused 0% vs CLIP 90%, but that CLIP is a stub).
H6 the judge may fail the kappa bar; the decision rule (quadratic-weighted kappa >= 0.6) is fixed in advance. Report the result whichever way it goes.

## Run order on your machine (PowerShell)

> **Superseded for the real run by the pre-registered protocol in PHASE3.md** (frozen split, dev-only tuning, a single test pass). The commands below remain valid for exploratory work.

```powershell
pip install -r requirements.txt open_clip_torch
python -m documind doctor                                         # must be all [ok]; vision model must report 'vision'
python -m documind eval make-corpus; python -m documind eval validate

# 2.1 stand-in baseline, then real
python -m documind eval run --embedders stub --vision tesseract --out reports\standin
python -m documind eval run --embedders real --vision vlm-structured --llm ollama --limit 20 --out reports\real   # smoke first
python -m documind eval run --embedders real --vision vlm-structured --llm ollama --split test --out reports\real --archive real_minilm
python -m documind lock-models                                    # pins the HF hashes from your cache -> models.lock.json
python -m documind eval delta --a reports\standin --b reports\real
python -m documind eval run --embedders real --text-model BAAI/bge-small-en-v1.5 --vision vlm-structured --llm ollama --out reports\real_bge --archive real_bge

# 2.2 the 3x4 table and the pixel-only (CLIP) test
python -m documind eval fusion-matrix --embedders real --vision vlm-structured --out reports\fusion
python -m documind eval fusion-matrix --embedders real --vision none --no-alt --out reports\fusion_pixel
python -m documind eval calibrate-gate --embedders real --vision vlm-structured --out reports\real   # then re-run `eval run` so it uses the gate

# 2.3
python -m documind eval vision-ablate --backends tesseract,vlm,vlm-structured,routed

# 2.4 (the one step only you can do)
python -m documind eval judge-sample --run reports\real --n 60     # grade reports\real\judge\human_sheet.csv blind
python -m documind eval judge-run --run reports\real --which sample --model <a model other than the answerer if you have one>
python -m documind eval judge-kappa --run reports\real
```
Notes: `--out` is a directory (a `.json` path is accepted and converted). `--limit` is ignored with `--full`. Run `calibrate-gate` and
the final `run` on the same `--out` so the fitted `gate.json` is used; report on `--split test`. CI uses the offline stub corpus and
checks **code** regressions only (retrieval-only, 200 queries in seconds, so no subsampling is needed); model quality lives in `results/`.

## Still open after Phase 2 (re-scoped, not hidden)
- Synthetic corpus: templated language. The hard split removes the lexical shortcut but not templating. Real documents are Phase 3.
- Per-type cells remain small (10-50). Use the Holm-adjusted paired tables; do not read per-type point estimates alone.
- The judge shares a model with the answerer unless you choose otherwise (self-preference risk).
- Cross-modal conflict queries rely on the document stating the chart is authoritative; they test rule-following, not general conflict resolution.
- `RoutedVision.min_words=40` is untuned: choose it from `vision-ablate` output.
