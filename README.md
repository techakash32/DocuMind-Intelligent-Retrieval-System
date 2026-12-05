# DocuMind — Intelligent Retrieval System

### Visual RAG with Systematic Failure Analysis

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-black)
![Tests](https://img.shields.io/badge/tests-161%20passing-brightgreen)
![Benchmark](https://img.shields.io/badge/benchmark-200%20queries-orange)
![Platform](https://img.shields.io/badge/runs%20on-Windows%20laptop-lightgrey)
![Canary](https://img.shields.io/badge/real--model%20canary-passing-brightgreen)
![Models](https://img.shields.io/badge/model%20revisions-locked-brightgreen)
![Test run](https://img.shields.io/badge/test%20run-sealed%2C%20run%20once-blue)

A multimodal retrieval-augmented generation (RAG) system that ingests documents, screenshots and images,
retrieves **text and visual evidence**, answers with **verifiable citations**, **abstains** when the evidence
is insufficient, and **tells you exactly where the pipeline breaks**.

That last part is the point. Most RAG repos stop at "it answers questions." DocuMind treats evaluation as a
first-class feature:

- a **200-query adversarial benchmark** (plus an 80-query hard split)
- **chunker-independent relevance labels** defined as character spans
- a **15-label failure taxonomy** that assigns every query exactly one root cause
- **ablations with confidence intervals** and paired significance tests
- a **pre-registered evaluation protocol** sealed by hash, with a CI regression gate
- an HTML **dashboard** for every run

Everything runs **locally** — no cloud APIs, no Docker, no Elasticsearch.

---

## Results (sealed, single held-out test run)

The evaluation was pre-registered and sealed (2026-12-04 08:45 UTC) before the test split was touched, and the test
split was run exactly once ([`bench/test_runs.jsonl`](bench/test_runs.jsonl)). Full verdicts, provenance and cost:
[PORTFOLIO.md](PORTFOLIO.md). Corpus and queries are synthetic, written by the same author.

| Metric (128 test queries: 120 answerable, 8 unanswerable) | Result (95% CI) |
|---|---|
| Evidence hit@5 | 100% [97-100] |
| Complete evidence@5 | 96.7% [92-99] |
| Answer accuracy (rule-based grader) | 69.2% [60-77] |
| Citation correctness | 93.9% [88-97] |
| Abstained on unanswerable | 8 / 8 [68-100] |
| False abstention on answerable | 5.0% [2-10] |

**Pre-registered hypotheses** (decided on the dev split, by confidence interval):

| Hypothesis | Verdict | Key number |
|---|---|---|
| H1: Dense retrieval beats BM25 on paraphrase-hard queries | **PASS** | +38.1 pts [21.4, 54.8], n=42 |
| H2: Uniform RRF fusion beats the best single channel on the hard split | **FAIL** | -9.5 pts [-21.4, 0.0], n=42 |
| H2b: Plain RRF underperforms CLIP alone on pixel-only queries | **PASS** | +87.5 pts [75.0, 100.0], n=24 |
| H3: The VLM binds chart labels to values far better than Tesseract | **PASS** | 100% vs 0%, n=27 |
| H4: The VLM's accuracy gain is worth its latency | **PASS** | +66 pts at 35x latency (17.1 s vs 0.49 s) |
| H5p: The evidence gate separates answerable from unanswerable queries | **PASS** | AUC 0.84 [0.68, 0.95] |
| H6: The LLM judge is trustworthy | **INCONCLUSIVE** | quadratic kappa 0.47 [0.26, 0.67] |

- **Vision:** a structured VLM extractor (qwen3.5:4b) preserves label-value binding on 100% of chart, form and
  screenshot queries versus 34% for Tesseract (dev, n=53, exact McNemar p<0.0001).
- **Grader validity:** on 60 rows I graded by hand, the rule-based grader agrees with me at quadratic-weighted
  kappa 0.93 [0.82, 0.99]. The LLM judge (qwen2.5:7b) reached 0.47 [0.26, 0.67], which is inconclusive against the
  pre-registered 0.6 bar, so it is not used for headline numbers. It over-credits answers that are only a citation
  marker.
- **What failed:** uniform RRF did not beat the best single channel (H2), because text channels outvote the one
  visual channel. That finding is why the system tunes fusion weights instead of using plain RRF.
- **Known weakness:** retrieval is strong but answer generation is the bottleneck (69%; 28 of 43 test failures are
  wrong answers with the right evidence retrieved). Table lookup is weakest at 12.5% (n=8), and several query types
  have only 4-10 test queries, so their intervals are wide.

---

## Table of contents

- [Results](#results-sealed-single-held-out-test-run)
- [Architecture](#architecture)
- [Key features](#key-features)
- [What changed from v1](#what-changed-from-v1)
- [Quick start](#quick-start-windows-powershell)
- [Reproducing the evaluation](#reproducing-the-evaluation)
- [Components in depth](#components-in-depth)
- [Evaluation rigour (Phases 2–5)](#evaluation-rigour-phases-25)
- [Verification status](#verification-status)
- [Troubleshooting](#troubleshooting)
- [Project layout](#project-layout)
- [Tech stack](#tech-stack)
- [License note](#license-note)

---

## Architecture

```
 PDF / DOCX / MD / PNG ──► layout-preserving parsers ──► blocks (heading, table, paragraph, image)
                                   │
        images ──► VLM caption + OCR (qwen3.5:4b via Ollama, or Tesseract)
                                   │
                  chunking: fixed | semantic | layout-aware     (+ one chunk per image)
                                   │
     ┌─────────────────────────────┼────────────────────────────┐
   BM25 (text, captions, OCR)   dense text embeddings       CLIP (text → raw image pixels)
     └───────────── fusion: RRF / min-max, per-hit channel attribution ─────────────┘
                                   │
          evidence gate (calibrated) ──abstain──►  "insufficient evidence"
                                   │
              LLM (qwen2.5:7b) answers with [n] citations ──► post-check (unsupported values, dangling cites)
```

---

## Key features

| Capability | What it does |
|---|---|
| **Multimodal ingestion** | PDF, DOCX, Markdown and images parsed into typed blocks; tables, headings and figures preserved |
| **Three-channel hybrid retrieval** | BM25 + dense embeddings + CLIP text-to-image, fused with RRF or weighted min-max |
| **Channel attribution** | Every hit records which channel ranked it where — so you can see each channel's unique contribution |
| **Verifiable citations** | `[n]` markers are parsed and checked against the retrieved context |
| **Three-layer guardrail** | Calibrated evidence gate → model-side abstention → post-hoc check for unsupported numbers/IDs |
| **Failure taxonomy** | Every query labelled as a retrieval, vision, generation or guardrail failure |
| **Chunking ablation** | Fixed vs semantic vs layout-aware, with a fragmentation-rate metric |
| **Statistical rigour** | Bootstrap CIs, Wilson intervals, exact McNemar, Holm correction, Cohen's kappa |
| **Fully local** | Ollama + numpy index; ablations rebuild in seconds on a laptop |

---

## What changed from v1

| v1 | v2 (this repo) |
|---|---|
| Text only; parsers flattened everything to a string | Typed blocks; tables/headings/figures preserved; scanned pages rendered for the VLM |
| Elasticsearch + Docker required | In-process index (numpy + BM25); runs on a Windows laptop; ablations rebuild in seconds |
| One chunker | `fixed`, `semantic`, `layout` compared head-to-head |
| Answer "sources" = whatever was retrieved | Real citations: `[n]` markers parsed and verified against the context |
| "No results" abstention that never fired (kNN always returns something) | Calibrated evidence gate + model-side abstention + post-hoc support check |
| Recall@k at document level | Chunk-level, span-based relevance (plus doc-level for contrast), with CIs |
| LangChain (deprecated `ChatOllama`) | Direct Ollama HTTP client; `num_ctx` set explicitly (Ollama silently truncates at its default) |
| `requires-python >=3.14`, `.env.example` referenced but missing | `>=3.10`, `.env.example` included |

---

## Quick start (Windows PowerShell)

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) with `qwen2.5:7b` and `qwen3.5:4b` pulled. Tesseract is optional.

```powershell
git clone https://github.com/techakash32/DocuMind-Intelligent-Retrieval-System.git
cd DocuMind-Intelligent-Retrieval-System

python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

python -m documind doctor      # checks Ollama, your models, and that qwen3.5:4b reports 'vision'

$env:OLLAMA_KEEP_ALIVE = "30m" # keep models resident between calls (avoids cold-load slowdowns)
ollama run qwen3.5:4b "hi" > $null   # warm the VLM before timing-sensitive runs
```

**Index your own documents and ask questions**

```powershell
python -m documind ingest .\my_docs --vision ollama
python -m documind ask "What is the warranty on the X200?" --trace
python -m documind ask "What does the settings screenshot say the timeout is?" --attach-images
python -m documind serve       # REST API: POST /chat
```

---

## Reproducing the evaluation

First run downloads MiniLM (~90 MB) and CLIP ViT-B-32 / LAION-2B (~600 MB) from Hugging Face.

The protocol has a fixed order, and each step gates the next:

```
canary  ──►  lock-models  ──►  dev run  ──►  bench seal  ──►  ONE test run
```

Prompt or parser fixes must land **before** `bench seal`. After the seal, a second test run makes
`report build` refuse and fails CI.

```powershell
# 1. Corpus + benchmark (deterministic)
python -m documind eval make-corpus                     # 101 docs, 35 images, 200-query benchmark
python -m documind eval validate                        # every gold quote resolves to exactly one span

# 2. Canary: first contact with real models (must pass before anything else)
python -m documind canary --embedders real --vision vlm-structured --llm ollama --judge-model qwen2.5:7b --out canary

# 3. Lock model revisions (needs the models already cached; see Troubleshooting)
python -m documind lock-models

# 4. Dev run: retrieval ablations, gate calibration, tuning
python -m documind eval ablate --vision ollama
python -m documind eval calibrate-gate --vision ollama
python -m documind eval run --embedders real --with-hard --vision vlm-structured --llm ollama --split dev --limit 20 --out reports\dev_real
python -m documind eval run --embedders real --with-hard --vision vlm-structured --llm ollama --split dev --out reports\dev_real   # full, resumable

# 5. Seal, check the gate, then run the test split exactly once
python -m documind gate-check
python -m documind eval run --embedders real --with-hard --vision vlm-structured --llm ollama --split test --out reports\test_real
start reports\test_real\dashboard.html
```

**Smoke test with no models at all** — verifies the pipeline; numbers are **not** meaningful and are stamped as such:

```powershell
python -m documind eval ablate --embedder hash --clip stub --vision tesseract
python -m documind eval run   --embedder hash --clip stub --vision tesseract --llm extractive
```

---

## Components in depth

### Visual retrieval
Three channels: BM25 and dense embeddings over chunk text (image chunks contribute their document caption +
VLM caption + OCR text), and CLIP text-to-pixels similarity over image chunks. Fusion is RRF by default, with
min-max and per-channel weights available. Because every hit records which channel ranked it where, `eval`
reports **recall of each channel alone, the fused list, the oracle union, and each channel's unique
contribution — per query type**.

### Benchmark
200 queries covering: factoid, exact-ID, table lookup, multi-document arithmetic, chart-only answers,
screenshot-only answers, near-duplicate "current version" traps, genuinely ambiguous queries, and 20
unanswerable queries (half are near-misses: the product exists, the attribute doesn't).

Relevance is defined as **character spans of the parsed document**, so one label set stays valid under every
chunking strategy.

### Failure taxonomy
Each query ends in exactly one label, assigned by a decision tree that follows the pipeline:

| Stage | Labels |
|---|---|
| Retrieval | R1 – R5 |
| Vision extraction | V1 |
| Generation | G1 – G5 |
| Guardrail | A1 – A2 |

Two extra counters matter most: *answered wrongly without the evidence* (the gate should have stopped it) and
*failed safely by abstaining*. Full definitions in [`EVAL.md`](EVAL.md).

### Chunking ablation
Reports chunk recall, doc-level recall (to show what coarse metrics hide), and a **fragmentation rate**: the
share of gold evidence that no single chunk contains intact.

### Guardrail
1. **Logistic evidence gate** over embedder-independent signals — fit on the dev split, reported on the held-out test split.
2. **Model-side abstention** — the LLM is instructed to emit `INSUFFICIENT_EVIDENCE`.
3. **Post-check** — flags numbers and IDs in the answer that appear nowhere in the context (`--strict` turns that into abstention).

---

## Evaluation rigour (Phases 2–5)

| Phase | Focus | Docs |
|---|---|---|
| **2 — Validating the claims** | 80-query paraphrase-hard / visual-only / cross-modal-conflict split; Tesseract-vs-VLM ablation with a router; LLM judge + blind human sheet + Cohen's kappa; Wilson / exact-McNemar / Holm statistics; model-revision locking; results archive; CI regression gate | [PHASE2.md](PHASE2.md) |
| **3 — Pre-registration** | Frozen dev/test split; hypotheses and decision rules defined in code and sealed by hash; test-set ledger; nested-CV fusion tuning; cost-ratio guardrail operating curve; report generator that refuses to print a number it wasn't given | [PHASE3.md](PHASE3.md) |
| **4 — Run-safety & sensitivity** | Canary for first contact with real models; pre-seal power gate; seal-as-a-gate (a second test run makes `report build` refuse and fails CI); router classifier audit; query-type-out CV; lexical-overlap regression | [PHASE4.md](PHASE4.md) |
| **5 — Close the prereg** | Router adoption needs a margin, paired test and recall floor; H6 decided by its CI; baselines bound to the benchmark's SHA-256; structural citation ceiling; `documind gate-check` as the mechanical "run, don't build" gate | [PHASE5.md](PHASE5.md) |

Rehearse the whole protocol on stand-in models (asserts 35 integrity guarantees):

```powershell
python scripts/rehearse_protocol.py
```

---

## Verification status

**Verified in development** — 161 tests, including a 35-assertion protocol rehearsal, plus end-to-end runs:

- parsers (Markdown / DOCX / PDF incl. figure + caption extraction), all three chunkers, span-coverage semantics
- BM25, fusion, index save/load, gate fitting, metrics, bootstrap CIs
- **one test per taxonomy label** on a controlled index
- the Ollama client against a fake HTTP server (payload shape, image attachment, `think` retry, `<think>` stripping)
- deterministic benchmark generation; all 200 gold quotes resolve uniquely; visual answers are absent from their evidence document's text
- the complete CLI flow with offline stand-in models and real Tesseract OCR

### Real-model canary: passed

The canary was run against the real models on a Windows laptop (`qwen2.5:7b` split 58% CPU / 42% GPU):
MiniLM-L6-v2, CLIP ViT-B-32 (LAION-2B), `qwen3.5:4b` as the VLM, and `qwen2.5:7b` as the answering LLM and judge.

| Check | Result | Time (warm) |
|---|---|---|
| `text_embedder_dim` | ok, dim 384 | 0.08 s |
| `clip_unit_norm_and_dim` | ok | < 0.01 s |
| `clip_color_binding` | ok | < 0.01 s |
| `fusion_total_order` | ok | < 0.01 s |
| `vlm_json_extraction` | ok, parsed on attempt 1 | 15.3 s |
| `llm_citation_format` | ok, cited `[3]` | 18.6 s |
| `determinism_repeat` | ok, identical on repeat (temperature 0, fixed seed) | < 0.01 s |
| `report_build_smoke` | ok, 5 real traces → analysis → judge sampler → report, no placeholders | 10.8 s |
| `judge_labels` | ok, labels valid | 13.6 s |
| `stage_timing` | ok | — |
| `canary_queries_info` | 2/5 canary queries behaved as expected (informational, not a gate) | — |

The first attempt **failed `stage_timing`**: the VLM took 73.2 s on a cold load,
above the 60 s/image limit. Warming the model brought it to 15.3 s and the canary passed without loosening
any limit. This is the guard working as designed: a cold model would otherwise show up as a ~4× slowdown
across the whole dev run.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Canary fails `stage_timing` (VLM > 60 s/image) | Model not resident: cold load or CPU fallback | Run `ollama ps`, warm the model (`ollama run qwen3.5:4b "hi"`), set `$env:OLLAMA_KEEP_ALIVE = "30m"`, close other GPU users. **Don't** raise the limit to make it pass. |
| `lock-models`: "Cannot find an appropriate cached snapshot folder" | Lock runs offline and needs every model already in the Hugging Face cache | Run the canary or one `--limit 20` eval first so all models download, then re-run `lock-models` |
| Hugging Face symlink warning on Windows | Windows blocks symlinks for non-admin users | Harmless (cache uses more disk). Enable Developer Mode or set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` |
| "Unauthenticated requests to the HF Hub" | No `HF_TOKEN` set | Optional: set `HF_TOKEN` for faster downloads and higher rate limits |
| `qwen3.5:4b` prints a long "Thinking…" block | It's a reasoning model | Expected; the client strips `<think>` output and retries `think` settings automatically |

---

## Project layout

```
documind/
  ingest/      parsers.py  chunking.py  vision.py  pipeline.py
  retrieval/   bm25.py  fusion.py  retriever.py
  evaluation/  synth.py  synth_hard.py  benchmark.py  split.py  metrics.py  stats.py  taxonomy.py
               runner.py  analysis.py  ablations.py  vision_eval.py  judge.py  tuning.py  power.py
               prereg.py  prompt_seal.py  real_gate.py  router_audit.py  overlap_regression.py
               citation_structure.py  baselines.py  report.py  report_build.py  runs.py  smoke.py
  embedding.py  index.py  generation.py  guardrail.py  llm.py  pipeline.py  canary.py
  models_lock.py  determinism.py  config.py  schema.py  text.py  cli.py  api.py
tests/         161 tests across parsers, retrieval, taxonomy, stats, Ollama client and phases 3–5
bench/         frozen dev/test split, power analysis
baselines/     regression baselines, bound to the benchmark's SHA-256
results/       archived runs with provenance (offline stand-in runs only, so far)
infra/         Dockerfile, docker-compose, deploy script, S3 storage adapter
scripts/       rehearse_protocol.py  check_regression.py  check_seal.py  download_arxiv_pdfs.py
.github/workflows/ci.yml   tests + regression gate + seal check
EVAL.md  PHASE2.md  PHASE3.md  PHASE4.md  PHASE5.md
```

---

## Tech stack

**Retrieval & ML:** BM25 · sentence-transformers (MiniLM) · CLIP / open_clip · numpy
**LLM & vision:** Ollama (`qwen2.5:7b`, `qwen3.5:4b`) · Tesseract OCR
**Parsing:** PyMuPDF · python-docx · Markdown
**Serving:** FastAPI (`POST /chat`) · CLI · Docker / docker-compose · optional S3 storage
**CI:** GitHub Actions (tests, regression gate, seal check)
**Evaluation:** bootstrap CIs · Wilson intervals · exact McNemar · Holm correction · Cohen's kappa · logistic calibration

---

## License note

PyMuPDF is AGPL-3.0. Swap `parse_pdf` for a permissively licensed parser if that matters for your use.
