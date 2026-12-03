# DocuMind v2: Visual RAG with Systematic Failure Analysis

A multimodal retrieval-augmented generation system that ingests documents, screenshots and images, retrieves
text **and** visual evidence, answers with verifiable citations, abstains when evidence is insufficient, and
**tells you where the pipeline breaks**.

The point of the project is the last clause. Most RAG repos stop at "it answers questions". This one treats
evaluation as a first-class feature: a 200-query adversarial benchmark, chunker-independent relevance labels,
a 15-label failure taxonomy, ablations with confidence intervals, and a dashboard.

```
 PDF / DOCX / MD / PNG ──► layout-preserving parsers ──► blocks (heading, table, paragraph, image)
                                   │
        images ──► VLM caption + OCR (qwen3.5:4b via Ollama, or Tesseract)
                                   │
                  chunking: fixed | semantic | layout-aware     (+ one chunk per image)
                                   │
     ┌─────────────────────────────┼────────────────────────────┐
   BM25 (text, captions, OCR)   dense text embeddings       CLIP (text -> raw image pixels)
     └───────────── fusion: RRF / min-max, per-hit channel attribution ─────────────┘
                                   │
          evidence gate (calibrated) ──abstain──►  "insufficient evidence"
                                   │
              LLM (qwen2.5:7b) answers with [n] citations ──► post-check (unsupported values, dangling cites)
```

## What changed from v1

| v1 (DocuMind) | v2 |
|---|---|
| Text only; parsers flattened everything to a string | Typed blocks; tables/headings/figures preserved; scanned pages rendered for the VLM |
| Elasticsearch + Docker required | In-process index (numpy + BM25); runs on a Windows laptop; ablations rebuild in seconds |
| One chunker | `fixed`, `semantic`, `layout` compared head-to-head |
| Answer "sources" = whatever was retrieved | Real citations: `[n]` markers parsed and verified against the context |
| "No results" abstention that never fired (kNN always returns something) | Calibrated evidence gate + model-side abstention + post-hoc support check |
| Recall@k at document level | Chunk-level, span-based relevance (plus doc-level for contrast), CIs |
| LangChain (deprecated `ChatOllama`) | Direct Ollama HTTP client; `num_ctx` set explicitly (Ollama silently truncates at its default) |
| `requires-python >=3.14`, `.env.example` referenced but missing | `>=3.10`, `.env.example` included |

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

python -m documind doctor      # checks Ollama, your models, and that qwen3.5:4b reports 'vision'
```

**Index your own documents and ask questions**

```powershell
python -m documind ingest .\my_docs --vision ollama
python -m documind ask "What is the warranty on the X200?" --trace
python -m documind ask "What does the settings screenshot say the timeout is?" --attach-images
python -m documind serve       # POST /chat
```

**Reproduce the evaluation** (first run downloads MiniLM ~90 MB and CLIP ~600 MB from Hugging Face)

```powershell
python -m documind eval make-corpus                     # deterministic corpus + 200-query benchmark
python -m documind eval validate                        # every gold quote resolves to exactly one span
python -m documind eval ablate --vision ollama          # chunking + fusion ablations (retrieval-only, no LLM)
python -m documind eval calibrate-gate --vision ollama  # fit abstention gate on dev split
python -m documind eval run --vision ollama --llm ollama --split test --limit 20   # smoke test first
python -m documind eval run --vision ollama --llm ollama --split test               # full run (resumable)
start reports\run1\dashboard.html
```

Smoke test with no models at all (verifies the pipeline; numbers are **not** meaningful and are stamped as such):

```powershell
python -m documind eval ablate --embedder hash --clip stub --vision tesseract
python -m documind eval run   --embedder hash --clip stub --vision tesseract --llm extractive
```

## Phase 2: validating the claims

See **PHASE2.md** for the run order, what was measured offline, hypotheses recorded in advance, and what still needs real models. New in this phase: a paraphrase-hard / visual-only / cross-modal-conflict split (80 queries, overlap rule enforced in code), a Tesseract-vs-VLM ablation (`eval vision-ablate`) with a router, an LLM judge with a blind human sheet and Cohen's kappa, Wilson / exact-McNemar / Holm statistics throughout, model-revision locking, a results archive, and a CI regression gate.

## Phase 3: pre-registration

See **PHASE3.md**. A frozen dev/test split, hypotheses with decision rules defined once in code and sealed by hash, a test-set ledger, nested-CV fusion tuning with a pre-registered router rule, a cost-ratio guardrail operating curve, and a report generator that refuses to print a number it was not given. `python scripts/rehearse_protocol.py` rehearses the whole protocol on stand-in models and asserts 16 integrity guarantees.

## Phase 4: run-safety and benchmark sensitivity

See **PHASE4.md**. A canary for first contact with real models, a pre-seal power gate (every hypothesis, including H5/H5'/H6), seal-as-a-gate (git blob + sealed sentences; a second test run makes `report build` refuse and fails CI), a router classifier audit with lexicon ablation, query-type-out CV, a lexical-overlap regression, a paired stand-in-vs-real delta, and a pitch that is always generated and never hand-written. The rehearsal asserts 35 guarantees.

## Phase 5: close the prereg, then stop building

See **PHASE5.md**. Router adoption now needs a margin, a paired test and a recall floor (H2b can be UNTESTABLE); H6 is decided by its confidence interval; baselines are bound to the benchmark's SHA-256; a structural citation ceiling and an answer-side chunking harness were added; `documind gate-check` is the mechanical "run, don't build" gate for the one test pass.

## Components

**Visual retrieval.** Three channels: BM25 and dense embeddings over chunk text (image chunks contribute their
document caption + VLM caption + OCR text), and CLIP text-to-pixels similarity over image chunks. Fusion is RRF
by default, with min-max and per-channel weights available. Every hit records which channel ranked it where, so
`eval` reports **recall of each channel alone, of the fused list, the oracle union, and each channel's unique
contribution, per query type**.

**Benchmark.** 200 queries: factoid, exact-ID, table lookup, multi-document arithmetic, chart-only answers,
screenshot-only answers, near-duplicate "current version" traps, genuinely ambiguous queries, and 20
unanswerable queries (half are near-misses: the product exists, the attribute doesn't). Relevance is defined as
*character spans of the parsed document*, so one label set is valid under every chunking strategy.

**Failure taxonomy.** Each query ends in exactly one label, assigned by a decision tree that follows the
pipeline: retrieval (R1-R5), vision extraction (V1), generation (G1-G5), guardrail (A1-A2). Two extra counters
matter: *answered wrongly without the evidence* (the gate should have stopped it) and *failed safely by
abstaining*. See `EVAL.md`.

**Chunking ablation.** Reports chunk recall, doc-level recall (to show what coarse metrics hide), and a
**fragmentation rate**: the share of gold evidence that no single chunk contains intact.

**Guardrail.** (1) logistic evidence gate over embedder-independent signals, fit on the dev split and reported on
the held-out test split; (2) the LLM is instructed to emit `INSUFFICIENT_EVIDENCE`; (3) post-check flags numbers
and IDs in the answer that appear nowhere in the context (`--strict` turns that into abstention).

## What has and hasn't been verified

Verified in development (139 tests incl. a 35-assertion protocol rehearsal, plus end-to-end runs):
- parsers (markdown/docx/PDF incl. figure+caption extraction), all three chunkers, span coverage semantics;
- BM25, fusion, index save/load, gate fitting, metrics, bootstrap CIs;
- **one test per taxonomy label** on a controlled index;
- the Ollama client against a fake HTTP server (payload shape, image attachment, `think` retry, `<think>` stripping);
- benchmark generation is deterministic; all 200 gold quotes resolve uniquely; visual answers are absent from their evidence document's text;
- the complete CLI flow with offline stand-in models and real Tesseract OCR.

**Not verified here:** anything involving real sentence-transformers / CLIP / open_clip weights, a live Ollama server, or the LLM judge on real output
(the build environment could not download models or run Ollama). Those code paths follow the libraries'
documented APIs, but run `doctor` and a `--limit 20` run first. **No real-model result numbers are claimed
anywhere in this repository**; `docs/sample_smoke_report/` was produced with stand-in models and says so in a banner.

## Layout

```
documind/
  ingest/      parsers.py  chunking.py  vision.py  pipeline.py
  retrieval/   bm25.py  fusion.py  retriever.py
  evaluation/  synth.py benchmark.py metrics.py taxonomy.py runner.py analysis.py ablations.py report.py
  embedding.py index.py generation.py guardrail.py llm.py pipeline.py cli.py api.py
tests/  infra/  scripts/download_arxiv_pdfs.py  EVAL.md
```

Licence note: PyMuPDF is AGPL-3.0. Swap `parse_pdf` for a permissive parser if that matters for your use.
