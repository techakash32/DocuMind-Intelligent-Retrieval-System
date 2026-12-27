<div align="center">

<img src="docs/images/banner.png" alt="DocuMind-Intelligent-Retrieval-System: open-source, fully local multimodal RAG with citations, abstention and failure analysis" width="100%">

# DocuMind-Intelligent-Retrieval-System

**An open-source, fully local multimodal RAG system that reads charts and screenshots, cites its sources, says "I don't know" when it should, and tells you exactly where it breaks.**

[![Stars](https://img.shields.io/github/stars/techakash32/DocuMind-Intelligent-Retrieval-System?style=for-the-badge&logo=github&color=yellow)](https://github.com/techakash32/DocuMind-Intelligent-Retrieval-System/stargazers)
![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-black?style=for-the-badge)
![Tests](https://img.shields.io/badge/tests-161%20passing-brightgreen?style=for-the-badge)
![Test run](https://img.shields.io/badge/test%20run-sealed%2C%20run%20once-blue?style=for-the-badge)
![Cloud APIs](https://img.shields.io/badge/cloud%20APIs-0-success?style=for-the-badge)

[Results](#-results-sealed-single-held-out-test-run) ·
[How it works](#-how-it-works) ·
[Algorithms](#-the-algorithms) ·
[Quick start](#-quick-start-windows-powershell) ·
[FAQ](#-faq) ·
[Cite](#-cite-this-project)

</div>

---

## What is DocuMind?

**DocuMind (Intelligent Retrieval System) is an open-source retrieval-augmented generation (RAG) system for documents that contain more than text.**
It ingests PDFs, Word files, Markdown, screenshots and charts; retrieves evidence with three channels (BM25 keyword search, dense embeddings, and CLIP text-to-image search); answers with `[n]` citations that are verified against the retrieved context; **refuses to answer when the evidence is weak**; and labels every failure with one of 15 root causes (retrieval, vision, generation or guardrail).
It runs **entirely on your own machine** with [Ollama](https://ollama.com), with no cloud APIs, Docker or Elasticsearch.

> **Why it exists:** most RAG demos stop at "it answers questions." DocuMind treats *evaluation as the product*: a frozen benchmark, pre-registered hypotheses, confidence intervals, and a failure taxonomy that shows what to fix next.

### Why DocuMind is different

| | Typical RAG demo | **DocuMind** |
|---|---|---|
| Inputs | Text only | PDF, DOCX, Markdown **+ charts, forms, screenshots** |
| Retrieval | One vector search | **BM25 + dense + CLIP**, fused, with per-hit channel attribution |
| Hallucination control | "Please don't make things up" in the prompt | **Calibrated evidence gate + model abstention + post-check** |
| Citations | Whatever was retrieved | **`[n]` markers parsed and verified** against the context |
| When it's wrong | You don't know why | **One of 15 labelled root causes**, per query |
| Claims | "Works great!" | **Sealed test split, run once, with 95% CIs** and failed hypotheses reported |
| Runs on | A cloud API key | **A Windows laptop**, fully offline after model download |

---

## 🖥️ Web UI

A React (Vite) frontend lives in [`frontend/`](frontend): a product landing page at `/` and a workspace at `/app` (Overview, Documents, DocuMind AI chat, Settings). The chat page calls the FastAPI `POST /chat` endpoint and shows the answer, its `[n]` citations, abstentions and warnings. If the backend is unreachable it falls back to a clearly labelled demo answer.

```bash
# terminal 1: backend (after `documind ingest <folder>`)
documind serve                      # http://127.0.0.1:8000

# terminal 2: frontend
cd frontend
npm install
npm run dev                         # http://localhost:5173  (proxies /api -> :8000)
```

**Upload from the UI.** The Documents page has a drag-and-drop upload (PDF, DOCX, Markdown, images; 25 MB each by default). Files are saved to `data/uploads`, the whole folder is re-indexed in the background, and DocuMind AI answers from it as soon as the job finishes. You can remove files from the same page. The API behind it: `POST /upload`, `GET /documents`, `DELETE /documents/{name}`.

- Uploading **replaces** the current index with the uploaded library, including one built earlier with `documind ingest <folder>`; the UI warns when that would happen.
- Settings (env vars): `DOCUMIND_UPLOAD_DIR` (default `data/uploads`), `DOCUMIND_MAX_UPLOAD_MB` (25), `DOCUMIND_UPLOAD_VISION` (`auto` | `both` | `ollama` | `tesseract` | `none`; `both` runs the vision model and OCR together for the best accuracy on photos, scans and charts, `TESSERACT_CMD` / `TESSERACT_LANG=eng+hin` configure OCR; default `auto`: an installed Ollama vision model first, then Tesseract OCR, otherwise images and scans yield no text and the UI warns you), `DOCUMIND_UPLOAD_CLIP` (default `clip`).
- Greetings and small talk ("hi", "thanks", "what can you do") get a friendly reply without retrieval. Real questions are always answered from your documents.
- If you serve this API on a network, set `API_KEY` so only you can upload.

For a separately hosted frontend, build with `VITE_API_URL=https://your-backend npm run build` and start the backend with `DOCUMIND_CORS_ORIGINS=https://your-frontend`. If the server sets `API_KEY`, enter it under Settings in the UI.

## 📊 Results (sealed, single held-out test run)

The evaluation was **pre-registered and sealed (2026-12-04 08:45 UTC) before the test split was touched**, and the test split was run **exactly once** ([`bench/test_runs.jsonl`](bench/test_runs.jsonl)). Full verdicts, provenance and cost: [PORTFOLIO.md](PORTFOLIO.md). The corpus and queries are synthetic and written by the same author.

<p align="center"><img src="docs/images/results-headline.png" alt="DocuMind sealed test results: 100% evidence hit@5, 96.7% complete evidence, 93.9% citation correctness, 69.2% answer accuracy, 8 of 8 unanswerable queries abstained" width="85%"></p>

| Metric (128 test queries: 120 answerable, 8 unanswerable) | Result (95% CI) |
|---|---|
| Evidence hit@5 | **100%** [97-100] |
| Complete evidence@5 | **96.7%** [92-99] |
| Citation correctness | **93.9%** [88-97] |
| Answer accuracy (rule-based grader) | **69.2%** [60-77] |
| Abstained on unanswerable | **8 / 8** [68-100] |
| False abstention on answerable | **5.0%** [2-10] |

**The honest reading:** retrieval is excellent, answer generation is the bottleneck. 28 of the 43 non-OK test queries are *wrong answers with the right evidence already retrieved*. That is exactly the kind of finding the failure taxonomy exists to surface.

### Live evaluation dashboard

Every run produces an interactive HTML dashboard. This is the real one from the sealed test run:

<p align="center"><img src="docs/images/dashboard-top.png" alt="DocuMind evaluation dashboard showing metric cards, failure taxonomy bars and a failures-by-query-type heatmap" width="90%"></p>

### Pre-registered hypotheses (decided by confidence interval, not by vibes)

| Hypothesis | Verdict | Key number (dev split) |
|---|---|---|
| H1: Dense retrieval beats BM25 on paraphrase-hard queries | ✅ **PASS** | +38.1 pts [21.4, 54.8], n=42 |
| H2: Uniform RRF fusion beats the best single channel | ❌ **FAIL** | -9.5 pts [-21.4, 0.0], n=42 |
| H2b: Plain RRF underperforms CLIP alone on pixel-only queries | ✅ **PASS** | +87.5 pts [75.0, 100.0], n=24 |
| H3: A VLM binds chart labels to values far better than OCR | ✅ **PASS** | 100% vs 0% on charts, n=27 |
| H4: The VLM's gain is worth its latency | ✅ **PASS** | +66 pts at 35x latency (17.1 s vs 0.49 s) |
| H5p: The evidence gate separates answerable from unanswerable | ✅ **PASS** | AUC 0.84 [0.68, 0.95] |
| H6: The LLM judge is trustworthy | ⚠️ **INCONCLUSIVE** | quadratic kappa 0.47 [0.26, 0.67] |

Two of the hypotheses did not pass, and they are reported as such. That is the point of pre-registration.

<table>
<tr>
<td width="50%"><img src="docs/images/result-dense-vs-bm25.png" alt="Dense retrieval reaches 98% hit@5 versus 60% for BM25 on paraphrase-hard queries"></td>
<td width="50%"><img src="docs/images/result-vision-vs-ocr.png" alt="A structured vision-language model binds 100% of chart labels to values while Tesseract OCR binds 0%"></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/result-chunking.png" alt="Layout-aware chunking raises complete-evidence@5 from 67% to 88% versus fixed-size chunks"></td>
<td width="50%"><img src="docs/images/result-failure-taxonomy.png" alt="Failure taxonomy of 128 test queries with zero answered wrongly without evidence"></td>
</tr>
</table>

- **Vision:** a structured VLM extractor (qwen3.5:4b) preserves label-value binding on **100%** of chart, form and screenshot queries versus **34%** for Tesseract OCR (dev, n=53, exact McNemar p<0.0001).
- **Chunking:** layout-aware chunking keeps all evidence intact, while small fixed-size chunks split 20% of it (complete-evidence@5: 88% vs 67%, 260 queries, p<0.001).
- **Grader validity:** on 60 rows graded by hand, the rule-based grader agrees with the human at quadratic-weighted kappa **0.93** [0.82, 0.99]. The LLM judge (qwen2.5:7b) reached 0.47 [0.26, 0.67], inconclusive against the pre-registered 0.6 bar, so **it is not used for headline numbers**. It over-credits answers that are only a citation marker.
- **What failed:** uniform RRF did not beat the best single channel (H2), because text channels outvote the one visual channel. That finding is why the shipped retriever uses **weighted min-max fusion** (dense weight 2), chosen by nested cross-validation.
- **Known weaknesses:** table lookup is the weakest query type (12.5%, n=8); several query types have only 4-10 test queries, so their intervals are wide; the 7B answerer is slow on a laptop (about 102 s per query on average).

---

## 🧠 How it works

<p align="center"><img src="docs/images/architecture.svg" alt="DocuMind architecture: parsers and vision extraction feed chunking, then BM25, dense and CLIP retrieval are fused, passed through an evidence gate, answered by the LLM with citations and post-checked" width="100%"></p>

### One query, end to end

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant R as Retriever (BM25 + Dense + CLIP)
    participant F as Fusion
    participant G as Evidence gate
    participant L as LLM (qwen2.5:7b)
    participant P as Post-check
    U->>R: question
    R->>F: ranked lists from 3 channels
    F->>G: top-k fused chunks + channel attribution
    alt evidence too weak
        G-->>U: "Insufficient evidence" (abstain)
    else evidence sufficient
        G->>L: grounded prompt with numbered passages
        L->>P: answer with [n] citations
        P-->>U: answer + verified citations (or flagged / abstained)
    end
```

### The three guardrail layers

```mermaid
flowchart LR
    A[Retrieved evidence] --> B{"Layer 1<br/>Calibrated logistic<br/>evidence gate"}
    B -- "p(answerable) low" --> X[Abstain]
    B -- "p high" --> C[LLM generates answer]
    C --> D{"Layer 2<br/>Model-side abstention<br/>INSUFFICIENT_EVIDENCE"}
    D -- "model refuses" --> X
    D -- "answers" --> E{"Layer 3<br/>Post-check"}
    E -- "dangling citation or<br/>unsupported number/ID" --> Y[Flag, or abstain with --strict]
    E -- "all supported" --> Z[Verified answer]
```

---

## 🧮 The algorithms

<details open>
<summary><b>1. BM25 keyword retrieval</b></summary>

For a query term *q* in chunk *d* (parameters `k1 = 1.5`, `b = 0.75`):

```
score(d, q) = IDF(q) × tf(q, d) × (k1 + 1) / ( tf(q, d) + k1 × (1 − b + b × |d| / avgdl) )
```

BM25 runs over chunk text, VLM captions, and OCR text, so exact IDs and error codes (`ERR-4476`) are found reliably.
</details>

<details open>
<summary><b>2. Dense retrieval and CLIP text-to-image</b></summary>

- **Dense:** `all-MiniLM-L6-v2` embeds chunks and queries (384 dimensions); similarity is the cosine of unit vectors.
- **CLIP:** `ViT-B-32 / LAION-2B` embeds the **raw image pixels** and the query text into one space, so a query like *"which bar is tallest in the revenue chart?"* can match an image even when no text describes it.
- Dense beat BM25 on paraphrase-hard queries by **+38.1 points** (H1); CLIP alone beat plain RRF by **+87.5 points** on pixel-only queries (H2b).
</details>

<details open>
<summary><b>3. Fusion: Reciprocal Rank Fusion and weighted min-max</b></summary>

```
RRF(d)    = Σ over channels c   w_c / ( 60 + rank_c(d) )
MinMax(d) = Σ over channels c   w_c × ( s_c(d) − min_c ) / ( max_c − min_c )
```

Every hit records **which channel ranked it where**, so the evaluation reports each channel's recall alone, the fused recall, the oracle union, and each channel's *unique* contribution per query type.
Plain RRF failed pre-registered hypothesis H2 (text channels outvote the visual channel), so the shipped configuration is **min-max fusion with weights `bm25=1, dense=2, clip=1`**, selected by nested cross-validation.
</details>

<details>
<summary><b>4. Layout-aware chunking and span-based relevance</b></summary>

Parsers emit **typed blocks** (heading, table, paragraph, image). The layout chunker splits on block boundaries, keeps tables whole (or repeats the heading path), and gives every image its own chunk.

Gold relevance is defined as **character spans of the parsed document**, not chunk IDs, so one label set is valid under every chunking strategy:

- **hit@k:** at least one gold span is covered by a top-k chunk
- **complete evidence@k:** *all* gold spans are covered
- **fragmentation rate:** share of gold evidence that no single chunk contains intact (20% for small fixed chunks, 0% for layout-aware)
</details>

<details>
<summary><b>5. Calibrated evidence gate</b></summary>

A logistic regression over embedder-independent signals (idf-weighted query-term coverage, top-1 dense and CLIP similarity, and channel agreement):

```
p(answerable) = σ( w · features + b )        abstain if p < threshold
```

The threshold is chosen from a **cost ratio** (a hallucination is weighted 3× worse than an unnecessary abstention), fit on the dev split and reported on the held-out test split. It separates answerable from unanswerable queries with **AUC 0.84 [0.68, 0.95]** (H5p).
</details>

<details>
<summary><b>6. Statistics used to make claims</b></summary>

Bootstrap and Wilson confidence intervals, exact McNemar test for paired comparisons, Holm correction for multiple hypotheses, quadratic-weighted Cohen's kappa for grader agreement, and nested cross-validation for tuning. Hypotheses and decision rules are defined once in code and **sealed by hash** before the test split is run.
</details>

---

## ✨ Features

| Capability | What it does |
|---|---|
| **Multimodal ingestion** | PDF, DOCX, Markdown and images parsed into typed blocks; tables, headings and figures preserved |
| **Structured vision extraction** | A local VLM turns charts, forms and screenshots into label-bound values, with Tesseract as a fast fallback |
| **Three-channel hybrid retrieval** | BM25 + dense + CLIP text-to-image, fused with RRF or weighted min-max |
| **Channel attribution** | See which channel found (or missed) each piece of evidence |
| **Verifiable citations** | `[n]` markers are parsed and checked against the retrieved context |
| **Three-layer guardrail** | Gate, model abstention, and post-check for unsupported numbers/IDs |
| **15-label failure taxonomy** | Every query ends in exactly one root cause: retrieval, vision, generation or guardrail |
| **Pre-registered evaluation** | Frozen split, sealed hypotheses, one test run, CI regression gate |
| **Fully local** | Ollama + numpy index; ablations rebuild in seconds on a laptop |
| **REST API + CLI** | `documind ask`, `documind ingest`, and a FastAPI `POST /chat` endpoint |

---

## 🚀 Quick start (Windows PowerShell)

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

<details>
<summary><b>Reproduce the sealed evaluation</b></summary>

First run downloads MiniLM (~90 MB) and CLIP ViT-B-32 / LAION-2B (~600 MB) from Hugging Face. The protocol has a fixed order, and each step gates the next:

```
canary  ──►  lock-models  ──►  dev run  ──►  bench seal  ──►  ONE test run
```

```powershell
python -m documind eval make-corpus                     # deterministic synthetic corpus + benchmark
python -m documind eval validate                        # every gold quote resolves to exactly one span
python -m documind canary --embedders real --vision vlm-structured --llm ollama --judge-model qwen2.5:7b --out canary
python -m documind lock-models                          # pin model revisions (models must be cached)
python -m documind eval ablate --vision ollama
python -m documind eval calibrate-gate --vision ollama
python -m documind eval run --embedders real --with-hard --vision vlm-structured --llm ollama --split dev --out reports\dev_real
python -m documind gate-check
python -m documind eval run --embedders real --with-hard --vision vlm-structured --llm ollama --split test --out reports\test_real
start reports\test_real\dashboard.html
```

**Smoke test with no models at all** (verifies the pipeline; numbers are stamped as not meaningful):

```powershell
python -m documind eval ablate --embedder hash --clip stub --vision tesseract
python -m documind eval run   --embedder hash --clip stub --vision tesseract --llm extractive
```
</details>

---

## ❓ FAQ

**What is DocuMind?**
An open-source, fully local multimodal RAG system. It answers questions over documents *and* images, cites its sources, abstains when evidence is weak, and labels every failure with a root cause.

**How does DocuMind reduce hallucinations?**
With three layers: a calibrated evidence gate before generation, an instruction for the model to emit `INSUFFICIENT_EVIDENCE`, and a post-check that flags citations that do not exist and numbers or IDs that appear nowhere in the retrieved context. On the sealed test run it abstained on 8 of 8 unanswerable queries and answered 0 queries wrongly without supporting evidence.

**Can DocuMind read charts, screenshots and scanned forms?**
Yes. A structured vision-language model (qwen3.5:4b) extracts label-bound values, binding 100% of labels to values on charts, forms and screenshots versus 34% for Tesseract OCR. CLIP additionally lets text queries retrieve raw image pixels.

**Does it work offline and without paid APIs?**
Yes. After the one-time model download, everything runs locally through Ollama, with no API keys, no cloud services, no Docker and no Elasticsearch.

**What models does it use?**
`qwen2.5:7b` for answering and judging, `qwen3.5:4b` for vision extraction, `all-MiniLM-L6-v2` for dense text embeddings, and `CLIP ViT-B-32 (LAION-2B)` for image retrieval. Model revisions are pinned in [`models.lock.json`](models.lock.json).

**How is it better than a basic vector-search RAG?**
It uses three retrieval channels instead of one, verifies citations, refuses weak-evidence questions, and ships an evaluation harness that tells you *why* an answer failed. Where it is *not* better yet: answer generation is the bottleneck at 69.2% accuracy, and a 7B model on a laptop is slow.

**Is the benchmark real-world data?**
No. The corpus and queries are synthetic and written by the same author, so the results show how the pipeline behaves under controlled conditions, not general real-world accuracy. Treat the numbers as evidence about the *method*, and run your own documents through it.

**What is the failure taxonomy?**
A decision tree that assigns every query exactly one label, following the pipeline: retrieval (R1-R5), vision extraction (V1), generation (G1-G5), guardrail (A1-A2). See [`EVAL.md`](EVAL.md).

**Can I use it on my own documents?**
Yes: `python -m documind ingest .\my_docs`, then `python -m documind ask "..."`.

---

## 🧪 What went wrong along the way

Real engineering notes from building this, because the failures are the useful part:

- **Cold-start VLM:** the first canary failed its timing check because the vision model took **73.2 s** on a cold load (limit 60 s). Warming the model brought it to **15.3 s** and the canary passed **without loosening the limit**.
- **Fusion hurt:** in an early 20-query dev run, BM25 and dense each found the right chunk every time, but the fused list only 55%. Pre-registered hypothesis H2 then **failed** on the larger dev set, which is why the shipped retriever uses weighted min-max fusion instead of uniform RRF.
- **Wrong model locked:** `lock-models` kept failing because it tried to pin a CLIP model the real runs never download; it now pins the actual open_clip LAION weights.
- **LLM judge not trusted:** kappa 0.47 failed to clear the pre-registered 0.6 bar, so headline accuracy comes from a rule-based grader validated against human grades (kappa 0.93).

---

## 🗺️ Roadmap

- [ ] Raise answer accuracy (currently 69.2%): better answer prompts, a stronger answerer model, answer-side chunk ordering
- [ ] Re-test table lookup (weakest type, n=8) with a larger query set
- [ ] A real-world (non-synthetic) evaluation corpus
- [ ] Faster inference path for CPU-only laptops
- [ ] Web UI for upload, ask and citation inspection

Ideas and pull requests are welcome; see below.

## 🤝 Contributing

1. Fork the repo and create a branch.
2. Run `python -m pytest -q` (161 tests should pass).
3. If you change retrieval or prompts, run the dev evaluation and include the dashboard in your pull request. The sealed test split is read-only.

## ⭐ Support

If DocuMind helped you or taught you something about evaluating RAG honestly, **a star on GitHub helps other people find it.**

## 📚 Cite this project

```bibtex
@software{nagar_documind_2026,
  author  = {Nagar, Akash},
  title   = {DocuMind-Intelligent-Retrieval-System: Multimodal RAG with Systematic Failure Analysis},
  year    = {2026},
  url     = {https://github.com/techakash32/DocuMind-Intelligent-Retrieval-System}
}
```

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

**Verified in development:** 161 tests, including a 35-assertion protocol rehearsal, plus end-to-end runs on real models:

- parsers (Markdown / DOCX / PDF incl. figure + caption extraction), all three chunkers, span-coverage semantics
- BM25, fusion, index save/load, gate fitting, metrics, bootstrap CIs
- **one test per taxonomy label** on a controlled index
- the Ollama client against a fake HTTP server (payload shape, image attachment, `think` retry, `<think>` stripping)
- deterministic benchmark generation; every gold quote resolves uniquely
- a real-model canary and the sealed single-pass test run

Results from stand-in models (`docs/sample_smoke_report/`, `results/measured_offline/`) are labelled as such and are not retrieval-quality claims.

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

<sub>**Keywords:** multimodal RAG, retrieval-augmented generation, hybrid search, BM25, dense retrieval, CLIP, reciprocal rank fusion, vision-language model, chart understanding, document question answering, hallucination guardrail, abstention, citation verification, RAG evaluation, failure analysis, local LLM, Ollama, Qwen, open source.</sub>
