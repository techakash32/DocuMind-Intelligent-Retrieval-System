# DocuMind evaluation report

> **WARNING: offline stand-in models were used (hash embeddings / stub CLIP). These numbers verify that the pipeline runs; they are NOT retrieval-quality results. Do not cite them.**

- split: `all` | queries: 80 (80 answerable) | k=5
- text embedder: `hash-512` | clip: `stub-clip-512` | vision: `none` | chunking: `layout` | LLM: `retrieval-only`
- 95% bootstrap CIs in brackets

## Headline

| metric | value |
|---|---|
| Evidence hit@5 (chunk-level) | 68.8% [58-78] |
| Complete evidence@5 | 56.2% [45-67] |
| Doc-level hit@5 (coarse) | 85.0% [76-91] |
| Precision@5 | 13.8% [12-16] |
| MRR | 61.1% [51-71] |
| nDCG@5 | 58.1% [49-68] |
| False abstention (answerable) | 93.8% [86-97] |

## By query type

| type | n | hit@5 | complete@5 | doc hit@5 |
|---|---|---|---|---|
| ph_conflict | 10 | 100.0% [72-100] | 0.0% [0-28] | 100.0% [72-100] |
| ph_text | 50 | 50.0% [37-63] | 50.0% [37-63] | 76.0% [63-86] |
| ph_visual | 20 | 100.0% [84-100] | 100.0% [84-100] | 100.0% [84-100] |

## Failure taxonomy

| label | stage | count |
|---|---|---|
| R1 missed evidence | retrieval | 14 |
| R3 partial retrieval | retrieval | 10 |
| R5 ranked below cutoff | retrieval | 11 |
| V1 vision extraction miss | vision | 15 |
| A2 over-abstention | guardrail | 30 |

Answered wrongly without the evidence (gate should have stopped it): **0**; failed safely by abstaining: **45**.

## Which channel contributes? (hit@k per query type)

| type | n | bm25 alone | dense alone | clip alone | fused | oracle union | unique: bm25 / dense / clip |
|---|---|---|---|---|---|---|---|
| ph_text | 50 | 48% | 36% | 0% | 50% | 52% | 16% / 4% / 0% |
| ALL | 80 | 68% | 60% | 22% | 69% | 70% | 10% / 2% / 0% |
| ph_visual | 20 | 100% | 100% | 90% | 100% | 100% | 0% / 0% / 0% |
| ph_conflict | 10 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |

## Cross-modal conflicts (text and chart disagree; the document says the chart is authoritative)

n=10 | image ranked above text: 10 | text above image: 0 | only one retrieved: 0
answer followed image: 0 | followed text: 0 | mixed: 0 | neither: 0 | abstained: 10
