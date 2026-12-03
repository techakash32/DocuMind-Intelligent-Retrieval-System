# DocuMind evaluation report

> **WARNING: offline stand-in models were used (hash embeddings / stub CLIP). These numbers verify that the pipeline runs; they are NOT retrieval-quality results. Do not cite them.**

- split: `all` | queries: 200 (180 answerable) | k=5
- text embedder: `hash-512` | clip: `stub-clip-512` | vision: `none` | chunking: `layout` | LLM: `retrieval-only`
- 95% bootstrap CIs in brackets

## Headline

| metric | value |
|---|---|
| Evidence hit@5 (chunk-level) | 98.3% [95-99] |
| Complete evidence@5 | 95.6% [91-98] |
| Doc-level hit@5 (coarse) | 99.4% [97-100] |
| Precision@5 | 23.6% [22-25] |
| MRR | 88.7% [85-92] |
| nDCG@5 | 89.9% [87-93] |
| Abstained on unanswerable | 70.0% [48-85] |
| False abstention (answerable) | 11.1% [7-17] |

## By query type

| type | n | hit@5 | complete@5 | doc hit@5 |
|---|---|---|---|---|
| adversarial_version | 15 | 86.7% [62-96] | 86.7% [62-96] | 93.3% [70-99] |
| ambiguous | 15 | 100.0% [80-100] | 86.7% [62-96] | 100.0% [80-100] |
| exact_id | 20 | 100.0% [84-100] | 100.0% [84-100] | 100.0% [84-100] |
| factoid_text | 40 | 97.5% [87-100] | 97.5% [87-100] | 100.0% [91-100] |
| multi_doc | 25 | 100.0% [87-100] | 88.0% [70-96] | 100.0% [87-100] |
| table_lookup | 20 | 100.0% [84-100] | 100.0% [84-100] | 100.0% [84-100] |
| unanswerable | 20 | - | - | - |
| visual_chart | 25 | 100.0% [87-100] | 100.0% [87-100] | 100.0% [87-100] |
| visual_screenshot | 20 | 100.0% [84-100] | 100.0% [84-100] | 100.0% [84-100] |

## Failure taxonomy

| label | stage | count |
|---|---|---|
| ok | ok | 110 |
| correct abstention | ok | 14 |
| R3 partial retrieval | retrieval | 5 |
| R5 ranked below cutoff | retrieval | 3 |
| V1 vision extraction miss | vision | 45 |
| A1 unsupported answer (should abstain) | guardrail | 6 |
| A2 over-abstention | guardrail | 17 |

Answered wrongly without the evidence (gate should have stopped it): **0**; failed safely by abstaining: **3**.

## Which channel contributes? (hit@k per query type)

| type | n | bm25 alone | dense alone | clip alone | fused | oracle union | unique: bm25 / dense / clip |
|---|---|---|---|---|---|---|---|
| table_lookup | 20 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| ALL | 180 | 100% | 96% | 19% | 98% | 100% | 4% / 0% / 0% |
| multi_doc | 25 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| ambiguous | 15 | 100% | 87% | 0% | 100% | 100% | 13% / 0% / 0% |
| adversarial_version | 15 | 100% | 87% | 0% | 87% | 100% | 13% / 0% / 0% |
| factoid_text | 40 | 100% | 92% | 0% | 98% | 100% | 8% / 0% / 0% |
| exact_id | 20 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| visual_chart | 25 | 100% | 100% | 60% | 100% | 100% | 0% / 0% / 0% |
| visual_screenshot | 20 | 100% | 100% | 100% | 100% | 100% | 0% / 0% / 0% |
