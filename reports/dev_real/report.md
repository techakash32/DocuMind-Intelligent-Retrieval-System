# DocuMind evaluation report

- split: `dev` | queries: 20 (20 answerable) | k=5
- text embedder: `all-MiniLM-L6-v2` | clip: `open_clip:ViT-B-32:laion2b_s34b_b79k` | vision: `ollama:qwen3.5:4b:structured` | chunking: `layout` | LLM: `qwen2.5:7b`
- 95% bootstrap CIs in brackets

## Headline

| metric | value |
|---|---|
| Evidence hit@5 (chunk-level) | 55.0% [34-74] |
| Complete evidence@5 | 55.0% [34-74] |
| Doc-level hit@5 (coarse) | 55.0% [34-74] |
| Precision@5 | 15.0% [8-22] |
| MRR | 51.0% [30-71] |
| nDCG@5 | 51.1% [29-71] |
| Answer accuracy | 20.0% [8-42] |
| Citation correctness | 100.0% [65-100] |
| False abstention (answerable) | 65.0% [43-82] |

## By query type

| type | n | hit@5 | complete@5 | doc hit@5 | answer acc | cite ok |
|---|---|---|---|---|---|---|
| multi_doc | 8 | 50.0% [22-78] | 50.0% [22-78] | 50.0% [22-78] | 25.0% [7-59] | 100.0% [34-100] |
| table_lookup | 12 | 58.3% [32-81] | 58.3% [32-81] | 58.3% [32-81] | 16.7% [5-45] | 100.0% [57-100] |

## Failure taxonomy

| label | stage | count |
|---|---|---|
| ok | ok | 4 |
| R5 ranked below cutoff | retrieval | 9 |
| G2 wrong answer | generation | 3 |
| A2 over-abstention | guardrail | 4 |

Answered wrongly without the evidence (gate should have stopped it): **0**; failed safely by abstaining: **9**.

## Which channel contributes? (hit@k per query type)

| type | n | bm25 alone | dense alone | clip alone | fused | oracle union | unique: bm25 / dense / clip |
|---|---|---|---|---|---|---|---|
| table_lookup | 12 | 100% | 100% | 0% | 58% | 100% | 0% / 0% / 0% |
| ALL | 20 | 100% | 100% | 0% | 55% | 100% | 0% / 0% / 0% |
| multi_doc | 8 | 100% | 100% | 0% | 50% | 100% | 0% / 0% / 0% |
