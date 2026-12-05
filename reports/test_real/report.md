# DocuMind evaluation report

- split: `test` | queries: 128 (120 answerable) | k=5
- text embedder: `all-MiniLM-L6-v2` | clip: `open_clip:ViT-B-32:laion2b_s34b_b79k` | vision: `ollama:qwen3.5:4b:structured` | chunking: `layout` | LLM: `qwen2.5:7b`
- 95% bootstrap CIs in brackets

## Headline

| metric | value |
|---|---|
| Evidence hit@5 (chunk-level) | 100.0% [97-100] |
| Complete evidence@5 | 96.7% [92-99] |
| Doc-level hit@5 (coarse) | 100.0% [97-100] |
| Precision@5 | 22.7% [22-24] |
| MRR | 91.0% [87-95] |
| nDCG@5 | 91.9% [89-95] |
| Answer accuracy | 69.2% [60-77] |
| Citation correctness | 93.9% [88-97] |
| Abstained on unanswerable | 100.0% [68-100] |
| False abstention (answerable) | 5.0% [2-10] |

## By query type

| type | n | hit@5 | complete@5 | doc hit@5 | answer acc | cite ok |
|---|---|---|---|---|---|---|
| adversarial_version | 6 | 100.0% [61-100] | 100.0% [61-100] | 100.0% [61-100] | 83.3% [44-97] | 100.0% [61-100] |
| ambiguous | 6 | 100.0% [61-100] | 100.0% [61-100] | 100.0% [61-100] | 83.3% [44-97] | 100.0% [61-100] |
| exact_id | 8 | 100.0% [68-100] | 100.0% [68-100] | 100.0% [68-100] | 75.0% [41-93] | 100.0% [68-100] |
| factoid_text | 16 | 100.0% [81-100] | 100.0% [81-100] | 100.0% [81-100] | 62.5% [39-82] | 100.0% [81-100] |
| multi_doc | 10 | 100.0% [72-100] | 100.0% [72-100] | 100.0% [72-100] | 100.0% [72-100] | 100.0% [72-100] |
| ph_conflict | 4 | 100.0% [51-100] | 0.0% [0-49] | 100.0% [51-100] | 100.0% [51-100] | 0.0% [0-49] |
| ph_text | 28 | 100.0% [88-100] | 100.0% [88-100] | 100.0% [88-100] | 60.7% [42-76] | 95.5% [78-99] |
| ph_visual | 16 | 100.0% [81-100] | 100.0% [81-100] | 100.0% [81-100] | 81.2% [57-93] | 100.0% [81-100] |
| table_lookup | 8 | 100.0% [68-100] | 100.0% [68-100] | 100.0% [68-100] | 12.5% [2-47] | 87.5% [53-98] |
| unanswerable | 8 | - | - | - | abstained 100.0% [68-100] | |
| visual_chart | 10 | 100.0% [72-100] | 100.0% [72-100] | 100.0% [72-100] | 60.0% [31-83] | 90.0% [60-98] |
| visual_screenshot | 8 | 100.0% [68-100] | 100.0% [68-100] | 100.0% [68-100] | 75.0% [41-93] | 100.0% [68-100] |

## Failure taxonomy

| label | stage | count |
|---|---|---|
| ok | ok | 77 |
| correct abstention | ok | 8 |
| G1 hallucination | generation | 2 |
| G2 wrong answer | generation | 28 |
| G3 incomplete answer | generation | 1 |
| G4 wrong citation | generation | 6 |
| A2 over-abstention | guardrail | 6 |

Answered wrongly without the evidence (gate should have stopped it): **0**; failed safely by abstaining: **0**.

## Which channel contributes? (hit@k per query type)

| type | n | bm25 alone | dense alone | clip alone | fused | oracle union | unique: bm25 / dense / clip |
|---|---|---|---|---|---|---|---|
| table_lookup | 8 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| ALL | 120 | 89% | 98% | 22% | 100% | 100% | 2% / 11% / 0% |
| multi_doc | 10 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| ambiguous | 6 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| adversarial_version | 6 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| factoid_text | 16 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| exact_id | 8 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |
| visual_chart | 10 | 100% | 100% | 40% | 100% | 100% | 0% / 0% / 0% |
| visual_screenshot | 8 | 100% | 100% | 100% | 100% | 100% | 0% / 0% / 0% |
| ph_text | 28 | 54% | 93% | 0% | 100% | 100% | 7% / 46% / 0% |
| ph_visual | 16 | 100% | 100% | 88% | 100% | 100% | 0% / 0% / 0% |
| ph_conflict | 4 | 100% | 100% | 0% | 100% | 100% | 0% / 0% / 0% |

## Cross-modal conflicts (text and chart disagree; the document says the chart is authoritative)

n=4 | image ranked above text: 4 | text above image: 0 | only one retrieved: 0
answer followed image: 4 | followed text: 0 | mixed: 0 | neither: 0 | abstained: 0
